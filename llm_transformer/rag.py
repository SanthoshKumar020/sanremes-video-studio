"""TF-IDF retrieval over SanRemes docs chunks (pure NumPy/stdlib).

Honest limit: retrieval quality is decent for keyword queries, but the tiny
model may not use injected context well. RAG here proves the plumbing and
gives the scale-up path a retriever; it is not magic grounding at 2.6M params.
"""
import json, math, os, re
import numpy as np

_WORD = re.compile(r"[a-z0-9]+")
STOP = set("the a an and or of to in is are for on with you your it this that "
           "how what can do does i me my we our be as at by from".split())

def _tokens(text):
    return [w for w in _WORD.findall(text.lower()) if w not in STOP and len(w) > 2]

def chunk_text(text, source="docs", max_chars=600):
    chunks, buf = [], ""
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if not para:
            continue
        if len(buf) + len(para) > max_chars and buf:
            chunks.append({"source": source, "text": buf}); buf = para
        else:
            buf = (buf + " " + para).strip()
    if buf:
        chunks.append({"source": source, "text": buf})
    return chunks

class TfidfIndex:
    def __init__(self, chunks):
        self.chunks = chunks
        vocab = {}
        docs = []
        for ch in chunks:
            counts = {}
            for w in _tokens(ch["text"]):
                counts[w] = counts.get(w, 0) + 1
                vocab.setdefault(w, len(vocab))
            docs.append(counts)
        self.vocab = vocab
        df = np.zeros(len(vocab), np.float32)
        for counts in docs:
            for w in counts:
                df[vocab[w]] += 1
        self.idf = np.log((len(chunks) + 1) / (df + 1)) + 1.0
        mat = np.zeros((len(chunks), len(vocab)), np.float32)
        for i, counts in enumerate(docs):
            for w, c in counts.items():
                mat[i, vocab[w]] = (1 + math.log(c)) * self.idf[vocab[w]]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        self.mat = mat / np.maximum(norms, 1e-9)

    def search(self, query, k=3):
        q = np.zeros(len(self.vocab), np.float32)
        for w in _tokens(query):
            if w in self.vocab:
                q[self.vocab[w]] += self.idf[self.vocab[w]]
        if not q.any():
            return []
        q /= max(np.linalg.norm(q), 1e-9)
        scores = self.mat @ q
        order = np.argsort(-scores)[:k]
        return [{"source": self.chunks[i]["source"], "text": self.chunks[i]["text"],
                 "score": float(scores[i])} for i in order if scores[i] > 0]

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.chunks, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f))

def build_index_from_corpus(corpus_path, out_path=None):
    with open(corpus_path) as f:
        text = f.read()
    index = TfidfIndex(chunk_text(text, source=os.path.basename(corpus_path)))
    if out_path:
        index.save(out_path)
    return index
