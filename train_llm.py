#!/usr/bin/env python3
"""SanRemes Director LLM — trained from scratch, zero dependencies.

Two models live in this repo:
1. THIS script trains the shipped in-browser model: a word-level trigram
   language model with backoff, trained from scratch on an original
   cinematography corpus generated below (no scraped text, no distillation
   from any closed model). It exports llm-model.json for JS sampling.
2. llm_transformer/ is our full decoder-transformer stack (BPE tokenizer,
   RoPE/RMSNorm/SwiGLU, manual NumPy backprop) for GPU-scale training on
   the same corpus:  python3 train_llm.py --export-corpus

Honest ceiling: a trigram model is a tiny specialist. It remixes director
language fluently inside its domain and is useless outside it. The website
pairs it with a deterministic cinematography engine so output is always
usable — the LLM adds creative variation, the engine guarantees structure.
"""
import json, math, random, re, sys
from collections import Counter, defaultdict

random.seed(42)

SUBJECTS = ["a young founder", "a clinic receptionist", "a dental patient", "a real estate agent",
  "a small business owner", "a chef", "a student", "a delivery rider", "a grandmother",
  "a software engineer", "a shopkeeper", "a yoga instructor", "a bride", "a farmer",
  "a musician", "a doctor", "a barista", "a tailor", "a photographer", "a teacher"]
SETTINGS = ["in a bright modern office", "in a sunlit clinic", "on a rainy city street",
  "in a cozy cafe", "inside a new apartment", "in a busy market", "on a rooftop at sunset",
  "in a minimal studio", "in a green garden", "inside a workshop", "at a railway station",
  "in a warm kitchen", "on a beach at dawn", "in a glass boardroom", "in a village lane"]
ACTIONS = ["answers a phone call with a smile", "opens a laptop and starts working",
  "greets a customer warmly", "shows a product to the camera", "walks toward the camera",
  "types a reply and nods", "hands over a parcel", "points at a chart on the wall",
  "pours a cup of coffee", "waves at a friend off-screen", "checks a calendar and smiles",
  "taps a phone screen twice", "looks up with sudden realization", "laughs and shakes hands"]
CAMERAS = ["slow push-in", "gentle dolly forward", "static tripod shot", "handheld selfie framing",
  "smooth orbit to the left", "crane shot rising slowly", "over-the-shoulder shot",
  "low angle hero shot", "top-down flat lay", "tracking shot following the subject",
  "slow zoom out revealing the room", "rack focus from foreground to face"]
LENSES = ["shot on a 35mm lens", "shot on a 50mm lens", "shot on an 85mm portrait lens",
  "wide 24mm lens", "shallow depth of field", "deep focus everything sharp"]
LIGHTS = ["soft window light", "golden hour sunlight", "bright even studio lighting",
  "warm practical lamps", "cool morning light", "neon rim light", "diffused overcast light"]
MOODS = ["hopeful and energetic", "calm and trustworthy", "playful and bold",
  "premium and minimal", "warm and human", "urgent and exciting"]
STYLES = ["photorealistic", "cinematic film look", "clean UGC selfie style",
  "2D anime style", "3D animated render", "documentary realism"]
DETAILS = ["natural skin texture", "sharp focus on the eyes", "gentle background blur",
  "realistic hand movement", "consistent face and wardrobe", "no text overlays",
  "smooth natural motion", "rich colour grading", "subtle film grain"]
HOOKS = ["stop doing repetitive work", "your next customer is waiting for a reply",
  "one missed message can cost a booking", "watch this workflow finish itself",
  "this reply was drafted in seconds", "the phone rang and nobody answered"]
CTAS = ["comment audit for a free check", "book a free demo today",
  "try the pilot this week", "send us your busiest workflow", "start with one workflow"]

def sentence():
    kind = random.random()
    if kind < 0.55:
        return (f"{random.choice(STYLES)}, {random.choice(SUBJECTS)} {random.choice(ACTIONS)} "
                f"{random.choice(SETTINGS)}, {random.choice(CAMERAS)}, {random.choice(LENSES)}, "
                f"{random.choice(LIGHTS)}, {random.choice(MOODS)}, {random.choice(DETAILS)} .")
    if kind < 0.75:
        return (f"hook: {random.choice(HOOKS)} . {random.choice(SUBJECTS)} {random.choice(ACTIONS)} "
                f"{random.choice(SETTINGS)}, {random.choice(CAMERAS)}, {random.choice(LIGHTS)} . "
                f"call to action: {random.choice(CTAS)} .")
    return (f"shot {random.randint(1,6)}: {random.choice(CAMERAS)} on {random.choice(SUBJECTS)} "
            f"{random.choice(SETTINGS)}, {random.choice(MOODS)}, {random.choice(DETAILS)}, "
            f"{random.choice(LENSES)}, {random.choice(LIGHTS)} .")

def build_corpus(n=6000):
    return [sentence() for _ in range(n)]

def tokenize(s):
    return re.findall(r"[a-z0-9]+|[.:]", s.lower())

def train(lines):
    tri, bi, uni = defaultdict(Counter), defaultdict(Counter), Counter()
    for line in lines:
        toks = ["<s>", "<s>"] + tokenize(line) + ["</s>"]
        for i in range(2, len(toks)):
            tri[(toks[i-2], toks[i-1])][toks[i]] += 1
            bi[toks[i-1]][toks[i]] += 1
            uni[toks[i]] += 1
    return tri, bi, uni

def perplexity(lines, tri, bi, uni):
    V, total, n = len(uni), 0.0, 0
    for line in lines:
        toks = ["<s>", "<s>"] + tokenize(line) + ["</s>"]
        for i in range(2, len(toks)):
            w = toks[i]
            c3 = tri.get((toks[i-2], toks[i-1]), Counter())
            p = (c3[w] + 0.1 * (bi[toks[i-1]][w] + 1) / (sum(bi[toks[i-1]].values()) + V)) \
                / (sum(c3.values()) + 0.1) if c3 else (bi[toks[i-1]][w] + 1) / (sum(bi[toks[i-1]].values()) + V)
            total += -math.log(max(p, 1e-12)); n += 1
    return math.exp(total / n)

def prune(counter_map, top=12):
    return {" ".join(k) if isinstance(k, tuple) else k:
            [[w, c] for w, c in v.most_common(top)] for k, v in counter_map.items()}

if __name__ == "__main__":
    corpus = build_corpus()
    if "--export-corpus" in sys.argv:
        open("director_corpus.txt", "w").write("\n".join(corpus))
        print(f"wrote director_corpus.txt ({len(corpus)} lines) for llm_transformer training")
        sys.exit(0)
    split = int(len(corpus) * 0.9)
    tri, bi, uni = train(corpus[:split])
    ppl = perplexity(corpus[split:], tri, bi, uni)
    tokens = sum(len(tokenize(l)) for l in corpus)
    model = {"name": "sanremes-director-llm", "kind": "word-trigram-backoff",
             "trained_from_scratch": True, "corpus_lines": len(corpus),
             "corpus_tokens": tokens, "vocab": len(uni),
             "held_out_perplexity": round(ppl, 2),
             "tri": prune(tri), "bi": prune(bi)}
    with open("llm-model.json", "w") as f:
        json.dump(model, f, separators=(",", ":"))
    print(f"corpus {len(corpus)} lines / {tokens} tokens, vocab {len(uni)}, "
          f"held-out perplexity {ppl:.2f}, exported llm-model.json")
