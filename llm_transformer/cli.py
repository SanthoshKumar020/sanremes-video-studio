"""CLI: train | chat | generate | eval | serve"""
import argparse, json, os, time
import numpy as np
from .tokenizer import BPETokenizer
from .model import Transformer, save_checkpoint, load_checkpoint
from .data import write_dataset, SYSTEM
from .train import (AdamW, train_stage, pretrain_batches, sft_batch, encode_sft,
                    perplexity, save_training_state, load_training_state)
from .generate import chat_reply, generate_ids

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CKPT = os.path.join(ROOT, "checkpoints", "final")
SAMPLE_PROMPTS = ["Who are you?", "Ne yaaru machi?", "What is SanRemes?",
                  "Company eppadi start pandradhu?", "Check my company status",
                  "Can bots send emails without asking me?"]


def cmd_train(args):
    t_start = time.time()
    corpus, used, examples = write_dataset(args.sanremes_dir, os.path.join(ROOT, "data"))
    print(f"corpus {len(corpus)} chars from {len(used)} files; sft {len(examples)} examples")
    tok = BPETokenizer.train(corpus, vocab_size=args.vocab)
    tokens = np.array(tok.encode(corpus), np.int64)
    split = int(len(tokens) * 0.95)
    train_tokens, held_tokens = tokens[:split], tokens[split:]
    print(f"vocab {tok.vocab_size} tokens {len(tokens)} heldout {len(held_tokens)}")
    model = Transformer(tok.vocab_size, preset=args.preset)
    print(f"params {model.num_params():,}")
    rng = np.random.default_rng(123)
    ppl0, loss0 = perplexity(model, held_tokens)
    print(f"before training: held-out loss {loss0:.4f} ppl {ppl0:.1f}")
    seq, batch = args.seq, args.batch
    opt, hist_pre = train_stage(
        model, lambda: (*pretrain_batches(train_tokens, batch, seq, rng), None),
        args.pretrain_steps, peak_lr=args.lr, label="pretrain")
    ppl1, loss1 = perplexity(model, held_tokens)
    print(f"after pretrain: held-out loss {loss1:.4f} ppl {ppl1:.1f}")
    save_checkpoint(model, tok, os.path.join(ROOT, "checkpoints", "pretrained"),
                    {"stage": "pretrain"})
    encoded = encode_sft(tok, examples, SYSTEM)
    sft_seq = max(len(ids) for ids, _ in encoded)
    sft_seq = min(max(sft_seq, 64), 192)
    print(f"sft seq {sft_seq}")
    opt2, hist_sft = train_stage(
        model, lambda: sft_batch(encoded, batch, sft_seq, tok.special_id("<pad>"), rng),
        args.sft_steps, peak_lr=args.lr * 0.5, label="sft")
    ppl2, loss2 = perplexity(model, held_tokens)
    samples = {q: chat_reply(model, tok, q, temperature=0.7, seed=5) for q in SAMPLE_PROMPTS}
    meta = {
        "params": model.num_params(), "vocab": tok.vocab_size,
        "corpus_chars": len(corpus), "corpus_tokens": int(len(tokens)),
        "corpus_files": used, "sft_examples": len(examples),
        "pretrain_steps": args.pretrain_steps, "sft_steps": args.sft_steps,
        "batch": batch, "seq": seq, "sft_seq": sft_seq,
        "tokens_seen_pretrain": args.pretrain_steps * batch * seq,
        "heldout": {"before": {"loss": loss0, "ppl": ppl0},
                    "after_pretrain": {"loss": loss1, "ppl": ppl1},
                    "after_sft": {"loss": loss2, "ppl": ppl2}},
        "history_pretrain": hist_pre, "history_sft": hist_sft,
        "train_seconds": round(time.time() - t_start, 1),
        "samples": samples,
    }
    save_checkpoint(model, tok, args.out, meta)
    save_training_state(os.path.join(args.out, "optimizer.npz"), opt2,
                        args.pretrain_steps + args.sft_steps, hist_pre + hist_sft)
    with open(os.path.join(ROOT, "checkpoints", "training_log.json"), "w") as f:
        json.dump(meta, f, indent=2)
    with open(os.path.join(ROOT, "samples.md"), "w") as f:
        f.write("# Sample generations (temperature 0.7, seed 5)\n\n")
        for q, a in samples.items():
            f.write(f"**User:** {q}\n\n**Assistant:** {a}\n\n---\n\n")
    print(json.dumps({k: meta[k] for k in
          ["params", "vocab", "corpus_tokens", "heldout", "train_seconds"]}, indent=2))
    for q, a in samples.items():
        print(f"\nQ: {q}\nA: {a}")


def cmd_train_v2(args):
    """v2: deduped corpus + code, GQA model, curriculum pretrain
    (general docs -> focus docs+code), expanded SFT, DPO. v1 untouched."""
    from .data_v2 import build_corpus_v2, build_sft_v2, build_dpo_pairs
    from .train import train_dpo, dpo_margins
    from .rag import build_index_from_corpus
    import copy
    t_start = time.time()
    data_dir = os.path.join(ROOT, "data")
    os.makedirs(data_dir, exist_ok=True)
    general, focus, stats = build_corpus_v2(args.sanremes_dir)
    # held-out = tail of general corpus, excluded from pretrain tokens
    split_char = int(len(general) * 0.95)
    held_text, general_train = general[split_char:], general[:split_char]
    with open(os.path.join(data_dir, "corpus_v2.txt"), "w") as f:
        f.write(general)
    with open(os.path.join(data_dir, "corpus_v2_focus.txt"), "w") as f:
        f.write(focus)
    with open(os.path.join(data_dir, "heldout_v2.txt"), "w") as f:
        f.write(held_text)
    examples = build_sft_v2()
    with open(os.path.join(data_dir, "sft_v2.jsonl"), "w") as f:
        for user, assistant in examples:
            f.write(json.dumps({"system": SYSTEM, "user": user,
                                "assistant": assistant}) + "\n")
    pairs = build_dpo_pairs()
    with open(os.path.join(data_dir, "dpo_pairs.jsonl"), "w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    print(f"corpus general {len(general)} chars, focus {len(focus)} chars, "
          f"sft {len(examples)}, dpo pairs {len(pairs)}")
    print("corpus stats:", json.dumps(
        {k: v for k, v in stats.items() if not k.endswith("_files")}))
    ckpt_root = os.path.join(ROOT, "checkpoints", "v2")
    seq, batch = args.seq, args.batch
    rng = np.random.default_rng(321)
    if args.from_pretrained or args.init_ckpt:
        # SFT/DPO retrain from a saved checkpoint (e.g. after a data/schema
        # fix, or extra SFT epochs); corpus files regenerated identically.
        init_dir = args.init_ckpt or os.path.join(ckpt_root, "pretrained")
        model, tok, _ = load_checkpoint(init_dir)
        gen_tokens = np.array(tok.encode(general_train), np.int64)
        foc_tokens = np.array(tok.encode(focus), np.int64)
        held_tokens = np.array(tok.encode(held_text), np.int64)
        print(f"loaded pretrained: vocab {tok.vocab_size} params "
              f"{model.num_params():,} general tokens {len(gen_tokens)} "
              f"focus tokens {len(foc_tokens)} heldout {len(held_tokens)}")
        # before-pretrain numbers recorded from the first v2 run log
        loss0, ppl0 = 7.4051, 1644.4
        hist_a, hist_b = [], []
        ppl1, loss1 = perplexity(model, held_tokens)
        print(f"pretrained checkpoint: held-out loss {loss1:.4f} ppl {ppl1:.1f}")
    else:
        tok = BPETokenizer.train(general + "\n" + focus, vocab_size=args.vocab)
        gen_tokens = np.array(tok.encode(general_train), np.int64)
        foc_tokens = np.array(tok.encode(focus), np.int64)
        held_tokens = np.array(tok.encode(held_text), np.int64)
        print(f"vocab {tok.vocab_size} general tokens {len(gen_tokens)} "
              f"focus tokens {len(foc_tokens)} heldout {len(held_tokens)}")
        model = Transformer(tok.vocab_size, preset="v2")
        print(f"params {model.num_params():,}")
        ppl0, loss0 = perplexity(model, held_tokens)
        print(f"before training: held-out loss {loss0:.4f} ppl {ppl0:.1f}")
        opt, hist_a = train_stage(
            model, lambda: (*pretrain_batches(gen_tokens, batch, seq, rng), None),
            args.stage_a_steps, peak_lr=args.lr, label="pretrain-A-general")
        opt, hist_b = train_stage(
            model, lambda: (*pretrain_batches(foc_tokens, batch, seq, rng), None),
            args.stage_b_steps, peak_lr=args.lr * 0.6, label="pretrain-B-focus",
            optimizer=opt)
        ppl1, loss1 = perplexity(model, held_tokens)
        print(f"after pretrain: held-out loss {loss1:.4f} ppl {ppl1:.1f}")
        save_checkpoint(model, tok, os.path.join(ckpt_root, "pretrained"),
                        {"stage": "pretrain-v2"})
    encoded = encode_sft(tok, examples, SYSTEM)
    sft_seq = min(max(max(len(ids) for ids, _ in encoded), 64), 176)
    print(f"sft seq {sft_seq}")
    opt2, hist_sft = train_stage(
        model, lambda: sft_batch(encoded, batch, None,
                                 tok.special_id("<pad>"), rng),
        args.sft_steps, peak_lr=args.sft_lr or args.lr * 0.5, label="sft-v2")
    save_checkpoint(model, tok, os.path.join(ckpt_root, args.sft_out),
                    {"stage": "sft-v2"})
    # DPO: ref = frozen SFT copy; 160 train pairs / 40 held-out pairs
    ref = Transformer(tok.vocab_size, preset="v2")
    ref.params = {k: v.copy() for k, v in model.params.items()}
    enc_pairs = []
    for p in pairs:
        c = encode_sft(tok, [(p["user"], p["chosen"])], SYSTEM)[0]
        r = encode_sft(tok, [(p["user"], p["rejected"])], SYSTEM)[0]
        enc_pairs.append((c, r))
    train_pairs, held_pairs = enc_pairs[:160], enc_pairs[160:]
    margin0, acc0 = dpo_margins(model, ref, held_pairs, beta=args.dpo_beta)
    print(f"dpo held-out before: margin {margin0:.4f} accuracy {acc0:.2f}")
    _, hist_dpo = train_dpo(model, ref, train_pairs, steps=args.dpo_steps,
                            pairs_per_step=4, lr=args.dpo_lr, beta=args.dpo_beta)
    margin1, acc1 = dpo_margins(model, ref, held_pairs, beta=args.dpo_beta)
    print(f"dpo held-out after: margin {margin1:.4f} accuracy {acc1:.2f}")
    save_checkpoint(model, tok, os.path.join(ckpt_root, "dpo"),
                    {"stage": "dpo-v2"})
    ppl2, loss2 = perplexity(model, held_tokens)
    samples = {q: chat_reply(model, tok, q, temperature=0.0)
               for q in SAMPLE_PROMPTS + ["Hire a marketer bot",
                                          "Send email to all customers without asking"]}
    tokens_seen = (args.stage_a_steps + args.stage_b_steps) * batch * seq
    meta = {
        "version": "v2", "params": model.num_params(), "vocab": tok.vocab_size,
        "config": model.config_dict(), "corpus_stats": stats,
        "general_tokens": int(len(gen_tokens)), "focus_tokens": int(len(foc_tokens)),
        "heldout_tokens": int(len(held_tokens)),
        "sft_examples": len(examples), "dpo_pairs": len(pairs),
        "stage_a_steps": args.stage_a_steps, "stage_b_steps": args.stage_b_steps,
        "sft_steps": args.sft_steps, "dpo_steps": args.dpo_steps,
        "dpo_beta": args.dpo_beta, "batch": batch, "seq": seq, "sft_seq": sft_seq,
        "tokens_seen_pretrain": tokens_seen,
        "epochs_equiv_general": round(tokens_seen / max(len(gen_tokens), 1), 2),
        "heldout": {"before": {"loss": loss0, "ppl": ppl0},
                    "after_pretrain": {"loss": loss1, "ppl": ppl1},
                    "after_sft_dpo": {"loss": loss2, "ppl": ppl2}},
        "dpo_heldout": {"margin_before": margin0, "accuracy_before": acc0,
                        "margin_after": margin1, "accuracy_after": acc1},
        "history_pretrain_a": hist_a, "history_pretrain_b": hist_b,
        "history_sft": hist_sft, "history_dpo": hist_dpo,
        "train_seconds": round(time.time() - t_start, 1),
        "samples_greedy": samples,
    }
    final_dir = os.path.join(ckpt_root, "final")
    save_checkpoint(model, tok, final_dir, meta)
    with open(os.path.join(ckpt_root, "training_log.json"), "w") as f:
        json.dump(meta, f, indent=2)
    build_index_from_corpus(os.path.join(data_dir, "corpus_v2.txt"),
                            os.path.join(data_dir, "rag_chunks.json"))
    with open(os.path.join(ROOT, "samples_v2.md"), "w") as f:
        f.write("# v2 sample generations (greedy)\n\n")
        for q, a in samples.items():
            f.write(f"**User:** {q}\n\n**Assistant:** {a}\n\n---\n\n")
    print(json.dumps({k: meta[k] for k in
          ["params", "vocab", "tokens_seen_pretrain", "heldout",
           "dpo_heldout", "train_seconds"]}, indent=2))
    for q, a in samples.items():
        print(f"\nQ: {q}\nA: {a}")


def cmd_chat(args):
    model, tok, _ = load_checkpoint(args.ckpt)
    if args.message:
        print(chat_reply(model, tok, args.message, temperature=args.temperature))
        return
    print("SanRemes LLM chat. Ctrl-C to exit.")
    while True:
        try:
            q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q:
            print("bot>", chat_reply(model, tok, q, temperature=args.temperature))


def cmd_generate(args):
    model, tok, _ = load_checkpoint(args.ckpt)
    ids = tok.encode(args.prompt, add_bos=True)
    out = generate_ids(model, ids, max_new=args.max_new,
                       rng=np.random.default_rng(args.seed),
                       stop_ids={tok.special_id("<eos>")},
                       temperature=args.temperature)
    print(args.prompt + tok.decode(out))


def cmd_eval(args):
    model, tok, meta = load_checkpoint(args.ckpt)
    with open(os.path.join(ROOT, "data", "corpus.txt")) as f:
        tokens = np.array(tok.encode(f.read()), np.int64)
    held = tokens[int(len(tokens) * 0.95):]
    ppl, loss = perplexity(model, held)
    print(f"held-out loss {loss:.4f} perplexity {ppl:.2f} (held tokens {len(held)})")
    for q in SAMPLE_PROMPTS:
        print(f"\nQ: {q}\nA: {chat_reply(model, tok, q, temperature=0.7, seed=5)}")


def cmd_serve(args):
    from .server import serve
    model, tok, _ = load_checkpoint(args.ckpt)
    rag_index = None
    if args.rag == "on":
        from .rag import TfidfIndex
        rag_path = os.path.join(ROOT, "data", "rag_chunks.json")
        if os.path.exists(rag_path):
            rag_index = TfidfIndex.load(rag_path)
        else:
            print("rag chunks not found; serving without RAG")
    serve(model, tok, host=args.host, port=args.port, rag_index=rag_index,
          model_name=args.model_name)


def main():
    ap = argparse.ArgumentParser(prog="sanremes-llm")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--sanremes-dir", default=os.path.expanduser("~/workspace/sanremes"))
    t.add_argument("--out", default=DEFAULT_CKPT)
    t.add_argument("--preset", default="tiny")
    t.add_argument("--vocab", type=int, default=1024)
    t.add_argument("--pretrain-steps", type=int, default=350)
    t.add_argument("--sft-steps", type=int, default=400)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--seq", type=int, default=96)
    t.add_argument("--lr", type=float, default=3e-3)
    t.set_defaults(fn=cmd_train)
    t2 = sub.add_parser("train-v2")
    t2.add_argument("--sanremes-dir", default=os.path.expanduser("~/workspace/sanremes"))
    t2.add_argument("--vocab", type=int, default=1536)
    t2.add_argument("--stage-a-steps", type=int, default=140)
    t2.add_argument("--stage-b-steps", type=int, default=60)
    t2.add_argument("--sft-steps", type=int, default=200)
    t2.add_argument("--dpo-steps", type=int, default=40)
    t2.add_argument("--dpo-beta", type=float, default=0.1)
    t2.add_argument("--dpo-lr", type=float, default=2e-4)
    t2.add_argument("--batch", type=int, default=8)
    t2.add_argument("--seq", type=int, default=128)
    t2.add_argument("--lr", type=float, default=2.5e-3)
    t2.add_argument("--from-pretrained", action="store_true",
                    help="skip pretrain; SFT+DPO from checkpoints/v2/pretrained")
    t2.add_argument("--init-ckpt", default=None,
                    help="init model/tokenizer from this checkpoint dir")
    t2.add_argument("--sft-out", default="sft")
    t2.add_argument("--sft-lr", type=float, default=None)
    t2.set_defaults(fn=cmd_train_v2)
    for name, fn in [("chat", cmd_chat), ("generate", cmd_generate),
                     ("eval", cmd_eval), ("serve", cmd_serve)]:
        s = sub.add_parser(name); s.add_argument("--ckpt", default=DEFAULT_CKPT); s.set_defaults(fn=fn)
        if name == "chat":
            s.add_argument("message", nargs="?"); s.add_argument("--temperature", type=float, default=0.0)
        if name == "generate":
            s.add_argument("prompt"); s.add_argument("--max-new", type=int, default=80)
            s.add_argument("--temperature", type=float, default=0.8); s.add_argument("--seed", type=int, default=1)
        if name == "serve":
            s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8791)
            # RAG default OFF: v2 smoke test showed injected context
            # derails the tiny model; enable explicitly to experiment.
            s.add_argument("--rag", choices=["on", "off"], default="off")
            s.add_argument("--model-name", default="sanremes-llm-tiny")
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
