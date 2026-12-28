"""Training: AdamW + cosine LR with warmup + grad clipping, checkpoint/resume."""
import json, math, os, time
import numpy as np


class AdamW:
    def __init__(self, params, lr=3e-3, betas=(0.9, 0.95), wd=0.01, eps=1e-8):
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0; self.lr = lr; self.betas = betas; self.wd = wd; self.eps = eps

    def step(self, params, grads, lr=None):
        self.t += 1
        lr = self.lr if lr is None else lr
        b1, b2 = self.betas
        for k, p in params.items():
            g = grads[k]
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            mhat = self.m[k] / (1 - b1 ** self.t)
            vhat = self.v[k] / (1 - b2 ** self.t)
            if p.ndim >= 2:  # weight decay on matrices only
                p -= lr * self.wd * p
            p -= lr * mhat / (np.sqrt(vhat) + self.eps)

    def state_dict(self):
        out = {"t": np.array([self.t])}
        for k in self.m:
            out["m." + k] = self.m[k]; out["v." + k] = self.v[k]
        return out

    def load_state(self, d):
        self.t = int(d["t"][0])
        for k in self.m:
            self.m[k] = d["m." + k].astype(np.float32)
            self.v[k] = d["v." + k].astype(np.float32)


def lr_at(step, total, peak, warmup=20, floor_ratio=0.1):
    if step < warmup:
        return peak * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return peak * (floor_ratio + (1 - floor_ratio) * 0.5 * (1 + math.cos(math.pi * prog)))


def clip_grads(grads, max_norm=1.0):
    total = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
    if total > max_norm:
        scale = max_norm / total
        for k in grads:
            grads[k] = grads[k] * scale
    return total


def pretrain_batches(tokens, batch, seq, rng):
    starts = rng.integers(0, len(tokens) - seq - 1, size=batch)
    x = np.stack([tokens[s:s + seq] for s in starts])
    y = np.stack([tokens[s + 1:s + seq + 1] for s in starts])
    return x, y


def sft_batch(encoded, batch, seq, pad_id, rng):
    """encoded: list of (ids, mask) where mask marks assistant target positions.
    seq=None -> dynamic: longest sequence in this batch (less pad waste)."""
    idx = rng.integers(0, len(encoded), size=batch)
    if seq is None:
        seq = min(max(len(encoded[i][0]) - 1 for i in idx), 176)
    x = np.full((batch, seq), pad_id, np.int64)
    y = np.full((batch, seq), pad_id, np.int64)
    m = np.zeros((batch, seq), np.float32)
    for r, i in enumerate(idx):
        ids, mask = encoded[i]
        ids, mask = ids[:seq + 1], mask[:seq + 1]
        x[r, :len(ids) - 1] = ids[:-1]
        y[r, :len(ids) - 1] = ids[1:]
        m[r, :len(ids) - 1] = mask[1:]
    return x, y, m


def encode_sft(tokenizer, examples, system):
    """Mask = 1 only on assistant tokens (incl. <eos>), 0 elsewhere."""
    from .data import render_chat
    out = []
    for user, assistant in examples:
        full = render_chat(user, assistant, system)
        prompt = f"<bos><system>{system}<user>{user}<assistant>"
        ids = tokenizer.encode(full)
        plen = len(tokenizer.encode(prompt))
        mask = [0] * plen + [1] * (len(ids) - plen)
        out.append((ids, mask))
    return out


def train_stage(model, make_batch, steps, peak_lr, log_every=25, label="train",
                optimizer=None, start_step=0):
    opt = optimizer or AdamW(model.params, lr=peak_lr)
    history, t0 = [], time.time()
    for step in range(start_step, start_step + steps):
        x, y, mask = make_batch()
        loss, grads = model.loss_and_grads(x, y, mask)
        clip_grads(grads, 1.0)
        opt.step(model.params, grads, lr=lr_at(step - start_step, steps, peak_lr))
        if step % log_every == 0 or step == start_step + steps - 1:
            history.append({"step": step, "loss": round(loss, 4),
                            "elapsed_s": round(time.time() - t0, 1)})
            print(f"[{label}] step {step} loss {loss:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    return opt, history


@np.errstate(all="ignore")
def perplexity(model, tokens, seq=96, batches=16, seed=7):
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(batches):
        x, y = pretrain_batches(tokens, 8, seq, rng)
        logits, _ = model.forward(x)
        z = logits - logits.max(axis=-1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
        picked = np.take_along_axis(logp, y[..., None], axis=-1)[..., 0]
        losses.append(-picked.mean())
    return float(math.exp(np.mean(losses))), float(np.mean(losses))


def save_training_state(path, optimizer, step, history):
    state = optimizer.state_dict()
    np.savez_compressed(path, **state)
    with open(path + ".json", "w") as f:
        json.dump({"step": step, "history": history}, f)


def load_training_state(path, optimizer):
    optimizer.load_state(np.load(path))
    with open(path + ".json") as f:
        return json.load(f)


# ---------------------------------------------------------------- DPO
def _seq_arrays(ids, mask):
    ids, mask = ids[:257], mask[:257]
    x = np.array([ids[:-1]], np.int64)
    y = np.array([ids[1:]], np.int64)
    m = np.array([mask[1:]], np.float32)
    return x, y, m


def seq_logp(model, ids, mask):
    """Sum log-prob of masked (assistant) tokens, forward only."""
    x, y, m = _seq_arrays(ids, mask)
    logits, _ = model.forward(x)
    z = logits - logits.max(axis=-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    picked = np.take_along_axis(logp, y[..., None], axis=-1)[..., 0]
    return float(np.sum(m * picked))


def seq_logp_and_grad(model, ids, mask):
    """Sum logp and d(sum logp)/dparams, via the CE backward:
    CE loss = -sum(mask*logp)/n  =>  d(sum logp) = -n * grad_ce."""
    x, y, m = _seq_arrays(ids, mask)
    loss, grads_ce = model.loss_and_grads(x, y, m)
    n = max(float(m.sum()), 1.0)
    dlogp = {k: -n * g for k, g in grads_ce.items()}
    return -loss * n, dlogp, grads_ce


def dpo_margins(policy, ref, encoded_pairs, beta=0.1):
    """encoded_pairs: list of ((c_ids,c_mask),(r_ids,r_mask)).
    Returns (mean implicit-reward margin, accuracy) with margin =
    beta*((pc-pr)-(rc-rr)); accuracy = fraction margin > 0."""
    margins = []
    for (c_ids, c_mask), (r_ids, r_mask) in encoded_pairs:
        pc = seq_logp(policy, c_ids, c_mask); pr = seq_logp(policy, r_ids, r_mask)
        rc = seq_logp(ref, c_ids, c_mask); rr = seq_logp(ref, r_ids, r_mask)
        margins.append(beta * ((pc - pr) - (rc - rr)))
    margins = np.array(margins)
    return float(margins.mean()), float(np.mean(margins > 0))


def train_dpo(policy, ref, encoded_pairs, steps=40, pairs_per_step=4,
              lr=2e-4, beta=0.1, sft_alpha=0.05, seed=3, log_every=10):
    """DPO with frozen reference (= SFT checkpoint) + small chosen-CE anchor
    (RPO-style) so the tiny model's chosen logp does not collapse."""
    rng = np.random.default_rng(seed)
    opt = AdamW(policy.params, lr=lr, wd=0.0)
    history, t0 = [], time.time()
    order = rng.permutation(len(encoded_pairs))
    cursor = 0
    for step in range(steps):
        grads = {k: np.zeros_like(v) for k, v in policy.params.items()}
        losses = []
        for _ in range(pairs_per_step):
            if cursor >= len(order):
                order = rng.permutation(len(encoded_pairs)); cursor = 0
            (c_ids, c_mask), (r_ids, r_mask) = encoded_pairs[order[cursor]]
            cursor += 1
            pc, dpc, ce_c = seq_logp_and_grad(policy, c_ids, c_mask)
            pr, dpr, _ = seq_logp_and_grad(policy, r_ids, r_mask)
            rc = seq_logp(ref, c_ids, c_mask); rr = seq_logp(ref, r_ids, r_mask)
            margin = (pc - pr) - (rc - rr)
            losses.append(float(-np.log(1.0 / (1.0 + np.exp(-beta * margin)) + 1e-12)))
            coeff = -beta / (1.0 + np.exp(beta * margin))  # -beta*sigmoid(-beta*m)
            for k in grads:
                grads[k] += (coeff * (dpc[k] - dpr[k])
                             + sft_alpha * ce_c[k]) / pairs_per_step
        clip_grads(grads, 1.0)
        opt.step(policy.params, grads, lr=lr_at(step, steps, lr, warmup=3))
        if step % log_every == 0 or step == steps - 1:
            history.append({"step": step, "loss": round(float(np.mean(losses)), 4),
                            "elapsed_s": round(time.time() - t0, 1)})
            print(f"[dpo] step {step} loss {np.mean(losses):.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    return opt, history
