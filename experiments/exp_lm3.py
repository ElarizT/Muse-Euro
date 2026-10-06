"""Language, round 3: reasoning inside text. Does settling let a language model do long
computations when they appear in its text, beyond the lengths it was trained on?

Every model is a byte-level language model trained on ONE stream: enwik8 text, with 3/8 of
the windows replaced by reasoning problems written as plain text:

  variable chains   a=7;x=5;b=a;c=b;y=x;d=c;...?d=7?y=5     (each chain is defined in order,
                    like a program, and the chains are interleaved; 3 chains with distinct
                    root digits, so a guess is right 1 time in 3; the value of d needs one
                    lookup per hop: d -> c -> b -> a -> 7)
  addition          31284+77509=097831                       (48213 + 90577 = 138790 with every
                    number written least-significant digit first, the format that makes
                    addition learnable for an autoregressive model)

Training problems are short: chains of at most 8 hops, numbers of at most 8 digits. The test
asks for chains of up to 20 hops and numbers of up to 16 digits. Text is scored on enwik8.

Models (all d = 256, 4 heads, MLP 1024, causal, RoPE links):
  gpt        transformer, 4 layers                          (7.5 MFLOP / byte)
  gpt8       transformer, 8 layers                          (twice the compute)
  rules4     Tessera's cell rule (window + link), 4 unshared copies
  gpt-cot    the 4-layer transformer trained to reason the way LLMs do, by writing out its
             steps: ?d=c=b=a=7 instead of ?d=7 (chains only; addition already writes its
             answer digit by digit)
  hybrid     an unshared cell-rule block, ONE shared cell rule iterated T times, an unshared
             block. Trained at a random depth T ~ U{1..8} (mean 4.5); evaluated at fixed T,
             or adaptively: each byte iterates until its state settles.

Cost is counted in block applications per problem: the problem's own bytes, plus every
generated answer byte, times the blocks each byte goes through (4 or 8 for the transformers;
2 + its own number of core iterations for the hybrid). One block application costs about
1.8 MFLOP for every model here.

Usage: python -m experiments.exp_lm3 --model gpt|gpt8|rules4|hybrid --steps N
"""
from __future__ import annotations

import argparse
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from experiments.common import CKPT, Logger, cosine_lr, save_json, seed_all
from experiments.exp_lm2 import (CTX, VOCAB, RuleStack, TesseraLM4, bpc, flops_per_char, load_enwik8, score,
                                 windows)
from tessera.baselines import Transformer

LETTERS = "abcdefghijklmnopqrstuvwxyz"
TRAIN_HOPS, TRAIN_DIGITS = 8, 8
EVAL_HOPS = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20]
EVAL_DIGITS = list(range(1, 17))
HYBRID_T = [2, 4, 8, 12, 16, 24, 32]
ADAPT_EPS = [0.1, 0.03, 0.01]
BLOCK_FLOPS = 2 * (4 * 256 * 256 + 2 * 256 * 1024) + 4 * CTX * 256   # one block, one byte
COT = False   # set by main() for gpt-cot: chain answers write out every referent


# --------------------------------------------------------------------------------------
# Problems written as text
# --------------------------------------------------------------------------------------

def chain_problem(rng, lengths, queries=None, n_queries=4):
    """Chains of variables; chain i has lengths[i] links and a root digit. Each chain is
    defined in order; the chains are interleaved at random. Returns the text and, per query,
    (index of the answer byte in the text, answer, hops)."""
    names = rng.sample(LETTERS, sum(n + 1 for n in lengths))
    roots = rng.sample("0123456789", len(lengths))
    chains, hops, value, heads, ref, i = [], {}, {}, [], {}, 0
    for n, r in zip(lengths, roots):
        vs = names[i:i + n + 1]
        i += n + 1
        chain = [f"{vs[0]}={r}"]
        hops[vs[0]], value[vs[0]] = 0, r
        for h in range(1, n + 1):
            chain.append(f"{vs[h]}={vs[h - 1]}")
            hops[vs[h]], value[vs[h]] = h, r
            ref[vs[h]] = vs[h - 1]
        chains.append(chain)
        heads.append(vs[-1])
    defs = []
    while any(chains):                       # random interleaving that keeps each chain's order
        c = rng.choices([c for c in chains if c], weights=[len(c) for c in chains if c])[0]
        defs.append(c.pop(0))
    qs = [heads[0]] if queries == "head" else rng.sample(sorted(hops), n_queries)
    s, out = ";".join(defs), []
    for q in qs:
        s += f"?{q}="
        ans, v, path = value[q], q, []
        while COT and v in ref:              # chain of thought: q = c = b = a = 7
            v = ref[v]
            path.append(v)
        ans = "=".join(path + [ans])
        out.append((len(s), ans, hops[q]))
        s += ans
    return s + "\n", out


def train_chain_lengths(rng):
    while True:
        ls = [rng.randint(1, TRAIN_HOPS) for _ in range(3)]
        if sum(n + 1 for n in ls) <= len(LETTERS):
            return ls


def add_problem(rng, na, nb):
    a = rng.randint(10 ** (na - 1) if na > 1 else 0, 10 ** na - 1)
    b = rng.randint(10 ** (nb - 1) if nb > 1 else 0, 10 ** nb - 1)
    s = f"{str(a)[::-1]}+{str(b)[::-1]}="                 # least-significant digit first
    ans = str(a + b)[::-1] + "\n"
    return s + ans, [(len(s), ans, max(na, nb))]


def train_problem(rng):
    if rng.random() < 0.5:
        return chain_problem(rng, train_chain_lengths(rng))
    return add_problem(rng, rng.randint(1, TRAIN_DIGITS), rng.randint(1, TRAIN_DIGITS))


def problem_window(rng):
    """CTX + 1 bytes of back-to-back training problems, starting at a random offset, and a
    mask of the bytes that are answers."""
    s, answers = "", []
    while len(s) < CTX + 1 + 120:
        text, spans = train_problem(rng)
        answers += [len(s) + p + k for p, a, _ in spans for k in range(len(a))]
        s += text
    off = rng.randrange(0, 100)
    mask = torch.zeros(CTX + 1, dtype=torch.bool)
    mask[[a - off for a in answers if off <= a < off + CTX + 1]] = True
    return s[off:off + CTX + 1].encode(), mask


def eval_window(rng, target):
    """Training-distribution problems as context, then the target problem at the end.
    Returns the window, the answer spans shifted into it, and where the problem starts."""
    text, spans = target
    prefix = ""
    while len(prefix) + len(text) < CTX + 1 + 40:
        prefix += train_problem(rng)[0]
    full = prefix + text
    cut = len(full) - (CTX + 1)
    return full[cut:].encode(), [(p + len(prefix) - cut, a, h) for p, a, h in spans], len(prefix) - cut


def eval_set(kind, size, n, seed):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        if kind == "chain":
            rest = len(LETTERS) - (size + 1)            # distractors: two chains of >= 1 link
            ls = [size, rng.randint(1, min(TRAIN_HOPS, rest // 2 - 1)), 0]
            ls[2] = rng.randint(1, min(TRAIN_HOPS, rest - ls[1] - 2))
            out.append(eval_window(rng, chain_problem(rng, ls, queries="head")))
        else:
            out.append(eval_window(rng, add_problem(rng, size, size)))
    return out


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------

def make(name):
    if name in ("gpt", "gpt-cot"):
        return Transformer(VOCAB, VOCAB, d=256, L=4, h=4, ff=1024, causal=True, rope=True)
    if name == "gpt8":
        return Transformer(VOCAB, VOCAB, d=256, L=8, h=4, ff=1024, causal=True, rope=True)
    if name == "rules4":
        return RuleStack()
    if name == "hybrid":
        return TesseraLM4(T=2, T_range=(1, 8), T_adapt=32)
    raise ValueError(name)


def lm_loss(m, x, y, wt):
    """Next-byte cross-entropy, weighted per byte (answers of problems weigh more). The hybrid
    runs a random number of core iterations T ~ U{T_range} in training."""
    if isinstance(m, TesseraLM4):
        lg = m(x, T=int(torch.randint(m.T_range[0], m.T_range[1] + 1, ())))
    else:
        lg = m(x)
    ce = F.cross_entropy(lg.reshape(-1, VOCAB), y.reshape(-1), reduction="none")
    return (ce * wt.reshape(-1)).sum() / wt.sum()


INIT = {  # language models pretrained on enwik8 in round 2 (experiments/exp_lm2.py, 4,370 steps)
    "gpt": "lm2_gpt_long.pt", "gpt-cot": "lm2_gpt_long.pt", "gpt8": "lm2_gpt_long.pt",
    "rules4": "lm2_rules4_long.pt", "hybrid": "lm2_tessera4_long.pt",
}


def init_pretrained(name, m):
    sd = torch.load(os.path.join(CKPT, INIT[name]))
    if name == "gpt8":   # depth up-scaling: each pretrained layer appears twice, the copy's outputs zeroed
        sd = {(f"blocks.{2 * int(k.split('.')[1]) + r}." + k.split(".", 2)[2] if k.startswith("blocks.") else k):
              (torch.zeros_like(v) if r and k.split(".", 2)[2].startswith(("proj.", "mlp.2.")) else v)
              for k, v in sd.items() for r in ((0, 1) if k.startswith("blocks.") else (0,))}
    m.load_state_dict(sd)


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------

@torch.no_grad()
def problem_accuracy(m, items, T=None, eps=None, B=16):
    """Exact-match accuracy over problems (every answer byte is the arg-max, given the correct
    earlier bytes, i.e. greedy decoding gets the whole answer right); for adaptive settling,
    the mean number of core iterations at the answer bytes; and the mean cost per problem in
    block applications (the problem's bytes and its generated answer bytes)."""
    m.eval()
    right, iters, n_iters, cost = 0, 0.0, 0, 0.0
    depth = len(m.blocks) if hasattr(m, "blocks") else None
    for i in range(0, len(items), B):
        chunk = items[i:i + B]
        w = torch.tensor([list(c[0]) for c in chunk])
        x = w[:, :CTX]
        used = None
        if eps is not None:
            logp, used = m.adaptive(x, eps, T_max=max(HYBRID_T))
        elif isinstance(m, TesseraLM4):
            logp = m(x, T=T)
        else:
            logp = m(x)
        pred = logp.argmax(-1)
        for j, (_, spans, start) in enumerate(chunk):
            for p, ans, _ in spans:
                ok = all(int(pred[j, p - 1 + k]) == ord(ch) for k, ch in enumerate(ans))
                right += ok
                lo, hi = start, p - 1 + len(ans)            # the byte positions that are run
                if used is not None:
                    iters += float(used[j, p - 1:p - 1 + len(ans)].mean())
                    n_iters += 1
                    cost += float((2 + used[j, lo:hi]).sum())
                elif isinstance(m, TesseraLM4):
                    cost += (2 + T) * (hi - lo)
                else:
                    cost += depth * (hi - lo)
    m.train()
    return right / len(items), (iters / n_iters if n_iters else None), cost / len(items)


def problem_curves(m, n_per=200, quick=False):
    """Accuracy against chain hops and against number of digits (several settings for the hybrid)."""
    settings = [("default", None, None)]
    if isinstance(m, TesseraLM4):
        settings = [(f"T{T}", T, None) for T in HYBRID_T] + [(f"eps{e}", None, e) for e in ADAPT_EPS]
        if quick:
            settings = [("T8", 8, None)]
    hops = [h for h in EVAL_HOPS if h <= TRAIN_HOPS] if quick else EVAL_HOPS
    digits = [d for d in EVAL_DIGITS if d <= TRAIN_DIGITS] if quick else EVAL_DIGITS
    res = {}
    for name, T, eps in settings:
        res[name] = {"chain": {}, "add": {}}
        for h in hops:
            acc, it, cost = problem_accuracy(m, eval_set("chain", h, n_per, 1000 + h), T=T, eps=eps)
            res[name]["chain"][h] = dict(acc=acc, iters=it, cost=cost)
        for d in digits:
            acc, it, cost = problem_accuracy(m, eval_set("add", d, n_per, 2000 + d), T=T, eps=eps)
            res[name]["add"][d] = dict(acc=acc, iters=it, cost=cost)
    return res


@torch.no_grad()
def text_adaptive(m, data, max_chars, eps_list):
    """Text BPC when every byte iterates the core until its state settles, and the mean number
    of core iterations per byte (the hybrid's cost on ordinary text)."""
    m.eval()
    out = []
    for eps in eps_list:
        tot, n, used = 0.0, 0, 0.0
        for x, y, lo in windows(data, max_chars=max_chars):
            logp, u = m.adaptive(x, eps, T_max=max(HYBRID_T))
            a, b, keep = score(logp, y, lo)
            tot, n, used = tot + a, n + b, used + (u * keep).sum().item()
        out.append(dict(eps=eps, bpc=tot / n / math.log(2), iters=used / n))
    m.train()
    return out


def summary(curves, key):
    c = curves[key]
    ch = lambda lo, hi: sum(v["acc"] for h, v in c["chain"].items() if lo <= h <= hi) / max(
        1, sum(1 for h in c["chain"] if lo <= h <= hi))
    ad = lambda lo, hi: sum(v["acc"] for h, v in c["add"].items() if lo <= h <= hi) / max(
        1, sum(1 for h in c["add"] if lo <= h <= hi))
    return (f"chains <=8 hops {ch(1, 8):.2f}, >8 hops {ch(9, 99):.2f} | "
            f"addition <=8 digits {ad(1, 8):.2f}, >8 digits {ad(9, 99):.2f}")


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------

def train(name, steps, log, data, B=32, n_prob=16, ans_w=10.0, seed=0, resume=None, lr=3e-4,
          pretrained=True):
    seed_all(seed)
    tr = data["train"]
    m = make(name)
    if pretrained:
        init_pretrained(name, m)
    gen = torch.Generator().manual_seed(seed)
    prng = random.Random(seed)

    def batch():
        ix = torch.randint(0, len(tr) - CTX - 1, (B - n_prob,), generator=gen)
        rows = [tr[i:i + CTX + 1].long() for i in ix]
        masks = [torch.zeros(CTX + 1, dtype=torch.bool) for _ in ix]
        for _ in range(n_prob):
            w, mask = problem_window(prng)
            rows.append(torch.tensor(list(w)))
            masks.append(mask)
        w, mask = torch.stack(rows), torch.stack(masks)
        wt = 1.0 + (ans_w - 1.0) * mask[:, 1:].float()     # weight of each target byte
        return w[:, :CTX], w[:, 1:], wt

    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.95))
    start, t_prev = 0, 0.0
    if resume and os.path.exists(resume):
        ck = torch.load(resume, weights_only=False)
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"])
        prng.setstate(ck["prng"])
        torch.set_rng_state(ck["torch_rng"])
        start, t_prev = ck["it"] + 1, ck["elapsed"]
        log(f"resumed at it {start} of {steps}")
    else:
        log(f"{name}: {sum(p.numel() for p in m.parameters()) / 1e6:.2f}M params, "
            f"{flops_per_char(m) / 1e6:.1f} MFLOP/byte at its default depth, {steps} steps, "
            f"{'from the enwik8 model ' + INIT[name] if pretrained else 'from scratch'}")
    t0, last_save = time.time() - t_prev, time.time()
    every = max(100, steps // 10)
    for it in range(start, steps):
        for g in opt.param_groups:
            g["lr"] = cosine_lr(it, steps, lr, warmup=100)
        x, y, wt = batch()
        loss = lm_loss(m, x, y, wt)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if it % every == 0 or it == steps - 1:
            v = bpc(m, data["valid"], max_chars=100_000)
            c = problem_curves(m, n_per=40, quick=True)
            log(f"it {it} loss {loss.item() / math.log(2):.3f} | valid(100k) {v:.4f} bpc | "
                f"{summary(c, next(iter(c)))}  [{time.time() - t0:.0f}s]")
        if resume and (time.time() - last_save > 300 or it % every == 0 or it == steps - 1):
            torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), gen=gen.get_state(),
                            prng=prng.getstate(), torch_rng=torch.get_rng_state(), it=it,
                            elapsed=time.time() - t0), resume + ".tmp")
            os.replace(resume + ".tmp", resume)             # every 5 minutes: machines get recycled
            last_save = time.time()
    return m, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["gpt", "gpt8", "rules4", "hybrid", "gpt-cot"])
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--scratch", action="store_true", help="train from scratch instead of from the "
                    "round-2 enwik8 language models")
    ap.add_argument("--ans_w", type=float, default=10.0, help="loss weight of answer bytes")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--n_prob", type=int, default=16, help="problem windows per batch of 32")
    ap.add_argument("--n_eval", type=int, default=200, help="test problems per length")
    ap.add_argument("--eval_only", action="store_true")
    args = ap.parse_args()
    global COT
    COT = args.model.endswith("-cot")
    torch.set_num_threads(args.threads)
    name = f"lm3_{args.model}{args.tag}"
    log = Logger(name)
    data = load_enwik8()
    if args.eval_only:
        m = make(args.model)
        m.load_state_dict(torch.load(f"{CKPT}/{name}.pt"))
        res = dict(model=args.model)
    else:
        resume = f"{CKPT}/resume_{name}.pt"
        m, secs = train(args.model, args.steps, log, data, n_prob=args.n_prob, ans_w=args.ans_w,
                        resume=resume, pretrained=not args.scratch)
        torch.save(m.state_dict(), f"{CKPT}/{name}.pt")
        os.remove(resume)
        res = dict(model=args.model, params=sum(p.numel() for p in m.parameters()), steps=args.steps,
                   n_prob=args.n_prob, ans_w=args.ans_w, pretrained=not args.scratch,
                   train_seconds=secs, flops_per_byte=flops_per_char(m))
    if isinstance(m, TesseraLM4):
        res["flops_fixed_part"] = flops_per_char(m, T=0)
        res["flops_per_iteration"] = flops_per_char(m, T=1) - flops_per_char(m, T=0)
        res["text_test_bpc"] = {T: bpc(m, data["test"], max_chars=500_000, T=T) for T in (2, 4, 8)}
        res["text_200k_fixed"] = {T: bpc(m, data["test"], max_chars=200_000, T=T) for T in (1, 2, 4, 8)}
        res["text_200k_adaptive"] = text_adaptive(m, data["test"], 200_000, ADAPT_EPS)
    else:
        res["text_test_bpc"] = bpc(m, data["test"], max_chars=500_000)
        res["text_200k"] = bpc(m, data["test"], max_chars=200_000)
    res["block_flops"] = BLOCK_FLOPS
    log(f"text test (500k bytes): {res['text_test_bpc']}")
    res["curves"] = problem_curves(m, n_per=args.n_eval)
    for k in res["curves"]:
        log(f"{k}: {summary(res['curves'], k)}")
    save_json(f"{name}.json", res)


if __name__ == "__main__":
    main()
