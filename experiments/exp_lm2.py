"""Language, round 2: enwik8 (byte level), a redesigned Tessera-LM, and per-token adaptive settling.

Data: enwik8 (the first 10^8 bytes of a 2006 English Wikipedia dump; standard 90M / 5M / 5M
split, md5 a1fa5ffddb56f4953e226637dabbb36a), read as bytes (vocabulary 256). Metric: bits
per character, every byte scored with >= 128 bytes of context.

Models (all run side by side with one CPU thread each, for the same number of minutes):
  gpt        causal transformer, 4 layers, d=256 (pre-LN, RoPE)
  tessera1   the round-1 Tessera-LM: tanh state REPLACED at every step by a rule that reads a
             causal window of 4 cells + one attention link (T=4)
  tessera2   redesigned: the state is a residual stream that the ONE shared rule keeps
             refining - s <- s + link(LN s) + window(LN s); s <- s + MLP(LN s) - applied
             T=6 times, i.e. 6 applications of one transformer-sized block (1/4 of gpt's
             parameters per block, 1.5x its FLOPs). Every iteration is read out and
             supervised ("deep stability supervision"), so a prediction is usable after
             any iteration and can settle.
  tessera2-final   ablation: tessera2 supervised at the last iteration only

Adaptive settling (evaluation only): every byte keeps iterating until its own predicted
distribution stops changing (KL(p_t || p_{t-1}) < eps); then its state is frozen (later
bytes still read it). We report BPC against the mean number of rule applications per byte,
next to the same model run for a fixed number of iterations.

Usage: python -m experiments.exp_lm2 --model gpt|tessera1|tessera2|tessera2-final --minutes 30
"""
from __future__ import annotations

import argparse
import math
import os
import time
import zipfile

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.common import CKPT, Logger, cosine_lr, save_json, seed_all
from experiments.exp_lm import CausalLinkAttention, TesseraLM
from tessera.baselines import Transformer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data_ext", "enwik8")
CTX = 256
VOCAB = 256


def load_enwik8():
    p = os.path.join(DATA, "enwik8")
    if not os.path.exists(p):
        with zipfile.ZipFile(os.path.join(DATA, "enwik8.zip")) as z:
            z.extract("enwik8", DATA)
    with open(p, "rb") as f:
        d = torch.frombuffer(bytearray(f.read()), dtype=torch.uint8)
    assert d.numel() == 100_000_000
    n = 90_000_000
    return {"train": d[:n], "valid": d[n:n + 5_000_000], "test": d[n + 5_000_000:]}


# --------------------------------------------------------------------------------------
# The Library: knowledge outside the rule (docs/TESSERA.md 4.5)
# --------------------------------------------------------------------------------------

class Library(nn.Module):
    """Hashed n-gram memory: every byte looks up the n-grams that END at it (n in ns) in large
    tables and adds the projected entries to its embedding. Parameters without multiply-adds
    (except a small projection per table); the same Library is given to every model it is
    tested with."""

    P = 2_147_483_647

    def __init__(self, w=256, dim=64, rows=2 ** 17, ns=(2, 3, 4, 6), seed=1234):
        super().__init__()
        self.ns, self.rows = ns, rows
        self.tables = nn.ModuleList(nn.Embedding(rows, dim, sparse=True) for _ in ns)   # lazy (sparse) Adam
        for t in self.tables:
            nn.init.normal_(t.weight, std=1.0)
        self.proj = nn.ModuleList(nn.Linear(dim, w, bias=False) for _ in ns)
        for pr in self.proj:
            nn.init.normal_(pr.weight, std=(1.0 / (dim * len(ns))) ** 0.5)
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("mult", torch.randint(1 << 20, 1 << 30, (len(ns),), generator=g) * 2 + 1,
                             persistent=False)

    def index(self, x, n, i):
        L, m = x.shape[1], max(self.ns)
        xp = F.pad(x + 1, (m - 1, 0))                   # 0 marks "before the start"
        h = torch.zeros_like(x)
        for k in range(n):                              # polynomial hash of x[t-n+1 .. t]
            h = (h * 257 + xp[:, m - 1 - k: m - 1 - k + L]) % self.P
        return (h * self.mult[i]) % self.P % self.rows

    def forward(self, x):
        return sum(pr(t(self.index(x, n, i))) for i, (n, t, pr) in enumerate(zip(self.ns, self.tables, self.proj)))

    def flops(self):
        return sum(2 * pr.weight.numel() for pr in self.proj)


class GPTLib(Transformer):
    """The transformer baseline with the Library added to its byte embedding."""

    def __init__(self, **kw):
        super().__init__(VOCAB, VOCAB, d=256, L=4, h=4, ff=1024, causal=True, rope=True)
        self.lib = Library(256, **kw)

    def forward(self, x):
        return super().forward(x, extra=self.lib(x))


# --------------------------------------------------------------------------------------
# Tessera-LM v2
# --------------------------------------------------------------------------------------

class TesseraLM2(nn.Module):
    """One shared rule, iterated over a residual state; every iteration is read out."""

    def __init__(self, vocab=VOCAB, w=256, ff=1024, window=4, heads=4, T=6, deep=True, conv=False,
                 T_range=None, lib=False):
        super().__init__()
        self.lib = Library(w) if lib else None
        self.w, self.T, self.window, self.deep, self.conv = w, T, window, deep, conv
        self.T_range = T_range                               # train with T ~ U{lo..hi} (final-only loss)
        self.embed = nn.Embedding(vocab, w)
        self.ln1, self.ln2, self.lnr = nn.LayerNorm(w), nn.LayerNorm(w), nn.LayerNorm(w)
        self.link = CausalLinkAttention(w, heads)
        if conv:   # the causal window as a depthwise convolution (current + previous cells)
            self.local = nn.Conv1d(w, w, window, groups=w)
        else:      # the causal window as a dense map of the previous cells
            self.local = nn.Linear((window - 1) * w, w)
        self.mlp = nn.Sequential(nn.Linear(w, ff), nn.GELU(), nn.Linear(ff, w))
        self.head = nn.Linear(w, vocab)

    def step(self, s):
        u = self.ln1(s)
        if self.conv:
            loc = self.local(F.pad(u.transpose(1, 2), (self.window - 1, 0))).transpose(1, 2)
        else:
            win = torch.cat([F.pad(u, (0, 0, k, 0))[:, :-k] for k in range(1, self.window)], -1)
            loc = self.local(win)
        s = s + self.link(u) + loc
        return s + self.mlp(self.ln2(s))

    def readout(self, s):
        return self.head(self.lnr(s))

    def inp(self, x):
        return self.embed(x) if self.lib is None else self.embed(x) + self.lib(x)

    def forward(self, x, T=None, all_steps=False):
        s = self.inp(x)
        outs = []
        for t in range(T or self.T):
            s = self.step(s)
            if all_steps:
                outs.append(self.readout(s))
        return outs if all_steps else self.readout(s)

    def loss(self, x, y):
        """Deep supervision: the mean CE over iterations, plus the final one again (so the
        final prediction carries half the weight)."""
        if self.T_range is not None and self.training:
            lg = self(x, T=int(torch.randint(self.T_range[0], self.T_range[1] + 1, ())))
            return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
        if not self.deep:
            lg = self(x)
            return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
        outs = self(x, all_steps=True)
        ce = [F.cross_entropy(o.reshape(-1, o.shape[-1]), y.reshape(-1)) for o in outs]
        return 0.5 * torch.stack(ce).mean() + 0.5 * ce[-1]

    @torch.no_grad()
    def adaptive(self, x, eps, T_max=None):
        """Per-byte settling: a byte stops when KL(p_t || p_{t-1}) < eps; its state is frozen.
        Returns final log-probs and the number of rule applications per byte."""
        T_max = T_max or self.T
        s = self.inp(x)
        active = torch.ones(x.shape, dtype=torch.bool)
        used = torch.zeros(x.shape)
        prev = None
        logp = None
        for t in range(T_max):
            new = self.step(s)
            s = torch.where(active.unsqueeze(-1), new, s)
            used += active.float()
            lp = F.log_softmax(self.readout(s), -1)
            logp = lp if logp is None else torch.where(active.unsqueeze(-1), lp, logp)
            if prev is not None:
                kl = (lp.exp() * (lp - prev)).sum(-1)
                active = active & (kl >= eps)
            prev = lp
            if not active.any():
                break
        return logp, used

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class Rule(nn.Module):
    """One application of a Tessera-LM rule: link + causal depthwise window, then an MLP."""

    def __init__(self, w=256, ff=1024, window=4, heads=4):
        super().__init__()
        self.window = window
        self.ln1, self.ln2 = nn.LayerNorm(w), nn.LayerNorm(w)
        self.link = CausalLinkAttention(w, heads)
        self.local = nn.Conv1d(w, w, window, groups=w)
        self.mlp = nn.Sequential(nn.Linear(w, ff), nn.GELU(), nn.Linear(ff, w))

    def forward(self, s):
        u = self.ln1(s)
        loc = self.local(F.pad(u.transpose(1, 2), (self.window - 1, 0))).transpose(1, 2)
        s = s + self.link(u) + loc
        return s + self.mlp(self.ln2(s))


class TesseraLM4(nn.Module):
    """Settle in the middle: an unshared encoding step, ONE shared rule iterated T times, an
    unshared decoding step. Trained with T ~ U{T_range} (mean T = 2, so 4 block applications per
    byte on average, like the 4-layer transformer). At inference a byte can stop iterating when
    its own state settles: ||s_t - s_t-1|| / ||s_t|| < eps."""

    def __init__(self, vocab=VOCAB, w=256, ff=1024, window=4, heads=4, T=2, T_range=(1, 3), T_adapt=4):
        super().__init__()
        self.w, self.T, self.T_range, self.T_adapt = w, T, T_range, T_adapt
        self.embed = nn.Embedding(vocab, w)
        self.pre, self.core, self.post = (Rule(w, ff, window, heads) for _ in range(3))
        self.lnr = nn.LayerNorm(w)
        self.head = nn.Linear(w, vocab)

    def forward(self, x, T=None):
        s = self.pre(self.embed(x))
        for _ in range(T or self.T):
            s = self.core(s)
        return self.head(self.lnr(self.post(s)))

    def loss(self, x, y):
        T = int(torch.randint(self.T_range[0], self.T_range[1] + 1, ())) if self.training else self.T
        lg = self(x, T=T)
        return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))

    @torch.no_grad()
    def adaptive(self, x, eps, T_max=None):
        """Per-byte settling of the shared core; returns log-probs and core iterations per byte."""
        s = self.pre(self.embed(x))
        active = torch.ones(x.shape, dtype=torch.bool)
        used = torch.zeros(x.shape)
        for t in range(T_max or self.T_adapt):
            new = self.core(s)
            change = (new - s).norm(dim=-1) / new.norm(dim=-1).clamp_min(1e-6)
            s = torch.where(active.unsqueeze(-1), new, s)
            used += active.float()
            active = active & (change >= eps)
            if not active.any():
                break
        return F.log_softmax(self.head(self.lnr(self.post(s))), -1), used


class RuleStack(nn.Module):
    """Control: L DIFFERENT rule blocks applied once each (no sharing, no iteration)."""

    def __init__(self, vocab=VOCAB, w=256, ff=1024, window=4, heads=4, L=4):
        super().__init__()
        self.w = w
        self.embed = nn.Embedding(vocab, w)
        self.blocks = nn.ModuleList(Rule(w, ff, window, heads) for _ in range(L))
        self.lnr = nn.LayerNorm(w)
        self.head = nn.Linear(w, vocab)

    def forward(self, x):
        s = self.embed(x)
        for b in self.blocks:
            s = b(s)
        return self.head(self.lnr(s))


def make(name):
    if name == "gpt":
        return Transformer(VOCAB, VOCAB, d=256, L=4, h=4, ff=1024, causal=True, rope=True)
    if name == "tessera1":
        return TesseraLM(VOCAB)
    if name == "tessera3":          # FLOP-matched to gpt: 4 applications of one gpt-sized block
        return TesseraLM2(T=4, deep=False, conv=True)
    if name == "gpt3":              # control: a 3-layer transformer
        return Transformer(VOCAB, VOCAB, d=256, L=3, h=4, ff=1024, causal=True, rope=True)
    if name == "rules4":            # control: 4 unshared rule blocks (tessera4's block, no sharing)
        return RuleStack()
    if name == "rules3":            # control: 3 unshared rule blocks (tessera4's parameters, no iteration)
        return RuleStack(L=3)
    if name == "gpt-lib":           # the transformer + the Library
        return GPTLib()
    if name == "tessera3-rand-lib": # the random-depth rule + the same Library
        return TesseraLM2(T=6, deep=False, conv=True, T_range=(2, 6), lib=True)
    if name == "tessera4":          # settle in the middle (unshared encode / decode steps)
        return TesseraLM4()
    if name == "tessera3-rand":     # same rule, trained at a random number of applications (2..6, mean 4)
        return TesseraLM2(T=6, deep=False, conv=True, T_range=(2, 6))
    return TesseraLM2(deep=(name == "tessera2"))


def lm_loss(m, x, y):
    if isinstance(m, (TesseraLM2, TesseraLM4)):
        return m.loss(x, y)
    lg = m(x)
    return F.cross_entropy(lg.reshape(-1, VOCAB), y.reshape(-1))


def flops_per_char(m, T=None):
    """Multiply-adds x2 per byte (weights + attention over CTX), excluding the embedding."""
    if isinstance(m, TesseraLM4):
        block = 2 * sum(p.numel() for n, p in m.core.named_parameters() if not n.startswith("ln")) + 4 * CTX * m.w
        return (2 + (m.T if T is None else T)) * block + 2 * m.head.weight.numel()
    if isinstance(m, RuleStack):
        block = 2 * sum(p.numel() for n, p in m.blocks[0].named_parameters() if not n.startswith("ln")) + 4 * CTX * m.w
        return len(m.blocks) * block + 2 * m.head.weight.numel()
    if isinstance(m, TesseraLM2):
        block = 2 * sum(p.numel() for n, p in m.named_parameters() if n.startswith(("link", "local", "mlp")))
        lib = m.lib.flops() if m.lib is not None else 0
        return (T or m.T) * (block + 4 * CTX * m.w) + 2 * m.head.weight.numel() + lib
    if isinstance(m, TesseraLM):
        per = 2 * sum(p.numel() for n, p in m.named_parameters() if n.startswith(("rule", "attn", "state_proj")))
        return m.T * (per + 4 * CTX * m.w) + 2 * sum(p.numel() for p in m.read.parameters())
    return m.flops(CTX) // CTX + (m.lib.flops() if isinstance(m, GPTLib) else 0)


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------

def windows(data, ctx=CTX, stride=128, max_chars=None, batch=16):
    if max_chars:
        data = data[:max_chars]
    data = data.long()
    starts = list(range(0, max(1, len(data) - ctx), stride))
    for i in range(0, len(starts), batch):
        ss = starts[i:i + batch]
        x = torch.stack([data[s:s + ctx] for s in ss])
        y = torch.stack([data[s + 1:s + ctx + 1] for s in ss])
        lo = torch.tensor([0 if s == 0 else ctx - stride for s in ss])
        yield x, y, lo


def score(logp, y, lo):
    """Sum of NLL (nats) and count over the scored positions of each window."""
    nll = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    keep = torch.arange(y.shape[1]).unsqueeze(0) >= lo.unsqueeze(1)
    return (nll * keep).sum().item(), keep.sum().item(), keep


@torch.no_grad()
def bpc(m, data, max_chars=None, T=None):
    m.eval()
    tot, n = 0.0, 0
    for x, y, lo in windows(data, max_chars=max_chars):
        lg = m(x, T=T) if isinstance(m, (TesseraLM2, TesseraLM4)) else m(x)
        a, b, _ = score(F.log_softmax(lg, -1), y, lo)
        tot, n = tot + a, n + b
    m.train()
    return tot / n / math.log(2)


@torch.no_grad()
def adaptive_curve(m, data, max_chars, eps_list, extra=0):
    """BPC vs mean rule applications: fixed T = 1..T_max (+extra, beyond training), and adaptive
    settling per eps (capped at T_max)."""
    m.eval()
    fixed = []
    for T in range(1, m.T + 1 + extra):
        fixed.append(dict(T=T, iters=T, bpc=bpc(m, data, max_chars, T=T)))
    m.eval()
    adapt = []
    for eps in eps_list:
        tot, n, used = 0.0, 0, 0.0
        for x, y, lo in windows(data, max_chars=max_chars):
            logp, u = m.adaptive(x, eps)
            a, b, keep = score(logp, y, lo)
            tot, n, used = tot + a, n + b, used + (u * keep).sum().item()
        adapt.append(dict(eps=eps, iters=used / n, bpc=tot / n / math.log(2)))
    m.train()
    return fixed, adapt


@torch.no_grad()
def generate(m, prompt: bytes, n=400, temp=0.7, seed=0, T=None):
    """Sample n bytes after the prompt (temperature sampling, CTX-byte sliding context)."""
    m.eval()
    g = torch.Generator().manual_seed(seed)
    seq = list(prompt) or [10]
    for _ in range(n):
        x = torch.tensor(seq[-CTX:]).unsqueeze(0)
        lg = m(x, T=T) if isinstance(m, (TesseraLM2, TesseraLM4)) else m(x)
        p = F.softmax(lg[0, -1] / temp, -1)
        seq.append(int(torch.multinomial(p, 1, generator=g)))
    m.train()
    return bytes(seq[len(prompt):]).decode("utf-8", errors="replace")


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------

def train(name, minutes, log, data, B=32, seed=0, resume=None, eval_chars=250_000, fixed_steps=None):
    seed_all(seed)
    tr = data["train"]
    m = make(name)
    lr = 1e-3 if name == "tessera1" else 6e-4
    gen = torch.Generator().manual_seed(seed)

    def batch():
        ix = torch.randint(0, len(tr) - CTX - 1, (B,), generator=gen)
        x = torch.stack([tr[i:i + CTX] for i in ix]).long()
        y = torch.stack([tr[i + 1:i + CTX + 1] for i in ix]).long()
        return x, y

    # Library tables have sparse gradients: they get lazy Adam (no weight decay); the rest AdamW
    sparse = [p for n, p in m.named_parameters() if n.startswith("lib.tables")]
    dense = [p for n, p in m.named_parameters() if not n.startswith("lib.tables")]

    def optimizers():
        o = torch.optim.AdamW(dense, lr=lr, weight_decay=0.1, betas=(0.9, 0.95))
        return o, (torch.optim.SparseAdam(sparse, lr=lr, betas=(0.9, 0.95)) if sparse else None)

    for k in range(8):                       # calibrate the step budget: 2 warm-up + 6 timed steps
        if k == 2:
            t = time.time()
        x, y = batch()
        m.zero_grad(set_to_none=True)
        lm_loss(m, x, y).backward()
    per_step = (time.time() - t) / 6
    steps = fixed_steps or max(50, int(minutes * 60 / per_step * 0.92))
    m.zero_grad(set_to_none=True)
    opt, opt_s = optimizers()
    best, start = (1e9, None, -1), 0
    if resume and os.path.exists(resume):
        ck = torch.load(resume, weights_only=False)
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if opt_s is not None:
            opt_s.load_state_dict(ck["opt_s"])
        gen.set_state(ck["gen"])
        best, start, steps, per_step = ck["best"], ck["it"] + 1, ck["steps"], ck["per_step"]
        log(f"resumed at it {start} of {steps}")
    else:
        log(f"{name}: {sum(p.numel() for p in m.parameters()) / 1e6:.2f}M params, "
            f"{flops_per_char(m) / 1e6:.1f} MFLOP/char, {per_step:.2f}s/step -> {steps} steps")
    t0 = time.time()
    every = max(100, steps // 8)
    for it in range(start, steps):
        for o in (opt, opt_s):
            for g in (o.param_groups if o is not None else []):
                g["lr"] = cosine_lr(it, steps, lr, warmup=100)
        x, y = batch()
        loss = lm_loss(m, x, y)
        m.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dense, 1.0)
        opt.step()
        if opt_s is not None:
            opt_s.step()
        if it % every == 0 or it == steps - 1:
            v = bpc(m, data["valid"], max_chars=eval_chars)
            log(f"it {it} loss {loss.item() / math.log(2):.3f} | valid({eval_chars // 1000}k) {v:.4f} bpc  "
                f"[{time.time() - t0:.0f}s]")
            if v <= best[0]:
                best = (v, {k: t.clone() for k, t in m.state_dict().items()}, it)
            if resume:
                torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), gen=gen.get_state(), best=best,
                                it=it, steps=steps, per_step=per_step,
                                opt_s=opt_s.state_dict() if opt_s is not None else None), resume + ".tmp")
                os.replace(resume + ".tmp", resume)
    m.load_state_dict(best[1])
    log(f"selected weights from it {best[2]} (valid {best[0]:.4f} bpc)")
    return m, steps, per_step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["gpt", "tessera1", "tessera2", "tessera2-final", "tessera3", "tessera3-rand",
                                                  "tessera4", "gpt3", "rules4", "rules3", "gpt-lib",
                                                  "tessera3-rand-lib"])
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=0, help="initialisation and batch-order seed")
    ap.add_argument("--test_chars", type=int, default=1_000_000)
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--extra_eval", action="store_true", help="add to an existing result: test BPC at "
                    "each depth on --test_chars bytes, and BPC on the 200k bytes used for the adaptive curves")
    ap.add_argument("--generate", default=None, metavar="TEXT", help="print a continuation of TEXT with the "
                    "trained checkpoint of --model/--tag, e.g. --model rules4 --tag _long --generate 'The '")
    ap.add_argument("--n", type=int, default=400, help="bytes to generate")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--T", type=int, default=None, help="iterations of the shared rule when generating")
    ap.add_argument("--steps", type=int, default=None, help="train for exactly this many steps "
                    "(instead of calibrating them to --minutes)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    name = f"lm2_{args.model}{args.tag}"
    if args.generate is not None:
        m = make(args.model)
        m.load_state_dict(torch.load(f"{CKPT}/{name}.pt"))
        print(args.generate + generate(m, args.generate.encode(), n=args.n, temp=args.temp, seed=args.seed,
                                       T=args.T))
        return
    log = Logger(name)
    data = load_enwik8()
    if args.extra_eval:
        import json
        res = json.load(open(os.path.join(ROOT, "results", f"{name}.json")))
        m = make(args.model)
        m.load_state_dict(torch.load(f"{CKPT}/{name}.pt"))
        res["bpc_200k"] = bpc(m, data["test"], max_chars=200_000)
        if isinstance(m, (TesseraLM2, TesseraLM4)):
            res["test_bpc_at_T"] = {T: bpc(m, data["test"], max_chars=args.test_chars, T=T)
                                    for T in range(max(1, m.T - 2), m.T + 1)}
        log(f"extra eval: 200k {res['bpc_200k']:.4f}; at T {res.get('test_bpc_at_T')}")
        save_json(f"{name}.json", res)
        return
    if args.eval_only:
        m = make(args.model)
        m.load_state_dict(torch.load(f"{CKPT}/{name}.pt"))
        res = dict(model=args.model)
    else:
        resume = f"{CKPT}/resume_{name}.pt"
        m, steps, per_step = train(args.model, args.minutes, log, data, resume=resume, fixed_steps=args.steps,
                                   seed=args.seed)
        torch.save(m.state_dict(), f"{CKPT}/{name}.pt")
        os.remove(resume)
        res = dict(model=args.model, seed=args.seed, params=sum(p.numel() for p in m.parameters()),
                   train_minutes=args.minutes,
                   steps=steps, sec_per_step=per_step, flops_per_char=flops_per_char(m))
    res["test_chars"] = args.test_chars
    res["test_bpc"] = bpc(m, data["test"], max_chars=args.test_chars)
    log(f"test ({args.test_chars} bytes): {res['test_bpc']:.4f} bpc")
    prompt = bytes(data["test"][200_000:200_256].tolist())
    res["sample_prompt"] = prompt.decode("utf-8", errors="replace")
    res["sample"] = generate(m, prompt)
    log(f"sample: {res['sample']!r}")
    if isinstance(m, TesseraLM2):
        fixed, adapt = adaptive_curve(m, data["test"], 200_000, [0.3, 0.1, 0.03, 0.01, 0.003],
                                      extra=2 if m.T_range or not m.deep else 0)
        res["fixed_T"], res["adaptive"] = fixed, adapt
        res["flops_per_iteration"] = flops_per_char(m, T=1) - 2 * m.head.weight.numel()
        log(f"fixed T: {fixed}")
        log(f"adaptive: {adapt}")
    if isinstance(m, TesseraLM4):    # adaptive: core iterations per byte, halting on the core state settling
        fixed, adapt = adaptive_curve(m, data["test"], 200_000, [0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01], extra=3)
        res["fixed_T"], res["adaptive"] = fixed, adapt
        res["flops_per_iteration"] = flops_per_char(m, T=1) - flops_per_char(m, T=0)
        res["flops_fixed_part"] = flops_per_char(m, T=0)
        log(f"fixed T: {fixed}")
        log(f"adaptive: {adapt}")
    save_json(f"{name}.json", res)


if __name__ == "__main__":
    main()
