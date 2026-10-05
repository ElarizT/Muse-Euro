"""Real-world benchmark: character-level language modelling on Penn Treebank.

Data: the standard PTB word-level splits (Mikolov; mirrored at github.com/wojzaremba/lstm),
read as a character stream (spaces kept, '\\n' as end of sentence). Metric: bits per
character (BPC) on the official test split, every character scored with >= 128 characters of
context. NOTE: classic "PTB-char" results use Mikolov's own character files; ours are derived
from the word-level files (same text, '<unk>' spelled out), so absolute numbers are close to
but not identical with that literature. All models here are scored identically.

Models (matched FLOPs per character - 7.4M for the transformer, 8.4M for Tessera - and the
SAME wall-clock training budget, run side by side with one CPU thread each):
  gpt          causal transformer (RoPE, pre-LN), 4 layers, d=256 (3.2M parameters)
  tessera-c    Tessera-LM, continuous states: one shared rule iterated T=4 times; each
               character cell reads its 4 most recent cells (incl. itself) plus one causal
               content-addressed link (attention over earlier cells) (1.1M parameters)
  tessera-d    the same, discrete states (continuous -> discrete curriculum)
  tessera-loc  ablation: local window only, no links

Usage: python -m experiments.exp_lm --model gpt|tessera-c|tessera-d|tessera-loc --minutes 40
"""
from __future__ import annotations

import argparse
import math
import os
import time
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.common import CKPT, Logger, cosine_lr, harden_schedule, save_json, seed_all
from tessera.baselines import Transformer, apply_rope, rope_cache
from tessera.core import ste_sign

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data_ext", "ptb")
URL = "https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.{}.txt"
CTX = 256


def load_ptb():
    os.makedirs(DATA, exist_ok=True)
    text = {}
    for split in ("train", "valid", "test"):
        p = os.path.join(DATA, f"ptb.{split}.txt")
        if not os.path.exists(p):
            urllib.request.urlretrieve(URL.format(split), p)
        with open(p) as f:
            text[split] = f.read()
    chars = sorted(set(text["train"]))
    stoi = {c: i for i, c in enumerate(chars)}
    enc = {k: torch.tensor([stoi[c] for c in v], dtype=torch.long) for k, v in text.items()}
    return enc, chars


# --------------------------------------------------------------------------------------
# Tessera-LM
# --------------------------------------------------------------------------------------

class CausalLinkAttention(nn.Module):
    """A content-addressed link to earlier cells (multi-head causal attention)."""

    def __init__(self, w, heads=4):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(w, 3 * w)
        self.out = nn.Linear(w, w)

    def forward(self, u):
        B, L, w = u.shape
        q, k, v = self.qkv(u).view(B, L, 3, self.h, w // self.h).permute(2, 0, 3, 1, 4)
        cos, sin = rope_cache(L, w // self.h)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(a.transpose(1, 2).reshape(B, L, w))


class TesseraLM(nn.Module):
    def __init__(self, vocab, D=192, w=192, hidden=448, window=4, T=4, links=True, quantize=False):
        super().__init__()
        self.D, self.w, self.window, self.T, self.links = D, w, window, T, links
        self.quantize, self.alpha = quantize, 1.0
        self.embed = nn.Embedding(vocab, w)
        self.state_proj = nn.Linear(D, w, bias=False)
        self.ln = nn.LayerNorm(w)
        self.attn = CausalLinkAttention(w) if links else None
        k_in = window * w + (w if links else 0)
        self.rule = nn.Sequential(nn.Linear(k_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                  nn.Linear(hidden, D))
        self.read = nn.Sequential(nn.Linear(D + w, hidden), nn.GELU(), nn.Linear(hidden, vocab))
        self.s0 = nn.Parameter(0.5 * torch.randn(D))

    def q(self, z):
        if not self.quantize:
            return torch.tanh(z)
        if self.alpha >= 1.0 or not self.training:
            return ste_sign(z)
        soft = torch.tanh(z)
        return soft + self.alpha * (ste_sign(z) - soft)

    def step(self, e, s):
        u = self.ln(e + self.state_proj(s))
        parts = [u] + [F.pad(u, (0, 0, k, 0))[:, :-k] for k in range(1, self.window)]   # causal window
        if self.links:
            parts.append(self.attn(u))
        return self.q(self.rule(torch.cat(parts, -1)))

    def forward(self, x, T=None):
        e = self.embed(x)
        s = self.q(self.s0).expand(x.shape[0], x.shape[1], -1)
        for _ in range(T or self.T):
            s = self.step(e, s)
        return self.read(torch.cat([s, e], -1))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def make(model, vocab):
    if model == "gpt":
        m = Transformer(vocab, vocab, d=256, L=4, h=4, ff=1024, causal=True, rope=True)
        m.forward_lm = lambda x: m(x)
        return m
    kw = dict(links=(model != "tessera-loc"), quantize=(model == "tessera-d"))
    return TesseraLM(vocab, **kw)


def logits_of(m, x):
    return m(x) if isinstance(m, TesseraLM) else m(x)


# --------------------------------------------------------------------------------------
# Training / evaluation
# --------------------------------------------------------------------------------------

@torch.no_grad()
def bpc(m, data, ctx=CTX, stride=128, max_chars=None, batch=16):
    """Every character is scored once, with >= ctx - stride characters of context."""
    m.eval()
    if max_chars:
        data = data[:max_chars]
    starts = list(range(0, max(1, len(data) - ctx), stride))
    nll, n = 0.0, 0
    for i in range(0, len(starts), batch):
        ss = starts[i:i + batch]
        x = torch.stack([data[s:s + ctx] for s in ss])
        y = torch.stack([data[s + 1:s + ctx + 1] for s in ss])
        lp = F.log_softmax(logits_of(m, x), -1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
        for j, s in enumerate(ss):
            lo = 0 if s == 0 else ctx - stride
            nll -= lp[j, lo:].sum().item()
            n += ctx - lo
    m.train()
    return nll / n / math.log(2)


def train(model_name, minutes, log, B=32, lr=None, seed=0, resume=None):
    """`resume`: training-state file written at every validation; a restarted run keeps its
    calibrated step budget and continues exactly where it stopped."""
    seed_all(seed)
    enc, chars = load_ptb()
    tr = enc["train"]
    m = make(model_name, len(chars))
    lr = lr or (6e-4 if model_name == "gpt" else 1e-3)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(seed)

    def batch():
        ix = torch.randint(0, len(tr) - CTX - 1, (B,), generator=gen)
        x = torch.stack([tr[i:i + CTX] for i in ix])
        y = torch.stack([tr[i + 1:i + CTX + 1] for i in ix])
        return x, y

    # calibrate: how many steps fit in the time budget? (2 warm-up steps, then 6 timed)
    for k in range(8):
        if k == 2:
            t = time.time()
        x, y = batch()
        loss = F.cross_entropy(logits_of(m, x).reshape(-1, len(chars)), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
    per_step = (time.time() - t) / 6
    steps = max(50, int(minutes * 60 / per_step * 0.92))
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.95))
    best = (1e9, None, -1)
    start = 0
    if resume and os.path.exists(resume):
        ck = torch.load(resume, weights_only=False)
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"])
        best, start, steps, per_step = ck["best"], ck["it"] + 1, ck["steps"], ck["per_step"]
        log(f"resumed at it {start} of {steps}")
    else:
        log(f"{model_name}: {m.n_params() / 1e6:.2f}M params, {per_step:.2f}s/step -> {steps} steps")
    alpha = harden_schedule(steps) if model_name == "tessera-d" else None
    t0 = time.time()
    for it in range(start, steps):
        for g in opt.param_groups:
            g["lr"] = cosine_lr(it, steps, lr, warmup=100)
        if alpha is not None:
            m.alpha = alpha(it)
        x, y = batch()
        loss = F.cross_entropy(logits_of(m, x).reshape(-1, len(chars)), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if it % 250 == 0 or it == steps - 1:
            v = bpc(m, enc["valid"], max_chars=60_000)
            log(f"it {it} train {loss.item() / math.log(2):.3f} bpc | valid(60k chars) {v:.3f} bpc  "
                f"[{time.time() - t0:.0f}s]")
            ready = alpha is None or m.alpha >= 1.0
            if ready and v <= best[0]:
                best = (v, {k: t.clone() for k, t in m.state_dict().items()}, it)
            if resume:
                torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), gen=gen.get_state(), best=best,
                                it=it, steps=steps, per_step=per_step), resume + ".tmp")
                os.replace(resume + ".tmp", resume)
    if best[1] is not None:
        m.load_state_dict(best[1])
        log(f"selected weights from it {best[2]} (valid {best[0]:.3f} bpc)")
    return m, enc, steps, per_step


def flops_per_char(m):
    if isinstance(m, TesseraLM):
        per_step = 2 * sum(p.numel() for n, p in m.named_parameters() if n.startswith(("rule", "attn", "state_proj")))
        return m.T * (per_step + (4 * CTX * m.w if m.links else 0)) + 2 * sum(p.numel() for p in m.read.parameters())
    return m.flops(CTX) // CTX


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["gpt", "tessera-c", "tessera-d", "tessera-loc"])
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    log = Logger(f"lm_{args.model}")
    resume = f"{CKPT}/resume_lm_{args.model}.pt"
    m, enc, steps, per_step = train(args.model, args.minutes, log, resume=resume)
    torch.save(m.state_dict(), f"{CKPT}/lm_{args.model}.pt")
    os.remove(resume)
    res = dict(model=args.model, params=m.n_params(), train_minutes=args.minutes, steps=steps,
               sec_per_step=per_step, flops_per_char=flops_per_char(m),
               valid_bpc=bpc(m, enc["valid"]), test_bpc=bpc(m, enc["test"]))
    log(res)
    save_json(f"lm_{args.model}.json", res)


if __name__ == "__main__":
    main()
