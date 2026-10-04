"""Shared helpers for experiments: training loops, evaluation, result I/O."""
from __future__ import annotations

import json
import os
import random
import time

import torch
import torch.nn.functional as F

from tessera.core import cosine_lr, settle_dense, settle_reactive, unroll_loss

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
CKPT = os.path.join(ROOT, "checkpoints")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(CKPT, exist_ok=True)


def seed_all(s: int):
    torch.manual_seed(s)
    random.seed(s)


def save_json(name: str, obj):
    with open(os.path.join(RESULTS, name), "w") as f:
        json.dump(obj, f, indent=2)


def load_json(name: str):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


class Logger:
    def __init__(self, name):
        self.t0 = time.time()
        self.f = open(os.path.join(RESULTS, f"{name}.log"), "a")

    def __call__(self, *a):
        msg = " ".join(str(x) for x in a) + f"  [{time.time() - self.t0:.0f}s]"
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


def harden_schedule(steps, start=0.4, end=0.7):
    """Discretisation curriculum: continuous state until `start`, then blend linearly into
    the exact discrete state by `end`, discrete afterwards (train continuous, settle discrete)."""
    def a(it):
        p = it / steps
        return 0.0 if p < start else (1.0 if p >= end else (p - start) / (end - start))
    return a


def train_tessera(model, sample, steps, lr=2e-3, log=None, eval_fn=None, eval_every=500,
                  clip=1.0, select_fn=None, select_every=250, alpha_fn=None, **loss_kw):
    """`sample(it)` -> (input_codes, topo, y, T, extra_loss_kwargs).

    Any loss weight may be given as a function of the iteration (a schedule).
    `select_fn()` -> score on IN-DISTRIBUTION validation data; the best-scoring weights
    are restored at the end (discrete dynamics can have late training instabilities).
    """
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    best = (-float("inf"), None, -1)
    for it in range(steps):
        for g in opt.param_groups:
            g["lr"] = cosine_lr(it, steps, lr)
        if alpha_fn is not None:
            model.alpha = alpha_fn(it)
        x, topo, y, T, kw = sample(it)
        lk = {k: (v(it) if callable(v) else v) for k, v in {**loss_kw, **kw}.items()}
        loss, st = unroll_loss(model, model.embed(x), topo, y, T, **lk)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        if log and (it % eval_every == 0 or it == steps - 1):
            extra = eval_fn() if eval_fn else ""
            log(f"it {it} loss {st['loss']:.4f} seq {st['seq_acc']:.3f} move {st['move']:.5f} "
                f"write {st['write']:.3f} alpha {getattr(model, 'alpha', 1.0):.2f} {extra}")
        ready = it >= steps // 4 and getattr(model, "alpha", 1.0) >= 1.0
        if select_fn is not None and ready and (it % select_every == 0 or it == steps - 1):
            model.eval()
            score = select_fn()
            model.train()
            if score >= best[0]:          # ties -> the later (more trained) weights
                best = (score, {k: v.detach().clone() for k, v in model.state_dict().items()}, it)
    if best[1] is not None:
        model.load_state_dict(best[1])
        if log:
            log(f"selected weights from it {best[2]} (validation score {best[0]:.4f})")
    return model


def train_supervised(model, sample, steps, lr=1e-3, log=None, eval_fn=None, eval_every=500,
                     clip=1.0, wd=0.01):
    """Plain supervised training for baselines. `sample(it)` -> (forward_fn, y, mask|None)."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    for it in range(steps):
        for g in opt.param_groups:
            g["lr"] = cosine_lr(it, steps, lr)
        fwd, y, mask = sample(it)
        logits = fwd()
        l = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none")
        if mask is not None:
            m = mask.reshape(-1).float()
            loss = (l * m).sum() / m.sum()
        else:
            loss = l.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        if log and (it % eval_every == 0 or it == steps - 1):
            extra = eval_fn() if eval_fn else ""
            log(f"it {it} loss {loss.item():.4f} {extra}")
    return model
