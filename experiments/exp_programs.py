"""Experiment 3: evaluating programs whose statements refer to each other by name.

    v_17 = 4            v_3 = v_17 * 7        v_9 = v_3 + 2   ...   (all mod 10)

Statements are SHUFFLED and names are random per problem, so a model must find each
definition by content (name matching) and resolve chains of references - multi-hop
reasoning of the kind language models do in context. Train on <= 16 statements
(dependency depth <= 15). Test on up to 1024 statements with chains up to 1023 deep.

Models: Tessera with content-addressed pointers, and a set transformer (6 layers).

Usage: python -m experiments.exp_programs [--quick]
"""
from __future__ import annotations

import argparse
import math
import random

import torch
import torch.nn as nn

from experiments.common import (CKPT, Logger, harden_schedule, save_json, seed_all, train_supervised,
                                train_tessera)
from experiments.exp_addition import write_schedule
from tessera.baselines import Transformer
from tessera.core import Pointer, Tessera, certified_answer, settle_dense, settle_reactive
from tessera.tasks import ID_TABLE, program_batch

TRAIN_N = (2, 16)
DISTS = {
    "mixed": dict(p_chain=0.5, p_const=0.1),     # the training distribution
    "deep": dict(p_chain=0.9, p_const=0.02),
    "chain": dict(p_chain=1.0, p_const=0.0),     # one chain through every statement
}


class Addresser(nn.Module):
    """Content addressing: score(i -> j) = beta * <W name(ref_i), W name(var_j)>.
    Computed ONCE per problem from the static input; the links never change while the
    workspace settles."""

    def __init__(self, d_id=64, d_k=64):
        super().__init__()
        self.W = nn.Linear(d_id, d_k, bias=False)
        self.log_beta = nn.Parameter(torch.tensor(math.log(5.0)))

    def forward(self, var_id, ref_id):
        k = self.W(ID_TABLE[var_id])
        q = self.W(ID_TABLE[ref_id])
        scores = torch.bmm(q, k.transpose(1, 2)) * self.log_beta.exp()
        return scores.softmax(-1), scores.argmax(-1)


class ProgramTessera(Tessera):
    def __init__(self, quantize=True):
        # final recipe: no write gate (both the discrete model and its continuous twin)
        super().__init__(40, 10, 2, state_dim=16, width=48, hidden=128, quantize=quantize, gated=False)
        self.addr = Addresser()

    def topology(self, b, hard):
        attn, ptr = self.addr(b["var_id"], b["ref_id"])
        return Pointer(ptr, None if hard else attn), ptr

    def flops_addressing(self, n):
        return 2 * n * 64 * 64 + 2 * n * n * 64


def train_tessera_programs(steps, log, seed=0, quantize=True):
    seed_all(seed)
    model = ProgramTessera(quantize)

    def sample(it):
        n = random.randint(*TRAIN_N)
        b = program_batch(128, n, **DISTS["mixed"])
        topo, _ = model.topology(b, hard=False)
        need = int(b["depth"].max()) + 3          # one hop per step, plus slack
        T = random.randint(need, 3 * need + 10)
        return b["x"], topo, b["y"], T, dict(k_grad=min(T, 32), sup_from=need)

    def ev():
        model.eval()
        r = eval_tessera(model, [16, 64], "mixed", n_samples=200)
        model.train()
        return " | ".join(f"n{k}: acc {v['acc']:.3f} halt {v['halt_rate']:.2f} addr {v['addr_acc']:.3f}"
                          for k, v in r.items())

    alpha = harden_schedule(steps) if quantize else None
    train_tessera(model, sample, steps, lr=1e-3, log=log, eval_fn=ev, eval_every=500,
                  settle_w=(lambda it: 1.0 if alpha(it) > 0 else 0.0) if quantize else 0.0, write_w=0.0,
                  select_fn=lambda: validation_score(model), alpha_fn=alpha)
    return model


@torch.no_grad()
def validation_score(model):
    """In-distribution only (12-16 statements, training mix): accuracy + 0.5 x certified."""
    g = torch.Generator().manual_seed(99)
    acc, cert = [], []
    for n in (12, 16):
        b = program_batch(200, n, gen=g, **DISTS["mixed"])
        topo, _ = model.topology(b, hard=True)
        e = model.embed(b["x"])
        if model.quantize:
            r = settle_dense(model, e, topo, 3 * n + 20)
            pred, c = certified_answer(model, e, topo, r)
        else:
            r = settle_dense(model, e, topo, 3 * n + 20, tol=1e-3)
            pred, c = model.readout(e, r.state).argmax(-1), r.halted
        acc.append((pred == b["y"]).all(-1).float())
        cert.append(c.float())
    return torch.cat(acc).mean().item() + 0.5 * torch.cat(cert).mean().item()


@torch.no_grad()
def eval_tessera(model, ns, dist, n_samples=200, reactive=True):
    out = {}
    for n in ns:
        accs, halts, steps, upd, depths, addr = [], [], [], [], [], []
        left = n_samples
        while left > 0:
            B = min(100, left, max(1, 40_000 // n))
            left -= B
            b = program_batch(B, n, **DISTS[dist])
            topo, ptr = model.topology(b, hard=True)
            e = model.embed(b["x"])
            max_steps = 2 * n + 50
            if reactive and model.quantize:
                r = settle_reactive(model, e, topo, max_steps)
            else:
                r = settle_dense(model, e, topo, max_steps, tol=0.0 if model.quantize else 1e-3)
            if model.quantize:
                pred, cert = certified_answer(model, e, topo, r)
            else:
                pred, cert = model.readout(e, r.state).argmax(-1), r.halted
            accs.append((pred == b["y"]).all(-1).float())
            halts.append(cert.float())
            steps.append(torch.where(r.halted, r.steps, torch.full_like(r.steps, max_steps)).float())
            upd.append(r.updates.float())
            depths.append(b["depth"].max(-1).values.float())
            addr.append((ptr == b["ptr"]).float().mean(-1))
        acc, halt, stp, up, dp, ad = map(torch.cat, (accs, halts, steps, upd, depths, addr))
        out[n] = dict(acc=acc.mean().item(), halt_rate=halt.mean().item(), addr_acc=ad.mean().item(),
                      steps_mean=stp.mean().item(), depth_mean=dp.mean().item(),
                      depth_max=dp.max().item(), updates_per_cell=(up / n).mean().item(),
                      dense_updates_per_cell=stp.mean().item(),
                      flops_per_problem=(up.mean() * model.flops_per_update()
                                         + n * model.flops_per_readout()
                                         + model.flops_addressing(n)).item(),
                      _steps=stp.tolist()[:200], _depth=dp.tolist()[:200])
    return out


class SetTransformer(nn.Module):
    def __init__(self, L=6):
        super().__init__()
        self.tf = Transformer(40, 10, d=128, L=L, h=4, ff=512, causal=False, rope=False)
        self.var = nn.Linear(64, 128, bias=False)
        self.ref = nn.Linear(64, 128, bias=False)

    def forward(self, b):
        # names are rescaled to unit-variance components so that, after projection, they
        # enter at the same scale as the token embeddings (at 1/8 scale the attention
        # could barely see them and training never got off the ground)
        extra = self.var(8 * ID_TABLE[b["var_id"]]) + self.ref(8 * ID_TABLE[b["ref_id"]])
        return self.tf(b["x"], extra=extra)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def train_transformer(steps, log, seed=0, L=6):
    seed_all(seed)
    model = SetTransformer(L)

    def sample(it):
        n = random.randint(*TRAIN_N)
        b = program_batch(128, n, **DISTS["mixed"])
        return (lambda: model(b)), b["y"], None

    def ev():
        model.eval()
        r = eval_transformer(model, [16, 64], "mixed", n_samples=200)
        model.train()
        return " | ".join(f"n{k}: acc {v['acc']:.3f}" for k, v in r.items())

    train_supervised(model, sample, steps, lr=5e-4, log=log, eval_fn=ev, eval_every=500)
    return model


@torch.no_grad()
def eval_transformer(model, ns, dist, n_samples=200):
    out = {}
    for n in ns:
        accs, left, depths = [], n_samples, []
        while left > 0:
            B = min(100, left, max(1, 20_000 // n))
            left -= B
            b = program_batch(B, n, **DISTS[dist])
            accs.append((model(b).argmax(-1) == b["y"]).all(-1).float())
            depths.append(b["depth"].max(-1).values.float())
        out[n] = dict(acc=torch.cat(accs).mean().item(), depth_mean=torch.cat(depths).mean().item(),
                      flops_per_problem=model.tf.flops(n))
    return out


@torch.no_grad()
def accuracy_by_depth(model, is_tessera, n=64, samples=2000):
    """Per-statement accuracy as a function of that statement's dependency depth."""
    torch.manual_seed(11)
    hit = torch.zeros(n)
    tot = torch.zeros(n)
    left = samples
    while left > 0:
        B = min(100, left)
        left -= B
        b = program_batch(B, n, **DISTS["deep"])
        if is_tessera:
            topo, _ = model.topology(b, hard=True)
            e = model.embed(b["x"])
            r = settle_reactive(model, e, topo, 2 * n + 50)
            pred = model.readout(e, r.state).argmax(-1)
        else:
            pred = model(b).argmax(-1)
        ok = (pred == b["y"]).float()
        d = b["depth"]
        hit.index_add_(0, d.flatten(), ok.flatten())
        tot.index_add_(0, d.flatten(), torch.ones_like(ok.flatten()))
    return {int(k): (hit[k] / tot[k]).item() for k in range(n) if tot[k] >= 20}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    q = args.quick
    torch.set_num_threads(args.threads)
    log = Logger("programs")
    steps = 500 if q else 4000
    ns = [16, 64, 256, 1024] if not q else [16, 64]
    only = set(args.only.split(",")) if args.only else {"tessera", "cont", "tf"}

    if "tessera" in only:
        log("== Tessera (pointer topology)")
        m = train_tessera_programs(steps, log)
        torch.save(m.state_dict(), f"{CKPT}/programs_tessera.pt")
        m.eval()
        r = {"params": m.n_params(), "flops_per_update": m.flops_per_update()}
        for dist in DISTS:
            r[dist] = eval_tessera(m, ns, dist, n_samples=200 if not q else 50)
        r["by_depth"] = accuracy_by_depth(m, True)
        save_json("programs_tessera.json", r)
        log("tessera", {d: {k: v["acc"] for k, v in r[d].items()} for d in DISTS})

    if "cont" in only:
        log("== Pointer model, continuous state (ablation: no quantiser, no gate, no settle/write losses)")
        m = train_tessera_programs(steps, log, quantize=False)
        torch.save(m.state_dict(), f"{CKPT}/programs_continuous.pt")
        m.eval()
        r = {"params": m.n_params()}
        for dist in DISTS:
            r[dist] = eval_tessera(m, [n for n in ns if n <= 256], dist, n_samples=200 if not q else 50,
                                   reactive=False)
        save_json("programs_continuous.json", r)
        log("continuous", {d: {k: v["acc"] for k, v in r[d].items()} for d in DISTS})

    if "tf" in only:
        log("== Set transformer (6 layers)")
        m = train_transformer(steps if q else 6000, log)
        torch.save(m.state_dict(), f"{CKPT}/programs_transformer.pt")
        m.eval()
        r = {"params": m.n_params()}
        for dist in DISTS:
            r[dist] = eval_transformer(m, ns, dist, n_samples=200 if not q else 50)
        r["by_depth"] = accuracy_by_depth(m, False)
        save_json("programs_transformer.json", r)
        log("transformer", {d: {k: v["acc"] for k, v in r[d].items()} for d in DISTS})


if __name__ == "__main__":
    main()
