"""Experiment 2: maze solving on a 2-D grid.

Train on small perfect mazes (up to 6x6 rooms = 13x13 cells). Test on mazes up to
32x32 rooms (65x65 cells, ~25x more cells). Output: mark the unique start->goal path.

Models: Tessera-2D (discrete), Tessera-2D-continuous (ablation), and a fixed-depth
residual CNN with 20 layers (about 8x the parameters).

Usage: python -m experiments.exp_maze [--quick]
"""
from __future__ import annotations

import argparse
import random

import numpy as np
import torch

from experiments.common import (CKPT, Logger, harden_schedule, save_json, seed_all, train_supervised,
                                train_tessera)
from experiments.exp_addition import write_schedule
from tessera.baselines import DeepCNN
from tessera.core import Grid2D, Tessera, certified_answer, settle_dense, settle_reactive
from tessera.tasks import maze_batch

TRAIN_K = (2, 6)


def make_tessera(quantize=True):
    # final recipe: no write gate (both the discrete model and its continuous twin)
    return Tessera(4, 2, 9, state_dim=8, width=32, hidden=96, quantize=quantize, gated=False)


def train_tessera_maze(quantize, steps, log, seed=0):
    seed_all(seed)
    rng = np.random.default_rng(seed)
    model = make_tessera(quantize)

    alpha = harden_schedule(steps) if quantize else None

    def sample(it):
        k = random.randint(*TRAIN_K)
        x, y, st = maze_batch(32, k, rng, with_steps=True)
        H = 2 * k + 1
        need = int(st.max()) + 4             # dead-end filling would finish by then
        if alpha is None or alpha(it) == 0.0:
            # solve first: supervise the final steps of moderately long horizons
            T = random.randint(need, int(1.5 * need) + 8)
            return x, Grid2D(H, H), y, T, dict(k_grad=min(T, 24))
        # then settle: deep stability supervision over long horizons
        sup = 2 * need
        T = random.randint(sup, 2 * sup + 16)
        return x, Grid2D(H, H), y, T, dict(k_grad=min(T, 24), sup_from=sup)

    def ev():
        model.eval()
        r = eval_tessera(model, [6, 12], n_samples=64, reactive=False, rng=np.random.default_rng(99))
        model.train()
        return " | ".join(f"k{k}: acc {v['acc']:.3f} halt {v['halt_rate']:.2f}" for k, v in r.items())

    train_tessera(model, sample, steps, lr=1e-3, log=log, eval_fn=ev, eval_every=250,
                  settle_w=(lambda it: 1.0 if alpha(it) > 0 else 0.0) if quantize else 0.0, write_w=0.0,
                  select_fn=lambda: validation_score(model), alpha_fn=alpha)
    return model


@torch.no_grad()
def validation_score(model):
    """In-distribution only (5x5 and 6x6 rooms): exact accuracy + 0.5 x certified rate."""
    rng = np.random.default_rng(777)
    acc, cert = [], []
    for k in (5, 6):
        x, y, st = maze_batch(48, k, rng, with_steps=True)
        H = 2 * k + 1
        topo = Grid2D(H, H)
        e = model.embed(x)
        if model.quantize:
            r = settle_dense(model, e, topo, 3 * int(st.max()) + 40)
            pred, c = certified_answer(model, e, topo, r)
        else:
            r = settle_dense(model, e, topo, 3 * int(st.max()) + 40, tol=1e-3)
            pred, c = model.readout(e, r.state).argmax(-1), r.halted
        acc.append((pred == y).all(-1).float())
        cert.append(c.float())
    return torch.cat(acc).mean().item() + 0.5 * torch.cat(cert).mean().item()


@torch.no_grad()
def eval_tessera(model, ks, n_samples=100, reactive=True, rng=None, batch=32):
    rng = rng or np.random.default_rng(12345)
    out = {}
    for k in ks:
        H = 2 * k + 1
        topo = Grid2D(H, H)
        accs, halts, steps, upd, ref_steps = [], [], [], [], []
        left = n_samples
        while left > 0:
            B = min(batch, left)
            left -= B
            x, y, st = maze_batch(B, k, rng, with_steps=True)
            max_steps = 4 * int(st.max()) + 4 * H + 50
            e = model.embed(x)
            if reactive and model.quantize:
                r = settle_reactive(model, e, topo, max_steps)
            else:
                r = settle_dense(model, e, topo, max_steps, tol=0.0 if model.quantize else 1e-3)
            if model.quantize:
                pred, cert = certified_answer(model, e, topo, r)
            else:
                pred, cert = model.readout(e, r.state).argmax(-1), r.halted
            accs.append((pred == y).all(-1).float())
            halts.append(cert.float())
            steps.append(torch.where(r.halted, r.steps, torch.full_like(r.steps, max_steps)).float())
            upd.append(r.updates.float())
            ref_steps.append(st.float())
        cat = torch.cat
        acc, halt, stp, up, rs = map(cat, (accs, halts, steps, upd, ref_steps))
        n_cells = H * H
        out[k] = dict(cells=n_cells, acc=acc.mean().item(), halt_rate=halt.mean().item(),
                      steps_mean=stp.mean().item(), deadend_steps_mean=rs.mean().item(),
                      updates_per_cell=(up / n_cells).mean().item(),
                      dense_updates_per_cell=stp.mean().item(),
                      flops_per_problem=(up.mean() * model.flops_per_update()
                                         + n_cells * model.flops_per_readout()).item(),
                      acc_when_halted=(acc[halt > 0].mean().item() if (halt > 0).any() else None),
                      _steps=stp.tolist(), _ref=rs.tolist())
    return out


def train_cnn(steps, log, seed=0):
    seed_all(seed)
    rng = np.random.default_rng(seed)
    model = DeepCNN(4, 2, width=48, L=20)

    def sample(it):
        k = random.randint(*TRAIN_K)
        x, y = maze_batch(32, k, rng)
        H = 2 * k + 1
        return (lambda: model(x, H, H)), y, None

    def ev():
        model.eval()
        r = eval_cnn(model, [6, 12], n_samples=64, rng=np.random.default_rng(99))
        model.train()
        return " | ".join(f"k{k}: acc {v['acc']:.3f}" for k, v in r.items())

    train_supervised(model, sample, steps, lr=1e-3, log=log, eval_fn=ev, eval_every=250)
    return model


@torch.no_grad()
def eval_cnn(model, ks, n_samples=100, rng=None):
    rng = rng or np.random.default_rng(12345)
    out = {}
    for k in ks:
        H = 2 * k + 1
        accs, left = [], n_samples
        while left > 0:
            B = min(32, left)
            left -= B
            x, y = maze_batch(B, k, rng)
            accs.append((model(x, H, H).argmax(-1) == y).all(-1).float())
        out[k] = dict(cells=H * H, acc=torch.cat(accs).mean().item(), flops_per_problem=model.flops(H * H))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    q = args.quick
    torch.set_num_threads(args.threads)
    log = Logger("maze")
    steps = 300 if q else 4000
    ks = [4, 6, 8, 12, 16, 24, 32] if not q else [4, 8]
    only = set(args.only.split(",")) if args.only else {"tessera", "cont", "cnn"}

    if "tessera" in only:
        log("== Tessera-2D (discrete)")
        m = train_tessera_maze(True, steps, log)
        torch.save(m.state_dict(), f"{CKPT}/maze_tessera.pt")
        m.eval()
        r = {"params": m.n_params(), "flops_per_update": m.flops_per_update()}
        r["eval"] = eval_tessera(m, ks, n_samples=100 if not q else 16)
        save_json("maze_tessera.json", r)
        log("tessera", {k: (v["acc"], v["halt_rate"]) for k, v in r["eval"].items()})

    if "cont" in only:
        log("== Tessera-2D continuous (ablation: no quantiser, no gate, no settle/write losses)")
        m = train_tessera_maze(False, steps, log)
        torch.save(m.state_dict(), f"{CKPT}/maze_continuous.pt")
        m.eval()
        r = {"params": m.n_params()}
        r["eval"] = eval_tessera(m, [k for k in ks if k <= 16], n_samples=64 if not q else 16,
                                 reactive=False)
        save_json("maze_continuous.json", r)
        log("continuous", {k: (v["acc"], v["halt_rate"]) for k, v in r["eval"].items()})

    if "cnn" in only:
        log("== Fixed-depth CNN (20 layers)")
        m = train_cnn(steps, log)
        torch.save(m.state_dict(), f"{CKPT}/maze_cnn.pt")
        m.eval()
        r = {"params": m.n_params()}
        r["eval"] = eval_cnn(m, ks, n_samples=100 if not q else 16)
        save_json("maze_cnn.json", r)
        log("cnn", {k: v["acc"] for k, v in r["eval"].items()})


if __name__ == "__main__":
    main()
