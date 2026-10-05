"""Real-world benchmark: CLRS-30 graph algorithms (Velickovic et al., 2022), no hints,
out-of-distribution size generalisation: train on graphs with <= 16 nodes, test on the
official CLRS-30 test split (64 nodes; regenerated from the official generator and seed,
see experiments/clrs_data.py)
and on 128-node graphs. Training data follow the official training script (sizes 4-16,
edge probability varied, random node positions).

All models share one network. The topology is the input graph itself: each node reads its
neighbours (either edge direction) and itself through max-aggregated messages
m_ij = GELU(a(u_i) + b(u_j) + c(edge_ij)) (the max-aggregation MPNN of the CLRS baselines),
then a shared update MLP produces its next state. Decoders are CLRS-style (pointers over all
nodes, node / edge masks, mask_one).

  mpnn          CLRS protocol: continuous state; the processor runs for the ground-truth
                trajectory length of each instance (an ORACLE step count); loss at the end.
  tessera       Tessera-D with MONOTONE (set-only) 60-bit states: a bit can be switched on
                but never off, so a node changes at most 60 times and settling provably
                reaches an exact fixed point. Trained solve-then-settle (random horizons,
                deep stability supervision, continuous -> discrete curriculum). At test time
                it is NOT told how long to run: it stops at the certified fixed point.
  tessera-free  the same, but bits may also be cleared (with Tessera's binary write gate);
                halting is then certified only if an exact fixed point / cycle is found.

Metric: the official CLRS one (pointer / mask_one accuracy, mask F1, averaged over outputs).

Usage: python -m experiments.exp_clrs --alg bellman_ford --model tessera|tessera-free|mpnn
"""
from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments import clrs_data
from experiments.common import CKPT, Logger, cosine_lr, harden_schedule, save_json, seed_all
from tessera.core import BIG, _CycleDetector, ste_sign, ste_step

OUTPUTS = {  # algorithm -> [(output name, kind)]
    "bfs": [("pi", "pointer")],
    "bellman_ford": [("pi", "pointer")],
    "dijkstra": [("pi", "pointer")],
    "dag_shortest_paths": [("pi", "pointer")],
    "mst_prim": [("pi", "pointer")],
    "mst_kruskal": [("in_mst", "edge_mask")],
    "topological_sort": [("topo", "pointer"), ("topo_head", "mask_one")],
    "articulation_points": [("is_cut", "node_mask")],
    "bridges": [("is_bridge", "edge_mask")],
    "dfs": [("pi", "pointer")],
    "strongly_connected_components": [("scc_id", "pointer")],
}
N_NODE_F, N_EDGE_F = 2, 5


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------

def features(d, idx, random_pos=None):
    """-> node feats (B,n,2) [pos, is_source], edge feats (B,n,n,5) for receiver i, sender j:
    [A_ji, adj_ji, A_ij, adj_ij, i==j]."""
    A = torch.from_numpy(d["A"][idx])
    adj = torch.from_numpy(d["adj"][idx]).float()
    B, n, _ = A.shape
    if random_pos is not None:      # Ibarz et al. (2022): random sorted positions in training
        pos = torch.rand(B, n, generator=random_pos).sort(-1).values
    else:
        pos = torch.from_numpy(d["pos"][idx])
    src = torch.zeros(B, n)
    if "s" in d:
        src[torch.arange(B), torch.from_numpy(d["s"][idx]).long()] = 1.0
    nf = torch.stack([pos, src], -1)
    eye = torch.eye(n).expand(B, n, n)
    ef = torch.stack([A.transpose(1, 2), adj.transpose(1, 2), A, adj, eye], -1)
    return nf, ef


def targets(d, alg, idx):
    out = {}
    for name, kind in OUTPUTS[alg]:
        y = torch.from_numpy(d["out_" + name][idx])
        out[name] = y.long() if kind in ("pointer", "mask_one") else y.float()
    return out


class BatchGraph:
    """Topology given by the input graph itself: node i reads node j iff there is an edge
    between them (either direction) or i == j. Provides the interface that tessera.core's
    region-wise certification uses (spread / min_neighbors)."""

    def __init__(self, nbr):
        self.nbr = nbr                                     # (B, n, n) bool: i reads j

    def spread(self, changed):
        return changed | (self.nbr & changed.unsqueeze(1)).any(-1)

    def min_neighbors(self, lab):
        return torch.where(self.nbr, lab.unsqueeze(1).expand_as(self.nbr),
                           torch.full_like(self.nbr, BIG, dtype=torch.long)).amin(-1)


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------

class PairDecoder(nn.Module):
    """One logit per ordered pair (i, j): pointer scores (row i over candidates j) or edge masks."""

    def __init__(self, z, h):
        super().__init__()
        self.p1, self.p2 = nn.Linear(z, h), nn.Linear(z, h, bias=False)
        self.pe = nn.Linear(N_EDGE_F, h, bias=False)
        self.o = nn.Linear(h, 1)

    def forward(self, z, ef):
        return self.o(F.gelu(self.p1(z).unsqueeze(2) + self.p2(z).unsqueeze(1) + self.pe(ef))).squeeze(-1)


class NodeDecoder(nn.Module):
    def __init__(self, z, h):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(z, h), nn.GELU(), nn.Linear(h, 1))

    def forward(self, z, ef):
        return self.f(z).squeeze(-1)


class GraphTessera(nn.Module):
    def __init__(self, alg, D=60, w=128, h=128, hidden=128, quantize=True, gated=False, sparse=True,
                 monotone=False):
        super().__init__()
        self.alg, self.D, self.quantize, self.gated, self.alpha = alg, D, quantize, gated, 1.0
        # monotone ("set-only") state: a bit can be switched on but never off, so a node can
        # change at most D times and settling MUST reach an exact fixed point within n*D steps
        self.monotone = monotone
        self.sparse = sparse        # messages only along the input graph's edges (else: all pairs)
        self.node_enc = nn.Linear(N_NODE_F, w)
        self.edge_enc = nn.Linear(N_EDGE_F, h)
        self.state_proj = nn.Linear(D, w, bias=False)
        self.ln = nn.LayerNorm(w)
        self.ma, self.mb = nn.Linear(w, h), nn.Linear(w, h, bias=False)
        self.upd = nn.Sequential(nn.Linear(w + h, hidden), nn.GELU(), nn.Linear(hidden, D + int(gated)))
        if gated:
            nn.init.constant_(self.upd[-1].bias[-1:], 3.0)      # gates start OPEN (else they never open)
        self.s0 = nn.Parameter(0.5 * torch.randn(D))
        self.dec = nn.ModuleDict({
            name: (PairDecoder(D + w, h) if kind in ("pointer", "edge_mask") else NodeDecoder(D + w, h))
            for name, kind in OUTPUTS[alg]})

    def q(self, z):
        if not self.quantize:
            return torch.tanh(z)
        if self.alpha >= 1.0 or not self.training:
            return ste_sign(z)
        soft = torch.tanh(z)
        return soft + self.alpha * (ste_sign(z) - soft)

    def init_state(self, B, n):
        if self.monotone:           # every bit starts OFF (a bit that starts on could never be used)
            return -torch.ones(B, n, self.D)
        return self.q(self.s0).expand(B, n, -1).contiguous()

    def encode(self, nf, ef):
        """-> node embeddings, (edge embeddings, neighbourhood mask or None)."""
        nbr = (ef[..., 1] + ef[..., 3]) > 0 if self.sparse else None
        return self.node_enc(nf), (self.edge_enc(ef), nbr)

    def step(self, xe, ctx, s):
        ee, nbr = ctx
        u = self.ln(xe + self.state_proj(s))
        m = F.gelu(self.ma(u).unsqueeze(2) + self.mb(u).unsqueeze(1) + ee)
        if nbr is not None:
            m = m.masked_fill(~nbr.unsqueeze(-1), float("-inf"))
        m = m.amax(2)
        z = self.upd(torch.cat([u, m], -1))
        if self.monotone:
            return torch.maximum(s, self.q(z))
        if not self.gated:
            return self.q(z)
        # optional update gate (the "G" of Triplet-GMPNN): closed = keep the state exactly.
        # Off by default: on Bellman-Ford the binary gate stayed closed from initialisation
        # and the processor was never used (val 0.59 vs 0.80 without it after 400 steps).
        g = ste_step(z[..., -1:]) if self.quantize else torch.sigmoid(z[..., -1:])
        self.last_gate = g
        return g * self.q(z[..., :-1]) + (1 - g) * s

    def decode(self, xe, ef, s):
        z = torch.cat([s, xe], -1)
        return {name: dec(z, ef) for name, dec in self.dec.items()}

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


MODELS = {   # name -> GraphTessera kwargs (all share the network and the sparse topology)
    "tessera": dict(quantize=True, monotone=True),          # set-only bits: halting guaranteed
    "tessera-free": dict(quantize=True, gated=True),        # bits may be set and cleared
    "mpnn": dict(quantize=False),                            # continuous state, CLRS protocol
}


def make_model(alg, kind):
    return GraphTessera(alg, **MODELS[kind])


def answers(alg, logits):
    """Discrete answers: pointer / mask_one -> argmax, masks -> logit > 0."""
    return {name: (logits[name].argmax(-1) if kind in ("pointer", "mask_one") else logits[name] > 0)
            for name, kind in OUTPUTS[alg]}


def output_loss(alg, logits, y):
    loss = 0.0
    for name, kind in OUTPUTS[alg]:
        lg, t = logits[name], y[name]
        if kind == "pointer":
            loss = loss + F.cross_entropy(lg.flatten(0, 1), t.flatten())
        elif kind == "mask_one":
            loss = loss + F.cross_entropy(lg, t)
        else:                                   # masks: entries marked -1 (CLRS "MASKED") are ignored
            keep = t >= 0
            loss = loss + F.binary_cross_entropy_with_logits(lg[keep], t[keep])
    return loss


# --------------------------------------------------------------------------------------
# Official CLRS metric (accumulated over a whole split, like clrs._src.evaluation)
# --------------------------------------------------------------------------------------

class Metric:
    def __init__(self, alg):
        self.alg = alg
        self.c = {name: [0.0, 0.0, 0.0] for name, _ in OUTPUTS[alg]}   # correct,total | tp,fp,fn

    def add(self, logits, y, sel=None):
        for name, kind in OUTPUTS[self.alg]:
            lg, t = logits[name], y[name]
            if sel is not None:
                lg, t = lg[sel], t[sel]
            c = self.c[name]
            if kind in ("pointer", "mask_one"):
                c[0] += (lg.argmax(-1) == t).sum().item()
                c[1] += t.numel()
            else:                               # F1 over unmasked entries, as clrs._src.evaluation
                keep = t >= 0
                p, tr = (lg > 0) & keep, (t > 0.5) & keep
                c[0] += (p & tr).sum().item()
                c[1] += (p & ~tr).sum().item()
                c[2] += (~p & tr).sum().item()

    def scores(self):
        out = {}
        for name, kind in OUTPUTS[self.alg]:
            c = self.c[name]
            if kind in ("pointer", "mask_one"):
                out[name] = c[0] / max(c[1], 1)
            else:
                prec = c[0] / (c[0] + c[1]) if c[0] + c[1] > 0 else 1.0     # CLRS conventions
                rec = c[0] / (c[0] + c[2]) if c[0] + c[2] > 0 else 1.0
                out[name] = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
        out["score"] = sum(out.values()) / len(out)
        return out


# --------------------------------------------------------------------------------------
# Running the processor
# --------------------------------------------------------------------------------------

def run_fixed(m, nf, ef, T_each):
    """Run max(T_each) steps; decode every instance at its own step count (CLRS protocol)."""
    xe, ctx = m.encode(nf, ef)
    B, n, _ = nf.shape
    s = m.init_state(B, n)
    T_each = T_each.clamp(min=1)
    final = s
    for t in range(1, int(T_each.max()) + 1):
        s = m.step(xe, ctx, s)
        final = torch.where((T_each == t).view(B, 1, 1), s, final)
    return m.decode(xe, ef, final)


@torch.no_grad()
def settle(m, nf, ef, max_steps, max_period=60, local_every=8):
    """Settle until the trajectory provably produces nothing new: an exact fixed point
    (period 1), an exact global cycle, or - on the sparse topology - every changing region
    exactly periodic against a constant boundary (period -1, see tessera.core). A cycle is
    certified iff the decoded answer is identical in every state of it."""
    xe, ctx = m.encode(nf, ef)
    B, n, _ = nf.shape
    s = m.init_state(B, n)
    period = torch.zeros(B, dtype=torch.long)
    steps = torch.full((B,), max_steps, dtype=torch.long)
    cyc = _CycleDetector(s, max_period)
    topo = BatchGraph(ctx[1]) if ctx[1] is not None else None
    last_change = torch.full((B, n), -(10 ** 9), dtype=torch.long)
    final = s.clone()
    active = torch.ones(B, n, dtype=torch.bool)       # what ripple scheduling would recompute
    updates = torch.zeros(B)
    for t in range(1, max_steps + 1):
        running = period == 0
        updates += (active & running.unsqueeze(-1)).sum(-1)
        s_new = m.step(xe, ctx, s)
        ch = (s_new != s).any(-1)
        active = topo.spread(ch) if topo is not None else ch.any(-1, keepdim=True).expand(B, n)
        last_change[ch] = t
        hit = running & ~ch.any(-1)
        period[hit], steps[hit] = 1, t
        local = (topo, last_change) if (topo is not None and t % local_every == 0) else None
        cyc.check(s_new, period, steps, t, running, local)
        newly = running & (period != 0)
        final[newly] = s_new[newly]
        s = s_new
        if (period != 0).all():
            break
    final[period == 0] = s[period == 0]
    logits = m.decode(xe, ef, final)
    cert = period == 1
    for b in ((period > 1) | (period < 0)).nonzero().flatten().tolist():
        P = int(period[b]) if period[b] > 0 else max_period     # -1: every region has period <= max_period
        sb, xb, efb = final[b:b + 1], xe[b:b + 1], ef[b:b + 1]
        cb = tuple(c[b:b + 1] if c is not None else None for c in ctx)
        ans = answers(m.alg, m.decode(xb, efb, sb))
        ok = True
        for _ in range(P - 1):
            sb = m.step(xb, cb, sb)
            a2 = answers(m.alg, m.decode(xb, efb, sb))
            ok &= all(torch.equal(ans[k], a2[k]) for k in ans)
        cert[b] = ok
    m.last_updates_per_node = updates / n
    return logits, cert, steps, period


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------

def evaluate(m, alg, d, kind, batch=8, max_steps=None, t_mult=1.0):
    m.eval()
    met = Metric(alg)
    N = len(d["lengths"])
    certs, steps_all, upd_all = [], [], []
    for i in range(0, N, batch):
        idx = np.arange(i, min(N, i + batch))
        nf, ef = features(d, idx)
        y = targets(d, alg, idx)
        n = nf.shape[1]
        with torch.no_grad():
            if kind != "mpnn":
                logits, cert, steps, _ = settle(m, nf, ef, max_steps or 8 * n)
                certs.append(cert)
                steps_all.append(steps)
                upd_all.append(m.last_updates_per_node)
            else:
                T = (torch.from_numpy(d["lengths"][idx]).long().float() * t_mult).round().long()
                logits = run_fixed(m, nf, ef, T)
        met.add(logits, y)
    m.train()
    res = met.scores()
    if kind != "mpnn":
        res["certified"] = torch.cat(certs).float().mean().item()
        res["steps_mean"] = torch.cat(steps_all).float().mean().item()
        res["steps_max"] = int(torch.cat(steps_all).max())
        res["ripple_updates_per_node"] = torch.cat(upd_all).mean().item()   # dense = steps_mean
    return res


def train(alg, kind, steps, log, B=32, lr=1e-3, seed=0, eval_every=250, k_grad=24, settle_w=1.0,
          write_w=0.0, resume=None):
    """`resume`: path of a training-state file, written at every evaluation and reloaded on
    restart, so a killed run continues exactly where it stopped (same data stream)."""
    seed_all(seed)
    pools = {n: clrs_data.load(alg, f"train{n}") for n in clrs_data.TRAIN_SIZES}
    val = clrs_data.load(alg, "val")
    m = make_model(alg, kind)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed)
    settling = kind != "mpnn"
    alpha = harden_schedule(steps) if settling else None
    sizes = clrs_data.TRAIN_SIZES
    best = (-1.0, None, -1)
    t0 = time.time()
    start = 0
    if resume and os.path.exists(resume):
        ck = torch.load(resume)
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"])
        best, start = ck["best"], ck["it"] + 1
        log(f"resumed at it {start}")
    else:
        log(f"{alg} / {kind}: {m.n_params()} params")
    for it in range(start, steps):
        for g in opt.param_groups:
            g["lr"] = cosine_lr(it, steps, lr, warmup=100)
        n = sizes[int(torch.randint(len(sizes), (1,), generator=gen))]
        d = pools[n]
        idx = torch.randint(len(d["lengths"]), (B,), generator=gen).numpy()
        nf, ef = features(d, idx, random_pos=gen)
        y = targets(d, alg, idx)
        if settling:
            # the maze recipe (exp_maze.py): solve first, then deep stability supervision
            # over horizons 2-4x longer than the computation needs (need ~ graph size)
            m.alpha = alpha(it)
            need = n + 4
            if m.alpha == 0.0:
                T = int(torch.randint(need, int(1.5 * need) + 9, (1,), generator=gen))
                sup_from = T
            else:
                sup_from = 2 * need
                T = int(torch.randint(sup_from, 2 * sup_from + 17, (1,), generator=gen))
            k = min(T, k_grad)
            xe, ctx = m.encode(nf, ef)
            s = m.init_state(B, n)
            with torch.no_grad():                    # truncated backprop: early steps without grad
                for _ in range(T - k):
                    s_new = m.step(xe, ctx, s)
                    if torch.equal(s_new, s):        # exact fixed point: the remaining steps are no-ops
                        break
                    s = s_new
            sup = [t for t in range(T - k + 1, T + 1) if t >= sup_from] or [T]
            loss = 0.0
            for t in range(T - k + 1, T + 1):
                prev, s = s, m.step(xe, ctx, s)
                if t in sup:
                    loss = loss + output_loss(alg, m.decode(xe, ef, s), y) / len(sup)
                    if m.alpha > 0:                  # fraction of state bits that flipped
                        loss = loss + settle_w * ((s - prev) ** 2).mean() / 4 / len(sup)
                        if m.gated and write_w > 0:  # charge for every open write gate
                            loss = loss + write_w * m.last_gate.mean() / len(sup)
        else:
            T_each = torch.from_numpy(d["lengths"][idx]).long()
            loss = output_loss(alg, run_fixed(m, nf, ef, T_each), y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if it % eval_every == 0 or it == steps - 1:
            v = evaluate(m, alg, val, kind, batch=64)
            extra = f" cert {v['certified']:.3f} steps {v['steps_mean']:.1f}" if settling else ""
            log(f"it {it} loss {loss.item():.4f} alpha {m.alpha:.2f} | val score {v['score']:.4f}{extra}"
                f"  [{time.time() - t0:.0f}s]")
            ready = not settling or m.alpha >= 1.0
            # Tessera: in-distribution accuracy + 0.5 x certified rate (as for mazes)
            sel = v["score"] + (0.5 * v["certified"] if settling else 0.0)
            if ready and sel >= best[0]:
                best = (sel, {k: t.clone() for k, t in m.state_dict().items()}, it)
            if resume:
                torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), gen=gen.get_state(), best=best, it=it),
                           resume + ".tmp")
                os.replace(resume + ".tmp", resume)
    if best[1] is not None:
        m.load_state_dict(best[1])
        log(f"selected weights from it {best[2]} (selection score {best[0]:.4f})")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alg", required=True, choices=list(OUTPUTS))
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--ckpt_alg", default=None,
                    help="evaluate the checkpoint trained on another algorithm with identical inputs/outputs "
                         "(dijkstra and bellman_ford share their CLRS-30 data exactly)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    log = Logger(f"clrs_{args.alg}_{args.model}")
    path = f"{CKPT}/clrs_{args.ckpt_alg or args.alg}_{args.model}.pt"
    if args.eval_only or args.ckpt_alg:
        m = make_model(args.alg, args.model)
        m.load_state_dict(torch.load(path))
    else:
        resume = f"{CKPT}/resume_clrs_{args.alg}_{args.model}.pt"
        m = train(args.alg, args.model, args.steps, log, resume=resume)
        torch.save(m.state_dict(), path)
        os.remove(resume)
    res = dict(alg=args.alg, model=args.model, params=m.n_params(), train_steps=args.steps,
               trained_on=args.ckpt_alg or args.alg)
    for split in ("val", "test", "test128"):
        d = clrs_data.load(args.alg, split)
        t = time.time()
        res[split] = evaluate(m, args.alg, d, args.model)
        if args.model == "mpnn":     # robustness: what if the oracle step count is wrong?
            res[split + "_2x_steps"] = evaluate(m, args.alg, d, args.model, t_mult=2.0)
            res[split + "_half_steps"] = evaluate(m, args.alg, d, args.model, t_mult=0.5)
        res[split]["eval_seconds"] = time.time() - t
        log(f"{split}: {res[split]}")
    save_json(f"clrs_{args.alg}_{args.model}.json", res)


if __name__ == "__main__":
    main()
