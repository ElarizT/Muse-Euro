"""Real-world benchmark: hard Sudoku (the community collections behind Sudoku-Extreme).

Protocol (mirrors the HRM / TRM "1K training puzzles" regime): train on 1,000 puzzles from
the enjoysudoku forum "hardest" list with validity-preserving augmentation; choose
checkpoints on 1,000 *validation* puzzles from the same list; report exact solve rates on
disjoint test sets (see experiments/sudoku_data.py).

Models
  tessera     Tessera-D on the Sudoku constraint graph (rows / columns / boxes as typed
              groups; each cell reads the sum over the other members of its groups)
  tessera-c   the continuous twin (tanh state; settles to a tolerance, no certificate)
  tf          transformer encoder with learned positions (the HRM / TRM backbone family,
              without recursion), same data, augmentation and step budget
  tf-graph    the same transformer given Tessera's structural knowledge: row / column / box
              position embeddings and attention restricted to the cell's row, column and box
              (a fixed-depth graph transformer on the Sudoku constraint graph)

Usage: python -m experiments.exp_sudoku --model tessera|tf [--steps N] [--threads T]
"""
from __future__ import annotations

import argparse
import math
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.common import CKPT, Logger, cosine_lr, harden_schedule, save_json, seed_all
from experiments.sudoku_data import augment, is_valid, load
from tessera.baselines import Block
from tessera.core import Tessera, certified_answer, settle_dense, settle_reactive, sudoku_topology, unroll_loss

TOPO = sudoku_topology()
SPLITS = {"hard": ("train", "val"),            # 1,000 forum-hardest puzzles (mean 149 DFS guesses)
          "mix": ("train_mix", "val_mix")}     # Sudoku-Extreme-like mix (mean 25 guesses)
TEST_SETS = ["test_kaggle", "test_clue17", "test_magictour1465", "test_forum_hardest", "test_forum_11plus"]


def make_tessera(monotone=False, quantize=True):
    return Tessera(10, 9, TOPO.K, state_dim=32, width=96, hidden=256, quantize=quantize, gated=False,
                   monotone=monotone)


class SudokuTF(nn.Module):
    """Encoder transformer over the 81 cells.

    structured=True gives it the same structural knowledge Tessera's topology encodes: each
    cell's position embedding is the sum of a row, a column and a box embedding (cells that
    share a unit share a component). structured=False: 81 free learned positions.
    peer_mask=True additionally restricts attention to the cell's row, column and box - the
    Sudoku constraint graph Tessera settles on, but with a fixed stack of L layers."""

    def __init__(self, d=192, L=6, h=6, ff=576, structured=False, peer_mask=False):
        super().__init__()
        self.structured = structured
        c = torch.arange(81)
        same = ((c[:, None] // 9 == c[None] // 9) | (c[:, None] % 9 == c[None] % 9) |
                ((c[:, None] // 27 == c[None] // 27) & ((c[:, None] % 9) // 3 == (c[None] % 9) // 3)))
        self.register_buffer("mask", same if peer_mask else None)
        self.embed = nn.Embedding(10, d)
        if structured:
            c = torch.arange(81)
            self.register_buffer("unit", torch.stack([c // 9, 9 + c % 9, 18 + (c // 27) * 3 + (c % 9) // 3], -1))
            self.unit_emb = nn.Parameter(0.02 * torch.randn(27, d))
        else:
            self.pos = nn.Parameter(0.02 * torch.randn(81, d))
        self.blocks = nn.ModuleList([Block(d, h, ff) for _ in range(L)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, 9)

    def forward(self, x):
        pos = self.unit_emb[self.unit].sum(1) if self.structured else self.pos
        z = self.embed(x) + pos
        for blk in self.blocks:
            z = blk(z, attn_mask=self.mask)
        return self.head(self.ln(z))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------

def batches(x, y, B, gen):
    while True:
        idx = torch.randint(0, x.shape[0], (B,), generator=gen)
        yield augment(x[idx], y[idx], gen)


def train_tessera(steps, log, B=32, lr=1e-3, seed=0, monotone=False, resume=None, regime="hard",
                  quantize=True):
    """`resume`: training-state file written at every evaluation; a restarted run continues
    exactly where it stopped."""
    seed_all(seed)
    gen = torch.Generator().manual_seed(seed)
    x, y, _ = load(SPLITS[regime][0])
    xv, yv, _ = load(SPLITS[regime][1])
    model = make_tessera(monotone, quantize)
    alpha = harden_schedule(steps)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    it_data = batches(x, y, B, gen)
    best = (-1.0, None, -1)
    t0 = time.time()
    start = 0
    if resume and os.path.exists(resume):
        ck = torch.load(resume, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"])
        random.setstate(ck["py_random"])
        best, start = ck["best"], ck["it"] + 1
        log(f"resumed at it {start}")
    for it in range(start, steps):
        for g in opt.param_groups:
            g["lr"] = cosine_lr(it, steps, lr)
        model.alpha = alpha(it)
        xb, yb = next(it_data)
        if model.alpha == 0.0:                           # solve first
            T = random.randint(16, 40)
            kw = dict(k_grad=min(T, 20), settle_w=0.0)
        else:                                            # then settle (longer thinking)
            T = random.randint(32, 96)
            kw = dict(k_grad=20, sup_from=T - 10, settle_w=1.0)
        loss, st = unroll_loss(model, model.embed(xb), TOPO, yb, T, **kw)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if it % 250 == 0 or it == steps - 1:
            model.eval()
            v = eval_tessera(model, xv[:200], yv[:200], max_steps=96)
            model.train()
            log(f"it {it} loss {st['loss']:.4f} cell {st['cell_acc']:.3f} seq {st['seq_acc']:.3f} "
                f"alpha {model.alpha:.2f} | val solved {v['solved']:.3f} cert {v['certified']:.3f} "
                f"blank-cell acc {v['blank_acc']:.3f}  [{time.time() - t0:.0f}s]")
            if model.alpha >= 1.0:
                score = v["solved"] + 0.1 * v["blank_acc"]
                if score >= best[0]:
                    best = (score, {k: t.clone() for k, t in model.state_dict().items()}, it)
            if resume:
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), gen=gen.get_state(),
                                py_random=random.getstate(), best=best, it=it), resume + ".tmp")
                os.replace(resume + ".tmp", resume)
    if best[1] is not None:
        model.load_state_dict(best[1])
        log(f"selected weights from it {best[2]} (val score {best[0]:.4f})")
    return model


def train_tf(steps, log, B=32, lr=3e-4, seed=0, regime="hard", resume=None, graph=False):
    seed_all(seed)
    gen = torch.Generator().manual_seed(seed)
    x, y, _ = load(SPLITS[regime][0])
    xv, yv, _ = load(SPLITS[regime][1])
    model = SudokuTF(structured=graph, peer_mask=graph)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    it_data = batches(x, y, B, gen)
    best = (-1.0, None, -1)
    t0 = time.time()
    start = 0
    if resume and os.path.exists(resume):
        ck = torch.load(resume, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"])
        best, start = ck["best"], ck["it"] + 1
        log(f"resumed at it {start}")
    for it in range(start, steps):
        for g in opt.param_groups:
            g["lr"] = cosine_lr(it, steps, lr)
        xb, yb = next(it_data)
        logits = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, 9), yb.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if it % 250 == 0 or it == steps - 1:
            model.eval()
            v = eval_tf(model, xv[:200], yv[:200])
            model.train()
            log(f"it {it} loss {loss.item():.4f} | val solved {v['solved']:.3f} blank-cell acc "
                f"{v['blank_acc']:.3f}  [{time.time() - t0:.0f}s]")
            if it >= steps // 2:
                score = v["solved"] + 0.1 * v["blank_acc"]
                if score >= best[0]:
                    best = (score, {k: t.clone() for k, t in model.state_dict().items()}, it)
            if resume:
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), gen=gen.get_state(), best=best,
                                it=it), resume + ".tmp")
                os.replace(resume + ".tmp", resume)
    if best[1] is not None:
        model.load_state_dict(best[1])
        log(f"selected weights from it {best[2]} (val score {best[0]:.4f})")
    return model


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------

def _finish(pred, x):
    """Givens are copied from the puzzle (the readout is not asked to re-predict them)."""
    return torch.where(x > 0, x - 1, pred)


@torch.no_grad()
def eval_tessera(model, x, y, max_steps=128, reactive=False, batch=200):
    solved, cert, blank, steps, upd = [], [], [], [], []
    for i in range(0, x.shape[0], batch):
        xb, yb = x[i:i + batch], y[i:i + batch]
        e = model.embed(xb)
        r = settle_reactive(model, e, TOPO, max_steps) if reactive else settle_dense(model, e, TOPO, max_steps)
        pred, c = certified_answer(model, e, TOPO, r)
        pred = _finish(pred, xb)
        solved.append((pred == yb).all(-1).float())
        cert.append(c.float())
        m = xb == 0
        blank.append(((pred == yb) & m).sum(-1).float() / m.sum(-1).clamp(min=1))
        steps.append(r.steps.float())
        upd.append(r.updates.float() / 81)
    cat = torch.cat
    s, c = cat(solved), cat(cert)
    return dict(solved=s.mean().item(), certified=c.mean().item(), blank_acc=cat(blank).mean().item(),
                solved_given_certified=(s[c > 0].mean().item() if (c > 0).any() else None),
                steps_mean=cat(steps).mean().item(), updates_per_cell=cat(upd).mean().item())


@torch.no_grad()
def eval_tf(model, x, y, batch=200):
    solved, blank = [], []
    for i in range(0, x.shape[0], batch):
        xb, yb = x[i:i + batch], y[i:i + batch]
        pred = _finish(model(xb).argmax(-1), xb)
        solved.append((pred == yb).all(-1).float())
        m = xb == 0
        blank.append(((pred == yb) & m).sum(-1).float() / m.sum(-1).clamp(min=1))
    return dict(solved=torch.cat(solved).mean().item(), blank_acc=torch.cat(blank).mean().item())


@torch.no_grad()
def search(predict, x, max_nodes=64, top_k=3):
    """Reconsideration: best-first search over the model's own uncertainty.

    predict(xb) -> (pred digits 0..8, probs (B,81,9)) for a batch of (partially clamped)
    puzzles. A node is a puzzle with some cells clamped to guessed digits. Its priority is the
    model's log-probability of the guesses made so far. Settle the best open node; if its
    answer satisfies every row/column/box constraint (the verifier), done. Otherwise branch on
    the least confident blank cell, trying its top-k digits among those the rules still allow
    (a node with a blank cell that has no legal digit is dropped). All unsolved puzzles
    advance one node per round, batched together. Returns (solved, answer, nodes used).
    """
    import heapq
    B = x.shape[0]
    heaps = [[(0.0, 0, x[b].clone())] for b in range(B)]
    tick = 1
    done = torch.zeros(B, dtype=torch.bool)
    answer = torch.zeros(B, 81, dtype=torch.long)
    nodes = torch.zeros(B, dtype=torch.long)
    while True:
        live = [b for b in range(B) if not done[b] and heaps[b] and nodes[b] < max_nodes]
        if not live:
            break
        popped = [heapq.heappop(heaps[b]) for b in live]
        xb = torch.stack([p[2] for p in popped])
        pred, probs = predict(xb)
        pred = _finish(pred, xb)
        ok = is_valid(pred, xb)
        for j, b in enumerate(live):
            nodes[b] += 1
            if ok[j]:
                done[b] = True
                answer[b] = pred[j]
                continue
            legal = legal_digits(xb[j])                          # (81, 9): rules only
            if ((xb[j] == 0) & ~legal.any(-1)).any():
                continue                                        # a blank cell has no legal digit
            conf = probs[j].max(-1).values.masked_fill(xb[j] > 0, 2.0)
            cell = int(conf.argmin())
            if conf[cell] > 1.5:
                continue                                        # nothing left to branch on
            pc = probs[j, cell] * legal[cell]
            top = pc.topk(min(top_k, int(legal[cell].sum())))
            for pr, d in zip(top.values.tolist(), top.indices.tolist()):
                child = xb[j].clone()
                child[cell] = d + 1
                heapq.heappush(heaps[b], (popped[j][0] - math.log(max(pr, 1e-9)), tick, child))
                tick += 1
    return done, answer, nodes


PEERS = torch.tensor([[q for q in range(81) if q != c and (q // 9 == c // 9 or q % 9 == c % 9 or
                        (q // 27 == c // 27 and q % 9 // 3 == c % 9 // 3))] for c in range(81)])   # (81, 20)


def legal_digits(xb):
    """(81,) puzzle with 0 = blank -> (81, 9) bool: digit d+1 does not already appear among
    the cell's 20 peers (the verifier's rules applied to givens and clamped guesses)."""
    seen = F.one_hot(xb[PEERS], 10)[..., 1:].any(1)     # (81, 9)
    return ~seen


def tessera_predictor(model, max_steps=96):
    @torch.no_grad()
    def predict(xb):
        e = model.embed(xb)
        r = settle_dense(model, e, TOPO, max_steps)
        probs = model.readout(e, r.state).softmax(-1)
        return probs.argmax(-1), probs
    return predict


def tf_predictor(model):
    @torch.no_grad()
    def predict(xb):
        probs = model(xb).softmax(-1)
        return probs.argmax(-1), probs
    return predict


def eval_search(predict, x, y, max_nodes, batch=100):
    solved, nodes = [], []
    for i in range(0, x.shape[0], batch):
        done, ans, n = search(predict, x[i:i + batch], max_nodes=max_nodes)
        solved.append(done & (ans == y[i:i + batch]).all(-1))
        nodes.append(n.float())
    s, n = torch.cat(solved).float(), torch.cat(nodes)
    return dict(solved=s.mean().item(), nodes_mean=n.mean().item(),
                nodes_mean_solved=(n[s > 0].mean().item() if (s > 0).any() else None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tessera", choices=["tessera", "tessera-m", "tessera-c", "tf", "tf-graph"])
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--test_n", type=int, default=1000, help="puzzles per test set (search uses fewer)")
    ap.add_argument("--search_n", type=int, default=200)
    ap.add_argument("--max_nodes", type=int, default=64)
    ap.add_argument("--search_sets", default=",".join(TEST_SETS), help="comma-separated test sets to search on")
    ap.add_argument("--regime", default="hard", choices=list(SPLITS),
                    help="training puzzles: 'hard' (forum hardest) or 'mix' (Sudoku-Extreme-like mix)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    tag = args.model + ("" if args.regime == "hard" else f"_{args.regime}")
    log = Logger(f"sudoku_{tag}")
    ck = f"{CKPT}/sudoku_{tag}.pt"
    if args.model.startswith("tessera"):
        model = make_tessera(monotone=args.model == "tessera-m", quantize=args.model != "tessera-c")
        if args.eval_only:
            model.load_state_dict(torch.load(ck))
        else:
            resume = f"{CKPT}/resume_sudoku_{tag}.pt"
            model = train_tessera(args.steps, log, monotone=args.model == "tessera-m", resume=resume,
                                  regime=args.regime, quantize=args.model != "tessera-c")
            torch.save(model.state_dict(), ck)
            os.remove(resume)
    else:
        graph = args.model == "tf-graph"
        model = SudokuTF(structured=graph, peer_mask=graph)
        if args.eval_only:
            model.load_state_dict(torch.load(ck))
        else:
            resume = f"{CKPT}/resume_sudoku_{tag}.pt"
            model = train_tf(args.steps, log, regime=args.regime, resume=resume, graph=graph)
            torch.save(model.state_dict(), ck)
            os.remove(resume)
    model.eval()
    res = {"params": model.n_params(), "test": {}, "search": {}}
    for name in TEST_SETS:
        x, y, g = load(name)
        x, y = x[:args.test_n], y[:args.test_n]
        if args.model.startswith("tessera"):      # event-driven settling needs a discrete state
            r = eval_tessera(model, x, y, reactive=args.model != "tessera-c")
        else:
            r = eval_tf(model, x, y)
        r["n"] = int(x.shape[0])
        res["test"][name] = r
        log(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    predict = tessera_predictor(model) if args.model.startswith("tessera") else tf_predictor(model)
    for name in ([t for t in TEST_SETS if t in args.search_sets.split(",")] if args.search_n > 0 else []):
        x, y, g = load(name)
        x, y, g = x[:args.search_n], y[:args.search_n], g[:args.search_n]
        r = eval_search(predict, x, y, max_nodes=args.max_nodes)
        r["n"] = int(x.shape[0])
        r["classical_dfs_guesses_mean"] = g.float().mean().item()
        res["search"][name] = r
        log("search", name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    res["regime"] = args.regime
    save_json(f"sudoku_{tag}.json", res)


if __name__ == "__main__":
    main()
