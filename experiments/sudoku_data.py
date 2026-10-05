"""Sudoku benchmark data from the tdoku benchmark collections (github.com/t-dillon/tdoku, data.zip).

These are the community collections that Sudoku-Extreme (HRM, 2025) was compiled from:
the enjoysudoku "hardest" lists and Magictour top1465, plus the easier Kaggle / 17-clue /
unbiased sets. Splits mirror the HRM/TRM "1K training puzzles" regime:

  train       1,000 puzzles from forum_hardest_1905   (augmented on the fly while training)
  val         1,000 puzzles from forum_hardest_1905   (checkpoint selection only)
  test_*      disjoint test sets (no puzzle string in train/val):
                forum_hardest     5,000  from forum_hardest_1905
                forum_11plus      2,000  from forum_hardest_1905_11+ (hardest-rated subset)
                magictour1465     1,465  (all)
                clue17            2,000  from the 17-clue collection
                kaggle            2,000  (easy; sanity check)

Labels come from a classical solver (tools/sudoku_solver.c), which also reports how many
guesses a backtracking search needed and whether pure logic (singles) suffices.

A second training regime, closer to Sudoku-Extreme's own 1K training set (which mixes easy and
hard puzzles, mean ~22 backtracks): train_mix / val_mix = 40% Kaggle, 45% 17-clue, 15%
forum-hardest (build_mix). The test sets are the same for both regimes.

Usage: python -m experiments.sudoku_data [--mix]   (needs data_ext/data from tdoku's data.zip)
"""
from __future__ import annotations

import os
import random
import subprocess

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data_ext", "data")
OUT = os.path.join(ROOT, "data", "sudoku")
SOLVER = os.path.join(ROOT, "tools", "sudoku_solver")

SOURCES = {
    "forum_hardest": "puzzles4_forum_hardest_1905",
    "forum_11plus": "puzzles5_forum_hardest_1905_11+",
    "magictour1465": "puzzles3_magictour_top1465",
    "clue17": "puzzles2_17_clue",
    "kaggle": "puzzles0_kaggle",
}


def read_raw(name):
    with open(os.path.join(RAW, name)) as f:
        out = []
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or len(line) < 81:
                continue
            out.append(line[:81].replace("0", "."))
    return out


def solve(puzzles):
    if not os.path.exists(SOLVER):
        subprocess.run(["gcc", "-O2", "-o", SOLVER, SOLVER + ".c"], check=True)
    res = subprocess.run([SOLVER], input="\n".join(puzzles) + "\n", capture_output=True, text=True,
                         check=True).stdout.strip().split("\n")
    rows = [r.split() for r in res]
    assert len(rows) == len(puzzles)
    for p, r in zip(puzzles, rows):
        assert r[0] == p and "0" not in r[1], "unsolvable puzzle in source"
    return rows


def build(seed=0):
    rng = random.Random(seed)
    os.makedirs(OUT, exist_ok=True)
    hardest = read_raw(SOURCES["forum_hardest"])
    rng.shuffle(hardest)
    splits = {"train": hardest[:1000], "val": hardest[1000:2000], "test_forum_hardest": hardest[2000:7000]}
    used = set(splits["train"]) | set(splits["val"])
    for name, n in (("forum_11plus", 2000), ("magictour1465", None), ("clue17", 2000), ("kaggle", 2000)):
        pool = [p for p in read_raw(SOURCES[name]) if p not in used]
        rng.shuffle(pool)
        splits[f"test_{name}"] = pool if n is None else pool[:n]
    summary = {}
    for split, puzzles in splits.items():
        rows = solve(puzzles)
        with open(os.path.join(OUT, f"{split}.txt"), "w") as f:
            for r in rows:
                f.write(" ".join(r) + "\n")
        g = [int(r[2]) for r in rows]
        ng = [int(r[3]) for r in rows]
        summary[split] = dict(n=len(rows), mean_guesses=sum(g) / len(g), no_guess=sum(ng) / len(ng))
        print(split, summary[split], flush=True)
    return summary


def build_mix(seed=1):
    """A training / validation mix with the difficulty of Sudoku-Extreme (mean ~22 backtracks
    according to its authors): 40% Kaggle, 45% 17-clue, 15% forum-hardest puzzles, all
    disjoint from every test set and from the hard-only splits. Mean DFS guesses ~ 25."""
    rng = random.Random(seed)
    used = set()
    for split in os.listdir(OUT):
        if split.endswith(".txt"):
            with open(os.path.join(OUT, split)) as f:
                used |= {line.split()[0] for line in f}
    parts = {"kaggle": 0.40, "clue17": 0.45, "forum_hardest": 0.15}
    pools = {}
    for name in parts:
        pool = [p for p in read_raw(SOURCES[name]) if p not in used]
        rng.shuffle(pool)
        pools[name] = pool
    summary = {}
    for split, n in (("train_mix", 1000), ("val_mix", 1000)):
        puzzles = []
        for name, frac in parts.items():
            k = round(n * frac)
            puzzles += pools[name][:k]
            pools[name] = pools[name][k:]
        rng.shuffle(puzzles)
        rows = solve(puzzles)
        with open(os.path.join(OUT, f"{split}.txt"), "w") as f:
            for r in rows:
                f.write(" ".join(r) + "\n")
        g = [int(r[2]) for r in rows]
        ng = [int(r[3]) for r in rows]
        summary[split] = dict(n=len(rows), mean_guesses=sum(g) / len(g), no_guess=sum(ng) / len(ng))
        print(split, summary[split], flush=True)
    return summary


def load(split):
    """-> x (N,81) long: 0 blank, 1..9 given; y (N,81) long: solution digit 0..8; guesses (N,)"""
    xs, ys, gs = [], [], []
    with open(os.path.join(OUT, f"{split}.txt")) as f:
        for line in f:
            p, s, g, _ = line.split()
            xs.append([0 if ch == "." else int(ch) for ch in p])
            ys.append([int(ch) - 1 for ch in s])
            gs.append(int(g))
    return torch.tensor(xs), torch.tensor(ys), torch.tensor(gs)


def augment(x, y, gen=None):
    """Validity-preserving random transforms, independently per puzzle: digit relabelling,
    transposition, band / stack permutations, row / column permutations inside them."""
    B = x.shape[0]
    xg = x.view(B, 9, 9).clone()
    yg = y.view(B, 9, 9).clone()
    out_x, out_y = [], []
    for b in range(B):
        perm_d = torch.randperm(9, generator=gen)
        xb, yb = xg[b], yg[b]
        # digits: given 1..9 -> 1 + perm(d-1); blanks stay 0
        xb = torch.where(xb > 0, perm_d[(xb - 1).clamp(min=0)] + 1, xb)
        yb = perm_d[yb]
        if torch.rand(1, generator=gen).item() < 0.5:
            xb, yb = xb.t(), yb.t()
        bands = torch.randperm(3, generator=gen)
        rows = torch.cat([bands[i] * 3 + torch.randperm(3, generator=gen) for i in range(3)])
        stacks = torch.randperm(3, generator=gen)
        cols = torch.cat([stacks[i] * 3 + torch.randperm(3, generator=gen) for i in range(3)])
        xb, yb = xb[rows][:, cols], yb[rows][:, cols]
        out_x.append(xb.reshape(81))
        out_y.append(yb.reshape(81))
    return torch.stack(out_x), torch.stack(out_y)


def is_valid(pred, x):
    """pred (B,81) digits 0..8: does it satisfy every row/col/box and agree with the givens?"""
    B = pred.shape[0]
    g = pred.view(B, 9, 9)
    ok = (x == 0) | (x - 1 == pred)
    ok = ok.all(-1)
    full = torch.arange(9)
    rows = (g.sort(-1).values == full).all(-1).all(-1)
    cols = (g.transpose(1, 2).sort(-1).values == full).all(-1).all(-1)
    boxes = g.view(B, 3, 3, 3, 3).permute(0, 1, 3, 2, 4).reshape(B, 9, 9)
    bx = (boxes.sort(-1).values == full).all(-1).all(-1)
    return ok & rows & cols & bx


if __name__ == "__main__":
    import json
    import sys
    path = os.path.join(OUT, "summary.json")
    if "--mix" in sys.argv:            # add the Sudoku-Extreme-like training mix to existing splits
        with open(path) as f:
            s = json.load(f)
        s.update(build_mix())
    else:
        s = build()
    with open(path, "w") as f:
        json.dump(s, f, indent=2)
