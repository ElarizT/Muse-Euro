"""Problem generators. Every task is posed as: one input code per cell -> one answer per cell."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------------------
# Multi-digit addition (1-D)
# --------------------------------------------------------------------------------------

def addition_batch(B: int, n: int, carry_heavy: float = 0.3, gen: torch.Generator | None = None):
    """Two n-digit numbers, least-significant digit first, plus one extra cell for the
    final carry. Cell code x = 10*a_i + b_i (100 codes); answer y = sum digit.

    `carry_heavy` of the rows force ~70% of positions to be "propagate" (a_i+b_i=9), so
    long carry chains appear during training.
    """
    a = torch.randint(0, 10, (B, n), generator=gen)
    b = torch.randint(0, 10, (B, n), generator=gen)
    heavy = torch.rand(B, generator=gen) < carry_heavy
    prop = (torch.rand(B, n, generator=gen) < 0.7) & heavy[:, None]
    b = torch.where(prop, 9 - a, b)
    return _pack_addition(a, b)


def addition_adversarial(B: int, n: int):
    """999...9 + 000...1 : the carry must travel the full length."""
    a = torch.full((B, n), 9, dtype=torch.long)
    b = torch.zeros((B, n), dtype=torch.long)
    b[:, 0] = 1
    return _pack_addition(a, b)


def _pack_addition(a, b):
    a = F.pad(a, (0, 1))
    b = F.pad(b, (0, 1))
    B, N = a.shape
    out, c = [], torch.zeros(B, dtype=torch.long)
    for i in range(N):
        t = a[:, i] + b[:, i] + c
        out.append(t % 10)
        c = t // 10
    return a * 10 + b, torch.stack(out, 1)


def longest_propagate_run(x: torch.Tensor) -> torch.Tensor:
    """Length of the longest run of positions with a_i + b_i = 9 (carry must pass through)."""
    a, b = x // 10, x % 10
    prop = (a + b == 9).long()
    best = torch.zeros(x.shape[0], dtype=torch.long)
    cur = torch.zeros_like(best)
    for i in range(x.shape[1]):
        cur = (cur + 1) * prop[:, i]
        best = torch.maximum(best, cur)
    return best


# --------------------------------------------------------------------------------------
# Mazes (2-D)
# --------------------------------------------------------------------------------------

WALL, OPEN, START, GOAL = 0, 1, 2, 3


def make_maze(k: int, rng: np.random.Generator) -> np.ndarray:
    """Perfect maze on k x k rooms (randomised DFS) -> (2k+1)^2 grid, 1 = open."""
    H = 2 * k + 1
    g = np.zeros((H, H), dtype=np.int64)
    seen = np.zeros((k, k), dtype=bool)
    r, c = rng.integers(k), rng.integers(k)
    seen[r, c] = True
    g[2 * r + 1, 2 * c + 1] = 1
    stack = [(r, c)]
    dirs = ((0, 1), (1, 0), (0, -1), (-1, 0))
    while stack:
        r, c = stack[-1]
        nb = [(r + dr, c + dc) for dr, dc in dirs
              if 0 <= r + dr < k and 0 <= c + dc < k and not seen[r + dr, c + dc]]
        if not nb:
            stack.pop()
            continue
        nr, nc = nb[rng.integers(len(nb))]
        g[r + nr + 1, c + nc + 1] = 1          # knock down the wall between the rooms
        g[2 * nr + 1, 2 * nc + 1] = 1
        seen[nr, nc] = True
        stack.append((nr, nc))
    return g


def _bfs_path(g, s, t):
    H, W = g.shape
    prev = -np.ones(H * W, dtype=np.int64)
    prev[s[0] * W + s[1]] = s[0] * W + s[1]
    q = [s]
    head = 0
    while head < len(q):
        r, c = q[head]
        head += 1
        if (r, c) == t:
            break
        for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and g[nr, nc] and prev[nr * W + nc] < 0:
                prev[nr * W + nc] = r * W + c
                q.append((nr, nc))
    path = np.zeros((H, W), dtype=np.int64)
    cur = t[0] * W + t[1]
    while True:
        path[cur // W, cur % W] = 1
        if cur == prev[cur]:
            break
        cur = prev[cur]
    return path


def dead_end_fill_steps(g, s, t) -> int:
    """Iterations the classical dead-end-filling algorithm needs (a reference clock)."""
    op = g.astype(bool).copy()
    keep = np.zeros_like(op)
    keep[s] = keep[t] = True
    steps = 0
    while True:
        p = np.pad(op, 1)
        nb = p[:-2, 1:-1].astype(int) + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
        fill = op & ~keep & (nb <= 1)
        if not fill.any():
            return steps
        op &= ~fill
        steps += 1


def maze_batch(B: int, k: int, rng: np.random.Generator, with_steps: bool = False):
    """x: (B, H*W) codes in {WALL, OPEN, START, GOAL}; y: 1 on the start->goal path."""
    xs, ys, steps = [], [], []
    for _ in range(B):
        g = make_maze(k, rng)
        rooms = rng.choice(k * k, size=2, replace=False)
        s = (2 * (rooms[0] // k) + 1, 2 * (rooms[0] % k) + 1)
        t = (2 * (rooms[1] // k) + 1, 2 * (rooms[1] % k) + 1)
        path = _bfs_path(g, s, t)
        x = g.copy()
        x[s] = START
        x[t] = GOAL
        xs.append(x.reshape(-1))
        ys.append(path.reshape(-1))
        if with_steps:
            steps.append(dead_end_fill_steps(g, s, t))
    x = torch.from_numpy(np.stack(xs))
    y = torch.from_numpy(np.stack(ys))
    if with_steps:
        return x, y, torch.tensor(steps)
    return x, y


# --------------------------------------------------------------------------------------
# Programs with references (content-addressed graph)
# --------------------------------------------------------------------------------------

CONST, ADD, SUB, MUL = 0, 1, 2, 3
N_IDS = 8192
_ID_GEN = torch.Generator().manual_seed(1234)
ID_TABLE = torch.randn(N_IDS, 64, generator=_ID_GEN) / 8.0   # fixed "spelling" of names


def program_batch(B: int, n: int, p_chain: float = 0.5, p_const: float = 0.1,
                  gen: torch.Generator | None = None, ops: tuple = (ADD, SUB, MUL)):
    """n statements `v_j = op(v_ref, c) mod 10`, presented in SHUFFLED order.

    Each cell sees: its op and constant (code = 10*op + c), the name of the variable it
    defines and the name it refers to (fixed random vectors). Names are random per
    problem, so the only way to find a definition is to match names by content.
    Answer: the value of every variable. Returns x, y, var-name ids, ref-name ids,
    true pointer (position of the referenced statement) and depth of every statement.
    """
    ops_t = torch.tensor(ops)
    op = ops_t[torch.randint(0, len(ops), (B, n), generator=gen)]
    op[torch.rand(B, n, generator=gen) < p_const] = CONST
    op[:, 0] = CONST
    c = torch.randint(0, 10, (B, n), generator=gen)
    rnd = (torch.rand(B, n, generator=gen) * torch.arange(n)).long()      # uniform in [0, j)
    ref = torch.where(torch.rand(B, n, generator=gen) < p_chain, torch.arange(n) - 1, rnd)
    ref = torch.where(op == CONST, torch.arange(n).expand(B, n), ref).clamp(min=0)

    val = torch.zeros(B, n, dtype=torch.long)
    depth = torch.zeros(B, n, dtype=torch.long)
    eff = torch.zeros(B, n, dtype=torch.long)     # effective depth: "x 0" makes a value known early
    for j in range(n):
        rv = val.gather(1, ref[:, j:j + 1]).squeeze(1)
        rd = depth.gather(1, ref[:, j:j + 1]).squeeze(1)
        re = eff.gather(1, ref[:, j:j + 1]).squeeze(1)
        o, cj = op[:, j], c[:, j]
        v = torch.where(o == ADD, (rv + cj) % 10,
            torch.where(o == SUB, (rv - cj) % 10,
            torch.where(o == MUL, (rv * cj) % 10, cj)))
        val[:, j] = v
        depth[:, j] = torch.where(o == CONST, torch.zeros_like(rd), rd + 1)
        known = (o == CONST) | ((o == MUL) & (cj == 0))
        eff[:, j] = torch.where(known, torch.zeros_like(re), re + 1)

    # random distinct names, then shuffle statement order
    names = torch.argsort(torch.rand(B, N_IDS, generator=gen), dim=1)[:, :n]
    perm = torch.argsort(torch.rand(B, n, generator=gen), dim=1)          # position -> statement
    inv = torch.argsort(perm, dim=1)                                      # statement -> position
    g = lambda t: torch.gather(t, 1, perm)
    x = g(op * 10 + c)
    y = g(val)
    var_id = g(names)
    ref_id = g(torch.gather(names, 1, ref))
    ptr = torch.gather(inv, 1, g(ref))
    return dict(x=x, y=y, var_id=var_id, ref_id=ref_id, ptr=ptr, depth=g(depth), eff_depth=g(eff))
