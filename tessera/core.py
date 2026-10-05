"""Tessera core.

A Tessera model does not think by running a deep stack of layers once per token.
It thinks by repeatedly applying ONE tiny learned rule to every cell ("tessera")
of a workspace until the workspace stops changing:

    s_i^{t+1} = Q( R_theta( neighbourhood_i(x, s^t) ) )

* x      - static input codes (the problem), injected at every step
* s      - the workspace state; DISCRETE (each cell holds a short binary code)
* R      - a small MLP shared by all cells and all steps
* Q      - quantiser (sign with a straight-through gradient)
* neighbourhood - set by a topology: a line (text, digits), a grid (boards,
  images) or content-addressed pointers (references, variables).

Because the state is discrete and the rule deterministic:
  * termination is EXACT and certifiable - a fixed point, a global cycle, or every
    changing region cycling on its own - so the model knows precisely when more
    thinking cannot change its answer (`certified_answer`);
  * a cell whose neighbourhood did not change cannot change, so inference only has to
    recompute cells next to a change (ripple / "reactive" settling). It is bit-identical
    to dense settling, and its work is proportional to the information that actually
    flows, not cells x steps.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------------------
# Quantiser
# --------------------------------------------------------------------------------------

def ste_sign(z: torch.Tensor) -> torch.Tensor:
    """Binary code in {-1, +1}. Forward: sign. Backward: derivative of tanh."""
    soft = torch.tanh(z)
    hard = torch.where(z >= 0, torch.ones_like(z), -torch.ones_like(z))
    return soft + (hard - soft).detach()


def ste_step(z: torch.Tensor) -> torch.Tensor:
    """Binary gate in {0, 1}. Forward: z >= 0. Backward: derivative of sigmoid."""
    soft = torch.sigmoid(z)
    return soft + ((z >= 0).float() - soft).detach()


# --------------------------------------------------------------------------------------
# Topologies: who is in a cell's neighbourhood
# --------------------------------------------------------------------------------------

BIG = 2 ** 62


def components(topo, mask: torch.Tensor, max_iter: int = 256):
    """Connected components of `mask` under the topology's interaction graph.
    Returns labels (B,N) (BIG outside the mask) and whether labelling converged."""
    N = mask.shape[1]
    lab = torch.where(mask, torch.arange(N).expand_as(mask), torch.full_like(mask, BIG, dtype=torch.long))
    for _ in range(max_iter):
        new = torch.where(mask, topo.min_neighbors(lab), lab)
        if torch.equal(new, lab):
            return lab, True
        lab = new
    return lab, False

class Line1D:
    """Cells on a line. Neighbourhood = (i-1, i, i+1), zero padded at the ends."""

    K = 3

    def gather(self, u: torch.Tensor) -> torch.Tensor:  # (B,N,F) -> (B,N,3F)
        p = F.pad(u, (0, 0, 1, 1))
        return torch.cat([p[:, :-2], p[:, 1:-1], p[:, 2:]], dim=-1)

    def gather_at(self, u, b, i):  # active cells only -> (A,3F)
        p = F.pad(u, (0, 0, 1, 1))
        return torch.cat([p[b, i], p[b, i + 1], p[b, i + 2]], dim=-1)

    def spread(self, changed: torch.Tensor) -> torch.Tensor:  # (B,N) bool
        c = changed.float().unsqueeze(1)
        return F.max_pool1d(c, 3, stride=1, padding=1).squeeze(1) > 0

    def min_neighbors(self, lab):  # (B,N) int64 -> min over i-1, i, i+1
        big = torch.full_like(lab[:, :1], BIG)
        return torch.minimum(lab, torch.minimum(torch.cat([big, lab[:, :-1]], 1),
                                                torch.cat([lab[:, 1:], big], 1)))


class Grid2D:
    """Cells on an H x W grid. Neighbourhood = 3x3 window, zero padded."""

    K = 9

    def __init__(self, H: int, W: int):
        self.H, self.W = H, W

    def gather(self, u):
        B, N, Fd = u.shape
        g = F.pad(u.view(B, self.H, self.W, Fd), (0, 0, 1, 1, 1, 1))
        views = [g[:, dr:dr + self.H, dc:dc + self.W] for dr in range(3) for dc in range(3)]
        return torch.cat(views, dim=-1).view(B, N, 9 * Fd)

    def gather_at(self, u, b, i):
        B, N, Fd = u.shape
        g = F.pad(u.view(B, self.H, self.W, Fd), (0, 0, 1, 1, 1, 1))
        r, c = i // self.W, i % self.W
        views = [g[b, r + dr, c + dc] for dr in range(3) for dc in range(3)]
        return torch.cat(views, dim=-1)

    def spread(self, changed):
        B = changed.shape[0]
        c = changed.float().view(B, 1, self.H, self.W)
        return (F.max_pool2d(c, 3, stride=1, padding=1) > 0).view(B, -1)

    def min_neighbors(self, lab):  # min over the 3x3 window
        B = lab.shape[0]
        g = F.pad(lab.view(B, self.H, self.W), (1, 1, 1, 1), value=BIG)
        out = lab.view(B, self.H, self.W)
        for dr in range(3):
            for dc in range(3):
                out = torch.minimum(out, g[:, dr:dr + self.H, dc:dc + self.W])
        return out.reshape(B, -1)


class Pointer:
    """Each cell reads itself and the cell it points to (a content-addressed link).

    Links are computed once from the static input ("infer the graph once, then think on
    it"). The forward pass always follows the HARD link `ptr` (B,N) - pointers are
    discrete like the state. If a soft address `attn` (B,N,N) is given (training), its
    gradient is passed straight through, so the addressing stays learnable.
    """

    K = 2

    def __init__(self, ptr: torch.Tensor, attn: torch.Tensor | None = None):
        self.ptr, self.attn = ptr, attn

    def gather(self, u):
        other = torch.gather(u, 1, self.ptr.unsqueeze(-1).expand(-1, -1, u.shape[-1]))
        if self.attn is not None:
            soft = torch.bmm(self.attn, u)
            other = other + (soft - soft.detach())
        return torch.cat([u, other], dim=-1)

    def gather_at(self, u, b, i):
        return torch.cat([u[b, i], u[b, self.ptr[b, i]]], dim=-1)

    def spread(self, changed):
        # i must be recomputed if i changed or the cell it points to changed
        return changed | torch.gather(changed, 1, self.ptr)

    def min_neighbors(self, lab):  # min over i, ptr(i) and every j with ptr(j) = i
        fwd = torch.gather(lab, 1, self.ptr)
        rev = lab.clone().scatter_reduce(1, self.ptr, lab, "amin", include_self=True)
        return torch.minimum(lab, torch.minimum(fwd, rev))


class RelGraph:
    """Cells organised in GROUPS of typed relations, e.g. the rows, columns and boxes of a
    Sudoku, or the constraints of any all-different / scheduling problem. A cell reads
    itself and, for each relation type, the SUM over the other members of its group, which is
    permutation-invariant within a group. Every cell belongs to exactly one group per type.

    groups_by_type: list of LongTensors, one per relation type, of shape (n_groups, group_size)
    holding cell indices.
    """

    def __init__(self, groups_by_type):
        self.groups = list(groups_by_type)
        self.K = 1 + len(self.groups)
        self.N = int(max(int(g.max()) for g in self.groups)) + 1
        self.cell_group = []
        for g in self.groups:
            cg = torch.full((self.N,), -1, dtype=torch.long)
            for gi in range(g.shape[0]):
                cg[g[gi]] = gi
            assert (cg >= 0).all(), "every cell must belong to one group per relation type"
            self.cell_group.append(cg)

    def _agg(self, u):                                   # sums over the OTHER group members
        return [u[:, g].sum(2)[:, cg] - u for g, cg in zip(self.groups, self.cell_group)]

    def gather(self, u):
        return torch.cat([u] + self._agg(u), dim=-1)

    def gather_at(self, u, b, i):
        aggs = self._agg(u)
        return torch.cat([u[b, i]] + [a[b, i] for a in aggs], dim=-1)

    def spread(self, changed):                           # cells sharing a group with a change
        out = changed.clone()
        for g, cg in zip(self.groups, self.cell_group):
            out |= changed[:, g].any(-1)[:, cg]
        return out

    def min_neighbors(self, lab):
        out = lab
        for g, cg in zip(self.groups, self.cell_group):
            out = torch.minimum(out, lab[:, g].min(-1).values[:, cg])
        return out


def sudoku_topology(n: int = 3) -> RelGraph:
    """Rows, columns and boxes of an (n*n) x (n*n) Sudoku."""
    S = n * n
    idx = torch.arange(S * S).view(S, S)
    rows = idx
    cols = idx.t().contiguous()
    boxes = idx.view(n, n, n, n).permute(0, 2, 1, 3).reshape(S, S)
    return RelGraph([rows, cols, boxes])


# --------------------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------------------

class Tessera(nn.Module):
    """Tiny shared rule + discrete workspace + readout.

    n_in      size of the input-code vocabulary (one code per cell)
    n_out     number of output classes per cell
    K         neighbourhood size of the topology it will be run on
    quantize  False gives the continuous-state ablation (tanh state)
    gated     each cell also emits a binary WRITE gate; with the gate closed the cell
              keeps its state. Keeping is the default and writing is charged for in the
              loss, so a settled workspace is an easy, exact resting point.
    monotone  set-only state: a bit can be switched on but never off (s' = max(s, q(z)),
              all bits start off). A cell can then change at most state_dim times, so
              settling provably reaches an exact fixed point within N * state_dim steps:
              halting is guaranteed by construction, not just detected.
    """

    def __init__(self, n_in, n_out, K, state_dim=16, width=48, hidden=128, quantize=True,
                 gated=True, monotone=False):
        super().__init__()
        assert not (gated and monotone), "a monotone state needs no write gate"
        self.gated, self.monotone = gated, monotone
        self.state_dim, self.width, self.hidden, self.K = state_dim, width, hidden, K
        self.embed = nn.Embedding(n_in, width)
        self.state_proj = nn.Linear(state_dim, width, bias=False)
        self.rule = nn.Sequential(
            nn.Linear(K * width, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, state_dim + (1 if gated else 0)),
        )
        self.read = nn.Sequential(
            nn.Linear(state_dim + width, hidden), nn.GELU(), nn.Linear(hidden, n_out)
        )
        self.s0 = nn.Parameter(0.5 * torch.randn(state_dim))
        self.quantize = quantize
        # discretisation curriculum: in training the state is (1-alpha)*tanh + alpha*sign.
        # alpha=1 is the discrete model; evaluation is ALWAYS fully discrete.
        self.alpha = 1.0

    # ---- pieces -------------------------------------------------------------------
    def q(self, z):
        if not self.quantize:
            return torch.tanh(z)
        if self.alpha >= 1.0 or not self.training:
            return ste_sign(z)
        soft = torch.tanh(z)
        return soft + self.alpha * (ste_sign(z) - soft)

    def init_state(self, B, N):
        if self.monotone:
            return -torch.ones(B, N, self.state_dim)
        return self.q(self.s0).expand(B, N, -1).contiguous()

    def update(self, z, s):
        """Turn rule outputs z into the next state of the same cells (current state s)."""
        if self.monotone:
            return torch.maximum(s, self.q(z)), None
        if not self.gated:
            return self.q(z), None
        g = ste_step(z[..., -1:])
        return g * self.q(z[..., :-1]) + (1 - g) * s, g

    def step(self, e, s, topo, return_gate=False):
        u = e + self.state_proj(s)
        s_new, g = self.update(self.rule(topo.gather(u)), s)
        return (s_new, g) if return_gate else s_new

    def readout(self, e, s):
        return self.read(torch.cat([s, e], dim=-1))

    # ---- accounting ---------------------------------------------------------------
    def flops_per_update(self) -> int:
        """Multiply-adds x2 for recomputing ONE cell (state projection + rule MLP)."""
        w, h, D, K = self.width, self.hidden, self.state_dim, self.K
        return 2 * (D * w + K * w * h + h * h + h * (D + int(self.gated)))

    def flops_per_readout(self) -> int:
        w, h, D = self.width, self.hidden, self.state_dim
        n_out = self.read[-1].out_features
        return 2 * ((D + w) * h + h * n_out)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# --------------------------------------------------------------------------------------
# Settling (inference)
# --------------------------------------------------------------------------------------

@dataclass
class SettleResult:
    state: torch.Tensor     # final workspace (B,N,D)
    steps: torch.Tensor     # step at which termination was detected (budget if never)
    updates: torch.Tensor   # number of cell recomputations spent per instance
    period: torch.Tensor    # 1 = exact fixed point, p>1 = exact global cycle of period p,
                            # -1 = every changing region exactly periodic, 0 = out of budget

    @property
    def halted(self) -> torch.Tensor:
        return self.period != 0


class _CycleDetector:
    """Exact detection of periodic trajectories with period 2..max_period.

    Each workspace is packed into integer codes (one per cell) and hashed; a hash match
    is then VERIFIED by comparing the packed codes, so a reported cycle is exact. Periods
    up to 60 are cheap, which matters because independent local oscillators combine into
    a global period equal to the LCM of their periods.
    """

    def __init__(self, s0, max_period):
        B, N, D = s0.shape
        assert D <= 62
        self.P = max_period
        g = torch.Generator().manual_seed(20261004)
        self.R = torch.randint(-(2 ** 62), 2 ** 62, (N,), generator=g, dtype=torch.int64)
        self.w = 2 ** torch.arange(D, dtype=torch.int64)
        self.codes, self.hashes = [], []
        self.push(s0)

    def pack(self, s):
        c = ((s > 0).long() * self.w).sum(-1)              # (B,N) exact integer codes
        return c, (c * self.R).sum(-1)                      # wrapping int64 hash

    def push(self, s, packed=None):
        c, h = packed if packed is not None else self.pack(s)
        self.codes.append(c)
        self.hashes.append(h)
        if len(self.codes) > self.P:
            self.codes.pop(0)
            self.hashes.pop(0)

    def check(self, s, period, steps, t, running, local=None):
        """s = s^t; the buffer holds s^{t-1}, s^{t-2}, ... Marks newly periodic instances.

        `local=(topo, last_change)` additionally certifies LOCAL periodicity: let U be the
        cells that changed during the last P steps and K = spread(U) (U plus every cell
        that reads a cell of U). Cells outside K have constant inputs and did not change, so
        each connected region of K evolves autonomously against a constant boundary. If a
        region's own state equals its state p <= P steps ago, it is exactly periodic
        forever. If every region is, nothing new can happen (period := -1)."""
        c, h = self.pack(s)
        for p in range(2, len(self.codes) + 1):
            cand = running & (period == 0) & (h == self.hashes[-p])
            if cand.any():
                ok = (c == self.codes[-p]).all(-1) & cand
                period[ok] = p
                steps[ok] = t
        if local is not None and len(self.codes) >= self.P:
            topo, last_change = local
            todo = running & (period == 0)
            if todo.any():
                U = (t - last_change) < self.P
                K = topo.spread(U) & todo.unsqueeze(-1)
                lab, done = components(topo, K)
                if done:
                    B, N = K.shape
                    slot = torch.where(K, lab, torch.full_like(lab, N)).clamp(max=N)   # N = dummy
                    found = torch.zeros(B, N + 1, dtype=torch.bool)
                    for p in range(1, len(self.codes) + 1):
                        eq = (c == self.codes[-p]).long()
                        ok = torch.ones(B, N + 1, dtype=torch.long).scatter_reduce(
                            1, slot, eq, "amin", include_self=True)
                        found |= ok.bool()
                    cell_ok = torch.gather(found, 1, slot) | ~K
                    loc = todo & cell_ok.all(-1) & K.any(-1)
                    period[loc] = -1
                    steps[loc] = t
        self.push(s, (c, h))


@torch.no_grad()
def settle_dense(model: Tessera, e, topo, max_steps: int, tol: float = 0.0,
                 max_period: int = 60, local_every: int = 8) -> SettleResult:
    """Synchronous settling: every cell recomputed every step until the trajectory stops
    producing anything new - an exact fixed point, or an exact cycle (period <= max_period).

    For the continuous ablation (`tol > 0`) only approximate fixed points exist.
    """
    B, N, _ = e.shape
    s = model.init_state(B, N)
    final = s.clone()
    steps = torch.full((B,), max_steps, dtype=torch.long)
    period = torch.zeros(B, dtype=torch.long)
    updates = torch.zeros(B, dtype=torch.long)
    cyc = _CycleDetector(s, max_period) if (tol == 0.0 and max_period > 1) else None
    last_change = torch.full((B, N), -(10 ** 9), dtype=torch.long)
    for t in range(1, max_steps + 1):
        running = period == 0
        s_new = model.step(e, s, topo)
        updates += running.long() * N
        if tol == 0.0:
            ch = (s_new != s).any(-1)
            fixed = ~ch.any(-1)
            last_change[ch] = t
        else:
            fixed = (s_new - s).abs().flatten(1).amax(-1) <= tol
        hit = running & fixed
        period[hit], steps[hit] = 1, t
        if cyc is not None:
            local = (topo, last_change) if (local_every and t % local_every == 0) else None
            cyc.check(s_new, period, steps, t, running, local)
        newly = running & (period != 0)
        final[newly] = s_new[newly]
        s = s_new
        if (period != 0).all():
            break
    final[period == 0] = s[period == 0]
    return SettleResult(final, steps, updates, period)


@torch.no_grad()
def settle_reactive(model: Tessera, e, topo, max_steps: int, max_period: int = 60,
                    tol: float = 0.0, local_every: int = 8) -> SettleResult:
    """Event-driven settling: only cells whose neighbourhood changed are recomputed.

    Exactly equivalent to `settle_dense` for a discrete model (a cell whose inputs did
    not change would reproduce its current state), but the work is proportional to the
    number of state changes rather than cells x steps.

    `tol > 0` is the only way to run a CONTINUOUS model event-driven: changes smaller
    than `tol` are dropped, which makes the result an approximation.
    """
    assert model.quantize or tol > 0, "a continuous state never stops moving exactly; pass tol > 0"
    B, N, _ = e.shape
    s = model.init_state(B, N).clone()
    u = e + model.state_proj(s)                 # cached per-cell features
    active = torch.ones(B, N, dtype=torch.bool)
    steps = torch.full((B,), max_steps, dtype=torch.long)
    period = torch.zeros(B, dtype=torch.long)
    updates = torch.zeros(B, dtype=torch.long)
    cyc = _CycleDetector(s, max_period) if (tol == 0.0 and max_period > 1) else None
    last_change = torch.full((B, N), -(10 ** 9), dtype=torch.long)
    for t in range(1, max_steps + 1):
        b, i = active.nonzero(as_tuple=True)
        if b.numel() == 0:
            break
        running = period == 0
        new, _ = model.update(model.rule(topo.gather_at(u, b, i)), s[b, i])
        moved = (new != s[b, i]).any(-1) if tol == 0 else (new - s[b, i]).abs().amax(-1) > tol
        bc, ic = b[moved], i[moved]
        s[bc, ic] = new[moved]
        u[bc, ic] = e[bc, ic] + model.state_proj(s[bc, ic])   # only changed cells
        updates += torch.bincount(b, minlength=B)
        changed = torch.zeros(B, N, dtype=torch.bool)
        changed[bc, ic] = True
        last_change[bc, ic] = t
        hit = running & ~changed.any(-1)
        period[hit], steps[hit] = 1, t
        if cyc is not None:
            local = (topo, last_change) if (local_every and t % local_every == 0) else None
            cyc.check(s, period, steps, t, running, local)
        active = topo.spread(changed) & (period == 0).unsqueeze(-1)
    return SettleResult(s, steps, updates, period)


@torch.no_grad()
def certified_answer(model: Tessera, e, topo, res: SettleResult, max_period: int = 60):
    """Answer + certificate. A fixed point is certified. A cycle is certified iff the
    readout is identical in every state of the cycle (then it is constant forever)."""
    pred = model.readout(e, res.state).argmax(-1)
    cert = res.period == 1
    P = int(res.period.max()) if res.period.numel() else 0
    if (res.period < 0).any():
        # locally periodic: every region has period <= max_period, so watching max_period
        # steps covers a full period of every region; the answer must not change in them
        P = max(P, max_period)
    if P > 1:
        s, preds = res.state, [pred]
        for _ in range(P - 1):
            s = model.step(e, s, topo)
            preds.append(model.readout(e, s).argmax(-1))
        same = torch.stack([(p_ == pred).flatten(1).all(-1) for p_ in preds])   # (P,B)
        j = torch.arange(P).unsqueeze(1)
        per = torch.where(res.period < 0, torch.full_like(res.period, P), res.period)
        cyc_ok = (same | (j >= per.unsqueeze(0))).all(0)
        cert = cert | ((res.period != 0) & (res.period != 1) & cyc_ok)
    return pred, cert


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------

def unroll_loss(model: Tessera, e, topo, y, T: int, k_grad: int | None = None,
                settle_w: float = 0.1, flip_p: float = 0.0, mask=None, write_w: float = 0.0,
                sup_from: int | None = None):
    """Run T steps; back-propagate through the last `k_grad` of them (all if None).

    Answer loss
      * sup_from=None : CE at the last step + 0.5 x CE at the step before.
      * sup_from=s    : CE averaged over EVERY step t >= s inside the gradient window
                        ("deep stability supervision"): once information has had time
                        to arrive, the answer must be right AND stay right. Combined with
                        horizons T far beyond s, this is what stops a settling model from
                        drifting away from its answer ("overthinking").
    settle_w * fraction of state bits that flipped (at the supervised steps) pushes
    towards exact fixed points. `flip_p` corrupts state bits at the start of the gradient
    window (robust attractors). `write_w` charges for every opened write gate.
    """
    B, N, _ = e.shape
    k = T if k_grad is None else min(k_grad, T)
    s = model.init_state(B, N)
    if T - k > 0:
        with torch.no_grad():
            ed = e.detach()
            for _ in range(T - k):
                s = model.step(ed, s, topo)
        s = s.detach()
    if flip_p > 0:
        flip = (torch.rand_like(s) < flip_p).float()
        s = s * (1 - 2 * flip)

    def ce(lg):
        l = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), reduction="none")
        if mask is not None:
            m = mask.reshape(-1).float()
            return (l * m).sum() / m.sum().clamp(min=1)
        return l.mean()

    ce_terms, moves, writes = [], [], []
    logits = None
    for j in range(k):
        t = T - k + j + 1                       # absolute index of the state produced now
        prev = s
        s, g = model.step(e, s, topo, return_gate=True)
        if g is not None:
            writes.append(g.mean())
        last = j == k - 1
        if sup_from is None:
            if j >= k - 2:
                lg = model.readout(e, s)
                ce_terms.append(ce(lg) * (1.0 if last else 0.5))
                if last:
                    moves.append(((s - prev) ** 2).mean() / 4.0)
                    logits = lg
        elif t >= sup_from or (last and not ce_terms):
            lg = model.readout(e, s)
            ce_terms.append(ce(lg))
            moves.append(((s - prev) ** 2).mean() / 4.0)
            logits = lg
    if logits is None:
        logits = model.readout(e, s)
    loss = torch.stack(ce_terms).sum() if sup_from is None else torch.stack(ce_terms).mean()
    move = torch.stack(moves).mean()
    loss = loss + settle_w * move
    write = torch.stack(writes).mean() if writes else torch.zeros(())
    loss = loss + write_w * write
    acc = (logits.argmax(-1) == y).float()
    if mask is not None:
        cell_acc = (acc * mask).sum() / mask.sum()
        seq_acc = ((acc + (~mask.bool()).float()) >= 1).all(-1).float().mean()
    else:
        cell_acc, seq_acc = acc.mean(), acc.all(-1).float().mean()
    return loss, dict(loss=loss.item(), cell_acc=cell_acc.item(), seq_acc=seq_acc.item(),
                      move=move.item(), write=write.item())


def cosine_lr(it, total, base, warmup=200, floor=0.05):
    if it < warmup:
        return base * (it + 1) / warmup
    p = (it - warmup) / max(1, total - warmup)
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p)))
