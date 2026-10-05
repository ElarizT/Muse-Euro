"""Exactness checks for the settling engine (run: python -m pytest tests  or  python tests/test_core.py).

Ripple (event-driven) settling must reproduce dense settling bit for bit - final states,
halting steps, detected periods and certified answers - on every topology, with and without
the write gate. Untrained random rules are used on purpose: they produce fixed points,
global cycles and region-wise cycles, which exercises every halting path.
"""
import os
import sys

import torch

torch.set_num_threads(1)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tessera.core import (Grid2D, Line1D, Pointer, Tessera, certified_answer,  # noqa: E402
                          settle_dense, settle_reactive, sudoku_topology)
from tessera.tasks import addition_batch, program_batch  # noqa: E402


def _check(model, e, topo, steps=300):
    d = settle_dense(model, e, topo, steps)
    r = settle_reactive(model, e, topo, steps)
    assert torch.equal(d.period, r.period)
    assert torch.equal(d.steps, r.steps)
    assert torch.equal(d.state, r.state)
    pd, cd = certified_answer(model, e, topo, d)
    pr, cr = certified_answer(model, e, topo, r)
    assert torch.equal(pd, pr) and torch.equal(cd, cr)
    assert (r.updates <= d.updates).all()          # ripple never does more work
    return d


@torch.no_grad()
def test_line_and_grid():
    torch.manual_seed(1)
    for topo, N, K, n_in in ((Line1D(), 64, 3, 100), (Grid2D(11, 11), 121, 9, 4)):
        for gated in (False, True):
            m = Tessera(n_in, 10, K, gated=gated).eval()
            _check(m, m.embed(torch.randint(0, n_in, (12, N))), topo)


@torch.no_grad()
def test_pointer():
    torch.manual_seed(2)
    b = program_batch(10, 50)
    m = Tessera(40, 10, 2, gated=False).eval()
    _check(m, m.embed(b["x"]), Pointer(b["ptr"]))


@torch.no_grad()
def test_monotone_always_halts():
    """Set-only states: every run must end at an exact fixed point (period 1) within
    N * state_dim steps, whatever the (here random) rule - and ripple must still match dense."""
    torch.manual_seed(3)
    topo = sudoku_topology()
    for D in (8, 32):
        m = Tessera(10, 9, topo.K, state_dim=D, gated=False, monotone=True).eval()
        x = torch.randint(0, 10, (16, 81))
        d = _check(m, m.embed(x), topo, steps=81 * D)
        assert (d.period == 1).all()
    for topo, N, K, n_in in ((Line1D(), 64, 3, 100), (Grid2D(11, 11), 121, 9, 4)):
        m = Tessera(n_in, 10, K, gated=False, monotone=True).eval()
        d = _check(m, m.embed(torch.randint(0, n_in, (12, N))), topo, steps=N * 16)
        assert (d.period == 1).all()


def test_addition_labels():
    x, y = addition_batch(4, 6)
    a, b = x // 10, x % 10
    w = 10 ** torch.arange(x.shape[1])
    assert torch.equal(((a + b) * w).sum(1), (y * w).sum(1))


if __name__ == "__main__":
    test_monotone_always_halts()
    test_line_and_grid()
    test_pointer()
    test_addition_labels()
    print("all exactness checks passed")
