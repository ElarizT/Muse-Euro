"""Experiment 1: multi-digit addition.

Train on numbers with at most 10 digits. Test on up to 10,000 digits.
Models: Tessera (discrete), Tessera-continuous (ablation), encoder transformer (RoPE),
and a decoder-only autoregressive transformer (the LLM recipe, digits reversed so the
model emits the least-significant digit first - the format most favourable to it).

Usage: python -m experiments.exp_addition [--quick]
"""
from __future__ import annotations

import argparse
import random
import sys

import torch
import torch.nn.functional as F

from experiments.common import (CKPT, Logger, harden_schedule, load_json, save_json, seed_all,
                                train_supervised, train_tessera)
from tessera.baselines import Transformer
from tessera.core import Line1D, Tessera, certified_answer, settle_dense, settle_reactive
from tessera.tasks import addition_adversarial, addition_batch, longest_propagate_run

TRAIN_MAX = 10
TOPO = Line1D()
PLUS, EQ = 10, 11


# --------------------------------------------------------------------------------------
# Tessera
# --------------------------------------------------------------------------------------

def make_tessera(quantize=True, gated=True):
    return Tessera(100, 10, 3, state_dim=16, width=48, hidden=128, quantize=quantize, gated=gated)


def write_schedule(peak, steps, floor=0.01):
    """Ramp the write cost up over the first quarter, then decay it: a constant write cost
    eventually dominates the vanishing answer loss and starts closing gates that are
    needed (observed as a late collapse)."""
    import math

    def w(it):
        if peak == 0:
            return 0.0
        q = steps // 4
        if it < q:
            return peak * it / q
        p = (it - q) / max(1, steps - q)
        return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * p))
    return w


@torch.no_grad()
def validation_score(model, n_samples=512):
    """In-distribution only (9-10 digits): exact accuracy x certified-halting rate."""
    g = torch.Generator().manual_seed(4242)
    acc, cert = [], []
    for n in (9, 10):
        for heavy in (0.0, 1.0):
            x, y = addition_batch(n_samples // 4, n, carry_heavy=heavy, gen=g)
            e = model.embed(x)
            r = settle_dense(model, e, TOPO, 3 * n + 20) if model.quantize else \
                settle_dense(model, e, TOPO, 3 * n + 20, tol=1e-3)
            pred, c = certified_answer(model, e, TOPO, r) if model.quantize else \
                (model.readout(e, r.state).argmax(-1), r.halted)
            acc.append((pred == y).all(-1).float())
            cert.append(c.float())
    return torch.cat(acc).mean().item() + 0.5 * torch.cat(cert).mean().item()


def train_tessera_addition(quantize, steps, log, seed=0, gated=True, settle_w=1.0, write_w=0.1,
                           lr=2e-3, decay_write=True, deep_sup=False, harden=False):
    seed_all(seed)
    model = make_tessera(quantize, gated)

    def sample(it):
        n = random.randint(1, TRAIN_MAX)
        x, y = addition_batch(128, n)
        if deep_sup:
            need = n + 3                      # a carry can need to cross every digit
            T = random.randint(need, 3 * need + 6)
            return x, TOPO, y, T, dict(sup_from=need)
        T = random.randint(n + 4, 3 * n + 10)
        return x, TOPO, y, T, {}

    def ev():
        model.eval()
        r = eval_tessera(model, [TRAIN_MAX, 100], n_samples=256, reactive=False)
        model.train()
        return " | ".join(f"n{k}: acc {v['acc']:.3f} halt {v['halt_rate']:.2f}" for k, v in r.items())

    ww = write_schedule(write_w, steps) if decay_write else write_w
    alpha = harden_schedule(steps) if (harden and quantize) else None
    sw = (lambda it: settle_w if alpha(it) > 0 else 0.0) if alpha else settle_w
    train_tessera(model, sample, steps, lr=lr, log=log, eval_fn=ev, eval_every=500,
                  settle_w=sw, write_w=ww, select_fn=lambda: validation_score(model), alpha_fn=alpha)
    return model


@torch.no_grad()
def run_tessera(model, x, reactive, max_steps):
    """Returns (answer, certified, settle result)."""
    e = model.embed(x)
    if reactive:
        r = settle_reactive(model, e, TOPO, max_steps)
    elif model.quantize:
        r = settle_dense(model, e, TOPO, max_steps)
    else:
        r = settle_dense(model, e, TOPO, max_steps, tol=1e-3)
    if model.quantize:
        pred, cert = certified_answer(model, e, TOPO, r)
    else:
        pred, cert = model.readout(e, r.state).argmax(-1), r.halted
    return pred, cert, r


@torch.no_grad()
def eval_tessera(model, lengths, n_samples=500, reactive=True, dist="random", batch=250):
    out = {}
    for n in lengths:
        accs, halts, steps, upd, upd_dense, runs, fixed = [], [], [], [], [], [], []
        left = n_samples
        while left > 0:
            B = min(batch, left, max(1, 200_000 // (n + 1)))
            left -= B
            if dist == "adversarial":
                x, y = addition_adversarial(B, n)
            else:
                x, y = addition_batch(B, n, carry_heavy=0.0 if dist == "random" else 1.0)
            max_steps = 2 * n + 50
            pred, cert, r = run_tessera(model, x, reactive and model.quantize, max_steps)
            accs.append((pred == y).all(-1).float())
            halts.append(cert.float())
            fixed.append((r.period == 1).float())
            steps.append(torch.where(r.halted, r.steps, torch.full_like(r.steps, max_steps)).float())
            upd.append(r.updates.float())
            upd_dense.append(((torch.where(r.halted, r.steps, torch.full_like(r.steps, max_steps)))
                              * x.shape[1]).float())
            runs.append(longest_propagate_run(x).float())
        cat = lambda t: torch.cat(t)
        acc, halt, st, up, ud, ru, fx = map(cat, (accs, halts, steps, upd, upd_dense, runs, fixed))
        out[n] = dict(acc=acc.mean().item(), halt_rate=halt.mean().item(), fixed_point_rate=fx.mean().item(),
                      steps_mean=st.mean().item(), steps_max=st.max().item(),
                      updates_per_cell=(up / (n + 1)).mean().item(),
                      dense_updates_per_cell=(ud / (n + 1)).mean().item(),
                      flops_per_problem=(up.mean() * model.flops_per_update()
                                         + (n + 1) * model.flops_per_readout()).item(),
                      acc_when_halted=(acc[halt > 0].mean().item() if (halt > 0).any() else None),
                      acc_when_not_halted=(acc[halt == 0].mean().item() if (halt == 0).any() else None),
                      longest_run_mean=ru.mean().item(),
                      _steps=st.tolist()[:300], _runs=ru.tolist()[:300])
    return out


# --------------------------------------------------------------------------------------
# Transformers
# --------------------------------------------------------------------------------------

def train_nar(steps, log, seed=0):
    seed_all(seed)
    model = Transformer(100, 10, d=128, L=4, h=4, ff=512, causal=False, rope=True)

    def sample(it):
        n = random.randint(1, TRAIN_MAX)
        x, y = addition_batch(128, n)
        return (lambda: model(x)), y, None

    def ev():
        model.eval()
        r = eval_nar(model, [TRAIN_MAX, 20], n_samples=256)
        model.train()
        return " | ".join(f"n{k}: acc {v['acc']:.3f}" for k, v in r.items())

    train_supervised(model, sample, steps, lr=1e-3, log=log, eval_fn=ev, eval_every=500)
    return model


@torch.no_grad()
def eval_nar(model, lengths, n_samples=500, dist="random"):
    out = {}
    for n in lengths:
        accs, left = [], n_samples
        while left > 0:
            B = min(250, left, max(1, 100_000 // (n + 1)))
            left -= B
            if dist == "adversarial":
                x, y = addition_adversarial(B, n)
            else:
                x, y = addition_batch(B, n, carry_heavy=0.0 if dist == "random" else 1.0)
            accs.append((model(x).argmax(-1) == y).all(-1).float())
        out[n] = dict(acc=torch.cat(accs).mean().item(), flops_per_problem=model.flops(n + 1))
    return out


def ar_tokens(x, y):
    """[a digits] + [b digits] = [sum digits], all least-significant first."""
    a, b = x[:, :-1] // 10, x[:, :-1] % 10
    B = x.shape[0]
    prompt = torch.cat([a, torch.full((B, 1), PLUS), b, torch.full((B, 1), EQ)], 1)
    return prompt, y


def train_ar(steps, log, seed=0):
    seed_all(seed)
    model = Transformer(12, 12, d=128, L=4, h=4, ff=512, causal=True, rope=True)

    def sample(it):
        n = random.randint(1, TRAIN_MAX)
        x, y = addition_batch(128, n)
        prompt, ans = ar_tokens(x, y)
        seq = torch.cat([prompt, ans], 1)
        inp, tgt = seq[:, :-1], seq[:, 1:]
        mask = torch.zeros_like(tgt, dtype=torch.bool)
        mask[:, prompt.shape[1] - 1:] = True                 # loss only on the answer
        return (lambda: model(inp)), tgt, mask

    def ev():
        model.eval()
        r = eval_ar(model, [TRAIN_MAX, 20], n_samples=256)
        model.train()
        return " | ".join(f"n{k}: acc {v['acc']:.3f}" for k, v in r.items())

    train_supervised(model, sample, steps, lr=1e-3, log=log, eval_fn=ev, eval_every=500)
    return model


@torch.no_grad()
def ar_generate(model, prompt, n_out):
    caches = [dict() for _ in model.blocks]
    logits = model(prompt, caches=caches, offset=0)
    nxt = logits[:, -1, :10].argmax(-1)
    out, pos = [nxt], prompt.shape[1]
    for _ in range(n_out - 1):
        logits = model(nxt[:, None], caches=caches, offset=pos)
        pos += 1
        nxt = logits[:, -1, :10].argmax(-1)
        out.append(nxt)
    return torch.stack(out, 1)


@torch.no_grad()
def eval_ar(model, lengths, n_samples=500, dist="random"):
    out = {}
    for n in lengths:
        accs, left = [], n_samples
        while left > 0:
            B = min(250, left, max(1, 50_000 // (n + 1)))
            left -= B
            if dist == "adversarial":
                x, y = addition_adversarial(B, n)
            else:
                x, y = addition_batch(B, n, carry_heavy=0.0 if dist == "random" else 1.0)
            prompt, ans = ar_tokens(x, y)
            accs.append((ar_generate(model, prompt, n + 1) == ans).all(-1).float())
        N = 3 * n + 3
        out[n] = dict(acc=torch.cat(accs).mean().item(), flops_per_problem=model.flops(N))
    return out


# --------------------------------------------------------------------------------------
# Analyses
# --------------------------------------------------------------------------------------

@torch.no_grad()
def overthinking_curve(model, n=50, horizons=(10, 20, 50, 100, 200, 500, 1000, 2000), B=200):
    """Accuracy after running EXACTLY t steps, far beyond the training horizon (<= 40)."""
    torch.manual_seed(7)
    x, y = addition_batch(B, n, carry_heavy=0.5)
    e = model.embed(x)
    s = model.init_state(B, x.shape[1])
    res, t = {}, 0
    for h in horizons:
        while t < h:
            s = model.step(e, s, TOPO)
            t += 1
        res[h] = (model.readout(e, s).argmax(-1) == y).all(-1).float().mean().item()
    return res


@torch.no_grad()
def state_semantics(model, n=60, B=300):
    """What do the learned discrete states mean? Cross-tabulate fixed-point codes with the
    true carry into / out of each cell, and transient codes with 'carry not yet known'."""
    torch.manual_seed(3)
    x, y = addition_batch(B, n, carry_heavy=0.5)
    a, b = x // 10, x % 10
    cin = torch.zeros_like(x)
    c = torch.zeros(B, dtype=torch.long)
    for i in range(x.shape[1]):
        cin[:, i] = c
        c = (a[:, i] + b[:, i] + c) // 10
    cout = (a + b + cin) // 10
    e = model.embed(x)
    s = model.init_state(B, x.shape[1])
    history = [s]
    for _ in range(3 * n):
        s = model.step(e, s, TOPO)
        history.append(s)
    H = torch.stack(history)                                   # T,B,N,D
    final = H[-1]
    bits = (final > 0).long()
    code = (bits * (2 ** torch.arange(bits.shape[-1]))).sum(-1)    # B,N  integer code
    table = {}
    for cd in code.unique().tolist():
        m = code == cd
        table[cd] = dict(count=int(m.sum()),
                         carry_out_1=float(cout[m].float().mean()),
                         carry_in_1=float(cin[m].float().mean()),
                         digit_sum_mean=float((a + b)[m].float().mean()))
    # transient codes: codes that occur during settling but never at a fixed point
    hb = (H > 0).long()
    hcode = (hb * (2 ** torch.arange(hb.shape[-1]))).sum(-1)       # T,B,N
    fixed_codes = set(code.unique().tolist())
    trans = {}
    for cd in hcode.unique().tolist():
        if cd in fixed_codes:
            continue
        m = hcode == cd
        trans[cd] = int(m.sum())
    # how well does the fixed-point code predict carry_out (purity)?
    purity = sum(max(v["carry_out_1"], 1 - v["carry_out_1"]) * v["count"] for v in table.values()) \
        / sum(v["count"] for v in table.values())
    # information flow: step at which each cell first reaches its final code
    settled_at = torch.full(code.shape, H.shape[0] - 1)
    for t in range(H.shape[0] - 1, -1, -1):
        same = (hcode[t] == code)
        settled_at = torch.where(same, torch.full_like(settled_at, t), settled_at)
        if t < H.shape[0] - 1:
            pass
    # cells settle late exactly when they sit inside a propagate run: distance to the
    # nearest position where the carry is locally determined
    prop = (a + b == 9)
    dist = torch.zeros_like(x)
    run = torch.zeros(B, dtype=torch.long)
    for i in range(x.shape[1]):
        dist[:, i] = run
        run = torch.where(prop[:, i], run + 1, torch.zeros_like(run))
    corr = torch.corrcoef(torch.stack([settled_at.flatten().float(), dist.flatten().float()]))[0, 1]
    return dict(n_fixed_codes=len(table), fixed_codes=table, n_transient_codes=len(trans),
                transient_counts=trans, carry_out_purity=purity,
                corr_settle_time_vs_chain_distance=float(corr))


def _codes(s):
    bits = (s > 0).long()
    return (bits * (2 ** torch.arange(bits.shape[-1]))).sum(-1)


class _Table:
    """Exact lookup table: integer key -> value, vectorised with searchsorted."""

    def __init__(self, keys: torch.Tensor, vals: torch.Tensor):
        order = torch.argsort(keys)
        self.k, self.v = keys[order], vals[order]

    def __call__(self, q: torch.Tensor) -> torch.Tensor:
        pos = torch.searchsorted(self.k, q).clamp(max=len(self.k) - 1)
        return torch.where(self.k[pos] == q, self.v[pos], torch.full_like(q, -1))


def _mixed_radix(cols, radices):
    key = torch.zeros_like(cols[0])
    for c, r in zip(cols, radices):
        key = key * r + c
    return key


@torch.no_grad()
def extract_rule(model, samples_per_len=400, test_lengths=(100, 1000, 10000), test_samples=50):
    """Compile the trained network into an explicit lookup table and check that the table
    alone (no neural network) reproduces it on numbers 1000x longer than training.

    Transitions are collected ONLY from runs on training-sized problems (<= 10 digits).
    We then search for the smallest key that determines the next state, e.g. "digit
    sum of the cell + state code of the left neighbour + own state code".
    """
    feats, read_rows = [], []
    for n in range(1, TRAIN_MAX + 1):
        for heavy in (0.0, 1.0):
            x, y = addition_batch(samples_per_len, n, carry_heavy=heavy)
            e = model.embed(x)
            s = model.init_state(*x.shape)
            for _ in range(3 * n + 10):
                c = _codes(s)
                s = model.step(e, s, TOPO)
                feats.append(_neigh_rows(x, c, _codes(s)))
            pred = model.readout(e, s).argmax(-1)
            read_rows.append(torch.stack([x.flatten(), _codes(s).flatten(), pred.flatten()], -1))
    R = torch.unique(torch.cat(feats), dim=0)          # x_l,x,x_r, c_l,c,c_r, next
    RR = torch.unique(torch.cat(read_rows), dim=0)     # x, c, digit
    used = torch.unique(torch.cat([R[:, 3:].flatten(), RR[:, 1]]))
    used = used[used >= 0]
    S = len(used)
    remap = lambda c: torch.where(c < 0, torch.full_like(c, S), torch.searchsorted(used, c.clamp(min=0)))
    sig = lambda xx: torch.where(xx < 0, xx, xx // 10 + xx % 10)
    # candidate keys: (name, function rows -> list of (column, radix))
    X, C = 101, S + 2
    cand = {
        "3 inputs + 3 states": lambda r: [(r[:, 0] + 1, X), (r[:, 1] + 1, X), (r[:, 2] + 1, X),
                                          (remap(r[:, 3]), C), (remap(r[:, 4]), C), (remap(r[:, 5]), C)],
        "own input + 3 states": lambda r: [(r[:, 1] + 1, X), (remap(r[:, 3]), C), (remap(r[:, 4]), C),
                                           (remap(r[:, 5]), C)],
        "own input + left & own state": lambda r: [(r[:, 1] + 1, X), (remap(r[:, 3]), C), (remap(r[:, 4]), C)],
        "own digit-sum + 3 states": lambda r: [(sig(r[:, 1]) + 1, 20), (remap(r[:, 3]), C), (remap(r[:, 4]), C),
                                               (remap(r[:, 5]), C)],
        "own digit-sum + left & own state": lambda r: [(sig(r[:, 1]) + 1, 20), (remap(r[:, 3]), C),
                                                       (remap(r[:, 4]), C)],
    }
    report = {"distinct_transitions": int(R.shape[0]), "state_codes_used": S, "keys": {}}
    best = None
    for name, fn in cand.items():
        parts = fn(R)
        key = _mixed_radix([p[0] for p in parts], [p[1] for p in parts])
        uk, inv = torch.unique(key, return_inverse=True)
        out = remap(R[:, 6])
        lo = torch.full((len(uk),), 1 << 30).scatter_reduce(0, inv, out, "amin")
        hi = torch.full((len(uk),), -1).scatter_reduce(0, inv, out, "amax")
        conflicts = int((lo != hi).sum())
        report["keys"][name] = {"entries": int(len(uk)), "conflicting_entries": conflicts}
        if conflicts == 0 and (best is None or len(uk) < len(best[2])):
            best = (name, fn, uk, lo)
    # readout: is the digit a function of (digit-sum, own state)?
    rk = _mixed_radix([sig(RR[:, 0]) + 1, remap(RR[:, 1])], [20, C])
    ruk, rinv = torch.unique(rk, return_inverse=True)
    rlo = torch.full((len(ruk),), 99).scatter_reduce(0, rinv, RR[:, 2], "amin")
    rhi = torch.full((len(ruk),), -1).scatter_reduce(0, rinv, RR[:, 2], "amax")
    report["readout_by_sum_and_state_deterministic"] = bool((rlo == rhi).all())
    report["readout_entries"] = int(len(ruk))
    if best is None:
        return report
    name, fn, uk, lo = best
    report["smallest_deterministic_key"] = name
    report["table_entries"] = int(len(uk))
    table = _Table(uk, lo)
    rtable = _Table(ruk, rlo)

    # run the table as a plain automaton - no neural network involved
    init = remap(_codes(model.init_state(1, 1)).flatten())[0]
    tests = {}
    for n in test_lengths:
        for dist in ("random", "adversarial"):
            if dist == "adversarial":
                x, y = addition_adversarial(2, n)
            else:
                x, y = addition_batch(test_samples if n <= 1000 else 10, n, carry_heavy=0.0)
            c = torch.full(x.shape, int(init), dtype=torch.long)          # compact codes
            unseen, steps = 0, 0
            for _ in range(2 * n + 50):
                rows = _neigh_rows(x, used[c.clamp(max=S - 1)] * (c < S) - (c >= S).long(), None)
                nxt = table(_mixed_radix(*zip(*fn(rows)))).view(x.shape)
                unseen += int((nxt < 0).sum())
                nxt = torch.where(nxt < 0, torch.full_like(nxt, S + 1), nxt)
                steps += 1
                if torch.equal(nxt, c):
                    break
                c = nxt
            dig = rtable(_mixed_radix([sig(x).flatten() + 1, c.flatten()], [20, C])).view(x.shape)
            tests[f"{dist}_{n}"] = dict(acc=(dig == y).all(-1).float().mean().item(),
                                        unseen_configurations=unseen, steps=steps)
    report["table_automaton"] = tests
    if name.startswith("own digit-sum") and len(uk) <= 400:
        letters = [chr(ord("A") + i) for i in range(S)] + ["|", "?"]
        rows = []
        for k, o in zip(uk.tolist(), lo.tolist()):
            digs = []
            radices = [20] + [C] * (3 if "3 states" in name else 2)
            for r in reversed(radices):
                digs.append(k % r)
                k //= r
            digs = digs[::-1]
            rows.append([digs[0] - 1] + [letters[d] for d in digs[1:]] + [letters[o]])
        report["table"] = rows
        report["init_state"] = letters[int(init)]
        report["readout_table"] = [[k // C - 1, letters[k % C], d] for k, d in zip(ruk.tolist(), rlo.tolist())]
    return report


def _neigh_rows(x, c, c_next):
    """Rows (x_l, x, x_r, c_l, c, c_r[, next]) for every cell; -1 marks the edge."""
    xp = F.pad(x, (1, 1), value=-1)
    cp = F.pad(c, (1, 1), value=-1)
    cols = [xp[:, :-2], xp[:, 1:-1], xp[:, 2:], cp[:, :-2], cp[:, 1:-1], cp[:, 2:]]
    if c_next is not None:
        cols.append(c_next)
    return torch.stack(cols, -1).reshape(-1, len(cols))


# --------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--write_w", type=float, default=0.0)   # selected recipe: gate, no write cost
    ap.add_argument("--const_write", action="store_true")
    ap.add_argument("--deep_sup", action="store_true")
    ap.add_argument("--harden", action="store_true", help="final recipe: continuous -> discrete curriculum")
    ap.add_argument("--no_gate", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--eval_only", default="", help="checkpoint tag to evaluate instead of training")
    args = ap.parse_args()
    q = args.quick
    tag = args.tag
    log = Logger("addition" + tag)
    steps_t = args.steps or (600 if q else 4000)
    steps_b = 600 if q else 6000
    lengths = [10, 20, 50, 100, 200, 500, 1000] if not q else [10, 20, 100]
    big = [2000, 5000, 10000] if not q else [1000]
    results = {"train_max_digits": TRAIN_MAX}
    torch.set_num_threads(args.threads)

    only = set(args.only.split(",")) if args.only else {"tessera", "cont_plain", "cont_plain_extra", "nar", "ar"}

    if "tessera" in only:
        log("== Tessera (discrete)")
        if args.eval_only:
            tes = make_tessera(True, gated=not args.no_gate)
            tes.load_state_dict(torch.load(f"{CKPT}/addition_tessera{args.eval_only}.pt"))
        else:
            tes = train_tessera_addition(True, steps_t, log, lr=args.lr, write_w=args.write_w,
                                         decay_write=not args.const_write, deep_sup=args.deep_sup,
                                         harden=args.harden, gated=not args.no_gate)
        torch.save(tes.state_dict(), f"{CKPT}/addition_tessera{tag}.pt")
        tes.eval()
        log("eval random")
        r = {"params": tes.n_params(), "flops_per_update": tes.flops_per_update()}
        r["random"] = eval_tessera(tes, lengths, n_samples=300 if not q else 100)
        r["random"].update(eval_tessera(tes, big, n_samples=60 if not q else 20))
        r["carry_heavy"] = eval_tessera(tes, lengths, n_samples=300 if not q else 100, dist="heavy")
        r["adversarial"] = eval_tessera(tes, [10, 100, 1000] + ([10000] if not q else []),
                                        n_samples=4, dist="adversarial")
        # exactness check: reactive == dense on a sample
        x, y = addition_batch(64, 200, carry_heavy=0.5)
        _, _, rd = run_tessera(tes, x, False, 500)
        _, _, rr = run_tessera(tes, x, True, 500)
        r["reactive_equals_dense"] = bool(torch.equal(rd.state, rr.state) and torch.equal(rd.steps, rr.steps)
                                          and torch.equal(rd.period, rr.period))
        r["overthinking"] = overthinking_curve(tes)
        r["semantics"] = state_semantics(tes)
        torch.manual_seed(21)
        x, y = addition_batch(60, 1000, carry_heavy=0.3)
        pred, cert, rr = run_tessera(tes, x, True, 2050)
        r["ripple_n1000_same_set"] = dict(acc=(pred == y).all(-1).float().mean().item(),
                                          updates_per_cell=(rr.updates.float() / x.shape[1]).mean().item(),
                                          certified=cert.float().mean().item())
        r["rule_extraction"] = extract_rule(tes, samples_per_len=300 if not q else 50,
                                            test_lengths=(100, 1000) if q else (100, 1000, 10000))
        results["tessera"] = r
        save_json(f"addition_tessera{tag}.json", r)
        log("tessera", {k: (v["acc"], v["halt_rate"]) for k, v in r["random"].items()})

    if "cont" in only:
        log("== Tessera-continuous (ablation: same model, no quantiser)")
        con = train_tessera_addition(False, steps_t, log, lr=args.lr, write_w=args.write_w,
                                     decay_write=not args.const_write, deep_sup=args.deep_sup)
        torch.save(con.state_dict(), f"{CKPT}/addition_continuous.pt")
        con.eval()
        r = {"params": con.n_params()}
        r["random"] = eval_tessera(con, lengths, n_samples=300 if not q else 100, reactive=False)
        r["overthinking"] = overthinking_curve(con)
        results["continuous"] = r
        save_json("addition_continuous.json", r)
        log("continuous", {k: (v["acc"], v["halt_rate"]) for k, v in r["random"].items()})

    if "cont_plain" in only:
        log("== Tessera-continuous-plain (ablation: no quantiser, no gate, no settle/write losses)")
        con = train_tessera_addition(False, steps_t, log, gated=False, settle_w=0.0, write_w=0.0)
        torch.save(con.state_dict(), f"{CKPT}/addition_continuous_plain.pt")
        con.eval()
        r = {"params": con.n_params()}
        r["random"] = eval_tessera(con, lengths, n_samples=300 if not q else 100, reactive=False)
        r["overthinking"] = overthinking_curve(con)
        results["continuous_plain"] = r
        save_json("addition_continuous_plain.json", r)
        log("continuous_plain", {k: (v["acc"], v["halt_rate"]) for k, v in r["random"].items()})

    if "cont_plain_extra" in only:
        log("== continuous-plain: extra evaluation (longer and adversarial)")
        con = make_tessera(False, gated=False)
        con.load_state_dict(torch.load(f"{CKPT}/addition_continuous_plain.pt"))
        con.eval()
        r = load_json("addition_continuous_plain.json")
        r["random"].update({str(k): v for k, v in
                            eval_tessera(con, [2000, 5000], n_samples=60, reactive=False).items()})
        r["adversarial"] = eval_tessera(con, [10, 100, 1000, 3000], n_samples=4, reactive=False,
                                        dist="adversarial")
        r["carry_heavy"] = eval_tessera(con, [10, 100, 1000], n_samples=100, reactive=False,
                                        dist="heavy")
        # event-driven execution needs a threshold for a continuous state: accuracy vs compute
        torch.manual_seed(21)
        x, y = addition_batch(60, 1000, carry_heavy=0.3)
        e = con.embed(x)
        sweep = {}
        for tol in (0.3, 0.1, 0.03, 0.01, 0.003, 0.001):
            rr = settle_reactive(con, e, TOPO, 2050, tol=tol)
            pred = con.readout(e, rr.state).argmax(-1)
            sweep[str(tol)] = dict(acc=(pred == y).all(-1).float().mean().item(),
                                   updates_per_cell=(rr.updates.float() / x.shape[1]).mean().item(),
                                   halted=rr.halted.float().mean().item())
        r["approx_ripple_n1000"] = sweep
        save_json("addition_continuous_plain.json", r)
        log("continuous_plain approx ripple", sweep)
        log("continuous_plain extra", {k: v["acc"] for k, v in r["random"].items()},
            {k: v["acc"] for k, v in r["adversarial"].items()})

    if "nar" in only:
        log("== Encoder transformer (RoPE)")
        nar = train_nar(steps_b, log)
        torch.save(nar.state_dict(), f"{CKPT}/addition_nar.pt")
        nar.eval()
        r = {"params": nar.n_params()}
        r["random"] = eval_nar(nar, lengths, n_samples=300 if not q else 100)
        r["adversarial"] = eval_nar(nar, [10, 100], n_samples=4, dist="adversarial")
        results["nar_transformer"] = r
        save_json("addition_nar.json", r)
        log("nar", {k: v["acc"] for k, v in r["random"].items()})

    if "ar" in only:
        log("== Autoregressive transformer (LLM recipe, RoPE, reversed digits)")
        ar = train_ar(steps_b, log)
        torch.save(ar.state_dict(), f"{CKPT}/addition_ar.pt")
        ar.eval()
        r = {"params": ar.n_params()}
        r["random"] = eval_ar(ar, [l for l in lengths if l <= 200] if not q else lengths,
                              n_samples=300 if not q else 100)
        r["adversarial"] = eval_ar(ar, [10, 100], n_samples=4, dist="adversarial")
        results["ar_transformer"] = r
        save_json("addition_ar.json", r)
        log("ar", {k: v["acc"] for k, v in r["random"].items()})


if __name__ == "__main__":
    main()
