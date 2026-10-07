"""Round 3 probe: how far down a chain does each definition cell know its variable's value?

Reads the value head (trained on chains of at most 8 hops) at the byte that completes each
definition "x=y", for chains of 11 hops, after T iterations of the settling core, and, with
adaptive settling, how many iterations each definition cell ran before its state settled.
Then asks for variables at a given depth inside chains of 12 hops (the test asks for the
deepest), to see whether answers fail with the depth asked for or with the problem's size.

    python -m experiments.probe_lm3            # writes results/lm3_probe.json
"""
import json
import os
import random

import torch

import experiments.exp_lm3 as E

HOPS, N = 11, 64
SETTINGS = [0, 1, 2, 4, 8, 12, "eps0.1"]


def problems(seed=11):
    rng, out = random.Random(seed), []
    for _ in range(N):
        text, spans, aux = E.chain_problem(rng, [HOPS, HOPS], queries="head")
        w, _, start = E.eval_window(rng, (text, spans))
        defs = text.split("?")[0].split(";")
        ref = {d[0]: d[2] for d in defs}
        depth = {}
        for d in defs:                      # depth = links between the variable and its number
            v, k = d[0], 0
            while not ref[v].isdigit():
                v, k = ref[v], k + 1
            depth[d[0]] = k
        out.append((w, [(start + p, val, depth[defs[i][0]]) for i, (p, val) in enumerate(aux)]))
    return out


@torch.no_grad()
def adaptive_features(m, x, eps, T_max=32):
    """CellStackCore.adaptive, returning the value head's input and the iterations each cell ran."""
    s = m.encode(x)
    active, used = torch.ones(x.shape, dtype=torch.bool), torch.zeros(x.shape)
    for _ in range(T_max):
        new = m.core(s)
        change = (new - s).norm(dim=-1) / new.norm(dim=-1).clamp_min(1e-6)
        s = torch.where(active.unsqueeze(-1), new, s)
        used += active.float()
        active = active & (change >= eps)
        if not active.any():
            break
    for b in m.post:
        s = b(s)
    return m.lnr(s), used


@torch.no_grad()
def probe(name, settings, rows):
    m = E.make(name)
    m.load_state_dict(torch.load(f"{E.CKPT}/lm3_{name}.pt"))
    m.eval()
    res = {}
    for st in settings:
        right, iters, tot = {}, {}, {}
        for w, items in rows:
            x = torch.tensor(list(w))[None, :E.CTX]
            if isinstance(st, str):
                h, used = adaptive_features(m, x, float(st[3:]))
            else:
                h, used = m.features(x, T=st), None
            pred = m.aux_head(h)[0].argmax(-1)
            for p, val, dep in items:
                right[dep] = right.get(dep, 0) + int(pred[p] == val)
                tot[dep] = tot.get(dep, 0) + 1
                if used is not None:
                    iters[dep] = iters.get(dep, 0) + used[0, p].item()
        key = st if isinstance(st, str) else "default" if st is None else f"T{st}"
        res[key] = {"value_known": {d: right[d] / tot[d] for d in sorted(tot)}}
        if iters:
            res[key]["iterations"] = {d: iters[d] / tot[d] for d in sorted(tot)}
        print(name, key, "value known at depth 0..:", " ".join(f"{100 * v:.0f}" for v in res[key]["value_known"].values()),
              *(["| iterations:", " ".join(f"{v:.1f}" for v in res[key]["iterations"].values())] if iters else []))
    return res


def depth_queries(d, n=200, seed=5):
    """Two chains of 12 hops; the question asks for the variable d links from chain 0's number."""
    rng, items = random.Random(seed), []
    for _ in range(n):
        text, _, _ = E.chain_problem(rng, [12, 12], queries="head")
        defs = text.split("?")[0]
        ref = {x[0]: x[2] for x in defs.split(";")}
        path = [text.split("?")[1][0]]                  # from chain 0's head down to its root
        while not ref[path[-1]].isdigit():
            path.append(ref[path[-1]])
        q, val = path[len(path) - 1 - d], ref[path[-1]]
        s = defs + f"?{q}="
        items.append(E.eval_window(rng, (s + val + "\n", [(len(s), val, d)])))
    return items


def answers_by_depth(name, settings, depths=(1, 4, 6, 8, 10, 12)):
    m = E.make(name)
    m.load_state_dict(torch.load(f"{E.CKPT}/lm3_{name}.pt"))
    res = {}
    for st in settings:
        T, eps = (None, float(st[3:])) if st.startswith("eps") else (int(st[1:]), None)
        res[st] = {d: E.problem_accuracy(m, depth_queries(d), T=T, eps=eps)[0] for d in depths}
        print(name, st, "answer when asking at depth", " ".join(f"{d}:{100 * a:.0f}" for d, a in res[st].items()))
    return res


def main():
    torch.set_num_threads(4)
    rows = problems()
    out = {"hops": HOPS, "problems": N,
           "note": "value head accuracy at the byte completing each definition, by the definition's depth "
                   "(links to its number; 0 = 'a=7'); chains of 11 hops, training chains had at most 8",
           "gpt-aux": probe("gpt-aux", [None], rows),
           "hybrid2-aux": probe("hybrid2-aux", SETTINGS, rows),
           "answers_by_queried_depth": {
               "note": "two chains of 12 hops, 200 problems per depth; the question asks for the variable at "
                       "that depth of chain 0 (the round-3 test asks for the deepest)",
               "hybrid2-aux": answers_by_depth("hybrid2-aux", ["T4", "T8", "eps0.1"])}}
    with open(os.path.join(E.ROOT_RES, "lm3_probe.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
