"""Figures and tables for the real-world benchmarks (results/BENCHMARKS.md, results/figures/bench_*).

Reads results/clrs_*.json, results/sudoku_*.json, results/lm_*.json, results/lm2_*.json and the LM training logs.
"""
from __future__ import annotations

import json
import os
import re

from experiments.make_figures import BAND, FIG, INK, INK2, MUTED, RES, S1, S2, S3, S4, SURFACE, finish, load, plt

CLRS_ALGS = [  # display order: shortest paths / trees first, then DFS-family algorithms
    ("bfs", "BFS"), ("bellman_ford", "Bellman-Ford"), ("dijkstra", "Dijkstra"),
    ("dag_shortest_paths", "DAG shortest paths"), ("mst_prim", "MST-Prim"), ("mst_kruskal", "MST-Kruskal"),
    ("topological_sort", "Topological sort"), ("articulation_points", "Articulation points"),
    ("bridges", "Bridges"), ("dfs", "DFS"), ("strongly_connected_components", "SCC"),
]
# Triplet-GMPNN WITH hints, single-task, OOD n=64 (Ibarz et al., 2022, Table 1). Transcribed
# from secondary sources (the paper sites are not reachable from the build environment);
# values marked * disagreed across sources by up to ~3 points.
PUBLISHED = {"bfs": 99.73, "bellman_ford": 97.39, "dijkstra": 96.05, "dag_shortest_paths": 98.19,
             "mst_prim": 86.39, "mst_kruskal": 89.80, "topological_sort": 87.27,
             "articulation_points": 88.32, "bridges": 93.99, "dfs": 47.79,
             "strongly_connected_components": 43.43}
UNCERTAIN = {"articulation_points", "bridges", "dag_shortest_paths"}
SUDOKU_SETS = [("test_kaggle", "Kaggle (easy)"), ("test_clue17", "17-clue"),
               ("test_magictour1465", "Magictour top-1465"), ("test_forum_hardest", "Forum hardest"),
               ("test_forum_11plus", "Forum hardest, rating 11+")]
LM_MODELS = [("gpt", "Transformer (GPT, RoPE)", S2), ("tessera-c", "Tessera-C (links)", S1),
             ("tessera-d", "Tessera-D (links, discrete)", S3), ("tessera-loc", "Tessera-C, no links", S4)]


def pct(v, nd=1):
    return "—" if v is None else f"{100 * v:.{nd}f}"


def pc(v):
    """a rate as a whole percentage, with the % sign"""
    return "—" if v is None else f"{100 * v:.0f}%"


def num(v, nd=1):
    return "—" if v is None else f"{v:.{nd}f}"


# --------------------------------------------------------------------------------------
# CLRS-30
# --------------------------------------------------------------------------------------

def clrs_rows(split="test"):
    rows = []
    for alg, name in CLRS_ALGS:
        t, f, m = (load(f"clrs_{alg}_{k}.json") for k in ("tessera", "tessera-free", "mpnn"))
        if t is None and f is None and m is None:
            continue
        g = lambda r, key, sub="score": r[key][sub] if r and key in r else None  # noqa: E731
        rows.append(dict(
            alg=alg, name=name,
            tessera=g(t, split), cert=g(t, split, "certified"), steps=g(t, split, "steps_mean"),
            free=g(f, split), free_cert=g(f, split, "certified"),
            mpnn=g(m, split), mpnn2=g(m, split + "_2x_steps"), mpnn_half=g(m, split + "_half_steps"),
            published=PUBLISHED.get(alg) if split == "test" else None))
    return rows


def clrs_table(split="test"):
    rows = clrs_rows(split)
    if not rows:
        return ""
    pub = split == "test"
    out = ["| Algorithm | **Tessera** (monotone) | certified | steps to fixed point | Tessera-free | certified "
           "| MPNN, oracle steps | MPNN, 2× steps | MPNN, ½× steps |" + (" Triplet-GMPNN *with hints* |" if pub else ""),
           "|---|---|---|---|---|---|---|---|---|" + ("---|" if pub else "")]
    for r in rows:
        p = ""
        if pub:
            p = f" {r['published']:.1f}{'*' if r['alg'] in UNCERTAIN else ''} |" if r["published"] is not None else " — |"
        out.append(f"| {r['name']} | **{pct(r['tessera'])}** | {pc(r['cert'])} | {num(r['steps'])} | "
                   f"{pct(r['free'])} | {pc(r['free_cert'])} | {pct(r['mpnn'])} | {pct(r['mpnn2'])} | "
                   f"{pct(r['mpnn_half'])} |" + p)
    keys = ("tessera", "cert", "free", "free_cert", "mpnn", "mpnn2", "mpnn_half")
    # Dijkstra's data are identical to Bellman-Ford's: average over the 10 distinct tasks
    have = [r for r in rows if r["alg"] != "dijkstra" and all(r[k] is not None for k in keys)]
    if have:
        avg = {k: sum(r[k] for r in have) / len(have) for k in keys}
        p = ""
        if pub:
            pubs = [r["published"] for r in have]
            p = f" {sum(pubs) / len(pubs):.1f} |" if all(x is not None for x in pubs) else " |"
        out.append(f"| *Average, {len(have)} distinct tasks* | **{pct(avg['tessera'])}** | {pc(avg['cert'])} | | "
                   f"{pct(avg['free'])} | {pc(avg['free_cert'])} | {pct(avg['mpnn'])} | {pct(avg['mpnn2'])} | "
                   f"{pct(avg['mpnn_half'])} |" + p)
    return "\n".join(out)


def clrs_figure():
    rows = [r for r in clrs_rows("test") if r["tessera"] is not None and r["mpnn"] is not None]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(11, 5.4))
    xs = range(len(rows))
    w = 0.2
    bars = [("tessera", "Tessera, monotone state: stops at a certified fixed point (never told how long)", S1, -1.5 * w),
            ("free", "Tessera, free state (bits may be cleared)", S3, -0.5 * w),
            ("mpnn", "MPNN: told the true number of steps (CLRS protocol)", S2, 0.5 * w),
            ("mpnn2", "MPNN: run 2× the true number of steps", S4, 1.5 * w)]
    for key, label, color, dx in bars:
        ax.bar([x + dx for x in xs], [100 * (r[key] or 0) for r in rows], w, color=color, label=label, zorder=3,
               edgecolor=SURFACE, linewidth=1.5)          # surface gap between adjacent bars
    pubs = [(x, r["published"]) for x, r in zip(xs, rows) if r["published"] is not None]
    ax.scatter([p[0] for p in pubs], [p[1] for p in pubs], marker="_", s=420, lw=2.2, color=INK2, zorder=4,
               label="Triplet-GMPNN trained WITH hints (published)")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([r["name"] for r in rows], rotation=28, ha="right")
    ax.set_ylabel("official CLRS score, 64-node test set (%)")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 100)
    ax.set_title("CLRS-30 without hints: trained on ≤16 nodes, tested on the official 64-node graphs", pad=58)
    ax.legend(loc="lower center", fontsize=8.5, ncol=2, bbox_to_anchor=(0.5, 1.0), frameon=False)
    finish(fig, "bench_clrs.png", "Same network and topology for every model; official metric (pointer accuracy / "
                                  "mask F1). One training run each (seed 0, 3,000 steps).")


# --------------------------------------------------------------------------------------
# Sudoku
# --------------------------------------------------------------------------------------

SUDOKU_MODELS = [("tessera-c", "Tessera-C"), ("tessera", "Tessera, free bits"), ("tessera-m", "Tessera, monotone"),
                 ("tf-graph", "Graph transformer"), ("tf", "Transformer")]


def sudoku_results(regime):
    suffix = "" if regime == "hard" else f"_{regime}"
    return [(name, load(f"sudoku_{m}{suffix}.json")) for m, name in SUDOKU_MODELS
            if load(f"sudoku_{m}{suffix}.json") is not None]


def sudoku_table(regime):
    res = sudoku_results(regime)
    if not res:
        return ""
    summ = load("../data/sudoku/summary.json") or {}
    head = "| Test set | DFS guesses | " + " | ".join(f"{n}: solved / blank cells" for n, _ in res) + " |"
    out = [head, "|---|---|" + "---|" * len(res)]
    for key, name in SUDOKU_SETS:
        cells = []
        for _, r in res:
            t = r["test"].get(key)
            cert = f", {pct(t['certified'], 0)}% cert." if t and "certified" in t else ""
            cells.append("—" if t is None else f"{pct(t['solved'])}% / {pct(t['blank_acc'])}%{cert}")
        out.append(f"| {name} | {num(summ.get(key, {}).get('mean_guesses'))} | " + " | ".join(cells) + " |")
    searched = [(n, r) for n, r in res if r.get("search")]
    if searched:
        n_search = sorted({v["n"] for _, r in searched for v in r["search"].values()})
        out += ["", "With reconsideration (best-first search over the model's beliefs; verifier = the Sudoku rules; "
                f"at most 64 settles or forward passes per puzzle; the first {'/'.join(map(str, n_search))} puzzles "
                "of each searched set; the two forum-hardest sets were not searched):", "",
                "| Test set | " + " | ".join(f"{n}: solved (settles per solved puzzle)" for n, _ in searched) + " |",
                "|---|" + "---|" * len(searched)]
        for key, name in SUDOKU_SETS:
            if not any(key in r["search"] for _, r in searched):
                continue
            cells = []
            for _, r in searched:
                t = r["search"].get(key)
                cells.append("—" if t is None else f"{pct(t['solved'])}% ({num(t.get('nodes_mean_solved'))})")
            out.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def sudoku_figure():
    res = dict(sudoku_results("mix"))
    shown = [n for n in ("Tessera-C", "Tessera, free bits", "Graph transformer", "Transformer") if n in res]
    if len(shown) < 2:
        return
    colors = {"Tessera-C": S1, "Tessera, free bits": S3, "Graph transformer": S4, "Transformer": S2}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[5, 3]))
    w = 0.8 / len(shown)
    for ax, part, sets, title in (
            (axes[0], "test", SUDOKU_SETS, "one settle / one forward pass (1,000 puzzles per set)"),
            (axes[1], "search", SUDOKU_SETS[:3], "with reconsideration (≤ 64 settles, verifier)")):
        xs = range(len(sets))
        for j, name in enumerate(shown):
            r = res[name][part]
            dx = (j - (len(shown) - 1) / 2) * w
            ax.bar([x + dx for x in xs], [100 * r[k]["solved"] if k in r else 0 for k, _ in sets], w,
                   color=colors[name], label=name, zorder=3, edgecolor=SURFACE, linewidth=1.2)
        ax.grid(axis="x", visible=False)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([n for _, n in sets], rotation=22, ha="right", fontsize=8.5)
        ax.set_ylim(0, 100)
        ax.set_title(title, fontsize=10.5)
    axes[0].set_ylabel("puzzles solved (%)")
    axes[0].legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Sudoku: trained on 1,000 puzzles of a Sudoku-Extreme-like mix", fontsize=12, fontweight="semibold")
    finish(fig, "bench_sudoku.png", "Tessera-C: 212K params, settles until its state stops changing. Graph transformer: "
                                    "2.2M params, attention restricted to row/column/box. 4,000 training steps each.")


# --------------------------------------------------------------------------------------
# Language modelling
# --------------------------------------------------------------------------------------

def lm_curve(model):
    p = os.path.join(RES, f"lm_{model}.log")
    if not os.path.exists(p):
        return None
    pts = []
    for line in open(p):
        mt = re.search(r"valid\(60k chars\) ([\d.]+) bpc\s+\[(\d+)s\]", line)
        if mt:
            pts.append((int(mt.group(2)) / 60, float(mt.group(1))))
    return pts


def lm_table():
    rows = [(name, load(f"lm_{m}.json")) for m, name, _ in LM_MODELS]
    rows = [(n, r) for n, r in rows if r]
    if not rows:
        return ""
    out = ["| Model | params | MFLOP / char | training steps in budget | valid BPC | **test BPC** |",
           "|---|---|---|---|---|---|"]
    for name, r in rows:
        out.append(f"| {name} | {r['params'] / 1e6:.2f}M | {r['flops_per_char'] / 1e6:.1f} | {r['steps']} | "
                   f"{r['valid_bpc']:.3f} | **{r['test_bpc']:.3f}** |")
    return "\n".join(out)


def lm_figure():
    curves = [(name, color, lm_curve(m)) for m, name, color in LM_MODELS]
    curves = [c for c in curves if c[2] and len(c[2]) >= 2]
    if not curves:
        return
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, color, pts in curves:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=2, marker="o", ms=5, mfc=color,
                mec=SURFACE, mew=1.2, label=name, zorder=3)
    ax.set_xlabel("training time (minutes, one CPU core each, run side by side)")
    ax.set_ylabel("validation bits per character")
    ax.set_title("Penn Treebank, character level: equal wall-clock budget")
    lo = min(p[1] for _, _, pts in curves for p in pts)
    ax.set_ylim(lo - 0.1, min(4.0, max(p[1] for _, _, pts in curves for p in pts[1:]) + 0.2))
    ax.legend(fontsize=9)
    finish(fig, "bench_lm.png", "Validation BPC on the first 60k characters of the valid split, measured during training.")


LM2_DESIGN = [  # 30-minute design runs: (results tag, label)
    ("gpt", "Transformer (4 layers)"), ("tessera1", "v1: the round-1 rule (replaces the state; T = 4)"),
    ("tessera2", "v2: one residual rule, T = 6, every iteration supervised"),
    ("tessera2-final", "v2, last iteration supervised only"),
]
LM2_LONG = [  # compute-matched runs: (results tag, label, depth at which it matches the transformer's compute)
    ("gpt_long", "Transformer, 4 layers", None),
    ("rules4_long", "Tessera's cell rule, 4 unshared copies", None),
    ("gpt3_long", "Control: transformer, 3 layers", None),
    ("rules3_long", "Control: cell rule, 3 unshared copies", None),
    ("tessera3_long", "v3: one rule, applied 4 times", 4),
    ("tessera3-rand_long", "v3 trained at a random depth (2-6), run 4 times", 4),
    ("tessera4_long", "v4: settle in the middle (encode, shared rule x 2, decode)", 2),
    ("gpt-lib_long", "Transformer + Library", None),
    ("tessera3-rand-lib_long", "v3 random depth + Library, run 4 times", 4),
]
MODEL_T = {"tessera3_long": 4, "tessera3-rand_long": 6, "tessera3-rand-lib_long": 6}   # depth used by test_bpc
LIB_PARAMS = 4 * 2 ** 17 * 64 + 4 * 64 * 256       # the Library: 4 hashed tables of 2^17 x 64, + projections
LIB_FLOPS = 4 * 2 * 64 * 256                       # its projections (counted once per byte, not per iteration)


def lm2_curve(tag):
    """Validation BPC against the training step (every model sees the same batches)."""
    p = os.path.join(RES, f"lm2_{tag}.log")
    if not os.path.exists(p):
        return None
    pts = {}
    for line in open(p):
        mt = re.search(r"^it (\d+) .*valid\(250k\) ([\d.]+) bpc", line)
        if mt:
            pts[int(mt.group(1))] = float(mt.group(2))
    return sorted(pts.items())


def lm2_design_table():
    rows = [(n, load(f"lm2_{t}.json")) for t, n in LM2_DESIGN]
    rows = [r for r in rows if r[1]]
    if not rows:
        return ""
    out = ["| Model | params | MFLOP / byte | steps in 30 min | test BPC (1M bytes) |", "|---|---|---|---|---|"]
    for name, r in rows:
        out.append(f"| {name} | {r['params'] / 1e6:.2f}M | {r['flops_per_char'] / 1e6:.1f} | {r['steps']} | "
                   f"**{r['test_bpc']:.3f}** |")
    return "\n".join(out)


def matched(t, r, T):
    """(test BPC on 1M bytes, BPC on 200k bytes, MFLOP / byte) at depth T, where an iterated model
    matches the transformer's compute (T None: the model has no depth to choose)."""
    if T is None:
        return r["test_bpc"], r.get("bpc_200k"), r["flops_per_char"] / 1e6
    bpc = r.get("test_bpc_at_T", {}).get(str(T), r["test_bpc"] if t not in MODEL_T or MODEL_T[t] == T else None)
    b200 = next(f["bpc"] for f in r["fixed_T"] if f["T"] == T)
    if "flops_fixed_part" in r:      # v4: two unshared blocks + T iterations of the shared core
        flops = r["flops_fixed_part"] + T * r["flops_per_iteration"]
    else:                            # v3: T iterations of the rule + the readout (+ the Library's lookups)
        per_iteration = r["flops_per_iteration"] - (LIB_FLOPS if "lib" in t else 0)
        flops = r["flops_per_char"] - (MODEL_T[t] - T) * per_iteration
    return bpc, b200, flops / 1e6


def lm2_long_table():
    rows = [(t, n, T, load(f"lm2_{t}.json")) for t, n, T in LM2_LONG]
    rows = [r for r in rows if r[3]]
    if not rows:
        return ""
    out = ["| Model | parameters | MFLOP / byte | steps | BPC, first 200k test bytes | **test BPC** (1M bytes) | "
           "test BPC, second seed |", "|---|---|---|---|---|---|---|"]
    for t, name, T, r in rows:
        bpc, b200, mf = matched(t, r, T)
        lib = LIB_PARAMS if "lib" in t else 0
        params = f"{(r['params'] - lib) / 1e6:.2f}M" + (f" + {lib / 1e6:.1f}M lookup" if lib else "")
        s1 = load(f"lm2_{t}_s1.json")
        fmt = lambda v: f"{v:.3f}" if v else ""
        out.append(f"| {name} | {params} | {mf:.1f} | {r['steps']:,} | {fmt(b200)} | **{fmt(bpc)}** | "
                   f"{fmt(s1['test_bpc'] if s1 else None)} |")
    return "\n".join(out)


def lm2_figure():
    curves = [("gpt_long", "Transformer, 4 layers", S2), ("rules4_long", "Cell rule, 4 unshared copies", S1),
              ("tessera4_long", "Settle in the middle", S3), ("tessera3-rand_long", "One rule (random depth)", S4)]
    curves = [(n, c, lm2_curve(t)) for t, n, c in curves]
    curves = [x for x in curves if x[2] and len(x[2]) >= 2]
    if not curves:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    for name, color, pts in curves:
        xs, ys = [p[0] for p in pts if p[0] > 0], [p[1] for p in pts if p[0] > 0]
        ax.plot(xs, ys, color=color, lw=2, marker="o", ms=4.5, mfc=color, mec=SURFACE, mew=1, label=name, zorder=3)
        ax.annotate(f"{ys[-1]:.3f}", (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK2)
    ax.set_xlim(None, max(p[0] for _, _, pts in curves for p in pts) * 1.1)
    ax.set_ylim(1.6, 2.5)
    ax.set_xlabel("training step (32 x 256 bytes; every model sees the same batches)")
    ax.set_ylabel("validation bits per byte")
    ax.set_title("enwik8: equal compute per byte, equal data")
    ax.legend(fontsize=8.5, loc="upper right")

    ax = axes[1]   # quality against block applications per byte (~ compute; 4 = the transformer's 7.5 MFLOP)
    ref = [("gpt_long", "gpt3_long", "Transformer", S2), ("rules4_long", "rules3_long", "Cell rule, unshared", S1)]
    for t4, t3, name, color in ref:
        r4, r3 = load(f"lm2_{t4}.json"), load(f"lm2_{t3}.json")
        pts = [(3, r3["bpc_200k"]) if r3 and r3.get("bpc_200k") else None,
               (4, r4["bpc_200k"]) if r4 and r4.get("bpc_200k") else None]
        pts = [p for p in pts if p]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=1.2, ls=":", zorder=2)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], ls="none", marker="s", ms=8, mfc=color, mec=SURFACE,
                    mew=1.5, label=f"{name}, 3 and 4 layers", zorder=4)
    it = [("tessera3_long", "One rule, trained at depth 4", MUTED, 0),
          ("tessera3-rand_long", "One rule, trained at random depth 2-6", S4, 0),
          ("tessera4_long", "Settle in the middle (2 fixed blocks + core)", S3, 2)]
    for t, name, color, base in it:
        r = load(f"lm2_{t}.json")
        if not r or "fixed_T" not in r:
            continue
        fx = [(base + f["T"], f["bpc"]) for f in r["fixed_T"]]
        ax.plot([p[0] for p in fx], [p[1] for p in fx], color=color, lw=1.6, ls="--", marker="o", ms=4,
                mfc=SURFACE, mec=color, mew=1.2, zorder=3)
        ad = [(base + a["iters"], a["bpc"]) for a in r["adaptive"]]
        ax.plot([p[0] for p in ad], [p[1] for p in ad], color=color, lw=2, marker="o", ms=6, mfc=color,
                mec=SURFACE, mew=1, label=name, zorder=4)
    ax.set_ylim(1.55, 2.2)
    ax.set_xlim(1.8, 8.3)
    ax.set_xlabel("block applications per byte (4 = the transformer's compute)")
    ax.set_ylabel("bits per byte, first 200k test bytes")
    ax.set_title("Depth: fixed (dashed, hollow) vs adaptive settling (solid)")
    ax.legend(fontsize=7.8, loc="lower right")
    finish(fig, "bench_lm2.png", "Right: hollow points run every byte for a fixed number of iterations; filled points "
                                 "let each byte stop when its prediction (one rule) or state (settle in the middle) "
                                 "stops changing. Squares: unshared stacks.")


def tint(color, f):
    """The color mixed with the chart surface: f = 1 is the color itself, smaller is lighter."""
    c, b = (int(color[i:i + 2], 16) for i in (1, 3, 5)), (int(SURFACE[i:i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(f * x + (1 - f) * y):02x}" for x, y in zip(c, b))


def lm3_figure():
    aux, cot = load("lm3_hybrid2-aux.json"), load("lm3_gpt-cot.json")
    if not (aux and cot and "eps0.1" in aux.get("curves", {})):
        return
    hops = lambda ch: sorted(ch, key=int)
    xs_of = lambda ch: [int(h) for h in hops(ch)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    for ax in axes:
        ax.axvspan(8.5, 12.6, color=BAND, zorder=0, lw=0)
        ax.set_xlim(0.5, 12.6)
        ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8, 10, 12])
        ax.set_xlabel("chain length (hops)")

    ax = axes[0]
    ax.axhline(50, color=MUTED, lw=1, ls="--", zorder=1)
    ax.text(0.6, 51, "a guess", color=MUTED, fontsize=8.5, va="bottom", ha="left")
    ax.text(10.5, 101.5, "beyond training", color=MUTED, fontsize=8.5, va="bottom", ha="center")
    lines = [(cot["curves"]["default"]["chain"], "Transformer writing its steps", S2),
             (aux["curves"]["T8"]["chain"], "Hybrid, 8 iterations", S1),
             (aux["curves"]["T2"]["chain"], "Hybrid, 2 iterations", tint(S1, 0.6)),
             (aux["curves"]["T0"]["chain"], "Hybrid, 0 iterations", tint(S1, 0.32))]
    for ch, name, color in lines:
        ax.plot(xs_of(ch), [100 * ch[h]["acc"] for h in hops(ch)], color=color, lw=2, marker="o", ms=5, mfc=color,
                mec=SURFACE, mew=1, label=name, zorder=3)
    t8 = aux["curves"]["T8"]["chain"]
    for h in hops(t8):
        if int(h) in (8, 10):
            ax.annotate(f"{100 * t8[h]['acc']:.0f}%", (int(h), 100 * t8[h]["acc"]), xytext=(7, 2),
                        textcoords="offset points", fontsize=9, color=INK, fontweight="semibold")
    ax.set_ylim(18, 106)
    ax.set_yticks([20, 30, 40, 50, 60, 70, 80, 90, 100])
    ax.set_ylabel("questions answered exactly (%)")
    ax.set_title("More iterations follow longer chains")
    ax.legend(fontsize=8.5, loc="lower left", ncol=2)

    ax = axes[1]
    ad = aux["curves"]["eps0.1"]["chain"]
    ax.axhline(6, color=MUTED, lw=1, ls="--", zorder=1)
    ax.text(0.6, 6.08, "most iterations used in training", color=MUTED, fontsize=8.5, va="bottom")
    ax.plot(xs_of(ad), [ad[h]["iters"] for h in hops(ad)], color=S1, lw=2, marker="o", ms=5, mfc=S1, mec=SURFACE,
            mew=1, zorder=3)
    ax.set_ylim(0, 7)
    ax.set_ylabel("core iterations at the answer")
    ax.set_title("Halting on its own: deeper chains, more iterations")

    ax = axes[2]
    for ch, name, color, ls in [(cot["curves"]["default"]["chain"], "Transformer writing its steps", S2, "-"),
                                (aux["curves"]["T8"]["chain"], "Hybrid, 8 fixed iterations", tint(S1, 0.5), "--"),
                                (ad, "Hybrid, halting on its own", S1, "-")]:
        ax.plot(xs_of(ch), [ch[h]["cost"] for h in hops(ch)], color=color, lw=2, ls=ls, marker="o", ms=5, mfc=color,
                mec=SURFACE, mew=1, label=name, zorder=3)
    ax.set_ylim(0, None)
    ax.set_ylabel("block applications per problem")
    ax.set_title("Writing the steps is still cheaper")
    ax.legend(fontsize=8.5, loc="upper left")
    finish(fig, "bench_lm3.png", "200 problems per length, two chains of equal length (a guess scores 50%). Hybrid: "
                                 "cell-rule stack + one shared settling core, trained with the value signal on chains "
                                 "of at most 8 hops. Shaded: longer than any training chain.")

LM3_RUNS = [  # (results tag, label); hybrids get one row per setting in LM3_SETTINGS
    ("gpt", "Transformer, 4 layers"), ("gpt8", "Transformer, 8 layers"), ("rules4", "Cell-rule stack (4 blocks)"),
    ("gpt-cot", "Transformer writing its steps (chain of thought)"),
    ("gpt-aux", "Transformer + value signal"),
    ("hybrid2", "Hybrid: stack + settling core"), ("hybrid2-aux", "Hybrid + value signal"),
]
LM3_SETTINGS = [("T0", "0 core iterations"), ("T2", "2 iterations"), ("T4", "4 iterations"), ("T8", "8 iterations"),
                ("eps0.1", "adaptive, ε = 0.1"), ("eps0.03", "adaptive, ε = 0.03"), ("eps0.01", "adaptive, ε = 0.01")]


def lm3_table():
    def mean(d, lo, hi):
        v = [x["acc"] for k, x in d.items() if lo <= int(k) <= hi]
        return sum(v) / len(v) if v else None
    out = ["| Model | chains, 1-8 hops | chains, 10-12 hops | addition, <= 8 digits | addition, 9-16 digits | "
           "text BPC (500k test bytes) | cost of a 12-hop chain problem (block applications) |",
           "|---|---|---|---|---|---|---|"]
    pct = lambda v: f"{100 * v:.0f}%" if v is not None else ""
    for t, name in LM3_RUNS:
        r = load(f"lm3_{t}.json")
        if not r or "curves" not in r:
            continue
        settings = LM3_SETTINGS if "default" not in r["curves"] else [("default", "")]
        for key, label in settings:
            c = r["curves"].get(key)
            if not c:
                continue
            text = r["text_test_bpc"]
            text = text if isinstance(text, (int, float)) else text.get(key[1:]) if key.startswith("T") else None
            text = f"{text:.3f}" if text else ""
            if key.startswith("eps"):  # adaptive text is scored on the first 200k test bytes only
                a = [x for x in r.get("text_200k_adaptive", []) if abs(x["eps"] - float(key[3:])) < 1e-9]
                text = f"{a[0]['bpc']:.3f}* ({a[0]['iters']:.1f} iterations per byte)" if a else ""
            cost = c["chain"].get("12", c["chain"].get(12, {})).get("cost")
            out.append(f"| {name}{', ' + label if label else ''} | {pct(mean(c['chain'], 1, 8))} | "
                       f"{pct(mean(c['chain'], 10, 12))} | {pct(mean(c['add'], 1, 8))} | {pct(mean(c['add'], 9, 16))} | "
                       f"{text} | {f'{cost:.0f}' if cost else ''} |")
    out.append("\nChains: two chains of equal length, a guess is right half the time. Cost: the problem's own "
               "bytes and its generated answer bytes, times the blocks each byte goes through; one block "
               "application is about 1.8 MFLOP for every model here. Adaptive: each byte stops iterating the core "
               "once its state changes by less than ε (relative to its norm) in one iteration, after at most 32; "
               "later bytes read its final state. * First 200k test bytes, where the same model at a fixed 4 "
               "iterations scores the number in `text_200k_fixed` of its results file.")
    r, cot = load("lm3_hybrid2-aux.json"), load("lm3_gpt-cot.json")
    if r and "eps0.1" in r.get("curves", {}) and cot:
        out += ["", "Depth chosen by the adaptive hybrid (value signal, ε = 0.1) at the answer, by chain length; "
                "the training chains had at most 8 hops and the core was trained at 0-6 iterations:", "",
                "| hops | accuracy | core iterations at the answer | cost (block applications) | "
                "same model, 8 fixed iterations: accuracy, cost | chain of thought: accuracy, cost |",
                "|---|---|---|---|---|---|"]
        ad, t8, ct = r["curves"]["eps0.1"]["chain"], r["curves"]["T8"]["chain"], cot["curves"]["default"]["chain"]
        for h in sorted(ad, key=int):
            out.append(f"| {h} | {pct(ad[h]['acc'])} | {ad[h]['iters']:.1f} | {ad[h]['cost']:.0f} | "
                       f"{pct(t8[h]['acc'])}, {t8[h]['cost']:.0f} | {pct(ct[h]['acc'])}, {ct[h]['cost']:.0f} |")
    return "\n".join(out)


def main():
    clrs_figure()
    sudoku_figure()
    lm_figure()
    lm2_figure()
    lm3_figure()
    parts = ["# Real-world benchmarks: full tables", "",
             "*Generated by `python -m experiments.make_benchmarks` from `results/*.json`.*", ""]
    for title, body in (("CLRS-30, official test set (64 nodes)", clrs_table("test")),
                        ("CLRS-30, 128-node graphs (extra out-of-distribution test)", clrs_table("test128")),
                        ("Sudoku, trained on the Sudoku-Extreme-like mix (1,000 puzzles)", sudoku_table("mix")),
                        ("Sudoku, trained on 1,000 forum-hardest puzzles", sudoku_table("hard")),
                        ("Penn Treebank, character level, equal wall-clock budget", lm_table()),
                        ("enwik8, 30-minute design runs (one CPU core each)", lm2_design_table()),
                        ("enwik8, compute-matched runs (4,370 steps of 32 x 256 bytes)", lm2_long_table()),
                        ("Reasoning inside text (round 3): fine-tuned enwik8 models, problems written as text",
                         lm3_table())):
        if body:
            parts += [f"## {title}", "", body, ""]
    with open(os.path.join(RES, "BENCHMARKS.md"), "w") as f:
        f.write("\n".join(parts))
    print("wrote results/BENCHMARKS.md")


if __name__ == "__main__":
    main()
