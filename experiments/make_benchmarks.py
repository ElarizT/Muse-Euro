"""Figures and tables for the real-world benchmarks (results/BENCHMARKS.md, results/figures/bench_*).

Reads results/clrs_*.json, results/sudoku_*.json, results/lm_*.json, results/lm2_*.json and the LM training logs.
"""
from __future__ import annotations

import json
import os
import re

from experiments.make_figures import FIG, INK2, MUTED, RES, S1, S2, S3, S4, SURFACE, finish, load, plt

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


LM2_RUNS = [  # (results tag, label, colour)
    ("gpt", "Transformer (4 layers)", S2), ("tessera1", "Tessera-LM v1 (round-1 design)", MUTED),
    ("tessera2", "Tessera-LM v2, deep supervision (T=6)", S4), ("tessera2-final", "Tessera-LM v2, final-only (T=6)", S3),
    ("gpt_long", "Transformer (4 layers)", S2), ("tessera3_long", "Tessera-LM v3, FLOP-matched (T=4)", S1),
    ("tessera3-rand_long", "Tessera-LM v3, random depth 2-6", S3),
    ("tessera4_long", "Tessera-LM v4, settle in the middle", S4),
    ("gpt3_long", "Control: transformer, 3 layers", MUTED), ("rules4_long", "Control: 4 unshared rule blocks", INK2),
    ("rules3_long", "Control: 3 unshared rule blocks", S3),
    ("gpt-lib_long", "Transformer + Library", S2), ("tessera3-rand-lib_long", "Tessera-LM v3 (random depth) + Library", S1),
]
REF_T = {"tessera3_long": 4, "tessera4_long": 2}   # each model's own (FLOP-matched) depth; others: 6


def lm2_curve(tag):
    p = os.path.join(RES, f"lm2_{tag}.log")
    if not os.path.exists(p):
        return None
    pts, offset = [], 0.0
    for line in open(p):
        if line.startswith("resumed at it"):     # a restarted run: its clock restarts at the last evaluation
            offset = pts[-1][0] if pts else 0.0
        mt = re.search(r"valid\(250k\) ([\d.]+) bpc\s+\[(\d+)s\]", line)
        if mt:
            pts.append((offset + int(mt.group(2)) / 60, float(mt.group(1))))
    return pts


def lm2_table(long):
    rows = [(t, n, load(f"lm2_{t}.json")) for t, n, _ in LM2_RUNS if t.endswith("_long") == long]
    rows = [r for r in rows if r[2]]
    if not rows:
        return ""
    out = ["| Model | params | MFLOP / byte | training steps | test BPC (1M bytes) | adaptive settling: fewest rule applications within 0.01 BPC of full depth (200k bytes) |",
           "|---|---|---|---|---|---|"]
    for t, name, r in rows:
        ad = ""
        if r.get("adaptive"):
            full = r["fixed_T"][REF_T.get(t, 6) - 1]["bpc"]   # at the model's own depth
            ok = [a for a in r["adaptive"] if a["bpc"] <= full + 0.01]
            a = min(ok, key=lambda a: a["iters"]) if ok else r["adaptive"][-1]
            ad = f"{a['bpc']:.3f} BPC at {a['iters']:.2f} rule applications (eps {a['eps']})"
        out.append(f"| {name} | {r['params'] / 1e6:.2f}M | {r['flops_per_char'] / 1e6:.1f} | {r['steps']} | "
                   f"**{r['test_bpc']:.3f}** | {ad} |")
    return "\n".join(out)


def lm2_figure():
    long = [(n, c, lm2_curve(t)) for t, n, c in LM2_RUNS if t.endswith("_long")]
    long = [x for x in long if x[2] and len(x[2]) >= 2]
    ad = [(n + (" (3 h)" if t.endswith("_long") else " (30 min)"), c, load(f"lm2_{t}.json"))
          for t, n, c in LM2_RUNS if t != "tessera1"]
    ad = [x for x in ad if x[2] and x[2].get("adaptive")]
    if not long and not ad:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    for name, color, pts in long:
        ax.plot([p[0] for p in pts[1:]], [p[1] for p in pts[1:]], color=color, lw=2, marker="o", ms=4,
                mfc=color, mec=SURFACE, mew=1, label=name, zorder=3)
    ax.set_xlabel("training time (minutes, one CPU core each, run side by side)")
    ax.set_ylabel("validation bits per byte")
    ax.set_title("enwik8: equal wall-clock budget")
    if long:
        ax.legend(fontsize=8.5)
    ax = axes[1]
    for name, color, r in ad:
        fx = r["fixed_T"]
        ax.plot([f["iters"] for f in fx], [f["bpc"] for f in fx], color=color, lw=1.5, ls="--", alpha=0.8)
        ax.plot([a["iters"] for a in r["adaptive"]], [a["bpc"] for a in r["adaptive"]], color=color, lw=2,
                marker="o", ms=5, mfc=color, mec=SURFACE, mew=1, label=name)
    ax.set_xlabel("mean rule applications per byte")
    ax.set_ylabel("test bits per byte (first 200k bytes)")
    ax.set_title("Adaptive settling (solid) vs a fixed number of iterations (dashed)")
    ax.set_ylim(None, 3.3)
    ax.legend(fontsize=7.5)
    finish(fig, "bench_lm2.png", "Left: validation BPC on 250k bytes during training. Right: each byte keeps iterating "
                                 "until KL(p_t || p_t-1) < eps, then freezes.")


def main():
    clrs_figure()
    sudoku_figure()
    lm_figure()
    lm2_figure()
    parts = ["# Real-world benchmarks: full tables", "",
             "*Generated by `python -m experiments.make_benchmarks` from `results/*.json`.*", ""]
    for title, body in (("CLRS-30, official test set (64 nodes)", clrs_table("test")),
                        ("CLRS-30, 128-node graphs (extra out-of-distribution test)", clrs_table("test128")),
                        ("Sudoku, trained on the Sudoku-Extreme-like mix (1,000 puzzles)", sudoku_table("mix")),
                        ("Sudoku, trained on 1,000 forum-hardest puzzles", sudoku_table("hard")),
                        ("Penn Treebank, character level, equal wall-clock budget", lm_table()),
                        ("enwik8, 30-minute design comparison (one CPU core each)", lm2_table(False)),
                        ("enwik8, 3-hour equal-wall-clock runs (one CPU core each)", lm2_table(True))):
        if body:
            parts += [f"## {title}", "", body, ""]
    with open(os.path.join(RES, "BENCHMARKS.md"), "w") as f:
        f.write("\n".join(parts))
    print("wrote results/BENCHMARKS.md")


if __name__ == "__main__":
    main()
