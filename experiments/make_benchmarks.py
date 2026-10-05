"""Figures and tables for the real-world benchmarks (results/BENCHMARKS.md, results/figures/bench_*).

Reads results/clrs_*.json, results/sudoku_*.json, results/lm_*.json and the LM training logs.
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
        out.append(f"| {r['name']} | **{pct(r['tessera'])}** | {pct(r['cert'], 0)}% | {num(r['steps'])} | "
                   f"{pct(r['free'])} | {pct(r['free_cert'], 0)}% | {pct(r['mpnn'])} | {pct(r['mpnn2'])} | "
                   f"{pct(r['mpnn_half'])} |" + p)
    keys = ("tessera", "cert", "free", "free_cert", "mpnn", "mpnn2", "mpnn_half")
    have = [r for r in rows if all(r[k] is not None for k in keys)]
    if have:
        avg = {k: sum(r[k] for r in have) / len(have) for k in keys}
        p = ""
        if pub:
            pubs = [r["published"] for r in have]
            p = f" {sum(pubs) / len(pubs):.1f} |" if all(x is not None for x in pubs) else " |"
        out.append(f"| *Average over {len(have)}* | **{pct(avg['tessera'])}** | {pct(avg['cert'], 0)}% | | "
                   f"{pct(avg['free'])} | {pct(avg['free_cert'], 0)}% | {pct(avg['mpnn'])} | {pct(avg['mpnn2'])} | "
                   f"{pct(avg['mpnn_half'])} |" + p)
    return "\n".join(out)


def clrs_figure():
    rows = [r for r in clrs_rows("test") if r["tessera"] is not None and r["mpnn"] is not None]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(11, 4.8))
    xs = range(len(rows))
    w = 0.2
    bars = [("tessera", "Tessera, monotone state: stops at a certified fixed point (never told how long)", S1, -1.5 * w),
            ("free", "Tessera, free state (bits may be cleared)", S3, -0.5 * w),
            ("mpnn", "MPNN: told the true number of steps (CLRS protocol)", S2, 0.5 * w),
            ("mpnn2", "MPNN: run 2× the true number of steps", S4, 1.5 * w)]
    for key, label, color, dx in bars:
        ax.bar([x + dx for x in xs], [100 * (r[key] or 0) for r in rows], w * 0.92, color=color, label=label, zorder=3)
    pubs = [(x, r["published"]) for x, r in zip(xs, rows) if r["published"] is not None]
    ax.scatter([p[0] for p in pubs], [p[1] for p in pubs], marker="_", s=420, lw=2.2, color=INK2, zorder=4,
               label="Triplet-GMPNN trained WITH hints (published)")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([r["name"] for r in rows], rotation=28, ha="right")
    ax.set_ylabel("official CLRS score, 64-node test set (%)")
    ax.set_ylim(0, 112)
    ax.set_title("CLRS-30 without hints: trained on ≤16 nodes, tested on the official 64-node graphs")
    ax.legend(loc="upper center", fontsize=8, ncol=2, bbox_to_anchor=(0.5, 1.0))
    finish(fig, "bench_clrs.png", "Same network and topology for every model; official metric (pointer accuracy / "
                                  "mask F1). One training run each (seed 0, 3,000 steps).")


# --------------------------------------------------------------------------------------
# Sudoku
# --------------------------------------------------------------------------------------

def sudoku_table():
    t, f = load("sudoku_tessera.json"), load("sudoku_tf.json")
    if t is None and f is None:
        return ""
    summ = load("../data/sudoku/summary.json") or {}
    out = ["| Test set | puzzles | classical DFS guesses (mean) | **Tessera** solved | certified | blank-cell acc "
           "| Transformer solved | blank-cell acc |", "|---|---|---|---|---|---|---|---|"]
    for key, name in SUDOKU_SETS:
        tt = t["test"].get(key) if t else None
        ff = f["test"].get(key) if f else None
        n = (tt or ff or {}).get("n")
        g = summ.get(key, {}).get("mean_guesses")
        out.append(f"| {name} | {n} | {num(g)} | **{pct(tt and tt['solved'])}** | "
                   f"{pct(tt and tt['certified'], 0)}% | {pct(tt and tt['blank_acc'])} | "
                   f"{pct(ff and ff['solved'])} | {pct(ff and ff['blank_acc'])} |")
    out += ["", "**With reconsideration** (best-first search over the model's own beliefs, verifier = the Sudoku rules, "
            "≤ {} settles per puzzle):".format((t or f).get("search_max_nodes", 64)), "",
            "| Test set | puzzles | **Tessera** solved | settles per solved puzzle | Transformer solved "
            "| forward passes per solved puzzle |", "|---|---|---|---|---|---|"]
    for key, name in SUDOKU_SETS:
        tt = t["search"].get(key) if t else None
        ff = f["search"].get(key) if f else None
        n = (tt or ff or {}).get("n")
        out.append(f"| {name} | {n} | **{pct(tt and tt['solved'])}** | "
                   f"{num(tt and tt.get('nodes_mean_solved'))} | "
                   f"{pct(ff and ff['solved'])} | "
                   f"{num(ff and ff.get('nodes_mean_solved'))} |")
    return "\n".join(out)


def sudoku_figure():
    t, f = load("sudoku_tessera.json"), load("sudoku_tf.json")
    if t is None or f is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    names = [n for _, n in SUDOKU_SETS]
    xs = range(len(SUDOKU_SETS))
    w = 0.38
    for ax, part, title in ((axes[0], "test", "one settle / one forward pass"),
                            (axes[1], "search", "with reconsideration (≤64 settles, verifier)")):
        for model, color, dx, label in ((t, S1, -w / 2, "Tessera-D (212K params)"),
                                        (f, S2, w / 2, "Transformer (2.2M params)")):
            ax.bar([x + dx for x in xs], [100 * model[part][k]["solved"] for k, _ in SUDOKU_SETS], w * 0.92,
                   color=color, label=label, zorder=3)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8.5)
        ax.set_ylim(0, 105)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("puzzles solved (%)")
    axes[0].legend(loc="upper right", fontsize=8.5)
    finish(fig, "bench_sudoku.png", "Both trained on the same 1,000 hardest-forum puzzles (augmented), 4,000 steps.")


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
    curves = [c for c in curves if c[2]]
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


def main():
    clrs_figure()
    sudoku_figure()
    lm_figure()
    parts = ["# Real-world benchmarks: full tables", "",
             "*Generated by `python -m experiments.make_benchmarks` from `results/*.json`.*", ""]
    for title, body in (("CLRS-30, official test set (64 nodes)", clrs_table("test")),
                        ("CLRS-30, 128-node graphs (extra out-of-distribution test)", clrs_table("test128")),
                        ("Sudoku (tdoku collections, 1,000 training puzzles)", sudoku_table()),
                        ("Penn Treebank, character level, equal wall-clock budget", lm_table())):
        if body:
            parts += [f"## {title}", "", body, ""]
    with open(os.path.join(RES, "BENCHMARKS.md"), "w") as f:
        f.write("\n".join(parts))
    print("wrote results/BENCHMARKS.md")


if __name__ == "__main__":
    main()
