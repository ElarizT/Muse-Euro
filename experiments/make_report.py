"""Turn results/*.json into markdown tables (results/RESULTS.md)."""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def pct(v):
    return "—" if v is None else f"{100 * v:.1f}%"


def sci(v):
    if v is None:
        return "—"
    e = len(f"{int(v):d}") - 1
    return f"{v / 10 ** e:.1f}e{e}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def get(d, *ks):
    for k in ks:
        if d is None:
            return None
        d = d.get(str(k)) if isinstance(d, dict) else None
    return d


def addition():
    t = load("addition_tessera.json")
    c = load("addition_continuous_plain.json")
    nar, ar = load("addition_nar.json"), load("addition_ar.json")
    if t is None:
        return "*(addition results missing)*"
    md = []
    lengths = sorted({int(k) for k in t["random"]})
    rows = []
    for n in lengths:
        rows.append([f"{n:,}", pct(get(t, "random", n, "acc")), pct(get(c, "random", n, "acc")),
                     pct(get(nar, "random", n, "acc")), pct(get(ar, "random", n, "acc"))])
    md.append("**A1. Exact-match accuracy, random operands (trained on ≤ 10 digits)**\n")
    md.append(table(["digits", f"Tessera-D ({t['params'] / 1e3:.0f}K)",
                     f"Tessera-C, continuous twin ({(c or {}).get('params', 0) / 1e3:.0f}K)",
                     f"encoder TF ({(nar or {}).get('params', 0) / 1e3:.0f}K)",
                     f"autoregressive TF ({(ar or {}).get('params', 0) / 1e3:.0f}K)"], rows))

    rows = []
    for n in lengths:
        v = t["random"][str(n)]
        sav = v["dense_updates_per_cell"] / max(v["updates_per_cell"], 1e-9)
        rows.append([f"{n:,}", pct(v["halt_rate"]), pct(v.get("fixed_point_rate")), f"{v['steps_mean']:.1f}",
                     f"{v['steps_max']:.0f}", f"{v['updates_per_cell']:.2f}", f"{v['dense_updates_per_cell']:.1f}",
                     f"{sav:.1f}×", sci(v["flops_per_problem"])])
    md.append("\n**A2. Tessera-D: certification and compute (random operands)**\n")
    md.append(table(["digits", "certified", "exact fixed point", "steps (mean)", "steps (max)",
                     "ripple updates / cell", "dense updates / cell", "ripple saving", "FLOPs / problem"], rows))

    rows = []
    for name, d in (("Tessera-D", t), ("Tessera-C (dense)", c), ("encoder TF", nar), ("autoregressive TF", ar)):
        adv = (d or {}).get("adversarial") or {}
        for n in sorted(adv, key=int):
            v = adv[n]
            rows.append([name, f"{int(n):,}", pct(v["acc"]),
                         f"{v['steps_mean']:.0f}" if "steps_mean" in v else "—",
                         f"{v['updates_per_cell']:.2f}" if "updates_per_cell" in v else "—"])
    md.append("\n**A3. Worst case: 999…9 + 1 (the carry crosses every digit)**\n")
    md.append(table(["model", "digits", "correct", "steps", "updates / cell"], rows))

    if t.get("carry_heavy"):
        rows = [[f"{int(n):,}", pct(v["acc"]), pct(v["halt_rate"]), f"{v['steps_mean']:.1f}",
                 f"{v['longest_run_mean']:.1f}"]
                for n, v in sorted(t["carry_heavy"].items(), key=lambda kv: int(kv[0]))]
        md.append("\n**A4. Tessera-D on carry-heavy operands (≈70% of positions propagate a carry)**\n")
        md.append(table(["digits", "correct", "certified", "steps (mean)", "longest carry chain (mean)"], rows))

    hs = sorted(t["overthinking"], key=int)
    rows = []
    for h in hs:
        rows.append([h, pct(t["overthinking"][h]), pct(get(c, "overthinking", h))])
    md.append("\n**A5. Running for exactly N steps, far beyond the training horizons (50-digit problems)**\n")
    md.append(table(["steps run", "Tessera-D (discrete)", "Tessera-C (continuous)"], rows))

    if c and c.get("approx_ripple_n1000"):
        rows = [[f"Tessera-D, exact", pct(get(t, "ripple_n1000_same_set", "acc")),
                 f"{get(t, 'ripple_n1000_same_set', 'updates_per_cell'):.2f}"]] if t.get("ripple_n1000_same_set") else []
        for tol, v in c["approx_ripple_n1000"].items():
            rows.append([f"Tessera-C, skip changes < {tol}", pct(v["acc"]), f"{v['updates_per_cell']:.2f}"])
        md.append("\n**A7. Event-driven execution, 1,000-digit problems: exact (discrete) vs thresholded (continuous)**\n")
        md.append(table(["execution", "correct", "updates / cell"], rows))

    ab = load("addition_ablation.json")
    if ab:
        rows = []
        for name, r in ab.items():
            for n in ("100", "1000", "5000"):
                v = r[n]
                rows.append([name, f"{int(n):,}", pct(v["acc"]), pct(v["certified"]), pct(v["fixed_point"]),
                             f"{v['updates_per_cell']:.2f}"])
            v = r["adversarial_1000"]
            rows.append([name, "999…9+1 (1,000)", pct(v["acc"]), pct(v["certified"]), "—", f"{v['updates_per_cell']:.2f}"])
        md.append("\n**A8. Discrete recipes compared (same architecture and data)**\n")
        md.append(table(["recipe", "digits", "correct", "certified", "exact fixed point", "ripple updates / cell"], rows))

    rx = t.get("rule_extraction")
    if rx:
        md.append("\n**A6. Compiling the trained rule into a lookup table**\n")
        md.append(f"- distinct transitions observed on ≤ 10-digit problems: {rx['distinct_transitions']:,}; "
                  f"state codes used: {rx['state_codes_used']} (of 65,536 possible)")
        for k, v in rx["keys"].items():
            md.append(f"- key *{k}*: {v['entries']:,} entries, {v['conflicting_entries']} conflicting")
        if "table_automaton" in rx:
            md.append(f"- smallest deterministic key: *{rx['smallest_deterministic_key']}* "
                      f"({rx['table_entries']:,} entries)")
            for k, v in rx["table_automaton"].items():
                md.append(f"  - table-only automaton, {k}: accuracy {pct(v['acc'])}, "
                          f"unseen configurations {v['unseen_configurations']:,}")
    sem = t.get("semantics")
    if sem:
        md.append(f"\n- fixed-point codes: {sem['n_fixed_codes']}, transient-only codes: {sem['n_transient_codes']}, "
                  f"carry-out purity of fixed-point codes: {pct(sem['carry_out_purity'])}, "
                  f"correlation(settle time, distance into carry chain) = {sem['corr_settle_time_vs_chain_distance']:.2f}")
    md.append(f"\n- ripple scheduling reproduces dense settling bit-for-bit: **{t.get('reactive_equals_dense')}**")
    return "\n".join(md)


def maze():
    t, c, cnn = load("maze_tessera.json"), load("maze_continuous.json"), load("maze_cnn.json")
    if t is None:
        return "*(maze results missing)*"
    ks = sorted(t["eval"], key=int)
    rows = []
    for k in ks:
        v = t["eval"][k]
        H = 2 * int(k) + 1
        rows.append([f"{H}×{H}", pct(v["acc"]), pct(v["halt_rate"]), pct(get(c, "eval", k, "acc")),
                     pct(get(cnn, "eval", k, "acc")), f"{v['steps_mean']:.0f}", f"{v['deadend_steps_mean']:.0f}",
                     f"{v['updates_per_cell']:.2f}", f"{v['dense_updates_per_cell']:.0f}"])
    md = ["**M1. Mazes (trained on ≤ 13×13 grids)**\n",
          table(["grid", f"Tessera-D ({t['params'] / 1e3:.0f}K)", "certified",
                 f"Tessera-C, continuous twin ({(c or {}).get('params', 0) / 1e3:.0f}K)",
                 f"20-layer CNN ({(cnn or {}).get('params', 0) / 1e3:.0f}K)", "Tessera-D steps",
                 "dead-end-filling steps", "ripple updates / cell", "dense updates / cell"], rows)]
    return "\n".join(md)


def programs():
    t, c, tf = load("programs_tessera.json"), load("programs_continuous.json"), load("programs_transformer.json")
    if t is None:
        return "*(program results missing)*"
    md = []
    labels = (("mixed", "training mix"), ("deep", "deep references"), ("chain", "one chain through all"),
              ("chain_addsub", "one chain, + and − only"))
    ex = t.get("exact_links", {})
    ll = t.get("learned_links", {})
    rows = []
    for dist, label in labels:
        src = t.get(dist) or ll.get(dist) or {}
        for n in sorted(set(src) | set(ex.get(dist, {})), key=int):
            v = src.get(n, {})
            e = ex.get(dist, {}).get(n, {})
            rows.append([label, f"{int(n):,}", f"{e.get('eff_depth_mean', v.get('depth_mean', 0)):.0f}",
                         pct(v.get("acc")), pct(v.get("addr_acc")), pct(e.get("acc")), pct(e.get("certified")),
                         f"{e['steps_mean']:.0f}" if e else "—", pct(get(c, dist, n, "acc")), pct(get(tf, dist, n, "acc"))])
    md.append("**P1. Whole programs evaluated exactly (trained on ≤ 16 statements)**\n")
    md.append("*Effective depth* cuts chains at `x 0` only; other absorbing patterns (e.g. `x 2` then `x 5`) "
              "shorten chains further, so settling can need fewer steps than this depth. For the + and − chains "
              "it is exact. Continuous twin and set transformer use learned name matching.\n")
    md.append(table(["programs", "statements", "depth after x0 cuts (mean)", "Tessera-D, learned names",
                     "name-match accuracy", "Tessera-D, exact names", "certified", "steps",
                     "Tessera-C", f"set transformer ({(tf or {}).get('params', 0) / 1e6:.1f}M)"], rows))
    if tf and tf.get("by_depth"):
        ks = [k for k in sorted(t["by_depth"], key=int) if int(k) <= 15]
        rows = [[k, pct(t["by_depth"].get(k)), pct(get(c, "by_depth", k)), pct(tf["by_depth"].get(k))] for k in ks]
        md.append("\n**P2. Per-variable accuracy by dependency depth (64-statement programs)**\n")
        md.append(table(["depth", "Tessera-D (learned names)", "Tessera-C", "set transformer (6 layers)"], rows))
    return "\n".join(md)


if __name__ == "__main__":
    out = ["# Results tables (generated by experiments/make_report.py)\n",
           "## Addition\n", addition(), "\n## Mazes\n", maze(), "\n## Programs\n", programs()]
    with open(os.path.join(RES, "RESULTS.md"), "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))
