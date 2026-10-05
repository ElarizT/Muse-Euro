"""Render the figures in results/figures/ from results/*.json and checkpoints/.

Style follows a fixed, colour-blind-validated categorical order (validated with the
dataviz palette checker): Tessera = slot 1, baselines = slots 2-4. Lines 2px, ringed
markers, hairline solid grid, a legend for >= 2 series plus direct end labels.
"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
CK = os.path.join(ROOT, "checkpoints")
os.makedirs(FIG, exist_ok=True)

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, BAND = "#e1e0d9", "#c3c2b7", "#f0efec"
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
BLUE_LIGHT = "#cde2fb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "font.family": "sans-serif", "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "semibold",
    "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.labelcolor": INK2,
})


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def line(ax, xs, ys, color, label, end_label=None, dy=0, markers=True):
    mk = dict(marker="o", ms=6.5, mfc=color, mec=SURFACE, mew=1.5) if markers else {}
    ax.plot(xs, ys, color=color, lw=2, solid_capstyle="round", solid_joinstyle="round",
            label=label, zorder=3, **mk)
    if end_label:
        ax.annotate(end_label, (xs[-1], ys[-1]), xytext=(8, dy), textcoords="offset points",
                    color=INK2, fontsize=9, va="center")


def finish(fig, name, note=None):
    if note:
        fig.text(0.01, 0.005, note, color=MUTED, fontsize=8, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03 if note else 0, 1, 1))
    fig.savefig(os.path.join(FIG, name), dpi=200)
    plt.close(fig)
    print("wrote", name)


def series(d, key="acc"):
    ks = sorted(d, key=lambda k: int(k))
    return [int(k) for k in ks], [100 * d[k][key] for k in ks]


# ----------------------------------------------------------------------------------------
# Addition
# ----------------------------------------------------------------------------------------

def addition_accuracy():
    t = load("addition_tessera.json")
    nar, ar = load("addition_nar.json"), load("addition_ar.json")
    con = load("addition_continuous_plain.json") or load("addition_continuous.json")
    if t is None:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.axvspan(1, 10, color=BAND, zorder=0)
    ax.text(3.2, 50, "trained on\n≤ 10 digits", color=MUTED, fontsize=9, ha="center", va="center")
    x, y = series(t["random"])
    line(ax, x, y, S1, "Tessera-D (discrete, 52K params)", "Tessera-D", dy=-12)
    if nar:
        x, y = series(nar["random"])
        line(ax, x, y, S2, f"Encoder transformer ({nar['params'] / 1e3:.0f}K)", "Encoder TF", dy=10)
    if ar:
        x, y = series(ar["random"])
        line(ax, x, y, S3, f"Autoregressive transformer, LLM recipe ({ar['params'] / 1e3:.0f}K)", "Autoregr. TF", dy=10)
    if con:
        x, y = series(con["random"])
        line(ax, x, y, S4, "Tessera-C (same network, continuous state)", "Tessera-C", dy=10)
    ax.set_xscale("log")
    ax.set_xlim(1, 30000)
    ax.set_ylim(-3, 103)
    ax.set_xlabel("digits per operand (log scale)")
    ax.set_ylabel("exact-match accuracy (%)")
    ax.set_title("Addition: accuracy far beyond the training length")
    ax.legend(loc="center right", fontsize=8.5, bbox_to_anchor=(1.0, 0.5))
    finish(fig, "addition_accuracy.png", "Random operands; 300 problems per point (fewer at ≥ 2000 digits).")


def addition_compute():
    t = load("addition_tessera.json")
    nar, ar = load("addition_nar.json"), load("addition_ar.json")
    if t is None:
        return
    fpu = t["flops_per_update"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x, _ = series(t["random"])
    rip = [t["random"][str(n)]["flops_per_problem"] for n in x]
    den = [t["random"][str(n)]["dense_updates_per_cell"] * (n + 1) * fpu for n in x]
    line(ax, x, den, S4, "Tessera, every cell every step", "Tessera, dense", dy=8)
    line(ax, x, rip, S1, "Tessera, ripple scheduling (identical answers)", "Tessera, ripple", dy=-8)
    if nar:
        xn = sorted(int(k) for k in nar["random"])
        line(ax, xn, [nar["random"][str(n)]["flops_per_problem"] for n in xn], S2,
             "Encoder transformer", "Encoder TF")
    if ar:
        xa = sorted(int(k) for k in ar["random"])
        line(ax, xa, [ar["random"][str(n)]["flops_per_problem"] for n in xa], S3,
             "Autoregressive transformer", "Autoregr. TF", dy=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(8, 30000)
    ax.set_xlabel("digits per operand (log scale)")
    ax.set_ylabel("FLOPs per problem (log scale)")
    ax.set_title("Compute per problem")
    ax.legend(loc="upper left", fontsize=8.5)
    finish(fig, "addition_compute.png", "Transformer FLOPs counted whether or not the answer is right; they are wrong beyond ~2× training length.")


@torch.no_grad()
def _answer_times(model, x, max_steps):
    """Ripple settling that also tracks the last step at which any digit of the ANSWER
    changed: the real thinking time (certification may add a confirmation window)."""
    from experiments.exp_addition import TOPO
    e = model.embed(x)
    B, N = x.shape
    s = model.init_state(B, N).clone()
    u = e + model.state_proj(s)
    pred = model.readout(e, s).argmax(-1)
    active = torch.ones(B, N, dtype=torch.bool)
    last = torch.zeros(B, dtype=torch.long)
    for t in range(1, max_steps + 1):
        b, i = active.nonzero(as_tuple=True)
        if b.numel() == 0:
            break
        new, _ = model.update(model.rule(TOPO.gather_at(u, b, i)), s[b, i])
        moved = (new != s[b, i]).any(-1)
        bc, ic = b[moved], i[moved]
        s[bc, ic] = new[moved]
        u[bc, ic] = e[bc, ic] + model.state_proj(s[bc, ic])
        if bc.numel():
            p2 = model.readout(e[bc, ic], s[bc, ic]).argmax(-1)
            diff = p2 != pred[bc, ic]
            pred[bc, ic] = p2
            last[bc[diff]] = t
        changed = torch.zeros(B, N, dtype=torch.bool)
        changed[bc, ic] = True
        active = TOPO.spread(changed)
    return last


def _load_addition_model():
    from experiments.exp_addition import make_tessera
    sd = torch.load(os.path.join(CK, "addition_tessera.pt"))
    m = make_tessera(True, gated=sd["rule.4.weight"].shape[0] == 17)   # 16 bits (+1 = write gate)
    m.load_state_dict(sd)
    m.eval()
    return m


@torch.no_grad()
def addition_adaptive():
    if not os.path.exists(os.path.join(CK, "addition_tessera.pt")):
        return
    from tessera.tasks import addition_adversarial, addition_batch, longest_propagate_run
    m = _load_addition_model()
    torch.manual_seed(9)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    xs, ys = [], []
    for n, B in ((100, 150), (1000, 60), (10000, 12)):
        for heavy in (0.0, 1.0):
            x, _ = addition_batch(B, n, carry_heavy=heavy)
            xs.append(longest_propagate_run(x).float())
            ys.append(_answer_times(m, x, 300).float())
    xs, ys = torch.cat(xs).numpy(), torch.cat(ys).numpy()
    rng = np.random.default_rng(0)
    xs = np.maximum(xs, 1) * np.exp(rng.uniform(-0.07, 0.07, len(xs)))
    ax.scatter(xs, ys, s=20, color=S1, edgecolor=SURFACE, linewidth=0.8, alpha=0.7, zorder=3,
               label="random and carry-heavy problems, 100–10,000 digits")
    stuck = ys >= 250
    if stuck.any():
        ax.annotate(f"{int(stuck.sum())} answers still changing at step 300\n(the uncertified cases)",
                    (xs[stuck][0], ys[stuck][0]), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK2)
    adv_x, adv_y, ns = [], [], (10, 100, 1000, 10000)
    for n in ns:
        x, _ = addition_adversarial(1, n)
        adv_x.append(float(longest_propagate_run(x)[0]))
        adv_y.append(float(_answer_times(m, x, 2 * n + 50)[0]))
    ax.scatter(adv_x, adv_y, s=60, marker="D", color=S1, edgecolor=INK, linewidth=0.8, zorder=4,
               label="worst case 999…9 + 1")
    for xa, ya, n in zip(adv_x, adv_y, ns):
        ax.annotate(f"{n:,} digits", (xa, ya), xytext=(-9, 4), textcoords="offset points",
                    ha="right", fontsize=8, color=INK2)
    ax.plot([1, 2e4], [1, 2e4], color=AXIS, lw=1, zorder=1)
    ax.text(2.5e3, 9e2, "one step per\ndigit of chain", color=MUTED, fontsize=8, ha="left", va="top")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.8, 2.5e4)
    ax.set_ylim(0.8, 2.5e4)
    ax.set_xlabel("longest carry chain in the problem (digits)")
    ax.set_ylabel("step at which the answer became final")
    ax.set_title("Thinking time follows difficulty, not length")
    ax.legend(loc="upper left", fontsize=8.5)
    finish(fig, "addition_adaptive.png",
           "Chains of length 0 are drawn at 1. A random 10,000-digit sum is final as fast as a 100-digit one.")


def addition_overthinking():
    t = load("addition_tessera.json")
    c1, c2 = None, load("addition_continuous_plain.json")
    if t is None:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.axvspan(1, 40, color=BAND, zorder=0)
    ax.text(20, 50, "training\nhorizons\n(≤ 40 steps)", color=MUTED, fontsize=9, ha="center", va="center")
    def ov(d):
        ks = sorted(d, key=int)
        return [int(k) for k in ks], [100 * d[k] for k in ks]
    x, y = ov(t["overthinking"])
    line(ax, x, y, S1, "Tessera-D (discrete state)", "Tessera-D", dy=8)
    if c2:
        x, y = ov(c2["overthinking"])
        line(ax, x, y, S4, "Tessera-C (continuous state)", "Tessera-C", dy=-8)
    if c1:
        x, y = ov(c1["overthinking"])
        line(ax, x, y, S2, "Continuous state + gate & settle losses", "cont. + losses", dy=-6)
    ax.set_xscale("log")
    ax.set_xlim(8, 3000)
    ax.set_ylim(-3, 103)
    ax.set_xlabel("steps the model is run for (log scale)")
    ax.set_ylabel("exact-match accuracy (%)")
    ax.set_title("Running far past the training horizon: 50-digit addition")
    ax.legend(loc="lower left", fontsize=8.5, bbox_to_anchor=(0.0, 0.1))
    finish(fig, "addition_overthinking.png")


@torch.no_grad()
def addition_ripples():
    p = os.path.join(CK, "addition_tessera.pt")
    if not os.path.exists(p):
        return
    from experiments.exp_addition import TOPO, run_tessera
    from tessera.tasks import addition_adversarial, addition_batch
    m = _load_addition_model()
    torch.manual_seed(5)
    n = 160
    probs = [("random 160-digit problem", addition_batch(1, n, carry_heavy=0.0)),
             ("carry-heavy 160-digit problem", addition_batch(1, n, carry_heavy=1.0)),
             ("worst case: 999…9 + 1", addition_adversarial(1, n))]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.2), sharey=False)
    for ax, (title, (x, y)) in zip(axes, probs):
        _, _, res = run_tessera(m, x, True, 2 * n + 50)          # certified halting step
        stop = int(res.steps[0])
        e = m.embed(x)
        s = m.init_state(1, x.shape[1])
        rows = []
        for t in range(stop):
            s2 = m.step(e, s, TOPO)
            ch = (s2 != s).any(-1)[0]
            rows.append(ch.float().numpy())
            s = s2
        img = np.array(rows)
        ax.imshow(img, aspect="auto", interpolation="nearest",
                  cmap=matplotlib.colors.ListedColormap([SURFACE, S1]), vmin=0, vmax=1)
        ax.grid(False)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("cell (least-significant digit at left)")
        ax.set_ylabel("step")
        late = np.nonzero(img[len(img) // 2:].sum(0))[0]
        if len(rows) > 30 and 0 < len(late) <= 6 and "worst" not in title:
            ax.annotate("cells blinking in spare bits\n(answer unaffected; certified\nby local periodicity)",
                        (late[0], len(rows) * 0.7), xytext=(-10, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=8, color=INK2)
        writes = int(img.sum())
        ax.text(0.98, 0.04, f"{len(rows)} steps to certified halt\n{writes:,} writes (dense: {len(rows) * (n + 1):,})",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK2,
                bbox=dict(facecolor=SURFACE, edgecolor=GRID, boxstyle="round,pad=0.3"))
    fig.suptitle("Where the thinking happens: a mark = a cell that changed state at that step",
                 color=INK, fontsize=12, fontweight="semibold")
    finish(fig, "addition_ripples.png")


# ----------------------------------------------------------------------------------------
# Mazes
# ----------------------------------------------------------------------------------------

def maze_accuracy():
    t, c, cnn = load("maze_tessera.json"), load("maze_continuous.json"), load("maze_cnn.json")
    if t is None:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    def xs_ys(d):
        ks = sorted(d, key=int)
        return [d[k]["cells"] for k in ks], [100 * d[k]["acc"] for k in ks]
    ax.axvspan(20, 13 * 13, color=BAND, zorder=0)
    ax.text(60, 50, "trained on\n≤ 13×13", color=MUTED, fontsize=9, ha="center", va="center")
    x, y = xs_ys(t["eval"])
    line(ax, x, y, S1, f"Tessera-2D (discrete, {t['params'] / 1e3:.0f}K params)", "Tessera", dy=6)
    if cnn:
        x, y = xs_ys(cnn["eval"])
        line(ax, x, y, S2, f"20-layer CNN ({cnn['params'] / 1e3:.0f}K params)", "CNN", dy=-6)
    if c:
        x, y = xs_ys(c["eval"])
        line(ax, x, y, S4, "Tessera-2D, continuous state (ablation)", "Continuous", dy=-6)
    ax.set_xscale("log")
    ax.set_ylim(-3, 103)
    ax.set_xlabel("maze size in grid cells (log scale)")
    ax.set_ylabel("mazes solved exactly (%)")
    ax.set_title("Mazes: mark the unique start→goal path")
    ax.legend(loc="lower left", fontsize=8.5, bbox_to_anchor=(0.0, 0.08))
    finish(fig, "maze_accuracy.png")


@torch.no_grad()
def maze_settling():
    p = os.path.join(CK, "maze_tessera.pt")
    if not os.path.exists(p):
        return
    from experiments.exp_maze import make_tessera
    from tessera.core import Grid2D, certified_answer, settle_reactive
    from tessera.tasks import maze_batch
    m = make_tessera(True)
    m.load_state_dict(torch.load(p))
    m.eval()
    k = 16
    H = 2 * k + 1
    x, y = maze_batch(1, k, np.random.default_rng(2024))
    topo = Grid2D(H, H)
    e = m.embed(x)
    res = settle_reactive(m, e, topo, 4000)
    final, cert = certified_answer(m, e, topo, res)
    stop = int(res.steps[0])
    correct = bool((final == y).all())
    s = m.init_state(1, H * H)
    preds = []
    for t in range(1, stop + 1):
        s = m.step(e, s, topo)
        preds.append((t, m.readout(e, s).argmax(-1)[0].view(H, H).numpy()))
    picks = sorted(set([0, stop // 8, stop // 4, stop // 2, (3 * stop) // 4, stop - 1]))
    fig, axes = plt.subplots(1, len(picks), figsize=(2.2 * len(picks), 2.75))
    xg = x[0].view(H, H).numpy()

    def rgb(h):
        return [int(h[j:j + 2], 16) / 255 for j in (1, 3, 5)]
    for ax, i in zip(axes, picks):
        step, pr = preds[i]
        img = np.ones((H, H, 3))
        img[xg == 0] = rgb("#383835")
        img[(xg != 0) & (pr == 1)] = rgb(S1)
        img[(xg != 0) & (pr == 0)] = rgb(BLUE_LIGHT)
        img[xg == 2] = rgb(S2)
        img[xg == 3] = rgb(S3)
        ax.imshow(img, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"step {step}", fontsize=9, color=INK2)
    fig.suptitle(f"Settling a {H}×{H} maze (trained on ≤ 13×13): dark blue = possibly on the path, light = ruled out",
                 color=INK, fontsize=10.5, fontweight="semibold")
    finish(fig, "maze_settling.png",
           f"Orange = start, aqua = goal. Certified halt at step {stop}; the final frame "
           f"{'is exactly the true path' if correct else 'differs from the true path'}.")


# ----------------------------------------------------------------------------------------
# Programs
# ----------------------------------------------------------------------------------------

def programs_depth():
    t, tf = load("programs_tessera.json"), load("programs_transformer.json")
    if t is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]

    def bd(d):
        ks = [k for k in sorted(d, key=int) if int(k) <= 30]
        return [int(k) for k in ks], [100 * d[k] for k in ks]
    ax.axvspan(-0.5, 15, color=BAND, zorder=0)
    ax.text(10, 20, "depths seen\nin training", color=MUTED, fontsize=9, ha="center", va="center")
    x, y = bd(t["by_depth"])
    line(ax, x, y, S1, "Tessera-D (52K params)", "Tessera-D", dy=-10, markers=False)
    if tf:
        x, y = bd(tf["by_depth"])
        line(ax, x, y, S2, f"set transformer, 6 layers ({tf['params'] / 1e6:.1f}M params)", "6 layers", dy=-10,
             markers=False)
    ax.set_ylim(-3, 103)
    ax.set_xlabel("dependency depth of the variable (hops to a constant)")
    ax.set_ylabel("variables evaluated correctly (%)")
    ax.set_title("Accuracy per reasoning hop", fontsize=11)
    ax.legend(loc="center right", fontsize=8.5)

    ax = axes[1]
    ex = t.get("exact_links", {}).get("chain_addsub", {})
    ll = t.get("learned_links", {}).get("chain_addsub", {})
    ax.axvspan(10, 16, color=BAND, zorder=0)
    if ex:
        ns = sorted(ex, key=int)
        line(ax, [int(n) - 1 for n in ns], [100 * ex[n]["acc"] for n in ns], S1,
             "exact name lookup", "exact names", dy=8)
    if ll:
        ns = sorted(ll, key=int)
        line(ax, [int(n) - 1 for n in ns], [100 * ll[n]["acc"] for n in ns], S3,
             "learned name matching (as trained)", "learned names", dy=10)
    ax.set_xscale("log")
    ax.set_xlim(10, 30000)
    ax.set_ylim(-3, 103)
    ax.set_xlabel("hops in a single + / − reference chain (log scale)")
    ax.set_ylabel("whole programs correct (%)")
    ax.set_title("Long + / − chains, Tessera-D trained on ≤ 15 hops", fontsize=11)
    ax.legend(loc="lower left", fontsize=8.5, bbox_to_anchor=(0.0, 0.06))
    finish(fig, "programs.png", "Statements are shuffled and names are random per program. Left: 64-statement programs.")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ROOT)
    for f in (addition_accuracy, addition_compute, addition_adaptive, addition_overthinking,
              addition_ripples, maze_accuracy, maze_settling, programs_depth):
        try:
            f()
        except Exception as ex:  # keep going; report
            print("FAILED", f.__name__, repr(ex))
