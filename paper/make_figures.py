#!/usr/bin/env python3
"""Draw the paper's charts from data/results.json into figures/ (PNG for the page and for Substack, SVG for print).

    conda run -n lerobot-mj4 python paper/make_figures.py

Light work only: matplotlib, no simulator. Every number comes from data/results.json, which names its source file.
"""
import json
import math
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
D = json.loads((HERE / "data" / "results.json").read_text())

FONT = "Inter" if any("Inter" == f.name for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
INK, INK2, MUTED, RULE = "#1d1c1a", "#45423d", "#8a857c", "#e3dfd6"
ACCENT, ACCENT_LIGHT = "#b5391f", "#e9b8aa"
# Categorical slots, validated with the dataviz validator (light mode: all hard checks pass;
# contrast WARN on slots 2-4 -> every chart carries direct labels or a table next to it).
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]

plt.rcParams.update({
    "font.family": FONT, "font.size": 9.5, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": RULE, "axes.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.spines.top": False, "axes.spines.right": False,
    "svg.fonttype": "none", "figure.dpi": 100,
})


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson interval for k successes in n trials, in percent."""
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (mid - half), 100 * (mid + half)


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.png", dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(OUT / f"{name}.svg", facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("wrote", name)


def grid_x(ax):
    ax.grid(axis="x", color=RULE, linewidth=0.7)
    ax.set_axisbelow(True)


def grid_y(ax):
    ax.grid(axis="y", color=RULE, linewidth=0.7)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- 1. the spine: best policy of each version
def fig_progress():
    rows = D["best_policies_100"]["rows"]
    n = D["best_policies_100"]["scenes"]
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows):
        lo, hi = wilson(r["success"], n)
        top = r["key"] == "v7"
        ax.barh(y, r["success"], height=0.56, color=ACCENT if top else ACCENT_LIGHT, zorder=2)
        ax.plot([lo, hi], [y, y], color=INK2, linewidth=1.1, zorder=3, solid_capstyle="butt")
        ax.plot([lo, lo], [y - 0.12, y + 0.12], color=INK2, linewidth=1.1, zorder=3)
        ax.plot([hi, hi], [y - 0.12, y + 0.12], color=INK2, linewidth=1.1, zorder=3)
        ax.plot([r["old_rule"]], [y], marker="|", markersize=11, markeredgewidth=2, color=INK, zorder=4)
        ax.text(hi + 1.6, y, f"{r['success']}", va="center", ha="left", fontsize=9.5,
                fontweight="bold" if top else "normal", color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r['label']}  ({r['ckpt']})" for r in rows], fontsize=8.6, color=INK2)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Successful harvests out of 100 held-out scenes (policy alone)")
    grid_x(ax)
    ax.spines["left"].set_visible(False)
    # legend above the plot: bar = new rule, tick = old rule, whisker = 95 % interval
    handles = [plt.Rectangle((0, 0), 1, 1, color=ACCENT_LIGHT),
               plt.Line2D([], [], color=INK, marker="|", markersize=9, markeredgewidth=2, linestyle="none"),
               plt.Line2D([], [], color=INK2, linewidth=1.1)]
    ax.legend(handles, ["success: part of the truss in the crate", "old rule: every fruit in the crate",
                        "95 % interval"], frameon=False, fontsize=7.8, ncol=3, loc="upper center",
              bbox_to_anchor=(0.36, 1.12), handlelength=1.4, columnspacing=1.6)
    save(fig, "fig_progress")


# ---------------------------------------------------------------- 2. per-checkpoint, 25 scenes
def fig_checkpoints():
    S = D["checkpoints_25"]["series"]
    order = [("v3", "v3"), ("v5", "v5"), ("v5b64", "v5 batch 64"), ("v6b64", "v6"), ("v7", "v7")]
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    for i, (k, lab) in enumerate(order):
        xs, ys = S[k]["steps_k"], S[k]["success"]
        c = CAT[i]
        ax.plot(xs, ys, color=c, linewidth=2, zorder=3, solid_joinstyle="round")
        ax.plot(xs, ys, linestyle="none", marker="o", markersize=4.2, color=c,
                markeredgecolor="white", markeredgewidth=1, zorder=4)
        best = max(range(len(ys)), key=lambda j: ys[j])
        ax.annotate(f"{ys[best]}", (xs[best], ys[best]), xytext=(0, 6), textcoords="offset points",
                    ha="center", fontsize=7.8, color=INK2)
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 25)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    ax.set_xticklabels(["0", "10k", "20k", "30k", "40k", "50k", "60k", "70k", "80k", "90k", "100k"])
    ax.set_xlabel("Training steps (updates) at the checkpoint")
    ax.set_ylabel("Successes out of 25 scenes")
    grid_y(ax)
    handles = [plt.Line2D([], [], color=CAT[i], linewidth=2, marker="o", markersize=4) for i in range(len(order))]
    ax.legend(handles, [lab for _, lab in order], frameon=False, fontsize=7.8, ncol=5,
              loc="upper center", bbox_to_anchor=(0.5, 1.13), handlelength=1.6, columnspacing=1.4)
    save(fig, "fig_checkpoints")


# ---------------------------------------------------------------- 3. failure buckets
def fig_buckets():
    B = D["failure_buckets"]
    names = B["buckets"]
    rows = list(B["rows"].items())
    colors = ["#3f6b4f"] + CAT[:4]
    short = ["Success", "Closed beside the stalk", "Cut, dropped at once", "Lost before crate", "Fruit off / wrong cut"]
    fig, ax = plt.subplots(figsize=(7.4, 2.25))
    for yi, (lab, vals) in enumerate(rows[::-1]):
        left = 0
        for j, v in enumerate(vals):
            ax.barh(yi, v, left=left, height=0.58, color=colors[j], edgecolor="white", linewidth=1.5, zorder=2)
            if v >= 4:
                ax.text(left + v / 2, yi, str(v), ha="center", va="center", fontsize=8,
                        color="white" if j in (0, 1, 5) else INK)
            left += v
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lab for lab, _ in rows[::-1]], fontsize=8.6, color=INK2)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Scenes out of 100 (heldout_v5)")
    ax.spines["left"].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    ax.legend(handles, short, frameon=False, fontsize=7.6, ncol=5, loc="upper center",
              bbox_to_anchor=(0.5, 1.3), handlelength=1.0, columnspacing=1.1)
    save(fig, "fig_buckets")
    _ = names


# ---------------------------------------------------------------- 4. how far the jaw was at the last look
def fig_lastlook():
    rows = D["last_look"]["rows"]
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    xs = range(len(rows))
    for x, r in zip(xs, rows):
        ax.bar(x, r["success_pct"], width=0.58, color=ACCENT_LIGHT if x else ACCENT, zorder=2)
        ax.text(x, r["success_pct"] + 2, f"{r['success_pct']} %", ha="center", fontsize=8.6, color=INK)
        ax.text(x, 4, f"n = {r['scenes']}", ha="center", fontsize=7.4, color=INK2)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([r["band"] for r in rows], fontsize=8.4)
    ax.set_ylim(0, 85)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylabel("Success")
    ax.set_xlabel("Jaw to stalk at the policy's last look before it closes")
    grid_y(ax)
    save(fig, "fig_lastlook")


# ---------------------------------------------------------------- 5. step 0: same policy, played differently
def fig_step0():
    rows = D["step0"]["rows"]
    base = D["step0"]["baseline"]
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    ys = list(range(len(rows)))[::-1]
    lo, hi = wilson(base, 100)
    ax.axvspan(lo, hi, color="#f3f0e8", zorder=0)
    ax.axvline(base, color=MUTED, linewidth=0.9, linestyle=(0, (3, 3)), zorder=1)
    for y, r in zip(ys, rows):
        c = ACCENT if r["success"] < base - 5 else INK2
        ax.plot([base, r["success"]], [y, y], color=RULE, linewidth=1.6, zorder=2)
        ax.plot([r["success"]], [y], marker="o", markersize=6.5, color=c, markeredgecolor="white",
                markeredgewidth=1.4, zorder=3)
        ax.text(r["success"] + (1.2 if r["success"] >= base else -1.2), y, str(r["success"]),
                ha="left" if r["success"] >= base else "right", va="center", fontsize=8, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([r["setting"] for r in rows], fontsize=8.4, color=INK2)
    ax.set_xlim(40, 80)
    ax.set_xlabel("Successes out of 100 (v7 20k, heldout_v5). Band: 95 % interval around 62")
    ax.spines["left"].set_visible(False)
    grid_x(ax)
    save(fig, "fig_step0")


# ---------------------------------------------------------------- 6. one-layout control: rises, then collapses
def fig_onelayout():
    O = D["onelayout_control"]
    xs, ys, n = O["steps_k"], O["success"], O["rollouts"]
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    for x, y in zip(xs, ys):
        lo, hi = wilson(y, n)
        ax.plot([x, x], [lo, hi], color=RULE, linewidth=3, zorder=1, solid_capstyle="round")
    ax.plot(xs, [100 * y / n for y in ys], color=ACCENT, linewidth=2, zorder=3)
    ax.plot(xs, [100 * y / n for y in ys], linestyle="none", marker="o", markersize=5.5, color=ACCENT,
            markeredgecolor="white", markeredgewidth=1.2, zorder=4)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y}/{n}", (x, 100 * y / n), xytext=(7, 2), textcoords="offset points", fontsize=8, color=INK2)
    ax.axhline(90, color=MUTED, linewidth=0.9, linestyle=(0, (3, 3)))
    ax.text(14.2, 92, "gate: 90 %", fontsize=7.6, color=MUTED)
    ax.set_xlim(13, 53)
    ax.set_ylim(0, 105)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x}k" for x in xs])
    ax.set_xlabel("Training steps at the checkpoint")
    ax.set_ylabel("Success, %")
    grid_y(ax)
    save(fig, "fig_onelayout")


if __name__ == "__main__":
    fig_onelayout()
    fig_progress()
    fig_checkpoints()
    fig_buckets()
    fig_lastlook()
    fig_step0()
