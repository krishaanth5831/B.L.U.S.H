#!/usr/bin/env python3
"""Draw the paper's charts from data/results.json into figures/ (PNG for the page and for Substack, SVG for print).

    conda run -n lerobot-mj4 python paper/make_figures.py              # all charts
    conda run -n lerobot-mj4 python paper/make_figures.py fig_lottery  # only the named ones

Light work only: matplotlib, no simulator. Every number comes from data/results.json, which names its source file.
"""
import json
import math
import pathlib
import sys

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


# ---------------------------------------------------------------- 7. v8: where the failures moved (200 scenes)
def fig_v8():
    V = D["v8_outcomes_200"]
    order = [("v7", "v7"), ("step 1", "step 1: v7 without\nthe back-off rescues"), ("v8", "v8: step 1 + 313\nslide-in rescues")]
    colors = ["#3f6b4f"] + CAT[:4]
    short = ["Success", "Never cut", "Lost at the cut", "Lost later", "Fruit off / wrong cut"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.4, 2.55), gridspec_kw={"width_ratios": [1.75, 1], "wspace": 0.3})
    # left: what happened in each of the 200 scenes ("never cut" = closed beside the stalk + never closed)
    for yi, (k, _) in enumerate(order[::-1]):
        v = V["rows"][k]
        vals = [v[0], v[1] + v[2], v[3], v[4], v[5]]
        left = 0
        for j, x in enumerate(vals):
            ax.barh(yi, x, left=left, height=0.58, color=colors[j], edgecolor="white", linewidth=1.5, zorder=2)
            if x >= 9:
                ax.text(left + x / 2, yi, str(x), ha="center", va="center", fontsize=8,
                        color="white" if j in (0, 1) else INK)
            left += x
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([lab for _, lab in order[::-1]], fontsize=8.2, color=INK2)
    ax.set_xlim(0, 200)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.set_xlabel("Scenes out of 200 (both lists)")
    ax.spines["left"].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    fig.legend(handles, short, frameon=False, fontsize=7.4, ncol=5, loc="upper left",
               bbox_to_anchor=(0.0, 1.07), handlelength=1.0, columnspacing=1.0, handletextpad=0.5)
    # right: success by half of the row, in percent of that half's scenes
    H = V["halves"]
    groups = [("near", H["near_scenes"], "near half\n(110 scenes)"), ("crate", H["crate_scenes"], "half by the crate\n(90 scenes)")]
    shade = {"v7": "#b9b3a7", "step 1": ACCENT_LIGHT, "v8": ACCENT}
    w = 0.25
    for gi, (g, n, _) in enumerate(groups):
        for bi, (k, _) in enumerate(order):
            x = gi + (bi - 1) * (w + 0.03)
            pct = 100 * H[k][g] / n
            bx.bar(x, pct, width=w, color=shade[k], zorder=2)
            bx.text(x, pct + 2.5, str(H[k][g]), ha="center", fontsize=7.6, color=INK)
    bx.set_xticks(range(len(groups)))
    bx.set_xticklabels([lab for _, _, lab in groups], fontsize=7.8)
    bx.legend([plt.Rectangle((0, 0), 1, 1, color=shade[k]) for k, _ in order], [k for k, _ in order],
              frameon=False, fontsize=7.4, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.24),
              handlelength=1.0, columnspacing=1.0, handletextpad=0.5)
    bx.set_ylim(0, 100)
    bx.set_yticks([0, 25, 50, 75, 100])
    bx.set_ylabel("Success, %")
    grid_y(bx)
    save(fig, "fig_v8")


# ---------------------------------------------------------------- 8. one long run: the checkpoint lottery
def fig_lottery():
    T = D["t4_v7_checkpoints_200"]
    xs, ys = T["steps_k"], T["success"]
    ref = T["reference_v7_laptop_20k"]
    cool = T["cooldown_from_50k"]
    xc = xs[-1] + cool["updates_k"]
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    ax.axhline(ref, color=MUTED, linewidth=0.9, linestyle=(0, (3, 3)), zorder=1)
    ax.text(41.2, ref + 2.2, f"v7 trained on the laptop, 20k: {ref}", fontsize=7.6, color=MUTED)
    ax.plot(xs, ys, color=INK2, linewidth=1.3, zorder=2, solid_joinstyle="round")
    ax.plot(xs, ys, linestyle="none", marker="o", markersize=6, color=ACCENT, markeredgecolor="white",
            markeredgewidth=1.3, zorder=4)
    twice = {int(k): v for k, v in T["second_run"].items()}
    for i, (x, y) in enumerate(zip(xs, ys)):
        lo = ys[i - 1] if i else None
        hi = ys[i + 1] if i + 1 < len(ys) else None
        below = all(n is None or y < n for n in (lo, hi))       # a local low: label under the dot
        if x in twice:                                          # keep clear of the second-run dot on the right
            falling = lo is not None and lo > y                 # the line arrives from the upper left
            off, ha = ((-4, -13), "center") if below or falling else ((-6, 6), "right")
            ax.annotate(str(y), (x, y), xytext=off, textcoords="offset points", ha=ha, fontsize=8.2, color=INK)
        else:
            ax.annotate(str(y), (x, y), xytext=(0, -12 if below else 7), textcoords="offset points",
                        ha="center", fontsize=8.2, color=INK,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})   # 118 sits on the 122 line
    # the same test a second time: hollow dots, set a little to the right, with their own numbers
    for x2, y2 in twice.items():
        ax.plot([x2 + 0.5], [y2], linestyle="none", marker="o", markersize=5, markerfacecolor="white",
                markeredgecolor=INK2, markeredgewidth=1.2, zorder=3)
        ax.annotate(str(y2), (x2 + 0.5, y2), xytext=(6, -3), textcoords="offset points", ha="left",
                    fontsize=7.6, color=INK2)
    # 50k after the cool-down: the final weights (filled diamond) and their running average (hollow diamond)
    ax.annotate("", xy=(xc, cool["success"] - 2.5), xytext=(xs[-1] + 0.3, ys[-1] + 2.5),
                arrowprops={"arrowstyle": "->", "color": "#3f6b4f", "linewidth": 1.4, "shrinkA": 2, "shrinkB": 2})
    ax.plot([xc], [cool["success"]], linestyle="none", marker="D", markersize=6.5, color="#3f6b4f",
            markeredgecolor="white", markeredgewidth=1.3, zorder=4)
    ax.annotate(str(cool["success"]), (xc, cool["success"]), xytext=(8, -5), textcoords="offset points",
                ha="left", fontsize=8.6, fontweight="bold", color=INK)
    avg = cool["running_average_success"]
    ax.plot([xc], [avg], linestyle="none", marker="D", markersize=6, markerfacecolor="white",
            markeredgecolor="#3f6b4f", markeredgewidth=1.4, zorder=4)
    ax.annotate(str(avg), (xc, avg), xytext=(8, -1), textcoords="offset points", ha="left", fontsize=8.6,
                fontweight="bold", color=INK,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})          # sits on the 122 line
    ax.set_xlim(28.6, 57.2)
    ax.set_ylim(45, 142)
    ax.set_yticks([60, 80, 100, 120, 140])
    ax.set_xticks(xs + [xc])
    ax.set_xticklabels([f"{x}k" for x in xs] + ["50k + 5k\ncool-down"], fontsize=7.2)
    ax.set_xlabel("Training updates at the checkpoint")
    ax.set_ylabel("Successes out of 200 scenes")
    grid_y(ax)
    handles = [plt.Line2D([], [], color=INK2, linewidth=1.3, marker="o", markersize=6, markerfacecolor=ACCENT,
                          markeredgecolor="white", markeredgewidth=1.3),
               plt.Line2D([], [], linestyle="none", marker="o", markersize=5, markerfacecolor="white",
                          markeredgecolor=INK2, markeredgewidth=1.2),
               plt.Line2D([], [], linestyle="none", marker="D", markersize=6.5, color="#3f6b4f",
                          markeredgecolor="white", markeredgewidth=1.3),
               plt.Line2D([], [], linestyle="none", marker="D", markersize=6, markerfacecolor="white",
                          markeredgecolor="#3f6b4f", markeredgewidth=1.4)]
    ax.legend(handles, ["saved checkpoint", "the same test run a second time",
                        "50k after the cool-down, final weights", "the same, running average of the weights"],
              frameon=False, fontsize=7.8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13),
              handlelength=1.6, columnspacing=1.2, handletextpad=0.4)
    save(fig, "fig_lottery")


# ---------------------------------------------------------------- 9. memorising? the late checkpoint on scenes it trained on
def fig_memorise():
    M = D["memorising_test"]
    groups = [("training", "240 scenes drawn from\nthe training episodes"), ("held_out", "200 held-out scenes")]
    fig, ax = plt.subplots(figsize=(7.4, 2.7))
    w = 0.2
    for gi, (g, _) in enumerate(groups):
        n = M[g]["scenes"]
        for bi, (k, c) in enumerate((("35k", ACCENT_LIGHT), ("50k", ACCENT))):
            x = gi + (bi - 0.5) * (w + 0.03)
            pct = 100 * M[g][k] / n
            ax.bar(x, pct, width=w, color=c, zorder=2)
            ax.text(x, pct + 2, f"{M[g][k]}/{n}", ha="center", fontsize=8, color=INK)
            ax.text(x, 3.5, k, ha="center", fontsize=7.6, color=INK if bi == 0 else "white")
        ax.text(gi, 87, f"50k keeps {M[g]['50k'] / M[g]['35k']:.2f} of 35k's score", ha="center", fontsize=7.8,
                color=INK2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([lab for _, lab in groups], fontsize=8.2)
    ax.set_xlim(-0.75, 1.75)
    ax.set_ylim(0, 96)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylabel("Success, %")
    grid_y(ax)
    save(fig, "fig_memorise")


# ---------------------------------------------------------------- 10. the repeat of v7's training: saves in a row
def fig_repeat():
    R = D["repeat_v7_laptop_seed2000_200"]
    xs, ys = R["steps_k"], R["success"]          # the five saves 18k..22k: the cool-downs start from two of them
    early = R.get("single_saves_8k_to_17k")     # tested on 11 Dec: every save inside the two earlier averages
    lx, ly = (early["steps_k"] + xs, early["success"] + ys) if early else (xs, ys)
    ref = R["reference_v7_laptop_20k"]
    avgs = R["averages_of_five"]                # each: from_k, to_k, success (plain average of five saves' weights)
    cools = R["cooldowns"]                      # each: from_k, updates_k, success (final weights)
    emas = {c["from_k"]: c["success"] for c in R["cooldowns_running_average"]}   # the same cool-downs' second copy
    green = "#3f6b4f"                           # the cool-down's colour in fig_lottery
    white = {"facecolor": "white", "edgecolor": "none", "pad": 0.6}
    dot = {"linestyle": "none", "marker": "o", "markersize": 6, "color": ACCENT, "markeredgecolor": "white",
           "markeredgewidth": 1.3}
    diamond = {"linestyle": "none", "marker": "D", "markersize": 6.5, "color": green, "markeredgecolor": "white",
               "markeredgewidth": 1.3}
    # two panels on one scale: the saves along the training with the averages, and the two cool-downs as
    # before and after. One panel put the cool-downs' ends at 24k and 25k, and their arrows crossed the saves.
    # The right panel got a third column on 10 Dec (the running averages), so it is wider than the first 2.35 : 1
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.4, 3.9 if early else 3.45), sharey=True,
                                 gridspec_kw={"width_ratios": [1.75, 1], "wspace": 0.05})

    # ---- left: the saves, 1,000 updates apart, and the plain averages of five neighbouring saves
    for a in avgs:      # a bar across the saves it averages. Its score sits over the bar's middle, or under it
        ax.plot([a["from_k"], a["to_k"]], [a["success"]] * 2, color=CAT[0], linewidth=2.6, solid_capstyle="round",
                zorder=1.5)                                    # where tested saves are drawn above the bar
        mid = (a["from_k"] + a["to_k"]) / 2
        if a["from_k"] <= 20 <= a["to_k"]:      # the first training's 20k mark sits over this bar: number under it
            at, under = mid, True
        else:                                   # over the bar, at the save nearest the middle with no dot just above
            free = [x for x in sorted(range(a["from_k"], a["to_k"] + 1), key=lambda x: abs(x - mid))
                    if not any(abs(x2 - x) <= 0.5 and a["success"] - 5 <= y2 <= a["success"] + 20
                               for x2, y2 in zip(lx, ly))]
            at, under = (free[0], False) if free else (mid, True)
        ax.annotate(str(a["success"]), (at, a["success"]), xytext=(0, -12 if under else 5),
                    textcoords="offset points", ha="center", fontsize=8.2, color=INK, bbox=white)
    ax.plot(lx, ly, color=INK2, linewidth=1.3, zorder=2.5, solid_joinstyle="round")
    ax.plot(lx, ly, zorder=4, **dot)
    for i, (x, y) in enumerate(zip(lx, ly)):
        lo = ly[i - 1] if i else None
        hi = ly[i + 1] if i + 1 < len(ly) else None
        if i + 1 == len(ly):                                   # the last save: its number beside it, clear of the bar
            off, ha = (8, -3), "left"
        elif (all(n is None or y < n for n in (lo, hi))         # a local low: its number under the dot,
              and not any(a["from_k"] <= x <= a["to_k"] and y - 15 <= a["success"] <= y for a in avgs)):
            off, ha = (0, -13), "center"                       # unless an average's bar runs just under it
        else:
            off, ha = (0, 7), "center"
        ax.annotate(str(y), (x, y), xytext=off, textcoords="offset points", ha=ha, fontsize=8.2, color=INK,
                    bbox=white)
    # the first training has one tested save, at 20k: a single mark, not a level
    ax.plot([20], [ref], linestyle="none", marker="s", markersize=5.6, color=MUTED, markeredgecolor="white",
            markeredgewidth=1.3, zorder=4)
    ax.annotate(str(ref), (20, ref), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.2,
                color=INK2, bbox=white)
    left = min([lx[0]] + [a["from_k"] for a in avgs])
    ax.set_xlim(left - 0.9, xs[-1] + 1.5)
    ticks = sorted(set(range(left, lx[0], 2)) | set(lx))
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t}k" for t in ticks], fontsize=7.2)
    ax.set_xlabel("Training updates at the checkpoint")
    ax.set_ylabel("Successes out of 200 scenes")
    grid_y(ax)

    # ---- right: each cool-down, from the save it started at to its end. The end has two copies: the final weights
    # and their running average. A dotted line joins them, because they are two readings of one end, not two steps
    top = max(c["success"] for c in cools)
    for c in cools:
        y0, y1, y2 = ys[xs.index(c["from_k"])], c["success"], emas[c["from_k"]]
        bx.plot([0, 1], [y0, y1], color=green, linewidth=1.3, alpha=0.8, zorder=2, solid_capstyle="round")
        bx.plot([1, 2], [y1, y2], color=green, linewidth=1.1, alpha=0.8, zorder=2, linestyle=(0, (1.2, 2.2)),
                dash_capstyle="round")
        bx.plot([0], [y0], zorder=4, **dot)
        bx.plot([1, 2], [y1, y2], zorder=4, **diamond)
        bx.annotate(f"{c['from_k']}k save: {y0}", (0, y0), xytext=(-8, -3), textcoords="offset points", ha="right",
                    fontsize=8.2, color=INK, bbox=white)
        # the two final-weights numbers sit over the higher mark and under the lower one, clear of both lines
        bx.annotate(str(y1), (1, y1), xytext=(0, 8) if y1 == top else (0, -14), textcoords="offset points",
                    ha="center", fontsize=8.6, fontweight="bold", color=INK, bbox=white)
        bx.annotate(str(y2), (2, y2), xytext=(8, -3), textcoords="offset points", ha="left", fontsize=8.6,
                    fontweight="bold", color=INK, bbox=white)
    bx.set_xlim(-1.95, 2.75)             # room on the left for "19k save: 118", on the right for the end's number
    bx.set_xticks([0, 1, 2])
    bx.set_xticklabels(["the save", "final\nweights", "running\naverage"], fontsize=7.2)
    bx.set_xlabel("Two cool-downs of 5,000 updates")
    bx.tick_params(axis="y", length=0)
    grid_y(bx)
    fig.align_xlabels((ax, bx))          # the right panel's tick labels take two lines

    vals = ly + [ref] + [a["success"] for a in avgs] + [c["success"] for c in cools] + list(emas.values())
    ax.set_ylim(min(45, min(vals) - 18), 142)
    ax.set_yticks([t for t in (0, 20, 40, 60, 80, 100, 120, 140) if t > ax.get_ylim()[0]])
    handles = [plt.Line2D([], [], color=INK2, linewidth=1.3, marker="o", markersize=6, markerfacecolor=ACCENT,
                          markeredgecolor="white", markeredgewidth=1.3),
               plt.Line2D([], [], linestyle="none", marker="s", markersize=5.6, color=MUTED,
                          markeredgecolor="white", markeredgewidth=1.3),
               plt.Line2D([], [], color=CAT[0], linewidth=2.6, solid_capstyle="round"),
               plt.Line2D([], [], **diamond)]
    names = ["save of the second training", "the first training's 20k save", "plain average of five saves",
             "after a cool-down"]
    fig.legend(handles, names, frameon=False, fontsize=7.8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.0),
               handlelength=1.6, columnspacing=1.2, handletextpad=0.4)
    save(fig, "fig_repeat")


FIGURES = [fig_onelayout, fig_progress, fig_checkpoints, fig_buckets, fig_lastlook, fig_step0,
           fig_v8, fig_lottery, fig_memorise, fig_repeat]

if __name__ == "__main__":
    wanted = set(sys.argv[1:])
    unknown = wanted - {f.__name__ for f in FIGURES}
    if unknown:
        sys.exit(f"unknown figure(s): {', '.join(sorted(unknown))}")
    for f in FIGURES:
        if not wanted or f.__name__ in wanted:
            f()
