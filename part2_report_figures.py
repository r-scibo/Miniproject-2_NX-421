"""Report versions of the Part 2 accuracy figures (P2_loso.png, P2_learning_curve.png).

No model fitting and no dataset needed: every plotted value is read from
results_part2.json, which Part_2.ipynb writes. The figures are drawn at their printed
size (the report places each panel 35 mm high), so the text is not scaled down.
Run it after Part_2.ipynb: it replaces the two PNGs the notebook saves in figures/.

usage: python part2_report_figures.py [--results results_part2.json] [--out figures]
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MM = 1 / 25.4
H = 35 * MM                      # panel height in the report
W_LOSO, W_LC = 79.7 * MM, 47.1 * MM   # same aspect ratios as the current PNGs: drop-in replacements

# one colour per decoder, the same in both panels
C_WITHIN, C_CROSS, C_Z = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
CHANCE = 100 / 12

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 6.5,
    "axes.labelsize": 6.5, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0, "xtick.major.size": 2, "ytick.major.size": 0,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2,
    "legend.fontsize": 6, "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
})


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_ylim(-3, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def reference(ax, y, text, x=0.995, ha="right", va="bottom"):
    ax.axhline(y, color=INK2, lw=0.8, dashes=(4, 2.5), zorder=1.5)
    ax.annotate(text, (x, y), xycoords=("axes fraction", "data"), xytext=(0, 1.2 if va == "bottom" else -1.2),
                textcoords="offset points", ha=ha, va=va, fontsize=6, color=INK2)


def loso(res, out):
    ps = res["per_subject"]
    subs = sorted(ps["LOSO"], key=lambda s: ps["LOSO"][s])          # weakest to strongest transfer
    within = np.array([ps["within"][s] for s in subs]) * 100
    cross = np.array([ps["LOSO"][s] for s in subs]) * 100
    z = np.array([ps["LOSO z-scored"][s] for s in subs]) * 100
    x = np.arange(len(subs))

    fig, ax = plt.subplots(figsize=(W_LOSO, H))
    style(ax)
    d = 0.16                                                         # side-by-side, so equal values stay visible
    ax.plot([x - d, x + d], [cross, z], color=AXIS, lw=0.8, zorder=2)  # what z-scoring changes, per subject
    kw = dict(s=11, edgecolor="white", linewidth=0.5, zorder=3, clip_on=False)
    ax.scatter(x, within, color=C_WITHIN, label="Within-subject", **kw)
    ax.scatter(x - d, cross, color=C_CROSS, label="Cross-subject", **kw)
    ax.scatter(x + d, z, color=C_Z, label="Cross-subject, z-scored", **kw)
    reference(ax, CHANCE, "chance 8.3 %")
    ax.set_xticks(x)
    ax.set_xticklabels(subs, fontsize=5.5)
    ax.set_xlim(-0.8, len(subs) - 0.2)
    ax.set_xlabel("Test subject, ordered by cross-subject accuracy")
    ax.set_ylabel("Window accuracy (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.04), ncol=3, handletextpad=0.1, columnspacing=1.2,
              borderaxespad=0, borderpad=0, labelcolor=INK)
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.235, top=0.875)
    save(fig, out, "P2_loso")


def learning_curve(res, out):
    seq, zs = np.array(res["lc_seq"]) * 100, np.array(res["lc_seq_norm"]) * 100
    rm, rs = np.array(res["lc_rand_mean"]) * 100, np.array(res["lc_rand_sd"]) * 100
    own = res["per_subject"]["within"]["27"] * 100
    k = np.arange(1, len(seq) + 1)

    fig, ax = plt.subplots(figsize=(W_LC, H))
    style(ax)
    ax.fill_between(k, rm - rs, rm + rs, color=INK2, alpha=0.14, lw=0, zorder=2)
    ax.plot(k, rm, color=INK2, lw=0.9, zorder=2.5, label="10 random orders (mean ± SD)")
    ax.plot(k, seq, color=C_CROSS, lw=1.2, zorder=3, solid_joinstyle="round", label="Subjects 1 to k")
    ax.plot(k, zs, color=C_Z, lw=1.2, zorder=3, solid_joinstyle="round", label="Subjects 1 to k, z-scored")
    for y, c in ((seq[-1], C_CROSS), (zs[-1], C_Z)):
        ax.scatter(k[-1], y, s=9, color=c, edgecolor="white", linewidth=0.5, zorder=4, clip_on=False)
    reference(ax, own, f"subject 27's own data: {own:.0f} %", x=0.01, ha="left")
    reference(ax, CHANCE, "chance", va="top")
    ax.set_xticks([1, 5, 10, 15, 20, 26])
    ax.set_xlim(0.3, 26.7)
    ax.set_xlabel("Number of training subjects")
    ax.set_ylabel("Window accuracy (%)")
    handles, labels = ax.get_legend_handles_labels()
    order = [1, 2, 0]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="center left", bbox_to_anchor=(0.0, 0.60),
              handlelength=1.3, handletextpad=0.4, labelspacing=0.25, borderaxespad=0, borderpad=0, labelcolor=INK)
    fig.subplots_adjust(left=0.185, right=0.97, bottom=0.235, top=0.955)
    save(fig, out, "P2_learning_curve")


def save(fig, out, name):
    fig.savefig(f"{out}/{name}.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", default="results_part2.json")
    parser.add_argument("--out", default="figures")
    args = parser.parse_args()
    with open(args.results) as f:
        results = json.load(f)
    loso(results, args.out)
    learning_curve(results, args.out)
