"""Scientific figures generated from the original signals and saved experimental outputs."""
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
from decoder import FS, OUT, FIG, IDS, JOINTS, MOVES

NAVY, ORANGE, GREEN, PURPLE, SKY = "#153E62", "#C34C12", "#007B72", "#785293", "#E3F1F3"
INK, GREY = "#182F43", "#526778"
PALETTE = [PURPLE, "#B95414", NAVY, GREEN, "#9A385E"]
LABELS = [f"{j}  {s}" for j, s in zip(IDS, JOINTS)]
STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
         "font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
         "axes.edgecolor": "#ABC0C9", "axes.linewidth": .7, "axes.labelcolor": INK,
         "xtick.color": GREY, "ytick.color": GREY, "text.color": INK,
         "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK,
         "axes.titlesize": 11, "legend.frameon": False, "legend.fontsize": 9.5,
         "grid.color": "#DCE5E9", "grid.linewidth": .55, "axes.axisbelow": True,
         "xtick.major.size": 3, "ytick.major.size": 3, "savefig.facecolor": "white"}


def read(name):
    return pd.read_csv(OUT / f"{name}.csv")


def export(fig, name):
    path = FIG / (name + ".png")
    fig.savefig(path, dpi=320, bbox_inches="tight", pad_inches=.10)
    fig.savefig(FIG / (name + ".pdf"), bbox_inches="tight", pad_inches=.10)
    plt.close(fig)
    return path


def recording(x, y, trials):
    fig = plt.figure(figsize=(10.4, 6.1), layout="constrained")
    g = fig.add_gridspec(3, 2, width_ratios=(1.65, 1), height_ratios=(1, 1, 1.45))
    t = trials.query("move==7 and rep==1").iloc[0]
    time = (np.arange(t.start, t.stop)-t.on)/FS
    for i, ch in enumerate([1, 8, None]):
        ax = fig.add_subplot(g[i, 0])
        ax.axvspan(0, (t.off-t.on)/FS, color=SKY)
        if ch is not None:
            ax.plot(time, 1e3*x[t.start:t.stop, ch], color=NAVY, lw=.36)
            ax.set_ylabel(f"EMG {ch+1}\n" + r"($\times 10^{-3}$)")
            ax.tick_params(labelbottom=False)
            if not i:
                ax.set_title("A   Cylindrical grip  ·  training repetition 1")
                ax.text(.02, .87, "Shaded = active", transform=ax.transAxes,
                        color=GREY, va="top", fontsize=9)
        else:
            for j in range(5):
                ax.plot(time, y[t.start:t.stop, j], color=PALETTE[j], label=LABELS[j], lw=1.45)
            ax.legend(loc="upper center", bbox_to_anchor=(.5, -.32), ncol=3, columnspacing=1,
                      handlelength=1.4, fontsize=9)
            ax.set(xlabel="Time from refined onset (s)", ylabel="Glove units")
        ax.grid(axis="y")
        ax.set_xlim(time[0], time[-1])
    ax = fig.add_subplot(g[:2, 1])
    p = read("psd").set_index("Hz")
    f = p.index.to_numpy()
    a, mid, b = np.percentile(p.values, [25, 50, 75], axis=1)
    ax.fill_between(f, a, b, color="#C5DBE3", label="Channel IQR")
    ax.plot(f, mid, lw=1, color=NAVY, label="Channel median")
    ax.set(yscale="log", xlabel="Frequency (Hz)", ylabel="PSD (EMG units²/Hz)", xlim=(0, 500))
    ax.set_title("B   Training spectra")
    ax.grid(axis="y")
    ax.legend(loc="upper right")
    ax = fig.add_subplot(g[2, 1])
    z = trials.split.map({"train":0, "validation":1, "test":2}).values.reshape(9, 10)
    colors = [NAVY, GREEN, ORANGE]
    ax.imshow(z, cmap=ListedColormap(colors), aspect="auto", interpolation="nearest")
    ax.set_xticks(range(10), range(1, 11))
    ax.set_yticks(range(9), range(1, 10))
    ax.set_xticks(np.arange(.5, 9), minor=True)
    ax.set_yticks(np.arange(.5, 8), minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.tick_params(which="both", length=0, labelsize=9)
    ax.set(xlabel="Repetition", ylabel="Movement")
    ax.set_title("C   Complete trial assignments")
    ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, ["Train", "Validation", "Test"])],
              loc="upper center", bbox_to_anchor=(.5, -.32), ncol=3, handlelength=1.2)
    return export(fig, "01_recording")


def selection():
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.35), layout="constrained",
                            gridspec_kw=dict(width_ratios=[1, .87, 1.32]))
    w, z, model = read("windows"), read("features"), read("tuning")
    ax = axs[0]
    for s, c, marker in [(40, NAVY, "o"), (80, ORANGE, "D")]:
        a = w[w.step == s].sort_values("width")
        ax.plot(a.width, a.macro_R2, color=c, marker=marker, ms=6, label=f"{s} ms step")
    ax.set(xticks=sorted(w.width.unique()), xlabel="Window width (ms)", ylabel="Mean validation R²",
           ylim=(.68, .77))
    ax.legend(loc="lower right")
    ax.set_title("A   Shared endpoints")
    ax = axs[1]
    s = z.set_index("kind").loc[["mav", "four", "history"]]
    for i, (v, color) in enumerate(zip(s.macro_R2, [GREY, NAVY, GREEN])):
        ax.scatter(i, v, color=color, s=48)
        ax.text(i, v+.006, f"{v:.3f}", ha="center", color=color)
    ax.set(xticks=[0, 1, 2], xticklabels=["MAV", "Four", "Four +\nhistory"],
           xlabel="Features per channel", xlim=(-.5, 2.5), ylim=(.68, .79))
    ax.set_title("B   Matched windows")
    ax = axs[2]
    for (lr, n, size, reg), c, marker in zip(
            model.groupby(["learning_rate","max_leaf_nodes","min_samples_leaf","l2_regularization"],
                          sort=False).groups.keys(), [NAVY, PURPLE, GREEN, ORANGE], ["o", "^", "s", "D"]):
        curve = model[(model.learning_rate == lr) & (model.max_leaf_nodes == n)]
        ax.plot(curve.max_iter, curve.macro_R2, lw=1.4, color=c, marker=marker, ms=4,
                label=f"{lr:g}  /  {n}  /  {size}  /  {reg:g}")
    ax.set(xlabel="Boosting rounds", xticks=[40, 80, 160, 240, 320, 480], ylim=(.62, .805))
    ax.legend(loc="lower right", fontsize=8.5, title="Rate / leaves / min n / L2", title_fontsize=8.5)
    ax.set_title("C   Tree settings before smoothing")
    for a in axs:
        a.grid(axis="y")
    return export(fig, "02_validation")


def correlation():
    full = pd.read_csv(OUT/"correlations_selected.csv", index_col=0)
    groups = [s.split("_")[0] for s in full.columns[::16]]
    compact = read("pairs_selected").query("channels == 'matched'").pivot(
        index="x", columns="y", values="median").loc[groups, groups]
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.1), layout="constrained")
    for i, (ax, table) in enumerate(zip(axs, [full, compact])):
        pos = np.arange(len(groups))
        # Each cell remains a vector rectangle in the PDF.
        size = len(table)
        im = ax.pcolormesh(table.values, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set(xlim=(0, size), ylim=(size, 0), aspect="equal")
        ticks = (pos + .5)*size/len(groups)
        ax.set_xticks(ticks, groups, rotation=35, ha="right")
        ax.set_yticks(ticks, groups)
        ax.tick_params(length=0, labelsize=9.5)
        for k in np.arange(1, len(groups))*size/len(groups):
            ax.axvline(k, color="white", lw=.8)
            ax.axhline(k, color="white", lw=.8)
        if i:
            for j, row in enumerate(table.values):
                for k, v in enumerate(row):
                    ax.text(k+.5, j+.5, f"{v:.3f}" if j != k else "1", ha="center", va="center",
                            color="white" if abs(v) > .55 else INK, fontsize=10)
    axs[0].set_title(f"A   All {len(full)} predictors  ·  channels 1–16 per block")
    axs[1].set_title("B   Same electrode  ·  median across channels")
    fig.colorbar(im, ax=axs, label="Training Pearson r", shrink=.83, pad=.025)
    return export(fig, "03_correlation")


def tracking(trials):
    df = read("test_predictions")
    fig, axes = plt.subplots(5, 3, figsize=(10.6, 6.6), sharey="row", sharex="col")
    fig.subplots_adjust(left=.124, right=.986, top=.884, bottom=.096, wspace=.068, hspace=.13)
    for col, move in enumerate([3, 5, 7]):
        case = df[(df.move == move) & (df.rep == 9)]
        t = trials[(trials.move == move) & (trials.rep == 9)].iloc[0]
        sec = (case["sample"] - t.on)/FS
        for j, k in enumerate(IDS):
            ax = axes[j, col]
            ax.axvspan(0, (t.off-t.on)/FS, color=SKY)
            ax.grid(axis="y")
            ax.plot(sec, case[f"y{k}"], color=NAVY, lw=1.75)
            ax.plot(sec, case[f"p{k}"], color=ORANGE, lw=1.45, ls="--")
            ax.set_xlim((t.start-t.on)/FS, (t.stop-t.on)/FS)
            if col == 0:
                ax.set_ylabel(f"{k}  {JOINTS[j].split()[0]}", rotation=0, ha="right",
                              va="center", labelpad=6, fontsize=10, color=INK)
            if j == 0:
                ax.set_title(f"{'ABC'[col]}   {MOVES[move-1]}  ·  M{move}")
            ax.tick_params(labelsize=9, axis="both", length=2)
    fig.legend(handles=[Line2D([], [], color=NAVY, lw=2, label="Measured"),
                        Line2D([], [], color=ORANGE, ls="--", lw=1.7, label="Predicted"),
                        Patch(color=SKY, label="Refined movement")],
               loc="upper right", bbox_to_anchor=(.991, 1.01), ncol=3)
    fig.text(.015, .974, "Test repetition 9   /   calibrated glove units", color=GREY, va="center")
    fig.supxlabel("Time from refined onset (s)", y=.016, fontsize=10)
    return export(fig, "04_tracking")


def errors():
    s = read("metrics").query("split=='test' and period=='all' and model=='boost' and angle!='macro'")
    d = read("diagnostics")
    moves = read("movement_errors")
    fig = plt.figure(figsize=(10.5, 5.2), layout="constrained")
    g = fig.add_gridspec(2, 2, width_ratios=(1, 1.35))
    a, b, h = fig.add_subplot(g[0, 0]), fig.add_subplot(g[1, 0]), fig.add_subplot(g[:, 1])
    ix = np.arange(5)
    a.barh(ix, s.R2, height=.55, color=NAVY)
    for i, r in enumerate(s.R2):
        a.text(r-.022, i, f"{r:.3f}", ha="right", va="center", color="white", fontsize=9)
    a.set(xlim=(0, 1), xlabel="Test R²")
    a.set_title("A   Full test trajectories")
    b.hlines(ix, d.slow_MAE, d.rapid_MAE, color="#A2B7C6", lw=2)
    b.scatter(d.slow_MAE, ix, color=GREEN, label="Unchanged", zorder=3)
    b.scatter(d.rapid_MAE, ix, color=ORANGE, marker="D", label="Rapid", zorder=3)
    b.set(xlim=(0, d.rapid_MAE.max()*1.16), xlabel="MAE (glove units)")
    b.legend(loc="upper left", bbox_to_anchor=(0, -.23), ncol=2, handletextpad=.3)
    b.set_title(f"B   Change over {d.change_ms.iloc[0]} ms")
    for ax in [a, b]:
        ax.set_yticks(ix, LABELS)
        ax.invert_yaxis()
        ax.grid(axis="x")
    matrix = moves[[str(k) for k in IDS]].values
    im = h.pcolormesh(matrix, cmap="YlGnBu", vmin=0, vmax=50, edgecolors="white", linewidth=.8)
    h.invert_yaxis()
    h.set_title("C   Active RMSE by movement")
    h.set_xticks(ix+.5, [str(i) for i in IDS])
    h.set_xlabel("Glove sensor")
    h.set_yticks(np.arange(9)+.5, [f"{i+1}  {s}" for i, s in enumerate(MOVES)])
    h.tick_params(length=0)
    for j, row in enumerate(matrix):
        for k, v in enumerate(row):
            h.text(k+.5, j+.5, f"{v:.1f}", ha="center", va="center",
                   color="white" if v > 26 else INK, fontsize=10)
    fig.colorbar(im, ax=h, label="RMSE (glove units)", shrink=.86)
    return export(fig, "05_stability")


def render(x, y, trials, config):
    assert len(config["features"]) == len(read("train_scaler"))
    with mpl.rc_context(STYLE):
        return [recording(x, y, trials), selection(), correlation(), tracking(trials), errors()]
