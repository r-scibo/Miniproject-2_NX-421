"""Export the two compact Part 3 report panels from DB8 and saved results."""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.io import loadmat


HERE = Path(__file__).resolve().parent
DB8_FILE = HERE.parent / "Data" / "DB8" / "S1_E1_A1.mat"
SAMPLE_RATE = 2000
SENSOR_IDS = (3, 6, 8, 11, 14)
WIDTH = 180 * 72 / 25.4
NAVY, ORANGE, GREEN, PURPLE, SKY = "#153E62", "#C34C12", "#007B72", "#785293", "#E3F1F3"
INK, GREY, EDGE = "#182F43", "#496476", "#AAC0CB"
SENSOR_COLORS = (PURPLE, "#B95414", NAVY, GREEN, "#9A385E")
STYLE = {
    "font.family": "Arial", "font.size": 8.5, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": "white",
    "axes.edgecolor": EDGE, "axes.linewidth": .58, "axes.axisbelow": True,
    "ytick.color": GREY, "xtick.color": GREY, "text.color": INK,
    "xtick.major.width": .58, "ytick.major.width": .58,
    "xtick.major.size": 2, "ytick.major.size": 2,
    "ytick.major.pad": 1.8, "xtick.major.pad": 2,
    "grid.color": "#CFDDE2", "grid.linewidth": .48, "savefig.facecolor": "white",
    "path.simplify": False,
}


def read_csv(results, name, **kwargs):
    return pd.read_csv(results / name, float_precision="round_trip", **kwargs)


def panel(fig, x, top, width, height):
    page_height = fig.get_figheight() * 72
    return fig.add_axes([x / WIDTH, 1 - (top + height) / page_height,
                         width / WIDTH, height / page_height])


def label(fig, x, y, text, size=8.8, color=INK, bold=False, align="left"):
    return fig.text(x / WIDTH, 1 - y / (fig.get_figheight() * 72), text,
                    fontsize=size, weight="bold" if bold else "normal",
                    color=color, ha=align, va="center")


def legend_line(fig, x, y, width, color, linestyle="-", linewidth=1.35):
    y = 1 - y / (fig.get_figheight() * 72)
    fig.add_artist(Line2D([x / WIDTH, (x + width) / WIDTH], [y, y],
                          transform=fig.transFigure, ls=linestyle, color=color, lw=linewidth))


def save_pdf(fig, path):
    fig.savefig(path, dpi=600, metadata={"Creator": "NX-421", "CreationDate": None})
    plt.close(fig)
    print(path)


def recording(data, trials, results, output):
    trial = trials.query("move == 7 and rep == 1").iloc[0]
    measured = loadmat(data, variable_names=["emg", "glove"])
    rows = slice(trial.start, trial.stop)
    traces = np.column_stack([measured["emg"][rows, [1, 8]] * 1000,
                              measured["glove"][rows, np.array(SENSOR_IDS) - 1]])
    time = (np.arange(trial.start, trial.stop) - trial.on) / SAMPLE_RATE
    assert traces.shape == (len(time), 7) and np.isfinite(traces).all()

    fig = plt.figure(figsize=(WIDTH / 72, 156 / 72))
    label(fig, 0, 5.5, "A   Cylindrical grip", 9.6, NAVY, True)
    for i, (sensor, color) in enumerate(zip(SENSOR_IDS, SENSOR_COLORS)):
        x = 133 + 34 * i
        legend_line(fig, x, 5.5, 11, color)
        label(fig, x + 14, 5.5, str(sensor), 8.7, color, True)
    label(fig, 303, 5.5, "B   Median within-electrode Pearson r", 9.6, NAVY, True)
    for i, (top, height, name) in enumerate(((16, 32, "EMG 2"), (53, 32, "EMG 9"), (90, 43, "Glove"))):
        ax = panel(fig, 54, top, 236, height)
        ax.axvspan(0, (trial.off - trial.on) / SAMPLE_RATE, ec="none", fc=SKY)
        if i < 2:
            ax.plot(time, traces[:, i], color=NAVY, lw=.27, rasterized=True)
            ax.set_ylim(-.66, .66)
            ax.set_yticks([-.5, 0, .5], ["−0.5", "0", "0.5"])
            ax.set_xticks([])
        else:
            for trace, color in zip(traces[:, 2:].T, SENSOR_COLORS):
                ax.plot(time, trace, color=color, lw=1.05)
            ax.set_ylim(-38, 82)
            ax.set_yticks([-25, 0, 50])
            ax.set_xticks(np.arange(-4, 11, 2))
        ax.set_xlim(time[0], time[-1])
        ax.grid(axis="y")
        label(fig, 0, top + height / 2, name, 8.9, INK, True)
    label(fig, 171, 151, "Time from refined onset (s)", 8.5, GREY, align="center")

    pairs = read_csv(results, "pairs_selected.csv").query("channels == 'matched'")
    families = pairs.x.unique()
    median = pairs.pivot(index="x", columns="y", values="median").loc[families, families].to_numpy()
    full = read_csv(results, "correlations_selected.csv", index_col=0).to_numpy()
    for i, j in np.ndindex(6, 6):
        block = full[16 * i:16 * (i + 1), 16 * j:16 * (j + 1)]
        assert abs(median[i, j] - np.median(np.diag(block))) < 1e-12
    ax = panel(fig, 331, 16, WIDTH - 332, 124)
    ax.pcolormesh(median, cmap="RdBu_r", vmin=-1, vmax=1, edgecolors="white", linewidth=.6)
    ax.invert_yaxis()
    for spine in ax.spines.values():
        spine.set_visible(False)
    ticks = ["MAV", "RMS", "WL", "SSC", "L200", "L400"]
    ax.set_xticks(np.arange(6) + .5, ticks)
    ax.set_yticks(np.arange(6) + .5, ticks)
    ax.tick_params(length=0, labelsize=8.65, pad=3)
    for (i, j), value in np.ndenumerate(median):
        formatted = "1" if i == j else f"{value:.3f}".replace("0.", ".").replace("-", "−")
        ax.text(j + .5, i + .5, formatted, ha="center", va="center", color="white", fontsize=8.65)
    save_pdf(fig, output / "Part3_2P_Recording.pdf")


def tracking(trials, results, output):
    height = 182
    fig = plt.figure(figsize=(WIDTH / 72, height / 72))
    predictions = read_csv(results, "test_predictions.csv")
    label(fig, 0, 5, "Test repetition 9    /    glove units", 9.2, NAVY, True)
    legend_line(fig, 177, 5, 15, NAVY)
    label(fig, 196, 5, "Measured", 8.8, NAVY, True)
    legend_line(fig, 255, 5, 15, ORANGE, (0, (4, 2)))
    label(fig, 274, 5, "Predicted", 8.8, ORANGE, True)
    fig.add_artist(Rectangle((389 / WIDTH, 1 - 9.5 / height), 15 / WIDTH, 9 / height,
                             transform=fig.transFigure, fc=SKY, ec=EDGE, lw=.45))
    label(fig, 409, 5, "Refined activity", 8.8, GREY)

    labels = ["3 Thumb", "6 Index", "8 Middle", "11 Ring", "14 Little"]
    limits = [(-15, 78), (-16, 114), (-27, 114), (-32, 142), (-20, 150)]
    examples = [(3, "M3   Index flexion"), (5, "M5   Ring + little"), (7, "M7   Cylindrical grip")]
    for col, (movement, title) in enumerate(examples):
        trial = trials.query("move == @movement and rep == 9").iloc[0]
        points = predictions.query("move == @movement and rep == 9")
        assert not points.empty and points["trial"].eq(trial.trial).all()
        time = (points["sample"] - trial.on) / SAMPLE_RATE
        x = 63 + col * 151
        label(fig, x + 72, 18, title, 9.1, NAVY, True, "center")
        for i, (sensor, name, limit) in enumerate(zip(SENSOR_IDS, labels, limits)):
            top = 25 + 27 * i
            ax = panel(fig, x, top, 144, 24)
            measured, predicted = points[f"y{sensor}"], points[f"p{sensor}"]
            assert measured.between(*limit).all() and predicted.between(*limit).all()
            ax.axvspan(0, (trial.off - trial.on) / SAMPLE_RATE, fc=SKY, ec="none")
            ax.plot(time, measured, color=NAVY, lw=1.15)
            ax.plot(time, predicted, color=ORANGE, lw=1.05, ls=(0, (3.8, 1.8)))
            ax.set_ylim(*limit)
            ax.set_xlim((trial.start - trial.on) / SAMPLE_RATE, (trial.stop - trial.on) / SAMPLE_RATE)
            ax.set_yticks([0, 50] if i == 0 else [0, 100])
            ax.grid(axis="y")
            if col > 0:
                ax.tick_params(labelleft=False, length=0, axis="y")
            else:
                label(fig, 0, top + 12, name, 8.5, INK, True)
            ticks = np.arange(-2, 11, 2)
            ax.set_xticks(ticks[(ticks < time.max()) & (ticks > time.min())] if i == 4 else [])
    label(fig, WIDTH / 2, 177, "Time from refined onset (s)", 8.6, GREY, align="center")
    save_pdf(fig, output / "Part3_2P_Tracking.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DB8_FILE, help="NinaPro DB8 S1_E1_A1.mat")
    parser.add_argument("--results", type=Path, default=HERE / "results", help="Saved Part 3 CSV directory")
    args = parser.parse_args()

    mpl.use("Agg")
    for weight in ("normal", "bold"):
        findfont(FontProperties(family="Arial", weight=weight), fallback_to_default=False)
    trials = read_csv(args.results, "trials.csv")
    # Generated copies live beside the analysis plots. LaTeX uses the approved repository figures.
    output = HERE / "figures"
    output.mkdir(exist_ok=True)
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update(STYLE)
        recording(args.data, trials, args.results, output)
        tracking(trials, args.results, output)


if __name__ == "__main__":
    main()
