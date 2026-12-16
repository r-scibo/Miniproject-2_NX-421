"""NinaPro DB1 exercise 1. All sample indices are zero-based, stops exclusive."""
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, welch

ROOT = Path(__file__).resolve().parent  # outputs in part2/results, part2/cache, part2/figures
OUT = ROOT / "results"
CACHE = ROOT / "cache"
FIG = ROOT / "figures"
S = tuple(range(1, 28))
MATCH = (2, 5, 7)
FS, WIN, STEP = 100, 20, 5
NAMES = ("MAV", "RMS", "STD", "MaxAV", "WL", "nMAV")
COLUMNS = [f"{f}_{k}" for f in NAMES for k in range(1, 11)]
KEYS = ["subject", "trial", "movement", "rep", "start", "stop"]
SOS = butter(1, 1, fs=FS, btype="lowpass", output="sos")
LABELS = ("Index flex.", "Index ext.", "Middle flex.", "Middle ext.", "Ring flex.",
          "Ring ext.", "Little flex.", "Little ext.", "Thumb add.", "Thumb abd.",
          "Thumb flex.", "Thumb ext.")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locate(root, s):
    file = f"S{s}_A1_E1.mat"
    for path in (root / f"s{s}" / file, root / file):
        if path.is_file():
            return path
    raise FileNotFoundError(f"{file} missing under {root}. Set DB1_DIR to the DB1 directory.")


def boundaries(m, r):
    assert m.ndim == 1 and m.shape == r.shape
    assert np.isfinite(m).all() and np.isfinite(r).all()
    assert set(m) == set(range(13)) and set(r) == set(range(11))
    edges = np.r_[0, np.flatnonzero(m[1:] != m[:-1]) + 1, len(m)]
    runs = [(a, b) for a, b in zip(edges, edges[1:]) if m[a]]
    assert len(runs) == 120
    for i, (a, b) in enumerate(runs):
        assert b - a >= WIN and m[a] == i // 10 + 1 and np.all(r[a:b] == i % 10 + 1)
    return np.array(runs).T


def features(signal):
    # Same channel order and population SD as Part 1. Windows never cross a trial.
    w = np.lib.stride_tricks.sliding_window_view(signal, WIN, axis=0)[::STEP]
    level = np.abs(w)
    mav = level.mean(2)
    assert np.all(mav.sum(1) > 0)
    return np.column_stack((mav, np.sqrt((w*w).mean(2)), w.std(2), level.max(2),
                            np.abs(np.diff(w, axis=2)).sum(2), mav / mav.sum(1, keepdims=True)))


def longest_plateau(x):
    cut = np.r_[0, 1 + np.flatnonzero(np.diff(x)), len(x)]
    i = np.argmax(np.diff(cut))
    return int(cut[i+1] - cut[i]), x[cut[i]]


def process(path, s):
    fields = ["subject", "exercise", "emg", "stimulus", "repetition", "restimulus", "rerepetition"]
    d = loadmat(path, variable_names=fields, squeeze_me=True)
    assert d["subject"] == s and d["exercise"] == 1
    x = d["emg"]
    assert x.shape == (len(d["restimulus"]), 10) and len(d["stimulus"]) == len(x)
    assert np.isfinite(x).all() and x.min() >= 0
    a, b = boundaries(d["restimulus"], d["rerepetition"])
    c, e = boundaries(d["stimulus"], d["repetition"])
    gap = a[1:] - b[:-1]
    assert np.all(gap > 0)
    # Sensitivity analysis for the within-subject comparator. Each independent
    # block contains one complete refined trial plus its half of adjoining rest.
    cuts = np.r_[0, (a[1:] + b[:-1]) // 2, len(x)]
    whole = sosfiltfilt(SOS, x, axis=0)
    amp = np.stack([x[i:j].mean(0) for i, j in zip(a, b)]).reshape(12, 10, 10)
    median = np.median(amp, axis=1, keepdims=True)
    mad = np.median(np.abs(amp - median), axis=1, keepdims=True)
    flags = np.abs(amp - median) > 3.5 * (1.4826 * mad + 1e-12)
    assert amp.min() > 0
    f, p = welch(x, fs=FS, nperseg=1024, axis=0)
    chans, trials, rows, primary, isolated = [], [], [], [], []
    for j, col in enumerate(x.T):
        run, level = longest_plateau(col)
        chans.append((s, j+1, len(col), col.min(), col.max(), (col == col.max()).sum(),
                      np.percentile(col, 99), run, level, p[f < 5, j].sum()/p[:, j].sum(),
                      flags[:, :, j].sum()))
    for i, (lo, hi) in enumerate(zip(a, b)):
        m, r = divmod(i, 10)
        block = sosfiltfilt(SOS, x[cuts[i]:cuts[i+1]], axis=0)
        clean = block[lo-cuts[i]:hi-cuts[i]]
        base = whole[lo:hi]
        starts = np.arange(lo, hi - WIN + 1, STEP)
        assert len(starts) and starts[-1] + WIN <= hi < starts[-1] + WIN + STEP
        u = features(base)
        v = features(clean)
        assert u.shape == v.shape == (len(starts), 60)
        primary.append(u)
        isolated.append(v)
        rows.extend((s, i+1, m+1, r+1, t, t+WIN) for t in starts)
        corr = np.corrcoef(np.log(amp[m, r]), np.log(median[m, 0]))[0, 1]
        trials.append((s, i+1, m+1, r+1, lo, hi, c[i], e[i], cuts[i], cuts[i+1],
                       len(u), corr, flags[m, r].sum(), np.max(abs(clean-base))))
    X, Z = np.vstack(primary), np.vstack(isolated)
    assert np.isfinite(X).all() and np.isfinite(Z).all()
    assert np.allclose(X[:, 50:].sum(1), 1)
    return np.array(rows), X, Z, trials, chans


def prepare(data=None):
    root = Path(data or os.getenv("DB1_DIR", ROOT.parent / "Data" / "DB1")).expanduser()
    for directory in (OUT, CACHE, FIG):
        directory.mkdir(exist_ok=True, parents=True)
    paths = [locate(root, s) for s in S]
    hashes = [sha(file) for file in paths]
    assert len(set(hashes)) == 27
    meta, features_all, blocks, trials, channels = [], [], [], [], []
    for subject, file in zip(S, paths):
        ids, x, z, t, ch = process(file, subject)
        meta.append(ids)
        features_all.append(x)
        blocks.append(z)
        trials.extend(t)
        channels.extend(ch)
    md = pd.DataFrame(np.vstack(meta), columns=KEYS)
    md.insert(0, "window", np.arange(len(md)))
    assert md.groupby(["subject", "movement", "rep"]).ngroups == 3240
    md.to_csv(OUT / "windows.csv", index=False)
    pd.DataFrame(trials, columns=KEYS[:4] + ["on", "off", "cue_on", "cue_off", "left", "right",
                 "windows", "log_pattern_r", "flags", "max_filter_delta"]).to_csv(OUT / "trials.csv", index=False)
    pd.DataFrame(channels, columns=["subject", "channel", "samples", "min", "max", "at_max",
                 "p99", "longest_constant", "constant_value", "fraction_below5", "flags"]
                 ).to_csv(OUT / "channels.csv", index=False)
    pd.DataFrame(dict(subject=S, exercise=1, file=[p.name for p in paths], sha256=hashes)
                 ).to_csv(OUT / "inputs.csv", index=False)
    for name, arrays in (("primary", features_all), ("isolated", blocks)):
        np.save(CACHE / name, np.vstack(arrays))
    return md


if __name__ == "__main__":
    print(prepare().groupby("subject").size())
