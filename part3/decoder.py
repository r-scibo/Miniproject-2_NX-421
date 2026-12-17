"""NX-421 Part 3. DB8 A1 only. All coordinates are zero-based, stops exclusive."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "2" if key == "OMP_NUM_THREADS" else "1"

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import welch, lfilter
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from threadpoolctl import threadpool_limits

BASE = Path(__file__).resolve().parent
DATA = BASE.parent / "Data" / "DB8" / "S1_E1_A1.mat"
OUT = BASE / "results"
FIG = BASE / "figures"
FS = 2000  # nominal synchronized rate, checked in inspect_training()
IDS = [3, 6, 8, 11, 14]
COLS = [j - 1 for j in IDS]
JOINTS = ["Thumb IP", "Index PIP", "Middle PIP", "Ring PIP", "Little PIP"]
MOVES = ["Thumb flexion", "Thumb abduction", "Index flexion", "Middle flexion",
         "Ring + little", "Index pointer", "Cylindrical", "Lateral", "Tripod"]
SPLITS = ["train", "validation", "test"]
FAMILIES = ["MAV", "RMS", "WL", "SSC"]
SEED = 421
INITIAL = dict(learning_rate=.1, max_leaf_nodes=15, min_samples_leaf=20,
               l2_regularization=0., max_iter=80)
FROZEN = None  # set by freeze(); test trials cannot be windowed before that


def active_runs(m, r):
    """(start, stop) of the 90 nonzero motion runs; repetitions only inside them."""
    edges = np.r_[0, np.flatnonzero(np.diff(m)) + 1, len(m)]
    active = [(a, b) for a, b in zip(edges, edges[1:]) if m[a] > 0]
    assert len(active) == 90 and all(m[a] == i // 10 + 1 and np.all(r[a:b] == i % 10 + 1)
                                     for i, (a, b) in enumerate(active))
    return np.array(active).T


def read_data(path=DATA):
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    keys = ["emg", "glove", "stimulus", "repetition", "restimulus", "rerepetition"]
    d = loadmat(path, variable_names=keys, squeeze_me=True)
    x, glove, cue, rep, motion, rerep = (d[k] for k in keys)
    n = len(x)
    y = glove[:, COLS]
    c, e = active_runs(cue, rep)
    a, b = active_runs(motion, rerep)
    # Bisect only gaps that BOTH label systems call rest. Preserve both active runs.
    left, right = np.minimum(c, a), np.maximum(e, b)
    assert (left[1:] > right[:-1]).all()
    cut = np.r_[0, (right[:-1] + left[1:]) // 2, n]
    tr = pd.DataFrame(dict(trial=np.arange(90), move=motion[a], rep=rerep[a],
                           start=cut[:-1], stop=cut[1:], on=a, off=b))
    tr["split"] = np.select([tr.rep <= 6, tr.rep <= 8], SPLITS[:2], default="test")
    tr["samples"] = tr.stop - tr.start
    tr["active_samples"] = b - a
    assert (tr.on - tr.start).min() >= 1600  # all warm-ups fit before refined onset
    return x, y, motion, tr


def inspect_training(x, y, tr):
    """Spectra, time base, offsets and glove excursions on training trials only."""
    train = tr.query("split == 'train'")
    psds, ranges = [], []
    for t in train.itertuples():
        f, power = welch(x[t.start:t.stop].astype(float), fs=FS, nperseg=4000, noverlap=2000, axis=0)
        psds.append(power)
        ranges.append(np.ptp(y[t.on:t.off], axis=0))
    ranges = pd.DataFrame(ranges, columns=IDS).groupby(train.move.to_numpy()).median()
    ranges.index.name = "movement"
    P = np.mean(psds, axis=0)
    pd.DataFrame(P, columns=range(1, 17), index=f).to_csv(OUT / "psd.csv", index_label="Hz")
    # Work in cycles/sample. Check a 50 Hz comb AND a separate rate-conversion signature.
    z = x[:train.iloc[5].stop].astype(float)
    freq, pp = welch(z, fs=1., nperseg=20000, axis=0)
    troughs, ratios = [], []
    for h in range(1, 9):
        i = h*500 - 40 + np.argmin(np.median(pp[h*500-40:h*500+41], axis=1))
        troughs.append(freq[i])
        ratios.append(np.median(pp[i] / pp[i+40:i+90].mean(axis=0)))
    f2, p2 = welch(np.abs(np.diff(z, n=2, axis=0)).mean(1), fs=1., nperseg=20000)
    peak = f2[f2 > .35][np.argmax(p2[f2 > .35])]
    rates = 50*np.arange(1, 9)/troughs
    assert np.allclose(rates, FS, atol=1) and np.max(ratios) < .1 and abs(1111/(1-peak) - FS) < 3
    u = np.concatenate([x[t.start:t.stop] for t in train.itertuples()])
    s = pd.DataFrame(dict(mean=u.mean(0, dtype=float), sd=u.std(0, dtype=float),
                          below10=P[f < 10].sum(0)/P.sum(0), below20=P[f < 20].sum(0)/P.sum(0),
                          above400=P[f > 400].sum(0)/P.sum(0)))
    check = dict(notches_cycles_per_sample=troughs, implied_Hz=rates,
                 notch_power_ratios=ratios, curvature_peak_cycles_per_sample=peak,
                 implied_Hz_if_resampling=1111/(1-peak), max_offset_over_sd=(s["mean"].abs()/s.sd).max(),
                 med_below10=s.below10.median(), med_below20=s.below20.median(),
                 med_above400=s.above400.median(), extra_filter="none")
    return check, ranges


def features(windows):
    """(windows, channels, samples) -> family-major MAV, RMS, WL, SSC matrix."""
    d = np.diff(windows, axis=-1)
    return np.column_stack([np.abs(windows).mean(-1), np.sqrt(np.mean(windows**2, axis=-1)),
                            np.abs(d).sum(-1), ((d[..., :-1]*d[..., 1:]) < 0).sum(-1)])


def extract(x, y, motion, trials, width, step, kind="four"):
    """Grid at multiples of step from each trial start. Every target is the last sample."""
    assert FROZEN is not None or (trials.split != "test").all(), "test data before freezing"
    W, S = width*FS//1000, step*FS//1000
    history = 400*FS//1000 if kind == "history" else 0
    rows, labels, meta = [], [], []
    for t in trials.itertuples():
        first = ((W + history + S - 1)//S)*S
        ends = np.arange(first, t.samples + 1, S) - 1
        z = x[t.start:t.stop].astype(np.float64)
        win = np.lib.stride_tricks.sliding_window_view(z, W, axis=0)
        starts = ends - W + 1
        batch = win[starts[0]::S]
        values = features(batch) if kind != "mav" else np.abs(batch).mean(-1)
        if history:  # MAV of the windows ending 200 and 400 ms earlier
            values = np.column_stack([values] + [np.abs(win[starts[0]-lag::S][:len(ends)]).mean(-1)
                                                 for lag in (history//2, history)])
        rows.append(values)
        ts = t.start + ends
        labels.append(y[ts])
        meta.append(pd.DataFrame(dict(trial=t.trial, move=t.move, rep=t.rep, split=t.split,
                                      sample=ts, first=ts-W+1-history, active=motion[ts] > 0)))
    return np.vstack(rows), np.vstack(labels).astype(float), pd.concat(meta, ignore_index=True)


def names(kind):
    groups = FAMILIES[:1] if kind == "mav" else FAMILIES + ["MAV−200", "MAV−400"]*(kind == "history")
    return [f"{g}_{k:02}" for g in groups for k in range(1, 17)]


def standardize(X, U):
    """Scaler fitted on the fitting windows X only, then applied to U."""
    scale = StandardScaler().fit(X)
    assert scale.n_samples_seen_ == len(X)
    return scale.transform(X), scale.transform(U)


def correlations(Z, kind):
    cols = names(kind)
    C = pd.DataFrame(Z, columns=cols).corr()
    C.to_csv(OUT / "correlations_selected.csv")
    groups = [s.split("_")[0] for s in cols[::16]]
    pairs = []
    for i, g in enumerate(groups):
        for j, h in enumerate(groups):
            block = C.values[i*16:i*16+16, j*16:j*16+16]
            for pairing, vals in [("matched", block.diagonal()),
                                  ("different", block[~np.eye(16, dtype=bool)])]:
                pairs.append([g, h, pairing, *np.percentile(vals, [0, 50, 100])])
    pd.DataFrame(pairs, columns=["x", "y", "channels", "min", "median", "max"]).to_csv(
        OUT / "pairs_selected.csv", index=False)


def fit_predict(Z, Y, U, params, stages=None):
    """Independent scalar regressors. Staged predictions reuse each ensemble prefix."""
    rounds = stages or [params["max_iter"]]
    out = {k: np.empty((len(U), len(IDS))) for k in rounds}
    with threadpool_limits(2):
        for j in range(len(IDS)):
            model = HistGradientBoostingRegressor(**params, loss="squared_error",
                                                  early_stopping=False, random_state=SEED)
            model.fit(Z, Y[:, j])
            if stages:
                for k, pred in enumerate(model.staged_predict(U), 1):
                    if k in rounds:
                        out[k][:, j] = pred
            else:
                out[rounds[0]][:, j] = model.predict(U)
    return out


def smooth(pred, meta, alpha):
    """One-sided exponential smoothing, restarted at every trial's first prediction."""
    if alpha == 1:
        return pred
    result = np.empty_like(pred)
    for ix in meta.groupby("trial").indices.values():
        result[ix], _ = lfilter([alpha], [1., alpha-1], pred[ix], axis=0, zi=(1-alpha)*pred[ix[:1]])
    return result


def score(y, pred):
    r = r2_score(y, pred, multioutput="raw_values", force_finite=False)
    return {"macro_R2": r.mean(), "macro_RMSE": np.sqrt(((y-pred)**2).mean(0)).mean(),
            "macro_MAE": np.abs(y-pred).mean(), **dict(zip([f"R2_{i}" for i in IDS], r))}


def screen(x, y, m, tr, width, step, kind, fit_rows, val_rows):
    """Initial booster on selected training windows, scored on selected validation endpoints."""
    X, Y, train = extract(x, y, m, tr[tr.split == "train"], width, step, kind)
    U, V, val = extract(x, y, m, tr[tr.split == "validation"], width, step, kind)
    keep = fit_rows(train["sample"].values + 1 - tr.start.values[train.trial])
    common = val_rows(val["sample"].values + 1 - tr.start.values[val.trial])
    Z, Uc = standardize(X[keep], U[common])
    pred = fit_predict(Z, Y[keep], Uc, INITIAL)[80]
    rec = dict(n_train=keep.sum(), n_common=common.sum(), **score(V[common], pred))
    return rec, X.shape[1], val["sample"].values[common]


def compare_windows(x, y, m, tr):
    """Window candidates share the same validation target rows, including across steps."""
    records, reference = [], None
    for width, step in [(200, 40), (128, 40), (300, 40), (400, 40), (None, 80)]:
        if width is None:
            width = max(records, key=lambda row: row["macro_R2"])["width"]
        rec, _, times = screen(x, y, m, tr, width, step, "four", lambda r: r > 0,
                               lambda r: (r >= 800) & (r % 160 == 0))
        reference = times if reference is None else reference
        assert np.array_equal(reference, times)
        records.append(dict(width=width, step=step, **rec))
        print(f"{width:3}/{step} ms  common validation R² = {rec['macro_R2']:.5f}", flush=True)
    pd.DataFrame(records).to_csv(OUT / "windows.csv", index=False)
    best = max(records, key=lambda row: row["macro_R2"])
    return best["width"], best["step"]


def select_features(x, y, m, tr, width, step):
    """Compare on common times after the longest history has filled."""
    rows = []
    for kind in ["four", "mav", "history"]:
        def filled(r):
            return r >= (width+400)*FS//1000
        rec, n, _ = screen(x, y, m, tr, width, step, kind, filled, filled)
        rows.append(dict(kind=kind, n_features=n, **rec))
        print(kind, rows[-1]["macro_R2"], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "features.csv", index=False)
    return max(rows, key=lambda row: row["macro_R2"])["kind"]


def choose_model(x, y, m, tr, width, step, kind):
    """Tree settings, rounds and smoothing chosen on validation repetitions 7-8."""
    X, Y, _ = extract(x, y, m, tr[tr.split == "train"], width, step, kind)
    U, V, val = extract(x, y, m, tr[tr.split == "validation"], width, step, kind)
    Z, Us = standardize(X, U)
    correlations(Z, kind)
    rows, best = [], None
    for lr, leaves, size, reg in [(.1, 15, 20, 0.), (.08, 7, 40, 1.),
                                  (.08, 15, 30, 5.), (.06, 31, 20, 2.)]:
        params = dict(learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=size,
                      l2_regularization=reg, max_iter=240)
        for k, pred in fit_predict(Z, Y, Us, params, [40, 80, 160, 240]).items():
            rows.append({**dict(params, max_iter=k), **score(V, pred)})
            if best is None or rows[-1]["macro_R2"] > best[0]:
                best = rows[-1]["macro_R2"], dict(params, max_iter=k), pred
        print(f"{leaves} leaves, rate {lr:g}, best so far {best[0]:.5f}", flush=True)
    if best[1]["max_iter"] == 240:
        # One bounded refinement at the upper edge of the initial grid.
        params = dict(best[1], max_iter=480)
        outputs = fit_predict(Z, Y, Us, params, [240, 320, 480])
        for k in (320, 480):
            rows.append({**dict(params, max_iter=k), **score(V, outputs[k])})
            if rows[-1]["macro_R2"] > best[0]:
                best = rows[-1]["macro_R2"], dict(params, max_iter=k), outputs[k]
    pd.DataFrame(rows).to_csv(OUT / "tuning.csv", index=False)
    _, params, raw = best
    candidates = {a: smooth(raw, val, a) for a in [1., .65, .4, .25]}
    sm = pd.DataFrame([dict(alpha=a, **score(V, pred)) for a, pred in candidates.items()])
    sm.to_csv(OUT / "smoothing.csv", index=False)
    alpha = float(sm.loc[sm.macro_R2.idxmax(), "alpha"])
    save_predictions("validation", val, V, candidates[alpha], Y.mean(0))
    return dict(width=width, step=step, kind=kind, params=params, alpha=alpha)


def freeze(config):
    """Fix the selected settings (JSON copy) and only then allow test windows."""
    global FROZEN
    FROZEN = json.loads(json.dumps(config))
    return FROZEN


def save_predictions(split, meta, y, pred, baseline):
    frame = meta.copy()
    for j, k in enumerate(IDS):
        frame[f"y{k}"], frame[f"p{k}"], frame[f"base{k}"] = y[:, j], pred[:, j], baseline[j]
    frame.to_csv(OUT / f"{split}_predictions.csv", index=False)


def evaluate(x, y, m, tr, c):
    """Refit scaler and models on repetitions 1-8 with frozen settings; test once on 9-10."""
    assert c == FROZEN
    args = c["width"], c["step"], c["kind"]
    X, Y, development = extract(x, y, m, tr[tr.split != "test"], *args)
    U, V, test = extract(x, y, m, tr[tr.split == "test"], *args)
    windows = pd.concat([development, test], ignore_index=True)
    part = tr.groupby("split").agg(samples=("samples", "sum"), trials=("trial", "size"),
                                   movements=("move", "nunique"), active_samples=("active_samples", "sum"))
    part["seconds"] = part.samples / FS
    part["windows"] = windows.groupby("split").size()
    part["active_windows"] = windows.groupby("split").active.sum()
    part["rest_windows"] = part.windows - part.active_windows
    part.loc[SPLITS].to_csv(OUT / "partitions.csv")
    # Train, validation and test windows (lagged MAVs included) share no input samples.
    covered = np.zeros(len(x), dtype=bool)
    for group in SPLITS:
        a = windows[windows.split == group]
        edges = np.zeros(len(x)+1, dtype=np.int32)
        np.add.at(edges, a["first"].values, 1)
        np.add.at(edges, a["sample"].values+1, -1)
        now = edges.cumsum(dtype=np.int32)[:-1] > 0
        assert not np.any(covered & now)
        covered |= now
    Z, Us = standardize(X, U)
    pd.DataFrame(Y, columns=IDS).corr().to_csv(OUT / "refit_target_correlation.csv")
    pred = fit_predict(Z, Y, Us, c["params"])[c["params"]["max_iter"]]
    save_predictions("test", test, V, smooth(pred, test, c["alpha"]), Y.mean(0))
    # Descriptive: range of each joint over the active endpoints of every trial.
    S, support = c["step"]*FS//1000, (c["width"] + (400 if c["kind"] == "history" else 0))*FS//1000
    profiles = []
    for t in tr.itertuples():
        ends = np.arange(t.start + (support+S-1)//S*S - 1, t.stop, S)
        ya = y[ends[m[ends] > 0]].astype(float)
        profiles += [[t.move, t.rep, k, len(ya), ya[:, j].mean(), np.ptp(ya[:, j])]
                     for j, k in enumerate(IDS)]
    pd.DataFrame(profiles, columns=["move", "rep", "angle", "n", "mean", "range"]).to_csv(
        OUT / "active_profiles.csv", index=False)


def summarize(c):
    rows = []
    for split in ["validation", "test"]:
        data = pd.read_csv(OUT / f"{split}_predictions.csv")
        for period, sub in [("all", data), ("active", data[data.active]), ("rest", data[~data.active])]:
            Y = sub[[f"y{k}" for k in IDS]].values
            for model, prefix in [("mean", "base"), ("boost", "p")]:
                P = sub[[f"{prefix}{k}" for k in IDS]].values
                rmse = np.sqrt(mean_squared_error(Y, P, multioutput="raw_values"))
                mae = mean_absolute_error(Y, P, multioutput="raw_values")
                r2 = r2_score(Y, P, multioutput="raw_values", force_finite=False)
                sd = Y.std(0)
                values = np.column_stack((rmse, mae, r2, sd, rmse/sd, (P-Y).mean(0)))
                for angle, v in zip(IDS + ["macro"], np.vstack((values, values.mean(0)))):
                    rows.append([split, period, model, angle, len(sub), *v])
    table = pd.DataFrame(rows, columns=["split", "period", "model", "angle", "n", "RMSE",
                                         "MAE", "R2", "target_SD", "RMSE_over_SD", "bias"])
    table.to_csv(OUT / "metrics.csv", index=False)
    return table


def diagnose(c):
    df = pd.read_csv(OUT / "test_predictions.csv")
    active = df[df.active]
    movement, by_trial, detail = [], [], []
    for (move, rep), u in active.groupby(["move", "rep"]):
        for k in IDS:
            y, p = u[f"y{k}"].values, u[f"p{k}"].values
            by_trial.append([move, rep, k, len(y), np.sqrt(np.mean((p-y)**2)), np.abs(p-y).mean(),
                             y.std(), np.ptp(y), np.ptp(p), (p-y).mean()])
    for move, u in active.groupby("move"):
        rmse = [np.sqrt(np.mean((u[f"y{k}"]-u[f"p{k}"])**2)) for k in IDS]
        movement.append([move, MOVES[move-1], len(u), *rmse, np.mean(rmse)])
    pd.DataFrame(by_trial, columns=["move", "rep", "angle", "n", "RMSE", "MAE", "target_SD",
                                   "target_range", "prediction_range", "bias"]).to_csv(
        OUT / "active_trials.csv", index=False)
    pd.DataFrame(movement, columns=["move", "name", "n", *IDS, "macro_RMSE"]).to_csv(
        OUT / "movement_errors.csv", index=False)
    # Approximate 200 ms by rounding half up. Threshold ties stay in the indicated tail.
    h = int(np.floor(200/c["step"] + .5))
    radius = 400//c["step"]
    for k in IDS:
        y, p = df[f"y{k}"], df[f"p{k}"]
        err = p-y
        change = df.groupby("trial")[f"y{k}"].diff(h).abs()
        slow, fast = change.quantile([.5, .9])
        quiet, rapid = change <= slow, change >= fast
        # Same interior y timestamps at every shift, pool trial-centred series.
        trajectory = []
        for lag in range(-radius, radius+1):
            pieces = []
            for ix in df.groupby("trial").indices.values():
                inside = ix[radius:-radius]
                target, prediction = y.values[inside], p.values[inside+lag]
                pieces.append(np.column_stack((target-target.mean(), prediction-prediction.mean())))
            trajectory.append(np.corrcoef(np.vstack(pieces).T)[0, 1])
        lo, hi = y.quantile([.1, .9])
        detail.append(dict(angle=k, minimum=y.min(), maximum=y.max(), target_sd=y.std(ddof=0),
                           predicted_sd=p.std(ddof=0), sd_ratio=p.std()/y.std(),
                           bias_low=err[y <= lo].mean(), bias_high=err[y >= hi].mean(),
                           change_ms=h*c["step"], q50=slow, q90=fast, n_slow=quiet.sum(),
                           n_rapid=rapid.sum(), slow_MAE=err[quiet].abs().mean(),
                           rapid_MAE=err[rapid].abs().mean(),
                           slow_active_MAE=err[quiet & df.active].abs().mean(),
                           rapid_active_MAE=err[rapid & df.active].abs().mean(),
                           lag_ms=(np.argmax(trajectory)-radius)*c["step"], r_zero=trajectory[radius],
                           r_peak=max(trajectory)))
    table = pd.DataFrame(detail)
    table.to_csv(OUT / "diagnostics.csv", index=False)
    return table
