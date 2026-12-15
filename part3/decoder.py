"""NX-421 Part 3. DB8 A1 only. All coordinates are zero-based, stops exclusive."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "2" if key == "OMP_NUM_THREADS" else "1"

from pathlib import Path
import hashlib
import json
import platform
import numpy as np
import pandas as pd
import scipy
from scipy.io import loadmat, whosmat
from scipy.signal import welch, lfilter
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from threadpoolctl import threadpool_limits

BASE = Path(__file__).resolve().parent
DATA = BASE.parent / "Data" / "DB8" / "S1_E1_A1.mat"
OUT = BASE / "results"
FIG = BASE / "figures"
FS = 2000  # nominal synchronized rate, tested in inspect_training()
IDS = [3, 6, 8, 11, 14]
COLS = [j - 1 for j in IDS]
JOINTS = ["Thumb IP", "Index PIP", "Middle PIP", "Ring PIP", "Little PIP"]
MOVES = ["Thumb flexion", "Thumb abduction", "Index flexion", "Middle flexion",
         "Ring + little", "Index pointer", "Cylindrical", "Lateral", "Tripod"]
SPLITS = ["train", "validation", "test"]
FAMILIES = ["MAV", "RMS", "WL", "SSC"]
SEED = 421


def save_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False,
                                       default=lambda v: v.tolist()) + "\n", encoding="utf8")


def active_runs(m, r):
    """Use repetition numbers only inside the corresponding nonzero motion."""
    edges = np.r_[0, np.flatnonzero(np.diff(m)) + 1, len(m)]
    active = [(a, b) for a, b in zip(edges, edges[1:]) if m[a] > 0]
    for i, (a, b) in enumerate(active):
        assert m[a] == i // 10 + 1 and np.all(r[a:b] == i % 10 + 1)
    assert len(active) == 90 and set(m) == set(range(10))
    return np.array(active).T


def read_data(path=DATA):
    """Read only the signals, protocol and subject/exercise identifiers."""
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    assert path.name == "S1_E1_A1.mat" and path.stat().st_size == 1000769862
    with path.open("rb") as f:
        header = f.read(116).decode("ascii").strip()
    assert header.startswith("MATLAB 5.0")
    variables = {k: dict(shape=list(shape), dtype=t) for k, shape, t in whosmat(path)}
    keys = ["subject", "exercise", "emg", "glove", "stimulus", "repetition",
            "restimulus", "rerepetition"]
    d = loadmat(path, variable_names=keys, squeeze_me=True)
    assert d["subject"] == d["exercise"] == 1
    x, glove, cue, rep, motion, rerep = (d[k] for k in keys[2:])
    n = len(x)
    assert x.shape == (2292526, 16) and glove.shape == (n, 18)
    assert all(len(v) == n for v in (cue, rep, motion, rerep))
    assert np.isfinite(x).all() and np.isfinite(glove).all()
    assert COLS == [2, 5, 7, 10, 13]
    y = glove[:, COLS]
    for j, col in enumerate((2, 5, 7, 10, 13)):
        np.testing.assert_array_equal(y[:, j], glove[:, col])
    c, e = active_runs(cue, rep)
    a, b = active_runs(motion, rerep)
    assert np.array_equal(cue[c], motion[a]) and np.array_equal(rep[c], rerep[a])
    # Bisect only gaps that BOTH label systems call rest. Preserve both active runs.
    left, right = np.minimum(c, a), np.maximum(e, b)
    assert (left[1:] > right[:-1]).all()
    cut = np.r_[0, (right[:-1] + left[1:]) // 2, n]
    assert (cut[:-1] <= left).all() and (cut[1:] >= right).all()
    tr = pd.DataFrame(dict(trial=np.arange(90), move=motion[a], rep=rerep[a],
                           start=cut[:-1], stop=cut[1:], cue_on=c, cue_off=e, on=a, off=b))
    tr["split"] = np.select([tr.rep <= 6, tr.rep <= 8], SPLITS[:2], default="test")
    tr["samples"] = tr.stop - tr.start
    tr["active_samples"] = b - a
    assert not tr.duplicated(["move", "rep"]).any()
    assert (tr.groupby(["move", "split"]).size().unstack()[SPLITS].values == [6, 2, 2]).all()
    assert tr.samples.sum() == n and tr.active_samples.sum() == np.count_nonzero(motion)
    assert np.array_equal(tr.stop.values[:-1], tr.start.values[1:])
    assert (tr.on - tr.start).min() >= 1600  # all proposed warm-ups fit before refined onset
    tr.to_csv(OUT / "trials.csv", index=False)
    meta = dict(file=path.name, bytes=path.stat().st_size, header=header, variables=variables,
                loaded=keys, subject=1, exercise=1, acquisition=1, n=n, seconds=n/FS,
                nominal_stored_Hz=FS, original_Hz={"EMG": 1111, "CyberGlove": 25},
                rate_basis="Inferred from spectral notch spacing and protocol, no clock field",
                target_columns_1based=IDS, target_indices_0based=COLS, joints=JOINTS,
                movements=["Rest"] + MOVES, units="Stored EMG and calibrated glove units",
                cue_counts=np.bincount(cue), refined_counts=np.bincount(motion),
                med_cue_s=np.median(e-c)/FS, med_active_s=np.median(b-a)/FS,
                med_intercue_s=np.median(c[1:]-e[:-1])/FS,
                med_refined_gap_s=np.median(a[1:]-b[:-1])/FS,
                refined_past_cue=int((b > e).sum()), min_margin_s=float(min(
                    np.min(left-cut[:-1]), np.min(cut[1:]-right))/FS),
                nonzero_rerep_at_rest=int(np.sum((rerep > 0) & (motion == 0))),
                global_cut_movements=[np.unique(z).tolist() for z in np.split(
                    motion, [int(n*.6), int(n*.8)])], nonfinite_signals=0,
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, pandas=pd.__version__)
    save_json("dataset.json", meta)
    return x, y, motion, tr


def inspect_training(x, y, tr):
    """Check signal quality and the time base. No label or EMG from held-out trials here."""
    train = tr.query("split == 'train'")
    psds, ranges, qcs = [], [], []
    for t in train.itertuples():
        z = x[t.start:t.stop].astype(float)
        f, power = welch(z, fs=FS, nperseg=4000, noverlap=2000, axis=0)
        psds.append(power)
        ranges.append(np.ptp(y[t.on:t.off], axis=0))
        qcs.append([t.trial, np.max(np.abs(z)), np.sum((z == 0).all(1)),
                    np.std(z, axis=0).min(), np.max(np.abs(np.diff(y[t.start:t.stop], axis=0)))])
    pd.DataFrame(qcs, columns=["trial", "peak_abs", "all_zero_rows", "min_channel_sd",
                              "largest_glove_step"]).to_csv(OUT / "trial_quality.csv", index=False)
    ranges = pd.DataFrame(ranges, columns=IDS).groupby(train.move.to_numpy()).median()
    ranges.index.name = "movement"
    ranges.to_csv(OUT / "training_excursions.csv")
    assert ranges.loc[3].idxmax() == 6 and ranges.loc[4].idxmax() == 8
    assert set(ranges.loc[5].nlargest(2).index) == {11, 14}
    P = np.mean(psds, axis=0)
    pd.DataFrame(P, columns=range(1, 17), index=f).to_csv(OUT / "psd.csv", index_label="Hz")
    # Work in cycles/sample. Check a 50 Hz comb AND a separate rate-conversion signature.
    z = x[:train.iloc[5].stop].astype(float)
    freq, pp = welch(z, fs=1., nperseg=20000, axis=0)
    troughs, ratios = [], []
    for h in range(1, 9):
        center = h * 500
        i = center - 40 + np.argmin(np.median(pp[center-40:center+41], axis=1))
        troughs.append(freq[i])
        ratios.append(np.median(pp[i] / pp[i+40:i+90].mean(axis=0)))
    f2, p2 = welch(np.abs(np.diff(z, n=2, axis=0)).mean(1), fs=1., nperseg=20000)
    peak = f2[f2 > .35][np.argmax(p2[f2 > .35])]
    rates = 50*np.arange(1, 9)/troughs
    assert np.allclose(rates, FS, atol=1) and np.max(ratios) < .1
    assert abs(1111/(1-peak) - FS) < 3
    # Channel diagnostics, calculated across the disjoint training portions only.
    u = np.concatenate([x[t.start:t.stop] for t in train.itertuples()])
    stats = pd.DataFrame(dict(channel=np.arange(1, 17), mean=u.mean(0, dtype=float),
                              sd=u.std(0, dtype=float), lo=u.min(0), hi=u.max(0),
                              n_at_low=(u == u.min(0)).sum(0), n_at_high=(u == u.max(0)).sum(0),
                              below10=P[f < 10].sum(0)/P.sum(0),
                              below20=P[f < 20].sum(0)/P.sum(0),
                              above400=P[f > 400].sum(0)/P.sum(0)))
    stats.to_csv(OUT / "channel_quality.csv", index=False)
    check = dict(notches_cycles_per_sample=troughs, implied_Hz=rates,
                 notch_power_ratios=ratios, curvature_peak_cycles_per_sample=peak,
                 implied_Hz_if_resampling=1111/(1-peak), max_offset_over_sd=(stats["mean"].abs()/stats.sd).max(),
                 med_below10=stats.below10.median(), med_below20=stats.below20.median(),
                 med_above400=stats.above400.median(), extra_filter="none")
    save_json("preprocessing.json", check)
    return check, ranges


def features(windows):
    """(windows, channels, samples) -> family-major matrix, Week 11 cell 13."""
    d = np.diff(windows, axis=-1)
    return np.column_stack([np.abs(windows).mean(-1), np.sqrt(np.mean(windows**2, axis=-1)),
                            np.abs(d).sum(-1), ((d[..., :-1]*d[..., 1:]) < 0).sum(-1)])


def extract(x, y, motion, trials, width, step, kind="four"):
    """Grid at multiples of step from each trial start. Every target is the last sample."""
    assert kind in ("four", "mav", "history")
    W, S = width*FS//1000, step*FS//1000
    history = (400*FS//1000 if kind == "history" else 0)
    rows, labels, meta = [], [], []
    for t in trials.itertuples():
        first = ((W + history + S - 1)//S)*S
        ends = np.arange(first, t.samples + 1, S) - 1
        z = x[t.start:t.stop].astype(np.float64)
        win = np.lib.stride_tricks.sliding_window_view(z, W, axis=0)
        starts = ends - W + 1
        assert starts.min() >= history and ends.max() < len(z)
        assert len(ends) == 1 + (t.samples-first)//S
        batch = win[starts[0]::S]
        assert np.array_equal(batch[:, :, -1], z[ends])
        values = features(batch) if kind != "mav" else np.abs(batch).mean(-1)
        if history:
            values = np.column_stack([values] + [
                np.abs(win[starts[0]-lag::S][:len(ends)]).mean(-1)
                for lag in (history//2, history)])
        rows.append(values)
        ts = t.start + ends
        labels.append(y[ts])
        meta.append(pd.DataFrame(dict(trial=t.trial, move=t.move, rep=t.rep, split=t.split,
                                      sample=ts, first=ts-W+1-history, active=motion[ts] > 0)))
    meta = pd.concat(meta, ignore_index=True)
    X, Y = np.vstack(rows), np.vstack(labels).astype(float)
    assert len(meta) == len(X) == len(Y) and np.isfinite(X).all()
    assert np.array_equal(Y, y[meta["sample"].values])
    assert np.all(np.diff(meta["sample"]) > 0)
    assert X.shape[1] == dict(four=64, mav=16, history=96)[kind]
    return X, Y, meta


def smoke_test(x, y, motion, tr):
    toy = np.array([[[0., 2., -1., -1., 3.], [-1., 0., 1., 0., -1.]]])
    np.testing.assert_allclose(features(toy), [[1.4, .6, np.sqrt(3.), np.sqrt(.6), 9, 4, 1, 1]])
    one = tr.iloc[[0, 10]]
    for kind in ("mav", "four", "history"):
        X, Y, m = extract(x, y, motion, one, 128, 40, kind)
        for k in (0, len(X)//2, -1):
            end = m["sample"].iloc[k]
            z = x[end-255:end+1].astype(float)
            direct = np.r_[abs(z).mean(0), np.linalg.norm(z, axis=0)/16, abs(np.diff(z, axis=0)).sum(0),
                           ((z[1:-1] > np.maximum(z[:-2], z[2:])) |
                            (z[1:-1] < np.minimum(z[:-2], z[2:]))).sum(0)]
            np.testing.assert_allclose(X[k, :64], direct[:min(X.shape[1], 64)])
            if kind == "history":
                for i, lag in enumerate([400, 800]):
                    np.testing.assert_allclose(X[k, 64+i*16:80+i*16],
                                               abs(x[end-lag-255:end-lag+1].astype(float)).mean(0))
            assert np.array_equal(Y[k], y[end])
    with threadpool_limits(2):
        model = HistGradientBoostingRegressor(max_iter=3, early_stopping=False,
                                               random_state=SEED).fit(X, Y[:, 0])
        assert np.isfinite(model.predict(X)).all()
    return "Passed toy, direct feature, lag, endpoint and three-tree smoke tests."


def names(kind):
    groups = FAMILIES[:1] if kind == "mav" else FAMILIES.copy()
    if kind == "history":
        groups.extend(["MAV−200", "MAV−400"])
    return [f"{g}_{k:02}" for g in groups for k in range(1, 17)]


def standardize(X, U):
    scale = StandardScaler().fit(X)
    assert np.all(scale.var_ > 0) and scale.n_samples_seen_ == len(X)
    Z = scale.transform(X)
    np.testing.assert_allclose(Z.mean(0), 0, atol=1e-9)
    np.testing.assert_allclose(Z.std(0), 1, atol=1e-9)
    return Z, scale.transform(U), scale


def correlations(Z, kind, tag):
    cols = names(kind)
    C = pd.DataFrame(Z, columns=cols).corr()
    C.to_csv(OUT / f"correlations_{tag}.csv")
    groups = [s.split("_")[0] for s in cols[::16]]
    pairs = []
    for i, g in enumerate(groups):
        for j, h in enumerate(groups):
            block = C.values[i*16:i*16+16, j*16:j*16+16]
            for pairing, vals in [("matched", block.diagonal()),
                                  ("different", block[~np.eye(16, dtype=bool)])]:
                pairs.append([g, h, pairing, *np.percentile(vals, [0, 50, 100])])
    summary = pd.DataFrame(pairs, columns=["x", "y", "channels", "min", "median", "max"])
    summary.to_csv(OUT / f"pairs_{tag}.csv", index=False)
    return summary


INITIAL = dict(learning_rate=.1, max_leaf_nodes=15, min_samples_leaf=20,
               l2_regularization=0., max_iter=80)


def fit_predict(Z, Y, U, params, stages=None):
    """Independent scalar regressors. Staged predictions reuse each ensemble prefix."""
    rounds = stages or [params["max_iter"]]
    out = {k: np.empty((len(U), len(IDS))) for k in rounds}
    with threadpool_limits(2):
        for j in range(len(IDS)):
            model = HistGradientBoostingRegressor(**params, loss="squared_error",
                                                  early_stopping=False, random_state=SEED)
            model.fit(Z, Y[:, j])
            assert model.n_iter_ == params["max_iter"] and not model.do_early_stopping_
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
        result[ix], _ = lfilter([alpha], [1., alpha-1], pred[ix], axis=0,
                                zi=(1-alpha)*pred[ix[:1]])
        np.testing.assert_allclose(result[ix[0]], pred[ix[0]])
    return result


def score(y, pred):
    r = r2_score(y, pred, multioutput="raw_values", force_finite=False)
    assert np.isfinite(r).all()
    return {"macro_R2": r.mean(), "macro_RMSE": np.sqrt(((y-pred)**2).mean(0)).mean(),
            "macro_MAE": np.abs(y-pred).mean(), **dict(zip([f"R2_{i}" for i in IDS], r))}


def compare_windows(x, y, m, tr):
    """Window candidates share the same validation target rows, including across steps."""
    records, reference = [], None
    for width, step in [(200, 40), (128, 40), (300, 40), (400, 40), (None, 80)]:
        if width is None:
            width = max(records, key=lambda row: row["macro_R2"])["width"]
        X, Y, _ = extract(x, y, m, tr[tr.split == "train"], width, step)
        U, V, meta = extract(x, y, m, tr[tr.split == "validation"], width, step)
        rel = meta["sample"].values + 1 - tr.start.values[meta.trial]
        common = (rel >= 800) & (rel % 160 == 0)
        times = meta["sample"].values[common]
        if reference is None:
            reference = times
            np.savetxt(OUT / "common_validation_samples.csv", reference, fmt="%d", header="sample", comments="")
        assert np.array_equal(reference, times)
        Z, Uc, _ = standardize(X, U[common])
        if not records:
            correlations(Z, "four", "initial")
        pred = fit_predict(Z, Y, Uc, INITIAL)[80]
        rec = dict(width=width, step=step, n_train=len(Y), n_common=len(times),
                   **score(V[common], pred))
        records.append(rec)
        print(f"{width:3}/{step} ms  common validation R² = {rec['macro_R2']:.5f}", flush=True)
    table = pd.DataFrame(records)
    table.to_csv(OUT / "windows.csv", index=False)
    best = max(records, key=lambda row: row["macro_R2"])
    return best["width"], best["step"]


def select_features(x, y, m, tr, width, step):
    """Compare on common times after the longest history has filled."""
    rows, reference = [], None
    for kind in ["four", "mav", "history"]:
        X, Y, train = extract(x, y, m, tr[tr.split == "train"], width, step, kind)
        train_rel = train["sample"].values + 1 - tr.start.values[train.trial]
        keep = train_rel >= (width+400)*FS//1000
        X, Y = X[keep], Y[keep]
        if reference is None:
            train_reference = train["sample"].values[keep]
        assert np.array_equal(train_reference, train["sample"].values[keep])
        U, V, meta = extract(x, y, m, tr[tr.split == "validation"], width, step, kind)
        rel = meta["sample"].values + 1 - tr.start.values[meta.trial]
        common = rel >= (width+400)*FS//1000
        times = meta["sample"].values[common]
        if reference is None:
            reference = times
        assert np.array_equal(times, reference)
        Z, Uc, _ = standardize(X, U[common])
        pred = fit_predict(Z, Y, Uc, INITIAL)[80]
        rows.append(dict(kind=kind, n_features=X.shape[1], n_train=len(X), n_common=len(times),
                         **score(V[common], pred)))
        print(kind, rows[-1]["macro_R2"], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "features.csv", index=False)
    return max(rows, key=lambda row: row["macro_R2"])["kind"]


def choose_model(x, y, m, tr, width, step, kind):
    X, Y, train = extract(x, y, m, tr[tr.split == "train"], width, step, kind)
    U, V, val = extract(x, y, m, tr[tr.split == "validation"], width, step, kind)
    Z, Us, scaler = standardize(X, U)
    correlations(Z, kind, "selected")
    pd.DataFrame(dict(feature=names(kind), mean=scaler.mean_, sd=scaler.scale_)).to_csv(
        OUT / "train_scaler.csv", index=False)
    rows, best = [], None
    for lr, leaves, size, reg in [(.1, 15, 20, 0.), (.08, 7, 40, 1.),
                                  (.08, 15, 30, 5.), (.06, 31, 20, 2.)]:
        params = dict(learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=size,
                      l2_regularization=reg, max_iter=240)
        outputs = fit_predict(Z, Y, Us, params, [40, 80, 160, 240])
        for k, pred in outputs.items():
            spec = dict(params, max_iter=k)
            rows.append({**spec, **score(V, pred)})
            if best is None or rows[-1]["macro_R2"] > best[0]:
                best = rows[-1]["macro_R2"], spec, pred
        print(f"{leaves} leaves, rate {lr:g}, best so far {best[0]:.5f}", flush=True)
    if best[1]["max_iter"] == 240:
        # One bounded refinement at the upper edge of the initial grid.
        params = dict(best[1], max_iter=480)
        outputs = fit_predict(Z, Y, Us, params, [240, 320, 480])
        np.testing.assert_allclose(outputs[240], best[2])
        for k in (320, 480):
            spec = dict(params, max_iter=k)
            rows.append({**spec, **score(V, outputs[k])})
            if rows[-1]["macro_R2"] > best[0]:
                best = rows[-1]["macro_R2"], spec, outputs[k]
    pd.DataFrame(rows).to_csv(OUT / "tuning.csv", index=False)
    _, params, raw = best
    candidates = {a: smooth(raw, val, a) for a in [1., .65, .4, .25]}
    sm = pd.DataFrame([dict(alpha=a, **score(V, pred)) for a, pred in candidates.items()])
    sm.to_csv(OUT / "smoothing.csv", index=False)
    alpha = float(sm.loc[sm.macro_R2.idxmax(), "alpha"])
    chosen = candidates[alpha]
    save_predictions("validation", val, V, chosen, Y.mean(0))
    selected = dict(file=DATA.name, fs=FS, columns=COLS, split={"train":[1,6], "validation":[7,8],
                    "test":[9,10]}, additional_filter=None, width=width, step=step,
                    width_samples=width*FS//1000, step_samples=step*FS//1000,
                    overlap_percent=100*(1-step/width), kind=kind, features=names(kind),
                    history_ms=[200,400] if kind == "history" else [],
                    target="last sample", scaler="StandardScaler, ddof=0",
                    objective="mean of five validation R2", initial=INITIAL,
                    estimator="HistGradientBoostingRegressor", loss="squared_error", params=params,
                    early_stopping=False, seed=SEED, alpha=alpha, refit_on="train + validation",
                    baseline="per-target mean over fitting windows", validation=score(V, chosen),
                    illustration="repetition 9 of motions 3, 5 and 7",
                    transition="top 10% vs bottom 50% absolute within-trial ~200 ms differences per joint")
    return selected


def save_predictions(split, meta, y, pred, baseline):
    frame = meta.copy()
    for j, k in enumerate(IDS):
        frame[f"y{k}"] = y[:, j]
        frame[f"p{k}"] = pred[:, j]
        frame[f"base{k}"] = baseline[j]
    frame.to_csv(OUT / f"{split}_predictions.csv", index=False)


def freeze(config):
    save_json("frozen.json", config)
    digest = hashlib.sha256((OUT / "frozen.json").read_bytes()).hexdigest()
    (OUT / "frozen.sha256").write_text(digest + "\n", encoding="ascii")
    return digest


def evaluate(x, y, m, tr, digest):
    raw = (OUT / "frozen.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest == (OUT / "frozen.sha256").read_text().strip()
    c = json.loads(raw)
    assert c["columns"] == COLS and c["fs"] == FS and c["seed"] == SEED
    assert c["features"] == names(c["kind"]) and c["early_stopping"] is False
    args = c["width"], c["step"], c["kind"]
    X, Y, development = extract(x, y, m, tr[tr.split != "test"], *args)
    U, V, test = extract(x, y, m, tr[tr.split == "test"], *args)
    all_windows = pd.concat([development, test], ignore_index=True)
    part = tr.groupby("split").agg(samples=("samples", "sum"), trials=("trial", "size"),
                                   movements=("move", "nunique"), active_samples=("active_samples", "sum"))
    part["seconds"] = part.samples / FS
    part["windows"] = all_windows.groupby("split").size()
    part["active_windows"] = all_windows.groupby("split").active.sum()
    part["rest_windows"] = part.windows - part.active_windows
    part.loc[SPLITS].to_csv(OUT / "partitions.csv")
    # Check every contributing raw row, including lagged windows, with a difference array.
    covered = np.zeros(len(x), dtype=bool)
    for group in SPLITS:
        a = all_windows[all_windows.split == group]
        ids = a.trial.to_numpy()
        assert (a["first"].values >= tr.start.values[ids]).all()
        assert (a["sample"].values < tr.stop.values[ids]).all()
        assert (a.split.values == tr.split.values[ids]).all()
        edges = np.zeros(len(x)+1, dtype=np.int32)
        np.add.at(edges, a["first"].values, 1)
        np.add.at(edges, a["sample"].values+1, -1)
        now = edges.cumsum(dtype=np.int32)[:-1] > 0
        assert not np.any(covered & now)
        covered |= now
    assert set(development.rep) == set(range(1, 9)) and set(test.rep) == {9, 10}
    Z, Us, scaler = standardize(X, U)
    pd.DataFrame(dict(feature=names(c["kind"]), mean=scaler.mean_, sd=scaler.scale_)).to_csv(
        OUT / "refit_scaler.csv", index=False)
    pd.DataFrame(Y, columns=IDS).corr().to_csv(OUT / "refit_target_correlation.csv")
    params = c["params"]
    pred = fit_predict(Z, Y, Us, params)[params["max_iter"]]
    result = smooth(pred, test, c["alpha"])
    save_predictions("test", test, V, result, Y.mean(0))
    save_json("evaluation.json", dict(frozen_sha256=digest, shared_window_input_samples=0,
                                     covered_rows=covered.sum(), refit_windows=len(Y), test_windows=len(V),
                                     refit_means=Y.mean(0), refit_sd=Y.std(0), test=score(V, result)))
    return c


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
                sd = Y.std(0)
                assert np.all(sd > 1e-8), "Relative scores undefined for nearly constant targets"
                r2 = r2_score(Y, P, multioutput="raw_values", force_finite=False)
                np.testing.assert_allclose(1-(rmse/sd)**2, r2)
                values = np.column_stack((rmse, mae, r2, sd, rmse/sd, (P-Y).mean(0)))
                for angle, v in zip(IDS + ["macro"], np.vstack((values, values.mean(0)))):
                    rows.append([split, period, model, angle, len(sub), *v])
    table = pd.DataFrame(rows, columns=["split", "period", "model", "angle", "n", "RMSE",
                                         "MAE", "R2", "target_SD", "RMSE_over_SD", "bias"])
    table.to_csv(OUT / "metrics.csv", index=False)
    val = table.query("split=='validation' and period=='all' and model=='boost' and angle=='macro'")
    assert np.isclose(val.R2.iloc[0], c["validation"]["macro_R2"])
    return table


def diagnose(c):
    df = pd.read_csv(OUT / "test_predictions.csv")
    active = df[df.active]
    movement, by_trial, detail, delays = [], [], [], []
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
            rho = np.corrcoef(np.vstack(pieces).T)[0, 1]
            trajectory.append(rho)
            delays.append([k, lag*c["step"], rho])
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
    pd.DataFrame(delays, columns=["angle","lag_ms","r"]).to_csv(OUT / "lags.csv", index=False)
    table = pd.DataFrame(detail)
    table.to_csv(OUT / "diagnostics.csv", index=False)
    return table


def verify_results(x, y, motion, trials, c):
    """Reconstruct the endpoint sequence and audit numeric outputs independently of model fit."""
    stats = pd.read_csv(OUT / "metrics.csv", dtype={"angle":str})
    W, S = c["width_samples"], c["step_samples"]
    support = W + (max(c["history_ms"], default=0)*FS//1000)
    start_at = (support+S-1)//S*S - 1
    # Perturb targets, labels and future EMG in a small local copy. Inputs through
    # the cut must be identical. The operation never changes the source recording.
    one = trials.iloc[:1].copy()
    end = int(one.stop.iloc[0])
    args = c["width"], c["step"], c["kind"]
    # Match array layout so floating point reductions follow the same order.
    sample = x[:end].copy(order="F")
    before, _, points = extract(sample, y[:end], motion[:end], one, *args)
    cut = points["sample"].iloc[10]
    altered = sample.copy(order="F")
    altered[cut+1:] = 0
    after, _, _ = extract(altered, np.zeros_like(y[:end]), np.zeros_like(motion[:end]), one, *args)
    np.testing.assert_array_equal(before[:11], after[:11])
    assert not np.array_equal(before[-1], after[-1])
    test_pred = np.arange(len(points)*5).reshape(-1, 5).astype(float)
    result = smooth(test_pred, points, c["alpha"])
    for i in range(1, len(points)):
        np.testing.assert_allclose(result[i], c["alpha"]*test_pred[i]+(1-c["alpha"])*result[i-1])
    for split, last in [("validation", 6), ("test", 8)]:
        df = pd.read_csv(OUT / f"{split}_predictions.csv", float_precision="round_trip")
        expected = np.concatenate([np.arange(t.start+start_at, t.stop, S)
                                   for t in trials.itertuples() if t.split == split])
        np.testing.assert_array_equal(df["sample"], expected)
        np.testing.assert_array_equal(df["first"], expected-support+1)
        np.testing.assert_array_equal(df.active, motion[expected] > 0)
        fit = trials[trials.rep <= last]
        X, Y, meta = extract(x, y, motion, fit, c["width"], c["step"], c["kind"])
        scale = pd.read_csv(OUT / ("train_scaler.csv" if last == 6 else "refit_scaler.csv"))
        np.testing.assert_allclose(scale["mean"], X.mean(0), atol=1e-12)
        np.testing.assert_allclose(scale.sd, X.std(0), atol=1e-12)
        for j, k in enumerate(IDS):
            np.testing.assert_allclose(df[f"base{k}"], Y[:, j].mean())
            np.testing.assert_array_equal(df[f"y{k}"], y[expected, j])
        for row in stats[stats.split == split].itertuples():
            sel = df if row.period == "all" else df[df.active == (row.period == "active")]
            values = []
            for k in (IDS if row.angle == "macro" else [int(row.angle)]):
                ref = sel[f"y{k}"].values
                pred = sel[("base" if row.model == "mean" else "p")+str(k)].values
                se = np.dot(ref-pred, ref-pred)
                values.append([np.sqrt(se/len(ref)), sum(abs(ref-pred))/len(ref),
                               1-se/np.dot(ref-ref.mean(), ref-ref.mean())])
            np.testing.assert_allclose(np.mean(values, axis=0), [row.RMSE, row.MAE, row.R2],
                                       rtol=1e-9, atol=1e-12)
    # Descriptive follow-up only. Compare co-movement and error concentration.
    profiles = []
    for t in trials.itertuples():
        ends = np.arange(t.start+start_at, t.stop, S)
        active_y = y[ends[motion[ends] > 0]].astype(float)
        for j, k in enumerate(IDS):
            profiles.append([t.move, t.rep, k, len(active_y), active_y[:, j].mean(),
                             np.ptp(active_y[:, j])])
    pd.DataFrame(profiles, columns=["move","rep","angle","n","mean","range"]).to_csv(
        OUT/"active_profiles.csv", index=False)
    active = pd.read_csv(OUT/"test_predictions.csv").query("active == True")
    fraction = pd.DataFrame(index=range(1, 10))
    fraction["active_fraction"] = active.groupby("move").size()/len(active)
    for k in IDS:
        se = (active[f"p{k}"] - active[f"y{k}"])**2
        fraction[k] = se.groupby(active.move).sum()/se.sum()
    fraction.to_csv(OUT/"active_sse_fraction.csv", index_label="move")
    checks = dict(checked_metric_rows=len(stats), total_segments=len(trials), endpoint_mismatches=0,
                  unchanged_feature_rows_after_perturbation=11, smoother_recurrence_checked=True,
                  scaler_mismatches=0, baseline_mismatches=0, shared_samples=0,
                  frozen_sha256=hashlib.sha256((OUT/"frozen.json").read_bytes()).hexdigest())
    assert checks["frozen_sha256"] == json.loads((OUT/"evaluation.json").read_text())["frozen_sha256"]
    save_json("checks.json", checks)
    return checks
