"""Part 2 on NinaPro DB1 exercise 1 (27 subjects): windows and features, descriptive
profiles, personal / pooled / learning-curve fits and their metrics.
Sample indices are zero-based, stops exclusive."""
import os
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, welch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent  # outputs in part2/results and part2/figures
OUT, FIG = ROOT / "results", ROOT / "figures"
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
# Part 1 settings (chosen on S2 development repetitions) for every fit. Its small fits
# ran all 300 rounds, so automatic early stopping is disabled for the larger pools.
FIXED = dict(learning_rate=0.3, max_iter=300, max_leaf_nodes=7, max_depth=None,
             min_samples_leaf=50, max_bins=255, l2_regularization=0.0,
             early_stopping=False, random_state=42, loss="log_loss")
ORDER_SEEDS = [4211, 4212, 4213]
METRICS = ["accuracy", "balanced", "macro_f1", "trial_accuracy"]
CLASSES = np.arange(1, 13)


# ---------------------------------------------------------------- recordings and features
def locate(root, s):
    file = f"S{s}_A1_E1.mat"
    for path in (root / f"s{s}" / file, root / file):
        if path.is_file():
            return path
    raise FileNotFoundError(f"{file} missing under {root}. Set DB1_DIR to the DB1 directory.")


def boundaries(m, r):
    """(on, off) of the 120 movement runs, checked against the movement/repetition codes."""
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
    return np.column_stack((mav, np.sqrt((w*w).mean(2)), w.std(2), level.max(2),
                            np.abs(np.diff(w, axis=2)).sum(2), mav / mav.sum(1, keepdims=True)))


def longest_plateau(x):
    cut = np.r_[0, 1 + np.flatnonzero(np.diff(x)), len(x)]
    i = np.argmax(np.diff(cut))
    return int(cut[i+1] - cut[i]), x[cut[i]]


def process(path, s):
    d = loadmat(path, variable_names=["subject", "emg", "stimulus", "repetition",
                                      "restimulus", "rerepetition"], squeeze_me=True)
    x = d["emg"]
    assert d["subject"] == s and np.isfinite(x).all()
    a, b = boundaries(d["restimulus"], d["rerepetition"])
    c, e = boundaries(d["stimulus"], d["repetition"])
    # Blocked variant: each refined trial filtered alone with its half of the adjoining rest.
    cuts = np.r_[0, (a[1:] + b[:-1]) // 2, len(x)]
    whole = sosfiltfilt(SOS, x, axis=0)
    amp = np.stack([x[i:j].mean(0) for i, j in zip(a, b)]).reshape(12, 10, 10)
    median = np.median(amp, axis=1, keepdims=True)
    f, p = welch(x, fs=FS, nperseg=1024, axis=0)
    chans, trials, rows, primary, isolated = [], [], [], [], []
    for j, col in enumerate(x.T):
        run, level = longest_plateau(col)
        chans.append((s, j+1, len(col), col.min(), col.max(), (col == col.max()).sum(),
                      np.percentile(col, 99), run, level, p[f < 5, j].sum()/p[:, j].sum()))
    for i, (lo, hi) in enumerate(zip(a, b)):
        m, r = divmod(i, 10)
        clean = sosfiltfilt(SOS, x[cuts[i]:cuts[i+1]], axis=0)[lo-cuts[i]:hi-cuts[i]]
        starts = np.arange(lo, hi - WIN + 1, STEP)
        primary.append(features(whole[lo:hi]))
        isolated.append(features(clean))
        rows.extend((s, i+1, m+1, r+1, t, t+WIN) for t in starts)
        corr = np.corrcoef(np.log(amp[m, r]), np.log(median[m, 0]))[0, 1]
        trials.append((s, i+1, m+1, r+1, lo, hi, c[i], e[i], cuts[i], cuts[i+1],
                       len(starts), corr, np.max(abs(clean - whole[lo:hi]))))
    return rows, np.vstack(primary), np.vstack(isolated), trials, chans


def prepare(data=None):
    """Window table plus the two 60-feature matrices; writes trials.csv and channels.csv."""
    root = Path(data or os.getenv("DB1_DIR", ROOT.parent / "Data" / "DB1")).expanduser()
    OUT.mkdir(exist_ok=True, parents=True)
    rows, X, Z, trials, chans = zip(*(process(locate(root, s), s) for s in S))
    md = pd.DataFrame(np.vstack(rows), columns=KEYS)
    md.insert(0, "window", np.arange(len(md)))
    X, Z = np.vstack(X), np.vstack(Z)
    assert len(X) == len(Z) == len(md) and np.isfinite(X).all() and np.isfinite(Z).all()
    pd.DataFrame(sum(trials, []), columns=KEYS[:4] + ["on", "off", "cue_on", "cue_off", "left",
                 "right", "windows", "log_pattern_r", "max_filter_delta"]).to_csv(OUT/"trials.csv", index=False)
    pd.DataFrame(sum(chans, []), columns=["subject", "channel", "samples", "min", "max", "at_max",
                 "p99", "longest_constant", "constant_value", "fraction_below5"]
                 ).to_csv(OUT/"channels.csv", index=False)
    return md, X, Z


# ------------------------------------------------ descriptive profiles (never used by a model)
def profile_vectors(t):
    # participant x movement x 5 repetitions x channel -> unit spatial vectors
    m = t.mean(2)
    m -= m.mean(1, keepdims=True)   # each electrode's average over gestures
    m -= m.mean(2, keepdims=True)   # Pearson centering across electrodes
    return m / np.linalg.norm(m, axis=2, keepdims=True)


def describe(md, X):
    trial, channels = pd.read_csv(OUT/"trials.csv"), pd.read_csv(OUT/"channels.csv")
    means = np.add.reduceat(X, md.drop_duplicates(["subject", "trial"]).index) / trial.windows.to_numpy()[:, None]
    t = pd.concat([trial.iloc[:, :4], pd.DataFrame(means, columns=COLUMNS)], axis=1)
    qcs = []
    for s, part in trial.groupby("subject"):
        ch = channels[channels.subject == s]
        gaps = part.on.to_numpy()[1:] - part.off.to_numpy()[:-1]
        test = part.rep.isin(MATCH).to_numpy()
        qcs.append((s, ch.samples.iloc[0], len(part), part.windows.sum(), part.windows[test].sum(),
                    (part.log_pattern_r < .8).sum(), (ch.p99 < .01).sum(), ch["max"].max(),
                    gaps[test[:-1] != test[1:]].min()/FS, part.max_filter_delta.max(),
                    (part.off > part.cue_off).sum()))
    qc = pd.DataFrame(qcs, columns=["subject", "samples", "trials", "windows", "matched",
                      "low_r", "weak", "peak", "split_gap_s", "filter_delta", "past_cue"])
    qc.to_csv(OUT/"subjects.csv", index=False)
    medians = t.groupby("subject")[COLUMNS].median()
    medians.to_csv(OUT/"subject_medians.csv")
    pairs, stats, subject_r = [], [], []
    for family in NAMES:
        cols = [f"{family}_{c}" for c in range(1, 11)]
        a = t[cols].to_numpy().reshape(27, 12, 10, 10)
        odd, even = [profile_vectors(a[:, :, parity::2]) for parity in (0, 1)]
        # Same movement and number of trials on every side of a comparison.
        r = np.einsum("imc,jmc->ijm", odd, even).mean(2)
        within, across = np.diag(r), (r + r.T)/2
        between = across[np.triu_indices(27, 1)]
        pairs.extend((family, i+1, j+1, across[i, j]) for i, j in combinations(range(27), 2))
        subject_r.extend((family, s, within[i], np.delete(across[i], i).mean()) for i, s in enumerate(S))
        ratio = medians[cols].max() / medians[cols].min()
        repeat_cv = a.std(axis=2)/a.mean(axis=2)
        by_person = a.mean(2)
        person_cv = by_person.std(0)/by_person.mean(0)
        stats.append((family, within.mean(), within.std(ddof=1), between.mean(), between.std(ddof=1),
                      ratio.min(), ratio.max(), np.median(repeat_cv), np.median(person_cv)))
    pd.DataFrame(pairs, columns=["feature", "s1", "s2", "r"]).to_csv(OUT/"pairs.csv", index=False)
    pd.DataFrame(subject_r, columns=["feature", "subject", "within", "other_mean"]).to_csv(
        OUT/"reproducibility.csv", index=False)
    summary = pd.DataFrame(stats, columns=["feature", "within", "within_sd", "across", "across_sd",
                                           "ratio_min", "ratio_max", "repeat_cv", "person_cv"])
    summary.to_csv(OUT/"families.csv", index=False)
    return qc, summary


def associations(scores):
    """Post hoc only. Similarity uses target labels, so never pass it to a model."""
    frame = pd.read_csv(OUT/"reproducibility.csv").merge(
        scores.query("model=='fixed' and subset=='all'")[["subject", "accuracy"]], on="subject")
    rows = [(name, len(g), g.other_mean.corr(g.accuracy), g.other_mean.rank().corr(g.accuracy.rank()))
            for name, g in frame.groupby("feature", sort=False)]
    stats = pd.DataFrame(rows, columns=["feature", "subjects", "pearson", "spearman"])
    stats.to_csv(OUT/"association.csv", index=False)
    return stats


# ------------------------------------------------------------------------------ experiments
def orders():
    seq = list(range(1, 27))
    return {"ascending": seq, **{f"seed_{k}": np.random.default_rng(k).permutation(seq).tolist()
                                for k in ORDER_SEEDS}}


def fit_predict(x, y, train, test):
    assert train.any() and test.any() and not (train & test).any()
    clf = HistGradientBoostingClassifier(**FIXED).fit(x[train], y[train])
    return clf.predict(x[test]).astype(np.uint8)


def fit_job(job, x, z, sub, rep, y):
    kind, arg = job
    with threadpool_limits(limits=1):
        if kind == "outer":  # pooled: train on the 26 other subjects, test all of subject arg
            return job, fit_predict(x, y, sub != arg, sub == arg)
        if kind == "own":    # personal: arg's own repetitions, test on 2, 5 and 7
            test = (sub == arg) & np.isin(rep, MATCH)
            train = (sub == arg) & ~test
            assert set(rep[train]).isdisjoint(rep[test])
            return job, (fit_predict(x, y, train, test), fit_predict(z, y, train, test))
        assert 27 not in arg  # learning curve: donors arg, test S27
        return job, fit_predict(x, y, np.isin(sub, arg), sub == 27)


def run(md, X, Z, workers=None):
    """All fits. The 26-donor curve endpoint is the outer fold of S27 (same training set)."""
    workers = int(workers or os.environ.get("P2_JOBS", 2))
    sub, rep, y = (md[c].to_numpy() for c in ("subject", "rep", "movement"))
    sets = {tuple(sorted(o[:k])) for o in orders().values() for k in range(1, 26)}
    jobs = ([("outer", s) for s in S] + [("curve", d) for d in sorted(sets, key=len, reverse=True)]
            + [("own", s) for s in S])
    print(f"{len(jobs)} jobs, {workers} workers.", flush=True)
    res = {}
    with parallel_config(backend="loky", inner_max_num_threads=1):
        stream = Parallel(n_jobs=workers, return_as="generator_unordered", batch_size=1)(
            delayed(fit_job)(j, X, Z, sub, rep, y) for j in jobs)
        for i, (j, pred) in enumerate(stream, 1):
            res[j] = pred
            print(f"{i}/{len(jobs)} {j[0]} {j[1] if j[0] != 'curve' else len(j[1])}", flush=True)
    return res


# ---------------------------------------------------------------------------------- metrics
def vote(p):
    # Largest number of window votes. argmax returns the smallest ID on ties.
    counts = np.bincount(p, minlength=13)[1:]
    return counts.argmax()+1, int((counts == counts.max()).sum() > 1)


def metrics(y, p, trial):
    ids, starts = np.unique(trial, return_index=True)
    votes, ties = np.array([vote(a) for a in np.split(p, starts[1:])]).T
    return dict(windows=len(p), correct=int((p == y).sum()), trials=len(ids),
                correct_trials=int((votes == y[starts]).sum()), ties=int(ties.sum()),
                accuracy=accuracy_score(y, p), balanced=balanced_accuracy_score(y, p),
                macro_f1=f1_score(y, p, average="macro", labels=CLASSES, zero_division=0),
                trial_accuracy=accuracy_score(y[starts], votes))


def scored(base, pred, scope):
    take = base.rep.isin(MATCH).to_numpy() if scope == "matched" else np.ones(len(base), bool)
    info = base[take]
    return info.movement.to_numpy(), pred[take], info.trial.to_numpy()


def summarize(tab):
    rows = []
    for (model, subset), g in tab.groupby(["model", "subset"]):
        vals = dict(model=model, subset=subset, subjects=len(g),
                    pooled_accuracy=g.correct.sum()/g.windows.sum(),
                    trial_total=g.trials.sum(), trial_correct=g.correct_trials.sum())
        for col in METRICS:
            for stat in ("mean", "std", "median", "min", "max"):
                vals[col+"_"+stat] = g[col].agg(stat)
        rows.append(vals)
    return pd.DataFrame(rows)


def transfer(res, md):
    scores, matrices, votes = [], [], []
    ledger = md.copy()
    for s in S:
        held, own = md.index[md.subject == s], md.index[(md.subject == s) & md.rep.isin(MATCH)]
        for idx, name, pred in [(held, "fixed", res["outer", s]), (own, "personal", res["own", s][0]),
                                (own, "blocked", res["own", s][1])]:
            base = md.loc[idx]
            ledger.loc[idx, name] = pred
            for scope in (["all", "matched"] if name == "fixed" else ["matched"]):
                y, p, t = scored(base, pred, scope)
                scores.append(dict(subject=s, model=name, subset=scope, rounds=FIXED["max_iter"], **metrics(y, p, t)))
                for c, row in enumerate(confusion_matrix(y, p, labels=CLASSES), 1):
                    matrices.append([s, name, scope, c, LABELS[c-1], *row])
            for trial, group in base.assign(pred=pred).groupby("trial"):
                first = group.iloc[0]
                votes.append([s, name, trial, first.movement, first.rep, len(group), *vote(group.pred)])
    for col in ("fixed", "personal", "blocked"):
        ledger[col] = ledger[col].astype("Int8")
    ledger.to_csv(OUT/"transfer_predictions.csv.gz", index=False)
    pd.DataFrame(votes, columns=["subject", "model", "trial", "movement", "rep", "windows", "vote", "tie"]
                 ).to_csv(OUT/"trial_votes.csv", index=False)
    pd.DataFrame(matrices, columns=["subject", "model", "subset", "true", "label"] +
                 [f"p{i}" for i in CLASSES]).to_csv(OUT/"confusions.csv", index=False)
    tab = pd.DataFrame(scores)
    tab.to_csv(OUT/"metrics.csv", index=False)
    summary = summarize(tab)
    summary.to_csv(OUT/"summary.csv", index=False)
    paired = tab.query("subset == 'matched'").pivot(index="subject", columns="model", values="accuracy")
    paired["personal_minus_fixed"] = paired.personal - paired.fixed
    paired["blocked_minus_personal"] = paired.blocked - paired.personal
    paired.to_csv(OUT/"paired.csv")
    return tab, summary


def population(res, md):
    base = md[md.subject == 27]
    out, preds = [], {}
    sizes = md.groupby("subject").size()
    for label, sequence in orders().items():
        for k in range(1, 27):
            key = f"{label}_{k:02}"
            preds[key] = res["outer", 27] if k == 26 else res["curve", tuple(sorted(sequence[:k]))]
            nfit = int(sizes.loc[sequence[:k]].sum())
            for scope in ("all", "matched"):
                out.append(dict(order=label, k=k, subset=scope, donors=" ".join(map(str, sequence[:k])),
                                training_windows=nfit, min_leaf_fraction=FIXED["min_samples_leaf"]/nfit,
                                column=key, **metrics(*scored(base, preds[key], scope))))
    pd.concat([base.reset_index(drop=True), pd.DataFrame(preds)], axis=1).to_csv(
        OUT/"curve_predictions.csv.gz", index=False)
    curve = pd.DataFrame(out)
    curve.to_csv(OUT/"population.csv", index=False)
    order_stats = (curve[curve.order != "ascending"].groupby(["subset", "k"])
                   .accuracy.agg(["mean", "std", "min", "max"]).reset_index())
    order_stats.to_csv(OUT/"order_stats.csv", index=False)
    return curve, order_stats


def evaluate(res, md):
    return (*transfer(res, md), *population(res, md))
