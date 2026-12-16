"""Locked design. The S27 curve always uses the fixed model, never the nested choices."""
import hashlib
import json
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed, parallel_config
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from recordings import CACHE, MATCH, OUT, S, sha

# Small depth-three trees cap interactions. A power-of-two stage budget and
# 64 quantile bins bound computation. None of these values is fitted on DB1.
FIXED = dict(learning_rate=0.1, max_iter=64, max_depth=3, max_leaf_nodes=8,
             max_bins=64, min_samples_leaf=20, l2_regularization=0.0,
             early_stopping=False, random_state=42, loss="log_loss")
STAGES = (16, 32, 64)
# Historical comparator only. Part 1 selected these with S2 development trials.
PERSONAL = dict(learning_rate=0.3, max_iter=300, max_leaf_nodes=7, max_depth=None,
                min_samples_leaf=50, max_bins=255, l2_regularization=0.0,
                early_stopping=False, random_state=42, loss="log_loss")
ORDER_SEEDS = [4211, 4212, 4213]


def orders():
    seq = list(range(1, 27))
    return {"ascending": seq, **{f"seed_{k}": np.random.default_rng(k).permutation(seq).tolist()
                                for k in ORDER_SEEDS}}


def split_inner(target):
    # Every donor is validated once, with equal weight irrespective of duration.
    donors = np.array([i for i in S if i != target])
    halves = np.split(np.random.default_rng(421).permutation(donors), 2)
    for side in range(2):
        train, valid = [sorted(map(int, halves[j])) for j in (side, 1-side)]
        assert set(train).isdisjoint(valid) and set(train + valid) == set(S) - {target}
        yield train, valid


def design():
    return dict(fixed=FIXED, stages=STAGES, personal_S2=PERSONAL, matched= MATCH,
                orders=orders(), curve_target=27, inner_seed=421,
                selection="maximum mean donor accuracy, ties to fewer rounds",
                outer={s: list(split_inner(s)) for s in S}, sklearn=sklearn.__version__)


def read_arrays():
    md = pd.read_csv(OUT / "windows.csv")
    return (np.load(CACHE / "primary.npy", mmap_mode="r"),
            np.load(CACHE / "isolated.npy", mmap_mode="r"),
            md.subject.to_numpy(), md.rep.to_numpy(), md.movement.to_numpy())


def fit_predict(x, y, train, test, params, stages):
    assert train.any() and test.any() and not (train & test).any()
    assert set(y[train]) == set(range(1, 13)) and not params["early_stopping"]
    clf = HistGradientBoostingClassifier(**params)
    clf.fit(x[train], y[train])
    assert clf.n_iter_ == params["max_iter"] == max(stages)
    if len(stages) == 1:
        return {stages[0]: clf.predict(x[test]).astype(np.uint8)}
    return {i: p.astype(np.uint8) for i, p in enumerate(clf.staged_predict(x[test]), 1)
            if i in stages}


def pooled(data, target):
    x, _, sub, _, y = data
    cv = np.full((27, len(STAGES)), np.nan)
    for fit, val in split_inner(target):
        train = np.isin(sub, fit)
        test = np.isin(sub, val)
        assert not (sub[train | test] == target).any()
        preds = fit_predict(x, y, train, test, FIXED, STAGES)
        for i in val:
            sel = sub[test] == i
            assert np.isnan(cv[i-1]).all()
            cv[i-1] = [(preds[k][sel] == y[test][sel]).mean() for k in STAGES]
    assert np.array_equal(np.isnan(cv).all(1), np.arange(1, 28) == target)
    chosen = STAGES[np.nanmean(cv, axis=0).argmax()]
    # Later boosting stages cannot change the selected prefix. Both predictions
    # come from one fit, evaluated only after donor-only selection.
    hold = sub == target
    result = fit_predict(x, y, ~hold, hold, FIXED, STAGES)
    return dict(cv=cv, selected=chosen, nested=result[chosen], fixed=result[FIXED["max_iter"]],
                ids=np.flatnonzero(hold), donors=np.unique(sub[~hold]))


def personal(data, target):
    x, z, sub, rep, y = data
    test = (sub == target) & np.isin(rep, MATCH)
    train = (sub == target) & ~test
    assert set(rep[train]).isdisjoint(rep[test])
    out = dict(ids=np.flatnonzero(test), donors=[target])
    for name, array, cfg in [("personal", x, FIXED), ("blocked", z, FIXED),
                             ("part1", x, PERSONAL)]:
        if name == "part1" and target != 2:
            continue
        n = cfg["max_iter"]
        out[name] = fit_predict(array, y, train, test, cfg, (n,))[n]
    return out


def curve(data, donors):
    x, _, sub, _, y = data
    assert 27 not in donors and len(set(donors)) == len(donors)
    train, test = np.isin(sub, donors), sub == 27
    assert set(sub[train]) == set(donors)
    n = FIXED["max_iter"]
    pred = fit_predict(x, y, train, test, FIXED, (n,))[n]
    return dict(ids=np.flatnonzero(test), fixed=pred, donors=donors)


def jobs():
    for s in (2, 27, *[a for a in S if a not in (2, 27)]):
        yield f"outer_{s:02}", "outer", s
        yield f"own_{s:02}", "own", s
    # Canonical order within each set. Reuse the identical 26-donor fixed fit.
    for k in range(1, 26):
        for label, order in orders().items():
            yield f"{label}_{k:02}", "curve", sorted(order[:k])


def work(item, data, folder):
    name, kind, arg = item
    file = folder / (name + ".npz")
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        res = {"outer": pooled, "own": personal, "curve": curve}[kind](data, arg)
    with NamedTemporaryFile(dir=folder, delete=False) as handle:
        np.savez_compressed(handle, **res)
    os.replace(handle.name, file)
    return name, round(time.perf_counter()-start, 1)


def run(workers=None):
    workers = int(workers or os.environ.get("P2_JOBS", 2))
    protocol = design()
    protocol['source'] = sha(Path(__file__))
    protocol['inputs'] = {p.name: sha(p) for p in
                          (CACHE/"primary.npy", CACHE/"isolated.npy", OUT/"windows.csv", OUT/"inputs.csv")}
    body = json.dumps(protocol, indent=2)
    folder = CACHE / hashlib.sha256(body.encode()).hexdigest()[:16]
    folder.mkdir(exist_ok=True)
    (OUT/"protocol.json").write_text(body, encoding="utf8")
    pending = [j for j in jobs() if not (folder/(j[0]+".npz")).is_file()]
    print(f"Checkpoint {folder.name}, {len(pending)} jobs pending, {workers} workers.", flush=True)
    if pending:
        data = read_arrays()
        with parallel_config(backend="loky", inner_max_num_threads=1):
            stream = Parallel(n_jobs=workers, return_as="generator_unordered", batch_size=1)(
                delayed(work)(j, data, folder) for j in pending)
            for i, (name, elapsed) in enumerate(stream, 1):
                print(f"{i}/{len(pending)} {name} {elapsed}s", flush=True)
    assert all((folder/(j[0]+".npz")).is_file() for j in jobs())
    return folder


if __name__ == "__main__":
    run()
