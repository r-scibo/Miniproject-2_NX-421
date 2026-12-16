"""Part 1 hyperparameters for all personal, held-out and training-size fits."""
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

# Part 1 chose these settings using S2 development repetitions. Its small
# fits ran all 300 rounds. Disable automatic early stopping for larger pools.
FIXED = dict(learning_rate=0.3, max_iter=300, max_leaf_nodes=7, max_depth=None,
             min_samples_leaf=50, max_bins=255, l2_regularization=0.0,
             early_stopping=False, random_state=42, loss="log_loss")
ORDER_SEEDS = [4211, 4212, 4213]


def orders():
    seq = list(range(1, 27))
    return {"ascending": seq, **{f"seed_{k}": np.random.default_rng(k).permutation(seq).tolist()
                                for k in ORDER_SEEDS}}


def design():
    return dict(fixed=FIXED, matched=MATCH, orders=orders(), curve_target=27,
                selection="Part 1 settings fixed before Part 2, no retuning",
                outer={s: [i for i in S if i != s] for s in S},
                sklearn=sklearn.__version__)


def read_arrays():
    md = pd.read_csv(OUT / "windows.csv")
    return (np.load(CACHE / "primary.npy", mmap_mode="r"),
            np.load(CACHE / "isolated.npy", mmap_mode="r"),
            md.subject.to_numpy(), md.rep.to_numpy(), md.movement.to_numpy())


def fit_predict(x, y, train, test):
    assert train.any() and test.any() and not (train & test).any()
    assert set(y[train]) == set(range(1, 13))
    clf = HistGradientBoostingClassifier(**FIXED)
    clf.fit(x[train], y[train])
    assert clf.n_iter_ == FIXED["max_iter"] and not clf.do_early_stopping_
    return clf.predict(x[test]).astype(np.uint8)


def pooled(data, target):
    x, _, sub, _, y = data
    hold = sub == target
    donors = np.unique(sub[~hold])
    assert set(donors) == set(S) - {target}
    return dict(ids=np.flatnonzero(hold), donors=donors,
                fixed=fit_predict(x, y, ~hold, hold))


def personal(data, target):
    x, z, sub, rep, y = data
    test = (sub == target) & np.isin(rep, MATCH)
    train = (sub == target) & ~test
    assert set(rep[train]).isdisjoint(rep[test])
    return dict(ids=np.flatnonzero(test), donors=[target],
                personal=fit_predict(x, y, train, test),
                blocked=fit_predict(z, y, train, test))


def curve(data, donors):
    x, _, sub, _, y = data
    assert 27 not in donors and len(set(donors)) == len(donors)
    train, test = np.isin(sub, donors), sub == 27
    assert set(sub[train]) == set(donors)
    pred = fit_predict(x, y, train, test)
    return dict(ids=np.flatnonzero(test), fixed=pred, donors=donors)


def jobs():
    for s in (2, 27, *[a for a in S if a not in (2, 27)]):
        yield f"outer_{s:02}", "outer", s
        yield f"own_{s:02}", "own", s
    # Canonical order within each set. The 26-donor endpoint is checked separately.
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
