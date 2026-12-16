"""Trial-averaged, gesture-matched feature summaries. No path into the decoder."""
from itertools import combinations

import numpy as np
import pandas as pd

from recordings import CACHE, COLUMNS, FS, MATCH, NAMES, OUT, S


def profile_vectors(t):
    # participant x movement x 5 repetitions x channel -> unit spatial vectors
    m = t.mean(2)
    m -= m.mean(1, keepdims=True)   # each electrode's average over gestures
    m -= m.mean(2, keepdims=True)   # Pearson centering across electrodes
    scale = np.linalg.norm(m, axis=2, keepdims=True)
    assert (scale > 0).all()
    return m / scale


def describe():
    md = pd.read_csv(OUT/"windows.csv")
    trial = pd.read_csv(OUT/"trials.csv")
    channels = pd.read_csv(OUT/"channels.csv")
    X = np.load(CACHE/"primary.npy", mmap_mode="r")
    means = np.add.reduceat(X, md.drop_duplicates(["subject","trial"]).index) / trial.windows.to_numpy()[:, None]
    assert means.shape == (3240, 60)
    t = pd.concat([trial.iloc[:, :4], pd.DataFrame(means, columns=COLUMNS)], axis=1)
    t.to_csv(OUT/"trial_features.csv", index=False)
    assert np.allclose(means[:, 50:].sum(1), 1)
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
        within = np.diag(r)
        across = (r + r.T)/2
        between = across[np.triu_indices(27, 1)]
        for i, j in combinations(range(27), 2):
            pairs.append((family, i+1, j+1, across[i,j]))
        for i, s in enumerate(S):
            subject_r.append((family, s, within[i], np.delete(across[i], i).mean()))
        ratio = medians[cols].max() / medians[cols].min()
        repeat_cv = a.std(axis=2)/a.mean(axis=2)
        by_person = a.mean(2)
        person_cv = by_person.std(0)/by_person.mean(0)
        stats.append((family, within.mean(), within.std(ddof=1), between.mean(), between.std(ddof=1),
                      ratio.min(), ratio.max(), np.median(repeat_cv), np.median(person_cv)))
    pd.DataFrame(pairs, columns=["feature","s1","s2","r"]).to_csv(OUT/"pairs.csv", index=False)
    pd.DataFrame(subject_r, columns=["feature","subject","within","other_mean"]).to_csv(
        OUT/"reproducibility.csv", index=False)
    summary = pd.DataFrame(stats, columns=["feature","within","within_sd","across","across_sd",
                                         "ratio_min","ratio_max","repeat_cv","person_cv"])
    assert np.isfinite(summary.iloc[:, 1:].to_numpy()).all()
    summary.to_csv(OUT/"families.csv", index=False)
    return qc, summary


def associations(scores):
    """Post hoc only. Similarity uses target labels, so never pass it to a model."""
    profiles = pd.read_csv(OUT/"reproducibility.csv")
    held = scores.query("model=='nested' and subset=='all'")[["subject","accuracy"]]
    frame = profiles.merge(held, on="subject", validate="many_to_one")
    assert len(frame) == 27*len(NAMES)
    rows = []
    for name, g in frame.groupby("feature", sort=False):
        x, y = g.other_mean, g.accuracy
        rows.append((name, len(g), x.corr(y), x.rank().corr(y.rank())))
    stats = pd.DataFrame(rows, columns=["feature","subjects","pearson","spearman"])
    stats.to_csv(OUT/"association.csv",index=False)
    return stats


if __name__ == "__main__":
    print(describe()[1].to_string(index=False))
