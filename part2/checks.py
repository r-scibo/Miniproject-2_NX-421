"""Independent numerical checks from the raw signals and published CSV rows."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt

from recordings import CACHE, COLUMNS, MATCH, OUT, S, locate, sha


def direct(w):
    """Single-window formula, preserving Part 1's time-by-channel ordering."""
    mav = np.abs(w).mean(axis=0)
    return np.concatenate([mav, (w**2).mean(0)**.5, w.std(0), abs(w).max(0),
                           abs(w[1:]-w[:-1]).sum(0), mav/mav.sum()])


def check_inputs(data):
    md = pd.read_csv(OUT/"windows.csv")
    tr = pd.read_csv(OUT/"trials.csv")
    digest = pd.read_csv(OUT/"inputs.csv")
    X = np.load(CACHE/"primary.npy", mmap_mode="r")
    Z = np.load(CACHE/"isolated.npy", mmap_mode="r")
    assert X.shape == Z.shape == (len(md),60) and np.isfinite(X).all() and np.isfinite(Z).all()
    assert len(tr)==27*120 and set(md.subject)==set(S)
    assert np.array_equal(md.window,np.arange(len(md)))
    assert not md.duplicated(["subject","start"]).any()
    assert (md.stop - md.start == 20).all()
    assert np.array_equal(tr[["subject","movement","rep"]],
                          np.array([(s,m,r) for s in S for m in range(1,13) for r in range(1,11)]))
    assert (tr.left <= tr.on).all() and (tr.right >= tr.off).all()
    assert (tr.trial == (tr.movement-1)*10+tr.rep).all()
    sample_checks, diff, block_diff = 0, 0., 0.
    sos = butter(1, .02, output="sos")
    for s in S:
        path = locate(data,s)
        assert sha(path)==digest.loc[digest.subject==s,"sha256"].item()
        d = loadmat(path, variable_names=["emg","restimulus","rerepetition"],squeeze_me=True)
        emg = d["emg"]
        z = sosfiltfilt(sos,emg,axis=0)
        t = tr[tr.subject==s]
        assert np.array_equal(t.right.values[:-1],t.left.values[1:])
        assert t.left.iloc[0]==0 and t.right.iloc[-1]==len(z)
        assert sum(t.off-t.on)==np.count_nonzero(d["restimulus"])
        test = np.isin(t.rep,MATCH)
        assert set(t.trial[test]).isdisjoint(t.trial[~test])
        spans = md[md.subject==s].groupby('trial').window
        for row in t.itertuples():
            ids = spans.get_group(row.trial).to_numpy()
            assert len(ids)==row.windows
            expected = np.arange(row.on,row.off-19,5)
            assert np.array_equal(md.start.values[ids],expected)
            assert (md.movement.values[ids]==row.movement).all() and (md.rep.values[ids]==row.rep).all()
            assert (d["restimulus"][row.on:row.off]==row.movement).all()
            assert (d["rerepetition"][row.on:row.off]==row.rep).all()
            # Independently check every S2 window and the first/last of all other trials.
            check = range(len(ids)) if s==2 else (0,len(ids)-1)
            block = sosfiltfilt(sos,emg[row.left:row.right],axis=0)
            for j in check:
                a = expected[j]
                b = a-row.left
                diff = max(diff,abs(direct(z[a:a+20].copy())-X[ids[j]]).max())
                block_diff=max(block_diff,abs(direct(block[b:b+20].copy())-Z[ids[j]]).max())
                sample_checks += 1
    assert max(diff, block_diff)<1e-11
    # Recover trial averages and profile similarities via an independent route.
    f = pd.read_csv(OUT/"trial_features.csv")
    for start in range(0,60,10):
        av = pd.DataFrame(X[:,start:start+10]).groupby([md.subject,md.trial]).mean()
        np.testing.assert_allclose(av, f[COLUMNS[start:start+10]],atol=1e-12)
    stats = pd.read_csv(OUT/"families.csv")
    for j,family in enumerate(stats.itertuples()):
        a = f[COLUMNS[10*j:10*j+10]].to_numpy().reshape(27,12,10,10)
        v = np.concatenate([a[:,:,::2].mean(2),a[:,:,1::2].mean(2)])
        v = v - v.mean(1,keepdims=True)
        R = np.mean([np.corrcoef(v[:,i,:]) for i in range(12)],axis=0)[:27,27:]
        # Check medians, ranges and variability without relying on the plot inputs.
        per_channel = np.median(a.reshape(27,120,10), axis=1)
        ratio = np.max(per_channel, axis=0)/np.min(per_channel, axis=0)
        assert np.allclose([ratio.min(),ratio.max()], [family.ratio_min, family.ratio_max])
        for values, axis, expected in [(a,2,family.repeat_cv),(np.mean(a,axis=2),0,family.person_cv)]:
            variation = np.sqrt(np.var(values, axis=axis))/np.mean(values, axis=axis)
            assert np.isclose(np.median(variation),expected)
        assert np.isclose(np.diag(R).mean(),family.within)
        assert np.isclose(R[~np.eye(27,dtype=bool)].mean(),family.across)
    return dict(checked_windows=len(md), trials=len(tr), subjects=len(S),
                independent_feature_vectors_per_pipeline=sample_checks,
                max_feature_error=float(diff), max_blocked_error=float(block_diff))


def check_metric(a, p, row):
    """Recompute using a count matrix and trial-by-class counts, independent of sklearn."""
    p = np.asarray(p,dtype=int)
    y = a.movement.to_numpy()
    assert np.isin(p,np.arange(1,13)).all()
    cm = np.bincount((y-1)*12+p-1,minlength=144).reshape(12,12)
    recall = cm.diagonal()/cm.sum(1)
    f1 = 2*cm.diagonal()/(cm.sum(1)+cm.sum(0))
    ballots = np.zeros((120,12),int)
    np.add.at(ballots,(a.trial.to_numpy()-1,p-1),1)
    used = np.flatnonzero(ballots.sum(1))
    counts = ballots[used]
    correct = (counts.argmax(1)==used//10).sum()
    ties = ((counts == counts.max(1,keepdims=True)).sum(1)>1).sum()
    assert (row.windows,row.correct,row.trials,row.correct_trials,row.ties)==(
        len(p),cm.trace(),len(used),correct,ties)
    np.testing.assert_allclose([row.accuracy,row.balanced,row.macro_f1,row.trial_accuracy],
        [cm.trace()/cm.sum(),recall.mean(),f1.mean(),correct/len(used)],rtol=0,atol=1e-12)
    return cm


def check_results():
    md = pd.read_csv(OUT/"windows.csv")
    a = pd.read_csv(OUT/"transfer_predictions.csv.gz")
    b = pd.read_csv(OUT/"curve_predictions.csv.gz")
    assert md.equals(a[md.columns]) and md[md.subject==27].reset_index(drop=True).equals(b[md.columns])
    assert np.array_equal(a.personal.notna(), md.rep.isin(MATCH))
    assert np.array_equal(a.blocked.notna(), md.rep.isin(MATCH))
    assert np.array_equal(a.part1.notna(), md.rep.isin(MATCH) & (md.subject==2))
    assert a[["fixed","nested"]].notna().all().all()
    protocol = json.loads((OUT/"protocol.json").read_text())
    assert not protocol["fixed"]["early_stopping"] and not protocol["personal_S2"]["early_stopping"]
    assert protocol["source"] == sha(Path(__file__).with_name("experiments.py"))
    for name, checksum in protocol["inputs"].items():
        assert sha((CACHE if name.endswith("npy") else OUT)/name)==checksum
    folds = pd.read_csv(OUT/"folds.csv")
    inner = pd.read_csv(OUT/"selection.csv")
    assert sorted(folds.target)==list(S)
    for r in folds.itertuples():
        donors = set(S) - {r.target}
        assert set(map(int,r.donors.split()))==donors
        assert r.training_windows == md.subject.isin(donors).sum()
        candidate = inner[inner.target==r.target]
        assert set(candidate.inner_fold)=={1,2} and len(candidate)==26*3
        for k, f in candidate.groupby("inner_fold"):
            val = set(f.validation_subject)
            fit = set(map(int,f.fit_subjects.unique().item().split()))
            assert len(fit)==len(val)==13 and not (val & fit) and fit|val==donors
            assert [sorted(fit),sorted(val)] == protocol["outer"][str(r.target)][k-1]
        score = candidate.pivot(index="validation_subject", columns="rounds",values="acc")
        assert set(score.index)==donors and list(score.columns)==protocol["stages"]
        assert score.notna().all().all() and score.mean().idxmax()==r.rounds
        if r.rounds == protocol["fixed"]["max_iter"]:
            q = a[a.subject==r.target]
            assert np.array_equal(q.fixed,q.nested)
    tab = pd.read_csv(OUT/"metrics.csv")
    matrices = pd.read_csv(OUT/"confusions.csv").set_index(["subject","model","subset"]).sort_index()
    assert len(tab) == 27*6+1 and not tab.duplicated(["subject","model","subset"]).any()
    subjects = {int(k):g for k,g in a.groupby("subject")}
    for row in tab.itertuples():
        q = subjects[row.subject]
        if row.subset=="matched":
            q = q[q.rep.isin(MATCH)]
        cm = check_metric(q,q[row.model],row)
        saved=matrices.loc[(row.subject,row.model,row.subset)].sort_values("true")
        assert np.array_equal(cm, saved[[f"p{i}" for i in range(1,13)]])
    curves = pd.read_csv(OUT/"population.csv")
    assert len(protocol["orders"])==4 and set(curves.order)==set(protocol["orders"])
    assert sorted(curves.subset.unique())==["all","matched"] and (b.subject==27).all()
    for (order,scope), g in curves.groupby(["order","subset"]):
        assert list(g.k)==list(range(1,27))
        seq = protocol["orders"][order]
        assert sorted(seq)==list(range(1,27)) and (order!="ascending" or seq==sorted(seq))
        for row in g.itertuples():
            donors = list(map(int,str(row.donors).split()))
            assert donors==seq[:row.k] and 27 not in donors
            assert md.subject.isin(donors).sum()==row.training_windows
            q = b if scope=="all" else b[b.rep.isin(MATCH)]
            check_metric(q,q[row.column],row)
        assert np.array_equal(b[g.column.iloc[-1]],subjects[27].fixed)
    assert len(curves)==len(protocol["orders"])*26*2
    return dict(outer_folds=len(folds), inner_subject_scores=len(inner),
                transfer_summaries=len(tab), curve_summaries=len(curves),
                sizes=26, orders=len(protocol["orders"]), all_checks_passed=True)


def verify(data):
    from sys import version
    result = dict(python=version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                  sklearn=sklearn.__version__, pandas=pd.__version__, **check_inputs(data), **check_results())
    (OUT/"checks.json").write_text(json.dumps(result,indent=2))
    return result
