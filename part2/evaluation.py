"""Publish held-out predictions, donor identities, inner scores and descriptive metrics."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from recordings import LABELS, MATCH, OUT, S
from endpoint import endpoint
from experiments import FIXED, PERSONAL, STAGES, orders, split_inner

METRICS = ["accuracy", "balanced", "macro_f1", "trial_accuracy"]
CLASSES = np.arange(1, 13)


def vote(p):
    # Largest number of window votes. argmax returns the smallest ID on ties.
    counts = np.bincount(p, minlength=13)[1:]
    return counts.argmax()+1, int((counts == counts.max()).sum() > 1)


def metrics(y, p, trial):
    assert np.isin(p, CLASSES).all() and np.isin(y, CLASSES).all()
    ids, starts = np.unique(trial, return_index=True)
    assert np.all(np.diff(starts) > 0)
    blocks = np.split(p, starts[1:])
    votes, ties = np.array([vote(a) for a in blocks]).T
    assert np.array_equal(np.repeat(y[starts], list(map(len, blocks))), y)
    return dict(windows=len(p), correct=int((p==y).sum()), trials=len(ids),
                correct_trials=int((votes==y[starts]).sum()), ties=int(ties.sum()),
                accuracy=accuracy_score(y, p), balanced=balanced_accuracy_score(y, p),
                macro_f1=f1_score(y, p, average="macro", labels=CLASSES, zero_division=0),
                trial_accuracy=accuracy_score(y[starts], votes))


def get_by_id(file):
    with np.load(file) as z:
        return {k:z[k] for k in z.files}


def join_ids(seq):
    return " ".join(str(int(s)) for s in seq)


def summarize(tab):
    rows = []
    for (model, subset), g in tab.groupby(["model", "subset"]):
        vals = dict(model=model, subset=subset, subjects=len(g),
                    pooled_accuracy=g.correct.sum()/g.windows.sum(),
                    trial_total=g.trials.sum(), trial_correct=g.correct_trials.sum())
        for col in METRICS:
            for stat in ("mean","std","median","min","max"):
                vals[col+"_"+stat] = g[col].agg(stat)
        rows.append(vals)
    return pd.DataFrame(rows)


def transfer(folder, md):
    selection, folds, scores, matrices, votes = [], [], [], [], []
    ledger = md.copy()
    for s in S:
        outer = get_by_id(folder/f"outer_{s:02}.npz")
        own = get_by_id(folder/f"own_{s:02}.npz")
        assert np.array_equal(outer["ids"], md.index[md.subject == s])
        assert np.array_equal(own["ids"], md.index[(md.subject == s) & md.rep.isin(MATCH)])
        assert set(outer["donors"]) == set(S)-{s} and own["donors"].tolist() == [s]
        for fold, (fit, val) in enumerate(split_inner(s), 1):
            for a in val:
                for j, n in enumerate(STAGES):
                    selection.append((s, fold, join_ids(fit), a, n, outer["cv"][a-1, j]))
        chosen = int(outer["selected"])
        assert chosen == STAGES[np.nanmean(outer["cv"], axis=0).argmax()]
        folds.append(dict(target=s, donors=join_ids(outer["donors"]), rounds=chosen,
                          training_windows=len(md)-len(outer["ids"]), tested=len(outer["ids"])))
        for source, models in [(outer, ["nested","fixed"]), (own, ["personal","blocked","part1"])]:
            idx = source["ids"]
            base = md.loc[idx]
            for name in models:
                if name == "part1" and s != 2:
                    continue
                pred = source[name]
                ledger.loc[idx, name] = pred
                count = {"nested": chosen, "part1": PERSONAL["max_iter"]}.get(name, FIXED["max_iter"])
                for scope in (["all", "matched"] if source is outer else ["matched"]):
                    take = base.rep.isin(MATCH).to_numpy() if scope == "matched" else np.ones(len(idx),bool)
                    info = base[take]
                    y = info.movement.to_numpy()
                    p = pred[take]
                    t = info.trial.to_numpy()
                    result = metrics(y,p,t)
                    scores.append(dict(subject=s, model=name, subset=scope, rounds=count, **result))
                    cm = confusion_matrix(y,p,labels=CLASSES)
                    for c, row in enumerate(cm, 1):
                        matrices.append([s, name, scope, c, LABELS[c-1], *row])
                for trial, group in base.assign(pred=pred).groupby("trial"):
                    first = group.iloc[0]
                    votes.append([s,name,trial,first.movement,first.rep,len(group),*vote(group.pred)])
    for col in ("nested","fixed","personal","blocked","part1"):
        ledger[col] = ledger[col].astype("Int8")
    ledger.to_csv(OUT/"transfer_predictions.csv.gz", index=False)
    pd.DataFrame(votes, columns=["subject","model","trial","movement","rep","windows","vote","tie"]
                 ).to_csv(OUT/"trial_votes.csv",index=False)
    pd.DataFrame(matrices, columns=["subject","model","subset","true","label"]+
                 [f"p{i}" for i in CLASSES]).to_csv(OUT/"confusions.csv", index=False)
    pd.DataFrame(selection, columns=["target","inner_fold","fit_subjects","validation_subject","rounds","acc"]
                 ).to_csv(OUT/"selection.csv",index=False)
    pd.DataFrame(folds).to_csv(OUT/"folds.csv",index=False)
    tab = pd.DataFrame(scores)
    tab.to_csv(OUT/"metrics.csv", index=False)
    summary = summarize(tab)
    summary.to_csv(OUT/"summary.csv",index=False)
    paired = tab.query("subset == 'matched'").pivot(index="subject",columns="model",values="accuracy")
    paired["personal_minus_nested"] = paired.personal - paired.nested
    paired["personal_minus_fixed"] = paired.personal - paired.fixed
    paired["blocked_minus_personal"] = paired.blocked - paired.personal
    paired.to_csv(OUT/"paired.csv")
    return tab, summary


def population(folder, md):
    separate = endpoint(folder)
    base = md[md.subject == 27]
    out, preds = [], {}
    sizes = md.groupby("subject").size()
    for label, sequence in orders().items():
        assert sorted(sequence) == list(range(1,27))
        for k in range(1, 27):
            key = f"{label}_{k:02}"
            # All orders share one independent no-CV fit at the common endpoint.
            a = get_by_id(separate if k == 26 else folder/(key+".npz"))
            assert np.array_equal(a["ids"],base.index)
            assert sorted(sequence[:k]) == a["donors"].tolist()
            preds[key] = a["fixed"]
            nfit = int(sizes.loc[sequence[:k]].sum())
            for scope in ("all", "matched"):
                take = base.rep.isin(MATCH).to_numpy() if scope=="matched" else np.ones(len(base),bool)
                data = base[take]
                result = metrics(data.movement.to_numpy(),preds[key][take],data.trial.to_numpy())
                out.append(dict(order=label,k=k,subset=scope,donors=join_ids(sequence[:k]),
                                training_windows=nfit, min_leaf_fraction=FIXED["min_samples_leaf"]/nfit,
                                column=key, **result))
    full = pd.concat([base.reset_index(drop=True), pd.DataFrame(preds)], axis=1)
    full.to_csv(OUT/"curve_predictions.csv.gz", index=False)
    curve = pd.DataFrame(out)
    curve.to_csv(OUT/"population.csv",index=False)
    order_stats = (curve[curve.order != "ascending"].groupby(["subset","k"])
                   .accuracy.agg(["mean","std","min","max"]).reset_index())
    order_stats.to_csv(OUT/"order_stats.csv",index=False)
    return curve, order_stats


def publish(folder):
    md = pd.read_csv(OUT/"windows.csv")
    assert np.array_equal(md.index, md.window)
    tab, summary = transfer(folder, md)
    curve, random = population(folder, md)
    return tab, summary, curve, random
