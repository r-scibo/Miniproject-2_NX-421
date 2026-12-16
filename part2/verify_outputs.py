"""Cross-check supporting displays against the complete prediction archive."""
import json
import numpy as np
import pandas as pd

from recordings import OUT, FIG, ROOT, MATCH, S, sha
from evaluation import METRICS


def verify_plots():
    common = pd.read_csv(OUT/"figure_data.csv")
    data = pd.read_csv(OUT/"transfer_predictions.csv.gz")
    def same(panel, series, x, y):
        part = common[(common.panel==panel) & (common.series==series)]
        assert list(part.x)==list(map(str,x))
        np.testing.assert_allclose(part.value,y,rtol=0,atol=1e-10)
    feats = pd.read_csv(OUT/"families.csv")
    for col in ["within","across"]:
        same("A",col,feats.feature,feats[col])
    m = data[data.rep.isin(MATCH)]
    s2 = m[m.subject==2]
    cm = pd.crosstab(s2.movement,s2.nested,normalize="index").reindex(
        columns=np.arange(1,13),fill_value=0)
    for i in range(1,13):
        same("B",f"true_{i}",range(1,13),100*cm.loc[i])
    for model in ("personal","nested"):
        correct = (m[model]==m.movement).groupby(m.subject).mean()
        same("C",model,S,100*correct)
    c = pd.read_csv(OUT/"curve_predictions.csv.gz")
    c = c[c.rep.isin(MATCH)]
    seq, rand = [], []
    for k in range(1,27):
        seq.append(100*(c[f"ascending_{k:02}"]==c.movement).mean())
        cols = [name for name in c if name.startswith('seed_') and name.endswith(f"_{k:02}")]
        rand.append(100*c[cols].eq(c.movement,axis=0).mean(0).values)
    same("D","ascending",range(1,27),seq)
    for stat in ["min","max","mean"]:
        same("D",stat,range(1,27),getattr(np,stat)(rand,axis=1))
    return int(len(common))


def verify_aggregates():
    a=pd.read_csv(OUT/"metrics.csv")
    b=pd.read_csv(OUT/"summary.csv")
    for row in b.itertuples():
        t=a[(a.model==row.model) & (a.subset==row.subset)]
        assert len(t)==row.subjects
        assert np.isclose(t.correct.sum()/t.windows.sum(),row.pooled_accuracy)
        for key in METRICS:
            for name in ("mean","median","min","max","std"):
                if len(t)==1 and name=="std":
                    continue
                value=getattr(np,name)(t[key].to_numpy(),**({"ddof":1} if name=="std" else {}))
                assert np.isclose(value,getattr(row,key+"_"+name))
    return int(len(b))


def verify_associations():
    from scipy.stats import spearmanr
    truth = pd.read_csv(OUT/"transfer_predictions.csv.gz")
    correct = (truth.movement == truth.nested).groupby(truth.subject).mean()
    pairs = pd.read_csv(OUT/"pairs.csv")
    values = pd.read_csv(OUT/"association.csv")
    for row in values.itertuples():
        f = pairs[pairs.feature==row.feature]
        assert len(f)==351 and row.subjects==27
        means = [f.loc[(f.s1==s)|(f.s2==s),"r"].mean() for s in S]
        assert np.isclose(spearmanr(means,correct).statistic,row.spearman)
        assert np.isclose(np.corrcoef(means,correct)[0,1],row.pearson)
    assert len(values)==6
    return len(values)


def evidence():
    audit = dict(figure_values=verify_plots(),metric_groups=verify_aggregates(),
                 profile_associations=verify_associations())
    files = list(OUT.glob("*.csv*"))+[OUT/"checks.json",OUT/"protocol.json"]+list(FIG.glob("Part2*.pdf"))
    audit["sha256"]={path.relative_to(ROOT).as_posix():sha(path) for path in sorted(files)}
    (OUT/"evidence.json").write_text(json.dumps(audit,indent=2),encoding="utf8")
    return {k:v for k,v in audit.items() if k!="sha256"}
