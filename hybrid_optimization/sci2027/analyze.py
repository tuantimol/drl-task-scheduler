"""Tables and statistics for the paper: python -m hybrid_optimization.sci2027.analyze

Replication unit = training seed (mean over all test episodes). Learned
comparator: Welch t-test; deterministic comparator: one-sample t-test.
Holm correction across comparators, separately per scenario.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ..paper_stats import holm

OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "sci2027"
METRICS = ["SLA", "Avoidable", "Floor", "Latency", "P50", "P95", "P99", "Energy", "Gold",
           "Silver", "Bronze"]


def load(out=OUT):
    df = pd.concat([pd.read_csv(p) for p in sorted((out / "raw").glob("*.csv"))], ignore_index=True)
    key = ["Cluster", "Method", "TrainSeed", "Scenario", "Seed"]
    assert not df.duplicated(key).any(), "duplicated episodes"
    # every method must have faced the same tasks: identical floor per episode
    assert (df.groupby(["Cluster", "Scenario", "Seed"]).Floor.nunique() == 1).all()
    n = df.groupby(["Cluster", "Scenario", "Method", "TrainSeed"]).size()
    assert n.nunique() == 1, n.value_counts()
    return df


def seed_level(df):
    return df.groupby(["Cluster", "Scenario", "Method", "TrainSeed"])[METRICS].mean().reset_index()


def compare(sl, ours="proposed"):
    rows = []
    for (c, sc), g in sl.groupby(["Cluster", "Scenario"]):
        for metric in ("SLA", "Latency", "Energy"):
            x = g[g.Method == ours][metric].to_numpy()
            block = []
            for m, h in g[g.Method != ours].groupby("Method"):
                y = h[metric].to_numpy()
                diff = x.mean() - y.mean()
                vx, vy = x.var(ddof=1) / len(x), (y.var(ddof=1) / len(y) if len(y) > 1 else 0.0)
                se = np.sqrt(vx + vy)
                if len(y) > 1:
                    p = stats.ttest_ind(x, y, equal_var=False).pvalue
                    dof = se ** 4 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
                else:
                    p, dof = stats.ttest_1samp(x, y[0]).pvalue, len(x) - 1
                h95 = stats.t.ppf(0.975, dof) * se
                block.append(dict(Cluster=c, Scenario=sc, Metric=metric, Comparator=m, Ours=x.mean(),
                                  Theirs=y.mean(), Diff=diff, lo=diff - h95, hi=diff + h95, p=p))
            for r, ph in zip(block, holm([r["p"] for r in block])):
                rows.append({**r, "p_holm": ph})
    return pd.DataFrame(rows)


def main(out=OUT):
    df = load(out)
    sl = seed_level(df)
    s = sl.groupby(["Cluster", "Scenario", "Method"])[METRICS].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s["n"] = sl.groupby(["Cluster", "Scenario", "Method"]).size()
    s.to_csv(out / "summary.csv")
    cmp = compare(sl)
    cmp.to_csv(out / "comparisons.csv", index=False)
    df[(df.Cluster == "base") & (df.Scenario == "Main")].groupby(["Method", "Block"])[
        ["SLA", "Floor"]].mean().unstack().to_csv(out / "blocks.csv")
    pd.set_option("display.width", 200)
    show = ["SLA_mean", "SLA_std", "Avoidable_mean", "Latency_mean", "P95_mean", "P99_mean",
            "Energy_mean", "n"]
    for (c, sc), g in s.reset_index().groupby(["Cluster", "Scenario"]):
        print(f"\n== {c} / {sc}")
        print(g.set_index("Method")[show].sort_values("SLA_mean").round(4).to_string())
    m = cmp[(cmp.Cluster == "base") & cmp.Scenario.isin(["Main", "Severe", "Burst"])
            & (cmp.Metric == "SLA")]
    print(m.round(4).to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)
