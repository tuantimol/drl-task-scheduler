"""Statistics for the notebook-benchmark runs (prespecified before test results).

Estimand: difference in mean metric between V5 and each comparator on the
notebook protocol. Replication unit: the TRAINING SEED (seed-level means over
all episodes of a block set).

* learned comparator (>= 2 seeds): Welch t-test on seed-level means
* deterministic comparator       : one-sample t-test of V5 seed means vs its value
* secondary, workload-paired     : per-episode means (averaged over seeds),
                                   paired t-test + Wilcoxon + bootstrap CI
Multiplicity: Holm within each metric across all comparators.
Outperform (prespecified): SLA violation lower with Holm p < 0.05 on the
seed-level test; latency and energy reported with a +5 % non-inferiority margin.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

V5 = "V5 Reserved Afterstate DRL"
METRICS = ["SLA_Violation_pct", "Completion_pct", "Latency_ms", "Energy_J",
           "Cumulative_Reward", "Gold_Violation_pct", "P95_Latency_ms"]
LOWER_BETTER = {"SLA_Violation_pct": True, "Completion_pct": False, "Latency_ms": True,
                "Energy_J": True, "Cumulative_Reward": False, "Gold_Violation_pct": True,
                "P95_Latency_ms": True}
TEST_METRICS = ["SLA_Violation_pct", "Completion_pct", "Latency_ms", "Energy_J",
                "Cumulative_Reward"]
NI_MARGIN = 0.05
RNG = np.random.default_rng(20261203)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def seed_level(raw):
    return raw.groupby(["Method", "Training_seed"], sort=False)[METRICS].mean().reset_index()


def describe(raw):
    sl = seed_level(raw)
    rows = []
    for m, g in sl.groupby("Method", sort=False):
        row = {"Method": m, "N_seeds": len(g),
               "N_episodes": int(raw[raw.Method == m].groupby("Training_seed").size().iloc[0])}
        for k in METRICS:
            v = g[k].to_numpy()
            row[k] = v.mean()
            row[k + "_SD"] = v.std(ddof=1) if len(v) > 1 else np.nan
            if len(v) > 1:
                h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
                row[k + "_CI95_lo"], row[k + "_CI95_hi"] = v.mean() - h, v.mean() + h
            row[k + "_best_seed"] = v.min() if LOWER_BETTER[k] else v.max()
            row[k + "_worst_seed"] = v.max() if LOWER_BETTER[k] else v.min()
        rows.append(row)
    return pd.DataFrame(rows)


def compare(raw, comparators):
    sl = seed_level(raw)
    a = sl[sl.Method == V5]
    ep_key = ["Block", "Seed"]
    a_ep = raw[raw.Method == V5].groupby(ep_key)[METRICS].mean()
    out = []
    for comp in comparators:
        b = sl[sl.Method == comp]
        b_ep = raw[raw.Method == comp].groupby(ep_key)[METRICS].mean()
        joined = a_ep.join(b_ep, lsuffix="_a", rsuffix="_b", how="inner")
        for k in TEST_METRICS:
            x, y = a[k].to_numpy(), b[k].to_numpy()
            diff = x.mean() - y.mean()
            if len(y) >= 2:
                test = "Welch t (seed-level)"
                t, p = stats.ttest_ind(x, y, equal_var=False)
                sp = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
                se = np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
                dfw = se ** 4 / ((x.var(ddof=1) / len(x)) ** 2 / (len(x) - 1)
                                 + (y.var(ddof=1) / len(y)) ** 2 / (len(y) - 1))
                lo, hi = diff + np.array([-1, 1]) * stats.t.ppf(0.975, dfw) * se
            else:
                test = "one-sample t vs fixed value"
                t, p = stats.ttest_1samp(x, y[0])
                sp = x.std(ddof=1)
                se = x.std(ddof=1) / np.sqrt(len(x))
                lo, hi = diff + np.array([-1, 1]) * stats.t.ppf(0.975, len(x) - 1) * se
            d = diff / sp if sp > 0 else np.inf * np.sign(diff)
            pe = (joined[k + "_a"] - joined[k + "_b"]).to_numpy()
            tp, pp = stats.ttest_1samp(pe, 0.0)
            try:
                pw = stats.wilcoxon(pe).pvalue
            except ValueError:
                pw = np.nan
            boots = RNG.choice(pe, size=(5000, len(pe)), replace=True).mean(1)
            better = (pe < 0) if LOWER_BETTER[k] else (pe > 0)
            out.append({
                "Comparator": comp, "Metric": k, "V5_mean": x.mean(), "Comparator_mean": y.mean(),
                "Diff": diff, "Rel_diff_pct": 100 * diff / abs(y.mean()) if y.mean() else np.nan,
                "Seed_test": test, "N_V5_seeds": len(x), "N_comp_seeds": len(y),
                "CI95_lo": lo, "CI95_hi": hi, "t": t, "p": p, "Cohen_d_signed": d,
                "Episode_N": len(pe), "Episode_paired_p": pp, "Episode_wilcoxon_p": pw,
                "Episode_boot_CI95_lo": np.percentile(boots, 2.5),
                "Episode_boot_CI95_hi": np.percentile(boots, 97.5),
                "V5_better_episode_fraction": better.mean(),
            })
    res = pd.DataFrame(out)
    res["p_holm"] = np.nan
    for k in TEST_METRICS:
        idx = res.Metric == k
        res.loc[idx, "p_holm"] = holm(res.loc[idx, "p"])
    return res


def verdicts(res):
    rows = []
    for comp, g in res.groupby("Comparator", sort=False):
        g = g.set_index("Metric")
        sla = g.loc["SLA_Violation_pct"]
        lat, en = g.loc["Latency_ms"], g.loc["Energy_J"]
        rows.append({
            "Comparator": comp,
            "SLA_diff_pp": sla.Diff, "SLA_p_holm": sla.p_holm,
            "Outperform_SLA": bool(sla.Diff < 0 and sla.p_holm < 0.05),
            "Latency_rel_pct": lat.Rel_diff_pct,
            "Latency_noninferior": bool(lat.Diff <= NI_MARGIN * lat.Comparator_mean),
            "Energy_rel_pct": en.Rel_diff_pct,
            "Energy_noninferior": bool(en.Diff <= NI_MARGIN * en.Comparator_mean),
        })
    return pd.DataFrame(rows)


def analyze(out: Path):
    out = Path(out)
    mains = sorted(out.glob("raw_main_*.csv"))
    if not mains:
        print("[analyze] no results")
        return
    main = pd.concat([pd.read_csv(p) for p in mains], ignore_index=True)
    comps = [m for m in main.Method.unique() if m != V5]
    summary = {}
    for label, raw in [("block1000", main[main.Block == 1000]), ("all_blocks", main)]:
        desc = describe(raw)
        res = compare(raw, comps)
        ver = verdicts(res)
        desc.to_csv(out / f"summary_{label}.csv", index=False)
        res.to_csv(out / f"comparisons_{label}.csv", index=False)
        ver.to_csv(out / f"verdicts_{label}.csv", index=False)
        summary[label] = {
            "outperform_SLA": ver.loc[ver.Outperform_SLA, "Comparator"].tolist(),
            "not_outperform_SLA": ver.loc[~ver.Outperform_SLA, "Comparator"].tolist(),
        }
        print(f"\n== {label}")
        print(desc[["Method", "N_seeds", "SLA_Violation_pct", "SLA_Violation_pct_SD",
                    "Latency_ms", "Energy_J", "Completion_pct", "Cumulative_Reward"]]
              .round(3).to_string(index=False))
        print(ver.round(4).to_string(index=False))
    per_block = (seed_level_block := main.groupby(["Method", "Block", "Training_seed"])
                 ["SLA_Violation_pct"].mean().groupby(["Method", "Block"]).mean().unstack())
    per_block.to_csv(out / "sla_by_block.csv")
    for tag in ("load", "burst"):
        p = out / f"raw_{tag}.csv"
        if p.exists():
            r = pd.read_csv(p)
            s = (r.groupby(["Scenario", "Method", "Training_seed"])[METRICS].mean()
                 .groupby(["Scenario", "Method"]).agg(["mean", "std"]))
            s.columns = [f"{a}_{b}" for a, b in s.columns]
            s.to_csv(out / f"summary_{tag}.csv")
    (out / "verdict_summary.json").write_text(json.dumps(summary, indent=2))
