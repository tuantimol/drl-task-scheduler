"""Extra metrics for the paper benchmark (no retraining).

Re-evaluates the saved checkpoints on the same workloads as
``run_paper_benchmark`` and records what the original raw files lack:
latency percentiles (P50/P90/P95/P99/max), violations per SLA tier, violation
cause, queueing delay and node shares. The policy is only wrapped, so the
evaluation loop is unchanged; SLA and P95 are checked against the raw files.

    python -m hybrid_optimization.tail_metrics --workers 6
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import torch

from .run_paper_benchmark import (
    BURST, FULL, NSLA_DIR, OUT, PROPOSED_DIR, V5_DIR, V5_NORES_DIR,
    build_policy, policy_specs,
)

DIRS = {"proposed": str(PROPOSED_DIR), "nsla": str(NSLA_DIR),
        "v5": str(V5_DIR), "v5_nores": str(V5_NORES_DIR)}
TIERS = ("Gold", "Silver", "Bronze")
# scenario name -> (block, episodes, steps, drain, burst); same as the benchmark
SCENARIOS = {f"Main_{b}": (b, 30, 4080, 1.0, None) for b in FULL["blocks"]}
SCENARIOS["Severe"] = (1000, 10, 1000, 0.75, None)
SCENARIOS["Burst"] = (1000, 10, 1000, 1.0, BURST)


def _job(method, seed, scenario):
    torch.set_num_threads(1)
    from .paper_benchmark import evaluate_notebook
    block, episodes, steps, drain, burst = SCENARIOS[scenario]
    policy = build_policy(method, seed, DIRS)
    log = []

    def recorder(env, task, st):
        a = int(policy(env, task, st))
        wait = env.queue[a] * env.wait_per_task
        lat = task["exec_time"] / env.speed[a] + wait
        en = (0.004 * task["exec_time"] + 0.05) * env.energy_eff[a]
        log.append((lat, wait, en, task["deadline"], TIERS.index(task["priority"]), a))
        return a

    rows = evaluate_notebook(recorder, episodes, steps, block, drain, burst)
    data = np.array(log).reshape(episodes, steps, 6)
    out = []
    for r, d in zip(rows, data):
        lat, wait, en, dl, tier, node = d.T
        late, over = lat > dl, en > 0.35
        bad = late | over
        rec = {"Method": method, "Training_seed": seed, "Scenario": scenario,
               "Seed": r["Seed"], "SLA_Violation_pct": 100 * bad.mean(),
               "Latency_ms": lat.mean(), "Wait_ms": wait.mean(),
               "P50_ms": np.percentile(lat, 50), "P90_ms": np.percentile(lat, 90),
               "P95_ms": np.percentile(lat, 95), "P99_ms": np.percentile(lat, 99),
               "Max_ms": lat.max(), "P95_Energy_J": np.percentile(en, 95),
               "Deadline_miss_pct": 100 * late.mean(),
               "Energy_over_pct": 100 * over.mean()}
        for i, t in enumerate(TIERS):
            rec[f"{t}_Violation_pct"] = 100 * bad[tier == i].mean()
        for k in range(5):
            rec[f"Node{k}_share_pct"] = 100 * (node == k).mean()
        assert abs(rec["SLA_Violation_pct"] - r["SLA_Violation_pct"]) < 1e-9
        assert abs(rec["P95_ms"] - r["P95_Latency_ms"]) < 1e-9
        out.append(rec)
    return out


def check_against_raw(df):
    """Largest per-episode gap to the published raw files (should be ~0)."""
    raw = pd.concat([pd.read_csv(OUT / f"raw_main_{b}.csv") for b in FULL["blocks"]])
    m = df[df.Scenario.str.startswith("Main")].merge(
        raw, on=["Method", "Training_seed", "Seed"], suffixes=("", "_raw"))
    return (len(m), (m.SLA_Violation_pct - m.SLA_Violation_pct_raw).abs().max(),
            (m.P95_ms - m.P95_Latency_ms).abs().max())


def decision_time(methods, tasks=5000):
    """Single-process wall time per decision (microseconds), median of 5 runs."""
    from .paper_benchmark import evaluate_notebook
    torch.set_num_threads(1)
    rows = []
    for method, seed in methods:
        policy, meds = build_policy(method, seed, DIRS), []
        for _ in range(5):
            spent = []

            def timed(env, task, st):
                t = time.perf_counter()
                a = policy(env, task, st)
                spent.append(time.perf_counter() - t)
                return a
            evaluate_notebook(timed, 1, tasks, 1000)
            meds.append(np.median(spent) * 1e6)
        rows.append({"Method": method, "Decision_us": float(np.median(meds))})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    specs = policy_specs(FULL, DIRS)
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(_job, m, s, sc): (m, s, sc) for m, s in specs for sc in SCENARIOS}
        for i, f in enumerate(as_completed(futs), 1):
            rows.extend(f.result())
            print(f"[{i}/{len(futs)}]", *futs[f], flush=True)
    df = pd.DataFrame(rows).sort_values(["Scenario", "Method", "Training_seed", "Seed"])
    df.to_csv(OUT / "raw_tail_metrics.csv", index=False)
    print("check vs raw (rows, max SLA gap, max P95 gap):", check_against_raw(df))

    df["Group"] = df.Scenario.where(~df.Scenario.str.startswith("Main"), "Main")
    cols = [c for c in df.columns if c.endswith(("_ms", "_pct", "_J"))]
    per_seed = df.groupby(["Group", "Method", "Training_seed"])[cols].mean()
    summary = per_seed.groupby(["Group", "Method"]).agg(["mean", "std"])
    summary.columns = [c if s == "mean" else f"{c}_SD" for c, s in summary.columns]
    summary.reset_index().to_csv(OUT / "summary_tail_metrics.csv", index=False)

    first = list(dict((m, s) for m, s in reversed(specs)).items())
    decision_time(first).to_csv(OUT / "decision_time.csv", index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
