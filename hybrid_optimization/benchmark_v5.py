"""Benchmark V5 against the released baselines with the original protocols.

    python -m hybrid_optimization.benchmark_v5 --output hybrid_optimization/docs/results/v5

Protocols (identical seeds/workloads to docs/RESEARCH_RESULTS.md):
  final     : 30 episodes x 4080 tasks, seeds 5000-5029, drain 1.0
  load      : 10 x 1000, seeds 6000-6009, drain 1.25 / 1.0 / 0.85 / 0.75
  burst     : 10 x 1000, seeds 7000-7009, drain x0.55 on steps 201-400
  multiseed : 10 x 1000, seeds 8000-8009, training seeds 0/1/2

V5 hyper-parameters and the reserved set were fixed on validation seeds
9000-9005 before any of these runs.
"""

import argparse
import json
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from .afterstate import intrinsic_infeasible, load_v5, make_reservation_heuristic, make_v5_policy
from .environment import CloudEnvironment, compute_reward
from .evaluate import build_policies, evaluate_method, generate_workloads
from .policies import feasible_actions

PKG = Path(__file__).resolve().parent
CKPT = PKG / "checkpoints"

BASELINES = [
    "SLA Heuristic",
    "Best Cost-only",
    "V1 Corrected DQN",
    "V3 Hybrid + Heuristic",
    "V4 Balanced",
]
V5_NAME = "V5 Reserved Afterstate DRL"
KEY = ["SLA_Violation_pct", "Latency_ms", "Energy_J", "Gold_Violation_pct",
       "Reward_per_task", "Avoidable_Violation_pct", "No_Feasible_pct",
       "P95_Latency_ms", "Average_Queue"]


def baseline_policies(seed=0):
    ckdir = CKPT if seed == 0 else CKPT / "multi_seed" / f"seed_{seed}"
    names = BASELINES if seed == 0 else [
        m for m in BASELINES if m not in ("SLA Heuristic", "Best Cost-only")
    ]
    out = {}
    for m in names:
        pols, _ = build_policies(Namespace(method=m, checkpoint=None,
                                           checkpoint_dir=ckdir))
        out[m] = pols[m]
    return out


def v5_policies():
    pols = {}
    for s in (0, 1, 2):
        net, cfg = load_v5(CKPT / "v5" / f"seed_{s}")
        pols[(V5_NAME, s)] = make_v5_policy(net, cfg)
    return pols


def all_policies():
    """{(method, training_seed): policy}; -1 = no training seed."""
    pols = {(m, -1 if m in ("SLA Heuristic", "Best Cost-only") else 0): p
            for m, p in baseline_policies(0).items()}
    pols[("Reservation Heuristic (ablation, no learning)", -1)] = \
        make_reservation_heuristic([3])
    net, cfg = load_v5(CKPT / "v5_ablation_noreserve" / "seed_0")
    pols[("V5 w/o Reservation (ablation)", 0)] = make_v5_policy(net, cfg)
    pols.update(v5_policies())
    return pols


def floor_pct(workloads):
    flags = [bool(intrinsic_infeasible(t["exec_time"], t["deadline"]))
             for tasks in workloads for t in tasks]
    return 100.0 * float(np.mean(flags))


def run_standard(pols, seed_start, episodes, steps, drain, label):
    wl = generate_workloads(seed_start, episodes, steps)
    rows = []
    for (m, ts), pol in pols.items():
        t0 = time.time()
        for r in evaluate_method(m, pol, wl, seed_start, drain):
            r["Training_seed"] = ts
            r["Scenario"] = label
            r["Drain_factor"] = drain
            rows.append(r)
        print(f"  [{label}] {m} (seed {ts}) {time.time() - t0:.1f}s", flush=True)
    return pd.DataFrame(rows), floor_pct(wl)


def run_burst(pols):
    wl = generate_workloads(7000, 10, 1000)
    rows = []
    for (m, ts), pol in pols.items():
        for ep, tasks in enumerate(wl):
            env = CloudEnvironment()
            env.reset()
            base = env.drain.copy()
            st = {}
            agg = {"v": 0, "lat": [], "en": [], "rw": [], "q": [], "avoid": 0}
            for step, t in enumerate(tasks, 1):
                task = dict(t)
                env.drain = base * (0.55 if 200 < step <= 400 else 1.0)
                feas = feasible_actions(env, task)
                a = int(pol(env, task, st))
                _, (lat, en, ok), _, _, _ = env.step(a, task)
                agg["v"] += 1 - ok
                agg["avoid"] += int(bool(feas) and not ok)
                agg["lat"].append(lat)
                agg["en"].append(en)
                agg["rw"].append(compute_reward(lat, en, ok, task["priority"]))
                agg["q"].append(float(np.mean(env.queue)))
            rows.append({
                "Method": m, "Training_seed": ts, "Seed": 7000 + ep,
                "SLA_Violation_pct": 100.0 * agg["v"] / len(tasks),
                "Latency_ms": float(np.mean(agg["lat"])),
                "Energy_J": float(np.mean(agg["en"])),
                "Reward_per_task": float(np.mean(agg["rw"])),
                "Average_Queue": float(np.mean(agg["q"])),
                "Peak_Queue": float(np.max(agg["q"])),
                "Avoidable_Violation_pct": 100.0 * agg["avoid"] / len(tasks),
            })
        print(f"  [burst] {m} (seed {ts})", flush=True)
    return pd.DataFrame(rows), floor_pct(wl)


def summarize(raw, by=("Method",), metrics=KEY):
    metrics = [m for m in metrics if m in raw.columns]
    # average over episodes for each training seed, then across seeds
    per_seed = raw.groupby(list(by) + ["Training_seed"], sort=False)[metrics].mean()
    mean = per_seed.groupby(list(by), sort=False).mean()
    sd = per_seed.groupby(list(by), sort=False).std(ddof=1)
    n = per_seed.groupby(list(by), sort=False).size().rename("N_training_seeds")
    return mean.join(n), sd, per_seed


def paired(raw, a, b, metrics, by_seed=False):
    """Episode-paired comparison method a vs b (b - a < 0 means a better)."""
    out = []
    A = raw[raw.Method == a].groupby("Seed")[metrics].mean()
    B = raw[raw.Method == b].groupby("Seed")[metrics].mean()
    for m in metrics:
        diff = (A[m] - B[m]).dropna()
        ci = stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(),
                              scale=stats.sem(diff))
        p = stats.ttest_1samp(diff, 0.0).pvalue
        out.append({"Method": a, "Baseline": b, "Metric": m,
                    "N_episodes": len(diff), "Mean_diff": diff.mean(),
                    "CI95_lower": ci[0], "CI95_upper": ci[1],
                    "p_value": p, "Method_better_fraction": float((diff < 0).mean())})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=PKG / "docs" / "results" / "v5")
    ap.add_argument("--only", nargs="*", default=["final", "load", "burst", "multiseed"])
    args = ap.parse_args()
    torch.set_num_threads(1)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    pols = all_policies()
    floors = {}

    if "final" in args.only:
        print("Final Test")
        raw, floors["final"] = run_standard(pols, 5000, 30, 4080, 1.0, "Final")
        raw.to_csv(out / "final_raw.csv", index=False)
        mean, sd, per_seed = summarize(raw)
        mean.to_csv(out / "final_summary.csv")
        sd.to_csv(out / "final_training_seed_sd.csv")
        per_seed.to_csv(out / "final_per_training_seed.csv")
        comp = []
        for base in BASELINES:
            comp += paired(raw, V5_NAME, base,
                           ["SLA_Violation_pct", "Latency_ms", "Energy_J",
                            "Gold_Violation_pct"])
        pd.DataFrame(comp).to_csv(out / "final_paired_v5_vs_baselines.csv", index=False)
        print(mean[["SLA_Violation_pct", "Latency_ms", "Energy_J",
                    "Gold_Violation_pct"]].round(3).to_string())

    if "load" in args.only:
        print("Load sensitivity")
        frames = []
        for name, f in [("Light", 1.25), ("Normal", 1.0), ("Heavy", 0.85), ("Severe", 0.75)]:
            raw, floors[f"load_{name}"] = run_standard(pols, 6000, 10, 1000, f, name)
            frames.append(raw)
        raw = pd.concat(frames)
        raw.to_csv(out / "load_raw.csv", index=False)
        mean, sd, _ = summarize(raw, by=("Scenario", "Method"))
        mean.to_csv(out / "load_summary.csv")
        sd.to_csv(out / "load_training_seed_sd.csv")

    if "burst" in args.only:
        print("Burst workload")
        raw, floors["burst"] = run_burst(pols)
        raw.to_csv(out / "burst_raw.csv", index=False)
        mean, sd, _ = summarize(raw, metrics=["SLA_Violation_pct", "Latency_ms",
                                              "Energy_J", "Reward_per_task",
                                              "Average_Queue", "Peak_Queue",
                                              "Avoidable_Violation_pct"])
        mean.to_csv(out / "burst_summary.csv")
        sd.to_csv(out / "burst_training_seed_sd.csv")

    if "multiseed" in args.only:
        print("Multi-seed")
        ms = {k: v for k, v in pols.items() if k[0] in (
            "SLA Heuristic", "Best Cost-only", V5_NAME)}
        for s in (0, 1, 2):
            for m, p in baseline_policies(s).items():
                if m not in ("SLA Heuristic", "Best Cost-only"):
                    ms[(m, s)] = p
        raw, floors["multiseed"] = run_standard(ms, 8000, 10, 1000, 1.0, "MultiSeed")
        raw.to_csv(out / "multiseed_raw.csv", index=False)
        mean, sd, per_seed = summarize(raw)
        mean.to_csv(out / "multiseed_mean.csv")
        sd.to_csv(out / "multiseed_training_seed_sd.csv")
        per_seed.to_csv(out / "multiseed_per_seed.csv")

    prev = {}
    fp = out / "intrinsic_floor.json"
    if fp.exists():
        prev = json.loads(fp.read_text())
    prev.update(floors)
    fp.write_text(json.dumps(prev, indent=2))
    print("Intrinsic infeasibility floor (%):", prev)


if __name__ == "__main__":
    main()
