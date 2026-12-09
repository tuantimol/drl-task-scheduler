"""Run every method many times on the notebook (paper-reproduction) benchmark.

    python -m hybrid_optimization.run_paper_benchmark --stage all            # full
    python -m hybrid_optimization.run_paper_benchmark --stage all --quick    # smoke

Stages: train -> evaluate -> analyze (analyze lives in paper_stats.py).
Resumable: finished checkpoints / result CSVs are skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import torch

PKG = Path(__file__).resolve().parent
CK = PKG / "checkpoints"
PB_CK = CK / "paper_benchmark"
OUT = PKG / "docs" / "results" / "paper_benchmark"

V5_DIR = CK / "v5_500ep"                  # seeds 0-2 already trained (500 ep)
V5_NORES_DIR = PB_CK / "v5_noreserve_500ep"
PROPOSED_DIR = PB_CK / "proposed_notebook"
NSLA_DIR = PB_CK / "drl_nsla"
PAPER_BUDGET_DIR = PB_CK / "proposed_paper_budget"   # filled by the Kaggle notebook
NSLA_BUDGET_DIR = PB_CK / "drl_nsla_paper_budget"      # filled by the Kaggle notebook

FULL = dict(proposed=range(10), nsla=range(5), v5=range(10), v5_nores=range(5),
            blocks=[1000, 1100, 1200, 1300], episodes=30, steps=4080,
            load_episodes=10, load_steps=1000, workers=6)
QUICK = dict(proposed=range(2), nsla=range(1), v5=range(2), v5_nores=range(1),
             blocks=[1000], episodes=3, steps=1000,
             load_episodes=2, load_steps=500, workers=4)

LOADS = {"Light": 1.25, "Normal": 1.0, "Heavy": 0.85, "Severe": 0.75}
BURST = (201, 400, 0.55)


# ----------------------------------------------------------------------
# Training jobs
# ----------------------------------------------------------------------

def _train_job(kind, seed, out_dir, quick):
    torch.set_num_threads(1)
    from .paper_benchmark import train_notebook_proposed
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if kind in ("proposed", "nsla"):
        eps = 20 if quick else 200
        kw = {} if kind == "proposed" else dict(prune=False, sla_state=False, reward="completion")
        agent, hist = train_notebook_proposed(seed, episodes=eps, steps_per_ep=200, **kw)
        torch.save(agent.model.state_dict(), out_dir / f"seed_{seed}.pt")
        pd.DataFrame(hist).to_csv(out_dir / f"seed_{seed}_training.csv", index=False)
    else:  # v5 / v5_nores
        from .afterstate import V5Config, save_v5, train_v5
        eps = 50 if quick else 500
        cfg = V5Config(seed=seed, episodes=eps, steps_per_episode=500, num_envs=25,
                       reserve=(kind == "v5"), reserved=[3] if kind == "v5" else [])
        net, hist = train_v5(cfg, log_every=0)
        save_v5(out_dir / f"seed_{seed}", net, cfg, None)
        pd.DataFrame(hist["episodes"]).to_csv(out_dir / f"seed_{seed}" / "training_episodes.csv",
                                              index=False)
    return kind, seed, round(time.time() - t0, 1)


def _done(kind, seed, out_dir):
    out_dir = Path(out_dir)
    if kind in ("proposed", "nsla"):
        return (out_dir / f"seed_{seed}.pt").exists()
    return (out_dir / f"seed_{seed}" / "v5_model.pt").exists()


def stage_train(cfg, quick):
    dirs = {"proposed": PROPOSED_DIR, "nsla": NSLA_DIR, "v5": V5_DIR, "v5_nores": V5_NORES_DIR}
    if quick:
        dirs = {k: PKG / "runs" / "paper_benchmark_quick" / "ck" / k for k in dirs}
    jobs = [(k, s, str(dirs[k])) for k in dirs for s in cfg[k] if not _done(k, s, dirs[k])]
    print(f"[train] {len(jobs)} jobs")
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        futs = [ex.submit(_train_job, k, s, d, quick) for k, s, d in jobs]
        for f in as_completed(futs):
            print("  trained", f.result(), flush=True)
    return dirs


# ----------------------------------------------------------------------
# Policy registry: (method, training_seed) -> policy, built inside workers
# ----------------------------------------------------------------------

def policy_specs(cfg, dirs):
    specs = [(m, -1) for m in ("FIFO", "Round Robin", "EAG", "Least Queue",
                               "SLA Heuristic", "Best Cost-only",
                               "Reservation only (ablation)")]
    specs += [("Proposed SLA-DRL (notebook)", s) for s in cfg["proposed"]]
    specs += [("DRL-NSLA", s) for s in cfg["nsla"]]
    specs += [("V5 Reserved Afterstate DRL", s) for s in cfg["v5"]]
    specs += [("V5 w/o Reservation (ablation)", s) for s in cfg["v5_nores"]]
    specs += [(m, s) for m in ("V3 Hybrid + Heuristic", "V4 Balanced") for s in (0, 1, 2)]
    specs += [("Proposed SLA-DRL (paper budget 5000x500)", int(p.stem.split("_")[1]))
              for p in sorted(Path(PAPER_BUDGET_DIR).glob("seed_*.pt"))]
    specs += [("DRL-NSLA (paper budget 5000x500)", int(p.stem.split("_")[1]))
              for p in sorted(Path(NSLA_BUDGET_DIR).glob("seed_*.pt"))]
    return specs


def build_policy(method, seed, dirs):
    from .afterstate import load_v5, make_reservation_heuristic, make_v5_policy
    from .agents import DQNAgent
    from .evaluate import build_policies
    from .paper_benchmark import NOTEBOOK_BASELINES, make_drl_policy, make_nsla_policy

    if method in NOTEBOOK_BASELINES:
        return NOTEBOOK_BASELINES[method]
    if method in ("SLA Heuristic", "Best Cost-only"):
        return build_policies(Namespace(method=method, checkpoint=None,
                                        checkpoint_dir=CK))[0][method]
    if method in ("V3 Hybrid + Heuristic", "V4 Balanced"):
        ckdir = CK if seed == 0 else CK / "multi_seed" / f"seed_{seed}"
        return build_policies(Namespace(method=method, checkpoint=None,
                                        checkpoint_dir=ckdir))[0][method]
    if method == "Reservation only (ablation)":
        return make_reservation_heuristic([3])
    if method.startswith("Proposed SLA-DRL") or method.startswith("DRL-NSLA"):
        d = {"DRL-NSLA": dirs["nsla"], "DRL-NSLA (paper budget 5000x500)": NSLA_BUDGET_DIR,
             "Proposed SLA-DRL (notebook)": dirs["proposed"]}.get(method, PAPER_BUDGET_DIR)
        agent = DQNAgent(24, 5)
        agent.model.load_state_dict(torch.load(Path(d) / f"seed_{seed}.pt",
                                               map_location="cpu", weights_only=True))
        agent.model.eval()
        agent.epsilon = 0.0
        return make_nsla_policy(agent) if method.startswith("DRL-NSLA") else make_drl_policy(agent)
    if method.startswith("V5"):
        d = dirs["v5"] if method.startswith("V5 Reserved") else dirs["v5_nores"]
        net, c = load_v5(Path(d) / f"seed_{seed}")
        return make_v5_policy(net, c)
    raise ValueError(method)


def _eval_job(method, seed, dirs, scenario, seed_start, episodes, steps, drain, burst):
    torch.set_num_threads(1)
    from .paper_benchmark import evaluate_notebook
    pol = build_policy(method, seed, dirs)
    t0 = time.time()
    rows = evaluate_notebook(pol, episodes, steps, seed_start, drain, burst)
    for r in rows:
        r.update(Method=method, Training_seed=seed, Scenario=scenario,
                 Block=seed_start, Drain=drain)
    return rows, round(time.time() - t0, 1)


def stage_evaluate(cfg, dirs, out):
    out.mkdir(parents=True, exist_ok=True)
    specs = policy_specs(cfg, dirs)
    tasks = {}
    for b in cfg["blocks"]:
        tasks[f"main_{b}"] = [("Main", b, cfg["episodes"], cfg["steps"], 1.0, None)]
    tasks["load"] = [(name, 1000, cfg["load_episodes"], cfg["load_steps"], f, None)
                     for name, f in LOADS.items()]
    tasks["burst"] = [("Burst", 1000, cfg["load_episodes"], cfg["load_steps"], 1.0, BURST),
                      ("Steady", 1000, cfg["load_episodes"], cfg["load_steps"], 1.0, None)]
    sdirs = {k: str(v) for k, v in dirs.items()}
    for tag, scen in tasks.items():
        path = out / f"raw_{tag}.csv"
        existing = pd.read_csv(path) if path.exists() else pd.DataFrame()
        have = set()
        if len(existing):
            have = set(zip(existing.Method, existing.Training_seed, existing.Scenario))
        jobs = [(m, s, *sc) for m, s in specs for sc in scen if (m, s, sc[0]) not in have]
        print(f"[evaluate:{tag}] {len(jobs)} runs", flush=True)
        if not jobs:
            continue
        rows = []
        with ProcessPoolExecutor(cfg["workers"]) as ex:
            futs = {ex.submit(_eval_job, m, s, sdirs, *sc): (m, s, sc[0]) for m, s, *sc in jobs}
            for f in as_completed(futs):
                r, sec = f.result()
                rows.extend(r)
                m, s, scn = futs[f]
                print(f"  {tag} {scn:7s} {m} seed {s}: "
                      f"SLA={pd.DataFrame(r).SLA_Violation_pct.mean():.3f}% ({sec}s)", flush=True)
        pd.concat([existing, pd.DataFrame(rows)], ignore_index=True).to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train", "evaluate", "analyze", "all"], default="all")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    cfg = dict(QUICK if args.quick else FULL)
    if args.workers:
        cfg["workers"] = args.workers
    out = PKG / "runs" / "paper_benchmark_quick" / "results" if args.quick else OUT
    dirs = {"proposed": PROPOSED_DIR, "nsla": NSLA_DIR, "v5": V5_DIR, "v5_nores": V5_NORES_DIR}
    if args.quick:
        dirs = {k: PKG / "runs" / "paper_benchmark_quick" / "ck" / k for k in dirs}
    if args.stage in ("train", "all"):
        stage_train(cfg, args.quick)
    if args.stage in ("evaluate", "all"):
        stage_evaluate(cfg, dirs, out)
        (out / "config.json").write_text(json.dumps({
            "protocol": "DRL_SLA_Task_Scheduler_Notebook_fixed (2).ipynb evaluate(): "
                        "random/np seed = block + episode, tasks generated inline",
            "blocks": cfg["blocks"], "episodes": cfg["episodes"], "steps": cfg["steps"],
            "load": {k: v for k, v in LOADS.items()}, "burst": BURST,
            "load_episodes": cfg["load_episodes"], "load_steps": cfg["load_steps"],
            "training_seeds": {k: list(cfg[k]) for k in ("proposed", "nsla", "v5", "v5_nores")},
            "v5_tuning_seeds": "9000-9005 (disjoint from all blocks)",
        }, indent=2))
    if args.stage in ("analyze", "all"):
        from .paper_stats import analyze
        analyze(out)


if __name__ == "__main__":
    main()
