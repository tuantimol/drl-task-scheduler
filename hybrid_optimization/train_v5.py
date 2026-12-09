"""Train V5 (Scarcity-Reserved Afterstate DRL).

Example (from the repository root):

    python -m hybrid_optimization.train_v5 --seed 0 \
        --output hybrid_optimization/checkpoints/v5/seed_0

The reserved-node set is chosen on VALIDATION workloads
(seeds 9000-9005), never on the test seeds used in the benchmark
(5000-5029, 6000-6009, 7000-7009, 8000-8009).
"""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch

from .afterstate import (
    V5Config,
    make_reservation_heuristic,
    save_v5,
    scarcity_profile,
    train_v5,
)
from .evaluate import evaluate_method, generate_workloads

VALIDATION_SEED_START = 9000
VALIDATION_EPISODES = 6
VALIDATION_STEPS = 2000


def select_reserved_set(threshold=0.005, log=print):
    """Candidates = nodes that are sometimes the unique feasible node.
    Choose the subset with the lowest validation SLA violation using the
    (learning-free) reservation heuristic."""
    profile = scarcity_profile()
    candidates = [
        i for i, p in enumerate(profile["unique_feasible_prob"])
        if p > threshold
    ]
    workloads = generate_workloads(
        VALIDATION_SEED_START, VALIDATION_EPISODES, VALIDATION_STEPS
    )
    trials = []
    for k in range(len(candidates) + 1):
        for subset in itertools.combinations(candidates, k):
            rows = evaluate_method(
                "reserve", make_reservation_heuristic(list(subset)),
                workloads, VALIDATION_SEED_START, 1.0,
            )
            sla = float(np.mean([r["SLA_Violation_pct"] for r in rows]))
            lat = float(np.mean([r["Latency_ms"] for r in rows]))
            trials.append({"reserved": list(subset), "val_sla": sla,
                           "val_latency": lat})
            log(f"  reserved={list(subset)}  val SLA={sla:.3f}%  "
                f"latency={lat:.2f} ms")
    best = min(trials, key=lambda t: (t["val_sla"], t["val_latency"]))
    return best["reserved"], {"profile": profile, "candidates": candidates,
                              "trials": trials}


def main():
    parser = argparse.ArgumentParser(description="Train V5 afterstate DRL.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=15_000)
    parser.add_argument("--episodes", type=int, default=0,
                        help="episode mode: total training episodes")
    parser.add_argument("--steps-per-episode", type=int, default=500)
    parser.add_argument("--num-envs", type=int, default=None,
                        help="parallel envs (default 256; 25 in episode mode)")
    parser.add_argument("--reservation-price", type=float, default=0.1,
                        help="soft reservation price; negative = hard mask")
    parser.add_argument("--no-reserve", action="store_true",
                        help="ablation: disable reservation entirely")
    parser.add_argument("--reserved", type=int, nargs="*", default=None,
                        help="skip validation selection and use these nodes")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    out = args.output
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out}")

    selection = None
    if args.no_reserve:
        reserved = []
    elif args.reserved is not None:
        reserved = list(args.reserved)
    else:
        print("Selecting reserved nodes on validation workloads...")
        reserved, selection = select_reserved_set()
    print("Reserved nodes:", reserved)

    cfg = V5Config(
        seed=args.seed,
        iterations=args.iterations,
        episodes=args.episodes,
        steps_per_episode=args.steps_per_episode,
        num_envs=(args.num_envs or (25 if args.episodes else 256)),
        reserve=bool(reserved),
        reserved=reserved,
        reservation_price=(None if args.reservation_price < 0
                           else args.reservation_price),
    )
    t0 = time.time()
    net, history = train_v5(cfg, log_every=1000)
    save_v5(out, net, cfg, history)
    if isinstance(history, dict):
        import pandas as pd
        pd.DataFrame(history["episodes"]).to_csv(
            out / "training_episodes.csv", index=False)
    if selection is not None:
        (out / "v5_reserved_selection.json").write_text(
            json.dumps(selection, indent=2)
        )
    print(f"Saved to {out}  ({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()
