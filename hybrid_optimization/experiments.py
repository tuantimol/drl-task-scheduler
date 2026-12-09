"""Reproduce Burst and Multi-seed experiments."""

import argparse
import hashlib
import json
import subprocess
import sys
import time

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

import hybrid_optimization.evaluate as ev


ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "hybrid_optimization"
RESEARCH = PKG / "runs/reproduction"


def display(value):
    if hasattr(value, "to_string"):
        print(value.to_string())
    else:
        print(value)


def verified_inventory():

    inventory = pd.read_csv(
        PKG / "checkpoints/release_inventory.csv"
    )

    assert len(inventory) == 13

    assert not inventory.duplicated([
        "Training_seed", "Variant"
    ]).any()

    for row in inventory.itertuples():

        path = (PKG / row.Checkpoint).resolve()

        assert path.is_relative_to(
            PKG.resolve()
        )

        assert path.is_file()

        digest = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        assert digest == row.SHA256, str(path)

    return inventory


def run_burst_experiment():

    print("=" * 70)
    print("CELL 48D-1 - BURST WORKLOAD EXPERIMENT")
    print("=" * 70)

    start = time.time()
    torch.set_num_threads(1)

    output = RESEARCH / "burst_workload"
    output.mkdir(parents=True, exist_ok=True)

    assert not any(output.iterdir()), (
        "Output already exists. Do not overwrite."
    )

    branch = subprocess.check_output(
        ["git", "branch", "--show-current"],
        cwd=ROOT,
        text=True
    ).strip()

    assert branch == "optimize-hybrid"

    checkpoints = PKG / "checkpoints"

    inventory = verified_inventory()
    inventory = inventory[
        inventory["Training_seed"] == 0
    ]

    assert len(inventory) == 5

    for row in inventory.itertuples():

        path = PKG / row.Checkpoint

        digest = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        assert digest == row.SHA256

        print("[PASS] Checkpoint:", row.Variant)

    args = SimpleNamespace(
        method="all",
        checkpoint_dir=checkpoints,
        checkpoint=None
    )

    policies, metadata = ev.build_policies(args)

    assert len(policies) == 11

    workloads = ev.generate_workloads(
        7000, 10, 1000
    )

    workload_hash = hashlib.sha256(
        json.dumps(
            workloads,
            sort_keys=True,
            separators=(",", ":")
        ).encode()
    ).hexdigest()

    print("[PASS] Shared workloads generated")
    print("[OK] Methods:", len(policies))

    records = []

    # Reuse existing policy implementations

    with torch.no_grad():

        for method, policy in policies.items():

            method_start = time.time()

            print("\nEvaluating:", method)

            for scenario in ["Steady", "Burst"]:

                for episode, tasks in enumerate(workloads):

                    env = ev.CloudEnvironment()
                    env.reset()

                    base_drain = env.drain.copy()

                    st = {}

                    for step, original_task in enumerate(
                        tasks, 1
                    ):

                        task = dict(original_task)

                        if step <= 200:
                            phase = "Normal"
                        elif step <= 400:
                            phase = "Burst"
                        else:
                            phase = "Recovery"

                        factor = (
                            0.55
                            if scenario == "Burst"
                            and phase == "Burst"
                            else 1.0
                        )

                        env.drain = base_drain * factor

                        feasible = ev.feasible_actions(
                            env, task
                        )

                        action = int(
                            policy(env, task, st)
                        )

                        assert 0 <= action < env.num_nodes

                        _, outcome, _, _, _ = env.step(
                            action, task
                        )

                        latency, energy, success = outcome

                        reward = ev.compute_reward(
                            latency,
                            energy,
                            success,
                            task["priority"]
                        )

                        records.append({
                            "Method": method,
                            "Scenario": scenario,
                            "Episode": episode + 1,
                            "Seed": 7000 + episode,
                            "Step": step,
                            "Phase": phase,
                            "Drain_factor": factor,
                            "Violation": int(not success),
                            "No_Feasible": int(not feasible),
                            "Avoidable": int(
                                bool(feasible) and not success
                            ),
                            "Latency_ms": float(latency),
                            "Energy_J": float(energy),
                            "Reward": float(reward),
                            "Average_Queue": float(
                                np.mean(env.queue)
                            ),
                            "Max_Node_Queue": float(
                                np.max(env.queue)
                            ),
                            "Action": action
                        })

            print(
                "[OK] Completed in",
                round(time.time()-method_start, 2),
                "seconds"
            )

    raw = pd.DataFrame(records)

    # Verify complete experiment

    assert len(raw) == 220000

    assert not raw.duplicated([
        "Method", "Scenario", "Seed", "Step"
    ]).any()

    assert (
        raw.groupby([
            "Method", "Scenario", "Seed"
        ]).size() == 1000
    ).all()

    constrained = raw[
        ~raw["Method"].isin([
            "V0 Original DQN",
            "V1 Corrected DQN",
            "V2 Temporal Hybrid"
        ])
    ]

    assert constrained["Avoidable"].sum() == 0

    # Steady and Burst must match before disturbance

    pre = raw[raw["Step"] <= 200]

    for column in [
        "Violation", "Latency_ms", "Energy_J",
        "Average_Queue", "Action"
    ]:

        paired = pre.pivot(
            index=["Method", "Seed", "Step"],
            columns="Scenario",
            values=column
        )

        assert np.allclose(
            paired["Steady"], paired["Burst"]
        )

    print("\n[PASS] Pre-burst equivalence")
    print("[PASS] SLA constraints")
    print("[PASS] All 220000 decisions verified")

    raw.to_csv(
        output / "burst_task_raw.csv",
        index=False
    )

    # Aggregate overall and phase metrics

    def aggregate(group_columns):

        result = raw.groupby(
            group_columns,
            sort=False
        ).agg(
            Tasks=("Step", "size"),
            SLA_Violation_pct=("Violation", "mean"),
            Latency_ms=("Latency_ms", "mean"),
            Energy_J=("Energy_J", "mean"),
            Reward_per_task=("Reward", "mean"),
            Average_Queue=("Average_Queue", "mean"),
            Peak_Queue=("Average_Queue", "max"),
            Peak_Node_Queue=("Max_Node_Queue", "max"),
            Avoidable_Violation_pct=("Avoidable", "mean")
        ).reset_index()

        result["SLA_Violation_pct"] *= 100
        result["Avoidable_Violation_pct"] *= 100

        return result

    episodes = aggregate([
        "Method", "Scenario", "Seed"
    ])

    phases = aggregate([
        "Method", "Scenario", "Seed", "Phase"
    ])

    assert len(episodes) == 220
    assert len(phases) == 660

    overall = episodes.groupby([
        "Method", "Scenario"
    ]).mean(numeric_only=True).reset_index()

    phase_summary = phases.groupby([
        "Method", "Scenario", "Phase"
    ]).mean(numeric_only=True).reset_index()

    overall = overall.drop(columns="Seed")
    phase_summary = phase_summary.drop(columns="Seed")

    episodes.to_csv(
        output / "burst_episode_raw.csv",
        index=False
    )

    phases.to_csv(
        output / "burst_phase_raw.csv",
        index=False
    )

    overall.to_csv(
        output / "burst_summary.csv",
        index=False
    )

    phase_summary.to_csv(
        output / "burst_phase_summary.csv",
        index=False
    )

    # Recovery time compared with paired steady run

    recovery_records = []

    for method in policies:

        selected = raw[
            raw["Method"] == method
        ]

        for seed in range(7000, 7010):

            paired = selected[
                (selected["Seed"] == seed)
                & (selected["Step"] >= 401)
            ].pivot(
                index="Step",
                columns="Scenario",
                values="Average_Queue"
            ).sort_index()

            excess = (
                paired["Burst"] - paired["Steady"]
            ).to_numpy()

            recovered = False
            recovery_steps = np.nan

            for i in range(len(excess) - 19):

                if np.all(excess[i:i+20] <= 0.5):

                    recovered = True
                    recovery_steps = i + 1
                    break

            recovery_records.append({
                "Method": method,
                "Seed": seed,
                "Recovered": recovered,
                "Recovery_steps": recovery_steps
            })

    recovery = pd.DataFrame(recovery_records)

    recovery_summary = recovery.groupby(
        "Method"
    ).agg(
        Recovered_episodes=("Recovered", "sum"),
        Mean_recovery_steps=("Recovery_steps", "mean")
    ).reset_index()

    recovery.to_csv(
        output / "recovery_raw.csv",
        index=False
    )

    recovery_summary.to_csv(
        output / "recovery_summary.csv",
        index=False
    )

    config = {
        "methods": list(policies),
        "scenarios": ["Steady", "Burst"],
        "seeds": list(range(7000, 7010)),
        "steps": 1000,
        "burst_start": 201,
        "burst_end": 400,
        "burst_drain": 0.55,
        "recovery_tolerance": 0.5,
        "recovery_consecutive_steps": 20,
        "workload_sha256": workload_hash,
        "checkpoints": metadata
    }

    (output / "burst_config.json").write_text(
        json.dumps(config, indent=2, default=str)
    )

    print("\nOVERALL BURST RESULTS")

    display(
        overall[
            overall["Scenario"] == "Burst"
        ][[
            "Method", "SLA_Violation_pct",
            "Latency_ms", "Energy_J",
            "Reward_per_task", "Average_Queue"
        ]].round(4)
    )

    print("\nSLA BY PHASE (%)")

    display(
        phase_summary[
            phase_summary["Scenario"] == "Burst"
        ].pivot(
            index="Method",
            columns="Phase",
            values="SLA_Violation_pct"
        )[[
            "Normal", "Burst", "Recovery"
        ]].round(4)
    )

    print("\nRECOVERY SUMMARY")

    display(recovery_summary.round(4))

    print("\n" + "=" * 70)
    print("BURST WORKLOAD COMPLETED")
    print("=" * 70)

    print("Methods:", len(policies))
    print("Scenarios: 2")
    print("Task records:", len(raw))
    print("Episode records:", len(episodes))
    print("Phase records:", len(phases))
    print("Recovery records:", len(recovery))
    print("Elapsed seconds:", round(time.time()-start, 2))

    print("[OK] Raw task metrics saved")
    print("[OK] Phase metrics saved")
    print("[OK] Recovery metrics saved")
    print("[OK] No retraining performed")
    print("[OK] No source files modified")

    return raw, overall, phase_summary, recovery_summary


def evaluate_multiseed():

    repo = ROOT
    pkg = repo / "hybrid_optimization"
    research = RESEARCH

    output = research / "multi_seed/evaluation"
    output.mkdir(parents=True, exist_ok=True)

    assert not any(output.iterdir()), (
        "Output already exists. Do not overwrite."
    )

    sys.path.insert(0, str(repo))

    import hybrid_optimization.evaluate as ev

    assert subprocess.check_output(
        ["git", "branch", "--show-current"],
        cwd=repo, text=True
    ).strip() == "optimize-hybrid"

    torch.set_num_threads(1)

    start = time.time()

    print("=" * 65)
    print("CELL 48E-3 - MULTI-SEED EVALUATION")
    print("=" * 65)

    variants = {
        "V1": "v1_model.pt",
        "V2": "v2_model.pt",
        "V1-H": "v1h_model.pt",
        "V3": "v3_model.pt"
    }

    learned_methods = {
        "V1 Corrected DQN": "V1",
        "V2 Temporal Hybrid": "V2",
        "V1-H MLP + Heuristic": "V1-H",
        "V3 Hybrid + Heuristic": "V3",
        "V4 Main": "V3",
        "V4 Balanced": "V3"
    }

    controls = [
        "SLA Heuristic",
        "V4 Cost-only Control",
        "Best Cost-only"
    ]

    checkpoints = {}
    inventory = []

    released = verified_inventory().set_index([
        "Training_seed", "Variant"
    ])

    # 1. Verify all twelve checkpoints

    for seed in [0, 1, 2]:

        for variant, filename in variants.items():

            item = released.loc[(seed, variant)]
            path = pkg / item["Checkpoint"]

            assert path.is_file()

            assert hashlib.sha256(
                path.read_bytes()
            ).hexdigest() == item["SHA256"]

            weights = torch.load(
                path,
                map_location="cpu",
                weights_only=True
            )

            assert len(weights) > 0

            assert all(
                torch.isfinite(t).all().item()
                for t in weights.values()
                if torch.is_tensor(t)
            )

            digest = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

            checkpoints[(seed, variant)] = path

            inventory.append({
                "Training_seed": seed,
                "Variant": variant,
                "Checkpoint": str(path),
                "SHA256": digest
            })

            print("[PASS]", variant, "| Seed:", seed)

    assert len(inventory) == 12

    inventory_df = pd.DataFrame(inventory)

    inventory_df.to_csv(
        output / "multiseed_checkpoint_inventory.csv",
        index=False
    )

    # 2. Generate identical evaluation workloads

    workloads = ev.generate_workloads(
        8000, 10, 1000
    )

    workload_hash = hashlib.sha256(
        json.dumps(
            workloads,
            sort_keys=True,
            separators=(",", ":")
        ).encode()
    ).hexdigest()

    print("[PASS] Shared evaluation workloads")

    all_results = []
    evaluation_metadata = []

    # 3. Evaluation helper

    def run_method(method, seed, checkpoint=None):

        print("\nEvaluating:", method, "| Seed:", seed)

        args = SimpleNamespace(
            method=method,
            checkpoint_dir=pkg / "checkpoints",
            checkpoint=checkpoint
        )

        policies, metadata = ev.build_policies(args)

        with torch.no_grad():

            records = ev.evaluate_method(
                method,
                policies[method],
                workloads,
                8000,
                1.0
            )

        data = pd.DataFrame(records)

        assert len(data) == 10
        assert data["Tasks"].sum() == 10000
        assert sorted(data["Seed"]) == list(
            range(8000, 8010)
        )

        data.insert(0, "Training_seed", seed)

        all_results.append(data)

        evaluation_metadata.append({
            "Method": method,
            "Training_seed": seed,
            "Checkpoints": metadata
        })

        print(
            "[OK] SLA:",
            round(data["SLA_Violation_pct"].mean(), 4),
            "%"
        )

    # 4. Evaluate learned methods

    for seed in [0, 1, 2]:

        for method, variant in learned_methods.items():

            run_method(
                method,
                seed,
                checkpoints[(seed, variant)]
            )

    # 5. Evaluate controls once

    for method in controls:

        run_method(method, -1)

    # -1 means no training seed is applicable.

    raw = pd.concat(
        all_results, ignore_index=True
    )

    assert len(raw) == 210
    assert raw["Tasks"].sum() == 210000

    assert not raw.duplicated([
        "Method", "Training_seed", "Seed"
    ]).any()

    constrained = raw[
        ~raw["Method"].isin([
            "V1 Corrected DQN",
            "V2 Temporal Hybrid"
        ])
    ]

    assert (
        constrained["Avoidable_Violation_pct"] == 0
    ).all()

    print("[PASS] SLA constraints verified")

    # 6. Aggregate metrics by training seed

    metrics = [
        "SLA_Violation_pct",
        "Latency_ms",
        "Energy_J",
        "Reward_per_task"
    ]

    per_seed = raw.groupby([
        "Method", "Training_seed"
    ])[metrics].mean().reset_index()

    assert len(per_seed) == 21

    mean = per_seed.groupby("Method")[
        metrics
    ].mean().reset_index()

    std = per_seed.groupby("Method")[
        metrics
    ].std(ddof=1).reset_index()

    # Controls have no training-seed SD.
    # Keep their values as NaN, not zero.

    raw.to_csv(
        output / "multiseed_raw.csv",
        index=False
    )

    per_seed.to_csv(
        output / "multiseed_per_seed.csv",
        index=False
    )

    mean.to_csv(
        output / "multiseed_mean.csv",
        index=False
    )

    std.to_csv(
        output / "multiseed_std.csv",
        index=False
    )

    config = {
        "training_seeds": [0, 1, 2],
        "evaluation_seeds": list(range(8000, 8010)),
        "episodes": 10,
        "steps": 1000,
        "drain_factor": 1.0,
        "workload_sha256": workload_hash,
        "learned_methods": list(learned_methods),
        "controls": controls,
        "checkpoint_metadata": evaluation_metadata,
        "total_decisions": 210000
    }

    (output / "multiseed_config.json").write_text(
        json.dumps(config, indent=2, default=str)
    )

    print("\nMULTI-SEED RESULTS BY TRAINING SEED")

    display(per_seed.round(5))

    print("\nMULTI-SEED MEAN PERFORMANCE")

    display(mean.round(5))

    print("\nSTANDARD DEVIATION ACROSS TRAINING SEEDS")

    display(std.round(5))

    print("\n" + "=" * 65)
    print("MULTI-SEED EVALUATION COMPLETED")
    print("=" * 65)

    print("Training checkpoints:", len(inventory))
    print("Evaluation records:", len(raw))
    print("Method-seed combinations:", len(per_seed))
    print("Total decisions:", raw["Tasks"].sum())
    print("Elapsed seconds:", round(time.time()-start, 2))

    print("[OK] Shared workloads verified")
    print("[OK] Checkpoints verified")
    print("[OK] SLA constraints verified")
    print("[OK] Raw results saved")
    print("[OK] Mean and standard deviation saved")
    print("[OK] No retraining performed")
    print("[OK] No source files modified")

    return raw, per_seed, mean, std


def main():

    parser = argparse.ArgumentParser(
        description="Hybrid research experiments"
    )

    parser.add_argument(
        "--experiment",
        required=True,
        choices=["burst", "multi-seed"]
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=PKG / "runs/reproduction"
    )

    args = parser.parse_args()

    global RESEARCH

    RESEARCH = args.output_root.resolve()

    if args.experiment == "burst":
        run_burst_experiment()
    else:
        evaluate_multiseed()


if __name__ == "__main__":
    main()
