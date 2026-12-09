import argparse
import csv
import json
import random
import time
import hashlib

from pathlib import Path

import numpy as np
import torch

from .environment import (
    CloudEnvironment,
    compute_reward,
    valid_actions_for
)

from .agents import (
    DQNAgent,
    CorrectedDQNAgent,
    StateHistory,
    TemporalHybridAgent
)

from .policies import (
    get_node_metrics,
    feasible_actions,
    heuristic_fallback,
    hybrid_valid_actions,
    fusion_select,
    make_energy_aware_policy
)


PACKAGE_DIR = Path(__file__).resolve().parent

METHODS = (
    "SLA Heuristic",
    "V0 Original DQN",
    "V1 Corrected DQN",
    "V2 Temporal Hybrid",
    "V1-H MLP + Heuristic",
    "V3 Hybrid + Heuristic",
    "V4 Main",
    "V4 Energy",
    "V4 Balanced",
    "V4 Cost-only Control",
    "Best Cost-only"
)


CHECKPOINT_FILES = {

    "V0": "v0_model.pt",
    "V1": "v1_model.pt",
    "V2": "v2_model.pt",
    "V1-H": "v1h_model.pt",
    "V3": "v3_model.pt"

}


V4_CONFIGS = {

    "V4 Main": {
        "alpha": 0.20,
        "w_latency": 0.30,
        "w_energy": 0.60,
        "w_queue": 0.10
    },

    "V4 Energy": {
        "alpha": 0.20,
        "w_latency": 0.20,
        "w_energy": 0.70,
        "w_queue": 0.10
    },

    "V4 Balanced": {
        "alpha": 0.05,
        "w_latency": 0.40,
        "w_energy": 0.50,
        "w_queue": 0.10
    },

    "V4 Cost-only Control": {
        "alpha": 0.0,
        "w_latency": 0.30,
        "w_energy": 0.60,
        "w_queue": 0.10
    },

    "Best Cost-only": {
        "alpha": 0.0,
        "w_latency": 0.40,
        "w_energy": 0.50,
        "w_queue": 0.10
    }

}


def sha256_file(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def generate_workloads(seed_start, episodes, steps):

    workloads = []

    for episode in range(episodes):

        seed = seed_start + episode

        random.seed(seed)
        np.random.seed(seed)

        env = CloudEnvironment()

        tasks = [
            env.generate_task()
            for _ in range(steps)
        ]

        workloads.append(tasks)

    return workloads


def create_agent(variant):

    if variant == "V0":

        return DQNAgent(24, 5)

    if variant in ("V1", "V1-H"):

        return CorrectedDQNAgent(24, 5)

    return TemporalHybridAgent(
        state_size=24,
        action_size=5,
        seq_len=8,
        device="cpu"
    )


def load_agent(
    variant,
    checkpoint_dir,
    custom_checkpoint=None
):

    if custom_checkpoint is not None:

        path = Path(custom_checkpoint)

    else:

        path = (
            Path(checkpoint_dir)
            / CHECKPOINT_FILES[variant]
        )

    if not path.is_file():

        raise FileNotFoundError(
            f"Missing checkpoint for {variant}: {path}"
        )

    agent = create_agent(variant)

    state_dict = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    agent.model.load_state_dict(state_dict)

    agent.model.eval()
    agent.epsilon = 0.0

    metadata = {

        "variant": variant,
        "checkpoint": str(path.resolve()),
        "sha256": sha256_file(path)

    }

    return agent, metadata


def sla_heuristic_policy(env, task, st):

    latencies, energies, risks = get_node_metrics(
        env, task
    )

    feasible = feasible_actions(env, task)

    if feasible:

        scores = (

            latencies / task["deadline"]

            + energies / env.energy_limit

        )

        return int(
            min(
                feasible,
                key=lambda node: (
                    scores[node], node
                )
            )
        )

    scores = (

        np.maximum(
            0.0,
            latencies / task["deadline"] - 1.0
        )

        + np.maximum(
            0.0,
            energies / env.energy_limit - 1.0
        )

    )

    return int(np.argmin(scores))


def make_dqn_policy(agent, variant):

    temporal = variant in ("V2", "V3")

    constrained = variant in ("V1-H", "V3")

    def policy(env, task, st):

        state = env.observe(task)

        if temporal:

            if "history" not in st:

                st["history"] = StateHistory(8, 24)

                state = st["history"].reset(state)

            else:

                state = st["history"].append(state)

        if constrained:

            valid = hybrid_valid_actions(
                env, task
            )

        else:

            valid = valid_actions_for(
                env, task
            )

        if constrained and len(valid) == 1:

            return int(valid[0])

        return int(
            agent.act(
                state,
                valid,
                greedy=True
            )
        )

    return policy


def make_cost_only_policy(config):

    def policy(env, task, st):

        q_values = np.zeros(
            env.num_nodes,
            dtype=np.float64
        )

        return fusion_select(
            env,
            task,
            q_values,
            alpha=0.0,
            w_latency=config["w_latency"],
            w_energy=config["w_energy"],
            w_queue=config["w_queue"]
        )

    return policy


def build_policies(args):

    selected = (

        list(METHODS)

        if args.method == "all"

        else [args.method]

    )

    policies = {}
    checkpoint_metadata = {}
    cache = {}

    method_variants = {

        "V0 Original DQN": "V0",
        "V1 Corrected DQN": "V1",
        "V2 Temporal Hybrid": "V2",
        "V1-H MLP + Heuristic": "V1-H",
        "V3 Hybrid + Heuristic": "V3"

    }

    if args.checkpoint is not None:

        if args.method == "all":

            raise ValueError(
                "--checkpoint requires one method."
            )

        if args.method == "SLA Heuristic":

            raise ValueError(
                "SLA Heuristic needs no checkpoint."
            )

        if (

            args.method in V4_CONFIGS

            and V4_CONFIGS[args.method]["alpha"] == 0

        ):

            raise ValueError(
                "Cost-only methods need no checkpoint."
            )

    def get_agent(variant):

        if variant not in cache:

            agent, metadata = load_agent(
                variant,
                args.checkpoint_dir,
                args.checkpoint
            )

            cache[variant] = agent

            checkpoint_metadata[variant] = metadata

        return cache[variant]

    for method in selected:

        if method == "SLA Heuristic":

            policies[method] = sla_heuristic_policy

        elif method in method_variants:

            variant = method_variants[method]

            agent = get_agent(variant)

            policies[method] = make_dqn_policy(
                agent, variant
            )

        elif method in V4_CONFIGS:

            config = V4_CONFIGS[method]

            if config["alpha"] == 0:

                policies[method] = (
                    make_cost_only_policy(config)
                )

            else:

                agent = get_agent("V3")

                policies[method] = (
                    make_energy_aware_policy(
                        agent, config
                    )
                )

        else:

            raise ValueError(
                f"Unknown method: {method}"
            )

    return policies, checkpoint_metadata


def evaluate_method(
    name,
    policy,
    workloads,
    seed_start,
    drain_factor
):

    records = []

    for episode, tasks in enumerate(workloads):

        env = CloudEnvironment()

        env.reset()

        env.drain = (
            env.drain.copy()
            * drain_factor
        )

        st = {}

        violations = 0
        no_feasible = 0
        avoidable = 0

        latencies = []
        energies = []
        rewards = []
        queues = []

        action_counts = np.zeros(
            env.num_nodes,
            dtype=np.int64
        )

        tier_total = {
            "Gold": 0,
            "Silver": 0,
            "Bronze": 0
        }

        tier_violations = {
            "Gold": 0,
            "Silver": 0,
            "Bronze": 0
        }

        for original_task in tasks:

            task = dict(original_task)

            feasible = feasible_actions(
                env, task
            )

            action = int(
                policy(env, task, st)
            )

            if not 0 <= action < env.num_nodes:

                raise ValueError(
                    f"Invalid action: {action}"
                )

            _, outcome, _, _, _ = env.step(
                action, task
            )

            latency, energy, success = outcome

            reward = compute_reward(
                latency,
                energy,
                success,
                task["priority"]
            )

            violation = int(not success)

            violations += violation

            no_feasible += int(not feasible)

            avoidable += int(
                bool(feasible) and not success
            )

            latencies.append(float(latency))
            energies.append(float(energy))
            rewards.append(float(reward))

            queues.append(
                float(np.mean(env.queue))
            )

            action_counts[action] += 1

            tier = task["priority"]

            tier_total[tier] += 1
            tier_violations[tier] += violation

        count = len(tasks)

        row = {

            "Method": name,

            "Episode": episode + 1,

            "Seed": seed_start + episode,

            "Tasks": count,

            "SLA_Violation_pct":
                100.0 * violations / count,

            "SLA_Success_pct":
                100.0 * (count - violations) / count,

            "Latency_ms":
                float(np.mean(latencies)),

            "P95_Latency_ms":
                float(np.percentile(latencies, 95)),

            "P99_Latency_ms":
                float(np.percentile(latencies, 99)),

            "Energy_J":
                float(np.mean(energies)),

            "Reward_total":
                float(np.sum(rewards)),

            "Reward_per_task":
                float(np.mean(rewards)),

            "No_Feasible_pct":
                100.0 * no_feasible / count,

            "Avoidable_Violation_pct":
                100.0 * avoidable / count,

            "Cloud_Selection_pct":
                100.0 * action_counts[-1] / count,

            "Average_Queue":
                float(np.mean(queues))

        }

        for tier in ("Gold", "Silver", "Bronze"):

            row[f"{tier}_Violation_pct"] = (

                100.0
                * tier_violations[tier]
                / tier_total[tier]

                if tier_total[tier]

                else float("nan")

            )

        for node in range(env.num_nodes):

            row[f"Node{node}_Tasks"] = int(
                action_counts[node]
            )

        assert sum(action_counts) == count

        records.append(row)

    return records


def write_csv(path, rows):

    if not rows:

        raise ValueError("No evaluation records.")

    with Path(path).open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def summarize(records, methods):

    excluded = {
        "Method",
        "Episode",
        "Seed"
    }

    metrics = [

        key

        for key in records[0]

        if key not in excluded

    ]

    summary = []
    std_summary = []

    for method in methods:

        rows = [

            row

            for row in records

            if row["Method"] == method

        ]

        mean_row = {
            "Method": method,
            "Episodes": len(rows)
        }

        std_row = {
            "Method": method,
            "Episodes": len(rows)
        }

        for metric in metrics:

            values = np.asarray(

                [row[metric] for row in rows],

                dtype=np.float64

            )

            values = values[
                np.isfinite(values)
            ]

            mean_row[metric] = (

                float(np.mean(values))

                if len(values)

                else float("nan")

            )

            std_row[metric] = (

                float(np.std(values, ddof=1))

                if len(values) > 1

                else float("nan")

            )

        summary.append(mean_row)
        std_summary.append(std_row)

    return summary, std_summary


def prepare_output(path):

    path = Path(path).resolve()

    allowed_root = (
        PACKAGE_DIR / "runs"
    ).resolve()

    if not path.is_relative_to(allowed_root):

        raise ValueError(
            "Evaluation output must be inside "
            "hybrid_optimization/runs/"
        )

    if path.exists() and any(path.iterdir()):

        raise FileExistsError(
            f"Output directory is not empty: {path}"
        )

    path.mkdir(
        parents=True,
        exist_ok=True
    )

    return path


def evaluate(args):

    if args.episodes <= 0 or args.steps <= 0:

        raise ValueError(
            "Episodes and steps must be positive."
        )

    if (

        not np.isfinite(args.drain)

        or args.drain <= 0

    ):

        raise ValueError(
            "Drain must be finite and positive."
        )

    if not (

        0 <= args.seed_start

        and args.seed_start + args.episodes <= 2**32

    ):

        raise ValueError("Invalid evaluation seeds.")

    torch.set_num_threads(1)

    policies, checkpoints = build_policies(args)

    output = prepare_output(args.output)

    workloads = generate_workloads(
        args.seed_start,
        args.episodes,
        args.steps
    )

    workload_bytes = json.dumps(
        workloads,
        sort_keys=True,
        separators=(",", ":")
    ).encode("utf-8")

    workload_hash = hashlib.sha256(
        workload_bytes
    ).hexdigest()

    config = {

        "methods": list(policies.keys()),

        "episodes": args.episodes,

        "steps": args.steps,

        "seed_start": args.seed_start,

        "seeds": list(
            range(
                args.seed_start,
                args.seed_start + args.episodes
            )
        ),

        "drain_factor": args.drain,

        "tasks_per_method":
            args.episodes * args.steps,

        "device": "cpu",

        "workload_sha256": workload_hash,

        "checkpoints": checkpoints,

        "v4_configurations": V4_CONFIGS,

        "configuration_source":
            "previous validation selections"

    }

    (output / "evaluation_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8"
    )

    print("=" * 60)
    print("HYBRID EVALUATION")
    print("=" * 60)

    print("Methods:", len(policies))
    print("Episodes:", args.episodes)
    print("Steps:", args.steps)
    print("Seed start:", args.seed_start)
    print("Drain factor:", args.drain)
    print("Output:", output)

    start = time.time()

    records = []

    for method, policy in policies.items():

        method_start = time.time()

        print("\nEvaluating:", method)

        result = evaluate_method(
            method,
            policy,
            workloads,
            args.seed_start,
            args.drain
        )

        records.extend(result)

        print(

            "SLA violation:",
            round(
                np.mean([
                    row["SLA_Violation_pct"]
                    for row in result
                ]),
                4
            ),
            "%"

        )

        print(
            "Elapsed:",
            round(time.time() - method_start, 2),
            "seconds"
        )

    summary, std_summary = summarize(
        records,
        policies
    )

    write_csv(
        output / "evaluation_raw.csv",
        records
    )

    write_csv(
        output / "evaluation_summary.csv",
        summary
    )

    write_csv(
        output / "evaluation_std.csv",
        std_summary
    )

    print("\n" + "=" * 85)
    print("EVALUATION SUMMARY")
    print("=" * 85)

    print(
        f"{'Method':32}"
        f"{'SLA (%)':>12}"
        f"{'Latency':>12}"
        f"{'Energy':>12}"
        f"{'Reward':>12}"
    )

    for row in summary:

        print(

            f"{row['Method']:32}"

            f"{row['SLA_Violation_pct']:12.4f}"

            f"{row['Latency_ms']:12.4f}"

            f"{row['Energy_J']:12.4f}"

            f"{row['Reward_per_task']:12.4f}"

        )

    expected_rows = (
        len(policies) * args.episodes
    )

    assert len(records) == expected_rows

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETED")
    print("=" * 60)

    print("Methods:", len(policies))

    print("Records:", len(records))

    print(
        "Total decisions:",
        len(policies)
        * args.episodes
        * args.steps
    )

    print(
        "Elapsed seconds:",
        round(time.time() - start, 2)
    )

    print("[OK] Raw evaluation metrics saved")
    print("[OK] Mean metrics saved")
    print("[OK] Standard deviations saved")
    print("[OK] Evaluation configuration saved")

    return output


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate SLA-aware DRL scheduler."
    )

    parser.add_argument(
        "--method",
        choices=("all",) + METHODS,
        default="all"
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=30
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=4080
    )

    parser.add_argument(
        "--seed-start",
        type=int,
        default=5000
    )

    parser.add_argument(
        "--drain",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=PACKAGE_DIR / "checkpoints"
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=PACKAGE_DIR / "runs" / "evaluation"
    )

    args = parser.parse_args()

    evaluate(args)


if __name__ == "__main__":

    main()
