import argparse
import csv
import json
import random
import time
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
    feasible_actions,
    hybrid_valid_actions
)


VARIANTS = (
    "V0",
    "V1",
    "V2",
    "V1-H",
    "V3"
)

PACKAGE_DIR = Path(__file__).resolve().parent


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


def resolve_device(variant, requested):

    if variant in ("V0", "V1", "V1-H"):

        if requested == "cuda":

            raise ValueError(
                "MLP variants currently support CPU only."
            )

        return "cpu"

    if requested == "auto":

        return (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    if requested == "cuda":

        if not torch.cuda.is_available():

            raise RuntimeError(
                "CUDA is not available."
            )

    return requested


def create_agent(variant, device, lr, gamma):

    if variant == "V0":

        return DQNAgent(
            24, 5,
            lr=lr,
            gamma=gamma
        )

    if variant in ("V1", "V1-H"):

        return CorrectedDQNAgent(
            24, 5,
            lr=lr,
            gamma=gamma
        )

    return TemporalHybridAgent(
        state_size=24,
        action_size=5,
        seq_len=8,
        lr=lr,
        gamma=gamma,
        device=device
    )


def generate_workloads(seed, episodes, steps):

    python_state = random.getstate()
    numpy_state = np.random.get_state()

    try:

        random.seed(seed)
        np.random.seed(seed)

        env = CloudEnvironment()

        workloads = [

            [
                env.generate_task()
                for _ in range(steps + 1)
            ]

            for _ in range(episodes)
        ]

    finally:

        random.setstate(python_state)
        np.random.set_state(numpy_state)

    return workloads


def get_valid_actions(variant, env, task):

    if variant in ("V1-H", "V3"):

        return hybrid_valid_actions(env, task)

    return valid_actions_for(env, task)


def prepare_output(path):

    path = Path(path).resolve()

    allowed_root = (
        PACKAGE_DIR / "runs"
    ).resolve()

    if not path.is_relative_to(allowed_root):

        raise ValueError(
            "Training output must be inside "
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


def train(args):

    if args.episodes <= 0 or args.steps <= 0:

        raise ValueError(
            "Episodes and steps must be positive."
        )

    if args.batch_size <= 0:

        raise ValueError(
            "Batch size must be positive."
        )

    if args.warmup < args.batch_size:

        raise ValueError(
            "Warmup must be at least batch size."
        )

    if not 0 <= args.gamma <= 1:

        raise ValueError(
            "Gamma must be between 0 and 1."
        )

    if args.lr <= 0:

        raise ValueError(
            "Learning rate must be positive."
        )

    if not 0 <= args.seed < 2**32 - 10000:

        raise ValueError("Invalid seed.")

    device = resolve_device(
        args.variant,
        args.device
    )

    output = prepare_output(args.output)

    torch.set_num_threads(1)

    set_seed(args.seed)

    workloads = generate_workloads(
        10000 + args.seed,
        args.episodes,
        args.steps
    )

    env = CloudEnvironment()

    agent = create_agent(
        args.variant,
        device,
        args.lr,
        args.gamma
    )

    temporal = args.variant in ("V2", "V3")
    constrained = args.variant in ("V1-H", "V3")

    config = {

        "variant": args.variant,
        "episodes": args.episodes,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "warmup": args.warmup,
        "seed": args.seed,
        "workload_seed": 10000 + args.seed,
        "device": device,
        "lr": args.lr,
        "gamma": args.gamma,
        "state_size": 24,
        "action_size": 5,
        "sequence_length": 8 if temporal else None,
        "continuing_task": True,
        "checkpoint_source": "new_training"

    }

    (output / "training_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8"
    )

    print("=" * 60)
    print("HYBRID TRAINING")
    print("=" * 60)

    print("Variant:", args.variant)
    print("Device:", device)
    print("Episodes:", args.episodes)
    print("Steps:", args.steps)
    print("Seed:", args.seed)
    print("Output:", output)

    start = time.time()
    updates = 0
    total_steps = 0

    fields = [

        "Episode",
        "Tasks",
        "SLA_Violation_pct",
        "Latency_ms",
        "Energy_J",
        "Reward_total",
        "Reward_per_task",
        "Fallback_pct",
        "Avoidable_Violation_pct",
        "Loss",
        "Epsilon",
        "Updates",
        "Elapsed_seconds"

    ]

    metrics_path = output / "training_metrics.csv"

    with metrics_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()

        for ep in range(args.episodes):

            env.reset()

            tasks = workloads[ep]

            state = env.observe(tasks[0])

            if temporal:

                history = StateHistory(8, 24)
                state = history.reset(state)

            violations = 0
            avoidable = 0
            fallback = 0

            latencies = []
            energies = []
            rewards = []
            losses = []

            for step in range(args.steps):

                task = tasks[step]
                next_task = tasks[step + 1]

                feasible = feasible_actions(
                    env, task
                )

                valid = get_valid_actions(
                    args.variant,
                    env,
                    task
                )

                action = int(
                    agent.act(state, valid)
                )

                assert action in valid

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

                avoidable += int(
                    bool(feasible) and not success
                )

                fallback += int(not feasible)

                if constrained:

                    assert not (
                        feasible and not success
                    )

                next_state = env.observe(
                    next_task
                )

                if temporal:

                    next_state = history.append(
                        next_state
                    )

                next_valid = get_valid_actions(
                    args.variant,
                    env,
                    next_task
                )

                done = False

                if args.variant == "V0":

                    agent.remember(
                        state,
                        action,
                        reward,
                        next_state,
                        done
                    )

                else:

                    agent.remember(
                        state,
                        action,
                        reward,
                        next_state,
                        done,
                        next_valid
                    )

                total_steps += 1

                if (

                    len(agent.memory) >= args.warmup

                    and len(agent.memory) >= args.batch_size

                ):

                    loss = agent.replay(
                        args.batch_size
                    )

                    updates += 1

                    if loss is not None:

                        losses.append(float(loss))

                state = next_state

                latencies.append(float(latency))
                energies.append(float(energy))
                rewards.append(float(reward))

            agent.end_episode()

            row = {

                "Episode": ep + 1,

                "Tasks": args.steps,

                "SLA_Violation_pct":
                    100.0 * violations / args.steps,

                "Latency_ms":
                    float(np.mean(latencies)),

                "Energy_J":
                    float(np.mean(energies)),

                "Reward_total":
                    float(np.sum(rewards)),

                "Reward_per_task":
                    float(np.mean(rewards)),

                "Fallback_pct":
                    100.0 * fallback / args.steps,

                "Avoidable_Violation_pct":
                    100.0 * avoidable / args.steps,

                "Loss":
                    float(np.mean(losses))
                    if losses else "",

                "Epsilon":
                    float(agent.epsilon),

                "Updates": updates,

                "Elapsed_seconds":
                    time.time() - start

            }

            writer.writerow(row)
            f.flush()

            if (

                ep == 0

                or (ep + 1) % 10 == 0

                or ep + 1 == args.episodes

            ):

                print(
                    f"Episode {ep + 1}/{args.episodes}"
                    f" | SLA={row['SLA_Violation_pct']:.3f}%"
                    f" | Latency={row['Latency_ms']:.3f}"
                    f" | Energy={row['Energy_J']:.4f}"
                    f" | Reward={row['Reward_total']:.3f}"
                )

    torch.save(
        agent.model.state_dict(),
        output / "model.pt"
    )

    torch.save(
        agent.target.state_dict(),
        output / "target_model.pt"
    )

    print("=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print("Total steps:", total_steps)
    print("Updates:", updates)
    print("Elapsed seconds:", round(time.time() - start, 2))

    print("[OK] Model checkpoint saved")
    print("[OK] Target checkpoint saved")
    print("[OK] Training metrics saved")
    print("[OK] Training config saved")

    return output


def main():

    parser = argparse.ArgumentParser(
        description="Train SLA-aware DRL scheduler."
    )

    parser.add_argument(
        "--variant",
        choices=VARIANTS,
        default="V3"
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=200
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=200
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=500
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.001
    )

    parser.add_argument(
        "--gamma",
        type=float,
        default=0.9
    )

    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto"
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=PACKAGE_DIR / "runs" / "training"
    )

    args = parser.parse_args()

    train(args)


if __name__ == "__main__":

    main()
