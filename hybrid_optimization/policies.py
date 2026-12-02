import numpy as np
import torch

from .environment import (
    CloudEnvironment,
    valid_actions_for
)

from .agents import StateHistory


def get_node_metrics(env, task):

    latencies = np.array([
        env.est_latency(task, i)
        for i in range(env.num_nodes)
    ], dtype=np.float64)

    energies = (
        0.004 * task["exec_time"] + 0.05
    ) * env.energy_eff

    risks = np.array([
        env.compute_svrs(task, i)
        for i in range(env.num_nodes)
    ])

    return latencies, energies, risks

def feasible_actions(env, task):

    latencies, energies, risks = (
        get_node_metrics(env, task)
    )

    feasible = [

        i for i in range(env.num_nodes)

        if (
            latencies[i] <= task["deadline"]

            and energies[i] <= env.energy_limit
        )
    ]

    return feasible

def heuristic_fallback(env, task):

    latencies, energies, risks = (
        get_node_metrics(env, task)
    )

    latency_violation = np.maximum(
        0.0,
        latencies / task["deadline"] - 1.0
    )

    energy_violation = np.maximum(
        0.0,
        energies / env.energy_limit - 1.0
    )

    scores = (
        latency_violation
        + energy_violation
    )

    # Neu bang diem thi uu tien SVRS thap
    best_action = min(
        range(env.num_nodes),
        key=lambda i: (
            scores[i],
            risks[i],
            i
        )
    )

    return int(best_action)

def hybrid_valid_actions(env, task):

    feasible = feasible_actions(
        env,
        task
    )

    # Neu co node kha thi:
    # DQN duoc chon trong tap node nay
    if feasible:

        return feasible

    # Neu khong co node kha thi:
    # Heuristic chon node fallback
    return [
        heuristic_fallback(env, task)
    ]

def normalize_q_values(q_values):

    q_values = np.asarray(
        q_values,
        dtype=np.float64
    )

    q_min = q_values.min()
    q_max = q_values.max()

    if q_max == q_min:

        return np.zeros_like(
            q_values
        )

    return (
        (q_values - q_min)
        / (q_max - q_min)
    )

def energy_aware_cost(
    env,
    task,
    w_latency=0.4,
    w_energy=0.5,
    w_queue=0.1
):

    weights = np.array([
        w_latency,
        w_energy,
        w_queue
    ])

    if not np.all(np.isfinite(weights)):
        raise ValueError("Invalid weights")

    if np.any(weights < 0):
        raise ValueError("Negative weights")

    if not np.isclose(weights.sum(), 1):
        raise ValueError("Weights must sum to 1")

    latencies, energies, risks = (
        get_node_metrics(env, task)
    )

    latency_cost = (
        latencies / task["deadline"]
    )

    energy_cost = (
        energies / env.energy_limit
    )

    queue_cost = (
        env.queue / env.max_queue
    )

    costs = (

        w_latency * latency_cost

        + w_energy * energy_cost

        + w_queue * queue_cost
    )

    return costs

def fusion_select(
    env,
    task,
    q_values,
    alpha=0.5,
    w_latency=0.4,
    w_energy=0.5,
    w_queue=0.1
):

    if not 0 <= alpha <= 1:
        raise ValueError(
            "Alpha must be between 0 and 1"
        )

    q_values = np.asarray(
        q_values,
        dtype=np.float64
    )

    if q_values.shape != (env.num_nodes,):
        raise ValueError("Invalid Q-value shape")

    if not np.all(np.isfinite(q_values)):
        raise ValueError("Non-finite Q-values")

    feasible = feasible_actions(
        env, task
    )

    # Same fallback as V3
    if not feasible:

        return heuristic_fallback(
            env, task
        )

    # Normalize only feasible Q-values
    valid_q = q_values[feasible]

    q_normalized = normalize_q_values(
        valid_q
    )

    costs = energy_aware_cost(
        env,
        task,
        w_latency,
        w_energy,
        w_queue
    )

    valid_costs = costs[feasible]

    scores = (

        alpha * q_normalized

        - (1 - alpha) * valid_costs
    )

    best_index = int(
        np.argmax(scores)
    )

    return int(
        feasible[best_index]
    )

def make_energy_aware_policy(agent, config):

    agent.model.eval()
    agent.epsilon = 0.0

    alpha = float(config["alpha"])

    def policy(env, task, st):

        state = env.observe(task)

        if "history" not in st:

            st["history"] = StateHistory(8, 24)

            sequence = st["history"].reset(state)

        else:

            sequence = st["history"].append(state)

        feasible = feasible_actions(env, task)

        if not feasible:

            return heuristic_fallback(env, task)

        if len(feasible) == 1:

            return feasible[0]

        if alpha == 0:

            q_values = np.zeros(env.num_nodes)

        else:

            device = next(
                agent.model.parameters()
            ).device

            x = torch.as_tensor(
                sequence,
                dtype=torch.float32,
                device=device
            ).unsqueeze(0)

            with torch.no_grad():

                q_values = (
                    agent.model(x)
                    .squeeze(0)
                    .cpu()
                    .numpy()
                )

        return fusion_select(
            env,
            task,
            q_values,
            alpha=alpha,
            w_latency=config["w_latency"],
            w_energy=config["w_energy"],
            w_queue=config["w_queue"]
        )

    return policy
