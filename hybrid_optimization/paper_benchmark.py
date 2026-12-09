"""The paper-reproduction benchmark of ``DRL_SLA_Task_Scheduler_Notebook_fixed (2).ipynb``.

This module re-states cells 2, 3, 7 and 10 of the notebook so every method can be
run on exactly the notebook's protocol:

* environment  : ``CloudEnvironment`` (identical to the notebook, see environment.py)
* training     : "Proposed SLA-DRL" DQN, 200 episodes x 200 tasks, SVRS pruning 0.7
* evaluation   : 30 episodes x 4080 tasks, ``random.seed/np.random.seed(1000 + ep)``
* baselines    : FIFO, Round Robin, EAG, Least Queue (cell 10)

Notebook output this must reproduce (seed 0):
  Proposed 6.65 % / 53.93 ms / 0.195 J / reward 4780.0
  FIFO 99.61 %, Round Robin 14.59 %, EAG 55.23 %, Least Queue 14.59 %
"""

from __future__ import annotations

import random
import time

import numpy as np
import torch

from .agents import DQNAgent
from .environment import CloudEnvironment, compute_reward, valid_actions_for

NOTEBOOK_SEED_START = 1000
NOTEBOOK_EPISODES = 30
NOTEBOOK_STEPS = 4080

# Values printed by the notebook (cell 10 output) - used by the reproduction gate.
NOTEBOOK_REFERENCE = {
    "FIFO": (99.61, 5352.80, 0.152, -31181.4),
    "Round Robin": (14.59, 37.99, 0.202, 3326.0),
    "EAG": (55.23, 87.97, 0.188, -4935.9),
    "Least Queue": (14.59, 37.99, 0.202, 3326.0),
    "Proposed SLA-DRL (notebook)": (6.65, 53.93, 0.195, 4780.0),
}

# Table 6 of Yamsani & Chenna Reddy, Scientific Reports (2026).
PAPER_TABLE6 = {
    # method: (SLA %, latency ms, completion %, energy J, cumulative reward)
    "FIFO": (31.5, 117.3, 68.2, 0.48, 2450),
    "Round Robin": (27.8, 105.6, 72.1, 0.44, 2980),
    "EAG": (22.4, 92.7, 78.4, 0.36, 3610),
    "DRL-NSLA": (14.6, 81.2, 85.3, 0.31, 4100),
    "SLA-DRL": (6.3, 63.9, 94.1, 0.27, 4780),
}


# ----------------------------------------------------------------------
# Baselines of notebook cell 10 (verbatim semantics)
# ----------------------------------------------------------------------

def fifo(env, task, st):
    return 0


def round_robin(env, task, st):
    st["i"] = (st.get("i", -1) + 1) % env.num_nodes
    return st["i"]


def eag(env, task, st):  # Energy-Aware Greedy
    ok = [i for i in range(env.num_nodes) if env.queue[i] < 0.8 * env.max_queue]
    return min(ok, key=lambda i: env.energy_eff[i]) if ok else int(np.argmin(env.queue))


def least_queue(env, task, st):
    return int(np.argmin(env.queue))


NOTEBOOK_BASELINES = {
    "FIFO": fifo,
    "Round Robin": round_robin,
    "EAG": eag,
    "Least Queue": least_queue,
}


def make_drl_policy(agent):
    """Notebook ``drl``: greedy DQN restricted by SVRS pruning (threshold 0.7)."""
    def drl(env, task, st):
        return agent.act(env.observe(task), valid_actions_for(env, task), greedy=True)
    return drl


# ----------------------------------------------------------------------
# Training (notebook cells 5 + 7), parameterised by seed and budget
# ----------------------------------------------------------------------

def train_notebook_proposed(seed=0, episodes=200, steps_per_ep=200, batch_size=64,
                            warmup=500, log_every=0, log=print,
                            prune=True, sla_state=True, reward="sla"):
    """Re-run the notebook's training loop.

    ``prune``/``sla_state``/``reward`` exist only for the DRL-NSLA baseline
    (no SVRS pruning, SLA features zeroed, completion-only reward); the
    defaults are the notebook's Proposed SLA-DRL.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = CloudEnvironment()
    state, _ = env.reset()
    agent = DQNAgent(len(state), env.num_nodes)
    all_actions = list(range(env.num_nodes))
    history = []

    for ep in range(episodes):
        env.reset()
        violations = 0
        total_reward = total_latency = total_energy = 0.0
        task = env.generate_task()
        for _ in range(steps_per_ep):
            state = _obs(env, task, sla_state)
            valid = valid_actions_for(env, task) if prune else all_actions
            action = agent.act(state, valid)
            _, (latency, energy, success), _, _, _ = env.step(action, task)
            if reward == "sla":
                r = compute_reward(latency, energy, success, task["priority"])
            else:  # completion-only reward (DRL-NSLA)
                r = 1.0 if success else -1.0
            violations += 1 - success
            next_task = env.generate_task()
            next_state = _obs(env, next_task, sla_state)
            agent.remember(state, action, r, next_state, False)
            task = next_task
            total_reward += r
            total_latency += latency
            total_energy += energy
            if len(agent.memory) >= warmup:
                agent.replay(batch_size)
        agent.end_episode()
        history.append({
            "episode": ep + 1,
            "SLA_Violation_pct": violations / steps_per_ep * 100,
            "Latency_ms": total_latency / steps_per_ep,
            "Energy_J": total_energy / steps_per_ep,
            "Reward": total_reward,
            "epsilon": agent.epsilon,
        })
        if log_every and (ep + 1) % log_every == 0 and log:
            recent = history[-log_every:]
            log(f"  ep {ep + 1}: SLA={np.mean([h['SLA_Violation_pct'] for h in recent]):.2f}% "
                f"eps={agent.epsilon:.3f}")
    agent.model.eval()
    agent.epsilon = 0.0
    return agent, history


SLA_FEATURE_SLICE = slice(5, 24)   # violation history, task, slack, energy-ok


def _obs(env, task, sla_state=True):
    s = env.observe(task)
    if not sla_state:
        s = s.copy()
        s[SLA_FEATURE_SLICE] = 0.0
    return s


def make_nsla_policy(agent):
    """DRL-NSLA evaluation: no pruning, SLA features hidden."""
    actions = None

    def policy(env, task, st):
        nonlocal actions
        if actions is None:
            actions = list(range(env.num_nodes))
        return agent.act(_obs(env, task, False), actions, greedy=True)
    return policy


# ----------------------------------------------------------------------
# Evaluation - notebook ``evaluate`` with per-episode records
# ----------------------------------------------------------------------

def evaluate_notebook(policy, episodes=NOTEBOOK_EPISODES, steps=NOTEBOOK_STEPS,
                      seed_start=NOTEBOOK_SEED_START, drain=1.0, burst=None):
    """Exactly the notebook loop (seeds set per episode, tasks generated inline).

    ``drain`` scales node service rates (load sensitivity). ``burst`` =
    (start_step, end_step, factor) multiplies the drain inside that window.
    Returns one dict per episode.
    """
    rows = []
    for ep in range(episodes):
        seed = seed_start + ep
        random.seed(seed)
        np.random.seed(seed)
        env = CloudEnvironment()
        env.reset()
        base = env.drain.copy() * drain
        env.drain = base.copy()
        st = {}
        v = l = e = r = 0.0
        lats = []
        tier_n = {"Gold": 0, "Silver": 0, "Bronze": 0}
        tier_v = {"Gold": 0, "Silver": 0, "Bronze": 0}
        nofeas = 0
        for step in range(1, steps + 1):
            if burst is not None:
                env.drain = base * (burst[2] if burst[0] <= step <= burst[1] else 1.0)
            task = env.generate_task()
            lat_all = task["exec_time"] / env.speed + env.queue * env.wait_per_task
            en_all = (0.004 * task["exec_time"] + 0.05) * env.energy_eff
            nofeas += int(not np.any((lat_all <= task["deadline"]) & (en_all <= env.energy_limit)))
            a = int(policy(env, task, st))
            _, (lat, en, ok), _, _, _ = env.step(a, task)
            v += 1 - ok
            l += lat
            e += en
            r += compute_reward(lat, en, ok, task["priority"])
            lats.append(lat)
            tier_n[task["priority"]] += 1
            tier_v[task["priority"]] += 1 - ok
        rows.append({
            "Seed": seed,
            "SLA_Violation_pct": v / steps * 100,
            "Completion_pct": 100 - v / steps * 100,
            "Latency_ms": l / steps,
            "P95_Latency_ms": float(np.percentile(lats, 95)),
            "Energy_J": e / steps,
            "Cumulative_Reward": r,
            "Gold_Violation_pct": 100 * tier_v["Gold"] / max(tier_n["Gold"], 1),
            "No_Feasible_pct": 100 * nofeas / steps,
        })
    return rows


def intrinsic_floor(episodes=NOTEBOOK_EPISODES, steps=NOTEBOOK_STEPS,
                    seed_start=NOTEBOOK_SEED_START):
    from .afterstate import intrinsic_infeasible
    n = bad = 0
    for ep in range(episodes):
        random.seed(seed_start + ep)
        np.random.seed(seed_start + ep)
        env = CloudEnvironment()
        for _ in range(steps):
            t = env.generate_task()
            bad += bool(intrinsic_infeasible(t["exec_time"], t["deadline"]))
            n += 1
    return 100.0 * bad / n


def summarize_rows(rows):
    keys = [k for k in rows[0] if k != "Seed"]
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


if __name__ == "__main__":
    t0 = time.time()
    for name, pol in NOTEBOOK_BASELINES.items():
        s = summarize_rows(evaluate_notebook(pol))
        print(f"{name:12s} SLA={s['SLA_Violation_pct']:6.2f}% Lat={s['Latency_ms']:8.2f} "
              f"E={s['Energy_J']:.3f} R={s['Cumulative_Reward']:9.1f}")
    print("elapsed", round(time.time() - t0, 1))
