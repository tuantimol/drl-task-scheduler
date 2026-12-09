"""V5: Scarcity-Reserved Afterstate DRL scheduler.

Two observations about the simulator drive this design:

1. Every violation of the constrained methods (V1-H, V3, V4, heuristics)
   happens when *no* node is feasible at decision time. Part of that is
   intrinsic (no node is feasible even with empty queues); the rest is
   caused by queue already sitting on the few nodes that are *uniquely*
   able to serve a tight, heavy task.
2. The assignment decision only influences the future through the
   post-decision queue vector. The next task is exogenous, so a value
   function over the post-decision state ("afterstate") captures the full
   long-term effect of a decision with a 5-dimensional input.

V5 therefore combines:

* Feasibility mask (deadline + energy), same as V3/V4.
* Scarcity reservation: nodes that are frequently the *only* feasible node
  for some task are excluded whenever another feasible node exists. The
  reserved set is estimated by Monte Carlo from the task distribution,
  not hard-coded.
* Afterstate value network V(q + e_a) trained by TD learning with
  expected targets over sampled next tasks (variance reduction), on
  vectorized environments with randomized service rate (load).
  Action = argmin_a  cost(a) + gamma * V(q + e_a)  over the candidate set.

The policy only reads the observed queue vector and the current task,
exactly like the SLA heuristic. It never reads ``env.drain``.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .environment import CloudEnvironment, DEADLINE_RANGE, TIERS


_ENV = CloudEnvironment()
SPEED = _ENV.speed.copy()
EFF = _ENV.energy_eff.copy()
DRAIN = _ENV.drain.copy()
WAIT = float(_ENV.wait_per_task)
ELIM = float(_ENV.energy_limit)
MAXQ = float(_ENV.max_queue)
NUM_NODES = int(_ENV.num_nodes)
DL_LO = np.array([DEADLINE_RANGE[t][0] for t in TIERS], dtype=np.float64)
DL_HI = np.array([DEADLINE_RANGE[t][1] for t in TIERS], dtype=np.float64)
EYE = np.eye(NUM_NODES)


# ----------------------------------------------------------------------
# Task model and node metrics (vectorized, identical to the environment)
# ----------------------------------------------------------------------

def sample_tasks(rng, shape):
    tier = rng.integers(0, 3, shape)
    exec_time = rng.uniform(10, 60, shape)
    deadline = rng.uniform(DL_LO[tier], DL_HI[tier])
    return exec_time, deadline


def node_metrics(queue, exec_time, deadline):
    """queue [..., N]; exec_time, deadline [...] -> latency, energy, feasible."""
    exec_time = np.asarray(exec_time, dtype=np.float64)[..., None]
    deadline = np.asarray(deadline, dtype=np.float64)[..., None]
    latency = exec_time / SPEED + queue * WAIT
    energy = (0.004 * exec_time + 0.05) * EFF
    feasible = (latency <= deadline) & (energy <= ELIM)
    return latency, energy, feasible


def intrinsic_infeasible(exec_time, deadline):
    """True when no node is feasible even with empty queues."""
    _, _, feasible = node_metrics(
        np.zeros(NUM_NODES), exec_time, deadline
    )
    return ~feasible.any(-1)


# ----------------------------------------------------------------------
# Scarcity analysis
# ----------------------------------------------------------------------

def scarcity_profile(samples=200_000, seed=12345):
    """Probability that node i is the *only* feasible node (empty queues)."""
    rng = np.random.default_rng(seed)
    e, d = sample_tasks(rng, samples)
    _, _, feasible = node_metrics(np.zeros(NUM_NODES), e, d)
    unique = feasible & (feasible.sum(-1, keepdims=True) == 1)
    return {
        "unique_feasible_prob": unique.mean(0).tolist(),
        "feasible_prob": feasible.mean(0).tolist(),
        "intrinsic_infeasible_prob": float((~feasible.any(-1)).mean()),
    }


def reserved_nodes(threshold=0.005, samples=200_000, seed=12345):
    prof = scarcity_profile(samples, seed)
    return [
        i for i, p in enumerate(prof["unique_feasible_prob"])
        if p > threshold
    ]


def candidate_mask(feasible, reserved_mask):
    """Feasible non-reserved > feasible reserved > any non-reserved node."""
    has_feasible = feasible.any(-1, keepdims=True)
    nonres = feasible & ~reserved_mask
    has_nonres = nonres.any(-1, keepdims=True)
    fallback = np.broadcast_to(~reserved_mask, feasible.shape)
    return np.where(
        has_nonres, nonres, np.where(has_feasible, feasible, fallback)
    )


# ----------------------------------------------------------------------
# Value network
# ----------------------------------------------------------------------

class AfterstateValueNet(nn.Module):

    def __init__(self, num_nodes=NUM_NODES, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_nodes, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def afterstate_features(afterstate):
    """Pre-drain queue after assignment, log-scaled (no saturation)."""
    return np.log1p(np.asarray(afterstate)).astype(np.float32)


@dataclass
class V5Config:
    w_latency: float = 0.35          # cost per 100 ms of latency
    w_energy: float = 1.0            # cost per J
    w_violation: float = 3.0         # cost of an *avoidable* violation
    gamma: float = 0.95
    reserve: bool = True
    reserve_threshold: float = 0.005
    reserved: list = field(default_factory=list)
    # None -> hard reservation mask; float -> soft reservation price added
    # to reserved nodes whenever a non-reserved candidate exists.
    reservation_price: float | None = 0.1
    drain_range: tuple = (0.65, 1.3)
    iterations: int = 15_000
    num_envs: int = 256
    task_samples: int = 16
    hidden: int = 64
    lr: float = 1e-3
    target_sync: int = 100
    episode_reset_prob: float = 1e-3
    epsilon_start: float = 0.3
    epsilon_fraction: float = 0.3
    seed: int = 0
    # Episode mode (episodes > 0): num_envs environments run synchronized
    # episodes of steps_per_episode tasks; iterations is derived from it.
    episodes: int = 0
    steps_per_episode: int = 500


def _reserved_mask(cfg):
    mask = np.zeros(NUM_NODES, dtype=bool)
    if cfg.reserve:
        mask[list(cfg.reserved)] = True
    return mask


def _cost(cfg, latency, energy, feasible):
    """Immediate cost. Violations of intrinsically infeasible tasks are
    constant w.r.t. the action and are excluded (policy-invariant)."""
    avoidable = ~feasible & feasible_any(feasible)
    return (
        cfg.w_latency * latency / 100.0
        + cfg.w_energy * energy
        + cfg.w_violation * avoidable
    )


def feasible_any(feasible):
    return feasible.any(-1, keepdims=True)


def candidates_and_penalty(cfg, feasible, res):
    """Return (candidate mask, additive reservation penalty)."""
    if cfg.reservation_price is None:
        return candidate_mask(feasible, res), 0.0
    has_feasible = feasible.any(-1, keepdims=True)
    cand = np.where(has_feasible, feasible, True)
    has_nonres = (cand & ~res).any(-1, keepdims=True)
    penalty = cfg.reservation_price * (res & has_nonres)
    return cand, penalty


def train_v5(cfg: V5Config, log_every=1000, log=print):
    if cfg.reserve and not cfg.reserved:
        cfg.reserved = reserved_nodes(cfg.reserve_threshold)
    episode_mode = cfg.episodes > 0
    if episode_mode:
        if cfg.episodes % cfg.num_envs:
            raise ValueError("episodes must be a multiple of num_envs")
        cfg.iterations = cfg.episodes // cfg.num_envs * cfg.steps_per_episode
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)

    net = AfterstateValueNet(hidden=cfg.hidden)
    tgt = AfterstateValueNet(hidden=cfg.hidden)
    tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg.iterations, eta_min=cfg.lr * 0.05
    )
    res = _reserved_mask(cfg)

    N, M = cfg.num_envs, cfg.task_samples
    # x = afterstate (pre-drain queue right after an assignment)
    x = np.zeros((N, NUM_NODES))
    dfac = rng.uniform(*cfg.drain_range, N)
    history = []
    episode_log = []
    ep_stats = np.zeros((N, 3))   # violations, latency sum, energy sum
    t0 = time.time()

    for it in range(cfg.iterations):
        eps = cfg.epsilon_start * max(
            0.0, 1.0 - it / (cfg.epsilon_fraction * cfg.iterations)
        )
        q = np.maximum(0.0, x - DRAIN * dfac[:, None])          # N,5
        e, d = sample_tasks(rng, (N, M))
        qq = np.broadcast_to(q[:, None, :], (N, M, NUM_NODES))
        lat, en, feas = node_metrics(qq, e, d)                  # N,M,5
        cand, pen = candidates_and_penalty(cfg, feas, res)
        cost = _cost(cfg, lat, en, feas) + pen
        aft = qq[..., None, :] + EYE                            # N,M,5,5

        with torch.no_grad():
            v_next = tgt(torch.from_numpy(afterstate_features(aft))).numpy()
        total = np.where(cand, cost + cfg.gamma * v_next, np.inf)
        y = total.min(-1).mean(-1)                              # expected target

        pred = net(torch.from_numpy(afterstate_features(x)))
        loss = nn.functional.smooth_l1_loss(
            pred, torch.from_numpy(y.astype(np.float32))
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        # advance with the first sampled task (epsilon-greedy in candidates)
        act = total[:, 0].argmin(-1)
        explore = np.flatnonzero(rng.random(N) < eps)
        for i in explore:
            act[i] = rng.choice(np.flatnonzero(cand[i, 0]))
        x = aft[np.arange(N), 0, act]

        if episode_mode:
            idx = np.arange(N)
            ep_stats[:, 0] += ~feas[idx, 0, act]
            ep_stats[:, 1] += lat[idx, 0, act]
            ep_stats[:, 2] += en[idx, 0, act]
            if (it + 1) % cfg.steps_per_episode == 0:
                S = cfg.steps_per_episode
                for i in range(N):
                    episode_log.append({
                        "episode": len(episode_log) + 1,
                        "drain_factor": float(dfac[i]),
                        "epsilon": eps,
                        "SLA_Violation_pct": 100.0 * ep_stats[i, 0] / S,
                        "Latency_ms": ep_stats[i, 1] / S,
                        "Energy_J": ep_stats[i, 2] / S,
                    })
                ep_stats[:] = 0.0
                x[:] = 0.0
                dfac = rng.uniform(*cfg.drain_range, N)
        else:
            reset = rng.random(N) < cfg.episode_reset_prob
            x[reset] = 0.0
            dfac[reset] = rng.uniform(*cfg.drain_range, int(reset.sum()))

        if it % cfg.target_sync == 0:
            tgt.load_state_dict(net.state_dict())

        if log_every and (it % log_every == 0 or it == cfg.iterations - 1):
            row = {
                "iteration": it,
                "loss": float(loss.detach()),
                "mean_value": float(pred.detach().mean()),
                "epsilon": eps,
                "elapsed_s": round(time.time() - t0, 2),
            }
            history.append(row)
            if log:
                log(row)

    net.eval()
    if episode_mode:
        return net, {"iterations": history, "episodes": episode_log}
    return net, history


def make_v5_policy(net, cfg: V5Config):
    res = _reserved_mask(cfg)
    net.eval()

    def policy(env, task, st):
        q = np.asarray(env.queue, dtype=np.float64)
        lat, en, feas = node_metrics(q, task["exec_time"], task["deadline"])
        cand, pen = candidates_and_penalty(cfg, feas, res)
        cost = _cost(cfg, lat, en, feas) + pen
        aft = q[None, :] + EYE
        with torch.no_grad():
            v = net(torch.from_numpy(afterstate_features(aft))).numpy()
        return int(np.argmin(np.where(cand, cost + cfg.gamma * v, np.inf)))

    return policy


def make_reservation_heuristic(reserved=None, w_latency=1.0, w_energy=1.0):
    """Ablation: scarcity reservation without any learning.

    Score = latency/deadline + energy/limit (same as the SLA heuristic);
    when nothing is feasible, send the task to the lowest-latency
    non-reserved node.
    """
    if reserved is None:
        reserved = reserved_nodes()
    res = np.zeros(NUM_NODES, dtype=bool)
    res[list(reserved)] = True

    def policy(env, task, st):
        q = np.asarray(env.queue, dtype=np.float64)
        lat, en, feas = node_metrics(q, task["exec_time"], task["deadline"])
        cand = candidate_mask(feas, res)
        if feas.any():
            score = w_latency * lat / task["deadline"] + w_energy * en / ELIM
        else:
            score = lat
        return int(np.argmin(np.where(cand, score, np.inf)))

    return policy


# ----------------------------------------------------------------------
# Persistence
# ----------------------------------------------------------------------

def save_v5(path, net, cfg: V5Config, history=None):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), path / "v5_model.pt")
    data = asdict(cfg)
    data["drain_range"] = list(cfg.drain_range)
    (path / "v5_config.json").write_text(json.dumps(data, indent=2))
    if history:
        (path / "v5_training_log.json").write_text(json.dumps(history, indent=2))


def load_v5(path):
    path = Path(path)
    data = json.loads((path / "v5_config.json").read_text())
    data["drain_range"] = tuple(data["drain_range"])
    cfg = V5Config(**data)
    net = AfterstateValueNet(hidden=cfg.hidden)
    net.load_state_dict(
        torch.load(path / "v5_model.pt", map_location="cpu", weights_only=True)
    )
    net.eval()
    return net, cfg
