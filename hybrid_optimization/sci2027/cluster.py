"""Parameterised cluster model and a vectorised copy of ``CloudEnvironment``.

The published modules hard-code one cluster. Here speed, energy, drain, energy
limit and waiting time are parameters, so the same code can be used for the
sensitivity study. With the default configuration every number is identical to
``CloudEnvironment`` (see tests.py).

Waiting time: a node that serves ``c`` tasks in parallel, with mean execution
time 35 ms, adds about 35 / c ms per queued task. The default 3.25 ms therefore
corresponds to c = 10.8.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, replace

import numpy as np

from ..environment import DEADLINE_RANGE, TIERS, CloudEnvironment

MEAN_EXEC_MS = 35.0
DL_LO = np.array([DEADLINE_RANGE[t][0] for t in TIERS], float)
DL_HI = np.array([DEADLINE_RANGE[t][1] for t in TIERS], float)


@dataclass(frozen=True)
class Cluster:
    speed: tuple = (0.7, 0.8, 0.9, 1.0, 1.6)
    eff: tuple = (0.8, 0.9, 1.0, 1.1, 1.5)
    drain: tuple = (0.20, 0.22, 0.25, 0.28, 0.45)
    wait: float = 3.25
    elim: float = 0.35
    max_queue: float = 20.0

    @property
    def n(self):
        return len(self.speed)

    @staticmethod
    def with_concurrency(c, **kw):
        return Cluster(wait=MEAN_EXEC_MS / c, **kw)

    def metrics(self, queue, e, d):
        """queue [..., N], e/d [...] -> latency, energy, feasible [..., N]."""
        e = np.asarray(e, float)[..., None]
        d = np.asarray(d, float)[..., None]
        lat = e / np.array(self.speed) + queue * self.wait
        en = (0.004 * e + 0.05) * np.array(self.eff)
        return lat, en, (lat <= d) & (en <= self.elim)

    def servable(self, e, d):
        """[..., 1]: some node could serve the task if every queue were empty."""
        return self.metrics(np.zeros(self.n), e, d)[2].any(-1, keepdims=True)

    def env(self):
        env = CloudEnvironment(self.n)
        env.speed, env.energy_eff = np.array(self.speed), np.array(self.eff)
        env.drain = np.array(self.drain)
        env.wait_per_task, env.energy_limit = self.wait, self.elim
        env.max_queue = self.max_queue
        env.reset()
        return env


DEFAULT = Cluster()


def sample_tasks(rng, shape):
    """Same draw order as afterstate.sample_tasks; also returns the tier."""
    tier = rng.integers(0, 3, shape)
    e = rng.uniform(10, 60, shape)
    d = rng.uniform(DL_LO[tier], DL_HI[tier])
    return e, d, tier


def observe(cl, queue, hist, e, d, tier):
    """Vectorised CloudEnvironment.observe -> float32 [B, 4N+4]."""
    lat, en, _ = cl.metrics(queue, e, d)
    slack = np.minimum(2.0, lat / d[:, None])
    t = np.stack([d / 150.0, e / 60.0, tier / 2.0, np.ones_like(d)], 1)
    return np.concatenate([np.minimum(queue / cl.max_queue, 1.5), hist, t, slack,
                           (en <= cl.elim).astype(float)], 1).astype(np.float32)


class VecState:
    """Batch of independent clusters stepped together."""

    def __init__(self, cl, batch):
        self.cl, self.queue, self.hist = cl, np.zeros((batch, cl.n)), np.zeros((batch, cl.n))
        self.t = 0
        self.idx = np.arange(batch)

    def step(self, a, e, d, drain):
        lat, en, ok = self.cl.metrics(self.queue, e, d)
        i = self.idx
        ok = ok[i, a]
        self.hist[i, a] = 0.95 * self.hist[i, a] + 0.05 * (1 - ok)
        self.queue[i, a] += 1
        self.queue = np.maximum(0.0, self.queue - drain)
        self.t += 1
        return lat[i, a], en[i, a], ok


def make_workload(seeds, steps):
    """Exactly the tasks evaluate_notebook draws: random.seed(seed) per episode."""
    e, d = np.empty((len(seeds), steps)), np.empty((len(seeds), steps))
    tier = np.empty((len(seeds), steps), int)
    for k, s in enumerate(seeds):
        rnd = random.Random(s)
        for t in range(steps):
            name = rnd.choice(TIERS)
            tier[k, t] = TIERS.index(name)
            d[k, t] = rnd.uniform(*DEADLINE_RANGE[name])
            e[k, t] = rnd.uniform(10, 60)
    return e, d, tier


def evaluate(policy, cl, seeds, steps, load=1.0, burst=None, est_error=0.0, work=None):
    """Run ``policy`` on all episodes in parallel; one result row per episode.

    ``est_error`` = delta: the scheduler sees e * U(1-delta, 1+delta) while the
    environment uses the true e. The error is seeded by the episode, so every
    method receives the same estimates.
    """
    e, d, tier = work if work is not None else make_workload(seeds, steps)
    e_hat = e
    if est_error:
        u = np.stack([np.random.default_rng([s, 77]).uniform(-1, 1, steps) for s in seeds])
        e_hat = e * (1 + est_error * u)
    s = VecState(cl, len(seeds))
    base = np.array(cl.drain) * load
    L, E, OK = (np.empty((len(seeds), steps)) for _ in range(3))
    for t in range(steps):
        drain = base * (burst[2] if burst and burst[0] <= t + 1 <= burst[1] else 1.0)
        a = policy(s, e_hat[:, t], d[:, t], tier[:, t])
        L[:, t], E[:, t], OK[:, t] = s.step(a, e[:, t], d[:, t], drain)
    floor = ~cl.servable(e, d)[..., 0]
    bad = OK == 0
    rows = []
    for k, seed in enumerate(seeds):
        r = dict(Seed=int(seed), SLA=100 * bad[k].mean(), Floor=100 * floor[k].mean(),
                 Avoidable=100 * (bad[k] & ~floor[k]).mean(), Latency=L[k].mean(),
                 P50=np.percentile(L[k], 50), P95=np.percentile(L[k], 95),
                 P99=np.percentile(L[k], 99), Energy=E[k].mean())
        for i, n in enumerate(TIERS):
            r[n] = 100 * bad[k][tier[k] == i].mean()
        rows.append(r)
    return rows


__all__ = ["Cluster", "DEFAULT", "VecState", "evaluate", "make_workload", "observe",
           "sample_tasks", "replace"]
