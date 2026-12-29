"""Learned baselines with the same budget (250,000 decisions) and load randomisation.

* Masked PPO: 24-dim observation, same feasibility mask and same cost as the
  proposed method (reward = -cost), no scarcity price.
* SLA-DRL-style DQN: our implementation (DQNAgent, SVRS pruning 0.7, tiered
  reward). It is modelled on Yamsani & Chenna Reddy (2026), not their system.
"""
from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn

from ..agents import DQNAgent
from ..environment import compute_reward, valid_actions_for
from .cluster import VecState, observe, sample_tasks
from .value import base_cost


class ActorCritic(nn.Module):
    def __init__(self, n):
        super().__init__()

        def mlp(out):
            return nn.Sequential(nn.Linear(4 * n + 4, 128), nn.Tanh(), nn.Linear(128, 64),
                                 nn.Tanh(), nn.Linear(64, out))
        self.pi, self.v = mlp(n), mlp(1)

    def logits(self, x, mask):
        return self.pi(x).masked_fill(~mask, -1e9)


def feas_mask(cl, q, e, d):
    f = cl.metrics(q, e, d)[2]
    return np.where(f.any(-1, keepdims=True), f, True)


def train_ppo(cl, seed, lr=3e-4, ent=0.01, w_vio=3.0, decisions=250_000, N=25, T=100, epochs=10,
              mb=500, gamma=0.95, lam=0.95, clip=0.2, ep_steps=500, drain_range=(0.65, 1.3)):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = ActorCritic(cl.n)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    s = VecState(cl, N)
    dfac = rng.uniform(*drain_range, N)
    task = sample_tasks(rng, N)
    updates = decisions // (N * T)
    log = []
    for up in range(updates):
        for g in opt.param_groups:
            g["lr"] = lr * (1 - 0.95 * up / updates)
        O, MK, A, LP, R, V = [], [], [], [], [], []
        for _ in range(T):
            e, d, tier = task
            o = torch.from_numpy(observe(cl, s.queue, s.hist, e, d, tier))
            mk = torch.from_numpy(feas_mask(cl, s.queue, e, d))
            with torch.no_grad():
                dist = torch.distributions.Categorical(logits=net.logits(o, mk))
                a = dist.sample()
                V.append(net.v(o).squeeze(-1))
            c = base_cost(cl, *cl.metrics(s.queue, e, d), e, d, 0.35, 1.0, w_vio)
            an = a.numpy()
            O.append(o), MK.append(mk), A.append(a), LP.append(dist.log_prob(a))
            R.append(torch.from_numpy(-c[np.arange(N), an]).float())
            s.step(an, e, d, np.array(cl.drain) * dfac[:, None])
            task = sample_tasks(rng, N)
        with torch.no_grad():   # bootstrap before any reset: the task stream does not terminate
            nv = net.v(torch.from_numpy(observe(cl, s.queue, s.hist, *task))).squeeze(-1)
        adv, g = [], torch.zeros(N)
        for t in reversed(range(T)):
            g = R[t] + gamma * nv - V[t] + gamma * lam * g
            nv = V[t]
            adv.append(g)
        adv = torch.stack(adv[::-1]).flatten()
        O, MK, A, LP, V = (torch.stack(z).flatten(0, 1) for z in (O, MK, A, LP, V))
        ret = adv + V
        for _ in range(epochs):
            for b in torch.randperm(N * T).split(mb):
                dist = torch.distributions.Categorical(logits=net.logits(O[b], MK[b]))
                ad = (adv[b] - adv[b].mean()) / (adv[b].std() + 1e-8)
                ratio = (dist.log_prob(A[b]) - LP[b]).exp()
                pl = -torch.min(ratio * ad, ratio.clamp(1 - clip, 1 + clip) * ad).mean()
                p = dist.probs
                H = -(p * p.clamp_min(1e-12).log()).sum(-1).mean()
                loss = pl + 0.5 * (net.v(O[b]).squeeze(-1) - ret[b]).pow(2).mean() - ent * H
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        log.append(dict(decisions=(up + 1) * N * T, reward=float(torch.stack(R).mean())))
        if (up + 1) * T % ep_steps == 0:
            s = VecState(cl, N)
            dfac = rng.uniform(*drain_range, N)
    net.eval()
    return net, log


def ppo_policy(cl, net):
    def policy(s, e, d, tier):
        o = torch.from_numpy(observe(cl, s.queue, s.hist, e, d, tier))
        with torch.no_grad():
            return net.logits(o, torch.from_numpy(feas_mask(cl, s.queue, e, d))).argmax(-1).numpy()
    return policy


def train_dqn(cl, seed, lr=1e-3, episodes=500, steps=500, drain_range=(0.65, 1.3)):
    """paper_benchmark.train_notebook_proposed on any cluster, with random load."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = cl.env()
    agent = DQNAgent(4 * cl.n + 4, cl.n, lr=lr)
    log = []
    for ep in range(episodes):
        env.reset()
        env.drain = np.array(cl.drain) * np.random.uniform(*drain_range)
        task, bad = env.generate_task(), 0
        state = env.observe(task)
        for _ in range(steps):
            a = agent.act(state, valid_actions_for(env, task))
            _, (lat, en, ok), *_ = env.step(a, task)
            r = compute_reward(lat, en, ok, task["priority"])
            bad += 1 - ok
            task = env.generate_task()
            nxt = env.observe(task)
            agent.remember(state, a, r, nxt, False)
            state = nxt
            if len(agent.memory) >= 500:
                agent.replay(64)
        agent.end_episode()
        log.append(dict(decisions=(ep + 1) * steps, SLA=100 * bad / steps))
    agent.model.eval()
    return agent.model, log


def dqn_policy(cl, model, threshold=0.7):
    def policy(s, e, d, tier):
        o = observe(cl, s.queue, s.hist, e, d, tier)
        lat = cl.metrics(s.queue, e, d)[0]
        svrs = (0.5 * np.minimum(1.0, lat / d[:, None])
                + 0.3 * np.minimum(1.0, s.queue / cl.max_queue) + 0.2 * np.minimum(1.0, s.hist))
        ok = svrs < threshold
        with torch.no_grad():
            q = model(torch.from_numpy(o)).numpy()
        return np.where(ok.any(-1), np.where(ok, q, -np.inf).argmax(-1), svrs.argmin(-1))
    return policy
