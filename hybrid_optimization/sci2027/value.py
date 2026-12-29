"""Afterstate value scheduler with a soft price on scarce nodes.

Same algorithm as ``afterstate.train_v5`` (same random draws), generalised to
any cluster and with the corrected violation term:

    cost(a) = w_lat * L_a/100 + w_en * E_a
              + w_vio * 1[task servable with empty queues AND node a infeasible]

In the published V5 the indicator compared with nodes feasible *now*. Candidates
are always feasible when one exists, so that term was identically zero. The new
term is non-zero exactly for "blocked" tasks, i.e. tasks lost only to queueing.
"""
from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..afterstate import AfterstateValueNet, afterstate_features, candidate_mask
from .cluster import Cluster, evaluate, sample_tasks

VAL_SEEDS = range(9000, 9006)


@dataclass
class VConfig:
    seed: int = 0
    w_lat: float = 0.35
    w_en: float = 1.0
    w_vio: float = 3.0
    price: float = 0.1
    reserved: tuple = ()
    gamma: float = 0.95
    episodes: int = 500
    steps: int = 500
    num_envs: int = 25
    samples: int = 16
    lr: float = 1e-3
    target_sync: int = 100
    drain_range: tuple = (0.65, 1.3)
    eps0: float = 0.3
    eps_frac: float = 0.3


def res_mask(n, reserved):
    m = np.zeros(n, bool)
    m[list(reserved)] = True
    return m


def base_cost(cl, lat, en, feas, e, d, w_lat, w_en, w_vio):
    return w_lat * lat / 100.0 + w_en * en + w_vio * (~feas & cl.servable(e, d))


def score(cl, cfg, res, q, e, d):
    lat, en, feas = cl.metrics(q, e, d)
    cand = np.where(feas.any(-1, keepdims=True), feas, True)
    pen = cfg.price * (res & (cand & ~res).any(-1, keepdims=True))
    return base_cost(cl, lat, en, feas, e, d, cfg.w_lat, cfg.w_en, cfg.w_vio) + pen, cand


def train(cl: Cluster, cfg: VConfig):
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    net, tgt = AfterstateValueNet(cl.n), AfterstateValueNet(cl.n)
    tgt.load_state_dict(net.state_dict())
    iters = cfg.episodes // cfg.num_envs * cfg.steps
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=cfg.lr * 0.05)
    res, N, M, eye = res_mask(cl.n, cfg.reserved), cfg.num_envs, cfg.samples, np.eye(cl.n)
    drain = np.array(cl.drain)
    x = np.zeros((N, cl.n))
    dfac = rng.uniform(*cfg.drain_range, N)
    log = []
    for it in range(iters):
        eps = cfg.eps0 * max(0.0, 1.0 - it / (cfg.eps_frac * iters))
        q = np.maximum(0.0, x - drain * dfac[:, None])
        e, d, _ = sample_tasks(rng, (N, M))
        qq = np.broadcast_to(q[:, None, :], (N, M, cl.n))
        cost, cand = score(cl, cfg, res, qq, e, d)
        aft = qq[..., None, :] + eye
        with torch.no_grad():
            v = tgt(torch.from_numpy(afterstate_features(aft))).numpy()
        total = np.where(cand, cost + cfg.gamma * v, np.inf)
        y = total.min(-1).mean(-1)
        loss = nn.functional.smooth_l1_loss(net(torch.from_numpy(afterstate_features(x))),
                                            torch.from_numpy(y.astype(np.float32)))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        act = total[:, 0].argmin(-1)
        for i in np.flatnonzero(rng.random(N) < eps):
            act[i] = rng.choice(np.flatnonzero(cand[i, 0]))
        x = aft[np.arange(N), 0, act]
        if (it + 1) % cfg.steps == 0:
            log.append(dict(decisions=(it + 1) * N, loss=float(loss.detach())))
            x[:] = 0.0
            dfac = rng.uniform(*cfg.drain_range, N)
        if it % cfg.target_sync == 0:
            tgt.load_state_dict(net.state_dict())
    net.eval()
    return net, log


def make_policy(cl, cfg, net):
    res, eye = res_mask(cl.n, cfg.reserved), np.eye(cl.n)

    def policy(s, e, d, tier):
        cost, cand = score(cl, cfg, res, s.queue, e, d)
        with torch.no_grad():
            v = net(torch.from_numpy(afterstate_features(s.queue[:, None, :] + eye))).numpy()
        return np.where(cand, cost + cfg.gamma * v, np.inf).argmin(-1)
    return policy


# ---------------------------------------------------------------- heuristics
def reservation_heuristic(cl, reserved):
    res = res_mask(cl.n, reserved)

    def policy(s, e, d, tier):
        lat, en, feas = cl.metrics(s.queue, e, d)
        sc = np.where(feas.any(-1, keepdims=True), lat / d[:, None] + en / cl.elim, lat)
        return np.where(candidate_mask(feas, res), sc, np.inf).argmin(-1)
    return policy


def sla_heuristic(s, e, d, tier):
    lat, en, feas = s.cl.metrics(s.queue, e, d)
    r, g = lat / d[:, None], en / s.cl.elim
    over = np.maximum(0.0, r - 1) + np.maximum(0.0, g - 1)
    return np.where(feas.any(-1), np.where(feas, r + g, np.inf).argmin(-1), over.argmin(-1))


def round_robin(s, e, d, tier):
    return np.full(len(e), s.t % s.cl.n)


def least_queue(s, e, d, tier):
    return s.queue.argmin(-1)


def eag(s, e, d, tier):
    ok = s.queue < 0.8 * s.cl.max_queue
    return np.where(ok.any(-1), np.where(ok, np.array(s.cl.eff), np.inf).argmin(-1),
                    s.queue.argmin(-1))


# ---------------------------------------------------------- scarcity / reserved
def scarcity(cl, samples=200_000, seed=12345):
    rng = np.random.default_rng(seed)
    e, d, _ = sample_tasks(rng, samples)
    f = cl.metrics(np.zeros(cl.n), e, d)[2]
    u = f & (f.sum(-1, keepdims=True) == 1)
    return u.mean(0), f.mean(0), float((~f.any(-1)).mean())


def select_reserved(cl, threshold=0.005, steps=2000):
    """train_v5.select_reserved_set for any cluster: validation seeds only."""
    cand = [i for i, p in enumerate(scarcity(cl)[0]) if p > threshold]
    trials = []
    for k in range(len(cand) + 1):
        for sub in itertools.combinations(cand, k):
            rows = evaluate(reservation_heuristic(cl, sub), cl, VAL_SEEDS, steps)
            trials.append((float(np.mean([r["SLA"] for r in rows])),
                           float(np.mean([r["Latency"] for r in rows])), sub))
    return min(trials)[2], trials


def save(path, net, cfg):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=net.state_dict(), cfg=json.dumps(asdict(cfg))), path)


def load(path, cl):
    b = torch.load(path, map_location="cpu", weights_only=True)
    cfg = VConfig(**json.loads(b["cfg"]))
    net = AfterstateValueNet(cl.n)
    net.load_state_dict(b["state"])
    net.eval()
    return net, cfg
