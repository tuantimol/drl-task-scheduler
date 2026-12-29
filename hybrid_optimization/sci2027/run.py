"""Experiments for the SCI-2027 paper. Resumable; finished files are skipped.

    python -m hybrid_optimization.sci2027.run tune       # validation seeds 9000-9005 only
    python -m hybrid_optimization.sci2027.run train
    python -m hybrid_optimization.sci2027.run evaluate   # new test blocks 20000-20300
    (add --quick for a smoke test in runs/sci2027_quick)

PROTOCOL (fixed before any test result was computed)
* selection: lowest mean SLA violation over {Normal, Severe, Burst} on validation
  episodes, averaged over training seeds 100-102; ties broken by latency.
* final training seeds 0-9 are disjoint from the tuning seeds 100-102.
* test blocks 20000/20100/20200/20300 were never used before this study.
* every learned method gets 250,000 scheduling decisions and random load.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import rl_baselines as B
from . import value as V
from .cluster import DEFAULT, Cluster, evaluate

PKG = Path(__file__).resolve().parents[1]
CK, OUT = PKG / "checkpoints" / "sci2027", PKG / "docs" / "results" / "sci2027"
BLOCKS = [20000, 20100, 20200, 20300]
LOADS = {"Light": 1.25, "Normal": 1.0, "Heavy": 0.85, "Severe": 0.75}
BURST = (201, 400, 0.55)
CLUSTERS = {"base": DEFAULT, "E050": replace(DEFAULT, elim=0.5),
            "c1": Cluster.with_concurrency(1), "c5": Cluster.with_concurrency(5),
            "c10": Cluster.with_concurrency(10)}
GRID = {
    "value": [dict(w_vio=w, price=p) for w in (0.0, 1.0, 3.0, 10.0) for p in (0.0, 0.05, 0.1, 0.2)],
    "ppo": [dict(w_vio=w, lr=l, ent=h) for w in (0.0, 1.0, 3.0, 10.0) for l in (3e-4, 1e-3)
            for h in (0.0, 0.01)],
    "dqn": [dict(lr=l) for l in (3e-4, 1e-3)],
}
LEARNED = ("proposed", "no_penalty", "no_price", "ppo", "dqn")
FIXED = ("reserve_only", "sla_heuristic", "round_robin", "least_queue", "eag")


def fit(kind, cl, seed, params, reserved, path, quick=False):
    """Train one model, save it, return its policy."""
    torch.set_num_threads(1)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ep = 50 if quick else 500
    t0 = time.time()
    if kind == "value":
        cfg = V.VConfig(seed=seed, reserved=tuple(reserved), episodes=ep, **params)
        net, log = V.train(cl, cfg)
        V.save(path, net, cfg)
    elif kind == "ppo":
        net, log = B.train_ppo(cl, seed, decisions=ep * 500, **params)
        torch.save(net.state_dict(), path)
    else:
        net, log = B.train_dqn(cl, seed, episodes=ep, **params)
        torch.save(net.state_dict(), path)
    pd.DataFrame(log).to_csv(path.with_suffix(".csv"), index=False)
    return round(time.time() - t0, 1)


def load_policy(method, cl, reserved, path=None):
    if method in ("proposed", "no_penalty", "no_price", "value"):
        net, cfg = V.load(path, cl)
        return V.make_policy(cl, cfg, net)
    if method == "ppo":
        net = B.ActorCritic(cl.n)
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return B.ppo_policy(cl, net.eval())
    if method == "dqn":
        net = B.DQNAgent(4 * cl.n + 4, cl.n).model
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return B.dqn_policy(cl, net.eval())
    if method == "reserve_only":
        return V.reservation_heuristic(cl, reserved)
    return getattr(V, method)


def pool(workers, fn, jobs, label):
    print(f"[{label}] {len(jobs)} jobs", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(fn, *j): j for j in jobs}
        for k, f in enumerate(as_completed(futs), 1):
            yield f.result()
            if k % 10 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------------- tuning
def tune_job(kind, i, seed, quick, ck):
    torch.set_num_threads(1)
    path = Path(ck) / "tune" / f"{kind}_{i}_{seed}.pt"
    res = (3,)
    if not path.exists():
        fit(kind, DEFAULT, seed, GRID[kind][i], res, path, quick)
    pol, row = load_policy(kind, DEFAULT, res, path), dict(kind=kind, i=i, seed=seed, **GRID[kind][i])
    steps = 500 if quick else 2000
    for name, kw in (("Normal", {}), ("Severe", dict(load=0.75)), ("Burst", dict(burst=BURST))):
        r = pd.DataFrame(evaluate(pol, DEFAULT, V.VAL_SEEDS, steps, **kw))
        row[f"SLA_{name}"], row[f"Lat_{name}"] = r.SLA.mean(), r.Latency.mean()
    row["score"] = np.mean([row[f"SLA_{n}"] for n in ("Normal", "Severe", "Burst")])
    row["lat"] = np.mean([row[f"Lat_{n}"] for n in ("Normal", "Severe", "Burst")])
    return row


def tune(a):
    seeds = {"value": (100, 101, 102), "ppo": (100, 101, 102), "dqn": (100, 101)}
    jobs = [(k, i, s, a.quick, str(a.ck)) for k in ("dqn", "value", "ppo")
            for i in range(len(GRID[k])) for s in (seeds[k][:1] if a.quick else seeds[k])]
    df = pd.DataFrame(list(pool(a.workers, tune_job, jobs, "tune")))
    df.sort_values(["kind", "i", "seed"]).to_csv(a.out / "tuning.csv", index=False)
    best = {}
    for k, g in df.groupby("kind"):
        m = g.groupby("i")[["score", "lat"]].mean().sort_values(["score", "lat"])
        best[k] = GRID[k][int(m.index[0])]
    print(json.dumps(best, indent=2))
    (a.out / "selected.json").write_text(json.dumps(best, indent=2))


# ---------------------------------------------------------------------- final
def specs(a):
    """(cluster, method, kind, seed, params) for every learned model."""
    best = json.loads((a.out / "selected.json").read_text())
    val = best["value"]
    par = {"proposed": ("value", val), "no_penalty": ("value", {**val, "w_vio": 0.0}),
           "no_price": ("value", {**val, "price": 0.0}), "ppo": ("ppo", best["ppo"]),
           "dqn": ("dqn", best["dqn"])}
    n = lambda k: 1 if a.quick else k
    out = [("base", m, *par[m], s) for m in LEARNED
           for s in range(n(10 if m in ("proposed", "ppo", "dqn", "no_penalty") else 5))]
    out += [(c, m, *par[m], s) for c in CLUSTERS if c != "base"
            for m in ("proposed", "ppo", "dqn") for s in range(n(5))]
    return out


def reserved_sets(a):
    p = a.out / "reserved.json"
    if not p.exists():
        d = {}
        for c, cl in CLUSTERS.items():
            u, f, floor = V.scarcity(cl)
            best, trials = V.select_reserved(cl)
            d[c] = dict(reserved=list(best), unique=u.tolist(), feasible=f.tolist(),
                        floor_pct=100 * floor, trials=trials)
        p.write_text(json.dumps(d, indent=2, default=float))
    return {k: tuple(v["reserved"]) for k, v in json.loads(p.read_text()).items()}


def train_job(c, m, kind, params, s, reserved, quick, ck):
    p = Path(ck) / c / m / f"seed_{s}.pt"
    return c, m, s, fit(kind, CLUSTERS[c], s, params, reserved, p, quick)


def train(a):
    res = reserved_sets(a)
    jobs = [(*sp, res[sp[0]], a.quick, str(a.ck)) for sp in specs(a)
            if not (a.ck / sp[0] / sp[1] / f"seed_{sp[4]}.pt").exists()]
    jobs.sort(key=lambda j: j[1] != "dqn")           # slow jobs first
    t = pd.DataFrame(list(pool(a.workers, train_job, jobs, "train")),
                     columns=["cluster", "method", "seed", "seconds"])
    if len(t):
        t.to_csv(a.out / f"training_time_{int(time.time())}.csv", index=False)


def eval_job(c, m, s, reserved, quick, ck):
    torch.set_num_threads(1)
    cl = CLUSTERS[c]
    pol = load_policy(m, cl, reserved, Path(ck) / c / m / f"seed_{s}.pt")
    ep, main, short = (2, 300, 300) if quick else (30, 4080, 1000)
    if c == "base":
        sc = [("Main", main, {})]
        sc += [(n, short, dict(load=f)) for n, f in LOADS.items()]
        sc += [("Burst", short, dict(burst=BURST))]
        sc += [(f"Err{int(100 * x)}{n}", short, dict(est_error=x, load=LOADS[n]))
               for x in (0.1, 0.2, 0.3) for n in ("Normal", "Severe")]
    else:
        sc = [(n, short, dict(load=LOADS[n])) for n in ("Normal", "Severe")]
        sc += [("Burst", short, dict(burst=BURST))]
    rows = []
    for name, steps, kw in sc:
        for b in BLOCKS[:1] if quick else BLOCKS:
            for r in evaluate(pol, cl, range(b, b + ep), steps, **kw):
                rows.append(dict(Cluster=c, Method=m, TrainSeed=s, Scenario=name, Block=b, **r))
    return rows


def evaluate_all(a):
    res = reserved_sets(a)
    raw = a.out / "raw"
    raw.mkdir(exist_ok=True)
    jobs = [(c, m, s) for c, m, _, _, s in specs(a)]
    jobs += [("base", m, -1) for m in FIXED]
    jobs += [(c, m, -1) for c in CLUSTERS if c != "base" for m in ("reserve_only", "sla_heuristic")]
    todo = [(c, m, s, res[c], a.quick, str(a.ck)) for c, m, s in jobs
            if not (raw / f"{c}_{m}_{s}.csv").exists()
            and (s < 0 or (a.ck / c / m / f"seed_{s}.pt").exists())]
    for rows in pool(a.workers, eval_job, todo, "evaluate"):
        r = rows[0]
        pd.DataFrame(rows).to_csv(raw / f"{r['Cluster']}_{r['Method']}_{r['TrainSeed']}.csv",
                                  index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tune", "train", "evaluate"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    q = PKG / "runs" / "sci2027_quick"
    a.ck, a.out = (q / "ck", q / "results") if a.quick else (CK, OUT)
    a.out.mkdir(parents=True, exist_ok=True)
    {"tune": tune, "train": train, "evaluate": evaluate_all}[a.stage](a)
