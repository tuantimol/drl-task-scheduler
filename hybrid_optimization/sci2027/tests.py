"""python -m hybrid_optimization.sci2027.tests  (equivalence with the published code)"""
import time

import numpy as np
import torch

from .. import afterstate as A
from ..evaluate import sla_heuristic_policy
from ..paper_benchmark import (NOTEBOOK_BASELINES, evaluate_notebook, make_drl_policy,
                               train_notebook_proposed)
from . import rl_baselines as B
from . import value as V
from .cluster import DEFAULT as CL, evaluate, sample_tasks

torch.set_num_threads(1)
S = range(9000, 9002)


def same(name, old, new, **kw):
    o = evaluate_notebook(old, 2, 600, 9000, kw.get("load", 1.0), kw.get("burst"))
    n = evaluate(new, CL, S, 600, **kw)
    gap = max(abs(a[k] - b[j]) for a, b in zip(o, n) for k, j in
              (("SLA_Violation_pct", "SLA"), ("Latency_ms", "Latency"), ("Energy_J", "Energy"),
               ("P95_Latency_ms", "P95"), ("Gold_Violation_pct", "Gold")))
    assert gap < 1e-9, (name, gap)
    print(f"ok  {name}: max gap {gap:.1e}")


for kw in ({}, dict(load=0.75), dict(burst=(201, 400, 0.55))):
    same(f"SLA heuristic {kw}", sla_heuristic_policy, V.sla_heuristic, **kw)
for k, f in (("Round Robin", V.round_robin), ("Least Queue", V.least_queue), ("EAG", V.eag)):
    same(k, NOTEBOOK_BASELINES[k], f)
same("reservation only", A.make_reservation_heuristic([3]), V.reservation_heuristic(CL, [3]))
agent, _ = train_notebook_proposed(0, episodes=8, steps_per_ep=100)
same("DQN", make_drl_policy(agent), B.dqn_policy(CL, agent.model), load=0.75)

# value method: old penalty == no penalty, weights and actions identical
old_cfg = A.V5Config(seed=0, episodes=50, num_envs=25, reserved=[3])
old, _ = A.train_v5(old_cfg, log_every=0)
cfg = V.VConfig(seed=0, episodes=50, reserved=(3,), w_vio=0.0)
new, _ = V.train(CL, cfg)
assert all(torch.equal(a, b) for a, b in zip(old.parameters(), new.parameters()))
print("ok  training: weights bit-identical to train_v5 when w_vio = 0")
same("value policy", A.make_v5_policy(old, old_cfg), V.make_policy(CL, cfg, new), load=0.75)

# corrected term: non-zero exactly on blocked tasks
rng = np.random.default_rng(0)
e, d, _ = sample_tasks(rng, 20000)
q = rng.uniform(0, 20, (20000, 5))
lat, en, f = CL.metrics(q, e, d)
term = V.base_cost(CL, lat, en, f, e, d, 0, 0, 1.0)
serv = CL.servable(e, d)[:, 0]
none = ~f.any(-1)
chosen = np.where(none, term.min(-1), np.where(f, term, np.inf).min(-1))
assert np.array_equal(chosen == 1, none & serv) and (none & serv).any() and (none & ~serv).any()
print("ok  corrected term = 1 exactly on blocked tasks:", int((none & serv).sum()))
m = B.feas_mask(CL, q, e, d)
assert not (m & ~f)[~none].any()
print("ok  PPO mask never allows an infeasible node when a feasible one exists")
assert V.select_reserved(CL)[0] == (3,)
print("ok  automatic reserved set is {3} on the default cluster")
for name, fn in (("ppo 25k", lambda: B.train_ppo(CL, 0, decisions=25000)),
                 ("dqn 25k", lambda: B.train_dqn(CL, 0, episodes=50))):
    t = time.time(); fn(); print(name, round(time.time() - t, 1), "s")
