"""Why do violations happen? Evidence behind the V5 design (block 1000).

Every violated task is put in exactly one class:
  unavoidable : no node can serve it even with empty queues (the floor)
  wrong_choice: a feasible node existed at decision time but was not chosen
  blocked     : servable with empty queues, but no node was feasible any more
For blocked tasks we also record which nodes could have served them when idle.

    python -m hybrid_optimization.diagnose_violations
"""

import numpy as np
import pandas as pd
import torch

from .afterstate import node_metrics
from .run_paper_benchmark import FULL, OUT, build_policy
from .tail_metrics import DIRS

METHODS = [("Proposed SLA-DRL (notebook)", FULL["proposed"]), ("V3 Hybrid + Heuristic", range(3)),
           ("V4 Balanced", range(3)), ("SLA Heuristic", [-1]),
           ("V5 w/o Reservation (ablation)", FULL["v5_nores"]),
           ("Reservation only (ablation)", [-1]), ("V5 Reserved Afterstate DRL", FULL["v5"])]


def diagnose(method, seed, episodes=30, steps=4080):
    from .paper_benchmark import evaluate_notebook
    policy = build_policy(method, seed, DIRS)
    c = dict(tasks=0, unavoidable=0, wrong_choice=0, blocked=0, blocked_only_edge3=0,
             blocked_only_cloud=0, edge3_tasks=0, edge3_flexible=0)

    def rec(env, task, st):
        a = int(policy(env, task, st))
        _, _, now = node_metrics(env.queue, task["exec_time"], task["deadline"])
        _, _, idle = node_metrics(np.zeros(5), task["exec_time"], task["deadline"])
        c["tasks"] += 1
        if a == 3:
            c["edge3_tasks"] += 1
            c["edge3_flexible"] += bool(np.delete(now, 3).any())
        if not now[a]:
            if not idle.any():
                c["unavoidable"] += 1
            elif now.any():
                c["wrong_choice"] += 1
            else:
                c["blocked"] += 1
                c["blocked_only_edge3"] += bool(idle[3] and idle.sum() == 1)
                c["blocked_only_cloud"] += bool(idle[4] and idle.sum() == 1)
        return a
    evaluate_notebook(rec, episodes, steps, 1000)
    n = c["tasks"]
    return {"Method": method, "Training_seed": seed,
            **{f"{k}_pct": 100 * c[k] / n for k in ("unavoidable", "wrong_choice", "blocked")},
            "blocked_only_edge3_share": 100 * c["blocked_only_edge3"] / max(c["blocked"], 1),
            "blocked_only_cloud_share": 100 * c["blocked_only_cloud"] / max(c["blocked"], 1),
            "edge3_share_pct": 100 * c["edge3_tasks"] / n,
            "edge3_flexible_share": 100 * c["edge3_flexible"] / max(c["edge3_tasks"], 1)}


if __name__ == "__main__":
    torch.set_num_threads(1)
    df = pd.DataFrame([diagnose(m, s) for m, ss in METHODS for s in ss])
    df.to_csv(OUT / "violation_causes.csv", index=False)
    print(df.groupby("Method", sort=False).mean(numeric_only=True).round(3).to_string())
