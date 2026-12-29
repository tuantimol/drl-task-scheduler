"""Check that each number quoted in the notes equals the CSV cell it describes.
    python -m hybrid_optimization.sci2027.check_numbers
Claim = (quoted text, cluster, scenario, method, column); the text must also
occur in the English notes (or, with a decimal comma, in the Vietnamese report).
"""
from pathlib import Path

import pandas as pd

from .analyze import OUT

ROOT = Path(__file__).resolve().parents[2]
P, X, D, S, H = "proposed", "ppo", "dqn", "sla_heuristic", "reserve_only"
NP, NV = "no_price", "no_penalty"
C = []


def add(col, cluster, scenario, **kw):
    C.extend((t, cluster, scenario, m, col) for m, t in kw.items())


add("SLA_mean", "base", "Main", proposed="4.39", reserve_only="4.40", dqn="6.48", no_price="4.55", ppo="4.42")
add("Floor_mean", "base", "Main", proposed="4.35")
add("SLA_std", "base", "Main", dqn="2.19")
add("Latency_mean", "base", "Main", proposed="37.8", ppo="40.4")
add("P95_mean", "base", "Main", proposed="72.0", sla_heuristic="69.3")
add("P99_mean", "base", "Main", proposed="81.8", sla_heuristic="80.8")
add("Energy_mean", "base", "Main", proposed="0.206", dqn="0.196", eag="0.188")
add("Avoidable_mean", "base", "Severe", proposed="0.37", ppo="0.99", sla_heuristic="1.31", reserve_only="2.27")
add("SLA_mean", "base", "Severe", proposed="4.63", no_price="4.59", no_penalty="4.88", reserve_only="6.54")
add("Latency_mean", "base", "Severe", proposed="43.5", ppo="56.8", sla_heuristic="39.8", no_penalty="38.4")
add("Avoidable_mean", "base", "Burst", proposed="0.40", ppo="0.59", reserve_only="1.38", sla_heuristic="2.92")
add("SLA_mean", "base", "Burst", proposed="4.66", no_price="4.76", no_penalty="5.97")
add("Avoidable_mean", "c10", "Severe", proposed="0.41", ppo="1.31")
add("Avoidable_mean", "c5", "Severe", proposed="0.87", ppo="2.43")
add("Avoidable_mean", "c1", "Severe", proposed="6.17", ppo="9.87")
add("Avoidable_mean", "c1", "Normal", proposed="1.45", ppo="1.28")
add("SLA_mean", "c1", "Burst", proposed="14.80", ppo="13.62")
add("Avoidable_mean", "base", "Err10Severe", proposed="2.88", sla_heuristic="2.05")
add("Avoidable_mean", "base", "Err30Severe", proposed="7.53", sla_heuristic="3.06")
# comparisons: (text, cluster, scenario, comparator, column)
T = [("0.03", "base", "Main", X, "Diff"), ("0.007", "base", "Main", X, "p_holm"),
     ("0.11", "base", "Main", H, "p_holm"), ("0.62", "base", "Severe", X, "Diff"),
     ("0.84", "base", "Severe", X, "lo"), ("0.40", "base", "Severe", X, "hi"),
     ("0.008", "base", "Burst", X, "p_holm"), ("0.008", "base", "Burst", NP, "p_holm"),
     ("0.20", "base", "Severe", NP, "p_holm"), ("0.20", "base", "Severe", NV, "p_holm"),
     ("0.40", "E050", "Severe", X, "p_holm")]

if __name__ == "__main__":
    s = pd.read_csv(OUT / "summary.csv").set_index(["Cluster", "Scenario", "Method"])
    c = pd.read_csv(OUT / "comparisons.csv")
    c = c[c.Metric == "SLA"].set_index(["Cluster", "Scenario", "Comparator"])
    en = "".join(p.read_text(encoding="utf8") for p in (ROOT / "paper_sci2027/tables").glob("*.tex"))
    vi = (ROOT / "hybrid_optimization/docs/latex/main.tex").read_text(encoding="utf8")
    bad = 0
    for src, rows in ((s, C), (c, T)):
        for t, *k, col in rows:
            v = f"{abs(src.loc[tuple(k), col]):.{len(t.split('.')[1])}f}"
            if v != t or t not in en:
                bad += 1
                print("MISMATCH", t, "csv", v, k, col, "" if t in en else "(not in notes)")
    lt = [("base", "Severe", X), ("base", "Main", NP), ("base", "Burst", NV)]
    assert all(c.loc[k, "p_holm"] < 0.001 for k in lt)
    print(len(C) + len(T), "claims checked,", bad, "mismatches")
