"""LaTeX tables generated from summary.csv / comparisons.csv (no hand-typed numbers).
    python -m hybrid_optimization.sci2027.tables
"""
from pathlib import Path

import pandas as pd

from .analyze import OUT

TEX = Path(__file__).resolve().parents[2] / "paper_sci2027" / "tables"
NAMES = {"proposed": r"\method{} (proposed)", "ppo": "Masked PPO", "dqn": "DQN (SLA-DRL style)",
         "sla_heuristic": "SLA heuristic", "round_robin": "Round robin", "least_queue": "Least queue",
         "eag": "Energy-aware greedy", "no_penalty": r"No blocked-task cost",
         "no_price": r"No scarcity price", "reserve_only": r"Hard reservation only"}


def pm(r, k, d=2):
    m, s = r[f"{k}_mean"], r[f"{k}_std"]
    return f"{m:.{d}f}" if pd.isna(s) else f"{m:.{d}f}$\\pm${s:.{d}f}"


def best(vals, texts):
    lo = min(round(v, 2) for v in vals)
    return [rf"\textbf{{{t}}}" if round(v, 2) == lo else t for v, t in zip(vals, texts)]


def main_table(s):
    ms = ["round_robin", "least_queue", "eag", "sla_heuristic", "dqn", "ppo", "proposed",
          "no_penalty", "no_price", "reserve_only"]
    b = s.loc["base"]
    cols = [("Main", "SLA", 2), ("Main", "Latency", 1), ("Main", "P95", 1), ("Main", "P99", 1),
            ("Main", "Energy", 3), ("Severe", "SLA", 2), ("Burst", "SLA", 2)]
    cells = {}
    for sc, k, d in cols:
        r = [b.loc[(sc, m)] for m in ms]
        t = [pm(x, k, d) if k == "SLA" else f"{x[k + '_mean']:.{d}f}" for x in r]
        cells[(sc, k)] = best([x[k + "_mean"] for x in r], t) if k == "SLA" else t
    lines = []
    for i, m in enumerate(ms):
        if m == "no_penalty":
            lines.append(r"\midrule \multicolumn{8}{l}{\textit{Ablations}} \\")
        lines.append(" & ".join([NAMES[m]] + [cells[c[:2]][i] for c in cols]) + r" \\")
    fl = [b.loc[(sc, "proposed")]["Floor_mean"] for sc in ("Main", "Severe", "Burst")]
    lines.append(rf"\midrule Unavoidable floor & {fl[0]:.2f} & -- & -- & -- & -- & {fl[1]:.2f} & {fl[2]:.2f} \\")
    return "\n".join([r"\begin{tabular}{@{}l@{\hspace{4pt}}c@{\hspace{5pt}}c@{\hspace{5pt}}c@{\hspace{5pt}}c@{\hspace{5pt}}c@{\hspace{5pt}}c@{\hspace{5pt}}c@{}}",
                      r"\toprule", r" & \multicolumn{5}{c}{Normal load} & Severe & Burst \\",
                      r"\cmidrule(lr){2-6}\cmidrule(lr){7-7}\cmidrule(l){8-8}",
                      r"Method & Viol.\ (\%) & Mean & P95 & P99 & Energy & Viol.\ (\%) & Viol.\ (\%) \\",
                      r" & & (ms) & (ms) & (ms) & (J) & & \\", r"\midrule",
                      *lines, r"\bottomrule", r"\end{tabular}"]) + "\n"


def sens_table(s):
    ms = ["proposed", "ppo", "dqn", "sla_heuristic", "reserve_only"]
    rows = [("Default", "base", ""), ("$E_{\\max}=0.5$\\,J", "E050", ""),
            ("$c=10$", "c10", ""), ("$c=5$", "c5", ""), ("$c=1$", "c1", ""),
            ("Error $\\pm10\\,\\%$", "base", "Err10"), ("Error $\\pm20\\,\\%$", "base", "Err20"),
            ("Error $\\pm30\\,\\%$", "base", "Err30")]
    out = []
    for lab, c, pre in rows:
        cells = []
        for load in ("Normal", "Severe"):
            r = [s.loc[(c, pre + load, m)]["Avoidable_mean"] for m in ms]
            cells += best(r, [f"{v:.2f}" for v in r])
        out.append(" & ".join([lab] + cells) + r" \\")
        if c == "base" and not pre or c == "E050" or c == "c1":
            out.append(r"\addlinespace[2pt]")
    head = " & ".join(["\\method{}", "PPO", "DQN", "Heur.", "Hard"] * 2)
    return "\n".join([r"\setlength{\tabcolsep}{3.5pt}\begin{tabular}{@{}l*{10}{c}@{}}", r"\toprule",
                      r" & \multicolumn{5}{c}{Normal load} & \multicolumn{5}{c}{Severe load} \\",
                      r"\cmidrule(lr){2-6}\cmidrule(l){7-11}", rf"Setting & {head} \\", r"\midrule",
                      *out, r"\bottomrule", r"\end{tabular}"]) + "\n"


def main():
    s = pd.read_csv(OUT / "summary.csv").set_index(["Cluster", "Scenario", "Method"]).sort_index()
    (TEX / "main.tex").write_text(main_table(s), encoding="utf8")
    (TEX / "sensitivity.tex").write_text(sens_table(s), encoding="utf8")
    print("tables written to", TEX)


if __name__ == "__main__":
    main()
