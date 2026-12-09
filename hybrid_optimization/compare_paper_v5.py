"""Evaluate V5 (500-episode training) on the Final Test protocol and plot the
4 main metrics next to Table 6 of the original paper.

    python -m hybrid_optimization.compare_paper_v5

Paper values: Yamsani & Chenna Reddy, "SLA aware deep reinforcement learning
for adaptive EdgeCloud task scheduling", Scientific Reports (2026), Table 6.
Different simulator - descriptive comparison, not a shared benchmark.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .afterstate import intrinsic_infeasible, load_v5, make_v5_policy
from .evaluate import evaluate_method, generate_workloads

PKG = Path(__file__).resolve().parent

PAPER = pd.DataFrame([
    ("FIFO", 31.5, 117.3, 0.48, 68.2),
    ("Round Robin", 27.8, 105.6, 0.44, 72.1),
    ("EAG", 22.4, 92.7, 0.36, 78.4),
    ("DRL-NSLA", 14.6, 81.2, 0.31, 85.3),
    ("SLA-DRL\n(paper)", 6.3, 63.9, 0.27, 94.1),
], columns=["Method", "SLA_Violation_pct", "Latency_ms", "Energy_J", "Completion_pct"])

SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
PAPER_GRAY, PAPER_PROPOSED, OURS = "#c9c8c3", "#8a8984", "#2a78d6"


def evaluate_v5(ckpt_root, seeds, episodes, steps, seed_start):
    wl = generate_workloads(seed_start, episodes, steps)
    floor = 100.0 * np.mean([bool(intrinsic_infeasible(t["exec_time"], t["deadline"]))
                             for tasks in wl for t in tasks])
    rows = []
    for s in seeds:
        net, cfg = load_v5(Path(ckpt_root) / f"seed_{s}")
        for r in evaluate_method("V5", make_v5_policy(net, cfg), wl, seed_start, 1.0):
            r["Training_seed"] = s
            rows.append(r)
        print(f"  evaluated seed {s}", flush=True)
    raw = pd.DataFrame(rows)
    raw["Completion_pct"] = raw["SLA_Success_pct"]
    return raw, floor


def plot(paper, ours, ours_sd, out_png, subtitle):
    metrics = [
        ("SLA_Violation_pct", "SLA violation (%)", "lower is better", "{:.2f}"),
        ("Latency_ms", "Average latency (ms)", "lower is better", "{:.1f}"),
        ("Energy_J", "Energy per task (J)", "lower is better", "{:.3f}"),
        ("Completion_pct", "Task completion within SLA (%)", "higher is better", "{:.1f}"),
    ]
    labels = list(paper.Method) + ["V5\n(ours)"]
    colors = [PAPER_GRAY] * (len(paper) - 1) + [PAPER_PROPOSED, OURS]
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.6), facecolor=SURFACE)
    for ax, (col, title, hint, fmt) in zip(axes, metrics):
        vals = list(paper[col]) + [ours[col]]
        errs = [0] * len(paper) + [ours_sd[col]]
        ax.set_facecolor(SURFACE)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=TEXT2, labelsize=8)
        bars = ax.bar(range(len(vals)), vals, color=colors, width=0.72,
                      edgecolor=SURFACE, linewidth=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v),
                    ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_xticks(range(len(vals)), labels, rotation=0, fontsize=8.5)
        ax.set_title(f"{title}\n", fontsize=10.5, color=TEXT, loc="left")
        ax.text(0, 1.02, hint, transform=ax.transAxes, fontsize=8, color=TEXT2)
        ax.set_ylim(0, max(vals) * 1.15)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (PAPER_GRAY, PAPER_PROPOSED, OURS)]
    fig.legend(handles, ["Paper baselines (Table 6)", "Paper proposed SLA-DRL (Table 6)",
                         "V5 Reserved Afterstate DRL - this repository (mean of 3 training seeds)"],
               loc="lower center", ncol=3, frameon=False, fontsize=9,
               labelcolor=TEXT2)
    fig.suptitle("SLA-aware Edge-Cloud scheduling: 4 main metrics vs. the original paper",
                 fontsize=12, color=TEXT, x=0.01, ha="left", y=0.995)
    fig.text(0.01, 0.905, subtitle, fontsize=8.5, color=TEXT2, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.89))
    fig.savefig(out_png, dpi=170, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", type=Path, default=PKG / "checkpoints" / "v5_500ep")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--steps", type=int, default=4080)
    ap.add_argument("--seed-start", type=int, default=5000)
    ap.add_argument("--results", type=Path, default=PKG / "docs" / "results" / "v5_500ep")
    ap.add_argument("--figure", type=Path,
                    default=PKG / "docs" / "figures" / "V5_03_vs_Paper_4_Metrics.png")
    args = ap.parse_args()
    torch.set_num_threads(1)
    args.results.mkdir(parents=True, exist_ok=True)

    raw, floor = evaluate_v5(args.checkpoints, args.seeds, args.episodes,
                             args.steps, args.seed_start)
    cols = ["SLA_Violation_pct", "Latency_ms", "Energy_J", "Completion_pct",
            "Gold_Violation_pct", "P95_Latency_ms"]
    per_seed = raw.groupby("Training_seed")[cols].mean()
    mean, sd = per_seed.mean(), per_seed.std(ddof=1)
    raw.to_csv(args.results / "final_test_raw.csv", index=False)
    per_seed.to_csv(args.results / "final_test_per_training_seed.csv")
    table = PAPER.copy()
    table["Method"] = table["Method"].str.replace("\n", " ")
    table["Source"] = "Paper Table 6"
    ours = {"Method": "V5 Reserved Afterstate DRL (500 episodes)",
            **{c: mean[c] for c in PAPER.columns[1:]},
            "Source": "This repo, Final Test, mean of 3 training seeds"}
    table = pd.concat([table, pd.DataFrame([ours])], ignore_index=True)
    table.to_csv(args.results / "comparison_with_paper.csv", index=False)
    (args.results / "summary.json").write_text(json.dumps({
        "protocol": f"{args.episodes} x {args.steps} tasks, seeds "
                    f"{args.seed_start}-{args.seed_start + args.episodes - 1}, drain 1.0",
        "training": "500 episodes x 500 tasks, 25 parallel envs, seeds " + str(args.seeds),
        "intrinsic_floor_pct": floor,
        "mean": mean.to_dict(), "training_seed_sd": sd.to_dict(),
    }, indent=2))

    subtitle = (f"V5: Final Test of this repository's simulator ({args.episodes} x {args.steps:,} tasks, "
                f"seeds {args.seed_start}-{args.seed_start + args.episodes - 1}); trained 500 episodes x 500 tasks. "
                f"Paper values copied from Table 6 (different simulator) - descriptive comparison, "
                f"not a shared benchmark. Unavoidable-violation floor here: {floor:.2f}%.")
    subtitle += (f"\nV5 training-seed SD: SLA {sd['SLA_Violation_pct']:.3f} pp, latency "
                 f"{sd['Latency_ms']:.2f} ms, energy {sd['Energy_J']:.4f} J.")
    plot(PAPER, mean, sd, args.figure, subtitle)
    print(table.round(3).to_string())
    print("SD:", sd.round(4).to_dict())
    print("figure:", args.figure)


if __name__ == "__main__":
    main()
