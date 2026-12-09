"""Figures for the V5 results (reads docs/results/v5, writes docs/figures)."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PKG = Path(__file__).resolve().parent
RES = PKG / "docs" / "results" / "v5"
FIG = PKG / "docs" / "figures"

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT2 = "#52514e"
GRID = "#e4e3df"
HIGHLIGHT = "#2a78d6"   # V5
ABLATION = "#9fb8d9"
NEUTRAL = "#b9b8b3"
V5 = "V5 Reserved Afterstate DRL"

SHORT = {
    "SLA Heuristic": "SLA Heuristic",
    "Best Cost-only": "Best Cost-only",
    "V1 Corrected DQN": "V1 DQN",
    "V3 Hybrid + Heuristic": "V3 Hybrid",
    "V4 Balanced": "V4 Balanced",
    "Reservation Heuristic (ablation, no learning)": "Reservation only\n(ablation)",
    "V5 w/o Reservation (ablation)": "V5 w/o reservation\n(ablation)",
    V5: "V5 (ours)",
}


def color(m):
    if m == V5:
        return HIGHLIGHT
    if "ablation" in m:
        return ABLATION
    return NEUTRAL


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def final_bars():
    df = pd.read_csv(RES / "final_summary.csv")
    floor = json.loads((RES / "intrinsic_floor.json").read_text())["final"]
    panels = [("SLA_Violation_pct", "SLA violation (%)  - lower is better", "{:.2f}"),
              ("Latency_ms", "Latency (ms)  - lower is better", "{:.1f}"),
              ("Energy_J", "Energy (J/task)  - lower is better", "{:.3f}")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), facecolor=SURFACE)
    for ax, (col, title, fmt) in zip(axes, panels):
        style(ax)
        d = df.sort_values(col)
        labels = [SHORT[m] for m in d.Method]
        bars = ax.bar(labels, d[col], color=[color(m) for m in d.Method],
                      width=0.7, edgecolor=SURFACE, linewidth=2)
        for b, v, m in zip(bars, d[col], d.Method):
            if m in (V5, "SLA Heuristic"):
                ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v),
                        ha="center", va="bottom", fontsize=8, color=TEXT)
        if col == "SLA_Violation_pct":
            ax.axhline(floor, color=TEXT2, linestyle="--", linewidth=1)
            ax.text(len(d) - 0.5, floor, f"intrinsic floor {floor:.2f}%",
                    ha="right", va="bottom", fontsize=8, color=TEXT2)
            ax.set_ylim(floor - 0.6, d[col].max() * 1.04)
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        ax.tick_params(axis="x", rotation=55)
        plt.setp(ax.get_xticklabels(), ha="right")
    fig.suptitle("Final Test (30 x 4,080 tasks, seeds 5000-5029)  -  V5 is mean of 3 training seeds",
                 fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "V5_01_Final_Test.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def load_lines():
    df = pd.read_csv(RES / "load_summary.csv")
    order = ["Light", "Normal", "Heavy", "Severe"]
    keep = ["SLA Heuristic", "Best Cost-only", "V4 Balanced", V5]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), facecolor=SURFACE)
    for ax, col, title in [(axes[0], "SLA_Violation_pct", "SLA violation (%) vs load"),
                           (axes[1], "Latency_ms", "Latency (ms) vs load")]:
        style(ax)
        for m in keep:
            d = df[df.Method == m].set_index("Scenario").loc[order]
            c = HIGHLIGHT if m == V5 else {"SLA Heuristic": "#52514e",
                                           "Best Cost-only": "#8a8984",
                                           "V4 Balanced": "#b9b8b3"}[m]
            ax.plot(order, d[col], color=c, linewidth=2, marker="o", markersize=8,
                    markeredgecolor=SURFACE, markeredgewidth=2)
            ax.annotate(SHORT[m], (3, d[col].iloc[-1]), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=8, color=TEXT2)
        ax.set_xlim(-0.2, 3.9)
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        ax.set_xticks(range(4), ["Light\n(x1.25)", "Normal\n(x1.0)", "Heavy\n(x0.85)", "Severe\n(x0.75)"])
    fig.suptitle("Load sensitivity (seeds 6000-6009, drain factor in brackets)",
                 fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "V5_02_Load_Sensitivity.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    final_bars()
    load_lines()
    print("figures written to", FIG)
