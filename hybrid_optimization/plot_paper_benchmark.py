"""Figures for the notebook (paper-reproduction) benchmark.

    python -m hybrid_optimization.plot_paper_benchmark
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .paper_benchmark import NOTEBOOK_REFERENCE, PAPER_TABLE6

PKG = Path(__file__).resolve().parent
RES = PKG / "docs" / "results" / "paper_benchmark"
FIG = PKG / "docs" / "figures"

SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
PAPER_C, NB_C, OTHER_C, V5_C = "#d6d5d0", "#8a8984", "#b9b8b3", "#2a78d6"
V5 = "V5 Reserved Afterstate DRL"
PROPOSED = "Proposed SLA-DRL (notebook)"


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT2, labelsize=8)


def fig_main_5metrics(summary):
    """Paper Table 6 | notebook baselines re-run | Proposed (10 seeds) | V5 (10 seeds)."""
    s = summary.set_index("Method")
    cols = [("SLA_Violation_pct", "SLA violation (%)", "lower is better", "{:.2f}", 0),
            ("Latency_ms", "Average latency (ms)", "lower is better", "{:.1f}", 1),
            ("Energy_J", "Energy per task (J)", "lower is better", "{:.3f}", 3),
            ("Completion_pct", "Task completion within SLA (%)", "higher is better", "{:.1f}", 2),
            ("Cumulative_Reward", "Cumulative reward / episode", "higher is better", "{:.0f}", 4)]
    bars = [("SLA-DRL\n(paper\nTable 6)", "paper", None),
            ("Round\nRobin\n(re-run)", "nb", "Round Robin"),
            ("SLA\nHeuristic", "other", "SLA Heuristic"),
            ("V4\nBalanced", "other", "V4 Balanced"),
            ("Proposed\nSLA-DRL\n(notebook)", "prop", PROPOSED),
            ("V5\n(ours)", "v5", V5)]
    colors = {"paper": PAPER_C, "nb": OTHER_C, "other": OTHER_C, "prop": NB_C, "v5": V5_C}
    fig, axes = plt.subplots(1, 5, figsize=(22, 5.4), facecolor=SURFACE)
    for ax, (col, title, hint, fmt, pidx) in zip(axes, cols):
        _style(ax)
        vals, errs, cs = [], [], []
        for label, kind, m in bars:
            if kind == "paper":
                vals.append(PAPER_TABLE6["SLA-DRL"][pidx]); errs.append(0)
            else:
                vals.append(s.loc[m, col]); errs.append(np.nan_to_num(s.loc[m].get(col + "_SD", 0)))
            cs.append(colors[kind])
        x = np.arange(len(vals))
        b = ax.bar(x, vals, color=cs, width=0.7, edgecolor=SURFACE, linewidth=2)
        for xi, v, e in zip(x, vals, errs):
            if e > 0:
                ax.errorbar(xi, v, yerr=e, color=TEXT, capsize=3, linewidth=1)
            ax.text(xi, v + e, fmt.format(v), ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_xticks(x, [b_[0] for b_ in bars], fontsize=7.5)
        ax.set_title(title + "\n", fontsize=10.5, color=TEXT, loc="left")
        ax.text(0, 1.02, hint, transform=ax.transAxes, fontsize=8, color=TEXT2)
        ax.set_ylim(0, max(v + e for v, e in zip(vals, errs)) * 1.18)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (PAPER_C, OTHER_C, NB_C, V5_C)]
    fig.legend(handles, ["Paper Table 6 (reported)", "Baselines re-run on the notebook benchmark",
                         "Proposed SLA-DRL, notebook code, 10 training seeds (error bar = SD)",
                         "V5, 10 training seeds (error bar = SD)"],
               loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=TEXT2)
    fig.suptitle("Notebook benchmark (paper reproduction): 30 x 4,080 tasks per block, 4 held-out blocks",
                 fontsize=12, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(FIG / "PB_01_Main_5_Metrics.png", dpi=170, facecolor=SURFACE)
    plt.close(fig)


def fig_seed_distribution(raw):
    sl = raw.groupby(["Method", "Training_seed"])["SLA_Violation_pct"].mean().reset_index()
    order = [PROPOSED, "V3 Hybrid + Heuristic", "V4 Balanced", "V5 w/o Reservation (ablation)", V5]
    fixed = ["SLA Heuristic", "Best Cost-only", "Reservation only (ablation)"]
    fig, ax = plt.subplots(figsize=(11, 4.8), facecolor=SURFACE)
    _style(ax)
    rng = np.random.default_rng(0)
    for i, m in enumerate(order):
        v = sl[sl.Method == m]["SLA_Violation_pct"].to_numpy()
        c = V5_C if m == V5 else NB_C
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=46, color=c,
                   edgecolor=SURFACE, linewidth=1.5, zorder=3)
        ax.hlines(v.mean(), i - 0.25, i + 0.25, color=TEXT, linewidth=1.5, zorder=4)
        ax.text(i + 0.3, v.mean(), f"{v.mean():.2f}", va="center", fontsize=8, color=TEXT)
    fv = {m: sl[sl.Method == m]["SLA_Violation_pct"].mean() for m in fixed}
    for m, v in fv.items():
        ax.axhline(v, color=TEXT2, linestyle=(0, (4, 3)), linewidth=0.9)
    ax.text(len(order) - 0.4, max(fv["SLA Heuristic"], fv["Best Cost-only"]) + 0.08,
            f"SLA Heuristic {fv['SLA Heuristic']:.2f} / Best Cost-only {fv['Best Cost-only']:.2f}",
            fontsize=7.5, color=TEXT2, va="bottom", ha="right")
    ax.text(0.6, fv["Reservation only (ablation)"] - 0.08,
            f"Reservation only (ablation) {fv['Reservation only (ablation)']:.2f}",
            fontsize=7.5, color=TEXT2, va="top", ha="left")
    ax.set_yscale("log")
    from matplotlib.ticker import FixedLocator, NullLocator, FormatStrFormatter
    ax.yaxis.set_major_locator(FixedLocator([4, 5, 6, 7, 8, 10]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.set_xticks(range(len(order)), ["Proposed SLA-DRL\n(notebook)", "V3", "V4 Balanced",
                                      "V5 w/o\nreservation", "V5 (ours)"], fontsize=8.5)
    ax.set_ylabel("SLA violation (%), log scale", color=TEXT2, fontsize=9)
    ax.set_title("SLA violation per training seed (dots) and mean (bar), all 4 blocks",
                 fontsize=10.5, color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "PB_02_Seed_Distribution.png", dpi=170, facecolor=SURFACE)
    plt.close(fig)


def fig_load_burst(load, burst):
    keep = ["SLA Heuristic", "V4 Balanced", PROPOSED, V5]
    shade = {"SLA Heuristic": "#52514e", "V4 Balanced": "#b9b8b3", PROPOSED: "#8a8984", V5: V5_C}
    order = ["Light", "Normal", "Heavy", "Severe"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    _style(ax)
    for m in keep:
        d = load[load.Method == m].set_index("Scenario").loc[order]
        ax.plot(order, d["SLA_Violation_pct_mean"], color=shade[m], linewidth=2, marker="o",
                markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
        ax.annotate(m.replace(" (notebook)", ""), (3, d["SLA_Violation_pct_mean"].iloc[-1]),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=8, color=TEXT2)
    ax.set_xlim(-0.2, 4.2)
    ax.set_yscale("log")
    from matplotlib.ticker import FixedLocator, NullLocator, FormatStrFormatter
    ax.yaxis.set_major_locator(FixedLocator([4, 5, 6, 8, 10, 12]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.set_title("SLA violation (%) vs load (drain x1.25 / 1.0 / 0.85 / 0.75)",
                 fontsize=10.5, color=TEXT, loc="left")
    ax = axes[1]
    _style(ax)
    b = burst[burst.Scenario == "Burst"].set_index("Method").loc[keep]
    ax.bar(range(len(keep)), b["SLA_Violation_pct_mean"], color=[shade[m] for m in keep],
           width=0.65, edgecolor=SURFACE, linewidth=2)
    for i, v in enumerate(b["SLA_Violation_pct_mean"]):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(keep)), ["SLA\nHeuristic", "V4\nBalanced", "Proposed\n(notebook)", "V5\n(ours)"],
                  fontsize=8)
    ax.set_title("Burst: drain x0.55 on steps 201-400", fontsize=10.5, color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "PB_03_Load_Burst.png", dpi=170, facecolor=SURFACE)
    plt.close(fig)


def fig_forest(comp):
    c = comp[comp.Metric == "SLA_Violation_pct"].copy()
    c = c[~c.Comparator.isin(["FIFO", "EAG", "DRL-NSLA"])]   # off-scale; reported in table
    c = c.sort_values("Diff")
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(c) + 1.4), facecolor=SURFACE)
    _style(ax)
    ax.xaxis.grid(True, color=GRID)
    ax.yaxis.grid(False)
    y = np.arange(len(c))
    ax.hlines(y, c.CI95_lo, c.CI95_hi, color=V5_C, linewidth=2)
    ax.scatter(c.Diff, y, color=V5_C, s=40, zorder=3, edgecolor=SURFACE, linewidth=1.5)
    ax.axvline(0, color=TEXT2, linewidth=1)
    ax.set_yticks(y, [f"{m}   (Holm p={p:.1e})" for m, p in zip(c.Comparator, c.p_holm)], fontsize=8)
    ax.set_xscale("symlog", linthresh=0.1)
    from matplotlib.ticker import FixedLocator, FormatStrFormatter
    ax.xaxis.set_major_locator(FixedLocator([-10, -3, -1, -0.3, -0.1, 0, 0.1, 0.3, 1]))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.set_xlim(-14, 1.6)
    for yi, d in zip(y, c.Diff):
        ax.text(d, yi + 0.22, f"{d:+.2f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
    ax.set_xlabel("V5 minus comparator, SLA violation (percentage points); left of 0 = V5 better",
                  fontsize=8.5, color=TEXT2)
    ax.set_title("Difference in SLA violation with 95% CI (seed-level), all 4 blocks",
                 fontsize=10.5, color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "PB_04_Forest_SLA.png", dpi=170, facecolor=SURFACE)
    plt.close(fig)


def main():
    summary = pd.read_csv(RES / "summary_all_blocks.csv")
    raw = pd.concat([pd.read_csv(p) for p in sorted(RES.glob("raw_main_*.csv"))])
    fig_main_5metrics(summary)
    fig_seed_distribution(raw)
    load = pd.read_csv(RES / "summary_load.csv")
    burst = pd.read_csv(RES / "summary_burst.csv")
    fig_load_burst(load, burst)
    fig_forest(pd.read_csv(RES / "comparisons_all_blocks.csv"))
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
