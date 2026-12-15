"""PB_05: latency percentiles and node shares (from summary_tail_metrics.csv).

    python -m hybrid_optimization.plot_tail_metrics
"""

import matplotlib.pyplot as plt
import pandas as pd

from .plot_paper_benchmark import FIG, GRID, NB_C, PROPOSED, RES, SURFACE, TEXT, TEXT2, V5, V5_C, _style

METHODS = [(PROPOSED, "SLA-DRL tái lập"), ("V3 Hybrid + Heuristic", "V3"),
           ("V4 Balanced", "V4 Balanced"), ("Round Robin", "Round Robin / Least Queue"),
           ("SLA Heuristic", "SLA Heuristic"), ("Reservation only (ablation)", "Chỉ giữ chỗ"),
           ("V5 w/o Reservation (ablation)", "V5 bỏ giữ chỗ"), (V5, "V5")]
NODE_C = ["#e4e3df", "#cfcec9", "#b3b2ad", "#c2601f", "#52514e"]


def main():
    s = pd.read_csv(RES / "summary_tail_metrics.csv").set_index(["Group", "Method"])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 4.8), facecolor=SURFACE,
                                 gridspec_kw={"width_ratios": [1.15, 1]})
    _style(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    for i, (m, label) in enumerate(reversed(METHODS)):
        r, c = s.loc[("Main", m)], V5_C if m == V5 else NB_C
        ax.plot([r.P50_ms, r.P99_ms], [i, i], color=c, lw=2, zorder=2)
        for col, mk in (("P50_ms", "o"), ("P95_ms", "s"), ("P99_ms", "D")):
            ax.scatter(r[col], i, color=c, marker=mk, s=42, zorder=3)
            ax.annotate(f"{r[col]:.1f}", (r[col], i), xytext=(0, 7), ha="center",
                        textcoords="offset points", fontsize=7.5, color=TEXT)
    ax.set_yticks(range(len(METHODS)), [l for _, l in reversed(METHODS)], fontsize=9)
    ax.set_ylim(-0.6, len(METHODS) - 0.3)
    for mk, n in (("o", "P50"), ("s", "P95"), ("D", "P99")):
        ax.scatter([], [], color=TEXT2, marker=mk, s=42, label=n)
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="lower right", bbox_to_anchor=(1, 1))
    ax.set_xlabel("Độ trễ (ms), tải chuẩn, 4 khối test", fontsize=9, color=TEXT2)
    ax.set_title("(a) Phân vị độ trễ", loc="left", fontsize=11, color=TEXT, pad=22)

    _style(bx)
    bars = [("SLA-DRL\ntải chuẩn", "Main", PROPOSED), ("SLA Heuristic\ntải chuẩn", "Main", "SLA Heuristic"),
            ("V5\ntải chuẩn", "Main", V5), ("V5\nburst", "Burst", V5), ("V5\nSevere", "Severe", V5)]
    for x, (_, g, m) in enumerate(bars):
        base = 0.0
        for k in range(5):
            v = s.loc[(g, m), f"Node{k}_share_pct"]
            bx.bar(x, v, bottom=base, width=0.62, color=NODE_C[k], edgecolor=SURFACE, linewidth=1.2)
            bx.text(x, base + v / 2, f"{v:.1f}", ha="center", va="center", fontsize=7.5,
                    color="white" if k >= 3 else TEXT)
            base += v
    for k, n in enumerate(("Edge 0", "Edge 1", "Edge 2", "Edge 3", "Cloud 4")):
        bx.bar(0, 0, color=NODE_C[k], label=n)
    bx.set_xticks(range(len(bars)), [b[0] for b in bars], fontsize=8.5)
    bx.set_ylabel("% tác vụ", fontsize=9, color=TEXT2)
    bx.legend(frameon=False, fontsize=8, ncol=5, loc="lower right", bbox_to_anchor=(1.02, 1),
              columnspacing=1, handlelength=1)
    bx.set_title("(b) Phân bổ tác vụ theo nút", loc="left", fontsize=11, color=TEXT, pad=22)
    fig.tight_layout()
    fig.savefig(FIG / "PB_05_Tail_Latency_Node_Share.png", dpi=170, facecolor=SURFACE)


if __name__ == "__main__":
    main()
