"""Vector figures for the SCI-2027 paper (117 mm text width).
    python -m hybrid_optimization.sci2027.figures
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from .analyze import OUT

FIG = Path(__file__).resolve().parents[2] / "paper_sci2027" / "figures"
W = 117 / 25.4
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                     "savefig.dpi": 800, "legend.frameon": False})
# colour + marker + dash, readable in grayscale
STY = {"proposed": ("Proposed", "#D55E00", "o", "-"), "ppo": ("Masked PPO", "#0072B2", "s", "--"),
       "dqn": ("SLA-DRL-style DQN", "#7F7F7F", "^", ":"),
       "sla_heuristic": ("SLA heuristic", "#009E73", "D", "-."),
       "reserve_only": ("Hard reservation", "#CC79A7", "v", (0, (3, 1, 1, 1)))}


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(W, 2.45))
    ax.set(xlim=(-0.6, 117.6), ylim=(1, 62))
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F3F3F3", ec="#444444"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=fc, ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", weight="bold", fontsize=7.4)
        ax.text(x + w / 2, y + (h - 4) / 2, body, ha="center", va="center", fontsize=7, linespacing=1.3)

    def arrow(*pts, ls="-", c="#222222"):
        for p, q in zip(pts[:-2], pts[1:-1]):
            ax.plot(*zip(p, q), color=c, lw=0.9, ls=ls, solid_capstyle="round")
        ax.annotate("", pts[-1], pts[-2], arrowprops=dict(arrowstyle="-|>", lw=0.9, ls=ls, color=c,
                                                         shrinkA=0, shrinkB=0, mutation_scale=7))
    ax.text(0, 60.5, "Online decision", style="italic", fontsize=7.5, va="center")
    box(0, 45, 20, 13, "Task", "exec. time $e$\ndeadline $D$")
    box(0, 28, 20, 13, "Queues", "$q=(q_1,\\ldots,q_K)$")
    box(25.5, 32, 25, 22, "Feasibility mask", "$L_k\\leq D$\n$E_k\\leq E_{\\max}$\ncandidates $\\mathcal{C}$", "#E3F1EA", "#009E73")
    box(56, 45, 27, 13, "Scarcity price", "$\\rho$ on nodes in $\\mathcal{R}$", "#FBE9DD", "#D55E00")
    box(56, 28, 27, 13, "Afterstate value", "$V_\\theta(\\log(1+q+u_a))$", "#E1ECF5", "#0072B2")
    box(90, 32, 27, 22, "Select node", "$\\arg\\min_{a\\in\\mathcal{C}}$\ncost $+$ price\n$+\\,\\gamma\\,$value")
    arrow((20, 50), (23, 50), (23, 45), (25.5, 45))
    arrow((20, 34), (23, 34), (23, 40), (25.5, 40))
    arrow((50.5, 45), (53, 45), (53, 51), (56, 51))
    arrow((50.5, 40), (53, 40), (53, 34), (56, 34))
    arrow((83, 51), (86.5, 51), (86.5, 45), (90, 45))
    arrow((83, 34), (86.5, 34), (86.5, 40), (90, 40))
    arrow((103.5, 32), (103.5, 23.5), (10, 23.5), (10, 28), ls="--", c="#777777")
    ax.text(28, 24.3, "queue update", fontsize=6.6, color="#555555", va="bottom", ha="center")
    ax.plot([0, 117], [20.5, 20.5], color="#BBBBBB", lw=0.6)
    ax.text(0, 18.2, "Offline training", style="italic", fontsize=7.5, va="center")
    box(0, 2, 32, 13.5, "Simulated clusters", "25 in parallel,\nrandom load $\\kappa$")
    box(40, 2, 37, 13.5, "Expected TD target", "mean over $M=16$\nsampled tasks")
    box(85, 2, 32, 13.5, "Update $V_\\theta$", "Huber loss,\nAdam")
    arrow((32, 8), (40, 8))
    arrow((77, 8), (85, 8))
    arrow((96, 15.5), (96, 18.3), (69.5, 18.3), (69.5, 28), c="#0072B2")
    ax.text(97.5, 18, "weights $\\theta$", fontsize=6.6, color="#0072B2", va="center", ha="left")
    save(fig, "fig_architecture")


def load_burst():
    s = pd.read_csv(OUT / "summary.csv")
    s = s[s.Cluster == "base"].set_index(["Scenario", "Method"])
    x = ["Light", "Normal", "Heavy", "Severe"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.2), gridspec_kw={"width_ratios": [1.45, 1]})
    for m, (lab, c, mk, ls) in STY.items():
        g = s.xs(m, level="Method").loc[x]
        sd = g.Avoidable_std.fillna(0)
        a.errorbar(range(4), g.Avoidable_mean, yerr=[np.minimum(sd, 0.95 * g.Avoidable_mean), sd], label=lab, color=c,
                   marker=mk, ls=ls, ms=3.6, lw=1.1, capsize=1.5, elinewidth=0.6)
    a.set_yscale("log")
    a.set_xticks(range(4), x)
    a.set_ylabel("Avoidable violation (%)")
    a.set_xlabel("Load level")
    a.set_title("(a) Load level", loc="left", fontsize=8)
    v = [s.loc[("Burst", m)] for m in STY]
    b.barh(range(len(v)), [r.Avoidable_mean for r in v], xerr=[np.nan_to_num(r.Avoidable_std) for r in v],
           color=[k[1] for k in STY.values()], height=0.62, error_kw=dict(lw=0.6, capsize=1.5))
    for i, r in enumerate(v):
        b.text(r.Avoidable_mean + np.nan_to_num(r.Avoidable_std), i, f" {r.Avoidable_mean:.2f}", va="center", fontsize=7)
    b.set_yticks([])
    b.spines["left"].set_visible(False)
    b.invert_yaxis()
    b.margins(x=0.22)
    b.set_xlabel("Avoidable violation (%)")
    b.set_title("(b) Burst", loc="left", fontsize=8)
    fig.tight_layout(w_pad=1.2, rect=(0, 0, 1, 0.87))
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.8, ncol=3, loc="upper center", handlelength=2.8, columnspacing=1.4,
               labelspacing=0.3, borderaxespad=0)
    save(fig, "fig_load_burst")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    architecture()
    if (OUT / "summary.csv").exists():
        load_burst()
