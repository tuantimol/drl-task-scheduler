"""Relabelled copies of the report figures (Vietnamese report, supervisor review).

Same data as plot_paper_benchmark.py; no paper numbers and no "reproduction"
wording. Writes new files, the published figures stay untouched.
    python -m hybrid_optimization.sci2027.report_figures
"""
import shutil

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from .. import plot_paper_benchmark as P

TEX = P.PKG / "docs" / "latex" / "figures"
NAME = "SLA-DRL-style DQN"


def bars():
    s = pd.read_csv(P.RES / "summary_all_blocks.csv").set_index("Method")
    cols = [("SLA_Violation_pct", "SLA violation (%)", "{:.2f}"),
            ("Latency_ms", "Mean latency (ms)", "{:.1f}"), ("Energy_J", "Energy per task (J)", "{:.3f}"),
            ("Completion_pct", "Completed within SLA (%)", "{:.1f}"),
            ("Cumulative_Reward", "Reward per episode", "{:.0f}")]
    ms = [("Round\nRobin", "Round Robin", P.OTHER_C), ("SLA\nHeuristic", "SLA Heuristic", P.OTHER_C),
          ("V4\nBalanced", "V4 Balanced", P.OTHER_C), ("SLA-DRL-\nstyle DQN", P.PROPOSED, P.NB_C),
          ("V5\n(ours)", P.V5, P.V5_C)]
    fig, axes = plt.subplots(1, 5, figsize=(19, 4.4), facecolor=P.SURFACE)
    for ax, (c, title, fmt) in zip(axes, cols):
        P._style(ax)
        v = [s.loc[m, c] for _, m, _ in ms]
        e = [0 if pd.isna(s.loc[m, c + "_SD"]) else s.loc[m, c + "_SD"] for _, m, _ in ms]
        ax.bar(range(len(ms)), v, color=[k for *_, k in ms], width=0.68)
        for i, (a, b) in enumerate(zip(v, e)):
            if b:
                ax.errorbar(i, a, yerr=b, color=P.TEXT, capsize=3, linewidth=1)
            ax.text(i, a + b, fmt.format(a), ha="center", va="bottom", fontsize=10)
        ax.set_xticks(range(len(ms)), [m[0] for m in ms], fontsize=9)
        ax.set_title(title, fontsize=12, loc="left")
        ax.set_ylim(0, max(a + b for a, b in zip(v, e)) * 1.12)
    fig.tight_layout()
    fig.savefig(P.FIG / "R2_01_Main_5_Metrics.png", dpi=170, facecolor=P.SURFACE)


def patch_images():
    f = lambda n: ImageFont.truetype("C:/Windows/Fonts/constanb.ttf", n)
    im = Image.open(TEX / "V5_Training_Loop.png").convert("RGB")
    d = ImageDraw.Draw(im)
    d.rectangle((620, 686, 980, 728), fill=im.getpixel((605, 706)))
    d.text((800, 706), "feasible nodes only", font=f(24), fill="black", anchor="mm")
    im.save(P.FIG / "R2_V5_Training_Loop.png")
    im = Image.open(TEX / "V5_Experiment_Pipeline.png").convert("RGB")
    d = ImageDraw.Draw(im)
    d.rectangle((30, 145, 262, 200), fill=im.getpixel((24, 172)))
    d.text((142, 171), "Baseline", font=f(42), fill="white", anchor="mm")
    d.rectangle((50, 318, 245, 400), fill=im.getpixel((45, 360)))
    d.text((142, 341), "SLA-DRL-style", font=f(29), fill="black", anchor="mm")
    d.text((142, 380), "DQN", font=f(36), fill="black", anchor="mm")
    d.rectangle((242, 868, 868, 910), fill=im.getpixel((236, 890)))
    d.text((554, 888), "SLA violation: 6.69% (DQN) to 4.36% (V5)", font=f(28), fill="black", anchor="mm")
    im.save(P.FIG / "R2_V5_Experiment_Pipeline.png")


def main():
    bars()
    patch_images()
    raw = pd.concat([pd.read_csv(p) for p in sorted(P.RES.glob("raw_main_*.csv"))])
    # reuse the original plotting code with relabelled text, saved under new names
    ren = {"PB_02_Seed_Distribution.png": "R2_02_Seed_Distribution.png",
           "PB_03_Load_Burst.png": "R2_03_Load_Burst.png", "PB_04_Forest_SLA.png": "R2_04_Forest_SLA.png"}
    save, ticks, ann, yt = (plt.Figure.savefig, plt.Axes.set_xticks, plt.Axes.annotate, plt.Axes.set_yticks)
    fix = lambda t: (t.replace("Proposed SLA-DRL\n(notebook)", "SLA-DRL-\nstyle DQN")
                     .replace("Proposed\n(notebook)", "SLA-DRL-\nstyle DQN")
                     .replace("Proposed SLA-DRL (notebook)", NAME).replace("Proposed SLA-DRL", NAME))
    try:
        plt.Figure.savefig = lambda s, p, **k: save(s, P.FIG / ren[p.name], **k)
        plt.Axes.set_xticks = lambda s, t, l=None, **k: ticks(s, t, [fix(x) for x in l] if l else l, **k)
        plt.Axes.set_yticks = lambda s, t, l=None, **k: yt(s, t, [fix(x) for x in l] if l else l, **k)
        plt.Axes.annotate = lambda s, t, *a, **k: ann(s, fix(t), *a, **k)
        P.fig_seed_distribution(raw)
        P.fig_load_burst(pd.read_csv(P.RES / "summary_load.csv"), pd.read_csv(P.RES / "summary_burst.csv"))
        P.fig_forest(pd.read_csv(P.RES / "comparisons_all_blocks.csv"))
    finally:
        plt.Figure.savefig, plt.Axes.set_xticks, plt.Axes.annotate, plt.Axes.set_yticks = save, ticks, ann, yt
    from .. import plot_tail_metrics as T
    T.METHODS = [(m, "DQN kiểu SLA-DRL" if m == P.PROPOSED else l) for m, l in T.METHODS]
    try:
        plt.Figure.savefig = lambda s, p, **k: save(s, P.FIG / "R2_05_Tail_Latency_Node_Share.png", **k)
        plt.Axes.set_xticks = lambda s, t, l=None, **k: ticks(
            s, t, [x.replace("SLA-DRL\n", "DQN kiểu\nSLA-DRL\n") for x in l] if l else l, **k)
        T.main()
    finally:
        plt.Figure.savefig, plt.Axes.set_xticks = save, ticks
    for p in P.FIG.glob("R2_*.png"):
        shutil.copy(p, TEX / p.name)


if __name__ == "__main__":
    main()
