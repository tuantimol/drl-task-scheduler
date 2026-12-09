"""Statistical analysis of hybrid research experiments."""

import argparse
import shutil
import zipfile

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy import stats


PKG = Path(__file__).resolve().parent
RESEARCH = PKG / "runs/reproduction"


def display(value):
    if hasattr(value, "to_string"):
        print(value.to_string())
    else:
        print(value)


def FileLink(path):
    return str(path)


def analyze_burst():
    research = RESEARCH
    results = research / 'burst_workload'
    images = research / 'figures/Burst_Workload'
    images.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(results / 'burst_task_raw.csv')
    episodes = pd.read_csv(results / 'burst_episode_raw.csv')
    phases = pd.read_csv(results / 'burst_phase_raw.csv')
    summary = pd.read_csv(results / 'burst_summary.csv')
    recovery = pd.read_csv(results / 'recovery_summary.csv')
    assert len(raw) == 220000
    assert len(episodes) == 220
    assert len(phases) == 660
    labels = {'SLA Heuristic': 'Heuristic', 'V0 Original DQN': 'V0', 'V1 Corrected DQN': 'V1', 'V2 Temporal Hybrid': 'V2', 'V1-H MLP + Heuristic': 'V1-H', 'V3 Hybrid + Heuristic': 'V3', 'V4 Main': 'V4 Main', 'V4 Energy': 'V4 Energy', 'V4 Balanced': 'V4 Balanced', 'V4 Cost-only Control': 'Cost-only', 'Best Cost-only': 'Best Cost-only'}
    methods = list(labels)
    colors = ['#475569', '#94a3b8', '#2563eb', '#9333ea', '#ea580c', '#16a34a', '#0f766e', '#0891b2', '#0284c7', '#a16207', '#78716c']
    palette = dict(zip(methods, colors))
    metrics = {'SLA_Violation_pct': 'SLA Violation (%)', 'Latency_ms': 'Latency (ms)', 'Energy_J': 'Energy (J)', 'Reward_per_task': 'Reward per Task'}

    def save_plot(fig, name):
        fig.tight_layout()
        fig.savefig(images / name, dpi=300, bbox_inches='tight', facecolor='white')
        plt.show()
        plt.close(fig)
        print('[SAVED]', name)

    def shade_phases(ax):
        ax.axvspan(201, 400, color='#dc2626', alpha=0.1, label='Burst phase')
        ax.axvline(400, color='gray', linestyle='--')
    burst = summary[summary['Scenario'] == 'Burst'].set_index('Method').loc[methods]
    for i, (metric, title) in enumerate(metrics.items(), 1):
        fig, ax = plt.subplots(figsize=(14, 6))
        bars = ax.bar(list(labels.values()), burst[metric], color=colors)
        ax.bar_label(bars, fmt='%.4f', padding=4, fontsize=9)
        ax.set_title(f'Burst Workload - {title}')
        ax.set_ylabel(title)
        ax.tick_params(axis='x', labelrotation=30)
        ax.grid(axis='y', alpha=0.2)
        ax.margins(y=0.2)
        save_plot(fig, f'Burst_{i:02d}_{metric}.png')
    phase_order = ['Normal', 'Burst', 'Recovery']
    phase_mean = phases[phases['Scenario'] == 'Burst'].groupby(['Method', 'Phase'])['SLA_Violation_pct'].mean().unstack().loc[methods, phase_order]
    fig, ax = plt.subplots(figsize=(15, 7))
    x = np.arange(len(methods))
    for i, phase in enumerate(phase_order):
        ax.bar(x + (i - 1) * 0.25, phase_mean[phase], width=0.25, label=phase)
    ax.set_xticks(x)
    ax.set_xticklabels(list(labels.values()), rotation=30)
    ax.set_ylabel('SLA Violation (%)')
    ax.set_title('SLA Performance by Workload Phase')
    ax.legend()
    ax.grid(axis='y', alpha=0.2)
    save_plot(fig, 'Burst_05_SLA_by_Phase.png')
    timeline = raw.groupby(['Method', 'Scenario', 'Step'])[['Average_Queue', 'Violation']].mean().reset_index()
    fig, ax = plt.subplots(figsize=(14, 7))
    for method in methods:
        data = timeline[(timeline['Method'] == method) & (timeline['Scenario'] == 'Burst')].sort_values('Step')
        ax.plot(data['Step'], data['Average_Queue'], color=palette[method], label=labels[method], linewidth=1.8)
    shade_phases(ax)
    ax.set_title('Queue Dynamics under Burst Workload')
    ax.set_xlabel('Task Step')
    ax.set_ylabel('Average Queue per Node')
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    ax.grid(alpha=0.2)
    save_plot(fig, 'Burst_06_Queue_Dynamics.png')
    selected = ['SLA Heuristic', 'V3 Hybrid + Heuristic', 'V4 Main', 'V4 Balanced', 'V4 Cost-only Control', 'Best Cost-only']
    fig, axes = plt.subplots(3, 2, figsize=(16, 12))
    for ax, method in zip(axes.flat, selected):
        for scenario, style in [('Steady', '--'), ('Burst', '-')]:
            data = timeline[(timeline['Method'] == method) & (timeline['Scenario'] == scenario)].sort_values('Step')
            ax.plot(data['Step'], data['Average_Queue'], linestyle=style, label=scenario)
        shade_phases(ax)
        ax.set_title(labels[method])
        ax.set_xlabel('Task Step')
        ax.set_ylabel('Average Queue')
        ax.legend()
        ax.grid(alpha=0.2)
    save_plot(fig, 'Burst_07_Steady_vs_Burst.png')
    fig, ax = plt.subplots(figsize=(14, 7))
    for method in selected:
        data = timeline[(timeline['Method'] == method) & (timeline['Scenario'] == 'Burst')].sort_values('Step')
        rolling_sla = data['Violation'].rolling(50, min_periods=1).mean() * 100
        ax.plot(data['Step'], rolling_sla, color=palette[method], label=labels[method], linewidth=2)
    shade_phases(ax)
    ax.set_title('Rolling SLA Violation - 50 Steps')
    ax.set_xlabel('Task Step')
    ax.set_ylabel('SLA Violation (%)')
    ax.legend()
    ax.grid(alpha=0.2)
    save_plot(fig, 'Burst_08_Rolling_SLA.png')
    rec = recovery.set_index('Method').loc[methods]
    fig, ax = plt.subplots(figsize=(13, 6))
    bars = ax.bar(list(labels.values()), rec['Mean_recovery_steps'], color=colors)
    ax.bar_label(bars, fmt='%.1f', padding=4)
    ax.set_title('Mean Recovery Time')
    ax.set_ylabel('Recovery Steps')
    ax.tick_params(axis='x', labelrotation=30)
    ax.margins(y=0.2)
    ax.grid(axis='y', alpha=0.2)
    save_plot(fig, 'Burst_09_Recovery_Time.png')
    fig, axes = plt.subplots(1, 2, figsize=(17, 6))
    for ax, metric, title in [(axes[0], 'Average_Queue', 'Average Queue per Node'), (axes[1], 'Peak_Queue', 'Peak Average Queue')]:
        bars = ax.bar(list(labels.values()), burst[metric], color=colors)
        ax.bar_label(bars, fmt='%.2f', fontsize=8, padding=3)
        ax.set_title(title)
        ax.tick_params(axis='x', labelrotation=45)
        ax.grid(axis='y', alpha=0.2)
        ax.margins(y=0.2)
    save_plot(fig, 'Burst_10_Queue_Comparison.png')
    pairs = [('V4 Main', 'V3 Hybrid + Heuristic'), ('V4 Balanced', 'V3 Hybrid + Heuristic'), ('V4 Main', 'V4 Cost-only Control'), ('V4 Balanced', 'Best Cost-only'), ('V4 Balanced', 'SLA Heuristic')]
    records = []
    for phase in ['Overall'] + phase_order:
        if phase == 'Overall':
            data = episodes[episodes['Scenario'] == 'Burst']
        else:
            data = phases[(phases['Scenario'] == 'Burst') & (phases['Phase'] == phase)]
        for new, baseline in pairs:
            for metric in metrics:
                pivot = data.pivot(index='Seed', columns='Method', values=metric)
                diff = (pivot[new] - pivot[baseline]).to_numpy()
                assert len(diff) == 10
                mean = diff.mean()
                margin = stats.t.ppf(0.975, 9) * diff.std(ddof=1) / np.sqrt(10)
                records.append({'Phase': phase, 'Method': new, 'Baseline': baseline, 'Metric': metric, 'Difference': mean, 'CI95_lower': mean - margin, 'CI95_upper': mean + margin, 'CI_excludes_zero': mean - margin > 0 or mean + margin < 0})
    paired = pd.DataFrame(records)
    paired.to_csv(results / 'burst_paired_comparisons.csv', index=False)
    fig, ax = plt.subplots(figsize=(11, 6))
    for new, baseline in pairs[:2]:
        data = paired[(paired['Method'] == new) & (paired['Baseline'] == baseline) & (paired['Metric'] == 'SLA_Violation_pct')].set_index('Phase').loc[phase_order]
        mean = data['Difference'].to_numpy()
        errors = np.vstack([mean - data['CI95_lower'].to_numpy(), data['CI95_upper'].to_numpy() - mean])
        ax.errorbar(phase_order, mean, yerr=errors, marker='o', capsize=5, linewidth=2, label=f'{new} vs V3')
    ax.axhline(0, color='black', linestyle='--')
    ax.set_title('Paired SLA Differences by Phase')
    ax.set_ylabel('SLA Difference (percentage points)')
    ax.legend()
    ax.grid(alpha=0.2)
    save_plot(fig, 'Burst_11_Paired_CI95.png')
    fig, ax = plt.subplots(figsize=(9, 9))
    im = ax.imshow(phase_mean.values, cmap='YlOrRd', aspect='auto')
    ax.set_xticks(range(3))
    ax.set_xticklabels(phase_order)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(list(labels.values()))
    for i in range(len(methods)):
        for j in range(3):
            ax.text(j, i, f'{phase_mean.iloc[i, j]:.2f}%', ha='center', va='center')
    fig.colorbar(im, ax=ax, label='SLA Violation (%)')
    ax.set_title('Burst Workload - SLA Heatmap')
    save_plot(fig, 'Burst_12_SLA_Heatmap.png')
    steady = summary[summary['Scenario'] == 'Steady'].set_index('Method').loc[methods]
    robustness = pd.DataFrame({'Method': methods, 'Steady_SLA_pct': steady['SLA_Violation_pct'].to_numpy(), 'Burst_SLA_pct': burst['SLA_Violation_pct'].to_numpy()})
    robustness['SLA_increase_pp'] = robustness['Burst_SLA_pct'] - robustness['Steady_SLA_pct']
    robustness.to_csv(results / 'burst_robustness.csv', index=False)
    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(list(labels.values()), robustness['SLA_increase_pp'], color=colors)
    ax.bar_label(bars, fmt='%.3f', padding=4)
    ax.set_title('SLA Degradation: Steady to Burst')
    ax.set_ylabel('SLA Increase (percentage points)')
    ax.tick_params(axis='x', labelrotation=30)
    ax.margins(y=0.2)
    ax.grid(axis='y', alpha=0.2)
    save_plot(fig, 'Burst_13_Robustness.png')
    print('\nBURST ROBUSTNESS')
    display(robustness.round(4))
    print('\nPAIRED SLA COMPARISONS')
    display(paired[paired['Metric'] == 'SLA_Violation_pct'].round(5))
    print('\nRECOVERY SUMMARY')
    display(rec.round(4))
    archive = shutil.make_archive(str(RESEARCH / 'BURST_WORKLOAD_RESULTS'), 'zip', root_dir=results)
    count = len(list(images.glob('Burst_*.png')))
    assert count == 13
    assert len(paired) == 80
    print('\n' + '=' * 65)
    print('BURST ANALYSIS COMPLETED')
    print('=' * 65)
    print('Task records:', len(raw))
    print('Paired comparisons:', len(paired))
    print('New report images:', count)
    print('[OK] Recovery analysis saved')
    print('[OK] Queue dynamics saved')
    print('[OK] Paired confidence intervals saved')
    print('[OK] All images saved at 300 DPI')
    print('[OK] No retraining performed')
    display(FileLink(archive))
    return (paired, robustness)


def analyze_multiseed():
    research = RESEARCH
    results = research / 'multi_seed/evaluation'
    images = research / 'figures/Multi_Seed/Analysis'
    images.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(results / 'multiseed_raw.csv')
    per_seed = pd.read_csv(results / 'multiseed_per_seed.csv')
    mean = pd.read_csv(results / 'multiseed_mean.csv')
    std = pd.read_csv(results / 'multiseed_std.csv')
    assert len(raw) == 210
    assert len(per_seed) == 21
    assert raw['Tasks'].sum() == 210000
    labels = {'SLA Heuristic': 'Heuristic', 'V1 Corrected DQN': 'V1', 'V2 Temporal Hybrid': 'V2', 'V1-H MLP + Heuristic': 'V1-H', 'V3 Hybrid + Heuristic': 'V3', 'V4 Main': 'V4 Main', 'V4 Balanced': 'V4 Balanced', 'V4 Cost-only Control': 'Cost-only', 'Best Cost-only': 'Best Cost-only'}
    methods = list(labels)
    learned = ['V1 Corrected DQN', 'V2 Temporal Hybrid', 'V1-H MLP + Heuristic', 'V3 Hybrid + Heuristic', 'V4 Main', 'V4 Balanced']
    metrics = {'SLA_Violation_pct': 'SLA Violation (%)', 'Latency_ms': 'Latency (ms)', 'Energy_J': 'Energy (J)', 'Reward_per_task': 'Reward per Task'}
    colors = ['#475569', '#2563eb', '#9333ea', '#ea580c', '#16a34a', '#0f766e', '#0284c7', '#a16207', '#78716c']
    palette = dict(zip(methods, colors))
    mean = mean.set_index('Method').loc[methods]
    std = std.set_index('Method').loc[methods]

    def save_plot(fig, name):
        fig.tight_layout()
        fig.savefig(images / name, dpi=300, bbox_inches='tight', facecolor='white')
        plt.show()
        plt.close(fig)
        print('[SAVED]', name)
    print('=' * 65)
    print('CELL 48E-4 - MULTI-SEED ANALYSIS')
    print('=' * 65)
    for i, (metric, title) in enumerate(metrics.items(), 1):
        fig, ax = plt.subplots(figsize=(14, 6))
        bars = ax.bar(list(labels.values()), mean[metric], color=colors)
        for method in learned:
            j = methods.index(method)
            ax.errorbar(j, mean.loc[method, metric], yerr=std.loc[method, metric], fmt='none', ecolor='black', capsize=5)
        ax.set_title(f'Multi-seed Performance - {title}')
        ax.set_ylabel(title)
        ax.tick_params(axis='x', labelrotation=30)
        ax.grid(axis='y', alpha=0.2)
        ax.text(0.01, 0.98, 'Error bars: ±1 SD across 3 training seeds', transform=ax.transAxes, va='top', fontsize=10)
        ax.margins(y=0.2)
        save_plot(fig, f'MultiSeed_{i:02d}_Mean_{metric}.png')
    for i, (metric, title) in enumerate(metrics.items(), 5):
        fig, ax = plt.subplots(figsize=(12, 7))
        for method in learned:
            data = per_seed[per_seed['Method'] == method].sort_values('Training_seed')
            ax.plot(data['Training_seed'], data[metric], marker='o', linewidth=2, label=labels[method], color=palette[method])
        for method, style in [('SLA Heuristic', '--'), ('Best Cost-only', ':')]:
            ax.axhline(mean.loc[method, metric], linestyle=style, color=palette[method], label=labels[method])
        ax.set_xticks([0, 1, 2])
        ax.set_xlabel('Training Seed')
        ax.set_ylabel(title)
        ax.set_title(f'{title} across Training Seeds')
        ax.legend(ncol=2)
        ax.grid(alpha=0.2)
        save_plot(fig, f'MultiSeed_{i:02d}_BySeed_{metric}.png')
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    for ax, (metric, title) in zip(axes.flat, metrics.items()):
        bars = ax.bar([labels[m] for m in learned], std.loc[learned, metric], color=[palette[m] for m in learned])
        ax.bar_label(bars, fmt='%.5f', padding=4, fontsize=9)
        ax.set_title(title + ' - SD')
        ax.tick_params(axis='x', labelrotation=30)
        ax.margins(y=0.2)
        ax.grid(axis='y', alpha=0.2)
    fig.suptitle('Stability across Training Seeds', fontsize=17)
    save_plot(fig, 'MultiSeed_09_Stability_SD.png')
    cv = std.loc[learned, list(metrics)] / mean.loc[learned, list(metrics)].abs() * 100
    cv.to_csv(results / 'multiseed_cv.csv')
    fig, ax = plt.subplots(figsize=(11, 7))
    im = ax.imshow(cv.values, cmap='YlOrRd', aspect='auto')
    ax.set_xticks(range(4))
    ax.set_xticklabels(list(metrics.values()))
    ax.set_yticks(range(len(learned)))
    ax.set_yticklabels([labels[m] for m in learned])
    for i in range(len(learned)):
        for j in range(4):
            ax.text(j, i, f'{cv.iloc[i, j]:.2f}%', ha='center', va='center')
    fig.colorbar(im, ax=ax, label='CV (%)')
    ax.set_title('Coefficient of Variation')
    save_plot(fig, 'MultiSeed_10_CV_Heatmap.png')
    pairs = [('V4 Main', 'V3 Hybrid + Heuristic'), ('V4 Balanced', 'V3 Hybrid + Heuristic'), ('V4 Balanced', 'V1 Corrected DQN'), ('V3 Hybrid + Heuristic', 'V1-H MLP + Heuristic'), ('V4 Main', 'V4 Cost-only Control'), ('V4 Balanced', 'Best Cost-only'), ('V4 Balanced', 'SLA Heuristic')]
    comparisons = []
    for method, baseline in pairs:
        for metric in metrics:
            a = per_seed[per_seed['Method'] == method].set_index('Training_seed')[metric]
            b = per_seed[per_seed['Method'] == baseline].set_index('Training_seed')[metric]
            a = a.loc[[0, 1, 2]]
            if -1 in b.index:
                diff = a.to_numpy() - b.loc[-1]
            else:
                diff = a.to_numpy() - b.loc[[0, 1, 2]].to_numpy()
            assert len(diff) == 3
            delta = diff.mean()
            margin = stats.t.ppf(0.975, 2) * diff.std(ddof=1) / np.sqrt(3)
            comparisons.append({'Method': method, 'Baseline': baseline, 'Metric': metric, 'N_training_seeds': 3, 'Difference': delta, 'CI95_lower': delta - margin, 'CI95_upper': delta + margin, 'CI_excludes_zero': delta - margin > 0 or delta + margin < 0})
    paired = pd.DataFrame(comparisons)
    assert len(paired) == 28
    paired.to_csv(results / 'multiseed_paired_ci95.csv', index=False)
    for i, (metric, title) in enumerate(metrics.items(), 11):
        data = paired[paired['Metric'] == metric].reset_index(drop=True)
        delta = data['Difference'].to_numpy()
        errors = np.vstack([delta - data['CI95_lower'].to_numpy(), data['CI95_upper'].to_numpy() - delta])
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.errorbar(delta, range(len(data)), xerr=errors, fmt='o', capsize=5, color='#2563eb')
        ax.set_yticks(range(len(data)))
        ax.set_yticklabels([labels[a] + ' vs ' + labels[b] for a, b in zip(data['Method'], data['Baseline'])])
        ax.axvline(0, color='black', linestyle='--')
        ax.invert_yaxis()
        ax.set_xlabel('Paired Difference')
        ax.set_title(f'{title} - 95% CI across Training Seeds')
        ax.grid(axis='x', alpha=0.2)
        save_plot(fig, f'MultiSeed_{i:02d}_CI95_{metric}.png')
    v3 = 'V3 Hybrid + Heuristic'
    balanced = 'V4 Balanced'
    improvements = []
    for metric in metrics:
        old = mean.loc[v3, metric]
        new = mean.loc[balanced, metric]
        old_std = std.loc[v3, metric]
        new_std = std.loc[balanced, metric]
        improvements.append({'Metric': metric, 'V3_mean': old, 'V4_Balanced_mean': new, 'Mean_change_pct': (new - old) / abs(old) * 100, 'V3_SD': old_std, 'V4_Balanced_SD': new_std, 'SD_reduction_pct': (old_std - new_std) / old_std * 100})
    improvement = pd.DataFrame(improvements)
    improvement.to_csv(results / 'multiseed_improvements.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    bars = axes[0].bar(list(metrics.values()), improvement['Mean_change_pct'], color='#2563eb')
    axes[0].bar_label(bars, fmt='%.2f%%', padding=4)
    axes[0].axhline(0, color='black')
    axes[0].set_title('Mean Performance Change')
    bars = axes[1].bar(list(metrics.values()), improvement['SD_reduction_pct'], color='#16a34a')
    axes[1].bar_label(bars, fmt='%.2f%%', padding=4)
    axes[1].set_title('Standard Deviation Reduction')
    for ax in axes:
        ax.tick_params(axis='x', labelrotation=25)
        ax.set_ylabel('Change (%)')
        ax.margins(y=0.2)
        ax.grid(axis='y', alpha=0.2)
    fig.suptitle('V4 Balanced versus V3')
    save_plot(fig, 'MultiSeed_15_Improvements.png')
    table = []
    for method in methods:
        row = [labels[method]]
        for metric in metrics:
            avg = mean.loc[method, metric]
            sd = std.loc[method, metric]
            if pd.isna(sd):
                cell = f'{avg:.4f}'
            else:
                cell = f'{avg:.4f} ± {sd:.4f}'
            row.append(cell)
        table.append(row)
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.axis('off')
    report_table = ax.table(cellText=table, colLabels=['Method', 'SLA (%)', 'Latency (ms)', 'Energy (J)', 'Reward/task'], cellLoc='center', loc='center')
    report_table.auto_set_font_size(False)
    report_table.set_fontsize(11)
    report_table.scale(1, 2)
    for (r, c), cell in report_table.get_celld().items():
        if r == 0:
            cell.set_facecolor('#1e3a5f')
            cell.set_text_props(color='white', weight='bold')
        elif methods[r - 1] == balanced:
            cell.set_facecolor('#dcfce7')
        elif r % 2 == 0:
            cell.set_facecolor('#f1f5f9')
    ax.set_title('Multi-seed Evaluation Results (Mean ± SD)', fontsize=17, pad=18)
    save_plot(fig, 'MultiSeed_16_Result_Table.png')
    print('\nV4 BALANCED IMPROVEMENTS OVER V3')
    display(improvement.round(5))
    print('\nPAIRED CONFIDENCE INTERVALS')
    display(paired.round(6))
    print('\nCOEFFICIENT OF VARIATION (%)')
    display(cv.round(4))
    archive = Path(str(RESEARCH / 'MULTISEED_COMPLETE_RESULTS.zip'))
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for folder in [research / 'multi_seed', research / 'figures/Multi_Seed']:
            for path in sorted(folder.rglob('*')):
                if path.is_file():
                    z.write(path, arcname=str(path.relative_to(research)))
    with zipfile.ZipFile(archive, 'r') as z:
        assert z.testzip() is None
        print('[PASS] Backup ZIP integrity')
        print('Archived files:', len(z.namelist()))
    count = len(list(images.glob('MultiSeed_*.png')))
    assert count == 16
    print('\n' + '=' * 65)
    print('MULTI-SEED ANALYSIS COMPLETED')
    print('=' * 65)
    print('Training seeds: 3')
    print('Training checkpoints: 12')
    print('Evaluation decisions: 210000')
    print('Paired comparisons:', len(paired))
    print('New report images:', count)
    print('[OK] Mean and SD analysis saved')
    print('[OK] Stability analysis saved')
    print('[OK] Confidence intervals saved')
    print('[OK] All images saved at 300 DPI')
    print('[OK] Complete multi-seed backup created')
    print('[OK] No retraining performed')
    display(FileLink(str(archive)))
    return (paired, improvement, cv)


def main():

    parser = argparse.ArgumentParser(
        description="Hybrid experiment analysis"
    )

    parser.add_argument(
        "--experiment",
        required=True,
        choices=["burst", "multi-seed"]
    )

    parser.add_argument(
        "--input-root",
        type=Path,
        default=PKG / "runs/reproduction"
    )

    args = parser.parse_args()

    global RESEARCH
    RESEARCH = args.input_root.resolve()

    if args.experiment == "burst":

        analyze_burst()

    else:

        analyze_multiseed()


if __name__ == "__main__":
    main()
