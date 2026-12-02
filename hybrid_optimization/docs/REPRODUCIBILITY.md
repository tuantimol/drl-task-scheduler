# Research Reproducibility Guide

## 1. Clone the research branch

```bash
git clone -b optimize-hybrid https://github.com/tuantimol/drl-task-scheduler.git
cd drl-task-scheduler
python -m pip install -r hybrid_optimization/requirements.txt
python -m pip install pandas scipy matplotlib
```

All commands below run from the repository root.

## 2. Released checkpoints

The release contains 13 trained model checkpoints.

- Seed 0: V0, V1, V2, V1-H, V3.
- Seed 1: V1, V2, V1-H, V3.
- Seed 2: V1, V2, V1-H, V3.

The checkpoint inventory records the SHA-256
digest of every released model.

V4 configurations reuse V3 checkpoints.

No retraining is required to evaluate the
released checkpoints.

## 3. Training protocol

| Parameter | Value |
|---|---|
| Episodes | 200 |
| Tasks per episode | 200 |
| Batch size | 64 |
| Warmup | 500 |
| Learning rate | 0.001 |
| Gamma | 0.9 |
| Training seeds | 0, 1, 2 |
| Workload seed | 10000 + training seed |

Example:

```bash
python -m hybrid_optimization.train --variant V3 --episodes 200 --steps 200 --batch-size 64 --warmup 500 --seed 2 --lr 0.001 --gamma 0.9 --device cuda --output hybrid_optimization/runs/retrain_seed2_v3
```

Repeat for the required variants and seeds
using unique output directories.

The reported experiments used CPU for MLP
models and Tesla T4 CUDA for temporal models.

Retraining on another software or hardware
configuration may produce different weights.

## 4. Final Test

```bash
python -m hybrid_optimization.evaluate --method all --episodes 30 --steps 4080 --seed-start 5000 --drain 1.0 --checkpoint-dir hybrid_optimization/checkpoints --output hybrid_optimization/runs/reproduction/final_test
```

Expected scheduling decisions: 1,346,400.

## 5. Load Sensitivity

Run the following evaluation for each drain
factor: 1.25, 1.0, 0.85 and 0.75.

Example for severe load:

```bash
python -m hybrid_optimization.evaluate --method all --episodes 10 --steps 1000 --seed-start 6000 --drain 0.75 --checkpoint-dir hybrid_optimization/checkpoints --output hybrid_optimization/runs/reproduction/load_severe
```

Use different output directories for the
four load scenarios.

Expected scheduling decisions: 440,000.

## 6. Burst Workload

```bash
python -m hybrid_optimization.experiments --experiment burst
python -m hybrid_optimization.analysis --experiment burst
```

Expected scheduling decisions: 220,000.

The burst drain factor is 0.55 during
steps 201-400.

Recovery uses 20 consecutive steps satisfying
the paired steady-run queue threshold.

## 7. Multi-seed Evaluation

```bash
python -m hybrid_optimization.experiments --experiment multi-seed
python -m hybrid_optimization.analysis --experiment multi-seed
```

Expected scheduling decisions: 210,000.

Training seed -1 indicates a non-learning control.

The standard deviation for such controls is
not applicable and is represented by NaN.

## 8. Output directory

Reproduced experiment results are saved under:

```text
hybrid_optimization/runs/reproduction/
```

The original published results remain under:

```text
hybrid_optimization/docs/results/
```

Do not use the same non-empty output directory
for a new experiment.

## 9. Published artifacts

The release includes:

- 13 trained model checkpoints.
- 26 research result CSV files.
- 13 training history CSV files.
- Six representative figures.
- Checkpoint and release SHA-256 inventories.

Full task-level traces, target networks and
122 report images are retained in the separate
research backup.

## 10. Statistical interpretation

Final Test, Load Sensitivity and Burst comparisons
use paired evaluation workload seeds.

Multi-seed comparisons use three training seeds
with a fixed evaluation workload.

Confidence intervals are not adjusted for
multiple comparisons.

Ablation uses existing Final Test data rather
than additional scheduling decisions.

The release provides standalone analysis for
Burst Workload and Multi-seed. Final Test,
Ablation and Load Sensitivity analysis tables
are supplied as published CSV artifacts.

## 11. Research limitations

This is a simplified DQN-based experimental
extension, not an exact reproduction of the
original actor-critic paper.

The V4 configuration is fixed during inference.

The experiments do not establish general
superiority over strong heuristic and cost-only
baselines.
