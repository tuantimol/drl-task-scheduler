# SLA-Aware Hybrid DRL Task Scheduling

An experimental extension of the original
Edge-Cloud task scheduling project.

This package investigates masked DQN updates,
temporal state representation, SLA-aware action
constraints, and energy-aware decision fusion.

The implementation is a simplified DQN-based
research extension, not an exact reproduction
of the original paper's actor-critic framework.

## Model variants

| Variant | Description |
|---|---|
| V0 | Original MLP DQN baseline |
| V1 | Corrected DQN with masked Bellman target |
| V2 | Temporal Conv1D-GRU DQN |
| V1-H | Corrected MLP with constraint-aware heuristic |
| V3 | Temporal DQN with constraint-aware heuristic |
| V4 Main | Energy-aware decision fusion |
| V4 Energy | Stronger energy-oriented fusion |
| V4 Balanced | Balanced decision fusion |
| V5 | Scarcity-Reserved Afterstate DRL (see [results](docs/RESEARCH_RESULTS_V5.md)) |

V4 variants reuse the trained V3 network.
No additional network training is required.

## Package structure

```text
hybrid_optimization/
    agents.py
    environment.py
    policies.py
    train.py
    evaluate.py
    requirements.txt
    docs/
```

## Installation

Run the following commands from the repository root.

```bash
git clone -b optimize-hybrid https://github.com/tuantimol/drl-task-scheduler.git
cd drl-task-scheduler
python -m pip install -r hybrid_optimization/requirements.txt
```

The research experiments were executed on Kaggle
using Python 3.13 and PyTorch 2.11 with a Tesla T4
GPU for temporal models.

## Training

Example: train V3 using training seed 0.

```bash
python -m hybrid_optimization.train --variant V3 --episodes 200 --steps 200 --batch-size 64 --warmup 500 --seed 0 --lr 0.001 --gamma 0.9 --device cuda --output hybrid_optimization/runs/demo_v3
```

Use `--device cpu` for CPU execution.
Output directories must be new or empty.

Train V0, V1, V2, V1-H and V3 separately
to obtain all five model checkpoints.

## Evaluation

Evaluate one trained V3 checkpoint:

```bash
python -m hybrid_optimization.evaluate --method "V3 Hybrid + Heuristic" --checkpoint hybrid_optimization/runs/demo_v3/model.pt --episodes 10 --steps 1000 --seed-start 8000 --drain 1.0 --output hybrid_optimization/runs/demo_eval
```

Full benchmark:

```bash
python -m hybrid_optimization.evaluate --method all --episodes 30 --steps 4080 --seed-start 5000 --drain 1.0 --checkpoint-dir hybrid_optimization/checkpoints --output hybrid_optimization/runs/final_eval
```

The full benchmark requires these checkpoint files:

- v0_model.pt
- v1_model.pt
- v2_model.pt
- v1h_model.pt
- v3_model.pt

Missing checkpoints must be supplied or trained.
Randomly initialized weights are not used
as a substitute for trained checkpoints.

## Experiments

- Final Test: 1,346,400 scheduling decisions.
- Ablation Study: paired analysis of Final Test.
- Load Sensitivity: 440,000 decisions.
- Burst Workload: 220,000 decisions.
- Multi-seed Evaluation: 210,000 decisions.

Total research training tasks: 520,000.
Total evaluation decisions: 2,216,400.

## Documentation

- [Reproducibility guide](docs/REPRODUCIBILITY.md)

- [Architecture](docs/ARCHITECTURE.md)
- [Research results](docs/RESEARCH_RESULTS.md)
- [V5 results (afterstate DRL)](docs/RESEARCH_RESULTS_V5.md)
- [CLI test report](docs/cli_test_report.json)
- [CLI test results](docs/cli_test_results.csv)

## V5: Scarcity-Reserved Afterstate DRL

Final Test: SLA 4.313% (intrinsic floor 4.292%), latency 37.7 ms,
energy 0.207 J. Lower SLA violation than every previous variant and
the heuristic baselines in final, load, burst and multi-seed tests.

```bash
python -m hybrid_optimization.train_v5 --seed 0 --output hybrid_optimization/runs/v5_seed0
python -m hybrid_optimization.benchmark_v5 --output hybrid_optimization/runs/v5_benchmark
```

## Research limitations

V4 Balanced improves several performance and
stability metrics relative to V3.

However, strong heuristic and cost-only baselines
remain competitive and frequently outperform
learned policies on SLA and latency.

Multi-seed evaluation uses only three training
seeds. Reported confidence intervals are
exploratory and are not adjusted for multiple
comparisons.

Full experiment artifacts are preserved in
a separate research backup.

The original project files are left unchanged.
