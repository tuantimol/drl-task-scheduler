# Hybrid Architecture

## Scheduling environment

The environment contains four edge nodes
and one cloud node.

Each task has an execution time, deadline,
and SLA priority: Gold, Silver or Bronze.

Scheduling decisions consider processing latency,
queue occupancy, energy consumption,
and historical SLA violations.

A successful task must meet both its deadline
and the energy limit of 0.35 J.

## Observation and action space

- Observation dimension: 24.
- Action dimension: 5.
- Temporal sequence length: 8.
- One action selects one processing node.

Queue occupancy is normalized for observations.
The normalization constant is not a hard
queue capacity limit.

## V0: Original MLP DQN

Network structure:

```text
Input(24) -> Linear(128) -> Linear(64) -> Q(5)
```

The baseline has 11,781 trainable parameters.

## V1: Corrected DQN

V1 retains the MLP architecture and introduces
a next-action mask in the Bellman target.

Invalid next-state actions are excluded
from the maximization operation.

## V2: Temporal Hybrid

Network structure:

```text
State history: 8 x 24
    -> Conv1D (32 channels, kernel size 3)
    -> GRU (hidden size 64)
    -> Fully connected (128)
    -> Q-values (5)
```

The temporal network has 30,117 trainable
parameters.

V2 studies temporal representation without
the additional hard feasibility mechanism.

## V1-H and V3: Constraint-aware scheduling

V1-H combines the corrected MLP with
constraint-aware action selection.

V3 combines the temporal DQN with the
same constraint-aware mechanism.

Actions meeting deadline and energy constraints
are preferred. If no feasible action exists,
the fallback minimizes normalized constraint
violations using the implemented tie-breaking
policy.

The tested constrained methods recorded
zero avoidable SLA violations.

Unavoidable violations can still occur
when no node satisfies all constraints.

## V4: Energy-aware Decision Fusion

V4 reuses V3 Q-values and combines normalized
Q-values with scheduling cost.

Score = alpha * normalized_Q - (1-alpha) * cost

Cost combines normalized latency, energy,
and queue occupancy.

| Configuration | Alpha | Latency | Energy | Queue |
|---|---:|---:|---:|---:|
| V4 Main | 0.20 | 0.30 | 0.60 | 0.10 |
| V4 Energy | 0.20 | 0.20 | 0.70 | 0.10 |
| V4 Balanced | 0.05 | 0.40 | 0.50 | 0.10 |
| Cost-only Control | 0.00 | 0.30 | 0.60 | 0.10 |
| Best Cost-only | 0.00 | 0.40 | 0.50 | 0.10 |

Cost-only controls isolate the contribution
of the learned Q-values.

V4 uses fixed inference-time parameters,
rather than online learning or adaptive alpha.

## Training protocol

- Episodes: 200.
- Tasks per episode: 200.
- Batch size: 64.
- Warm-up steps: 500.
- Learning rate: 0.001.
- Discount factor: 0.9.
- Training seeds: 0, 1, 2.
- Workload seed: 10000 + training seed.
- Replay updates per trained model: 39,501.

V0 is trained only with seed 0.
V1, V2, V1-H and V3 are trained with
all three seeds.

## Evaluation protocol

Evaluation uses frozen model checkpoints
and shared pre-generated task sequences.

Temporal history and environment state are
reset at each episode.

SLA, latency, energy, reward and queue
metrics are recorded for comparison.

The V4 settings are retained from earlier
exploratory configuration selection.
They are not retuned using the reported tests.
