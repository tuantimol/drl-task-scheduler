# Research Results

Results are generated from the completed research retraining experiments.

## 1. Experimental scale

- Training tasks: 520,000.
- Evaluation decisions: 2,216,400.
- Trained model checkpoints: 13.
- Report figures: 122.
- Ablation reuses Final Test records.

## 2. Final Test

30 episodes x 4,080 tasks per method; 11 methods; evaluation seeds 5000-5029.

| Method | SLA_Violation_pct | Latency_ms | Energy_J | Reward_per_task |
| --- | --- | --- | --- | --- |
| SLA Heuristic | 4.555556 | 38.458678 | 0.201070 | 1.261157 |
| V0 Original DQN | 9.994281 | 63.763425 | 0.191436 | 0.993905 |
| V1 Corrected DQN | 4.602941 | 53.837022 | 0.208089 | 1.238183 |
| V2 Temporal Hybrid | 11.028595 | 51.800998 | 0.203855 | 0.928525 |
| V1-H MLP + Heuristic | 5.197712 | 59.172180 | 0.195640 | 1.236067 |
| V3 Hybrid + Heuristic | 5.086601 | 51.349073 | 0.201832 | 1.238423 |
| V4 Main | 5.184641 | 49.407199 | 0.195780 | 1.242534 |
| V4 Energy | 5.367647 | 52.904345 | 0.195217 | 1.228581 |
| V4 Balanced | 4.765523 | 42.380049 | 0.194896 | 1.266213 |
| V4 Cost-only Control | 4.827614 | 45.078006 | 0.190035 | 1.266889 |
| Best Cost-only | 4.593954 | 40.489949 | 0.194879 | 1.272090 |

## 3. Ablation Study

The ablation evaluates masked Bellman targets, temporal representation, feasibility constraints and decision fusion. Temporal representation alone does not consistently improve SLA performance.

## 4. Load Sensitivity

Four drain factors: 1.25, 1.0, 0.85, 0.75. Evaluation seeds 6000-6009.

| Method | Light | Normal | Heavy | Severe |
| --- | --- | --- | --- | --- |
| Best Cost-only | 4.500000 | 4.640000 | 5.220000 | 6.030000 |
| SLA Heuristic | 4.490000 | 4.620000 | 4.850000 | 5.700000 |
| V0 Original DQN | 6.360000 | 9.170000 | 13.760000 | 15.400000 |
| V1 Corrected DQN | 4.500000 | 4.730000 | 7.250000 | 12.030000 |
| V1-H MLP + Heuristic | 4.770000 | 5.150000 | 6.380000 | 7.820000 |
| V2 Temporal Hybrid | 8.360000 | 10.740000 | 16.080000 | 18.920000 |
| V3 Hybrid + Heuristic | 4.700000 | 5.150000 | 6.980000 | 10.840000 |
| V4 Balanced | 4.560000 | 4.800000 | 5.760000 | 6.710000 |
| V4 Cost-only Control | 4.460000 | 4.810000 | 6.460000 | 7.820000 |
| V4 Energy | 4.630000 | 5.310000 | 8.660000 | 11.120000 |
| V4 Main | 4.570000 | 5.110000 | 8.070000 | 10.510000 |

## 5. Burst Workload

Evaluation seeds 7000-7009. The drain factor decreases from 1.0 to 0.55 during steps 201-400.

| Method | SLA_Violation_pct | Latency_ms | Energy_J | Reward_per_task |
| --- | --- | --- | --- | --- |
| Best Cost-only | 7.010000 | 44.156151 | 0.200286 | 1.125894 |
| SLA Heuristic | 6.900000 | 42.282131 | 0.204898 | 1.122340 |
| V0 Original DQN | 16.620000 | 66.350757 | 0.198524 | 0.655599 |
| V1 Corrected DQN | 12.390000 | 58.440986 | 0.214189 | 0.813461 |
| V1-H MLP + Heuristic | 7.480000 | 62.649738 | 0.200403 | 1.094398 |
| V2 Temporal Hybrid | 13.660000 | 54.804052 | 0.204435 | 0.781658 |
| V3 Hybrid + Heuristic | 9.590000 | 53.883608 | 0.207047 | 0.979027 |
| V4 Balanced | 7.560000 | 45.983991 | 0.200629 | 1.099341 |
| V4 Cost-only Control | 7.480000 | 48.816526 | 0.196706 | 1.106074 |
| V4 Energy | 9.960000 | 56.275999 | 0.201158 | 0.964610 |
| V4 Main | 9.510000 | 53.127251 | 0.201786 | 0.991584 |

### Recovery results

Recovery is the first step of 20 consecutive steps for which average queue occupancy is no more than 0.5 above the paired steady run.

| Method | Recovered_episodes | Mean_recovery_steps |
| --- | --- | --- |
| Best Cost-only | 10 | 136.600000 |
| SLA Heuristic | 10 | 124.100000 |
| V0 Original DQN | 10 | 130.800000 |
| V1 Corrected DQN | 10 | 127.200000 |
| V1-H MLP + Heuristic | 10 | 204.600000 |
| V2 Temporal Hybrid | 10 | 161.900000 |
| V3 Hybrid + Heuristic | 10 | 134.400000 |
| V4 Balanced | 10 | 140.800000 |
| V4 Cost-only Control | 10 | 207.900000 |
| V4 Energy | 10 | 156.300000 |
| V4 Main | 10 | 174.800000 |

## 6. Multi-seed mean performance

Training seeds 0, 1, 2; evaluation seeds 8000-8009; shared evaluation workloads.

| Method | SLA_Violation_pct | Latency_ms | Energy_J | Reward_per_task |
| --- | --- | --- | --- | --- |
| Best Cost-only | 4.470000 | 40.307607 | 0.193857 | 1.277431 |
| SLA Heuristic | 4.520000 | 38.271865 | 0.200143 | 1.260966 |
| V1 Corrected DQN | 4.596667 | 51.420348 | 0.206832 | 1.249014 |
| V1-H MLP + Heuristic | 5.223333 | 57.372819 | 0.201805 | 1.220228 |
| V2 Temporal Hybrid | 7.923333 | 53.050085 | 0.197338 | 1.090545 |
| V3 Hybrid + Heuristic | 5.070000 | 53.634160 | 0.200349 | 1.233251 |
| V4 Balanced | 4.613333 | 42.272921 | 0.193487 | 1.273479 |
| V4 Cost-only Control | 4.700000 | 44.844185 | 0.188943 | 1.273210 |
| V4 Main | 4.890000 | 49.360590 | 0.194679 | 1.254659 |

### Standard deviation across training seeds

N/A means training-seed SD is not applicable to the non-learning control.

| Method | SLA_Violation_pct | Latency_ms | Energy_J | Reward_per_task |
| --- | --- | --- | --- | --- |
| Best Cost-only | N/A | N/A | N/A | N/A |
| SLA Heuristic | N/A | N/A | N/A | N/A |
| V1 Corrected DQN | 0.202320 | 5.448367 | 0.007290 | 0.018063 |
| V1-H MLP + Heuristic | 0.971099 | 6.601857 | 0.009133 | 0.054722 |
| V2 Temporal Hybrid | 1.933451 | 2.017993 | 0.002904 | 0.101201 |
| V3 Hybrid + Heuristic | 0.694190 | 5.352513 | 0.002231 | 0.039922 |
| V4 Balanced | 0.179536 | 0.403979 | 0.000961 | 0.008744 |
| V4 Cost-only Control | N/A | N/A | N/A | N/A |
| V4 Main | 0.294618 | 2.464429 | 0.001567 | 0.015039 |

### V4 Balanced improvements over V3

| Metric | V3_mean | V4_Balanced_mean | Mean_change_pct | V3_SD | V4_Balanced_SD | SD_reduction_pct |
| --- | --- | --- | --- | --- | --- | --- |
| SLA_Violation_pct | 5.070000 | 4.613333 | -9.007232 | 0.694190 | 0.179536 | 74.137283 |
| Latency_ms | 53.634160 | 42.272921 | -21.182841 | 5.352513 | 0.403979 | 92.452545 |
| Energy_J | 0.200349 | 0.193487 | -3.424686 | 0.002231 | 0.000961 | 56.943207 |
| Reward_per_task | 1.233251 | 1.273479 | 3.262001 | 0.039922 | 0.008744 | 78.096439 |

### Paired confidence intervals

| Method | Baseline | Metric | N_training_seeds | Difference | CI95_lower | CI95_upper | CI_excludes_zero |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V4 Balanced | V3 Hybrid + Heuristic | SLA_Violation_pct | 3 | -0.456667 | -1.991481 | 1.078147 | False |
| V4 Balanced | V3 Hybrid + Heuristic | Latency_ms | 3 | -11.361239 | -23.654342 | 0.931864 | False |
| V4 Balanced | V3 Hybrid + Heuristic | Energy_J | 3 | -0.006861 | -0.010225 | -0.003497 | True |
| V4 Balanced | V3 Hybrid + Heuristic | Reward_per_task | 3 | 0.040229 | -0.055186 | 0.135643 | False |

## 7. Conclusions

V4 Balanced improves all four mean metrics relative to V3 in the multi-seed experiment. It also exhibits lower observed standard deviation across training seeds.

Only energy reduction has a paired 95% confidence interval excluding zero for V4 Balanced versus V3 across training seeds.

Heuristic and cost-only controls remain competitive. The experiments do not establish general superiority of learned Q-values.

## 8. Limitations

- Simplified simulation environment.
- Only three training seeds.
- Fixed evaluation workloads in multi-seed CI.
- Confidence intervals are not adjusted for multiple comparisons.
- V4 configurations are fixed during inference.
- Earlier exploratory results are not combined with the retrained model results.
- No claim of exact reproduction of the paper.
