# Experimental Results (Executed Pilot & 12-Stage Demonstration)

All measurements below were produced by actual execution of the SYNAPSE-X v1.0 physics and neural engine (`results/benchmark_pilot.json` and `results/demo_12_stage.json`).

## 1. Pilot Benchmark Suite (Paired Seeds: 11, 29, 47)

| Experiment | Hypothesis | Mean Baseline | Mean Treatment | Mean Diff (T - B) | 95% Bootstrap CI | Cohen's d | Permutation p | Outcome |
|---|---|---:|---:|---:|---|---:|---:|---|
| `SX-001` | H1 | -12.4749 | -13.1089 | -0.6339 | [-1.2935, +0.0049] | -0.9761 | 0.5275 | Null / Negative under micro budget |
| `SX-004` | H8 | -13.1089 | -12.8732 | +0.2357 | [-0.3740, +1.0811] | +0.3119 | 1.0000 | Positive trend, inconclusive (N=3) |
| `SX-005` | H3 | -14.0228 | -15.1113 | -1.0885 | [-1.3356, -0.7667] | -3.7316 | 0.2627 | Negative (untrained peripheral overhead) |
| `SX-007` | H2 | -15.1113 | -15.2250 | -0.1137 | [-0.5505, +0.2409] | -0.2828 | 0.7662 | Null (passive tail mass penalty) |
| `SX-015` | H6 | -14.6735 | -14.6735 | 0.0000 | [0.0000, 0.0000] | 0.0000 | 1.0000 | Null (energy depleted before repair) |

## 2. 12-Stage Primary Research Demonstration (`seed=42`)

| Stage | Description | Distance X (m) | Stability | Body-Schema MSE | Fitness J |
|---|---|---:|---:|---:|---:|
| 1 | Initial flat locomotion (untrained) | -1.2214 | 0.4686 | 0.008965 | -23.9683 |
| 2 | Uneven terrain challenge | -1.0575 | 0.3322 | 0.009460 | -18.7861 |
| 7 | Co-evolved morphology + neural adaptation | **+0.4400** | 0.8570 | **0.008939** | **-13.6920** |
| 9 | Post-limb-loss (energy depleted at step 80) | -0.1963 | 0.8290 | 0.009811 | -15.0763 |
| 10 | Held-out rough terrain generalisation | **+0.2350** | 0.6729 | 0.009206 | -14.8385 |
| 11 | 4-bit quantised + noisy hardware constraints | -0.0709 | 0.7622 | 0.008657 | -15.0931 |
| 12a | Matched PID baseline (uneven terrain) | -0.0567 | **0.9450** | 0.013369 | -14.3336 |
| 12b | Matched CPG baseline (uneven terrain) | -0.1206 | 0.9295 | 0.012002 | -14.5232 |

![Pilot Experiments](file:///c:/Users/kai99/Downloads/New%20folder%20(4)/results/figures/fig1_pilot_experiments.png)
![12-Stage Demo](file:///c:/Users/kai99/Downloads/New%20folder%20(4)/results/figures/fig2_12stage_demo.png)
![Baseline Comparison](file:///c:/Users/kai99/Downloads/New%20folder%20(4)/results/figures/fig3_baseline_comparison.png)
