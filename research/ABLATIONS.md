# Ablation Studies

This document records the executed ablations from the pilot suite and 12-stage demonstration:

1. **Morphology Evolution Ablation (`SX-001`):** Freezing morphology (`evolve_morphology=False`) vs joint morphology+weight evolution (`evolve_morphology=True`) under a 6-pop × 3-gen budget. Result: `mean_diff = -0.6339` (`p = 0.5275`). Interpretation: Under very short evolutionary horizons, mutating limb geometry destabilises inherited neural weights faster than 3 generations can re-adapt.
2. **Imagination Pre-Screening Ablation (`SX-004`):** Standard GA vs Imagination-ranked candidate proposal. Result: `mean_diff = +0.2357` (`d = 0.3119`, `p = 1.0`). Interpretation: Positive directional signal, but 3 seeds is underpowered for statistical confirmation.
3. **Centralised vs Distributed Connectome Ablation (`SX-005`):** Centralised-only vs Hierarchical (`Central + X-REFLEXNET`) without pre-training. Result: `mean_diff = -1.0885`. Untrained peripheral oscillators add actuator energy cost before weights are tuned.
4. **Passive Elastic Stabiliser Ablation (`SX-007`):** Adding an unactuated spring-damper tail to an untrained quadruped slightly reduced fitness (`-0.1137`) due to added mass/drag.
5. **Hardware Quantisation Ablation (Stage 11 vs Stage 7):** Dropping from full-precision float32 to 4-bit quantised + noisy (`std=0.05`) actuator commands reduced distance from `+0.4400 m` to `-0.0709 m` while retaining `0.7622` postural stability.
