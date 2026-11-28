# Negative and Null Experimental Findings

In accordance with SYNAPSE-X's scientific integrity protocol, all negative and null results are reported without post-hoc redesign:

1. **Energy Depletion Blocking Regeneration (`SX-015` and Stage 9):** Under the closed resource ledger (`energy = 600.0`), high-torque locomotion depleted the energy reserve before `damage_at_step = 80`. Consequently, `ledger.spend_repair()` returned `False` (preventing free repairs) and `combined_neurophysical` achieved identical fitness (`-14.6735`) to `behavioural_only`. **Lesson:** Physical regeneration is physically impossible without either energy foraging (`EnvironmentKind.RESOURCE_FORAGING`) or energy-efficient gait evolution.
2. **Untrained Distributed Peripheral Overhead (`SX-005`):** Before evolutionary tuning, adding peripheral `X-REFLEXNET` oscillators increased neural ops and actuator work, yielding `mean_diff = -1.0885` relative to centralised control.
3. **Short-Budget Joint Co-Evolution Penalty (`SX-001`):** With only 6 individuals × 3 generations, simultaneous morphology+weight mutations underperformed fixed-body weight evolution (`mean_diff = -0.6339`). Joint co-evolution requires larger evaluation budgets (as seen in Stage 7/12 where co-evolved SYNAPSE-X beat PID and CPG).
4. **4-Bit Hardware Quantisation Degradation (Stage 11):** Without hardware-aware training, 4-bit quantisation + noise reversed forward locomotion (`+0.4400 m` -> `-0.0709 m`).
