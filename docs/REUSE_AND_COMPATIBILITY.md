# Reuse and Compatibility Matrix

This document maps verified mechanisms from the audited upstream repositories to SYNAPSE-X modules, noting licence compatibility and interface contracts.

| Capability Domain | Upstream Source(s) | Licence Compatibility | SYNAPSE-X Target Module | Integration Strategy |
|---|---|---|---|---|
| **Checkpoint & Connectome Exchange (`.scx`)** | `SONAPSE-SCX` (`SCX-1.0.md`, `manifest.schema.json`) | MIT | `synapse_x.interoperability.scx` | Implement SCX-1.0 compatible manifest, typed arrays (`<f4`, `<i4`, `|u1`), canonical JSON, SHA-256 integrity, and `.sxa` agent package wrapper. |
| **Vectorised Connectomes & Organelles** | `SONAPSE-MORPHOGENESIS` | Clean-room reimpl. | `synapse_x.connectomes`, `synapse_x.neurons`, `synapse_x.organelles` | Sparse/vectorised NumPy connectome engine with heterogeneous neuron types and stateful cellular organelles. |
| **Dual-Soma & Multi-Compartment Neurons** | `Two-Soma-Neuron-Lab` (GPL-3.0), `NEUROWEAVE-LAB` (MIT) | Clean-room math (MIT) | `synapse_x.neurons` | Clean-room mathematical implementation of dual-soma (basal/apical) compartments and axonal feedback. |
| **Virtual Hardware Constraints & SPICE/KiCad** | `NEUROWEAVE-N1` | MIT | `synapse_x.hardware` | Finite-precision quantisation, 3.3V analogue saturation proxy, latency/bandwidth limits, and SPICE/KiCad netlist exporter. |
| **Failure-Driven Learning** | `SUPERMIX-ANTIPODE` | Apache-2.0 / Clean-room | `synapse_x.learning.failure_driven` | Verified failure taxonomy (fall, overload, prediction error, sensory loss), negative experience buffer, targeted replay. |
| **Imagination-Guided Development** | `SONAPSE-ONEIRIS` (unavailable), `Evo-OMEGA` | MIT (Standalone) | `synapse_x.imagination` | Standalone learned predictive body/morphology model (`F_theta`) with explicit compute-cost accounting. |
| **Regeneration & Self-Modeling** | `prometheus-alpha`, `morpheus` | MIT | `synapse_x.regeneration`, `synapse_x.body_schema` | Damage injection, behavioural/neural/physical recovery strategies, and predictive body-schema self-model. |
| **Neural Grafting & Symbiosis** | `NEUROGRAFT`, `SONAPSE-SYMBIOSIS`, `CORTEX-ECCNR` | Clean-room / MIT | `synapse_x.transplantation` | Component-level local controller + physical limb transplantation and morphology-aware inheritance. |
| **Paired-Seed Rigour & Anti-Self-Deception** | `Evo-OMEGA`, `GhostInTheMachine`, `morpheus` | MIT | `synapse_x.research`, `synapse_x.evaluation` | Paired seeds, immutable manifests, bootstrap CIs, permutation tests, and anti-reward-hacking auditors. |
| **Deterministic Core + Offline Browser UI** | `GenesisEngine`, `SONAPSE-FRACTAL` | MIT | `synapse_x.physics`, `web/` | Strict separation of deterministic Python physics/neural core from the offline HTML/Canvas/WebGL observatory. |
