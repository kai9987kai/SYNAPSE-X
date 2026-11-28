# Upstream Repository Audit

**Audit Date:** 2026-11-28  
**Target Account:** `https://github.com/kai9987kai` (261 public repositories enumerated via GitHub REST API v3)  
**Scope:** 30 named upstream repositories specified in the SYNAPSE-X v1.0 directive.

---

## 1. Executive Summary

Of the 30 named repositories:
- **29 repositories** exist and contain inspectable source trees, documentation, and metadata.
- **1 repository (`SONAPSE-ONEIRIS`)** exists on GitHub (`size=0 KB`) but has an empty/uninitialized git tree (`HTTP 404` on `/contents`), meaning no upstream ONEIRIS code is available.
- **Licenses:** Most repositories are `MIT` or `Apache-2.0` (`3d-animal-simulator-Hybrid-Agent`, `SONAPSE-SPECTRA`, `SONAPSE-SYMBIOSIS`, `SUPERMIX-ANTIPODE` per README/notice), with `Two-Soma-Neuron-Lab` under `GPL-3.0` (must NOT be copied verbatim into an MIT core; clean-room reimplementation of dual-soma equations is used instead), and several marked `NOASSERTION` on GitHub (`Sonapse-LAB`, `SONAPSE-MORPHOGENESIS`, `CORTEX-ECCNR`, `Supermix-Poseidon`, `Supermix-expanse`, `NEUROGRAFT`).

---

## 2. Repository-by-Repository Audit Matrix

| Repository | Status | Primary Language | License (GitHub SPDX) | Size | Key Inspected Structure | Reusable Mechanisms & Limitations |
|---|---|---|---:|---:|---|---|
| `Sonapse-LAB` | Found | Python | NOASSERTION | 22,720 KB | `synapse/`, `configs/`, `docs/`, `tests/`, `scripts/` | CPU connectome workbench, executed-transition learner, planning off by default. |
| `SONAPSE-MORPHOGENESIS` | Found | Python | NOASSERTION | 22,119 KB | `sonapse_morphogenesis/`, `schemas/`, `results/`, `scripts/` | Vectorized `CompiledConnectomeEngine`, synthetic neurons & organelles (12 modules). |
| `SONAPSE-RECURSION` | Found | HTML/Python | MIT | 3,039 KB | `sonapse_recursion/`, `web/`, `results/`, `tests/` | Learned neural transition emulation, nested state, fixed-resource grafts. |
| `SONAPSE-SCX` | Found | Python | MIT | 432 KB | `specification/`, `schemas/`, `src/sonapse_scx/`, `tests/` | **Directly interoperable:** SCX 1.0 spec (`SCX-1.0.md`, `manifest.schema.json`), typed arrays + canonical JSON, profiles (`SCX-STRUCTURE`..`SCX-COMPLETE`), SHA integrity. |
| `SONAPSE-SPECTRA` | Found | Python | NOASSERTION (Apache-2.0 in desc) | 1,285 KB | `src/`, `configs/`, `dashboard/`, `research/` | Multidimensional neuronal communication, spectral mixing, spatiotemporal perception. |
| `SONAPSE-SYMBIOSIS` | Found | Python | NOASSERTION (Apache-2.0 in desc) | 5,156 KB | `src/`, `configs/`, `dashboard/`, `research/` | Cooperative connectomes, sparse Dale's-law multi-compartment connectomes, skill transfer. |
| `SONAPSE-ONEIRIS` | **Empty / Unavailable** | None | None | 0 KB | `404 Not Found` on `/contents` | **Limitation recorded:** No upstream code exists. SYNAPSE-X implements a clearly labelled standalone predictive body-model & imagination engine. |
| `SONAPSE-FRACTAL` | Found | HTML | MIT | 30 KB | `sonapse_embodied_world_lab.html` | Single-file offline embodied connectome simulator with fractal-inspired topologies. |
| `NEUROWEAVE-LAB` | Found | HTML | MIT | 108 KB | `index.html`, `docs/`, `tests/` | Multi-soma connectome and adaptive-learning browser lab. |
| `NEUROWEAVE-N1` | Found | HTML/Python | MIT | 490 KB | `src/`, `dashboard/`, `configs/`, `research/` | 4-dendrite, 6-soma-channel neuron -> 3.3V virtual analogue/hybrid circuits, SPICE/KiCad netlist export, 16-neuron micro-connectome rover benchmark. |
| `NEURO-VIRTUAL` | Found | Python | MIT | 1,223 KB | `src/`, `dashboard/`, `datasets/`, `tests/` | Learned neural emulation & virtualisation (Modes A & B). |
| `CORTEX-ECCNR` | Found | Python | NOASSERTION | 372 KB | `src/`, `dashboard/`, `research/`, `tests/` | Evolutionary connectome consolidation, repair, fusion across lineages. |
| `SUPERMIX-ANTIPODE` | Found | JS/Python | NOASSERTION (Apache-2.0 in desc) | 150,948 KB | `src/`, `dashboard/`, `checkpoints/`, `tests/` | Verified failure-driven learning (negative experience memory, step-audited failures). |
| `Supermix` | Found | Python | MIT | 398,234 KB | `ARCHITECTURE.md`, `MODEL_CARD_V28.md`, `SCF91_*` | Active desktop/monorepo; heavy LLM/Omni focus, not directly needed for 2D physics embodied core. |
| `Supermix-Aether` | Found | Python | MIT | 2,376 KB | `aether/`, `configs/`, `docs/`, `tests/` | Sparse 512-neuron NeuroWave-X with 7 communication controls in delayed-cue navigation. |
| `Supermix-Poseidon` | Found | Python | NOASSERTION | 12,157 KB | `poseidon/`, `configs/`, `docs/`, `tests/` | Tidal core + prediction, memory, planning, replay verification. |
| `Supermix-expanse` | Found | Python | NOASSERTION | 13,167 KB | `expanse/`, `supermix-archimedes/` | Distilled/grafted large model; outside SYNAPSE-X CPU-first embodied scope. |
| `Graft-brain` | Found | Python | MIT | 9,226 KB | `graftbrain/`, `state/`, `PAPER.md`, `tests/` | Multi-site cross-wired connectome fusion + closed-loop raycasting sensory inputs. |
| `Evo-OMEGA` | Found | Python | MIT | 755 KB | `engine/`, `evolution/`, `organisms/`, `cognition/`, `api/`, `frontend/` | Spatially explicit ALife, typed genetic evolution, spiking/plastic connectomes, predictive world models, paired-seed experiments. |
| `Evolution-Paradox` | Found | Python | MIT | 2,393 KB | `src/`, `dashboard/`, `configs/`, `research/` | Shock survival and form conservation in artificial life. |
| `OMNIS-COGNITIVE` | Found | Python | MIT | 538 KB | `core/`, `cognition/`, `genesis/`, `hardware/`, `experiments/` | Dynamic connectome + multi-level adaptive memory orchestration. |
| `GhostInTheMachine` | Found | Python | MIT | 21,661 KB | `claims/`, `prereg/`, `paper/`, `docs/`, `figures/` | Causal emergence, preregistration, and rigorous statistical/claims discipline. |
| `Two-Soma-Neuron-Lab` | Found | HTML | **GPL-3.0** | 52 KB | `index.html` | Dual-soma synthetic neurons & axonal feedback grafts. **License note:** GPL-3.0; clean-room mathematical reimplementation only. |
| `3d-animal-simulator-Hybrid-Agent` | Found | JavaScript | Apache-2.0 | 393 KB | `src/`, `hybrid-learning-v6.html`, `docs/` | Browser 3D ecosystem/agent simulator (Three.js). |
| `GenesisEngine` | Found | Python | MIT | 166 KB | `src/`, `web/`, `experiments/`, `tests/` | Regulatory genome -> multicellular body + nervous system in 2D, deterministic Python core separate from renderer. |
| `morpheus` | Found | Python | MIT | 502 KB | `src/`, `claims/`, `prereg/`, `web/`, `tests/` | Self-modeling tissues, membrane-voltage memory, anti-self-deception auditor. |
| `prometheus-alpha` | Found | Python | MIT | 3,611 KB | `src/`, `claims/`, `prereg/`, `paper/`, `web/` | Regeneration after head loss & memory persistence. |
| `NEUROGRAFT` | Found | HTML/Python | NOASSERTION | 22,395 KB | `neurograft/`, `docs/`, `reports/`, `examples/` | Provenance-preserving neural graph connection via trainable routing layer. |
| `FAULTLINE` | Found | Python | MIT | 155 KB | `faultline/`, `research/`, `web/`, `tests/` | Zero-dependency CPU-local correlated failure analysis. |
| `CROSSWIRE` | Found | Python | MIT | 1,534 KB | `crosswire/`, `docs/`, `paper/`, `tests/` | Interface synthesis & compatibility contracts across adapters. |

---

## 3. Recorded Limitations & Standalone Fallbacks

1. **`SONAPSE-ONEIRIS` is empty (`0 KB`, 404 on tree):** Implemented a standalone predictive body-model and imagination-guided morphological candidate evaluator (`synapse_x.imagination`) using an ensemble/MLP forward model trained on real sensorimotor & morphological transition tuples, with strict separation between imagined evaluations and true physics evaluations.
2. **GPL-3.0 (`Two-Soma-Neuron-Lab`) & `NOASSERTION` repositories:** No source code was copied verbatim from GPL-3.0 or unasserted-license repositories. All SYNAPSE-X modules are implemented cleanly from first principles in MIT-licensed Python 3.12, citing conceptual inspiration and preserving attribution.
3. **Standalone Independence:** SYNAPSE-X does not import or require any external `kai9987kai` package at runtime; optional interoperability adapters (such as `.scx` export/import following `SONAPSE-SCX 1.0`) are built directly into `synapse_x.interoperability`.
