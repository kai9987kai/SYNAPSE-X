# Research and Engineering Limitations

1. **2D Physics Only:** The current implementation uses Pymunk (Chipmunk2D) for planar 2D rigid-body and spring-damper physics. 3D backends (MuJoCo/PyBullet) are supported architecturally via `PhysicsBackend` but not yet implemented.
2. **Pilot Sample Size:** The executed pilot suite (`benchmark_pilot.json`) used 3 paired seeds (`11, 29, 47`) and compact budgets (`pop=6, gen=3`) to fit consumer CPU runtime limits; larger `extended` campaigns (`pop=32+, gen=20+, seeds>=10`) are required for confirmatory statistical power.
3. **31 Registered Experiments Unexecuted:** `SX-001`–`SX-036` are all registered in `EXPERIMENT_REGISTRY` with reproduction commands, and 5 pilot experiments (`SX-001`, `SX-004`, `SX-005`, `SX-007`, `SX-015`) plus the 12-stage demo have been executed; the remaining 31 remain `registered` awaiting longer compute budgets.
4. **Unavailable Upstream `SONAPSE-ONEIRIS`:** The upstream `SONAPSE-ONEIRIS` repository is empty (`0 KB`), so imagination-guided development uses a standalone ensemble ridge-regression body/morphology model (`synapse_x.imagination`).
5. **Abstract Physical Units:** Mechanical power (`tau * omega`) and energy reserves are physically consistent simulation proxies, not calibrated hardware battery measurements.
6. **Optional Advanced Extensions (`Section 60`):** `X-REFLEXNET`, `X-PHYSIO` (resource ledger), and `X-SENSORY-GRAFT` are implemented in the core; speculative extensions such as `X-CHIMERA`, `X-SELF-ASSEMBLY`, and `X-EXOSKELETON` are deferred beyond v1.0 MVR.
