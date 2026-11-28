# Architecture Decisions (ADR Summary)

## ADR-001: 2D Physics Engine Selection — Pymunk (Chipmunk2D)
- **Decision:** Use `pymunk 7.4.0` (MIT licence) as the primary 2D rigid-body, articulated-joint, spring-damper, collision, and terrain physics backend, behind an abstract `PhysicsBackend` interface (`synapse_x.physics.base`).
- **Rationale:** Pure-Python wheels with compiled Chipmunk2D CFFI bindings are available natively on Windows x64 (`pymunk-7.4.0-cp312-win_amd64.whl`), require zero compiler toolchain, run deterministically with fixed `dt` and seeded RNG, and support rigid bodies, rotary/pin/damped-spring joints, torque/force limits, friction, and custom collision handlers.
- **Extensibility:** The `PhysicsBackend` abstraction allows future 3D backends (e.g. MuJoCo/PyBullet) without changing agent, genome, or connectome interfaces.

## ADR-002: Coupled Multi-Timescale Dynamical System
- **Decision:** Implement `Agent(t) = {G, B(t), N(t), S(t), A(t), M(t), R(t), W(t)}` with explicit timescale separation:
  1. **Fast Physics Step** (`dt = 1/60 s`, e.g., 60 Hz)
  2. **Peripheral / Local Reflexes** (configurable, default 60 Hz)
  3. **Central Connectome & Sensory Integration** (configurable, default 15–30 Hz)
  4. **Online Learning & Body-Schema Updates** (periodic, e.g., every 10–30 steps)
  5. **Developmental Growth / Regeneration** (slow discrete events gated by resource ledger `R(t)`)
  6. **Evolutionary Selection** (generation-level)

## ADR-003: Closed & Auditable Resource Economy
- **Decision:** Maintain separate ledgers for **Energy** (Joules-proxy), **Material** (mass/structural units), and **Compute** (neural ops + physics evals + imagination model ops). Every actuator torque, neural spike/step, sensor sample, growth event, and repair event deducts from the corresponding budget. Negative balances are prevented by clamping/disabling actions.

## ADR-004: Safe Agent & Connectome Serialization (`.sxa` + `.scx`)
- **Decision:** Store SYNAPSE-X agents in `.sxa` (ZIP archive containing `manifest.json`, `genome.json`, `morphology.json`, `resources.json`, `history.json`, and `connectomes/*.scx`), where each `.scx` follows SONAPSE-SCX 1.0 JSON/array conventions with SHA-256 checksums. No `pickle` or arbitrary code execution is ever used.

## ADR-005: Offline-First Research Observatory
- **Decision:** Build `web/index.html` with embedded CSS/JS and zero CDN dependencies, served by a localhost FastAPI (`uvicorn`) backend (`synapse_x.api`), plus an offline static mode for inspecting exported experiment JSONs.
