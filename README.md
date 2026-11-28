# SYNAPSE-X v1.0

**Adaptive Embodied Intelligence, Neurophysical Co-Evolution, Synthetic Sensory Organs and Regenerative Morphological Computing**

SYNAPSE-X is a standalone, CPU-first scientific research laboratory built on Python 3.12 and Pymunk (Chipmunk2D) for investigating embodied intelligence as a coupled interaction between physical morphology, evolvable sensory organs, distributed recurrent connectomes, closed resource economies, regeneration, and imagination-guided adaptation.

## Quick Start (Windows PowerShell)

```powershell
# Install dependencies and editable package
pip install -r requirements.txt
pip install -e . --no-build-isolation --no-deps

# Run automated tests
pytest -v

# Run smoke check
python -m synapse_x smoke

# Run 12-stage primary demonstration
python -m synapse_x research --seed 42

# Run pilot benchmark suite
python -m synapse_x benchmark --profile pilot

# Export verified .sxa + .scx agent package
python -m synapse_x export-agent --out agents/demo.sxa

# Launch offline interactive research observatory (http://127.0.0.1:8765)
python -m synapse_x dashboard
```

## Key Documentation

- [Upstream Repository Audit](docs/UPSTREAM_REPOSITORY_AUDIT.md)
- [Reuse & Compatibility Matrix](docs/REUSE_AND_COMPATIBILITY.md)
- [Architecture Decisions](docs/ARCHITECTURE_DECISIONS.md)
- [Project Boundaries](docs/PROJECT_BOUNDARIES.md)
- [Master Prompt Coverage Audit](docs/MASTER_PROMPT_AUDIT.md)
- [Scientific Paper](research/PAPER.md) & [PAPER.pdf](research/PAPER.pdf)
- [Results](research/RESULTS.md) | [Negative Results](research/NEGATIVE_RESULTS.md) | [Limitations](research/LIMITATIONS.md)
