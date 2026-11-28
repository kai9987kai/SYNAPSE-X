# Reproducibility Protocol

## Environment
- **OS:** Windows 11 / Windows x64
- **Python:** 3.12.10
- **Core Dependencies:** `numpy`, `scipy`, `pymunk==7.4.0`, `pyyaml`, `pydantic`, `matplotlib`, `fastapi`, `uvicorn`, `reportlab`

## Exact Reproduction Commands (Windows PowerShell)

```powershell
# 1. Install in editable mode
pip install -e . --no-build-isolation --no-deps

# 2. Run automated test suite (24 tests)
pytest -v

# 3. Run smoke check
python -m synapse_x smoke

# 4. Run pilot benchmark suite (creates results/benchmark_pilot.json)
python -m synapse_x benchmark --profile pilot

# 5. Run 12-stage primary demonstration (creates results/demo_12_stage.json)
python -m synapse_x research --seed 42

# 6. Generate scientific figures (creates results/figures/*.png)
python scripts/generate_figures.py

# 7. Export verified .sxa + .scx agent package
python -m synapse_x export-agent --out agents/demo.sxa

# 8. Launch offline interactive research observatory
python -m synapse_x dashboard
```
