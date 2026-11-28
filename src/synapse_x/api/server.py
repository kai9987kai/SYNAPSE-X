"""Localhost FastAPI backend serving live physics, evolution, regeneration, and observatory UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from synapse_x.core.types import detect_hardware
from synapse_x.distributed.controllers import ControllerMode, HierarchicalController
from synapse_x.environments.suite import EnvironmentConfig, EnvironmentKind, create_environment
from synapse_x.evaluation.runner import run_counterfactual_pair, run_episode
from synapse_x.evolution.optimizer import EvolutionConfig, run_evolution
from synapse_x.genomes.genome import build_preset_genome
from synapse_x.hardware.constraints import HardwareConstraintConfig, export_spice_netlist
from synapse_x.imagination.engine import ImaginationEngine
from synapse_x.neurons.models import NEURON_CATALOGUE
from synapse_x.organelles.registry import ORGANELLE_REGISTRY
from synapse_x.regeneration.recovery import DamageKind, RecoveryStrategy
from synapse_x.research.experiments import EXPERIMENT_REGISTRY, HYPOTHESES, execute_experiment
from synapse_x.sensory.organs import ORGAN_FOUNDRY_SPECS

app = FastAPI(title="SYNAPSE-X v1.0 Research Observatory", version="1.0.0")

WEB_INDEX = Path(__file__).resolve().parents[3] / "web" / "index.html"


class SimulateRequest(BaseModel):
    family: str = "quadruped"
    env_kind: str = "uneven"
    controller_mode: str = "hierarchical"
    steps: int = Field(default=240, ge=30, le=1200)
    seed: int = 42
    has_passive_stabiliser: bool = False
    segment_length: float = Field(default=0.55, ge=0.2, le=1.1)
    joint_stiffness: float = Field(default=45.0, ge=5.0, le=200.0)


class EvolveRequest(BaseModel):
    family: str = "quadruped"
    env_kind: str = "uneven"
    algorithm: str = "ga"
    population_size: int = Field(default=8, ge=4, le=32)
    generations: int = Field(default=5, ge=2, le=20)
    use_imagination: bool = False
    seed: int = 42


class RegenerateRequest(BaseModel):
    family: str = "quadruped"
    damage_kind: str = "limb_loss"
    strategy: str = "combined_neurophysical"
    steps: int = Field(default=240, ge=60, le=600)
    seed: int = 42


class CounterfactualRequest(BaseModel):
    family: str = "quadruped"
    intervention: str = "remove_stabiliser"
    env_kind: str = "uneven"
    seed: int = 42


class HardwareRequest(BaseModel):
    family: str = "quadruped"
    quant_bits: int = Field(default=4, ge=2, le=16)
    analog_noise_std: float = Field(default=0.05, ge=0.0, le=0.5)
    seed: int = 42


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    if WEB_INDEX.exists():
        return HTMLResponse(WEB_INDEX.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>SYNAPSE-X Observatory</h1><p>web/index.html not found.</p>")


@app.get("/api/health")
def health() -> Dict[str, Any]:
    hw = detect_hardware()
    return {
        "status": "ok",
        "version": "1.0.0",
        "hardware": {
            "os": hw.os_name,
            "arch": hw.arch,
            "cpu_count": hw.cpu_count,
            "recommended_profile": hw.recommended_profile.value,
        },
    }


@app.get("/api/catalogues")
def catalogues() -> Dict[str, Any]:
    return {
        "neurons": {k.value: vars(v) for k, v in NEURON_CATALOGUE.items()},
        "organelles": {k: vars(v) for k, v in ORGANELLE_REGISTRY.items()},
        "sensory_organs": {k.value: vars(v) for k, v in ORGAN_FOUNDRY_SPECS.items()},
        "hypotheses": HYPOTHESES,
    }


@app.post("/api/simulate")
def api_simulate(req: SimulateRequest) -> Dict[str, Any]:
    g = build_preset_genome(req.family, distributed=(req.controller_mode == "hierarchical"))
    g.morphology.has_passive_stabiliser = req.has_passive_stabiliser
    g.morphology.segment_length = req.segment_length
    g.morphology.joint_stiffness = req.joint_stiffness
    env_cfg = EnvironmentConfig(kind=EnvironmentKind(req.env_kind), seed=req.seed)
    env_preview = create_environment(env_cfg)
    metrics, _, body, ledger, _ = run_episode(
        g,
        env_config=env_cfg,
        controller_mode=ControllerMode(req.controller_mode),
        steps=req.steps,
        seed=req.seed,
        record_trajectory=True,
    )
    return {
        "metrics": metrics.to_dict(),
        "trajectory": metrics.trajectory,
        "terrain": env_preview.terrain_points[:60],
        "body": body.to_dict(),
        "resources": ledger.to_dict(),
    }


@app.post("/api/evolve")
def api_evolve(req: EvolveRequest) -> Dict[str, Any]:
    res = run_evolution(
        EvolutionConfig(
            algorithm=req.algorithm,
            population_size=req.population_size,
            generations=req.generations,
            episode_steps=180,
            seed=req.seed,
            use_imagination=req.use_imagination,
            env_kind=EnvironmentKind(req.env_kind),
            family=req.family,
        )
    )
    return {
        "best_fitness": round(res.best_candidate.fitness, 4),
        "best_metrics": res.best_candidate.metrics.to_dict(),
        "best_genome": res.best_candidate.genome.to_dict(),
        "history": res.history,
        "qd_archive": list(res.qd_archive.values()),
        "lineage_count": len(res.lineage),
        "total_physics_evals": res.total_physics_evals,
        "total_imagination_ops": res.total_imagination_ops,
    }


@app.post("/api/regenerate")
def api_regenerate(req: RegenerateRequest) -> Dict[str, Any]:
    g = build_preset_genome(req.family)
    m_intact, _, _, _, _ = run_episode(g, steps=req.steps, seed=req.seed)
    m_nodamage_rec, _, _, _, _ = run_episode(
        g,
        steps=req.steps,
        seed=req.seed,
        damage_at_step=req.steps // 3,
        damage_kind=DamageKind(req.damage_kind),
        recovery_strategy=None,
    )
    m_rec, _, _, ledger, _ = run_episode(
        g,
        steps=req.steps,
        seed=req.seed,
        damage_at_step=req.steps // 3,
        damage_kind=DamageKind(req.damage_kind),
        recovery_strategy=RecoveryStrategy(req.strategy),
        record_trajectory=True,
    )
    return {
        "intact": m_intact.to_dict(),
        "unrecovered": m_nodamage_rec.to_dict(),
        "recovered": m_rec.to_dict(),
        "resources": ledger.to_dict(),
        "trajectory": m_rec.trajectory,
    }


@app.post("/api/counterfactual")
def api_counterfactual(req: CounterfactualRequest) -> Dict[str, Any]:
    g = build_preset_genome(req.family)
    g.morphology.has_passive_stabiliser = True
    return run_counterfactual_pair(
        g,
        intervention=req.intervention,
        env_config=EnvironmentConfig(EnvironmentKind(req.env_kind), seed=req.seed),
        steps=240,
        seed=req.seed,
    )


@app.post("/api/imagine")
def api_imagine(family: str = "quadruped", n_candidates: int = 8, seed: int = 42) -> Dict[str, Any]:
    g = build_preset_genome(family)
    imag = ImaginationEngine(seed=seed)
    rng = np.random.default_rng(seed)
    for k in range(4):
        mg = g.mutate(rng, rate=0.4)
        mk, _, _, _, _ = run_episode(mg, steps=150, seed=seed)
        imag.observe_outcome(mg, mk.fitness, mk.energy_spent)
    proposals = imag.propose_and_rank(g, n_candidates=n_candidates)
    out = []
    for p in proposals[:6]:
        actual, _, _, _, _ = run_episode(p.candidate_genome, steps=150, seed=seed)
        p.actual_fitness = actual.fitness
        p.prediction_error = round(abs(p.predicted_fitness - actual.fitness), 4)
        out.append(
            {
                "description": p.description,
                "predicted_fitness": round(p.predicted_fitness, 4),
                "actual_fitness": round(actual.fitness, 4),
                "prediction_error": p.prediction_error,
                "uncertainty": round(p.uncertainty, 4),
                "selected": p.selected,
            }
        )
    return {"proposals": out}


@app.post("/api/hardware")
def api_hardware(req: HardwareRequest) -> Dict[str, Any]:
    g = build_preset_genome(req.family)
    m_ideal, ctrl, _, _, _ = run_episode(g, steps=200, seed=req.seed)
    hw_cfg = HardwareConstraintConfig(enabled=True, quant_bits=req.quant_bits, analog_noise_std=req.analog_noise_std)
    m_hw, _, _, _, _ = run_episode(g, steps=200, seed=req.seed, hardware_cfg=hw_cfg)
    spice = export_spice_netlist(ctrl.central) if isinstance(ctrl, HierarchicalController) else ""
    return {
        "unconstrained": m_ideal.to_dict(),
        "constrained": m_hw.to_dict(),
        "spice_preview": spice[:1500],
    }


@app.get("/api/experiments")
def api_experiments() -> Dict[str, Any]:
    return {
        "experiments": [vars(v) for v in EXPERIMENT_REGISTRY.values()],
    }


@app.post("/api/run-experiment")
def api_run_experiment(exp_id: str = "SX-003") -> Dict[str, Any]:
    if exp_id not in EXPERIMENT_REGISTRY:
        raise HTTPException(status_code=404, detail=f"Experiment {exp_id} not found")
    return execute_experiment(exp_id, seeds=[11, 29, 47], pop_size=6, generations=3, steps=180)


def start_server(host: str = "127.0.0.1", port: int = 8765) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port, log_level="info")
