"""Joint body-connectome evolutionary optimisation with lineage tracking & MAP-Elites."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import copy
import numpy as np

from synapse_x.distributed.controllers import ControllerMode, HierarchicalController, build_controller
from synapse_x.environments.suite import EnvironmentConfig, EnvironmentKind
from synapse_x.evaluation.runner import EpisodeMetrics, run_episode
from synapse_x.genomes.genome import DevelopmentalGenome, build_preset_genome
from synapse_x.imagination.engine import ImaginationEngine
from synapse_x.sensory.organs import SensorySuite
from synapse_x.transplantation.graft import inherit_compatible_weights


@dataclass
class EvolutionConfig:
    algorithm: str = "ga"  # ga | random | es | map_elites | imagination_guided
    population_size: int = 12
    generations: int = 6
    episode_steps: int = 240
    seed: int = 42
    evolve_morphology: bool = True
    evolve_weights: bool = True
    evolve_sensory: bool = True
    use_imagination: bool = False
    controller_mode: ControllerMode = ControllerMode.HIERARCHICAL
    env_kind: EnvironmentKind = EnvironmentKind.UNEVEN
    family: str = "quadruped"


@dataclass
class CandidateRecord:
    genome: DevelopmentalGenome
    controller: Optional[object]
    fitness: float
    metrics: EpisodeMetrics
    generation: int


@dataclass
class EvolutionResult:
    best_candidate: CandidateRecord
    history: List[Dict[str, float]]
    lineage: List[Dict]
    qd_archive: Dict[str, Dict]
    total_physics_evals: int
    total_imagination_ops: int


def _evaluate_candidate(
    genome: DevelopmentalGenome,
    ctrl,
    cfg: EvolutionConfig,
    seed: int,
) -> tuple[EpisodeMetrics, object]:
    env_cfg = EnvironmentConfig(kind=cfg.env_kind, seed=seed)
    metrics, out_ctrl, _, _, _ = run_episode(
        genome,
        env_config=env_cfg,
        controller_mode=cfg.controller_mode,
        steps=cfg.episode_steps,
        seed=seed,
        controller=ctrl,
    )
    return metrics, out_ctrl


def run_evolution(cfg: EvolutionConfig) -> EvolutionResult:
    rng = np.random.default_rng(cfg.seed)
    base_genome = build_preset_genome(cfg.family, distributed=(cfg.controller_mode == ControllerMode.HIERARCHICAL))
    imagination = ImaginationEngine(seed=cfg.seed)

    population: List[Tuple[DevelopmentalGenome, Optional[object]]] = []
    for i in range(cfg.population_size):
        g = base_genome.mutate(rng, rate=0.35 if cfg.evolve_morphology else 0.0)
        body = g.decode_body()
        sens = SensorySuite(g.sensory, body, seed=cfg.seed + i)
        ctrl = build_controller(cfg.controller_mode, g, body, sens.obs_dim, seed=cfg.seed + i)
        population.append((g, ctrl))

    history: List[Dict[str, float]] = []
    lineage: List[Dict] = []
    qd_archive: Dict[str, Dict] = {}
    best_overall: Optional[CandidateRecord] = None
    total_evals = 0
    total_imag_ops = 0

    for gen in range(cfg.generations):
        scored: List[CandidateRecord] = []
        for idx, (g, ctrl) in enumerate(population):
            metrics, out_ctrl = _evaluate_candidate(g, ctrl, cfg, seed=cfg.seed + gen)
            total_evals += 1
            rec = CandidateRecord(genome=g, controller=out_ctrl, fitness=metrics.fitness, metrics=metrics, generation=gen)
            scored.append(rec)
            imagination.observe_outcome(g, metrics.fitness, metrics.energy_spent)

            # MAP-Elites QD binning: (segment_length bin, stiffness bin)
            b1 = int(np.clip((g.morphology.segment_length - 0.2) / 0.15, 0, 5))
            b2 = int(np.clip(g.morphology.joint_stiffness / 35.0, 0, 5))
            b_key = f"{b1}_{b2}"
            if b_key not in qd_archive or metrics.fitness > qd_archive[b_key]["fitness"]:
                qd_archive[b_key] = {
                    "bin": [b1, b2],
                    "fitness": round(metrics.fitness, 4),
                    "distance_x": round(metrics.distance_x, 4),
                    "genome_id": g.genome_id,
                }

            lineage.append(
                {
                    "generation": gen,
                    "genome_id": g.genome_id,
                    "parent_ids": g.parent_ids,
                    "fitness": round(metrics.fitness, 4),
                    "distance_x": round(metrics.distance_x, 4),
                    "valid": metrics.valid_physics,
                }
            )

        scored.sort(key=lambda r: r.fitness, reverse=True)
        if best_overall is None or scored[0].fitness > best_overall.fitness:
            best_overall = scored[0]

        fits = [r.fitness for r in scored]
        history.append(
            {
                "generation": gen,
                "best_fitness": round(float(max(fits)), 4),
                "mean_fitness": round(float(np.mean(fits)), 4),
                "best_distance_x": round(float(scored[0].metrics.distance_x), 4),
                "qd_cells": len(qd_archive),
            }
        )

        if gen == cfg.generations - 1:
            break

        # Reproduce next generation
        next_pop: List[Tuple[DevelopmentalGenome, Optional[object]]] = []
        elites = scored[: max(2, cfg.population_size // 4)]
        for e in elites:
            next_pop.append((copy.deepcopy(e.genome), copy.deepcopy(e.controller)))

        while len(next_pop) < cfg.population_size:
            if cfg.algorithm == "random":
                p_g = base_genome.mutate(rng, rate=0.5 if cfg.evolve_morphology else 0.0)
                body = p_g.decode_body()
                sens = SensorySuite(p_g.sensory, body, seed=cfg.seed + gen * 100 + len(next_pop))
                c_ctrl = build_controller(cfg.controller_mode, p_g, body, sens.obs_dim, seed=cfg.seed + gen * 100 + len(next_pop))
                next_pop.append((p_g, c_ctrl))
                continue

            # Tournament selection
            t1, t2 = rng.choice(len(scored), size=2, replace=False)
            parent = scored[t1] if scored[t1].fitness >= scored[t2].fitness else scored[t2]

            if cfg.use_imagination and cfg.evolve_morphology and len(imagination.X_hist) >= 3:
                proposals = imagination.propose_and_rank(parent.genome, n_candidates=6)
                total_imag_ops += 6 * 10 * 5
                child_g = proposals[0].candidate_genome
            elif cfg.evolve_morphology:
                child_g = parent.genome.mutate(rng)
            else:
                child_g = copy.deepcopy(parent.genome)
                child_g.parent_ids = [parent.genome.genome_id]
                child_g.generation = gen + 1

            body = child_g.decode_body()
            sens = SensorySuite(child_g.sensory, body, seed=cfg.seed + gen * 100 + len(next_pop))
            child_ctrl = build_controller(cfg.controller_mode, child_g, body, sens.obs_dim, seed=cfg.seed + gen * 100 + len(next_pop))

            if cfg.evolve_weights and hasattr(parent.controller, "get_flat_weights") and hasattr(child_ctrl, "set_flat_weights"):
                if isinstance(parent.controller, HierarchicalController) and isinstance(child_ctrl, HierarchicalController):
                    inherit_compatible_weights(parent.controller, child_ctrl)
                w = child_ctrl.get_flat_weights()
                w = w + rng.normal(0, 0.12, size=w.shape).astype(np.float32)
                child_ctrl.set_flat_weights(w)

            next_pop.append((child_g, child_ctrl))

        population = next_pop

    assert best_overall is not None
    return EvolutionResult(
        best_candidate=best_overall,
        history=history,
        lineage=lineage,
        qd_archive=qd_archive,
        total_physics_evals=total_evals,
        total_imagination_ops=total_imag_ops,
    )
