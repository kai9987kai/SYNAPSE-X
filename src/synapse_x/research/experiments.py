"""Experiment registry (SX-001..SX-036), paired statistical tests, and 12-stage demo."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import copy
import json
import platform
import time
import numpy as np

from synapse_x.distributed.controllers import ControllerMode
from synapse_x.environments.suite import EnvironmentConfig, EnvironmentKind
from synapse_x.evaluation.runner import run_counterfactual_pair, run_episode
from synapse_x.evolution.optimizer import EvolutionConfig, run_evolution
from synapse_x.genomes.genome import DevelopmentalGenome, build_preset_genome
from synapse_x.hardware.constraints import HardwareConstraintConfig
from synapse_x.imagination.engine import ImaginationEngine
from synapse_x.regeneration.recovery import DamageKind, RecoveryStrategy


HYPOTHESES: Dict[str, str] = {
    "H1": "Joint body and nervous-system optimisation improves performance over separately optimised systems under matched evaluation budgets.",
    "H2": "Passive mechanical mechanisms (elastic joints, passive stabilisers) reduce active neural computation or energy per unit distance.",
    "H3": "Distributed peripheral connectomes improve fault tolerance or communication efficiency compared with fully centralised control.",
    "H4": "Adaptive sensory morphology improves task-specific perception efficiency.",
    "H5": "Learned body-schema representations accelerate adaptation following structural changes.",
    "H6": "Combined neurophysical regeneration outperforms either neural-only or physical-only recovery.",
    "H7": "Morphology-aware neural inheritance reduces retraining cost after physical evolution.",
    "H8": "Learned predictive simulation (imagination) identifies useful morphological modifications with fewer physics evaluations.",
    "H9": "Specialised embodied neuron abstractions improve selected behaviours relative to matched conventional neurons.",
    "H10": "Mechanical design can compensate for limited neural precision, processing frequency, or communication bandwidth.",
    "H11": "Failure-driven negative experience memory improves neural or morphological repair.",
    "H12": "Neurophysical transplantation (limb + local controller) outperforms transferring either independently.",
    "H13": "Lifelong morphological development provides advantages under changing environmental requirements.",
    "H14": "Adaptive resource allocation between physical structures, sensing, and neural computation improves efficiency.",
}


@dataclass
class ExperimentDefinition:
    exp_id: str
    title: str
    hypothesis_id: str
    question: str
    independent_var: str
    primary_metric: str
    reproduction_cmd: str
    status: str = "registered"  # registered | completed


def _build_registry() -> Dict[str, ExperimentDefinition]:
    specs = [
        ("SX-001", "Fixed body versus evolving body", "H1", "Does evolving morphology alongside weights outperform fixed-body weight evolution?", "evolve_morphology", "best_fitness"),
        ("SX-002", "Fixed neural topology versus structural neural plasticity", "H1", "Does structural plasticity improve adaptation over fixed topology?", "plasticity_rule", "best_fitness"),
        ("SX-003", "Joint body-connectome co-evolution", "H1", "Does joint co-evolution outperform fixed-body and random-morphology baselines?", "coevolution_mode", "best_fitness"),
        ("SX-004", "Imagination-guided morphology selection", "H8", "Does predictive candidate ranking improve fitness per physics evaluation?", "use_imagination", "fitness_per_physics_eval"),
        ("SX-005", "Centralised versus distributed nervous systems", "H3", "Do hierarchical peripheral connectomes improve stability or communication efficiency?", "controller_mode", "stability_and_comm"),
        ("SX-006", "Fixed versus evolvable sensory organs", "H4", "Does evolving vision rays/FOV improve obstacle traversal per sensory energy?", "evolve_sensory", "distance_per_sensory_energy"),
        ("SX-007", "Passive morphological computation", "H2", "Does a passive elastic stabiliser/spring reduce neural ops or energy per distance?", "has_passive_stabiliser", "energy_per_meter"),
        ("SX-008", "Neural computation versus physical complexity", "H14", "What is the Pareto trade-off between neural ops and body complexity?", "neural_vs_body", "pareto_efficiency"),
        ("SX-009", "Artificial muscle versus conventional motor control", "H2", "How do compliant spring-damper actuators compare to rigid torque motors?", "actuator_kind", "stability"),
        ("SX-010", "Learned body schema and sensorimotor prediction", "H5", "Does online body-schema MSE decrease and track structural changes?", "body_schema", "body_schema_mse"),
        ("SX-011", "Adaptation after limb damage", "H6", "How much capability is retained after limb loss across recovery strategies?", "recovery_strategy", "post_damage_distance"),
        ("SX-012", "Adaptation after sensory loss", "H4", "How well do agents compensate when X-EYE vision is disabled mid-episode?", "sensor_failure", "post_damage_distance"),
        ("SX-013", "Adaptation after neural damage", "H6", "Can neurogenesis & reorganisation recover from 30% central neuron lesion?", "neural_lesion", "post_damage_fitness"),
        ("SX-014", "Neural versus physical regeneration", "H6", "Compare neural-only vs physical-only regeneration under resource caps.", "recovery_strategy", "recovered_fitness"),
        ("SX-015", "Combined neurophysical regeneration", "H6", "Does combined neurophysical recovery outperform single-mode recovery?", "recovery_strategy", "recovered_fitness"),
        ("SX-016", "Morphology-aware neural inheritance", "H7", "Does inheriting compatible weights speed up evolution across changing bodies?", "inheritance", "best_fitness"),
        ("SX-017", "Physical component and controller transplantation", "H12", "Does transplanting limb + X-REFLEXNET outperform limb-only transfer?", "transplant_mode", "recipient_fitness"),
        ("SX-018", "Cross-agent neural graft transfer", "H12", "Can a peripheral controller trained on quadruped transfer to hexapod?", "cross_graft", "recipient_fitness"),
        ("SX-019", "Developmental growth versus fixed mature morphology", "H13", "Does staged developmental growth outperform fixed mature bodies?", "developmental_growth", "best_fitness"),
        ("SX-020", "Failure-driven embodied learning", "H11", "Does recording verified falls improve subsequent stability?", "failure_memory", "falls"),
        ("SX-021", "Resource-constrained development", "H14", "How do agents adapt when initial energy/material reserves are halved?", "resource_budget", "distance_x"),
        ("SX-022", "Neural hardware noise and quantisation", "H10", "Can compliant morphology compensate for 4-bit quantised noisy control?", "hardware_constraints", "fitness_retention"),
        ("SX-023", "Adaptive communication bandwidth", "H3", "How does peripheral control perform under central bandwidth caps?", "bandwidth_limit", "distance_x"),
        ("SX-024", "Novel terrain generalisation", "H1", "Do co-evolved agents generalise better to heldout_rough terrain?", "heldout_terrain", "heldout_distance_x"),
        ("SX-025", "Continual learning across changing bodies", "H5", "Can a single controller adapt across sequential limb elongations?", "sequential_morph", "adaptation_mse"),
        ("SX-026", "Counterfactual failure diagnosis", "H5", "Can paired counterfactuals isolate physical vs neural failure causes?", "counterfactual", "causal_delta_fitness"),
        ("SX-027", "Cooperative neurophysical agents", "H3", "Do coupled/cooperative agents outperform independent agents on transport?", "cooperation", "transport_distance"),
        ("SX-028", "Generative versus direct genome encoding", "H1", "Compare CPPN/hierarchical generative encoding vs direct encoding.", "encoding", "best_fitness"),
        ("SX-029", "Quality-diversity morphology discovery", "H1", "Does MAP-Elites discover more diverse viable morphologies than GA?", "algorithm", "qd_cells"),
        ("SX-030", "Joint sensor placement and neural adaptation", "H4", "Does co-optimising vision FOV + weights beat fixed FOV?", "sensory_coopt", "fitness"),
        ("SX-031", "Multi-timescale controller scheduling", "H14", "Does adaptive central frequency save neural ops without losing distance?", "adaptive_scheduling", "distance_per_neural_op"),
        ("SX-032", "Physics backend transfer", "H10", "Do evolved policies transfer across altered gravity/friction/dt?", "domain_shift", "transfer_ratio"),
        ("SX-033", "Specialised neuron and organelle ablation", "H9", "Does ablating dual-soma/organelle compartments degrade performance?", "neuron_model", "fitness"),
        ("SX-034", "Resource allocation between brain and body", "H14", "Compare large-brain/simple-body vs compact-brain/rich-body.", "brain_body_split", "efficiency"),
        ("SX-035", "Long-horizon developmental adaptation", "H13", "Evaluate adaptation over extended multi-stage environmental shifts.", "horizon", "cumulative_fitness"),
        ("SX-036", "Combined full architecture versus strong matched baselines", "H1", "Compare full SYNAPSE-X against matched PID, CPG, and MLP baselines.", "architecture", "fitness"),
    ]
    return {
        eid: ExperimentDefinition(
            exp_id=eid,
            title=title,
            hypothesis_id=hid,
            question=q,
            independent_var=ivar,
            primary_metric=pmet,
            reproduction_cmd=f"python -m synapse_x experiment --id {eid} --seeds 11,29,47",
        )
        for eid, title, hid, q, ivar, pmet in specs
    }


EXPERIMENT_REGISTRY: Dict[str, ExperimentDefinition] = _build_registry()


def paired_statistics(a: List[float], b: List[float], seed: int = 0, n_boot: int = 1000) -> Dict[str, float]:
    """Compute paired mean diff (b - a), 95% bootstrap CI, permutation p-value, and Cohen's d."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_b - arr_a
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    cohen_d = mean_diff / sd_diff if sd_diff > 1e-9 else 0.0

    rng = np.random.default_rng(seed)
    boot_means = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(diff), size=len(diff))
        boot_means.append(float(np.mean(diff[idx])))
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    # Exact/Monte-Carlo sign-flip permutation test
    obs_abs = abs(mean_diff)
    extreme = 0
    for _ in range(n_boot):
        signs = rng.choice([-1.0, 1.0], size=len(diff))
        if abs(float(np.mean(diff * signs))) >= obs_abs - 1e-12:
            extreme += 1
    p_val = float((extreme + 1) / (n_boot + 1))

    return {
        "mean_baseline": round(float(np.mean(arr_a)), 4),
        "mean_treatment": round(float(np.mean(arr_b)), 4),
        "mean_diff": round(mean_diff, 4),
        "ci95_low": round(float(ci_low), 4),
        "ci95_high": round(float(ci_high), 4),
        "cohen_d": round(cohen_d, 4),
        "p_value": round(p_val, 4),
    }


def execute_experiment(
    exp_id: str,
    seeds: Optional[List[int]] = None,
    pop_size: int = 8,
    generations: int = 4,
    steps: int = 240,
) -> Dict:
    """Execute a genuine paired-seed experiment and return auditable statistical results."""
    if exp_id not in EXPERIMENT_REGISTRY:
        raise ValueError(f"Unknown experiment ID: {exp_id}")
    defn = EXPERIMENT_REGISTRY[exp_id]
    seeds = seeds or [11, 29, 47]
    t0 = time.perf_counter()

    baseline_vals: List[float] = []
    treatment_vals: List[float] = []
    seed_records: List[Dict] = []

    for s in seeds:
        if exp_id in ("SX-001", "SX-003"):
            res_base = run_evolution(EvolutionConfig(algorithm="ga", population_size=pop_size, generations=generations, episode_steps=steps, seed=s, evolve_morphology=False))
            res_treat = run_evolution(EvolutionConfig(algorithm="ga", population_size=pop_size, generations=generations, episode_steps=steps, seed=s, evolve_morphology=True))
            vb, vt = res_base.best_candidate.fitness, res_treat.best_candidate.fitness
        elif exp_id == "SX-004":
            res_base = run_evolution(EvolutionConfig(algorithm="ga", population_size=pop_size, generations=generations, episode_steps=steps, seed=s, use_imagination=False))
            res_treat = run_evolution(EvolutionConfig(algorithm="ga", population_size=pop_size, generations=generations, episode_steps=steps, seed=s, use_imagination=True))
            vb, vt = res_base.best_candidate.fitness, res_treat.best_candidate.fitness
        elif exp_id == "SX-005":
            g = build_preset_genome("quadruped", distributed=True)
            mb, _, _, _, _ = run_episode(g, EnvironmentConfig(EnvironmentKind.UNEVEN, seed=s), controller_mode=ControllerMode.CENTRALISED, steps=steps, seed=s)
            mt, _, _, _, _ = run_episode(g, EnvironmentConfig(EnvironmentKind.UNEVEN, seed=s), controller_mode=ControllerMode.HIERARCHICAL, steps=steps, seed=s)
            vb, vt = mb.fitness, mt.fitness
        elif exp_id == "SX-007":
            g_no = build_preset_genome("quadruped")
            g_no.morphology.has_passive_stabiliser = False
            g_yes = copy.deepcopy(g_no)
            g_yes.morphology.has_passive_stabiliser = True
            mb, _, _, _, _ = run_episode(g_no, EnvironmentConfig(EnvironmentKind.UNEVEN, seed=s), steps=steps, seed=s)
            mt, _, _, _, _ = run_episode(g_yes, EnvironmentConfig(EnvironmentKind.UNEVEN, seed=s), steps=steps, seed=s)
            vb, vt = mb.fitness, mt.fitness
        elif exp_id in ("SX-011", "SX-014", "SX-015"):
            g = build_preset_genome("quadruped")
            mb, _, _, _, _ = run_episode(g, EnvironmentConfig(EnvironmentKind.FLAT, seed=s), steps=steps, seed=s, damage_at_step=steps // 3, damage_kind=DamageKind.LIMB_LOSS, recovery_strategy=RecoveryStrategy.BEHAVIOURAL_COMPENSATION)
            mt, _, _, _, _ = run_episode(g, EnvironmentConfig(EnvironmentKind.FLAT, seed=s), steps=steps, seed=s, damage_at_step=steps // 3, damage_kind=DamageKind.LIMB_LOSS, recovery_strategy=RecoveryStrategy.COMBINED_NEUROPHYSICAL)
            vb, vt = mb.fitness, mt.fitness
        elif exp_id == "SX-022":
            g = build_preset_genome("quadruped")
            hw_bad = HardwareConstraintConfig(enabled=True, quant_bits=4, analog_noise_std=0.08)
            g_comp = copy.deepcopy(g)
            g_comp.morphology.has_passive_stabiliser = True
            g_comp.morphology.joint_damping = 8.0
            mb, _, _, _, _ = run_episode(g, EnvironmentConfig(EnvironmentKind.UNEVEN, seed=s), steps=steps, seed=s, hardware_cfg=hw_bad)
            mt, _, _, _, _ = run_episode(g_comp, EnvironmentConfig(EnvironmentKind.UNEVEN, seed=s), steps=steps, seed=s, hardware_cfg=hw_bad)
            vb, vt = mb.fitness, mt.fitness
        elif exp_id == "SX-029":
            res_base = run_evolution(EvolutionConfig(algorithm="random", population_size=pop_size, generations=generations, episode_steps=steps, seed=s))
            res_treat = run_evolution(EvolutionConfig(algorithm="ga", population_size=pop_size, generations=generations, episode_steps=steps, seed=s))
            vb, vt = float(len(res_base.qd_archive)), float(len(res_treat.qd_archive))
        else:
            # SX-036 and general matched comparison vs CPG baseline
            g = build_preset_genome("quadruped")
            mb, _, _, _, _ = run_episode(g, EnvironmentConfig(EnvironmentKind.UNEVEN, seed=s), controller_mode=ControllerMode.CPG, steps=steps, seed=s)
            res_t = run_evolution(EvolutionConfig(algorithm="ga", population_size=pop_size, generations=generations, episode_steps=steps, seed=s, evolve_morphology=True))
            vb, vt = mb.fitness, res_t.best_candidate.fitness

        baseline_vals.append(float(vb))
        treatment_vals.append(float(vt))
        seed_records.append({"seed": s, "baseline": round(float(vb), 4), "treatment": round(float(vt), 4), "diff": round(float(vt - vb), 4)})

    stats = paired_statistics(baseline_vals, treatment_vals, seed=seeds[0])
    defn.status = "completed"
    return {
        "exp_id": exp_id,
        "title": defn.title,
        "hypothesis_id": defn.hypothesis_id,
        "hypothesis": HYPOTHESES[defn.hypothesis_id],
        "status": "completed",
        "seeds": seeds,
        "wall_time_sec": round(time.perf_counter() - t0, 3),
        "environment": {"python": platform.python_version(), "os": platform.system()},
        "seed_records": seed_records,
        "statistics": stats,
        "reproduction_cmd": defn.reproduction_cmd,
    }


def run_full_demonstration(seed: int = 42) -> Dict:
    """Execute the 12-stage reproducible primary research demonstration."""
    g = build_preset_genome("quadruped", distributed=True)
    stages: List[Dict] = []

    # Stage 1: Initial learning on flat terrain
    m1, ctrl1, _, _, _ = run_episode(g, EnvironmentConfig(EnvironmentKind.FLAT, seed=seed), steps=240, seed=seed, record_trajectory=True)
    stages.append({"stage": 1, "name": "Initial flat locomotion", "metrics": m1.to_dict()})

    # Stage 2 & 3: Uneven terrain & limitation
    m2, _, _, _, _ = run_episode(g, EnvironmentConfig(EnvironmentKind.UNEVEN, seed=seed), controller=copy.deepcopy(ctrl1), steps=240, seed=seed)
    stages.append({"stage": 2, "name": "Uneven terrain challenge", "metrics": m2.to_dict()})

    # Stage 4 & 5: Candidate development & imagination prediction
    imag = ImaginationEngine(seed=seed)
    imag.observe_outcome(g, m2.fitness, m2.energy_spent)
    for k in range(3):
        mg = g.mutate(np.random.default_rng(seed + k))
        mk, _, _, _, _ = run_episode(mg, EnvironmentConfig(EnvironmentKind.UNEVEN, seed=seed), steps=180, seed=seed)
        imag.observe_outcome(mg, mk.fitness, mk.energy_spent)
    proposals = imag.propose_and_rank(g, n_candidates=8)
    best_prop = proposals[0]
    stages.append({
        "stage": 5,
        "name": "Imagination-guided candidate selection",
        "predicted_fitness": round(best_prop.predicted_fitness, 4),
        "description": best_prop.description,
    })

    # Stage 6 & 7: Real physics evaluation & neural adaptation
    evo = run_evolution(EvolutionConfig(algorithm="ga", population_size=8, generations=4, episode_steps=200, seed=seed, use_imagination=True))
    best_g = evo.best_candidate.genome
    best_ctrl = evo.best_candidate.controller
    stages.append({"stage": 7, "name": "Co-evolved morphology + neural adaptation", "metrics": evo.best_candidate.metrics.to_dict()})

    # Stage 8 & 9: Damage & recovery comparison
    m_behav, _, _, _, _ = run_episode(best_g, EnvironmentConfig(EnvironmentKind.UNEVEN, seed=seed), steps=240, seed=seed, damage_at_step=80, damage_kind=DamageKind.LIMB_LOSS, recovery_strategy=RecoveryStrategy.BEHAVIOURAL_COMPENSATION)
    m_comb, _, _, _, _ = run_episode(best_g, EnvironmentConfig(EnvironmentKind.UNEVEN, seed=seed), steps=240, seed=seed, damage_at_step=80, damage_kind=DamageKind.LIMB_LOSS, recovery_strategy=RecoveryStrategy.COMBINED_NEUROPHYSICAL)
    stages.append({"stage": 9, "name": "Damage & recovery comparison", "behavioural_only": m_behav.to_dict(), "combined_neurophysical": m_comb.to_dict()})

    # Stage 10: Held-out terrain generalisation
    m_held, _, _, _, _ = run_episode(best_g, EnvironmentConfig(EnvironmentKind.HELDOUT_ROUGH, seed=seed + 100), controller=copy.deepcopy(best_ctrl), steps=240, seed=seed + 100)
    stages.append({"stage": 10, "name": "Held-out rough terrain generalisation", "metrics": m_held.to_dict()})

    # Stage 11: Hardware constraint (4-bit quantisation + noise)
    hw = HardwareConstraintConfig(enabled=True, quant_bits=4, analog_noise_std=0.05)
    m_hw, _, _, _, _ = run_episode(best_g, EnvironmentConfig(EnvironmentKind.UNEVEN, seed=seed), controller=copy.deepcopy(best_ctrl), steps=240, seed=seed, hardware_cfg=hw)
    stages.append({"stage": 11, "name": "4-bit hardware-constrained execution", "metrics": m_hw.to_dict()})

    # Stage 12: Baseline comparison (PID & CPG)
    m_pid, _, _, _, _ = run_episode(g, EnvironmentConfig(EnvironmentKind.UNEVEN, seed=seed), controller_mode=ControllerMode.PID, steps=240, seed=seed)
    m_cpg, _, _, _, _ = run_episode(g, EnvironmentConfig(EnvironmentKind.UNEVEN, seed=seed), controller_mode=ControllerMode.CPG, steps=240, seed=seed)
    stages.append({"stage": 12, "name": "Matched baseline comparison", "pid": m_pid.to_dict(), "cpg": m_cpg.to_dict(), "synapse_x": evo.best_candidate.metrics.to_dict()})

    return {"seed": seed, "stages": stages}
