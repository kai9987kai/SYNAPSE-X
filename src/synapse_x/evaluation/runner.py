"""Closed-loop episode evaluation, multi-objective metrics, and counterfactual analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import copy
import math
import numpy as np

from synapse_x.body_schema.model import BodySchemaModel
from synapse_x.core.types import AntiShortcutAuditor, TimescaleConfig, TimescaleScheduler
from synapse_x.distributed.controllers import ControllerMode, HierarchicalController, build_controller
from synapse_x.environments.suite import EnvironmentConfig, EnvironmentKind, create_environment
from synapse_x.genomes.genome import DevelopmentalGenome
from synapse_x.hardware.constraints import HardwareConstraintConfig, apply_hardware_constraints
from synapse_x.learning.failure_driven import FailureCategory, FailureMemory
from synapse_x.morphology.graph import BodyGraph
from synapse_x.regeneration.recovery import DamageKind, RecoveryStrategy, apply_damage, execute_recovery
from synapse_x.resources.economy import ResourceLedger
from synapse_x.sensory.organs import SensorySuite


@dataclass
class EpisodeMetrics:
    distance_x: float
    mean_speed: float
    stability: float
    falls: int
    energy_spent: float
    mechanical_work: float
    elastic_energy_mean: float
    neural_ops: int
    comm_messages: int
    body_schema_mse: float
    resources_collected: float
    fitness: float
    valid_physics: bool
    violations: List[str] = field(default_factory=list)
    trajectory: List[Dict[str, float]] = field(default_factory=list)
    failure_counts: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "distance_x": round(self.distance_x, 4),
            "mean_speed": round(self.mean_speed, 4),
            "stability": round(self.stability, 4),
            "falls": self.falls,
            "energy_spent": round(self.energy_spent, 4),
            "mechanical_work": round(self.mechanical_work, 4),
            "elastic_energy_mean": round(self.elastic_energy_mean, 4),
            "neural_ops": self.neural_ops,
            "comm_messages": self.comm_messages,
            "body_schema_mse": round(self.body_schema_mse, 6),
            "resources_collected": round(self.resources_collected, 3),
            "fitness": round(self.fitness, 4),
            "valid_physics": self.valid_physics,
            "violations": self.violations,
            "failure_counts": self.failure_counts,
        }


def run_episode(
    genome: DevelopmentalGenome,
    env_config: Optional[EnvironmentConfig] = None,
    controller_mode: ControllerMode = ControllerMode.HIERARCHICAL,
    steps: int = 360,
    seed: int = 0,
    controller=None,
    hardware_cfg: Optional[HardwareConstraintConfig] = None,
    timescale_cfg: Optional[TimescaleConfig] = None,
    damage_at_step: Optional[int] = None,
    damage_kind: DamageKind = DamageKind.LIMB_LOSS,
    recovery_strategy: Optional[RecoveryStrategy] = None,
    record_trajectory: bool = False,
    bandwidth_limit: Optional[int] = None,
) -> tuple[EpisodeMetrics, object, BodyGraph, ResourceLedger, BodySchemaModel]:
    """Run a single closed-loop neurophysical episode with full resource & integrity accounting."""
    env_cfg = env_config or EnvironmentConfig(kind=EnvironmentKind.FLAT, seed=seed)
    env = create_environment(env_cfg)
    body = genome.decode_body()
    val = body.validate()
    ledger = ResourceLedger()
    ledger.record_physics_eval(1)

    if not val.valid:
        return (
            EpisodeMetrics(
                distance_x=0.0,
                mean_speed=0.0,
                stability=0.0,
                falls=1,
                energy_spent=0.0,
                mechanical_work=0.0,
                elastic_energy_mean=0.0,
                neural_ops=0,
                comm_messages=0,
                body_schema_mse=1.0,
                resources_collected=0.0,
                fitness=-50.0,
                valid_physics=False,
                violations=val.reasons,
            ),
            controller,
            body,
            ledger,
            BodySchemaModel(8, 4),
        )

    env.backend.spawn_body_graph(body, offset=(0.0, 0.25))
    sensory = SensorySuite(genome.sensory, body, seed=seed)
    if controller is None:
        ctrl = build_controller(controller_mode, genome, body, sensory.obs_dim, bandwidth_limit=bandwidth_limit, seed=seed)
    else:
        ctrl = controller
        ctrl.reset_state()

    n_act = max(1, len(body.active_joints()))
    schema = BodySchemaModel(sensory.obs_dim, n_act, seed=seed)
    failures = FailureMemory()
    auditor = AntiShortcutAuditor()
    scheduler = TimescaleScheduler(timescale_cfg)
    hw_cfg = hardware_cfg or HardwareConstraintConfig(enabled=False)
    rng = np.random.default_rng(seed)

    snap = env.backend.step(1e-4)
    start_x = snap.com_position[0]
    obs = sensory.observe(snap, env, ledger)
    prev_obs = obs.copy()
    prev_act = np.zeros(n_act, dtype=np.float32)

    falls = 0
    tilt_accum = 0.0
    mech_work_total = 0.0
    elastic_samples: List[float] = []
    res_collected = 0.0
    traj: List[Dict[str, float]] = []

    for t in range(steps):
        if damage_at_step is not None and t == damage_at_step:
            apply_damage(damage_kind, body, backend=env.backend, controller=ctrl if isinstance(ctrl, HierarchicalController) else None, sensory=sensory)
            if recovery_strategy is not None:
                execute_recovery(
                    recovery_strategy,
                    body,
                    ctrl if isinstance(ctrl, HierarchicalController) else None,
                    sensory,
                    ledger,
                    rng,
                )

        instability = min(1.0, abs(snap.chassis_angle) / 0.8 + schema.mean_error)
        ticks = scheduler.tick(instability_score=instability)
        modulator = float(np.clip(snap.com_velocity[0] * 0.3 - abs(snap.chassis_angle) * 0.5, -1.0, 1.0))

        cmds = ctrl.step(obs, snap, do_central=ticks["central"], ledger=ledger, dt=env.backend.config.dt, modulator=modulator)
        j_keys = sorted(body.active_joints(), key=lambda j: j.id)
        act_vec = np.array([cmds.get(j.id, 0.0) for j in j_keys], dtype=np.float32)
        if hw_cfg.enabled:
            act_vec = apply_hardware_constraints(act_vec, hw_cfg, rng)
            for idx, j in enumerate(j_keys):
                cmds[j.id] = float(act_vec[idx])

        e_scale = 1.0 if ledger.energy > 1.0 else 0.0
        work = env.backend.apply_actuator_commands(cmds, energy_scale=e_scale)
        ledger.spend_motion_energy(work)
        ledger.spend_maintenance(len(body.components), env.backend.config.dt)
        mech_work_total += work

        snap = env.backend.step()
        if not auditor.audit_step(snap.com_position, snap.com_velocity, snap.max_impulse):
            failures.record(t, FailureCategory.PHYSICAL, auditor.violations[-1], 1.0, obs, act_vec)
            break

        e_gain, m_gain = env.collect_nearby_resources(snap.com_position)
        if e_gain > 0 or m_gain > 0:
            ledger.acquire_energy(e_gain)
            ledger.acquire_material(m_gain)
            res_collected += e_gain + m_gain

        obs = sensory.observe(snap, env, ledger)
        if ticks["learning"]:
            b_vec = BodySchemaModel.encode_body(body)
            schema.update(prev_obs, prev_act, b_vec, obs, ledger=ledger)

        if abs(snap.chassis_angle) > 1.15:
            falls += 1
            failures.record(t, FailureCategory.COORDINATION, "excessive_tilt_fall", abs(snap.chassis_angle), obs, act_vec)

        tilt_accum += abs(snap.chassis_angle)
        elastic_samples.append(snap.elastic_energy)
        prev_obs = obs
        prev_act = act_vec

        if record_trajectory and (t % 3 == 0):
            traj.append(
                {
                    "t": round(snap.time, 3),
                    "x": round(snap.com_position[0], 3),
                    "y": round(snap.com_position[1], 3),
                    "angle": round(snap.chassis_angle, 3),
                    "energy": round(ledger.energy, 2),
                    "mech_power": round(snap.mechanical_power, 3),
                }
            )

    dist_x = float(snap.com_position[0] - start_x)
    sim_time = max(1e-3, snap.time)
    mean_speed = dist_x / sim_time
    stability = float(max(0.0, 1.0 - (tilt_accum / max(1, steps)) / 1.2))
    comm_msgs = getattr(ctrl, "comm_messages_sent", 0)

    # Multi-objective scalarisation J = wT*T + wS*S - wE*E - wD*D
    fitness = (
        dist_x * 2.0
        + stability * 4.0
        + res_collected * 0.05
        - ledger.total_energy_spent * 0.03
        - falls * 0.15
    )
    if auditor.violations:
        fitness = -100.0

    metrics = EpisodeMetrics(
        distance_x=dist_x,
        mean_speed=mean_speed,
        stability=stability,
        falls=falls,
        energy_spent=ledger.total_energy_spent,
        mechanical_work=mech_work_total,
        elastic_energy_mean=float(np.mean(elastic_samples)) if elastic_samples else 0.0,
        neural_ops=ledger.compute_neural_ops,
        comm_messages=comm_msgs,
        body_schema_mse=schema.mean_error,
        resources_collected=res_collected,
        fitness=float(fitness),
        valid_physics=len(auditor.violations) == 0,
        violations=auditor.violations,
        trajectory=traj,
        failure_counts=failures.summary_counts(),
    )
    return metrics, ctrl, body, ledger, schema


def run_counterfactual_pair(
    genome: DevelopmentalGenome,
    intervention: str = "remove_stabiliser",
    env_config: Optional[EnvironmentConfig] = None,
    steps: int = 300,
    seed: int = 42,
) -> Dict:
    """Run paired counterfactual trials from identical initial RNG & environment state."""
    base_metrics, base_ctrl, _, _, _ = run_episode(genome, env_config=env_config, steps=steps, seed=seed, record_trajectory=True)

    mod_genome = copy.deepcopy(genome)
    if intervention == "remove_stabiliser":
        mod_genome.morphology.has_passive_stabiliser = False
    elif intervention == "shorten_limbs":
        mod_genome.morphology.segment_length = max(0.25, mod_genome.morphology.segment_length * 0.6)
    elif intervention == "lower_stiffness":
        mod_genome.morphology.joint_stiffness = max(5.0, mod_genome.morphology.joint_stiffness * 0.3)
    elif intervention == "disable_vision":
        mod_genome.sensory.use_vision = False

    cf_metrics, _, _, _, _ = run_episode(mod_genome, env_config=env_config, steps=steps, seed=seed, record_trajectory=True)
    return {
        "intervention": intervention,
        "seed": seed,
        "baseline": base_metrics.to_dict(),
        "counterfactual": cf_metrics.to_dict(),
        "causal_delta_distance": round(cf_metrics.distance_x - base_metrics.distance_x, 4),
        "causal_delta_fitness": round(cf_metrics.fitness - base_metrics.fitness, 4),
        "baseline_trajectory": base_metrics.trajectory,
        "counterfactual_trajectory": cf_metrics.trajectory,
    }
