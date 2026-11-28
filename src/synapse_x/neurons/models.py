"""Synthetic neuron catalogue for embodied physical agents."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict
import numpy as np


class NeuronFamily(str, Enum):
    RATE_ADAPTIVE = "rate_adaptive"
    LIF = "lif"
    ADAPTIVE_LIF = "adaptive_lif"
    IZHIKEVICH = "izhikevich"
    DUAL_SOMA = "dual_soma"
    MULTI_COMPARTMENT = "multi_compartment"
    MECHANORECEPTOR = "mechanoreceptor"
    JOINT_ANGLE = "joint_angle"
    TENDON_TENSION = "tendon_tension"
    PROPRIOCEPTIVE = "proprioceptive"
    VESTIBULAR = "vestibular"
    BALANCE = "balance"
    LOCAL_REFLEX = "local_reflex"
    DAMAGE_SENSITIVE = "damage_sensitive"
    STRUCTURAL_GROWTH = "structural_growth"
    REGENERATION = "regeneration"
    BODY_SCHEMA = "body_schema"
    PREDICTIVE_MOTOR = "predictive_motor"
    ENERGY_REGULATION = "energy_regulation"
    TERRAIN_ADAPTATION = "terrain_adaptation"
    GRAFT_INTERFACE = "graft_interface"
    SENSORY_ARBITRATION = "sensory_arbitration"
    MORPHOLOGY_EVALUATION = "morphology_evaluation"
    PASSIVE_COMPUTATION_DETECTOR = "passive_computation_detector"


@dataclass(frozen=True)
class NeuronSpec:
    family: NeuronFamily
    tau: float
    threshold: float
    gain: float
    adaptation_rate: float
    compute_cost: int
    description: str


NEURON_CATALOGUE: Dict[NeuronFamily, NeuronSpec] = {
    NeuronFamily.RATE_ADAPTIVE: NeuronSpec(NeuronFamily.RATE_ADAPTIVE, 0.15, 0.0, 1.0, 0.05, 1, "Leaky tanh rate neuron with homeostatic adaptation"),
    NeuronFamily.LIF: NeuronSpec(NeuronFamily.LIF, 0.08, 0.85, 1.2, 0.0, 1, "Leaky integrate-and-fire spiking neuron"),
    NeuronFamily.ADAPTIVE_LIF: NeuronSpec(NeuronFamily.ADAPTIVE_LIF, 0.10, 0.80, 1.2, 0.12, 2, "LIF with spike-frequency adaptation current"),
    NeuronFamily.IZHIKEVICH: NeuronSpec(NeuronFamily.IZHIKEVICH, 0.05, 1.0, 1.0, 0.08, 3, "Izhikevich-style 2-variable bursting/regular spiking abstraction"),
    NeuronFamily.DUAL_SOMA: NeuronSpec(NeuronFamily.DUAL_SOMA, 0.12, 0.0, 1.1, 0.06, 3, "Clean-room dual-soma (basal/apical) neuron with axonal feedback"),
    NeuronFamily.MULTI_COMPARTMENT: NeuronSpec(NeuronFamily.MULTI_COMPARTMENT, 0.12, 0.0, 1.15, 0.05, 3, "Dendritic-somatic multi-compartment integrator"),
    NeuronFamily.MECHANORECEPTOR: NeuronSpec(NeuronFamily.MECHANORECEPTOR, 0.05, 0.05, 1.5, 0.2, 1, "Encodes contact pressure and rapid deformation"),
    NeuronFamily.JOINT_ANGLE: NeuronSpec(NeuronFamily.JOINT_ANGLE, 0.08, 0.0, 1.0, 0.0, 1, "Encodes joint configuration in [-1, 1]"),
    NeuronFamily.TENDON_TENSION: NeuronSpec(NeuronFamily.TENDON_TENSION, 0.06, 0.1, 1.3, 0.05, 1, "Encodes actuator torque/load"),
    NeuronFamily.PROPRIOCEPTIVE: NeuronSpec(NeuronFamily.PROPRIOCEPTIVE, 0.10, 0.0, 1.0, 0.02, 1, "Integrates limb relative pose"),
    NeuronFamily.VESTIBULAR: NeuronSpec(NeuronFamily.VESTIBULAR, 0.07, 0.0, 1.2, 0.03, 1, "Encodes chassis tilt and angular velocity"),
    NeuronFamily.BALANCE: NeuronSpec(NeuronFamily.BALANCE, 0.10, 0.0, 1.4, 0.04, 2, "Computes postural error and corrective drive"),
    NeuronFamily.LOCAL_REFLEX: NeuronSpec(NeuronFamily.LOCAL_REFLEX, 0.03, 0.2, 1.6, 0.1, 1, "Fast peripheral reflex without central inference"),
    NeuronFamily.DAMAGE_SENSITIVE: NeuronSpec(NeuronFamily.DAMAGE_SENSITIVE, 0.20, 0.15, 1.5, 0.0, 1, "Activates proportionally to component health loss"),
    NeuronFamily.STRUCTURAL_GROWTH: NeuronSpec(NeuronFamily.STRUCTURAL_GROWTH, 0.50, 0.4, 1.0, 0.01, 2, "Emits bounded developmental growth signals"),
    NeuronFamily.REGENERATION: NeuronSpec(NeuronFamily.REGENERATION, 0.40, 0.3, 1.1, 0.02, 2, "Coordinates resource-gated repair requests"),
    NeuronFamily.BODY_SCHEMA: NeuronSpec(NeuronFamily.BODY_SCHEMA, 0.18, 0.0, 1.0, 0.05, 2, "Associates motor efference copy with sensory state"),
    NeuronFamily.PREDICTIVE_MOTOR: NeuronSpec(NeuronFamily.PREDICTIVE_MOTOR, 0.12, 0.0, 1.1, 0.04, 2, "Estimates expected next joint velocity"),
    NeuronFamily.ENERGY_REGULATION: NeuronSpec(NeuronFamily.ENERGY_REGULATION, 0.30, 0.0, 1.0, 0.02, 1, "Modulates gain according to remaining energy reserve"),
    NeuronFamily.TERRAIN_ADAPTATION: NeuronSpec(NeuronFamily.TERRAIN_ADAPTATION, 0.20, 0.0, 1.2, 0.06, 2, "Adapts gait amplitude/frequency to contact variance"),
    NeuronFamily.GRAFT_INTERFACE: NeuronSpec(NeuronFamily.GRAFT_INTERFACE, 0.10, 0.0, 1.0, 0.04, 2, "Bridges central and peripheral connectomes"),
    NeuronFamily.SENSORY_ARBITRATION: NeuronSpec(NeuronFamily.SENSORY_ARBITRATION, 0.12, 0.0, 1.2, 0.05, 2, "Weights conflicting sensory streams by reliability"),
    NeuronFamily.MORPHOLOGY_EVALUATION: NeuronSpec(NeuronFamily.MORPHOLOGY_EVALUATION, 0.25, 0.0, 1.0, 0.02, 2, "Scores predicted utility of candidate body changes"),
    NeuronFamily.PASSIVE_COMPUTATION_DETECTOR: NeuronSpec(NeuronFamily.PASSIVE_COMPUTATION_DETECTOR, 0.25, 0.0, 1.0, 0.02, 2, "Estimates ratio of elastic/passive motion to active torque"),
}


def step_neuron_population(
    model: str,
    v: np.ndarray,
    u: np.ndarray,
    drive: np.ndarray,
    dt: float = 1.0 / 30.0,
    tau: float = 0.15,
    threshold: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised update for a neural population. Returns (new_v, new_u, output)."""
    alpha = float(np.clip(dt / max(1e-3, tau), 0.01, 0.95))
    if model == "lif":
        v_next = v * (1.0 - alpha) + drive * alpha
        spikes = (v_next >= threshold).astype(np.float32)
        v_next = np.where(spikes > 0, 0.0, v_next)
        return v_next, u, spikes
    if model == "izhikevich":
        # Bounded dimensionless Izhikevich-like abstraction
        dv = (0.8 * v * v + 1.5 * v + 0.5 - u + drive) * alpha
        du = 0.15 * (0.2 * v - u) * alpha
        v_next = np.clip(v + dv, -2.0, 2.0)
        u_next = np.clip(u + du, -2.0, 2.0)
        spikes = (v_next >= 1.2).astype(np.float32)
        v_next = np.where(spikes > 0, -0.6, v_next)
        u_next = np.where(spikes > 0, u_next + 0.25, u_next)
        return v_next, u_next, spikes
    if model == "dual_soma":
        # Basal soma (v) + apical/feedback soma (u)
        v_next = np.tanh((1.0 - alpha) * v + alpha * (drive + 0.35 * u))
        u_next = np.tanh((1.0 - 0.5 * alpha) * u + 0.5 * alpha * (0.6 * v_next - 0.2 * drive))
        out = 0.7 * v_next + 0.3 * u_next
        return v_next, u_next, out
    # Default: rate_adaptive
    v_next = np.tanh((1.0 - alpha) * v + alpha * (drive - 0.15 * u))
    u_next = u * 0.96 + 0.04 * np.abs(v_next)
    return v_next, u_next, v_next
