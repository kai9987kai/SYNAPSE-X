"""Explicit registry of synthetic organelles (experimental software abstractions)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict
import numpy as np


@dataclass(frozen=True)
class OrganelleSpec:
    name: str
    input_channels: int
    output_channels: int
    compute_cost: int
    stability_bound: float
    classification: str
    description: str


ORGANELLE_REGISTRY: Dict[str, OrganelleSpec] = {
    "strain_integrator": OrganelleSpec("strain_integrator", 2, 1, 2, 10.0, "experimental_abstraction", "Accumulates mechanical joint torque & impulse strain"),
    "motor_predictor": OrganelleSpec("motor_predictor", 2, 1, 3, 5.0, "experimental_abstraction", "Predicts next-step joint velocity from efference copy"),
    "energy_budget": OrganelleSpec("energy_budget", 2, 1, 1, 5.0, "experimental_abstraction", "Scales neural gain by local energy availability"),
    "motion_memory": OrganelleSpec("motion_memory", 2, 2, 2, 5.0, "experimental_abstraction", "Exponentially weighted temporal motion trace"),
    "damage_accumulator": OrganelleSpec("damage_accumulator", 1, 1, 1, 5.0, "experimental_abstraction", "Integrates persistent component health loss"),
    "sensor_calibrator": OrganelleSpec("sensor_calibrator", 2, 1, 2, 5.0, "experimental_abstraction", "Online bias/gain drift compensation for sensors"),
    "repair_regulator": OrganelleSpec("repair_regulator", 2, 1, 2, 5.0, "experimental_abstraction", "Gates repair signals by available material & energy"),
    "body_schema_assoc": OrganelleSpec("body_schema_assoc", 3, 1, 3, 5.0, "experimental_abstraction", "Associates motor-sensory correlation per limb"),
    "adaptive_reflex": OrganelleSpec("adaptive_reflex", 2, 1, 2, 5.0, "experimental_abstraction", "Modulates reflex threshold based on contact rate"),
    "error_accumulator": OrganelleSpec("error_accumulator", 2, 1, 2, 10.0, "experimental_abstraction", "Tracks prediction error for failure-driven updates"),
    "actuator_arbitration": OrganelleSpec("actuator_arbitration", 2, 1, 2, 5.0, "experimental_abstraction", "Blends central command with local reflex output"),
    "morph_adaptation_gate": OrganelleSpec("morph_adaptation_gate", 2, 1, 2, 5.0, "experimental_abstraction", "Triggers developmental proposal when error persists"),
    "comm_compressor": OrganelleSpec("comm_compressor", 4, 2, 2, 5.0, "experimental_abstraction", "Compresses peripheral telemetry under bandwidth caps"),
    "oscillatory_coord": OrganelleSpec("oscillatory_coord", 2, 2, 2, 5.0, "experimental_abstraction", "Local phase-coupled CPG oscillator compartment"),
    "uncertainty_regulator": OrganelleSpec("uncertainty_regulator", 2, 1, 2, 5.0, "experimental_abstraction", "Downweights noisy sensory channels dynamically"),
}


@dataclass
class OrganelleInstance:
    name: str
    state: float = 0.0
    aux_state: float = 0.0

    def step(self, x1: float, x2: float = 0.0) -> float:
        spec = ORGANELLE_REGISTRY[self.name]
        b = spec.stability_bound
        if self.name == "strain_integrator":
            self.state = float(np.clip(0.95 * self.state + 0.05 * abs(x1 * x2), -b, b))
        elif self.name == "error_accumulator":
            self.state = float(np.clip(0.9 * self.state + 0.1 * abs(x1 - x2), -b, b))
        elif self.name == "actuator_arbitration":
            # x1 = central cmd, x2 = local reflex
            self.state = float(np.clip(0.65 * x1 + 0.35 * x2, -1.0, 1.0))
        elif self.name == "oscillatory_coord":
            self.aux_state = (self.aux_state + 0.15 + 0.05 * x1) % (2.0 * np.pi)
            self.state = float(np.sin(self.aux_state))
        else:
            self.state = float(np.clip(0.85 * self.state + 0.15 * np.tanh(x1 + 0.5 * x2), -b, b))
        return self.state
