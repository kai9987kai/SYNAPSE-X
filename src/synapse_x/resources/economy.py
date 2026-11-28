"""Closed and auditable resource accounting for Energy, Material, and Compute.

Physical work, electrical/abstract energy proxies, structural material reserves,
and computational operations are tracked in separate ledgers so units are never
conflated and no action, growth, or repair is ever free.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass(frozen=True)
class ResourceCosts:
    """Explicit abstract cost coefficients."""

    neural_op_energy: float = 1e-4
    synapse_transmission_energy: float = 5e-5
    sensor_sample_energy: float = 2e-4
    maintenance_per_component: float = 1e-3
    growth_energy_per_unit: float = 5.0
    growth_material_per_unit: float = 1.0
    repair_energy_per_unit: float = 4.0
    repair_material_per_unit: float = 0.8
    neurogenesis_energy: float = 1.5
    imagination_op_compute: float = 1.0


@dataclass
class ResourceLedger:
    """Auditable resource balances for a single embodied agent."""

    energy: float = 600.0
    max_energy: float = 1200.0
    material: float = 30.0
    max_material: float = 100.0
    costs: ResourceCosts = field(default_factory=ResourceCosts)

    # Cumulative expenditure ledgers (strictly non-negative)
    energy_acquired: float = 0.0
    energy_motion: float = 0.0
    energy_neural: float = 0.0
    energy_sensory: float = 0.0
    energy_growth: float = 0.0
    energy_repair: float = 0.0
    energy_maintenance: float = 0.0

    material_acquired: float = 0.0
    material_growth: float = 0.0
    material_repair: float = 0.0

    # Separate computational ledger (never conflated with Joules/material)
    compute_neural_ops: int = 0
    compute_physics_evals: int = 0
    compute_imagination_ops: int = 0
    compute_imagination_train_ops: int = 0

    def acquire_energy(self, amount: float) -> float:
        if amount <= 0.0:
            return 0.0
        added = min(amount, self.max_energy - self.energy)
        self.energy += added
        self.energy_acquired += added
        return added

    def acquire_material(self, amount: float) -> float:
        if amount <= 0.0:
            return 0.0
        added = min(amount, self.max_material - self.material)
        self.material += added
        self.material_acquired += added
        return added

    def spend_motion_energy(self, mechanical_work: float, efficiency: float = 0.7) -> float:
        """Charge energy for actuator work. Returns scale factor [0, 1] if energy depleted."""
        if mechanical_work <= 0.0:
            return 1.0
        required = mechanical_work / max(0.05, efficiency)
        if self.energy <= 1e-9:
            return 0.0
        if required <= self.energy:
            self.energy -= required
            self.energy_motion += required
            return 1.0
        ratio = self.energy / required
        self.energy_motion += self.energy
        self.energy = 0.0
        return ratio

    def spend_neural(self, ops: int, spikes_or_msgs: int = 0) -> bool:
        self.compute_neural_ops += max(0, int(ops))
        cost = (
            max(0, ops) * self.costs.neural_op_energy
            + max(0, spikes_or_msgs) * self.costs.synapse_transmission_energy
        )
        if self.energy < cost:
            return False
        self.energy -= cost
        self.energy_neural += cost
        return True

    def spend_sensory(self, channel_samples: int, resolution_multiplier: float = 1.0) -> bool:
        cost = max(0, channel_samples) * resolution_multiplier * self.costs.sensor_sample_energy
        if self.energy < cost:
            return False
        self.energy -= cost
        self.energy_sensory += cost
        return True

    def spend_maintenance(self, component_count: int, dt: float) -> None:
        cost = max(0, component_count) * self.costs.maintenance_per_component * dt
        actual = min(self.energy, cost)
        self.energy -= actual
        self.energy_maintenance += actual

    def can_afford_growth(self, structural_units: float) -> bool:
        e_cost = structural_units * self.costs.growth_energy_per_unit
        m_cost = structural_units * self.costs.growth_material_per_unit
        return self.energy >= e_cost and self.material >= m_cost

    def spend_growth(self, structural_units: float) -> bool:
        if structural_units <= 0.0 or not self.can_afford_growth(structural_units):
            return False
        e_cost = structural_units * self.costs.growth_energy_per_unit
        m_cost = structural_units * self.costs.growth_material_per_unit
        self.energy -= e_cost
        self.material -= m_cost
        self.energy_growth += e_cost
        self.material_growth += m_cost
        return True

    def can_afford_repair(self, repair_units: float) -> bool:
        e_cost = repair_units * self.costs.repair_energy_per_unit
        m_cost = repair_units * self.costs.repair_material_per_unit
        return self.energy >= e_cost and self.material >= m_cost

    def spend_repair(self, repair_units: float) -> bool:
        if repair_units <= 0.0 or not self.can_afford_repair(repair_units):
            return False
        e_cost = repair_units * self.costs.repair_energy_per_unit
        m_cost = repair_units * self.costs.repair_material_per_unit
        self.energy -= e_cost
        self.material -= m_cost
        self.energy_repair += e_cost
        self.material_repair += m_cost
        return True

    def record_physics_eval(self, count: int = 1) -> None:
        self.compute_physics_evals += max(0, int(count))

    def record_imagination_op(self, eval_ops: int = 0, train_ops: int = 0) -> None:
        self.compute_imagination_ops += max(0, int(eval_ops))
        self.compute_imagination_train_ops += max(0, int(train_ops))

    @property
    def total_energy_spent(self) -> float:
        return (
            self.energy_motion
            + self.energy_neural
            + self.energy_sensory
            + self.energy_growth
            + self.energy_repair
            + self.energy_maintenance
        )

    def to_dict(self) -> Dict[str, float | int]:
        return {
            "energy": round(self.energy, 6),
            "max_energy": self.max_energy,
            "material": round(self.material, 6),
            "max_material": self.max_material,
            "energy_acquired": round(self.energy_acquired, 6),
            "energy_motion": round(self.energy_motion, 6),
            "energy_neural": round(self.energy_neural, 6),
            "energy_sensory": round(self.energy_sensory, 6),
            "energy_growth": round(self.energy_growth, 6),
            "energy_repair": round(self.energy_repair, 6),
            "energy_maintenance": round(self.energy_maintenance, 6),
            "total_energy_spent": round(self.total_energy_spent, 6),
            "material_growth": round(self.material_growth, 6),
            "material_repair": round(self.material_repair, 6),
            "compute_neural_ops": self.compute_neural_ops,
            "compute_physics_evals": self.compute_physics_evals,
            "compute_imagination_ops": self.compute_imagination_ops,
            "compute_imagination_train_ops": self.compute_imagination_train_ops,
        }
