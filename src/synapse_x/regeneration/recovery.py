"""Controlled physical/neurological damage and resource-gated recovery strategies."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional
import numpy as np

from synapse_x.distributed.controllers import HierarchicalController
from synapse_x.morphology.graph import BodyGraph
from synapse_x.physics.base import PhysicsBackend
from synapse_x.resources.economy import ResourceLedger
from synapse_x.sensory.organs import SensoryOrganKind, SensorySuite


class DamageKind(str, Enum):
    LIMB_LOSS = "limb_loss"
    JOINT_SEIZURE = "joint_seizure"
    ACTUATOR_DEGRADATION = "actuator_degradation"
    SENSOR_FAILURE = "sensor_failure"
    NEURAL_LESION = "neural_lesion"


class RecoveryStrategy(str, Enum):
    BEHAVIOURAL_COMPENSATION = "behavioural_compensation"
    NEURAL_COMPENSATION = "neural_compensation"
    NEUROGENESIS = "neurogenesis"
    PHYSICAL_REGENERATION = "physical_regeneration"
    MORPHOLOGICAL_COMPENSATION = "morphological_compensation"
    COMBINED_NEUROPHYSICAL = "combined_neurophysical"


@dataclass
class DamageReport:
    kind: DamageKind
    target_id: str
    severity: float
    recovered: bool = False
    strategy_used: Optional[RecoveryStrategy] = None
    notes: List[str] = field(default_factory=list)


def apply_damage(
    kind: DamageKind,
    body: BodyGraph,
    backend: Optional[PhysicsBackend] = None,
    controller: Optional[HierarchicalController] = None,
    sensory: Optional[SensorySuite] = None,
    target_id: Optional[str] = None,
    severity: float = 0.5,
) -> DamageReport:
    if kind == DamageKind.LIMB_LOSS:
        candidates = [cid for cid in sorted(body.components.keys()) if cid != body.root_id and not body.components[cid].detached]
        tgt = target_id if (target_id in body.components) else (candidates[-1] if candidates else body.root_id)
        if tgt != body.root_id:
            body.components[tgt].detached = True
            body.components[tgt].health = 0.0
            if backend is not None:
                backend.detach_component(tgt)
        return DamageReport(kind=kind, target_id=tgt, severity=1.0)

    if kind == DamageKind.JOINT_SEIZURE:
        jids = [jid for jid, j in sorted(body.joints.items()) if j.enabled and not j.seized]
        tgt = target_id if (target_id in body.joints) else (jids[0] if jids else "none")
        if tgt in body.joints:
            body.joints[tgt].seized = True
            if backend is not None:
                backend.seize_joint(tgt, True)
        return DamageReport(kind=kind, target_id=tgt, severity=1.0)

    if kind == DamageKind.ACTUATOR_DEGRADATION:
        jids = sorted(body.joints.keys())
        tgt = target_id if (target_id in body.joints) else (jids[0] if jids else "none")
        if tgt in body.joints:
            body.joints[tgt].max_torque *= max(0.1, 1.0 - severity)
            body.joints[tgt].wear += severity
        return DamageReport(kind=kind, target_id=tgt, severity=severity)

    if kind == DamageKind.SENSOR_FAILURE:
        if sensory is not None:
            sensory.disable_organ(SensoryOrganKind.X_EYE, True)
        return DamageReport(kind=kind, target_id="X-EYE", severity=1.0)

    if kind == DamageKind.NEURAL_LESION:
        removed = 0
        if controller is not None:
            removed = controller.central.lesion_neurons(severity)
        return DamageReport(kind=kind, target_id=f"central_neurons:{removed}", severity=severity)

    return DamageReport(kind=kind, target_id="none", severity=0.0)


def execute_recovery(
    strategy: RecoveryStrategy,
    body: BodyGraph,
    controller: Optional[HierarchicalController],
    sensory: Optional[SensorySuite],
    ledger: ResourceLedger,
    rng: np.random.Generator,
) -> Dict[str, int | bool]:
    """Execute a resource-gated recovery strategy."""
    actions = {"neurogenesis_added": 0, "components_repaired": 0, "joints_unseized": 0, "neural_reorganised": False}

    if strategy in (RecoveryStrategy.NEURAL_COMPENSATION, RecoveryStrategy.COMBINED_NEUROPHYSICAL):
        if controller is not None:
            # Boost plasticity / re-weight output projections toward remaining active joints
            controller.central.W_out += rng.normal(0, 0.08, size=controller.central.W_out.shape).astype(np.float32)
            actions["neural_reorganised"] = True

    if strategy in (RecoveryStrategy.NEUROGENESIS, RecoveryStrategy.COMBINED_NEUROPHYSICAL):
        if controller is not None:
            actions["neurogenesis_added"] = controller.central.neurogenesis(count=4, ledger=ledger)

    if strategy in (RecoveryStrategy.PHYSICAL_REGENERATION, RecoveryStrategy.COMBINED_NEUROPHYSICAL):
        for cid, comp in body.components.items():
            if comp.detached or comp.health < 0.99:
                if ledger.spend_repair(1.5):
                    comp.detached = False
                    comp.health = 1.0
                    actions["components_repaired"] += 1
        for jid, j in body.joints.items():
            if j.seized or not j.enabled:
                if ledger.spend_repair(0.8):
                    j.seized = False
                    j.enabled = True
                    actions["joints_unseized"] += 1
        if sensory is not None and SensoryOrganKind.X_EYE in sensory.disabled_organs:
            if ledger.spend_repair(0.6):
                sensory.disable_organ(SensoryOrganKind.X_EYE, False)

    if strategy == RecoveryStrategy.MORPHOLOGICAL_COMPENSATION:
        # Strengthen remaining intact actuators/joints instead of rebuilding lost part
        for j in body.joints.values():
            if j.enabled and not j.seized and ledger.spend_growth(0.4):
                j.max_torque = min(260.0, j.max_torque * 1.15)
                actions["components_repaired"] += 1

    return actions
