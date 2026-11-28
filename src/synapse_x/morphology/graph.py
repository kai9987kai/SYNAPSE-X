"""Neurophysical body graph representation B = (V_B, E_B, P_B)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple
import math


class ComponentKind(str, Enum):
    CHASSIS = "chassis"
    LIMB = "limb"
    SEGMENTED_LIMB = "segmented_limb"
    WHEEL = "wheel"
    FLEXIBLE_APPENDAGE = "flexible_appendage"
    TENTACLE = "tentacle"
    GRIPPER = "gripper"
    FIN = "fin"
    PASSIVE_STABILISER = "passive_stabiliser"
    ARTIFICIAL_MUSCLE = "artificial_muscle"
    PROTECTIVE_STRUCTURE = "protective_structure"
    SENSORY_STALK = "sensory_stalk"
    DISTRIBUTED_ORGAN = "distributed_organ"
    ELASTIC_ENERGY_STORE = "elastic_energy_store"


class JointKind(str, Enum):
    ROTARY = "rotary"
    SPRING_DAMPER = "spring_damper"
    WHEEL_AXLE = "wheel_axle"
    FIXED = "fixed"
    LINEAR = "linear"


class ActuatorKind(str, Enum):
    NONE = "none"
    ROTARY_MOTOR = "rotary_motor"
    LINEAR_ACTUATOR = "linear_actuator"
    TORQUE_JOINT = "torque_joint"
    POSITION_JOINT = "position_joint"
    VELOCITY_JOINT = "velocity_joint"
    SPRING_DAMPER = "spring_damper"
    ANTAGONISTIC_MUSCLE = "antagonistic_muscle"
    ELASTIC_TENDON = "elastic_tendon"
    WHEEL_MOTOR = "wheel_motor"
    GRIPPER = "gripper"


class MorphologyFamily(str, Enum):
    QUADRUPED = "quadruped"
    BIPED = "biped"
    HEXAPOD = "hexapod"
    WHEELED = "wheeled"
    SERPENTINE = "serpentine"
    RADIAL = "radial"
    ASYMMETRIC = "asymmetric"
    CRAWLER = "crawler"
    MODULAR = "modular"
    SOFT_SPRING = "soft_spring"
    HYBRID_WHEEL_LEG = "hybrid_wheel_leg"


@dataclass
class MaterialSpec:
    name: str = "composite"
    density: float = 1.0
    elasticity: float = 0.25
    friction: float = 0.8
    structural_strength: float = 100.0


@dataclass
class BodyComponent:
    id: str
    kind: ComponentKind
    shape: str = "box"  # "box" | "circle" | "capsule"
    width: float = 0.6
    height: float = 0.25
    radius: float = 0.2
    local_x: float = 0.0
    local_y: float = 0.0
    angle: float = 0.0
    material: MaterialSpec = field(default_factory=MaterialSpec)
    health: float = 1.0  # [0, 1]
    detached: bool = False
    has_local_controller: bool = False
    sensory_receptors: List[str] = field(default_factory=list)
    resource_cost_rate: float = 0.001

    @property
    def mass(self) -> float:
        if self.shape == "circle":
            area = math.pi * (self.radius ** 2)
        else:
            area = max(0.01, self.width * self.height)
        return max(0.05, area * self.material.density * 10.0)


@dataclass
class JointSpec:
    id: str
    parent_id: str
    child_id: str
    kind: JointKind = JointKind.ROTARY
    actuator: ActuatorKind = ActuatorKind.TORQUE_JOINT
    anchor_parent: Tuple[float, float] = (0.0, 0.0)
    anchor_child: Tuple[float, float] = (0.0, 0.0)
    min_angle: float = -1.2
    max_angle: float = 1.2
    max_torque: float = 120.0
    max_velocity: float = 8.0
    stiffness: float = 40.0
    damping: float = 4.0
    efficiency: float = 0.75
    enabled: bool = True
    seized: bool = False
    wear: float = 0.0


@dataclass
class ValidationResult:
    valid: bool
    reasons: List[str] = field(default_factory=list)


@dataclass
class BodyGraph:
    """Graph B = (V_B, E_B, P_B) representing an agent's physical body."""

    family: MorphologyFamily = MorphologyFamily.QUADRUPED
    components: Dict[str, BodyComponent] = field(default_factory=dict)
    joints: Dict[str, JointSpec] = field(default_factory=dict)
    root_id: str = "chassis"

    def add_component(self, comp: BodyComponent) -> None:
        self.components[comp.id] = comp

    def add_joint(self, joint: JointSpec) -> None:
        self.joints[joint.id] = joint

    def total_mass(self) -> float:
        return sum(c.mass for c in self.components.values() if not c.detached)

    def active_joints(self) -> List[JointSpec]:
        return [
            j
            for j in self.joints.values()
            if j.enabled
            and not j.seized
            and j.actuator != ActuatorKind.NONE
            and not self.components[j.parent_id].detached
            and not self.components[j.child_id].detached
        ]

    def validate(self, max_components: int = 48, max_mass: float = 200.0) -> ValidationResult:
        reasons: List[str] = []
        if not self.components:
            reasons.append("empty_body")
            return ValidationResult(False, reasons)
        if len(self.components) > max_components:
            reasons.append(f"too_many_components:{len(self.components)}>{max_components}")
        if self.root_id not in self.components:
            reasons.append(f"missing_root:{self.root_id}")

        for cid, comp in self.components.items():
            if not (math.isfinite(comp.width) and math.isfinite(comp.height) and math.isfinite(comp.radius)):
                reasons.append(f"non_finite_geometry:{cid}")
            if comp.width <= 0.02 or comp.height <= 0.02 or comp.radius <= 0.02:
                reasons.append(f"degenerate_geometry:{cid}")
            if comp.width > 6.0 or comp.height > 6.0 or comp.radius > 3.0:
                reasons.append(f"oversized_component:{cid}")
            if comp.material.density <= 0.05 or comp.material.density > 20.0:
                reasons.append(f"invalid_density:{cid}")

        adj: Dict[str, Set[str]] = {cid: set() for cid in self.components}
        for jid, j in self.joints.items():
            if j.parent_id not in self.components or j.child_id not in self.components:
                reasons.append(f"dangling_joint:{jid}")
                continue
            if j.parent_id == j.child_id:
                reasons.append(f"self_joint:{jid}")
                continue
            if j.min_angle > j.max_angle:
                reasons.append(f"inverted_joint_limits:{jid}")
            if j.max_torque < 0 or j.stiffness < 0 or j.damping < 0:
                reasons.append(f"negative_joint_params:{jid}")
            adj[j.parent_id].add(j.child_id)
            adj[j.child_id].add(j.parent_id)

        # Connectivity check from root
        if self.root_id in self.components:
            visited: Set[str] = set()
            stack = [self.root_id]
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                stack.extend(adj.get(cur, set()) - visited)
            if len(visited) != len(self.components):
                unconnected = set(self.components.keys()) - visited
                reasons.append(f"disconnected_components:{sorted(unconnected)}")

        mass = self.total_mass()
        if mass > max_mass:
            reasons.append(f"excessive_mass:{mass:.2f}>{max_mass}")

        return ValidationResult(len(reasons) == 0, reasons)

    def to_dict(self) -> Dict:
        return {
            "family": self.family.value,
            "root_id": self.root_id,
            "components": {
                cid: {
                    "id": c.id,
                    "kind": c.kind.value,
                    "shape": c.shape,
                    "width": c.width,
                    "height": c.height,
                    "radius": c.radius,
                    "local_x": c.local_x,
                    "local_y": c.local_y,
                    "angle": c.angle,
                    "material": {
                        "name": c.material.name,
                        "density": c.material.density,
                        "elasticity": c.material.elasticity,
                        "friction": c.material.friction,
                        "structural_strength": c.material.structural_strength,
                    },
                    "health": c.health,
                    "detached": c.detached,
                    "has_local_controller": c.has_local_controller,
                    "sensory_receptors": list(c.sensory_receptors),
                }
                for cid, c in self.components.items()
            },
            "joints": {
                jid: {
                    "id": j.id,
                    "parent_id": j.parent_id,
                    "child_id": j.child_id,
                    "kind": j.kind.value,
                    "actuator": j.actuator.value,
                    "anchor_parent": list(j.anchor_parent),
                    "anchor_child": list(j.anchor_child),
                    "min_angle": j.min_angle,
                    "max_angle": j.max_angle,
                    "max_torque": j.max_torque,
                    "max_velocity": j.max_velocity,
                    "stiffness": j.stiffness,
                    "damping": j.damping,
                    "efficiency": j.efficiency,
                    "enabled": j.enabled,
                    "seized": j.seized,
                    "wear": j.wear,
                }
                for jid, j in self.joints.items()
            },
        }
