"""Developmental genome G with direct, L-system, and CPPN-inspired encodings."""

from __future__ import annotations

import copy
import math
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple
import numpy as np

from synapse_x.morphology.graph import (
    ActuatorKind,
    BodyComponent,
    BodyGraph,
    ComponentKind,
    JointKind,
    JointSpec,
    MaterialSpec,
    MorphologyFamily,
)


class EncodingType(str, Enum):
    DIRECT = "direct"
    L_SYSTEM = "l_system"
    CPPN = "cppn"
    HIERARCHICAL = "hierarchical"


@dataclass
class MorphologyGenes:
    family: MorphologyFamily = MorphologyFamily.QUADRUPED
    chassis_width: float = 1.6
    chassis_height: float = 0.45
    num_appendages: int = 4
    segments_per_appendage: int = 2
    segment_length: float = 0.55
    segment_thickness: float = 0.16
    symmetry: bool = True
    elasticity: float = 0.25
    friction: float = 0.9
    density: float = 1.0
    joint_stiffness: float = 45.0
    joint_damping: float = 4.5
    max_torque: float = 140.0
    actuator_kind: ActuatorKind = ActuatorKind.TORQUE_JOINT
    has_passive_stabiliser: bool = False
    stabiliser_length: float = 0.5
    wheel_radius: float = 0.28


@dataclass
class SensoryGenes:
    use_vision: bool = True
    vision_rays: int = 5
    vision_fov_deg: float = 90.0
    vision_range: float = 8.0
    use_tactile: bool = True
    use_proprioception: bool = True
    use_vestibular: bool = True
    use_interoception: bool = True
    use_chemo: bool = False
    use_echo: bool = False
    sampling_rate_hz: float = 30.0
    noise_tolerance: float = 0.05
    sensor_latency_steps: int = 0


@dataclass
class NeuralGenes:
    central_neurons: int = 24
    local_neurons_per_limb: int = 6
    connectivity_density: float = 0.28
    neuron_model: str = "rate_adaptive"  # rate_adaptive | lif | izhikevich | dual_soma | neuromorphic
    plasticity_rule: str = "three_factor"  # none | hebbian | stdp | three_factor | homeostatic
    conduction_delay_max: int = 2
    time_constant: float = 0.15
    distributed_control: bool = True


@dataclass
class DevelopmentalGenes:
    growth_rate: float = 0.1
    structural_mutation_rate: float = 0.15
    repair_priority: str = "balanced"  # neural_first | physical_first | balanced
    neurogenesis_budget: int = 8
    pruning_threshold: float = 0.02
    allow_lifelong_growth: bool = True
    max_growth_events: int = 4


@dataclass
class RegulatoryGenes:
    energy_conservation_bias: float = 0.2
    exploration_rate: float = 0.15
    learning_rate: float = 0.03
    homeostatic_target_activity: float = 0.35
    risk_tolerance: float = 0.4


@dataclass
class DevelopmentalGenome:
    genome_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    parent_ids: List[str] = field(default_factory=list)
    generation: int = 0
    encoding: EncodingType = EncodingType.HIERARCHICAL
    morphology: MorphologyGenes = field(default_factory=MorphologyGenes)
    sensory: SensoryGenes = field(default_factory=SensoryGenes)
    neural: NeuralGenes = field(default_factory=NeuralGenes)
    developmental: DevelopmentalGenes = field(default_factory=DevelopmentalGenes)
    regulatory: RegulatoryGenes = field(default_factory=RegulatoryGenes)
    cppn_weights: List[float] = field(default_factory=lambda: [0.5, -0.3, 0.2, 0.4, 0.1, -0.2])

    def _cppn_modulate(self, idx: int, base: float, scale: float = 0.25) -> float:
        w = self.cppn_weights[idx % len(self.cppn_weights)]
        val = math.tanh(w) * scale
        return max(0.08, base * (1.0 + val))

    def decode_body(self) -> BodyGraph:
        """Deterministically decode genome into a validated BodyGraph."""
        m = self.morphology
        bg = BodyGraph(family=m.family, root_id="chassis")

        cw = float(np.clip(m.chassis_width, 0.4, 3.2))
        ch = float(np.clip(m.chassis_height, 0.18, 1.2))
        mat = MaterialSpec(
            name="morph_composite",
            density=float(np.clip(m.density, 0.3, 4.0)),
            elasticity=float(np.clip(m.elasticity, 0.0, 0.95)),
            friction=float(np.clip(m.friction, 0.1, 2.5)),
            structural_strength=100.0,
        )

        chassis = BodyComponent(
            id="chassis",
            kind=ComponentKind.CHASSIS,
            shape="box",
            width=cw,
            height=ch,
            local_x=0.0,
            local_y=1.2,
            material=mat,
            has_local_controller=False,
            sensory_receptors=["vestibular", "intero", "vision"] if self.sensory.use_vision else ["vestibular", "intero"],
        )
        bg.add_component(chassis)

        n_app = int(np.clip(m.num_appendages, 1, 8))
        n_seg = int(np.clip(m.segments_per_appendage, 1, 4))

        if m.family == MorphologyFamily.WHEELED:
            n_app = max(2, min(4, n_app))
            for i in range(n_app):
                frac = -0.5 + (i / max(1, n_app - 1))
                wx = frac * (cw * 0.8)
                wy = chassis.local_y - ch * 0.55
                wid = f"wheel_{i}"
                wr = float(np.clip(m.wheel_radius, 0.12, 0.6))
                bg.add_component(
                    BodyComponent(
                        id=wid,
                        kind=ComponentKind.WHEEL,
                        shape="circle",
                        width=wr * 2,
                        height=wr * 2,
                        radius=wr,
                        local_x=wx,
                        local_y=wy,
                        material=MaterialSpec(name="rubber", density=mat.density, elasticity=0.3, friction=1.4),
                        has_local_controller=self.neural.distributed_control,
                        sensory_receptors=["tactile", "proprio"],
                    )
                )
                bg.add_joint(
                    JointSpec(
                        id=f"axle_{i}",
                        parent_id="chassis",
                        child_id=wid,
                        kind=JointKind.WHEEL_AXLE,
                        actuator=ActuatorKind.WHEEL_MOTOR,
                        anchor_parent=(wx, -ch * 0.45),
                        anchor_child=(0.0, 0.0),
                        min_angle=-math.pi * 100,
                        max_angle=math.pi * 100,
                        max_torque=m.max_torque,
                        stiffness=m.joint_stiffness,
                        damping=m.joint_damping,
                    )
                )
        elif m.family == MorphologyFamily.SERPENTINE:
            prev_id = "chassis"
            seg_len = float(np.clip(m.segment_length, 0.25, 0.9))
            seg_h = float(np.clip(m.segment_thickness, 0.12, 0.35))
            for i in range(max(2, n_app)):
                sid = f"seg_{i}"
                sx = chassis.local_x - (cw * 0.5) - (i + 0.5) * seg_len
                bg.add_component(
                    BodyComponent(
                        id=sid,
                        kind=ComponentKind.SEGMENTED_LIMB,
                        shape="box",
                        width=seg_len,
                        height=seg_h,
                        local_x=sx,
                        local_y=chassis.local_y,
                        material=mat,
                        has_local_controller=self.neural.distributed_control,
                        sensory_receptors=["tactile", "proprio"],
                    )
                )
                bg.add_joint(
                    JointSpec(
                        id=f"spine_j_{i}",
                        parent_id=prev_id,
                        child_id=sid,
                        kind=JointKind.ROTARY,
                        actuator=m.actuator_kind,
                        anchor_parent=(-cw * 0.48 if prev_id == "chassis" else -seg_len * 0.48, 0.0),
                        anchor_child=(seg_len * 0.48, 0.0),
                        min_angle=-0.9,
                        max_angle=0.9,
                        max_torque=m.max_torque,
                        stiffness=m.joint_stiffness,
                        damping=m.joint_damping,
                    )
                )
                prev_id = sid
        else:
            # Legged / Hybrid / Soft-spring / Radial morphologies
            for i in range(n_app):
                frac = 0.0 if n_app == 1 else (-0.5 + i / (n_app - 1))
                attach_x = frac * (cw * 0.8)
                prev_id = "chassis"
                prev_anchor = (attach_x, -ch * 0.45)
                cur_x = chassis.local_x + attach_x
                cur_y = chassis.local_y - ch * 0.45

                is_wheel_hybrid = m.family == MorphologyFamily.HYBRID_WHEEL_LEG and (i % 2 == 1)
                if is_wheel_hybrid:
                    wid = f"wheel_{i}"
                    wr = float(np.clip(m.wheel_radius, 0.12, 0.5))
                    bg.add_component(
                        BodyComponent(
                            id=wid,
                            kind=ComponentKind.WHEEL,
                            shape="circle",
                            width=wr * 2,
                            height=wr * 2,
                            radius=wr,
                            local_x=cur_x,
                            local_y=cur_y - wr * 0.8,
                            material=MaterialSpec(name="rubber", density=mat.density, elasticity=0.3, friction=1.3),
                            has_local_controller=self.neural.distributed_control,
                            sensory_receptors=["tactile", "proprio"],
                        )
                    )
                    bg.add_joint(
                        JointSpec(
                            id=f"axle_{i}",
                            parent_id="chassis",
                            child_id=wid,
                            kind=JointKind.WHEEL_AXLE,
                            actuator=ActuatorKind.WHEEL_MOTOR,
                            anchor_parent=prev_anchor,
                            anchor_child=(0.0, 0.0),
                            min_angle=-math.pi * 100,
                            max_angle=math.pi * 100,
                            max_torque=m.max_torque,
                            stiffness=m.joint_stiffness,
                            damping=m.joint_damping,
                        )
                    )
                    continue

                for s in range(n_seg):
                    base_len = float(np.clip(m.segment_length, 0.2, 1.1))
                    seg_len = self._cppn_modulate(i + s, base_len) if self.encoding == EncodingType.CPPN else base_len
                    seg_w = float(np.clip(m.segment_thickness, 0.08, 0.35))
                    cid = f"limb_{i}_seg_{s}"
                    cur_y -= seg_len * 0.5
                    kind = (
                        ComponentKind.ELASTIC_ENERGY_STORE
                        if (m.family == MorphologyFamily.SOFT_SPRING and s == n_seg - 1)
                        else ComponentKind.LIMB
                    )
                    bg.add_component(
                        BodyComponent(
                            id=cid,
                            kind=kind,
                            shape="box",
                            width=seg_w,
                            height=seg_len,
                            local_x=cur_x,
                            local_y=cur_y,
                            material=mat,
                            has_local_controller=(s == 0 and self.neural.distributed_control),
                            sensory_receptors=["tactile", "proprio"] if s == n_seg - 1 else ["proprio"],
                        )
                    )
                    j_kind = JointKind.SPRING_DAMPER if m.family == MorphologyFamily.SOFT_SPRING else JointKind.ROTARY
                    bg.add_joint(
                        JointSpec(
                            id=f"joint_{i}_{s}",
                            parent_id=prev_id,
                            child_id=cid,
                            kind=j_kind,
                            actuator=m.actuator_kind,
                            anchor_parent=prev_anchor,
                            anchor_child=(0.0, seg_len * 0.45),
                            min_angle=-1.15,
                            max_angle=1.15,
                            max_torque=m.max_torque,
                            stiffness=m.joint_stiffness,
                            damping=m.joint_damping,
                        )
                    )
                    prev_id = cid
                    prev_anchor = (0.0, -seg_len * 0.45)
                    cur_y -= seg_len * 0.5

        if m.has_passive_stabiliser:
            stab_len = float(np.clip(m.stabiliser_length, 0.2, 1.2))
            bg.add_component(
                BodyComponent(
                    id="passive_tail",
                    kind=ComponentKind.PASSIVE_STABILISER,
                    shape="box",
                    width=stab_len,
                    height=0.10,
                    local_x=chassis.local_x - cw * 0.5 - stab_len * 0.5,
                    local_y=chassis.local_y,
                    material=MaterialSpec(name="elastic_tail", density=0.6, elasticity=0.6, friction=0.4),
                    has_local_controller=False,
                    sensory_receptors=["proprio"],
                )
            )
            bg.add_joint(
                JointSpec(
                    id="tail_spring",
                    parent_id="chassis",
                    child_id="passive_tail",
                    kind=JointKind.SPRING_DAMPER,
                    actuator=ActuatorKind.NONE,  # Purely passive!
                    anchor_parent=(-cw * 0.48, 0.0),
                    anchor_child=(stab_len * 0.48, 0.0),
                    min_angle=-0.6,
                    max_angle=0.6,
                    max_torque=0.0,
                    stiffness=25.0,
                    damping=2.5,
                )
            )

        return bg

    def mutate(self, rng: np.random.Generator, rate: Optional[float] = None) -> "DevelopmentalGenome":
        child = copy.deepcopy(self)
        child.parent_ids = [self.genome_id]
        child.genome_id = str(uuid.uuid4())[:12]
        child.generation = self.generation + 1
        r = rate if rate is not None else self.developmental.structural_mutation_rate

        m = child.morphology
        if rng.random() < r:
            m.chassis_width = float(np.clip(m.chassis_width + rng.normal(0, 0.15), 0.5, 2.8))
        if rng.random() < r:
            m.segment_length = float(np.clip(m.segment_length + rng.normal(0, 0.08), 0.25, 0.95))
        if rng.random() < r:
            m.joint_stiffness = float(np.clip(m.joint_stiffness * float(np.exp(rng.normal(0, 0.2))), 5.0, 200.0))
        if rng.random() < r:
            m.joint_damping = float(np.clip(m.joint_damping * float(np.exp(rng.normal(0, 0.2))), 0.5, 30.0))
        if rng.random() < r:
            m.elasticity = float(np.clip(m.elasticity + rng.normal(0, 0.08), 0.05, 0.9))
        if rng.random() < r * 0.5:
            m.has_passive_stabiliser = not m.has_passive_stabiliser
        if rng.random() < r:
            child.sensory.vision_rays = int(np.clip(child.sensory.vision_rays + int(rng.choice([-1, 0, 1])), 3, 11))
            child.sensory.vision_fov_deg = float(np.clip(child.sensory.vision_fov_deg + rng.normal(0, 10.0), 30.0, 160.0))
        if rng.random() < r:
            child.cppn_weights = [float(w + rng.normal(0, 0.15)) for w in child.cppn_weights]
        return child

    @classmethod
    def crossover(cls, a: "DevelopmentalGenome", b: "DevelopmentalGenome", rng: np.random.Generator) -> "DevelopmentalGenome":
        child = copy.deepcopy(a)
        child.parent_ids = [a.genome_id, b.genome_id]
        child.genome_id = str(uuid.uuid4())[:12]
        child.generation = max(a.generation, b.generation) + 1
        if rng.random() < 0.5:
            child.morphology.segment_length = b.morphology.segment_length
            child.morphology.joint_stiffness = b.morphology.joint_stiffness
        if rng.random() < 0.5:
            child.sensory = copy.deepcopy(b.sensory)
        if rng.random() < 0.5:
            child.regulatory = copy.deepcopy(b.regulatory)
        return child

    def to_dict(self) -> Dict:
        return {
            "genome_id": self.genome_id,
            "parent_ids": list(self.parent_ids),
            "generation": self.generation,
            "encoding": self.encoding.value,
            "morphology": {
                "family": self.morphology.family.value,
                "chassis_width": self.morphology.chassis_width,
                "chassis_height": self.morphology.chassis_height,
                "num_appendages": self.morphology.num_appendages,
                "segments_per_appendage": self.morphology.segments_per_appendage,
                "segment_length": self.morphology.segment_length,
                "segment_thickness": self.morphology.segment_thickness,
                "elasticity": self.morphology.elasticity,
                "friction": self.morphology.friction,
                "density": self.morphology.density,
                "joint_stiffness": self.morphology.joint_stiffness,
                "joint_damping": self.morphology.joint_damping,
                "max_torque": self.morphology.max_torque,
                "actuator_kind": self.morphology.actuator_kind.value,
                "has_passive_stabiliser": self.morphology.has_passive_stabiliser,
            },
            "sensory": vars(self.sensory),
            "neural": vars(self.neural),
            "developmental": vars(self.developmental),
            "regulatory": vars(self.regulatory),
        }


def build_preset_genome(family: str = "quadruped", distributed: bool = True) -> DevelopmentalGenome:
    fam = MorphologyFamily(family)
    if fam == MorphologyFamily.BIPED:
        m = MorphologyGenes(family=fam, chassis_width=0.9, num_appendages=2, segments_per_appendage=2, segment_length=0.6)
    elif fam == MorphologyFamily.HEXAPOD:
        m = MorphologyGenes(family=fam, chassis_width=2.1, num_appendages=6, segments_per_appendage=2, segment_length=0.45)
    elif fam == MorphologyFamily.WHEELED:
        m = MorphologyGenes(family=fam, chassis_width=1.5, num_appendages=2, segments_per_appendage=1, actuator_kind=ActuatorKind.WHEEL_MOTOR)
    elif fam == MorphologyFamily.SERPENTINE:
        m = MorphologyGenes(family=fam, chassis_width=0.6, num_appendages=5, segments_per_appendage=1, segment_length=0.45)
    elif fam == MorphologyFamily.SOFT_SPRING:
        m = MorphologyGenes(family=fam, chassis_width=1.5, num_appendages=4, segments_per_appendage=2, elasticity=0.7, joint_stiffness=25.0)
    elif fam == MorphologyFamily.HYBRID_WHEEL_LEG:
        m = MorphologyGenes(family=fam, chassis_width=1.7, num_appendages=4, segments_per_appendage=2, segment_length=0.5)
    else:
        m = MorphologyGenes(family=fam, chassis_width=1.6, num_appendages=4, segments_per_appendage=2, segment_length=0.55)
    return DevelopmentalGenome(
        morphology=m,
        neural=NeuralGenes(distributed_control=distributed),
    )
