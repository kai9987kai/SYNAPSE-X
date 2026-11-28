"""Abstract physics backend interface for sim-to-sim and 2D/3D extensibility."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from synapse_x.morphology.graph import BodyGraph


@dataclass
class PhysicsConfig:
    gravity: Tuple[float, float] = (0.0, -9.81)
    dt: float = 1.0 / 60.0
    iterations: int = 12
    fluid_drag: float = 0.02
    terrain_friction: float = 0.9
    solver_name: str = "pymunk_chipmunk2d"


@dataclass
class RaycastHit:
    distance: float
    hit: bool
    point: Tuple[float, float] = (0.0, 0.0)
    normal: Tuple[float, float] = (0.0, 1.0)


@dataclass
class BodyStateSnapshot:
    time: float
    com_position: Tuple[float, float]
    com_velocity: Tuple[float, float]
    chassis_angle: float
    chassis_angular_velocity: float
    joint_angles: Dict[str, float] = field(default_factory=dict)
    joint_velocities: Dict[str, float] = field(default_factory=dict)
    joint_torques: Dict[str, float] = field(default_factory=dict)
    contact_forces: Dict[str, float] = field(default_factory=dict)
    component_positions: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)
    mechanical_power: float = 0.0
    elastic_energy: float = 0.0
    max_impulse: float = 0.0


class PhysicsBackend(ABC):
    """Abstract interface decoupling SYNAPSE-X agents from specific physics engines."""

    @abstractmethod
    def reset(self, seed: int = 0) -> None: ...

    @abstractmethod
    def spawn_body_graph(self, graph: BodyGraph, offset: Tuple[float, float] = (0.0, 0.0)) -> None: ...

    @abstractmethod
    def apply_actuator_commands(self, commands: Dict[str, float], energy_scale: float = 1.0) -> float:
        """Apply joint commands and return total mechanical work done in this step."""
        ...

    @abstractmethod
    def step(self, dt: Optional[float] = None) -> BodyStateSnapshot: ...

    @abstractmethod
    def raycast(self, origin: Tuple[float, float], angle: float, max_dist: float) -> RaycastHit: ...

    @abstractmethod
    def build_terrain(self, points: List[Tuple[float, float]], friction: float = 0.9) -> None: ...

    @abstractmethod
    def detach_component(self, component_id: str) -> bool: ...

    @abstractmethod
    def seize_joint(self, joint_id: str, seized: bool = True) -> bool: ...
