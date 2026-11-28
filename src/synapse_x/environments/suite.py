"""Diverse 2D physics environments for training and held-out evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple
import math
import numpy as np

from synapse_x.physics.base import PhysicsConfig
from synapse_x.physics.pymunk_backend import PymunkBackend


class EnvironmentKind(str, Enum):
    FLAT = "flat"
    UNEVEN = "uneven"
    SLOPED = "sloped"
    STEPPED = "stepped"
    LOW_FRICTION = "low_friction"
    OBSTACLE_COURSE = "obstacle_course"
    RESOURCE_FORAGING = "resource_foraging"
    HELDOUT_ROUGH = "heldout_rough"
    HIGH_GRAVITY = "high_gravity"
    DAMAGE_ARENA = "damage_arena"


@dataclass
class ResourceNode:
    id: str
    x: float
    y: float
    energy_amount: float = 40.0
    material_amount: float = 5.0
    collected: bool = False


@dataclass
class EnvironmentConfig:
    kind: EnvironmentKind = EnvironmentKind.FLAT
    seed: int = 42
    length: float = 80.0
    friction: float = 0.9
    gravity_y: float = -9.81
    fluid_drag: float = 0.02
    stochasticity: float = 0.0
    heldout: bool = False


@dataclass
class EnvironmentInstance:
    config: EnvironmentConfig
    backend: PymunkBackend
    terrain_points: List[Tuple[float, float]] = field(default_factory=list)
    obstacles: List[Tuple[float, float, float, float]] = field(default_factory=list)
    resource_nodes: List[ResourceNode] = field(default_factory=list)
    chem_source: Tuple[float, float] = (30.0, 1.0)

    def collect_nearby_resources(self, pos: Tuple[float, float], radius: float = 1.2) -> Tuple[float, float]:
        e_gain, m_gain = 0.0, 0.0
        for node in self.resource_nodes:
            if not node.collected:
                if math.hypot(pos[0] - node.x, pos[1] - node.y) <= radius:
                    node.collected = True
                    e_gain += node.energy_amount
                    m_gain += node.material_amount
        return e_gain, m_gain

    def chemical_concentration(self, pos: Tuple[float, float]) -> float:
        d = math.hypot(pos[0] - self.chem_source[0], pos[1] - self.chem_source[1])
        return float(math.exp(-0.08 * d))


def create_environment(config: Optional[EnvironmentConfig] = None) -> EnvironmentInstance:
    cfg = config or EnvironmentConfig()
    rng = np.random.default_rng(cfg.seed)

    grav_y = -14.5 if cfg.kind == EnvironmentKind.HIGH_GRAVITY else cfg.gravity_y
    friction = 0.18 if cfg.kind == EnvironmentKind.LOW_FRICTION else cfg.friction

    phys_cfg = PhysicsConfig(
        gravity=(0.0, grav_y),
        dt=1.0 / 60.0,
        fluid_drag=cfg.fluid_drag,
        terrain_friction=friction,
    )
    backend = PymunkBackend(phys_cfg)
    backend.reset(cfg.seed)

    pts: List[Tuple[float, float]] = [(-10.0, 4.0), (-5.0, 0.0)]
    obstacles: List[Tuple[float, float, float, float]] = []
    resources: List[ResourceNode] = []

    x = -5.0
    y = 0.0
    step_dx = 1.5
    while x < cfg.length:
        x_next = x + step_dx
        if cfg.kind == EnvironmentKind.FLAT or cfg.kind == EnvironmentKind.LOW_FRICTION or cfg.kind == EnvironmentKind.HIGH_GRAVITY:
            y_next = 0.0
        elif cfg.kind == EnvironmentKind.UNEVEN:
            y_next = float(0.18 * math.sin(x * 0.7) + rng.normal(0.0, 0.08))
        elif cfg.kind == EnvironmentKind.SLOPED:
            y_next = max(0.0, (x_next - 3.0) * 0.08) if x_next > 3.0 else 0.0
        elif cfg.kind == EnvironmentKind.STEPPED:
            y_next = 0.22 * int(max(0, (x_next - 4.0) // 6.0))
        elif cfg.kind == EnvironmentKind.HELDOUT_ROUGH:
            y_next = float(0.28 * math.sin(x * 1.1) + 0.14 * math.cos(x * 2.3) + rng.normal(0.0, 0.1))
        else:
            y_next = float(0.08 * math.sin(x * 0.5))
        pts.append((x_next, y_next))
        x = x_next
        y = y_next
    pts.append((cfg.length + 5.0, y + 4.0))

    backend.build_terrain(pts, friction=friction)

    if cfg.kind == EnvironmentKind.OBSTACLE_COURSE:
        for ox in (6.0, 13.0, 21.0, 29.0, 38.0):
            oh = float(rng.uniform(0.22, 0.45))
            backend.add_obstacle_box(ox, oh * 0.5, 0.5, oh, friction=friction)
            obstacles.append((ox, oh * 0.5, 0.5, oh))

    if cfg.kind in (EnvironmentKind.RESOURCE_FORAGING, EnvironmentKind.DAMAGE_ARENA, EnvironmentKind.UNEVEN):
        for i, rx in enumerate(range(5, int(cfg.length), 7)):
            resources.append(ResourceNode(id=f"res_{i}", x=float(rx), y=0.7))

    return EnvironmentInstance(
        config=cfg,
        backend=backend,
        terrain_points=pts,
        obstacles=obstacles,
        resource_nodes=resources,
    )
