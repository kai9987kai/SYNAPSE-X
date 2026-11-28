"""Core types, hardware detection, multi-timescale scheduling, and scientific integrity."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple
import numpy as np


class ResourceProfile(str, Enum):
    MICRO = "micro"
    COMPACT = "compact"
    STANDARD = "standard"
    EXTENDED = "extended"
    HIGH_FIDELITY = "high_fidelity"


@dataclass(frozen=True)
class ProfileConfig:
    name: ResourceProfile
    max_neurons: int
    max_synapses: int
    max_body_components: int
    physics_hz: int
    central_hz: int
    default_population: int
    default_generations: int
    max_workers: int


PROFILE_CONFIGS: Dict[ResourceProfile, ProfileConfig] = {
    ResourceProfile.MICRO: ProfileConfig(
        name=ResourceProfile.MICRO,
        max_neurons=48,
        max_synapses=512,
        max_body_components=12,
        physics_hz=60,
        central_hz=15,
        default_population=8,
        default_generations=5,
        max_workers=2,
    ),
    ResourceProfile.COMPACT: ProfileConfig(
        name=ResourceProfile.COMPACT,
        max_neurons=128,
        max_synapses=2048,
        max_body_components=24,
        physics_hz=60,
        central_hz=20,
        default_population=16,
        default_generations=12,
        max_workers=4,
    ),
    ResourceProfile.STANDARD: ProfileConfig(
        name=ResourceProfile.STANDARD,
        max_neurons=256,
        max_synapses=8192,
        max_body_components=36,
        physics_hz=60,
        central_hz=30,
        default_population=32,
        default_generations=20,
        max_workers=max(1, (os.cpu_count() or 4) - 1),
    ),
    ResourceProfile.EXTENDED: ProfileConfig(
        name=ResourceProfile.EXTENDED,
        max_neurons=512,
        max_synapses=16384,
        max_body_components=48,
        physics_hz=90,
        central_hz=30,
        default_population=48,
        default_generations=40,
        max_workers=max(1, (os.cpu_count() or 4) - 1),
    ),
    ResourceProfile.HIGH_FIDELITY: ProfileConfig(
        name=ResourceProfile.HIGH_FIDELITY,
        max_neurons=1024,
        max_synapses=32768,
        max_body_components=64,
        physics_hz=120,
        central_hz=60,
        default_population=64,
        default_generations=50,
        max_workers=max(1, (os.cpu_count() or 4) - 1),
    ),
}


@dataclass(frozen=True)
class HardwareCapabilities:
    os_name: str
    arch: str
    cpu_count: int
    python_version: str
    torch_available: bool
    cuda_available: bool
    recommended_profile: ResourceProfile


def detect_hardware() -> HardwareCapabilities:
    """Detect local CPU/accelerator capabilities without assuming GPU availability."""
    cpu_count = os.cpu_count() or 2
    torch_avail = False
    cuda_avail = False
    try:
        import torch  # type: ignore

        torch_avail = True
        cuda_avail = bool(torch.cuda.is_available())
    except Exception:
        pass

    if cpu_count <= 4:
        rec = ResourceProfile.COMPACT
    elif cpu_count <= 8:
        rec = ResourceProfile.STANDARD
    else:
        rec = ResourceProfile.STANDARD

    return HardwareCapabilities(
        os_name=platform.system(),
        arch=platform.machine(),
        cpu_count=cpu_count,
        python_version=platform.python_version(),
        torch_available=torch_avail,
        cuda_available=cuda_avail,
        recommended_profile=rec,
    )


@dataclass
class TimescaleConfig:
    """Configurable multi-timescale update frequencies (steps relative to physics)."""

    physics_dt: float = 1.0 / 60.0
    local_reflex_interval: int = 1
    sensory_interval: int = 1
    central_interval: int = 2
    learning_interval: int = 10
    consolidation_interval: int = 60
    structural_plasticity_interval: int = 120
    growth_interval: int = 300
    adaptive_scheduling: bool = False
    uncertainty_threshold: float = 0.25


class TimescaleScheduler:
    """Tracks simulation ticks and determines which subsystems step on each tick."""

    def __init__(self, config: Optional[TimescaleConfig] = None) -> None:
        self.config = config or TimescaleConfig()
        self.step_count: int = 0
        self.central_steps: int = 0
        self.local_steps: int = 0

    def tick(self, instability_score: float = 0.0) -> Dict[str, bool]:
        self.step_count += 1
        c = self.config
        central_iv = c.central_interval
        if c.adaptive_scheduling and instability_score > c.uncertainty_threshold:
            central_iv = 1  # Allocate more central compute during unstable regimes

        do_local = (self.step_count % max(1, c.local_reflex_interval)) == 0
        do_sensory = (self.step_count % max(1, c.sensory_interval)) == 0
        do_central = (self.step_count % max(1, central_iv)) == 0
        do_learn = (self.step_count % max(1, c.learning_interval)) == 0
        do_consolidate = (self.step_count % max(1, c.consolidation_interval)) == 0
        do_struct = (self.step_count % max(1, c.structural_plasticity_interval)) == 0
        do_growth = (self.step_count % max(1, c.growth_interval)) == 0

        if do_local:
            self.local_steps += 1
        if do_central:
            self.central_steps += 1

        return {
            "physics": True,
            "local_reflex": do_local,
            "sensory": do_sensory,
            "central": do_central,
            "learning": do_learn,
            "consolidation": do_consolidate,
            "structural_plasticity": do_struct,
            "growth": do_growth,
        }


class IntegrityViolation(RuntimeError):
    """Raised when a physics, resource, or anti-shortcut invariant is violated."""


def check_finite_array(arr: np.ndarray, name: str = "array", max_abs: float = 1e6) -> np.ndarray:
    """Ensure array has no NaN/Inf and stays within numerical stability bounds."""
    if not np.all(np.isfinite(arr)):
        raise IntegrityViolation(f"Non-finite values detected in {name}")
    if np.any(np.abs(arr) > max_abs):
        raise IntegrityViolation(f"Magnitude overflow (> {max_abs}) detected in {name}")
    return arr


@dataclass
class AntiShortcutAuditor:
    """Detects physics exploits, teleportation, unbounded forces, and resource cheats."""

    max_step_displacement: float = 2.5
    max_velocity: float = 60.0
    max_joint_force: float = 5000.0
    violations: List[str] = field(default_factory=list)
    _prev_pos: Optional[Tuple[float, float]] = None

    def reset(self) -> None:
        self.violations.clear()
        self._prev_pos = None

    def audit_step(
        self,
        com_pos: Tuple[float, float],
        com_vel: Tuple[float, float],
        max_impulse: float = 0.0,
    ) -> bool:
        """Return True if step is physically valid, False if an exploit/instability occurred."""
        x, y = com_pos
        vx, vy = com_vel
        if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(vx) and np.isfinite(vy)):
            self.violations.append("non_finite_kinematics")
            return False
        speed = float(np.hypot(vx, vy))
        if speed > self.max_velocity:
            self.violations.append(f"excessive_velocity:{speed:.2f}")
            return False
        if self._prev_pos is not None:
            disp = float(np.hypot(x - self._prev_pos[0], y - self._prev_pos[1]))
            if disp > self.max_step_displacement:
                self.violations.append(f"teleportation_or_tunneling:{disp:.2f}")
                return False
        if abs(max_impulse) > self.max_joint_force:
            self.violations.append(f"unbounded_joint_force:{max_impulse:.2f}")
            return False
        self._prev_pos = (x, y)
        return True
