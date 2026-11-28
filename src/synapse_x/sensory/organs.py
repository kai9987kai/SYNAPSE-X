"""Synthetic sensory organ foundry with explicit resource costs, noise, and latency."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Dict, List, Optional
import math
import numpy as np

from synapse_x.environments.suite import EnvironmentInstance
from synapse_x.genomes.genome import SensoryGenes
from synapse_x.morphology.graph import BodyGraph
from synapse_x.physics.base import BodyStateSnapshot
from synapse_x.resources.economy import ResourceLedger


class SensoryOrganKind(str, Enum):
    X_EYE = "X-EYE"
    X_SKIN = "X-SKIN"
    X_VESTIBULAR = "X-VESTIBULAR"
    X_PROPRIO = "X-PROPRIO"
    X_FLOW = "X-FLOW"
    X_CHEMO = "X-CHEMO"
    X_ECHO = "X-ECHO"
    X_FUSION = "X-FUSION"
    X_INTERO = "X-INTERO"
    X_PREDICT = "X-PREDICT"


@dataclass(frozen=True)
class SensoryOrganSpec:
    kind: SensoryOrganKind
    base_channels: int
    energy_multiplier: float
    noise_floor: float
    description: str


ORGAN_FOUNDRY_SPECS: Dict[SensoryOrganKind, SensoryOrganSpec] = {
    SensoryOrganKind.X_EYE: SensoryOrganSpec(SensoryOrganKind.X_EYE, 5, 1.8, 0.03, "Configurable raycast vision organ with adjustable FOV & density"),
    SensoryOrganKind.X_SKIN: SensoryOrganSpec(SensoryOrganKind.X_SKIN, 4, 1.0, 0.04, "Distributed tactile contact pressure surface"),
    SensoryOrganKind.X_VESTIBULAR: SensoryOrganSpec(SensoryOrganKind.X_VESTIBULAR, 3, 0.6, 0.02, "Chassis pitch, angular velocity, and vertical velocity"),
    SensoryOrganKind.X_PROPRIO: SensoryOrganSpec(SensoryOrganKind.X_PROPRIO, 8, 0.8, 0.02, "Joint angles and angular velocities"),
    SensoryOrganKind.X_FLOW: SensoryOrganSpec(SensoryOrganKind.X_FLOW, 2, 0.7, 0.05, "Directional fluid/air velocity relative to chassis"),
    SensoryOrganKind.X_CHEMO: SensoryOrganSpec(SensoryOrganKind.X_CHEMO, 2, 0.9, 0.06, "Chemical concentration and gradient proxy"),
    SensoryOrganKind.X_ECHO: SensoryOrganSpec(SensoryOrganKind.X_ECHO, 3, 1.4, 0.04, "Active ranging pulses with reflected distance"),
    SensoryOrganKind.X_FUSION: SensoryOrganSpec(SensoryOrganKind.X_FUSION, 4, 1.2, 0.02, "Learned multi-sensory reliability-weighted fusion"),
    SensoryOrganKind.X_INTERO: SensoryOrganSpec(SensoryOrganKind.X_INTERO, 3, 0.4, 0.01, "Internal energy, material, and mean body health"),
    SensoryOrganKind.X_PREDICT: SensoryOrganSpec(SensoryOrganKind.X_PREDICT, 4, 1.1, 0.03, "Local predictive sensory residual monitor"),
}


class SensorySuite:
    """Renders real physics observations through evolvable sensory organs (no ground-truth leakage)."""

    def __init__(self, genes: SensoryGenes, body: BodyGraph, seed: int = 0) -> None:
        self.genes = genes
        self.body = body
        self.rng = np.random.default_rng(seed)
        self.disabled_organs: set[SensoryOrganKind] = set()
        self._latency_buffer: Deque[np.ndarray] = deque(maxlen=max(1, genes.sensor_latency_steps + 1))
        self._prev_obs: Optional[np.ndarray] = None

    def disable_organ(self, kind: SensoryOrganKind, disabled: bool = True) -> None:
        if disabled:
            self.disabled_organs.add(kind)
        else:
            self.disabled_organs.discard(kind)

    @property
    def obs_dim(self) -> int:
        n_rays = self.genes.vision_rays if self.genes.use_vision else 0
        n_joints = min(8, len(self.body.joints))
        # vestibular(4) + proprio(2*n_joints) + tactile(4) + intero(3) + vision(n_rays) + chemo(2)
        return 4 + 2 * n_joints + 4 + 3 + n_rays + (2 if self.genes.use_chemo else 0)

    def observe(
        self,
        snap: BodyStateSnapshot,
        env: EnvironmentInstance,
        ledger: ResourceLedger,
    ) -> np.ndarray:
        feats: List[float] = []
        noise_std = self.genes.noise_tolerance

        # 1. X-VESTIBULAR (4)
        if self.genes.use_vestibular and SensoryOrganKind.X_VESTIBULAR not in self.disabled_organs:
            feats.extend([
                math.sin(snap.chassis_angle),
                math.cos(snap.chassis_angle),
                float(np.clip(snap.chassis_angular_velocity / 10.0, -1.0, 1.0)),
                float(np.clip(snap.com_velocity[1] / 10.0, -1.0, 1.0)),
            ])
            ledger.spend_sensory(4, 0.6)
        else:
            feats.extend([0.0, 0.0, 0.0, 0.0])

        # 2. X-PROPRIO (up to 8 joints -> 16 values)
        j_keys = sorted(self.body.joints.keys())[:8]
        if self.genes.use_proprioception and SensoryOrganKind.X_PROPRIO not in self.disabled_organs:
            for jid in j_keys:
                ang = snap.joint_angles.get(jid, 0.0)
                vel = snap.joint_velocities.get(jid, 0.0)
                feats.append(float(np.clip(ang / math.pi, -1.0, 1.0)))
                feats.append(float(np.clip(vel / 12.0, -1.0, 1.0)))
            ledger.spend_sensory(2 * len(j_keys), 0.8)
        else:
            feats.extend([0.0] * (2 * len(j_keys)))

        # 3. X-SKIN tactile (4 summary channels)
        if self.genes.use_tactile and SensoryOrganKind.X_SKIN not in self.disabled_organs:
            imp_vals = [min(1.0, v / 20.0) for v in snap.contact_forces.values()]
            while len(imp_vals) < 4:
                imp_vals.append(0.0)
            feats.extend(imp_vals[:4])
            ledger.spend_sensory(4, 1.0)
        else:
            feats.extend([0.0, 0.0, 0.0, 0.0])

        # 4. X-INTERO (3: energy ratio, material ratio, mean component health)
        if self.genes.use_interoception and SensoryOrganKind.X_INTERO not in self.disabled_organs:
            mean_h = float(np.mean([c.health for c in self.body.components.values() if not c.detached] or [0.0]))
            feats.extend([
                float(ledger.energy / max(1.0, ledger.max_energy)),
                float(ledger.material / max(1.0, ledger.max_material)),
                mean_h,
            ])
            ledger.spend_sensory(3, 0.4)
        else:
            feats.extend([0.0, 0.0, 0.0])

        # 5. X-EYE (raycasts from chassis)
        if self.genes.use_vision:
            n_rays = self.genes.vision_rays
            if SensoryOrganKind.X_EYE not in self.disabled_organs:
                cx, cy, cang = snap.component_positions.get(self.body.root_id, (snap.com_position[0], snap.com_position[1], 0.0))
                fov = math.radians(self.genes.vision_fov_deg)
                max_r = self.genes.vision_range
                for r in range(n_rays):
                    a = cang + (-0.5 * fov + (r / max(1, n_rays - 1)) * fov) - 0.15
                    hit = env.backend.raycast((cx, cy), a, max_r)
                    feats.append(float(1.0 - hit.distance / max_r))
                ledger.spend_sensory(n_rays, 1.8)
            else:
                feats.extend([0.0] * n_rays)

        # 6. X-CHEMO (optional)
        if self.genes.use_chemo:
            if SensoryOrganKind.X_CHEMO not in self.disabled_organs:
                c0 = env.chemical_concentration(snap.com_position)
                c1 = env.chemical_concentration((snap.com_position[0] + 0.5, snap.com_position[1]))
                feats.extend([c0, float(np.clip((c1 - c0) * 10.0, -1.0, 1.0))])
                ledger.spend_sensory(2, 0.9)
            else:
                feats.extend([0.0, 0.0])

        arr = np.asarray(feats, dtype=np.float32)
        if noise_std > 0:
            arr = arr + self.rng.normal(0.0, noise_std, size=arr.shape).astype(np.float32)
        arr = np.clip(arr, -2.0, 2.0)

        self._latency_buffer.append(arr)
        out = self._latency_buffer[0]
        self._prev_obs = out
        return out
