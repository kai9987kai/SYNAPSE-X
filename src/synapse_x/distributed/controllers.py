"""Hierarchical central + peripheral connectomes and matched conventional baselines."""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional
import math
import numpy as np

from synapse_x.connectomes.connectome import Connectome, ConnectomeConfig
from synapse_x.genomes.genome import DevelopmentalGenome
from synapse_x.morphology.graph import BodyGraph
from synapse_x.organelles.registry import OrganelleInstance
from synapse_x.physics.base import BodyStateSnapshot
from synapse_x.resources.economy import ResourceLedger


class ControllerMode(str, Enum):
    HIERARCHICAL = "hierarchical"
    CENTRALISED = "centralised"
    DISTRIBUTED_ONLY = "distributed_only"
    PID = "pid"
    CPG = "cpg"
    MLP = "mlp"


class PeripheralLimbController:
    """Local peripheral nervous system (X-REFLEXNET) attached to a specific joint/limb."""

    def __init__(self, joint_id: str, n_local: int = 6, seed: int = 0) -> None:
        self.joint_id = joint_id
        self.connectome = Connectome(
            ConnectomeConfig(
                n_neurons=n_local,
                input_dim=4,  # [central_cmd, angle, vel, contact]
                output_dim=1,
                connectivity_density=0.45,
                neuron_model="rate_adaptive",
                plasticity_rule="three_factor",
                seed=seed,
            )
        )
        self.oscillator = OrganelleInstance("oscillatory_coord")
        self.arbitrator = OrganelleInstance("actuator_arbitration")
        self.enabled: bool = True

    def step(
        self,
        central_cmd: float,
        angle: float,
        vel: float,
        contact: float,
        ledger: Optional[ResourceLedger] = None,
        dt: float = 1.0 / 60.0,
        modulator: float = 0.0,
    ) -> float:
        if not self.enabled:
            return 0.0
        osc = self.oscillator.step(central_cmd, contact)
        inp = np.array([central_cmd, angle, vel * 0.1, min(1.0, contact / 15.0)], dtype=np.float32)
        local_out = float(self.connectome.step(inp, ledger=ledger, dt=dt, modulator=modulator)[0])
        reflex = 0.65 * local_out + 0.35 * osc
        return float(self.arbitrator.step(central_cmd, reflex))


class HierarchicalController:
    """Couples a central Connectome with peripheral limb controllers under optional bandwidth caps."""

    def __init__(
        self,
        genome: DevelopmentalGenome,
        body: BodyGraph,
        obs_dim: int,
        mode: ControllerMode = ControllerMode.HIERARCHICAL,
        bandwidth_limit: Optional[int] = None,
        seed: int = 0,
    ) -> None:
        self.mode = mode
        self.joint_ids = sorted([j.id for j in body.active_joints()])
        self.n_joints = max(1, len(self.joint_ids))
        self.bandwidth_limit = bandwidth_limit
        self.comm_messages_sent: int = 0

        self.central = Connectome(
            ConnectomeConfig(
                n_neurons=genome.neural.central_neurons,
                input_dim=obs_dim,
                output_dim=self.n_joints,
                connectivity_density=genome.neural.connectivity_density,
                neuron_model=genome.neural.neuron_model,
                plasticity_rule=genome.neural.plasticity_rule,
                learning_rate=genome.regulatory.learning_rate,
                conduction_delay=genome.neural.conduction_delay_max,
                tau=genome.neural.time_constant,
                target_activity=genome.regulatory.homeostatic_target_activity,
                seed=seed,
            )
        )
        self.peripherals: Dict[str, PeripheralLimbController] = {}
        if mode in (ControllerMode.HIERARCHICAL, ControllerMode.DISTRIBUTED_ONLY):
            for idx, jid in enumerate(self.joint_ids):
                self.peripherals[jid] = PeripheralLimbController(
                    jid, n_local=genome.neural.local_neurons_per_limb, seed=seed + 100 + idx
                )
        self._last_central_cmds = np.zeros(self.n_joints, dtype=np.float32)

    def reset_state(self) -> None:
        self.central.reset_state()
        for p in self.peripherals.values():
            p.connectome.reset_state()
        self._last_central_cmds.fill(0.0)
        self.comm_messages_sent = 0

    def step(
        self,
        obs: np.ndarray,
        snap: BodyStateSnapshot,
        do_central: bool = True,
        ledger: Optional[ResourceLedger] = None,
        dt: float = 1.0 / 60.0,
        modulator: float = 0.0,
    ) -> Dict[str, float]:
        if self.mode == ControllerMode.DISTRIBUTED_ONLY:
            central_cmds = np.zeros(self.n_joints, dtype=np.float32)
        else:
            if do_central:
                raw_cmds = self.central.step(obs, ledger=ledger, dt=dt, modulator=modulator)
                if self.bandwidth_limit is not None and self.bandwidth_limit < len(raw_cmds):
                    # Compress by zeroing lowest-magnitude channels beyond bandwidth cap
                    idx = np.argsort(np.abs(raw_cmds))[: len(raw_cmds) - self.bandwidth_limit]
                    raw_cmds = raw_cmds.copy()
                    raw_cmds[idx] = 0.0
                    self.comm_messages_sent += self.bandwidth_limit
                else:
                    self.comm_messages_sent += len(raw_cmds)
                self._last_central_cmds = raw_cmds
            central_cmds = self._last_central_cmds

        out: Dict[str, float] = {}
        for i, jid in enumerate(self.joint_ids):
            c_cmd = float(central_cmds[i]) if i < len(central_cmds) else 0.0
            if jid in self.peripherals:
                ang = snap.joint_angles.get(jid, 0.0)
                vel = snap.joint_velocities.get(jid, 0.0)
                contact = sum(snap.contact_forces.values()) / max(1, len(snap.contact_forces))
                out[jid] = self.peripherals[jid].step(
                    c_cmd, ang, vel, contact, ledger=ledger, dt=dt, modulator=modulator
                )
            else:
                out[jid] = c_cmd
        return out

    def get_flat_weights(self) -> np.ndarray:
        parts = [self.central.get_flat_weights()]
        for jid in sorted(self.peripherals.keys()):
            parts.append(self.peripherals[jid].connectome.get_flat_weights())
        return np.concatenate(parts)

    def set_flat_weights(self, vec: np.ndarray) -> None:
        cw = self.central.get_flat_weights().size
        self.central.set_flat_weights(vec[:cw])
        offset = cw
        for jid in sorted(self.peripherals.keys()):
            pw = self.peripherals[jid].connectome.get_flat_weights().size
            self.peripherals[jid].connectome.set_flat_weights(vec[offset : offset + pw])
            offset += pw


class PIDBaselineController:
    """Conventional engineered PD/PID gait baseline (no learning)."""

    def __init__(self, body: BodyGraph, freq: float = 2.5, amp: float = 0.7) -> None:
        self.joint_ids = sorted([j.id for j in body.active_joints()])
        self.freq = freq
        self.amp = amp
        self.t = 0.0

    def reset_state(self) -> None:
        self.t = 0.0

    def step(
        self,
        obs: np.ndarray,
        snap: BodyStateSnapshot,
        do_central: bool = True,
        ledger: Optional[ResourceLedger] = None,
        dt: float = 1.0 / 60.0,
        modulator: float = 0.0,
    ) -> Dict[str, float]:
        self.t += dt
        out: Dict[str, float] = {}
        for i, jid in enumerate(self.joint_ids):
            phase = i * (math.pi * 0.5)
            target = self.amp * math.sin(2.0 * math.pi * self.freq * self.t + phase)
            err = target - snap.joint_angles.get(jid, 0.0)
            derr = -snap.joint_velocities.get(jid, 0.0)
            out[jid] = float(np.clip(2.2 * err + 0.15 * derr, -1.0, 1.0))
        if ledger is not None:
            ledger.spend_neural(len(self.joint_ids) * 4, 0)
        return out


class CPGBaselineController:
    """Conventional coupled Hopf-like Central Pattern Generator baseline."""

    def __init__(self, body: BodyGraph, seed: int = 0) -> None:
        self.joint_ids = sorted([j.id for j in body.active_joints()])
        n = max(1, len(self.joint_ids))
        rng = np.random.default_rng(seed)
        self.phases = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        self.amps = rng.uniform(0.5, 0.9, size=n)
        self.freq = 2.4

    def reset_state(self) -> None:
        pass

    def step(
        self,
        obs: np.ndarray,
        snap: BodyStateSnapshot,
        do_central: bool = True,
        ledger: Optional[ResourceLedger] = None,
        dt: float = 1.0 / 60.0,
        modulator: float = 0.0,
    ) -> Dict[str, float]:
        self.phases = (self.phases + 2.0 * np.pi * self.freq * dt) % (2.0 * np.pi)
        out = {jid: float(np.clip(self.amps[i] * np.sin(self.phases[i]), -1.0, 1.0)) for i, jid in enumerate(self.joint_ids)}
        if ledger is not None:
            ledger.spend_neural(len(self.joint_ids) * 6, 0)
        return out

    def get_flat_weights(self) -> np.ndarray:
        return np.concatenate([self.amps, [self.freq]])

    def set_flat_weights(self, vec: np.ndarray) -> None:
        n = len(self.joint_ids)
        self.amps = np.clip(vec[:n], 0.05, 1.0)
        self.freq = float(np.clip(vec[n], 0.5, 6.0))


class FeedforwardMLPController:
    """Conventional feedforward 2-layer MLP baseline (no recurrence or body schema)."""

    def __init__(self, obs_dim: int, body: BodyGraph, hidden: int = 24, seed: int = 0) -> None:
        self.joint_ids = sorted([j.id for j in body.active_joints()])
        out_dim = max(1, len(self.joint_ids))
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.35, size=(hidden, obs_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = rng.normal(0, 0.35, size=(out_dim, hidden)).astype(np.float32)
        self.b2 = np.zeros(out_dim, dtype=np.float32)

    def reset_state(self) -> None:
        pass

    def step(
        self,
        obs: np.ndarray,
        snap: BodyStateSnapshot,
        do_central: bool = True,
        ledger: Optional[ResourceLedger] = None,
        dt: float = 1.0 / 60.0,
        modulator: float = 0.0,
    ) -> Dict[str, float]:
        h = np.tanh(self.W1 @ obs + self.b1)
        y = np.tanh(self.W2 @ h + self.b2)
        if ledger is not None:
            ops = self.W1.size + self.W2.size
            ledger.spend_neural(ops, 0)
        return {jid: float(y[i]) for i, jid in enumerate(self.joint_ids)}

    def get_flat_weights(self) -> np.ndarray:
        return np.concatenate([self.W1.ravel(), self.b1.ravel(), self.W2.ravel(), self.b2.ravel()])

    def set_flat_weights(self, vec: np.ndarray) -> None:
        i1 = self.W1.size
        i2 = i1 + self.b1.size
        i3 = i2 + self.W2.size
        self.W1 = vec[:i1].reshape(self.W1.shape).astype(np.float32)
        self.b1 = vec[i1:i2].reshape(self.b1.shape).astype(np.float32)
        self.W2 = vec[i2:i3].reshape(self.W2.shape).astype(np.float32)
        self.b2 = vec[i3 : i3 + self.b2.size].reshape(self.b2.shape).astype(np.float32)


def build_controller(
    mode: ControllerMode,
    genome: DevelopmentalGenome,
    body: BodyGraph,
    obs_dim: int,
    bandwidth_limit: Optional[int] = None,
    seed: int = 0,
):
    if mode == ControllerMode.PID:
        return PIDBaselineController(body)
    if mode == ControllerMode.CPG:
        return CPGBaselineController(body, seed=seed)
    if mode == ControllerMode.MLP:
        return FeedforwardMLPController(obs_dim, body, hidden=genome.neural.central_neurons, seed=seed)
    return HierarchicalController(genome, body, obs_dim, mode=mode, bandwidth_limit=bandwidth_limit, seed=seed)
