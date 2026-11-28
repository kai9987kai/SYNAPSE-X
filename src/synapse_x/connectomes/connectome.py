"""Recurrent neural connectome N(t) = (V_N, E_N, W_N, X_N) with plasticity & neurogenesis."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple
import numpy as np

from synapse_x.neurons.models import NeuronFamily, step_neuron_population
from synapse_x.organelles.registry import OrganelleInstance
from synapse_x.resources.economy import ResourceLedger


@dataclass
class ConnectomeConfig:
    n_neurons: int = 24
    input_dim: int = 16
    output_dim: int = 8
    connectivity_density: float = 0.28
    neuron_model: str = "rate_adaptive"
    plasticity_rule: str = "three_factor"  # none | hebbian | three_factor | homeostatic
    learning_rate: float = 0.02
    conduction_delay: int = 1
    tau: float = 0.15
    target_activity: float = 0.35
    seed: int = 0


class Connectome:
    """Vectorised recurrent neural graph with structural plasticity, delays, and organelles."""

    def __init__(self, config: ConnectomeConfig) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        n = config.n_neurons
        self.n_neurons = n

        self.W_in = (self.rng.normal(0, 0.45, size=(n, config.input_dim))).astype(np.float32)
        mask = (self.rng.random((n, n)) < config.connectivity_density).astype(np.float32)
        np.fill_diagonal(mask, 0.0)
        self.W_rec = (self.rng.normal(0, 0.35, size=(n, n)).astype(np.float32) * mask)
        self.W_out = (self.rng.normal(0, 0.4, size=(config.output_dim, n))).astype(np.float32)
        self.bias = np.zeros(n, dtype=np.float32)

        # Dynamic states
        self.v = np.zeros(n, dtype=np.float32)
        self.u = np.zeros(n, dtype=np.float32)
        self.out = np.zeros(n, dtype=np.float32)
        self.neuron_alive = np.ones(n, dtype=bool)
        self.families: List[str] = [NeuronFamily.RATE_ADAPTIVE.value for _ in range(n)]

        delay_len = max(1, config.conduction_delay + 1)
        self._delay_queue: Deque[np.ndarray] = deque([np.zeros(n, dtype=np.float32) for _ in range(delay_len)], maxlen=delay_len)
        self.organelles: List[OrganelleInstance] = [
            OrganelleInstance("energy_budget"),
            OrganelleInstance("error_accumulator"),
        ]
        self.total_ops: int = 0

    def reset_state(self) -> None:
        self.v.fill(0.0)
        self.u.fill(0.0)
        self.out.fill(0.0)
        for i in range(len(self._delay_queue)):
            self._delay_queue[i] = np.zeros(self.n_neurons, dtype=np.float32)

    def active_neuron_count(self) -> int:
        return int(np.sum(self.neuron_alive))

    def active_synapse_count(self) -> int:
        return int(np.sum(np.abs(self.W_rec) > 1e-4))

    def step(
        self,
        inputs: np.ndarray,
        ledger: Optional[ResourceLedger] = None,
        dt: float = 1.0 / 30.0,
        modulator: float = 0.0,
    ) -> np.ndarray:
        x = np.asarray(inputs, dtype=np.float32)
        if x.shape[0] != self.config.input_dim:
            padded = np.zeros(self.config.input_dim, dtype=np.float32)
            m = min(len(x), self.config.input_dim)
            padded[:m] = x[:m]
            x = padded

        delayed_prev = self._delay_queue[0]
        drive = (self.W_in @ x) + (self.W_rec @ delayed_prev) + self.bias

        # Energy-budget organelle modulation
        if ledger is not None:
            e_ratio = ledger.energy / max(1.0, ledger.max_energy)
            gain = 0.5 + 0.5 * max(0.0, min(1.0, e_ratio))
            drive = drive * gain

        self.v, self.u, raw_out = step_neuron_population(
            self.config.neuron_model, self.v, self.u, drive, dt=dt, tau=self.config.tau
        )
        self.out = np.where(self.neuron_alive, raw_out, 0.0)
        self._delay_queue.append(self.out.copy())

        ops = self.n_neurons * (self.config.input_dim + self.config.output_dim) + self.active_synapse_count()
        self.total_ops += ops
        if ledger is not None:
            ledger.spend_neural(ops, spikes_or_msgs=self.active_synapse_count())

        if self.config.plasticity_rule != "none":
            self._apply_plasticity(delayed_prev, self.out, modulator)

        motor = np.tanh(self.W_out @ self.out)
        return motor

    def _apply_plasticity(self, pre: np.ndarray, post: np.ndarray, modulator: float) -> None:
        lr = self.config.learning_rate * 0.05
        rule = self.config.plasticity_rule
        if rule == "hebbian":
            dW = lr * np.outer(post, pre)
        elif rule == "three_factor":
            dW = lr * float(np.clip(modulator, -1.0, 1.0)) * np.outer(post, pre)
        elif rule == "homeostatic":
            err = self.config.target_activity - np.abs(post)
            self.bias = np.clip(self.bias + lr * err, -1.0, 1.0)
            dW = 0.0
        else:
            dW = 0.0

        if isinstance(dW, np.ndarray):
            mask = (np.abs(self.W_rec) > 1e-6).astype(np.float32)
            self.W_rec = np.clip(self.W_rec + dW * mask - 1e-4 * self.W_rec, -2.5, 2.5)

    def lesion_neurons(self, fraction: float) -> int:
        alive_idx = np.where(self.neuron_alive)[0]
        k = max(1, int(len(alive_idx) * np.clip(fraction, 0.0, 0.9)))
        chosen = self.rng.choice(alive_idx, size=min(k, len(alive_idx)), replace=False)
        self.neuron_alive[chosen] = False
        return len(chosen)

    def neurogenesis(self, count: int = 2, ledger: Optional[ResourceLedger] = None) -> int:
        dead_idx = np.where(~self.neuron_alive)[0]
        added = 0
        for idx in dead_idx[:count]:
            if ledger is not None and not ledger.spend_growth(0.25):
                break
            self.neuron_alive[idx] = True
            self.W_in[idx] = self.rng.normal(0, 0.25, size=self.config.input_dim).astype(np.float32)
            self.W_rec[idx, :] = self.rng.normal(0, 0.2, size=self.n_neurons).astype(np.float32) * 0.3
            self.W_rec[:, idx] = self.rng.normal(0, 0.2, size=self.n_neurons).astype(np.float32) * 0.3
            self.W_rec[idx, idx] = 0.0
            self.v[idx] = 0.0
            self.u[idx] = 0.0
            added += 1
        return added

    def prune_weak_synapses(self, threshold: float = 0.02) -> int:
        weak = (np.abs(self.W_rec) > 0) & (np.abs(self.W_rec) < threshold)
        count = int(np.sum(weak))
        self.W_rec[weak] = 0.0
        return count

    def get_flat_weights(self) -> np.ndarray:
        return np.concatenate([self.W_in.ravel(), self.W_rec.ravel(), self.W_out.ravel(), self.bias.ravel()])

    def set_flat_weights(self, vec: np.ndarray) -> None:
        i1 = self.W_in.size
        i2 = i1 + self.W_rec.size
        i3 = i2 + self.W_out.size
        self.W_in = vec[:i1].reshape(self.W_in.shape).astype(np.float32)
        self.W_rec = vec[i1:i2].reshape(self.W_rec.shape).astype(np.float32)
        self.W_out = vec[i2:i3].reshape(self.W_out.shape).astype(np.float32)
        self.bias = vec[i3 : i3 + self.bias.size].reshape(self.bias.shape).astype(np.float32)
