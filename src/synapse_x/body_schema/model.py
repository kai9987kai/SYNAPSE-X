"""Online learned body schema F_theta(s(t), a(t), b(t)) -> s_hat(t+1)."""

from __future__ import annotations

import numpy as np

from synapse_x.morphology.graph import BodyGraph
from synapse_x.resources.economy import ResourceLedger


class BodySchemaModel:
    """Linear/MLP-residual forward model predicting next sensory state from (s, a, b)."""

    def __init__(self, obs_dim: int, act_dim: int, body_dim: int = 4, lr: float = 0.02, seed: int = 0) -> None:
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.body_dim = body_dim
        self.lr = lr
        rng = np.random.default_rng(seed)
        in_dim = obs_dim + act_dim + body_dim
        self.W = rng.normal(0, 0.05, size=(obs_dim, in_dim)).astype(np.float32)
        self.b = np.zeros(obs_dim, dtype=np.float32)
        self.recent_errors: list[float] = []

    @staticmethod
    def encode_body(body: BodyGraph) -> np.ndarray:
        n_comp = len([c for c in body.components.values() if not c.detached])
        n_act = len(body.active_joints())
        mean_h = float(np.mean([c.health for c in body.components.values() if not c.detached] or [0.0]))
        mass = body.total_mass() / 50.0
        return np.array([n_comp / 16.0, n_act / 8.0, mean_h, mass], dtype=np.float32)

    def predict(self, obs: np.ndarray, act: np.ndarray, body_vec: np.ndarray) -> np.ndarray:
        x = np.concatenate([obs, act, body_vec]).astype(np.float32)
        if x.shape[0] != self.W.shape[1]:
            padded = np.zeros(self.W.shape[1], dtype=np.float32)
            m = min(len(x), len(padded))
            padded[:m] = x[:m]
            x = padded
        return np.clip(obs + (self.W @ x + self.b), -2.0, 2.0)

    def update(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        body_vec: np.ndarray,
        next_obs: np.ndarray,
        ledger: ResourceLedger | None = None,
    ) -> float:
        pred = self.predict(obs, act, body_vec)
        err = next_obs - pred
        mse = float(np.mean(err ** 2))
        self.recent_errors.append(mse)
        if len(self.recent_errors) > 200:
            self.recent_errors.pop(0)

        x = np.concatenate([obs, act, body_vec]).astype(np.float32)
        if x.shape[0] != self.W.shape[1]:
            padded = np.zeros(self.W.shape[1], dtype=np.float32)
            m = min(len(x), len(padded))
            padded[:m] = x[:m]
            x = padded
        self.W = np.clip(self.W + self.lr * np.outer(err, x) - 1e-4 * self.W, -3.0, 3.0)
        self.b = np.clip(self.b + self.lr * err, -1.0, 1.0)
        if ledger is not None:
            ledger.record_imagination_op(train_ops=self.W.size)
        return mse

    @property
    def mean_error(self) -> float:
        return float(np.mean(self.recent_errors)) if self.recent_errors else 0.0
