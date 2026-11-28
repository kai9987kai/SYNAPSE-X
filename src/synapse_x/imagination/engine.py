"""Standalone imagination-guided morphological candidate selection.

Note: SONAPSE-ONEIRIS upstream repository is empty/unavailable (0 KB / 404).
This module implements a clearly labelled standalone predictive body/morphology
model that ranks candidate morphological modifications before physics execution,
while accounting for all predictive training and inference operations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

from synapse_x.genomes.genome import DevelopmentalGenome
from synapse_x.resources.economy import ResourceLedger


@dataclass
class MorphologyProposal:
    candidate_genome: DevelopmentalGenome
    description: str
    predicted_fitness: float
    predicted_energy_cost: float
    uncertainty: float
    actual_fitness: float | None = None
    prediction_error: float | None = None
    selected: bool = False


class ImaginationEngine:
    """Ensemble ridge-regression predictive model mapping morphology features -> (fitness, energy)."""

    def __init__(self, n_ensemble: int = 5, seed: int = 0) -> None:
        self.n_ensemble = n_ensemble
        self.rng = np.random.default_rng(seed)
        self.X_hist: List[np.ndarray] = []
        self.y_fit: List[float] = []
        self.y_eng: List[float] = []
        self.weights_fit: List[np.ndarray] = []
        self.weights_eng: List[np.ndarray] = []

    @staticmethod
    def featurize_genome(g: DevelopmentalGenome) -> np.ndarray:
        m = g.morphology
        s = g.sensory
        return np.array(
            [
                1.0,
                m.chassis_width,
                m.segment_length,
                m.joint_stiffness / 100.0,
                m.joint_damping / 10.0,
                m.elasticity,
                1.0 if m.has_passive_stabiliser else 0.0,
                float(m.num_appendages) / 6.0,
                float(s.vision_rays) / 10.0,
                m.chassis_width * m.segment_length,
            ],
            dtype=np.float64,
        )

    def observe_outcome(
        self,
        genome: DevelopmentalGenome,
        actual_fitness: float,
        actual_energy: float,
        ledger: ResourceLedger | None = None,
    ) -> None:
        self.X_hist.append(self.featurize_genome(genome))
        self.y_fit.append(float(actual_fitness))
        self.y_eng.append(float(actual_energy))
        self._fit_ensemble(ledger)

    def _fit_ensemble(self, ledger: ResourceLedger | None = None) -> None:
        if len(self.X_hist) < 3:
            return
        X = np.vstack(self.X_hist)
        yf = np.asarray(self.y_fit, dtype=np.float64)
        ye = np.asarray(self.y_eng, dtype=np.float64)
        d = X.shape[1]
        self.weights_fit.clear()
        self.weights_eng.clear()
        for _ in range(self.n_ensemble):
            idx = self.rng.integers(0, len(X), size=len(X))
            Xb = X[idx]
            reg = 1e-2 * np.eye(d)
            wf = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ yf[idx])
            we = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ ye[idx])
            self.weights_fit.append(wf)
            self.weights_eng.append(we)
        if ledger is not None:
            ledger.record_imagination_op(train_ops=self.n_ensemble * len(X) * d * d)

    def predict(self, genome: DevelopmentalGenome, ledger: ResourceLedger | None = None) -> Tuple[float, float, float]:
        """Return (predicted_fitness, predicted_energy, uncertainty_std)."""
        x = self.featurize_genome(genome)
        if not self.weights_fit:
            return 0.0, 10.0, 1.0
        preds_f = [float(w @ x) for w in self.weights_fit]
        preds_e = [float(w @ x) for w in self.weights_eng]
        if ledger is not None:
            ledger.record_imagination_op(eval_ops=self.n_ensemble * len(x))
        return float(np.mean(preds_f)), float(max(0.1, np.mean(preds_e))), float(np.std(preds_f))

    def propose_and_rank(
        self,
        base_genome: DevelopmentalGenome,
        n_candidates: int = 12,
        ledger: ResourceLedger | None = None,
    ) -> List[MorphologyProposal]:
        proposals: List[MorphologyProposal] = []
        for i in range(n_candidates):
            cand = base_genome.mutate(self.rng, rate=0.45)
            pf, pe, unc = self.predict(cand, ledger=ledger)
            desc = (
                f"cand_{i}: seg_len={cand.morphology.segment_length:.2f}, "
                f"stiff={cand.morphology.joint_stiffness:.1f}, "
                f"tail={cand.morphology.has_passive_stabiliser}"
            )
            proposals.append(
                MorphologyProposal(
                    candidate_genome=cand,
                    description=desc,
                    predicted_fitness=pf,
                    predicted_energy_cost=pe,
                    uncertainty=unc,
                )
            )
        proposals.sort(key=lambda p: p.predicted_fitness - 0.02 * p.predicted_energy_cost, reverse=True)
        if proposals:
            proposals[0].selected = True
        return proposals
