"""Evolutionary neurophysical optimisation (GA, ES, MAP-Elites, Imagination-guided)."""

from .optimizer import EvolutionConfig, CandidateRecord, EvolutionResult, run_evolution

__all__ = ["EvolutionConfig", "CandidateRecord", "EvolutionResult", "run_evolution"]
