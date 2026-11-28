"""Experiment registry (SX-001..SX-036), statistical analysis, and evidence ledger."""

from .experiments import (
    HYPOTHESES,
    EXPERIMENT_REGISTRY,
    ExperimentDefinition,
    paired_statistics,
    execute_experiment,
    run_full_demonstration,
)

__all__ = [
    "HYPOTHESES",
    "EXPERIMENT_REGISTRY",
    "ExperimentDefinition",
    "paired_statistics",
    "execute_experiment",
    "run_full_demonstration",
]
