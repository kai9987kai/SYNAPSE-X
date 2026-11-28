"""Verified failure taxonomy and negative-experience targeted replay."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List
import numpy as np


class FailureCategory(str, Enum):
    NEURAL = "neural_failure"
    PHYSICAL = "physical_failure"
    SENSORY = "sensory_failure"
    COORDINATION = "coordination_failure"
    RESOURCE = "resource_failure"
    DEVELOPMENTAL = "developmental_failure"
    GENERALISATION = "environmental_generalisation_failure"


@dataclass
class FailureEvent:
    step: int
    category: FailureCategory
    reason: str
    severity: float
    obs_snapshot: np.ndarray
    action_snapshot: np.ndarray


class FailureMemory:
    """Stores verified negative experiences to guide targeted neural/morphological correction."""

    def __init__(self, max_events: int = 256) -> None:
        self.max_events = max_events
        self.events: List[FailureEvent] = []

    def record(
        self,
        step: int,
        category: FailureCategory,
        reason: str,
        severity: float,
        obs: np.ndarray,
        action: np.ndarray,
    ) -> None:
        if len(self.events) >= self.max_events:
            self.events.pop(0)
        self.events.append(
            FailureEvent(
                step=step,
                category=category,
                reason=reason,
                severity=float(severity),
                obs_snapshot=obs.copy(),
                action_snapshot=action.copy(),
            )
        )

    def summary_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for ev in self.events:
            counts[ev.category.value] = counts.get(ev.category.value, 0) + 1
        return counts
