"""Core utilities, resource profiles, timescale scheduling, and integrity checks."""

from .types import (
    ResourceProfile,
    PROFILE_CONFIGS,
    HardwareCapabilities,
    detect_hardware,
    TimescaleConfig,
    TimescaleScheduler,
    IntegrityViolation,
    check_finite_array,
    AntiShortcutAuditor,
)

__all__ = [
    "ResourceProfile",
    "PROFILE_CONFIGS",
    "HardwareCapabilities",
    "detect_hardware",
    "TimescaleConfig",
    "TimescaleScheduler",
    "IntegrityViolation",
    "check_finite_array",
    "AntiShortcutAuditor",
]
