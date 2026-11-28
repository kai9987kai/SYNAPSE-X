"""Damage injection and neurophysical regeneration strategies."""

from .recovery import DamageKind, RecoveryStrategy, DamageReport, apply_damage, execute_recovery

__all__ = ["DamageKind", "RecoveryStrategy", "DamageReport", "apply_damage", "execute_recovery"]
