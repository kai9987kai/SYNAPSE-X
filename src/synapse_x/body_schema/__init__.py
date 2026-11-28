"""Learned internal body schema s_hat(t+1) = F_theta(s(t), a(t), b(t))."""

from .model import BodySchemaModel

__all__ = ["BodySchemaModel"]
