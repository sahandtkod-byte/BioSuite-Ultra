"""Errors raised by the offline ML package."""
from __future__ import annotations

__all__ = ["ModelFormatError", "ModelNotFoundError"]


class ModelFormatError(ValueError):
    """A model archive is missing, corrupt, or violates the model contract."""


class ModelNotFoundError(LookupError):
    """No model with the requested name is registered."""
