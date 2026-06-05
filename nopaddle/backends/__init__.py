"""VLM backends. Import concrete backends lazily — each pulls heavy, optional deps."""

from .base import GenParams, GenResult, VlmBackend

__all__ = ["GenParams", "GenResult", "VlmBackend"]
