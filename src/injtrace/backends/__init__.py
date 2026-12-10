"""Backends: a toy model for tests and a Hugging Face model for real runs."""

from .base import Backend, IGResult
from .toy import ToyBackend


def get_backend(name: str, **kwargs) -> Backend:
    if name == "toy":
        return ToyBackend()
    if name == "hf":
        from .hf import HFBackend  # imported lazily: needs torch + transformers

        return HFBackend(**kwargs)
    raise ValueError(f"unknown backend {name!r} (use 'toy' or 'hf')")


__all__ = ["Backend", "IGResult", "ToyBackend", "get_backend"]
