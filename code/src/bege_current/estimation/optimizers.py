"""Compatibility imports; implementation lives in :mod:`bege_current.base.optimizer`."""

from bege_current.base.optimizer import (
    DifferentialEvolution,
    MaximumLikelihood,
)

__all__ = ["MaximumLikelihood", "DifferentialEvolution"]


def __getattr__(name):
    from importlib import import_module

    module = import_module("bege_current.base.optimizer")
    try:
        return getattr(module, name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
