"""Compatibility imports; implementation lives in :mod:`bege_current.legacy.model`."""

from bege_current.legacy.model import (
    DEFAULT_BOUNDS,
    PARAMETER_NAMES,
    BEGEModel,
    FilterResult,
    LikelihoodEvaluation,
    filter_states,
)

from .tsa.bege import BEGE

__all__ = [
    "BEGE",
    "BEGEModel",
    "DEFAULT_BOUNDS",
    "FilterResult",
    "LikelihoodEvaluation",
    "PARAMETER_NAMES",
    "filter_states",
]


def __getattr__(name):
    from importlib import import_module

    module = import_module("bege_current.legacy.model")
    try:
        return getattr(module, name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
