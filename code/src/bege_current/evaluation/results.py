"""Compatibility imports; implementation lives in :mod:`bege_current.tsa.results`."""

from bege_current.tsa.results import (
    BEGEResult,
    ResultSummary,
    SimulationResult,
    compare_results,
)

__all__ = ["BEGEResult", "SimulationResult", "ResultSummary", "compare_results"]


def __getattr__(name):
    from importlib import import_module

    module = import_module("bege_current.tsa.results")
    try:
        return getattr(module, name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
