"""Compatibility imports; implementation lives in :mod:`bege_current.distributions.bege`."""

from bege_current.distributions.bege import (
    BEGEDistribution,
    gamma_peak_log,
)

__all__ = ["BEGEDistribution", "gamma_peak_log"]


def __getattr__(name):
    from importlib import import_module

    module = import_module("bege_current.distributions.bege")
    try:
        return getattr(module, name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
