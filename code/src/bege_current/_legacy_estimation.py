"""Compatibility imports; implementation lives in :mod:`bege_current.legacy.estimation`."""

from bege_current.legacy.estimation import (
    BEGEFit,
    default_initial_guess,
    estimate_bege,
)

__all__ = ["BEGEFit", "default_initial_guess", "estimate_bege"]


def __getattr__(name):
    from importlib import import_module

    module = import_module("bege_current.legacy.estimation")
    try:
        return getattr(module, name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
