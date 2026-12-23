"""Compatibility imports; implementation lives in :mod:`bege_current.tsa.bege`."""

from bege_current.tsa.bege import (
    BEGE,
)

__all__ = ["BEGE"]


def __getattr__(name):
    from importlib import import_module

    module = import_module("bege_current.tsa.bege")
    try:
        return getattr(module, name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
