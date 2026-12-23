"""Compatibility imports; implementation lives in :mod:`bege_current.graphics.tsaplots`."""

from bege_current.graphics.tsaplots import (
    plot_paths,
)

__all__ = ["plot_paths"]


def __getattr__(name):
    from importlib import import_module

    module = import_module("bege_current.graphics.tsaplots")
    try:
        return getattr(module, name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
