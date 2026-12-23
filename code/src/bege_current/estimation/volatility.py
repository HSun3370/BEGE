"""Compatibility imports; implementation lives in :mod:`bege_current.tsa.volatility`."""

from bege_current.tsa.volatility import (
    BEGEEGARCH,
    SPECIFICATIONS,
    BadGoodBEGE,
    ConstantBEGE,
    FullBEGE,
    InflationDeflationBEGE,
    ShapeProcess,
)

__all__ = [
    "ShapeProcess",
    "ConstantBEGE",
    "BadGoodBEGE",
    "InflationDeflationBEGE",
    "FullBEGE",
    "BEGEEGARCH",
    "SPECIFICATIONS",
]


def __getattr__(name):
    from importlib import import_module

    module = import_module("bege_current.tsa.volatility")
    try:
        return getattr(module, name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
