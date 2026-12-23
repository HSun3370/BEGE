"""Compatibility imports; implementation lives in :mod:`bege_current.tsa.mean`."""

from bege_current.tsa.mean import (
    ARXMean,
    ConstantMean,
    ForecastMean,
    MeanModel,
    ZeroMean,
)

__all__ = ["MeanModel", "ZeroMean", "ConstantMean", "ForecastMean", "ARXMean"]


def __getattr__(name):
    from importlib import import_module

    module = import_module("bege_current.tsa.mean")
    try:
        return getattr(module, name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
