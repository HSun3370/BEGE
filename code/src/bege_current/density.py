"""Compatibility imports; implementation lives in :mod:`bege_current.distributions._density`."""

from bege_current.distributions._density import (
    DensityRouteTracker,
    bege_logpdf,
    bege_logpdf_with_partials,
    density_engine_info,
    log_hyperu_integral,
    log_hyperu_integral_derivatives,
)

from .distributions.bege import bege_moments, bege_pdf, bege_rvs

__all__ = [
    "bege_pdf",
    "bege_rvs",
    "bege_moments",
    "DensityRouteTracker",
    "bege_logpdf",
    "bege_logpdf_with_partials",
    "density_engine_info",
    "log_hyperu_integral",
    "log_hyperu_integral_derivatives",
]


def __getattr__(name):
    from importlib import import_module

    module = import_module("bege_current.distributions._density")
    try:
        return getattr(module, name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
