"""BEGE models and density functions.

The recommended interactive interface is ``import bege_current.api as bg``.
Existing top-level imports are retained and loaded on demand.
"""

from importlib import import_module

from ._version import __version__

_MODERN = (
    "BEGE",
    "load_timeseries",
    "ModelSpecification",
    "BEGEResult",
    "SimulationResult",
    "ResultSummary",
    "EstimatesTable",
    "compare_results",
    "compare_estimates",
    "compare_moments",
    "describe",
    "ljung_box",
    "journal_rc",
    "journal_style",
    "plot_comparison",
    "plot_series",
    "MeanModel",
    "ZeroMean",
    "ConstantMean",
    "ForecastMean",
    "ARXMean",
    "ShapeProcess",
    "ConstantBEGE",
    "BadGoodBEGE",
    "InflationDeflationBEGE",
    "FullBEGE",
    "BEGEEGARCH",
    "MaximumLikelihood",
    "DifferentialEvolution",
    "BEGEDistribution",
    "bege_pdf",
    "bege_logpdf",
    "bege_logpdf_with_partials",
    "bege_moments",
    "bege_rvs",
    "DensityRouteTracker",
    "density_engine_info",
    "log_hyperu_integral",
    "log_hyperu_integral_derivatives",
)
_LEGACY = (
    "BEGEModel",
    "DEFAULT_BOUNDS",
    "FilterResult",
    "LikelihoodEvaluation",
    "PARAMETER_NAMES",
    "filter_states",
    "BEGEFit",
    "default_initial_guess",
    "estimate_bege",
)
__all__ = [*_MODERN, *_LEGACY, "__version__"]


def __getattr__(name):
    if name in _MODERN:
        module = import_module(".api", __name__)
    elif name in _LEGACY:
        module = import_module(".legacy.api", __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
