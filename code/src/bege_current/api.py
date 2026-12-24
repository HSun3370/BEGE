"""User-facing API: ``import bege_current.api as bg``.

Use ``bg.load_timeseries`` to read data, ``bg.BEGE`` for estimation and
``bg.bege_pdf`` or ``bg.bege_logpdf`` for density evaluation alone.
Related operations are also available in ``bg.tsa``, ``bg.distributions``,
``bg.datasets`` and ``bg.graphics``. Internal modules use direct imports.
"""

from . import datasets
from ._version import __version__
from .base.optimizer import DifferentialEvolution, MaximumLikelihood
from .distributions import api as distributions
from .distributions.api import (
    BEGEDistribution,
    DensityRouteTracker,
    bege_logpdf,
    bege_logpdf_with_partials,
    bege_moments,
    bege_pdf,
    bege_rvs,
    density_engine_info,
    log_hyperu_integral,
    log_hyperu_integral_derivatives,
)
from .graphics import api as graphics
from .graphics.api import journal_rc, journal_style, plot_comparison, plot_series
from .iolib.summary import EstimatesTable, ModelSpecification, ResultSummary
from .tsa import api as tsa
from .tsa.api import (
    BEGE,
    BEGEEGARCH,
    ARXMean,
    BadGoodBEGE,
    BEGEResult,
    ConstantBEGE,
    ConstantMean,
    ForecastMean,
    FullBEGE,
    InflationDeflationBEGE,
    MeanModel,
    ShapeProcess,
    SimulationResult,
    ZeroMean,
    compare_estimates,
    compare_moments,
    compare_results,
    describe,
    ljung_box,
    load_timeseries,
)

__all__ = [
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
    "datasets",
    "tsa",
    "distributions",
    "graphics",
    "journal_rc",
    "journal_style",
    "plot_comparison",
    "plot_series",
    "__version__",
]
