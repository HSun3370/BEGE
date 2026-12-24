"""Public plotting functions; Matplotlib is loaded only when a plot is requested."""

from .tsaplots import (
    COLORS,
    journal_rc,
    journal_style,
    plot_comparison,
    plot_paths,
    plot_series,
)

__all__ = [
    "COLORS",
    "journal_rc",
    "journal_style",
    "plot_comparison",
    "plot_paths",
    "plot_series",
]
