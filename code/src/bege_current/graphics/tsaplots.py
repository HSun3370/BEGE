"""Date-aware plots of fitted and fixed BEGE results.

Every function returns a Matplotlib ``Figure`` and leaves the global
Matplotlib style unchanged. Colors follow one rule: blue for a single
series and for the good-environment shape p, orange for the bad-environment
shape n, and
gray for observed data. Reference lines are dashed and labeled.
"""

import numpy as np
import pandas as pd

COLORS = {
    "blue": "#257de0",
    "orange": "#f47230",
    "observed": "#8f8f8f",
    "ink": "#191919",
    "muted": "#666666",
    "grid": "#e7e7e7",
    "axis": "#c2c2c2",
    # Names used by earlier versions.
    "primary": "#257de0",
    "secondary": "#f47230",
    "purple": "#257de0",
    "text": "#191919",
}
DEFAULT_COLUMNS = (
    "mean",
    "variance",
    "shapes",
    "skewness",
    "kurtosis",
    "standardized_residual",
)
SPECIAL = ("mean", "shapes", "volatility_fit")
TITLES = {
    "mean": "Observed series and conditional mean",
    "shapes": "Gamma shapes pₜ and nₜ",
    "p": "Good-environment shape pₜ",
    "n": "Bad-environment shape nₜ",
    "variance": "Conditional variance Vₜ",
    "volatility": "Conditional volatility",
    "volatility_fit": "Conditional volatility and absolute innovations",
    "skewness": "Conditional skewness Sₜ",
    "kurtosis": "Conditional kurtosis Kₜ",
    "excess_kurtosis": "Conditional excess kurtosis",
    "residual": "Innovations",
    "standardized_residual": "Standardized innovations",
    "positive_variance": "Good-environment variance σₚ²pₜ",
    "negative_variance": "Bad-environment variance σₙ²nₜ",
    "log_density": "Log density",
}
REFERENCES = {
    "skewness": (0.0, "Symmetric = 0"),
    "kurtosis": (3.0, "Normal = 3"),
    "excess_kurtosis": (0.0, "Normal = 0"),
}
SUBTITLES = {
    "variance": "Variance of the next surprise, given the past",
    "volatility": "Square root of the conditional variance",
    "skewness": "Dashed line: symmetric distribution, 0",
    "kurtosis": "Dashed line: normal distribution, 3",
    "excess_kurtosis": "Dashed line: normal distribution, 0",
    "p": "Shape of the good-environment gamma shock",
    "n": "Shape of the bad-environment gamma shock",
    "residual": "Observed value minus conditional mean",
    "standardized_residual": "Innovation over conditional volatility; dashed lines at ±2",
    "positive_variance": "Variance contributed by the good-environment shock",
    "negative_variance": "Variance contributed by the bad-environment shock",
    "log_density": "Contribution to the log likelihood",
}
POSITIVE = (
    "variance",
    "volatility",
    "positive_variance",
    "negative_variance",
    "volatility_fit",
)
NEEDLES = ("residual", "standardized_residual")


def _fonts():
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    preferred = ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans"]
    return [f for f in preferred if f in available] + ["DejaVu Sans"]


def _style():
    return {
        "font.family": _fonts(),
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": COLORS["ink"],
        "axes.labelsize": 8.5,
        "axes.labelcolor": COLORS["muted"],
        "axes.edgecolor": COLORS["axis"],
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.color": COLORS["muted"],
        "ytick.color": COLORS["muted"],
        "text.color": COLORS["ink"],
        "legend.fontsize": 8.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
    }


def _status(result):
    if result.optimizer_result is None:
        return "Fixed coefficients"
    return "Optimizer converged" if result.converged else "Convergence unconfirmed"


def _sample_text(paths, index, dates, is_date):
    n = len(paths)
    if isinstance(index, pd.PeriodIndex):
        return f"{index[0]} – {index[-1]} · {n:,} observations"
    if is_date:
        return f"{dates[0]:%Y-%m-%d} – {dates[-1]:%Y-%m-%d} · {n:,} observations"
    return f"{n:,} observations"


def _end_label(ax, x, y, color, text):
    """Mark the last point with a ringed dot and its value."""
    ax.scatter(
        [x], [y], s=22, color=color, edgecolors="white", linewidths=1.3, zorder=5
    )
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        ha="left",
        fontsize=8.5,
        color=COLORS["ink"],
        annotation_clip=False,
    )


def _format_value(value):
    magnitude = abs(value)
    if magnitude == 0:
        return "0"
    if magnitude >= 100:
        return f"{value:,.0f}"
    if magnitude >= 1:
        return f"{value:.2f}"
    digits = min(6, 1 - int(np.floor(np.log10(magnitude))))
    return f"{value:.{digits}f}"


def _reference(ax, level):
    ax.axhline(level, color=COLORS["muted"], lw=1.1, linestyle=(0, (6, 4)), zorder=2)


def _ylabel(column, units):
    if not units:
        return ""
    if column in ("mean", "observed", "residual", "volatility", "volatility_fit"):
        return str(units)
    if column in ("variance", "positive_variance", "negative_variance"):
        return f"({units})²"
    return ""


def _draw(ax, column, dates, paths):
    x = dates
    if column == "mean":
        ax.plot(x, paths.observed, color=COLORS["observed"], lw=1.1, label="Observed")
        ax.plot(
            x, paths["mean"], color=COLORS["blue"], lw=1.6, label="Conditional mean"
        )
        return True
    if column == "shapes":
        ax.plot(x, paths.p, color=COLORS["blue"], lw=1.6, label="p, good environment")
        ax.plot(x, paths.n, color=COLORS["orange"], lw=1.6, label="n, bad environment")
        p_end, n_end = float(paths.p.iloc[-1]), float(paths.n.iloc[-1])
        low, high = (
            np.nanmin(paths[["p", "n"]].to_numpy()),
            np.nanmax(paths[["p", "n"]].to_numpy()),
        )
        apart = abs(p_end - n_end) > 0.12 * max(high - low, 1e-12)
        for value, color, name in (
            (p_end, COLORS["blue"], "p"),
            (n_end, COLORS["orange"], "n"),
        ):
            _end_label(
                ax,
                x[-1],
                value,
                color,
                f"{name} {_format_value(value)}" if apart else "",
            )
        ax.set_ylim(bottom=0)
        return True
    if column == "volatility_fit":
        ax.plot(
            x,
            paths.volatility,
            color=COLORS["blue"],
            lw=1.6,
            label="Conditional volatility",
            zorder=3,
        )
        ax.scatter(
            x,
            np.abs(paths.residual),
            s=9,
            color=COLORS["observed"],
            alpha=0.6,
            linewidths=0,
            label="|Innovation|",
            zorder=2,
        )
        ax.fill_between(
            x, 0, paths.volatility.to_numpy(), color=COLORS["blue"], alpha=0.08, lw=0
        )
        ax.set_ylim(bottom=0)
        return True
    values = paths[column]
    color = COLORS["orange"] if column == "n" else COLORS["blue"]
    if column in NEEDLES:
        ax.vlines(x, 0, values.to_numpy(), color=color, lw=0.9, alpha=0.75, zorder=3)
        ax.axhline(0, color=COLORS["axis"], lw=0.8, zorder=2, label="_baseline")
        if column == "standardized_residual":
            for level in (-2, 2):
                _reference(ax, level)
        return False
    ax.plot(x, values, color=color, lw=1.6, zorder=3)
    if column in POSITIVE:
        ax.fill_between(x, 0, values.to_numpy(), color=color, alpha=0.08, lw=0)
        ax.set_ylim(bottom=0)
    if column in REFERENCES:
        _reference(ax, REFERENCES[column][0])
    _end_label(
        ax, x[-1], float(values.iloc[-1]), color, _format_value(float(values.iloc[-1]))
    )
    return False


def plot_paths(
    result,
    columns=None,
    *,
    ncols=2,
    figsize=None,
    title=None,
    units=None,
    start=None,
    end=None,
):
    """Plot conditional paths of a result and return the Figure.

    Parameters
    ----------
    result : BEGEResult
        A fitted or fixed result.
    columns : str or list of str, optional
        Columns of ``result.paths``, or the comparison panels ``"mean"``
        (observations and conditional mean), ``"shapes"`` (p and n) and
        ``"volatility_fit"`` (volatility and absolute innovations).
    ncols : int
        Panels per row.
    figsize : (width, height), optional
        Figure size in inches.
    title : str, optional
        Figure heading; defaults to the variable and volatility model.
    units : str, optional
        Observation units for axis labels, such as ``"pp"``. Data are not
        rescaled.
    start, end : label, optional
        Inclusive range of the original index to show.
    """
    import matplotlib.pyplot as plt
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
    from matplotlib.ticker import MaxNLocator

    columns = DEFAULT_COLUMNS if columns is None else columns
    columns = [columns] if isinstance(columns, str) else list(columns)
    if not columns or any(c not in result.paths and c not in SPECIAL for c in columns):
        raise ValueError(
            "columns must contain path names (or 'mean', 'shapes', 'volatility_fit')"
        )
    if isinstance(ncols, bool) or not isinstance(ncols, int) or ncols < 1:
        raise ValueError("ncols must be a positive integer")
    paths = result.paths.loc[start:end]
    if paths.empty:
        raise ValueError("The selected date range contains no observations")
    index = paths.index
    dates = index.to_timestamp() if isinstance(index, pd.PeriodIndex) else index
    is_date = isinstance(dates, pd.DatetimeIndex)
    ncols = min(ncols, len(columns))
    nrows = (len(columns) + ncols - 1) // ncols
    if figsize is None:
        width = 11.0 if ncols > 1 else 9.5
        height = (2.6 if len(columns) > 1 else 3.3) * nrows + 0.75
        figsize = (width, height)
    header_inches = 0.62
    with plt.rc_context(_style()):
        fig = plt.figure(figsize=figsize, layout="constrained")
        fig.get_layout_engine().set(h_pad=0.06, hspace=0.07, w_pad=0.06, wspace=0.06)
        header, body = fig.subfigures(
            2, 1, height_ratios=[header_inches, max(figsize[1] - header_inches, 0.5)]
        )
        model = result.model
        heading = title or f"{model.endog_name} · {model.volatility.name}"
        header.text(
            0.012,
            0.88,
            heading,
            fontsize=14,
            fontweight="bold",
            color=COLORS["ink"],
            va="top",
        )
        header.text(
            0.012,
            0.34,
            f"{_sample_text(paths, index, dates, is_date)} · {_status(result)}",
            fontsize=9.5,
            color=COLORS["muted"],
            va="top",
        )
        axes = body.subplots(nrows, ncols, sharex=True, squeeze=False)
        for ax, column in zip(axes.flat, columns):
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.grid(axis="y", color=COLORS["grid"], linewidth=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(axis="both", length=0, pad=5)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            legend = _draw(ax, column, dates, paths)
            ax.set_title(
                TITLES.get(column, column.replace("_", " ").capitalize()),
                loc="left",
                pad=21,
            )
            ax.set_ylabel(_ylabel(column, units), labelpad=6)
            if legend:
                ax.legend(
                    loc="lower left",
                    bbox_to_anchor=(0.0, 1.0),
                    ncols=2,
                    frameon=False,
                    handlelength=1.4,
                    columnspacing=1.4,
                    borderaxespad=0.15,
                    borderpad=0.0,
                    handletextpad=0.5,
                    markerscale=1.6,
                    fontsize=8.5,
                    labelcolor=COLORS["muted"],
                )
            elif SUBTITLES.get(column):
                ax.annotate(
                    SUBTITLES[column],
                    xy=(0, 1),
                    xycoords="axes fraction",
                    xytext=(0, 5),
                    textcoords="offset points",
                    fontsize=8.5,
                    color=COLORS["muted"],
                    va="bottom",
                    ha="left",
                )
            try:
                ax.tick_params(labelfontfamily=_fonts())
            except (TypeError, ValueError):  # Matplotlib < 3.8
                pass
            low, high = ax.get_ylim()
            if column not in POSITIVE and column != "shapes":
                pad = 0.06 * (high - low)
                ax.set_ylim(low - pad, high + pad)
        for ax in list(axes.flat)[len(columns) :]:
            ax.remove()
        first = axes.flat[0]
        if is_date:
            locator = AutoDateLocator(minticks=4, maxticks=8)
            first.xaxis.set_major_locator(locator)
            first.xaxis.set_major_formatter(
                ConciseDateFormatter(locator, show_offset=False)
            )
            span = dates[-1] - dates[0]
            first.set_xlim(dates[0] - span * 0.01, dates[-1] + span * 0.07)
        else:
            positions = np.asarray(dates, dtype=float)
            span = positions[-1] - positions[0] if len(positions) > 1 else 1.0
            first.set_xlim(positions[0] - 0.01 * span, positions[-1] + 0.07 * span)
            first.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    return fig
