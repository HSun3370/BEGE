"""Date-aware plots of fitted and fixed BEGE results, styled as journal figures.

The figures follow the conventions of figures in economics and finance
journals: serif type with the model's symbols typeset, thin lines, axes on
the left and bottom with outward ticks, no grid, no fills, panel titles of
the form "Panel A: ...", and the figure title left to the caption. Colors
follow one rule: blue for a single series and for the good-environment
shape p, orange for the bad-environment shape n, gray for observed data and
reference lines.

Every function returns a Matplotlib ``Figure`` and leaves the global
Matplotlib style unchanged. The data behind every panel are columns of
``result.paths``, so any figure can be redrawn from them; ``journal_rc`` and
``journal_style`` apply the same style to figures of your own.
"""

from contextlib import contextmanager

import numpy as np
import pandas as pd

COLORS = {
    "blue": "#257de0",
    "orange": "#f47230",
    "observed": "#8f8f8f",
    "ink": "#191919",
    "muted": "#666666",
    "grid": "#e7e7e7",
    "axis": "#191919",
    "shade": "#e6e6e6",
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
    "mean": "Observations and conditional mean",
    "observed": "Observations",
    "shapes": r"Gamma shapes $p_t$ and $n_t$",
    "p": r"Good-environment shape $p_t$",
    "n": r"Bad-environment shape $n_t$",
    "variance": r"Conditional variance $V_t$",
    "volatility": r"Conditional volatility $\sqrt{V_t}$",
    "volatility_fit": r"Conditional volatility $\sqrt{V_t}$ and absolute innovations",
    "skewness": r"Conditional skewness $S_t$",
    "kurtosis": r"Conditional kurtosis $K_t$",
    "excess_kurtosis": r"Conditional excess kurtosis $K_t-3$",
    "residual": r"Innovations $u_t$",
    "standardized_residual": "Standardized innovations",
    "positive_variance": r"Good-environment variance $\sigma_p^2\,p_t$",
    "negative_variance": r"Bad-environment variance $\sigma_n^2\,n_t$",
    "log_density": "Log density",
}
# Reference level and the label printed beside it, right of the panel.
REFERENCES = {
    "skewness": (0.0, "symmetric"),
    "kurtosis": (3.0, "normal"),
    "excess_kurtosis": (0.0, "normal"),
}
POSITIVE = (
    "variance",
    "volatility",
    "positive_variance",
    "negative_variance",
    "volatility_fit",
)
NEEDLES = ("residual", "standardized_residual")


def _serif_fonts():
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    preferred = ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman"]
    return [f for f in preferred if f in available] + ["STIXGeneral", "DejaVu Serif"]


def journal_rc():
    """Matplotlib settings of the journal style, as a dict for ``rcParams``.

    ``plt.rcParams.update(bg.journal_rc())`` styles every later figure of a
    session; ``with bg.journal_style():`` styles the figures made inside
    the block.
    """
    from cycler import cycler

    ink = COLORS["ink"]
    return {
        # Concrete names, not "serif": a generic family is resolved when the
        # figure is drawn, which in a notebook is after the style is undone.
        "font.family": _serif_fonts(),
        "font.serif": _serif_fonts(),
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.titleweight": "normal",
        "axes.titlelocation": "left",
        "axes.titlepad": 7,
        "axes.titlecolor": ink,
        "axes.labelsize": 9,
        "axes.labelcolor": ink,
        "axes.edgecolor": ink,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.prop_cycle": cycler(
            color=[COLORS["blue"], COLORS["orange"], COLORS["observed"], ink]
        ),
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.color": ink,
        "ytick.color": ink,
        "text.color": ink,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "lines.linewidth": 1.0,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }


@contextmanager
def journal_style():
    """Context manager that draws the figures made inside it in the journal style.

    Show or save each figure inside the block, because Matplotlib reads some
    settings when a figure is drawn.
    """
    import matplotlib.pyplot as plt

    with plt.rc_context(journal_rc()):
        yield


def _style_axis(ax):
    """Fix fonts and ticks on the axis, so the look survives a later draw."""
    ink = COLORS["ink"]
    ax.tick_params(
        axis="both",
        which="both",
        direction="out",
        colors=ink,
        labelsize=8,
        width=0.6,
    )
    ax.tick_params(axis="both", which="major", length=3)
    try:
        ax.tick_params(labelfontfamily=_serif_fonts())
    except (TypeError, ValueError):  # Matplotlib < 3.8
        pass


def _reference(ax, level, label=None):
    ax.axhline(level, color=COLORS["observed"], lw=0.7, linestyle=(0, (4, 3)), zorder=2)
    if label:
        ax.annotate(
            label,
            xy=(1, level),
            xycoords=("axes fraction", "data"),
            xytext=(4, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=7.5,
            fontstyle="italic",
            color=COLORS["muted"],
            annotation_clip=False,
        )


def _ylabel(column, units):
    if not units:
        return ""
    if column in ("mean", "observed", "residual", "volatility", "volatility_fit"):
        return str(units)
    if column in ("variance", "positive_variance", "negative_variance"):
        return f"({units})²"
    return ""


def _draw(ax, column, dates, paths):
    """Draw one panel; return True when it needs a legend."""
    x = dates
    if column == "mean":
        ax.plot(x, paths.observed, color=COLORS["observed"], lw=0.8, label="Observed")
        ax.plot(
            x, paths["mean"], color=COLORS["blue"], lw=1.0, label="Conditional mean"
        )
        return True
    if column == "shapes":
        ax.plot(x, paths.p, color=COLORS["blue"], lw=1.0, label=r"$p_t$ (good)")
        ax.plot(x, paths.n, color=COLORS["orange"], lw=1.0, label=r"$n_t$ (bad)")
        ax.set_ylim(bottom=0)
        return True
    if column == "volatility_fit":
        ax.plot(
            x,
            paths.volatility,
            color=COLORS["blue"],
            lw=1.0,
            label=r"Conditional volatility $\sqrt{V_t}$",
            zorder=3,
        )
        ax.scatter(
            x,
            np.abs(paths.residual),
            s=5,
            color=COLORS["observed"],
            alpha=0.8,
            linewidths=0,
            label=r"Absolute innovation $|u_t|$",
            zorder=2,
        )
        ax.set_ylim(bottom=0)
        return True
    values = paths[column]
    color = COLORS["orange"] if column in ("n", "negative_variance") else COLORS["blue"]
    if column in NEEDLES:
        ax.vlines(x, 0, values.to_numpy(), color=color, lw=0.6, zorder=3)
        ax.axhline(0, color=COLORS["ink"], lw=0.5, zorder=2, label="_baseline")
        if column == "standardized_residual":
            for level in (-2, 2):
                _reference(ax, level, f"{level:+d}".replace("-", "\u2212"))
        return False
    ax.plot(x, values, color=color, lw=1.0, zorder=3)
    if column in POSITIVE:
        ax.set_ylim(bottom=0)
    if column in REFERENCES:
        _reference(ax, *REFERENCES[column])
    return False


def _periods(shade, index):
    """Return (start, end) timestamps of the periods to shade."""
    if shade is None:
        return []
    if isinstance(shade, pd.DataFrame):
        pairs = list(shade.iloc[:, :2].itertuples(index=False, name=None))
    else:
        pairs = list(shade)
    out = []
    for start, end in pairs:
        start = pd.Period(start) if isinstance(start, str) else start
        end = pd.Period(end) if isinstance(end, str) else end
        lo = start.start_time if isinstance(start, pd.Period) else pd.Timestamp(start)
        hi = end.end_time if isinstance(end, pd.Period) else pd.Timestamp(end)
        out.append((lo, hi))
    return out


def _date_axis(ax, dates):
    from matplotlib.dates import (
        AutoDateLocator,
        ConciseDateFormatter,
        DateFormatter,
        YearLocator,
    )

    years = (dates[-1] - dates[0]).days / 365.25
    if years >= 5:
        base = next(
            b for b, span in ((20, 80), (10, 30), (5, 12), (2, 0)) if years >= span
        )
        ax.xaxis.set_major_locator(YearLocator(base))
        ax.xaxis.set_major_formatter(DateFormatter("%Y"))
        ax.xaxis.set_minor_locator(YearLocator(max(base // 2, 1) if base > 2 else 1))
    else:
        locator = AutoDateLocator(minticks=4, maxticks=8)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(ConciseDateFormatter(locator, show_offset=False))
    pad = (dates[-1] - dates[0]) * 0.01
    ax.set_xlim(dates[0] - pad, dates[-1] + pad)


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
    shade=None,
    panel_labels=None,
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
        Figure size in inches; the default is 6.5 inches wide, the text width
        of a journal page.
    title : str, optional
        Figure title. None by default: in a paper the caption carries it.
    units : str, optional
        Observation units for axis labels, such as ``"pp"``. Data are not
        rescaled.
    start, end : label, optional
        Inclusive range of the original index to show.
    shade : sequence of (start, end) pairs or DataFrame, optional
        Periods to shade in every panel, such as recessions; the first two
        columns of a DataFrame are read as start and end.
        ``bg.datasets.nber_recessions()`` returns the US business-cycle
        contractions.
    panel_labels : bool, optional
        Prefix panel titles with "Panel A:", "Panel B:" and so on. Default:
        when there is more than one panel.
    """
    import matplotlib.pyplot as plt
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
    periods = _periods(shade, index) if is_date else []
    ncols = min(ncols, len(columns))
    nrows = (len(columns) + ncols - 1) // ncols
    if figsize is None:
        height = (1.85 if ncols > 1 else 1.75) * nrows if len(columns) > 1 else 2.4
        figsize = (6.5, height + 0.25)
    labels = len(columns) > 1 if panel_labels is None else bool(panel_labels)
    with plt.rc_context(journal_rc()):
        fig = plt.figure(figsize=figsize, layout="constrained")
        fig.get_layout_engine().set(h_pad=0.05, hspace=0.06, w_pad=0.05, wspace=0.05)
        if title:
            fig.suptitle(title, x=0.01, ha="left", fontsize=10.5)
        axes = fig.subplots(nrows, ncols, sharex=True, squeeze=False)
        for number, (ax, column) in enumerate(zip(axes.flat, columns)):
            for lo, hi in periods:
                if hi >= dates[0] and lo <= dates[-1]:
                    ax.axvspan(
                        max(lo, dates[0]),
                        min(hi, dates[-1]),
                        color=COLORS["shade"],
                        lw=0,
                        zorder=0,
                    )
            legend = _draw(ax, column, dates, paths)
            legend_columns = 2 if ncols == 1 else 1
            heading = TITLES.get(column, column.replace("_", " ").capitalize())
            if labels:
                heading = f"Panel {chr(65 + number)}: {heading}"
            ax.set_title(heading)
            ax.set_ylabel(_ylabel(column, units))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            _style_axis(ax)
            if legend:
                ax.legend(
                    loc="upper left",
                    ncols=legend_columns,
                    frameon=False,
                    handlelength=1.6,
                    columnspacing=1.2,
                    borderaxespad=0.2,
                    handletextpad=0.5,
                    markerscale=1.8,
                    fontsize=8,
                )
            low, high = ax.get_ylim()
            room = (
                (0.16 if legend_columns == 2 else 0.24) * (high - low)
                if legend
                else 0.0
            )
            if column in POSITIVE or column == "shapes":
                ax.set_ylim(top=high + room)
            else:
                pad = 0.06 * (high - low)
                ax.set_ylim(low - pad, high + pad + room)
        for ax in list(axes.flat)[len(columns) :]:
            ax.remove()
        first = axes.flat[0]
        if is_date:
            _date_axis(first, dates)
        else:
            positions = np.asarray(dates, dtype=float)
            span = positions[-1] - positions[0] if len(positions) > 1 else 1.0
            first.set_xlim(positions[0] - 0.01 * span, positions[-1] + 0.01 * span)
            first.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    return fig


# Line styles that stay distinct in grayscale: the first series is emphasized.
SERIES_STYLES = (
    {"color": COLORS["blue"], "lw": 1.25, "linestyle": "-"},
    {"color": COLORS["orange"], "lw": 0.95, "linestyle": "-"},
    {"color": COLORS["ink"], "lw": 0.85, "linestyle": (0, (4, 1.6))},
    {"color": COLORS["observed"], "lw": 0.85, "linestyle": "-"},
    {"color": COLORS["ink"], "lw": 0.9, "linestyle": (0, (1, 1.4))},
    {"color": COLORS["orange"], "lw": 0.85, "linestyle": (0, (4, 1.6))},
)


def _shade(ax, periods, dates):
    for lo, hi in periods:
        if hi >= dates[0] and lo <= dates[-1]:
            ax.axvspan(
                max(lo, dates[0]),
                min(hi, dates[-1]),
                color=COLORS["shade"],
                lw=0,
                zorder=0,
            )


def _legend(target, handles, labels, ncols):
    return target.legend(
        handles,
        labels,
        loc="outside upper left" if hasattr(target, "subfigs") else "upper left",
        ncols=ncols,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.4,
        borderaxespad=0.2,
        handletextpad=0.5,
        fontsize=8,
    )


def plot_comparison(
    results,
    columns=("variance", "skewness", "kurtosis"),
    *,
    figsize=None,
    title=None,
    units=None,
    start=None,
    end=None,
    shade=None,
    panel_labels=None,
):
    """Plot conditional paths of several results in one figure, one panel per path.

    Parameters
    ----------
    results : dict
        Model name -> result, in legend order. The first is drawn in a
        thicker blue line; the others in styles that stay distinct in print.
    columns : str or list of str
        Columns of ``result.paths``; default the conditional variance,
        skewness and kurtosis.
    figsize, title, units, start, end, shade, panel_labels
        As in ``plot_paths``.

    Returns
    -------
    Figure
        Panels stacked vertically with one legend above them. The data are
        the columns of each ``result.paths``.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    if not results:
        raise ValueError("No results to plot")
    columns = [columns] if isinstance(columns, str) else list(columns)
    names = list(results)
    if not columns or any(c not in results[n].paths for n in names for c in columns):
        raise ValueError("columns must be columns of every result's paths")
    paths = {n: results[n].paths.loc[start:end] for n in names}
    index = paths[names[0]].index
    if index.empty:
        raise ValueError("The selected date range contains no observations")
    dates = index.to_timestamp() if isinstance(index, pd.PeriodIndex) else index
    is_date = isinstance(dates, pd.DatetimeIndex)
    periods = _periods(shade, index) if is_date else []
    if figsize is None:
        figsize = (6.5, 1.75 * len(columns) + 0.5)
    labels = len(columns) > 1 if panel_labels is None else bool(panel_labels)
    with plt.rc_context(journal_rc()):
        fig = plt.figure(figsize=figsize, layout="constrained")
        fig.get_layout_engine().set(h_pad=0.05, hspace=0.06, w_pad=0.05)
        if title:
            fig.suptitle(title, x=0.01, ha="left", fontsize=10.5)
        axes = fig.subplots(len(columns), 1, sharex=True, squeeze=False)[:, 0]
        handles = []
        for number, (ax, column) in enumerate(zip(axes, columns)):
            _shade(ax, periods, dates)
            for i, name in enumerate(names):
                style = SERIES_STYLES[i % len(SERIES_STYLES)]
                values = paths[name][column].reindex(index)
                (line,) = ax.plot(
                    dates, values, zorder=4 if i == 0 else 3, label=name, **style
                )
                if number == 0:
                    handles.append(line)
            if column in REFERENCES:
                _reference(ax, *REFERENCES[column])
            heading = TITLES.get(column, column.replace("_", " ").capitalize())
            if labels:
                heading = f"Panel {chr(65 + number)}: {heading}"
            ax.set_title(heading)
            ax.set_ylabel(_ylabel(column, units))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            _style_axis(ax)
            low, high = ax.get_ylim()
            if column in POSITIVE:
                ax.set_ylim(bottom=0, top=high)
            else:
                pad = 0.06 * (high - low)
                ax.set_ylim(low - pad, high + pad)
        _legend(fig, handles, names, ncols=min(len(names), 5))
        if is_date:
            _date_axis(axes[0], dates)
    return fig


def plot_series(
    data,
    columns=None,
    *,
    labels=None,
    figsize=(6.5, 2.4),
    title=None,
    units=None,
    start=None,
    end=None,
    shade=None,
    zero_line=True,
):
    """Plot observed time series in one panel, in the style of the result plots.

    Parameters
    ----------
    data : Series or DataFrame
        Series with a date or period index, such as the data passed to
        ``BEGE``.
    columns : list of str, optional
        Columns to plot; default all.
    labels : dict or list, optional
        Legend labels for the columns.
    figsize, title, units, start, end, shade
        As in ``plot_paths``; ``units`` labels the vertical axis.
    zero_line : bool, default True
        Draw a reference line at zero when the data cross it.

    Returns
    -------
    Figure
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    frame = data.to_frame() if isinstance(data, pd.Series) else data
    columns = list(frame.columns) if columns is None else list(columns)
    frame = frame.loc[start:end, columns]
    if frame.empty:
        raise ValueError("The selected date range contains no observations")
    if isinstance(labels, dict):
        names = [labels.get(c, c) for c in columns]
    elif labels is not None:
        names = list(labels)
    else:
        names = [str(c) for c in columns]
    index = frame.index
    dates = index.to_timestamp() if isinstance(index, pd.PeriodIndex) else index
    is_date = isinstance(dates, pd.DatetimeIndex)
    styles = (
        {"color": COLORS["blue"], "lw": 1.0},
        {"color": COLORS["orange"], "lw": 1.0},
        {"color": COLORS["ink"], "lw": 0.85, "linestyle": (0, (4, 1.6))},
        {"color": COLORS["observed"], "lw": 1.0},
    )
    with plt.rc_context(journal_rc()):
        fig, ax = plt.subplots(figsize=figsize, layout="constrained")
        if title:
            fig.suptitle(title, x=0.01, ha="left", fontsize=10.5)
        if is_date:
            _shade(ax, _periods(shade, index), dates)
        for i, (column, name) in enumerate(zip(columns, names)):
            ax.plot(
                dates, frame[column], label=name, zorder=3, **styles[i % len(styles)]
            )
        values = frame.to_numpy(dtype=float)
        if zero_line and np.nanmin(values) < 0 < np.nanmax(values):
            ax.axhline(0, color=COLORS["ink"], lw=0.5, zorder=2)
        ax.set_ylabel(str(units) if units else "")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        _style_axis(ax)
        if len(columns) > 1:
            ax.legend(
                loc="upper right",
                ncols=len(columns),
                frameon=False,
                handlelength=1.8,
                columnspacing=1.2,
                fontsize=8,
            )
            low, high = ax.get_ylim()
            ax.set_ylim(low, high + 0.14 * (high - low))
        if is_date:
            _date_axis(ax, dates)
    return fig
