"""Load and index time-series data, following statsmodels conventions.

A BEGE model needs an ordered series. These helpers turn a file, a
DataFrame or a NumPy array into a pandas object with a time index. The
options mirror statsmodels time-series models: ``dates`` supplies the time
stamps of array data and ``freq`` names the observation frequency.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# statsmodels accepts these pandas aliases. Period aliases avoid the
# month-end and quarter-end spellings that changed in pandas 2.2.
_PERIOD_ALIASES = {
    "A": "Y",
    "Y": "Y",
    "AS": "Y",
    "YS": "Y",
    "Q": "Q",
    "QS": "Q",
    "QE": "Q",
    "M": "M",
    "MS": "M",
    "ME": "M",
}
FREQUENCY_NAMES = {
    "Y": "Annual",
    "A": "Annual",
    "Q": "Quarterly",
    "M": "Monthly",
    "W": "Weekly",
    "D": "Daily",
    "B": "Business daily",
    "C": "Business daily",
    "H": "Hourly",
}
_DATE_COLUMNS = ("date", "time", "period", "quarter", "month", "year", "datetime")


def _period_alias(freq):
    """Return the period frequency for monthly, quarterly or annual data."""
    if freq is None:
        return None
    base = str(freq).upper().split("-")[0]
    return _PERIOD_ALIASES.get(base)


def frequency_name(index):
    """Describe the frequency of an index in words, for summaries and plots."""
    freq = getattr(index, "freqstr", None)
    if freq is None and isinstance(index, pd.DatetimeIndex) and len(index) > 2:
        freq = pd.infer_freq(index)
    if freq is None:
        return "Not specified" if not isinstance(index, pd.RangeIndex) else "None"
    base = freq.upper().split("-")[0].rstrip("SE")
    base = "".join(c for c in base if not c.isdigit()) or base
    return FREQUENCY_NAMES.get(base, freq)


def _to_index(values, freq=None):
    """Parse labels such as 1969Q2, 1969-04-01 or 1969 into a time index."""
    period = _period_alias(freq)
    if isinstance(values, (pd.PeriodIndex, pd.DatetimeIndex)):
        index = values
    else:
        values = pd.Index(values)
        if period is not None:
            try:
                return pd.PeriodIndex(values.astype(str), freq=period)
            except (ValueError, TypeError):
                pass
        if pd.api.types.is_integer_dtype(values) and values.min() > 999:
            # Plain years are annual periods unless a finer frequency is given.
            return pd.PeriodIndex(values.astype(str), freq=period or "Y")
        index = pd.DatetimeIndex(pd.to_datetime(values.astype(str)))
    if isinstance(index, pd.PeriodIndex):
        return index.asfreq(period) if period and index.freqstr[0] != period else index
    if period is None and freq is None and len(index) > 2:
        period = _period_alias(pd.infer_freq(index))
    if period is not None:
        return index.to_period(period)
    if freq is not None:
        try:
            return pd.DatetimeIndex(index, freq=freq)
        except ValueError:
            # Trading calendars have holidays. Keep the observed dates.
            return index
    return index


def set_time_index(obj, dates=None, freq=None, first_date=None):
    """Return a copy of a Series or DataFrame with a time index.

    Parameters
    ----------
    obj : Series, DataFrame or array-like
        Observations in time order.
    dates : array-like, optional
        One time stamp per observation, as in statsmodels.
    freq : str, optional
        pandas frequency alias: ``"Y"`` (or ``"A"``), ``"Q"``, ``"M"``,
        ``"W"``, ``"D"`` or ``"B"``. Monthly, quarterly and annual data
        receive a ``PeriodIndex``; other frequencies keep their dates.
    first_date : str, optional
        Label of the first observation, such as ``"1969Q2"``. Together
        with ``freq``, it creates a regular index when no dates exist.
    """
    if not isinstance(obj, (pd.Series, pd.DataFrame)):
        values = np.asarray(obj, dtype=float)
        obj = pd.DataFrame(values) if values.ndim == 2 else pd.Series(values)
    obj = obj.copy()
    if dates is not None and first_date is not None:
        raise ValueError("Supply dates or first_date, not both")
    if first_date is not None:
        if freq is None:
            raise ValueError("first_date requires freq, for example freq='Q'")
        period = _period_alias(freq)
        obj.index = (
            pd.period_range(first_date, periods=len(obj), freq=period)
            if period
            else pd.date_range(first_date, periods=len(obj), freq=freq)
        )
        return obj
    if dates is not None:
        if len(dates) != len(obj):
            raise ValueError("dates must contain one entry per observation")
        obj.index = _to_index(dates, freq)
    elif freq is not None or isinstance(obj.index, (pd.DatetimeIndex, pd.PeriodIndex)):
        if isinstance(obj.index, pd.RangeIndex):
            raise ValueError(
                "freq needs time stamps: pass dates=..., first_date=... or a "
                "time-indexed Series"
            )
        obj.index = _to_index(obj.index, freq)
    if obj.index.has_duplicates:
        raise ValueError("Time index has duplicate labels")
    return obj


def load_timeseries(
    source,
    *,
    date=None,
    freq=None,
    first_date=None,
    columns=None,
    start=None,
    end=None,
    **read_options,
):
    """Read a time series from a file or DataFrame and index it by date.

    Parameters
    ----------
    source : str, Path, DataFrame or Series
        A CSV, TXT, Excel or Parquet file, or an existing pandas object.
    date : str, optional
        Column with dates or periods, such as ``"Date"``. If omitted, an
        existing time index is kept, or a column named date, time, period,
        quarter, month or year is used.
    freq : str, optional
        Observation frequency, as in statsmodels: ``"Q"`` quarterly,
        ``"M"`` monthly, ``"Y"`` annual, ``"W"`` weekly, ``"D"`` daily or
        ``"B"`` business daily. Inferred from regular dates if omitted.
    first_date : str, optional
        First period when the file has no date column, such as ``"1969Q2"``.
    columns : list of str, optional
        Keep only these columns.
    start, end : label, optional
        Keep observations from ``start`` to ``end``, inclusive.
    **read_options
        Passed to ``pandas.read_csv``, ``read_excel`` or ``read_parquet``.

    Returns
    -------
    DataFrame
        Sorted observations with a ``PeriodIndex`` (monthly, quarterly,
        annual) or a ``DatetimeIndex`` (other frequencies).
    """
    if isinstance(source, pd.Series):
        frame = source.to_frame()
    elif isinstance(source, pd.DataFrame):
        frame = source.copy()
    else:
        path = Path(source)
        suffix = path.suffix.lower()
        if suffix in (".xlsx", ".xls"):
            frame = pd.read_excel(path, **read_options)
        elif suffix == ".parquet":
            frame = pd.read_parquet(path, **read_options)
        else:
            frame = pd.read_csv(path, **read_options)
    if date is None and not isinstance(frame.index, (pd.DatetimeIndex, pd.PeriodIndex)):
        matches = [c for c in frame.columns if str(c).strip().lower() in _DATE_COLUMNS]
        date = matches[0] if matches else None
    if date is not None:
        if date not in frame.columns:
            raise ValueError(f"Date column {date!r} is not in the data")
        frame = frame.set_index(date)
        frame = set_time_index(frame, dates=frame.index, freq=freq)
    else:
        frame = set_time_index(frame, freq=freq, first_date=first_date)
    if not frame.index.is_monotonic_increasing:
        frame = frame.sort_index()
    if isinstance(frame.index, (pd.DatetimeIndex, pd.PeriodIndex)):
        frame.index.name = frame.index.name or "Date"
    if columns is not None:
        columns = [columns] if isinstance(columns, str) else list(columns)
        missing = [c for c in columns if c not in frame.columns]
        if missing:
            raise ValueError(f"Columns not found: {missing}")
        frame = frame[columns]
    if start is not None or end is not None:
        frame = frame.loc[start:end]
    return frame


__all__ = ["load_timeseries", "set_time_index", "frequency_name"]
