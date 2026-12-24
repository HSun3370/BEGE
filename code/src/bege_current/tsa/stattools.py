"""Descriptive statistics and serial-correlation tests for time series.

Both functions take a Series, a DataFrame (one row per column) or a dict of
Series (one row per entry), and return a DataFrame, so a data summary and a
residual check are one line each.
"""

import numpy as np
import pandas as pd
from scipy import stats


def _named_series(data):
    """Return a dict of name -> float Series without missing values."""
    if isinstance(data, pd.Series):
        items = {data.name if data.name is not None else "series": data}
    elif isinstance(data, pd.DataFrame):
        items = {name: data[name] for name in data.columns}
    elif isinstance(data, dict):
        items = {name: pd.Series(values) for name, values in data.items()}
    else:
        items = {"series": pd.Series(np.asarray(data, dtype=float).ravel())}
    if not items:
        raise ValueError("No series to describe")
    out = {}
    for name, series in items.items():
        values = pd.to_numeric(pd.Series(series), errors="coerce").dropna()
        if len(values) < 3:
            raise ValueError(f"{name!r} has fewer than three observations")
        out[name] = values.astype(float)
    return out


def describe(data):
    """Descriptive statistics of one or several time series.

    Parameters
    ----------
    data : Series, DataFrame or dict of Series
        The series to describe. Missing values are dropped series by series.

    Returns
    -------
    DataFrame
        One row per series: ``Obs.``, ``Mean``, ``Std. dev.``, ``Skewness``,
        ``Kurtosis`` (including 3, the normal value, from the bias-corrected
        excess kurtosis of pandas), ``AC(1)``, the first-order
        autocorrelation, and ``AC(1) of squares``, the first-order
        autocorrelation of squared deviations from the mean, a first sign
        of volatility clustering.
    """
    rows = {}
    for name, x in _named_series(data).items():
        squared = (x - x.mean()) ** 2
        rows[name] = {
            "Obs.": len(x),
            "Mean": x.mean(),
            "Std. dev.": x.std(),
            "Skewness": x.skew(),
            "Kurtosis": x.kurt() + 3,
            "AC(1)": x.autocorr(),
            "AC(1) of squares": squared.autocorr(),
        }
    table = pd.DataFrame(rows).T
    table["Obs."] = table["Obs."].astype(int)
    return table


def ljung_box(data, lags=12):
    """Ljung–Box test of no serial correlation up to ``lags``.

    The statistic is :math:`Q=T(T+2)\\sum_{k=1}^{m}\\hat\\rho_k^2/(T-k)`,
    compared with :math:`\\chi^2(m)` (Ljung and Box, 1978). Apply it to
    standardized residuals for the mean and to their squares for the
    variance; ``result.test_serial_correlation`` does both.

    Parameters
    ----------
    data : Series, DataFrame or dict of Series
        The series to test. Missing values are dropped series by series.
    lags : int, default 12
        Number of autocorrelations, m.

    Returns
    -------
    DataFrame
        One row per series with ``Q(m)``, ``df`` and ``p-value``.
    """
    if isinstance(lags, bool) or not isinstance(lags, (int, np.integer)) or lags < 1:
        raise ValueError("lags must be a positive integer")
    rows = {}
    for name, x in _named_series(data).items():
        T = len(x)
        if lags >= T:
            raise ValueError(f"lags must be smaller than the length of {name!r}")
        k = np.arange(1, lags + 1)
        rho = np.array([x.autocorr(j) for j in k])
        q = T * (T + 2) * np.sum(rho**2 / (T - k))
        rows[name] = {f"Q({lags})": q, "df": lags, "p-value": stats.chi2.sf(q, lags)}
    table = pd.DataFrame(rows).T
    table["df"] = table["df"].astype(int)
    return table
