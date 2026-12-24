"""Bundled data: the quarterly inflation snapshot, a simulated monthly example and
US recession dates."""

import json
from importlib.resources import files

import numpy as np
import pandas as pd

from ..tsa.bege import BEGE
from ..tsa.mean import ARXMean, ForecastMean, ZeroMean


def file_path(name="quarterly_inflation.csv"):
    """Return the path of a bundled data file, for use with ``load_timeseries``."""
    path = files(__package__).joinpath(name)
    if not path.is_file():
        raise ValueError(f"No bundled data file named {name!r}")
    return str(path)


# US business-cycle peaks and troughs (months) from the NBER Business Cycle
# Dating Committee, https://www.nber.org/research/business-cycle-dating.
_NBER = [
    ("1926-10", "1927-11"),
    ("1929-08", "1933-03"),
    ("1937-05", "1938-06"),
    ("1945-02", "1945-10"),
    ("1948-11", "1949-10"),
    ("1953-07", "1954-05"),
    ("1957-08", "1958-04"),
    ("1960-04", "1961-02"),
    ("1969-12", "1970-11"),
    ("1973-11", "1975-03"),
    ("1980-01", "1980-07"),
    ("1981-07", "1982-11"),
    ("1990-07", "1991-03"),
    ("2001-03", "2001-11"),
    ("2007-12", "2009-06"),
    ("2020-02", "2020-04"),
]


def nber_recessions(freq="M"):
    """Return US recessions, peak to trough, as defined by the NBER.

    A DataFrame with columns ``peak`` and ``trough`` of monthly periods from
    1926 on; ``freq="Q"`` converts them to the quarters that contain them.
    Pass it to ``result.plot(..., shade=bg.datasets.nber_recessions())`` to
    shade recessions in every panel. Check the NBER chronology for dates
    announced after this release.
    """
    frame = pd.DataFrame(
        [(pd.Period(a, "M"), pd.Period(b, "M")) for a, b in _NBER],
        columns=["peak", "trough"],
    )
    if freq != "M":
        frame = frame.apply(lambda column: column.dt.asfreq(freq))
    return frame


def load_simulated_monthly():
    """Return the simulated monthly series ``y`` and predictor ``x``.

    1,200 months, 1926-01 to 2025-12, drawn from a Full BEGE-GJR model with
    an ARX mean in which ``x`` enters with one lag: a test case with known
    parameters, which ``simulated_parameters()`` returns.
    """
    frame = pd.read_csv(file_path("simulated_monthly.csv"))
    frame.index = pd.PeriodIndex(frame.pop("Date"), freq="M", name="Date")
    return frame


def simulated_parameters():
    """Return the parameters that generated ``simulated_monthly.csv``.

    Keys match ``parameter_names`` of
    ``BEGE(data, endog="y", exog="x", exog_lags=[1], lags=1, volatility="full")``.
    """
    meta = json.loads(files(__package__).joinpath("simulated_monthly.json").read_text())
    return dict(meta["parameters"])


def load_quarterly_inflation(presample=False):
    """Return quarterly US CPI inflation and the SPF predictor.

    By default, return the 230 quarters 1969Q2–2026Q3 of the 2026-10-20
    vintage, with precomputed lag columns. SPF is already the preceding
    survey's forecast for the target quarter.

    With ``presample=True``, also return 1968Q4 and 1969Q1, rebuilt from
    the lag columns, so that a model with up to two lags can create them
    itself and still estimate on 1969Q2–2026Q3 (pass ``start="1969Q2"``).
    SPF for 1968Q4 is not in the snapshot and is missing.
    """
    frame = pd.read_csv(file_path())
    frame.index = pd.PeriodIndex(frame.pop("Date"), freq="Q", name="Date")
    if not presample:
        return frame
    first = frame.index[0]
    earlier = pd.period_range(first - 2, first - 1, freq="Q", name="Date")
    pre = pd.DataFrame(np.nan, index=earlier, columns=frame.columns)
    pre.loc[first - 1, "Inflation"] = frame["Inflation_lag_1"].iloc[0]
    pre.loc[first - 2, "Inflation"] = frame["Inflation_lag_2"].iloc[0]
    pre.loc[first - 1, "Inflation_lag_1"] = frame["Inflation_lag_2"].iloc[0]
    pre.loc[first - 1, "SPF"] = frame["SPF_lag_1"].iloc[0]
    pre.loc[first - 1, "SPF_shock"] = (
        pre.loc[first - 1, "Inflation"] - pre.loc[first - 1, "SPF"]
    )
    return pd.concat([pre, frame])


def inflation_model(volatility="full", mean="ARX(1,1)"):
    """Construct one of the five specifications on a common inflation sample.

    Mean choices are Zero, Forecast (the source project's Constant),
    ARX(1,0), ARX(1,1), ARX(2,0), ARX(2,1), and ARX(2,2).
    """
    d = load_quarterly_inflation()
    if mean == "Zero":
        return BEGE(d.Inflation, volatility=volatility, mean=ZeroMean())
    if mean in ("Forecast", "Constant"):
        return BEGE(d.Inflation, volatility=volatility, mean=ForecastMean(), x=d.SPF)
    choices = {
        f"ARX({p},{q})": (p, q) for p, q in [(1, 0), (1, 1), (2, 0), (2, 1), (2, 2)]
    }
    if mean not in choices:
        raise ValueError("Unknown inflation mean specification")
    p, q = choices[mean]
    x = d[["SPF", "SPF_lag_1"][:q]] if q else None
    lagged = d[[f"Inflation_lag_{i + 1}" for i in range(p)]]
    return BEGE(d.Inflation, volatility=volatility, mean=ARXMean(p), x=x, lagged=lagged)


def archived_parameters(volatility="full", mean="ARX(1,1)"):
    """Return archived coefficients for evaluation or initialization, not a new fit."""
    table = json.loads(
        files(__package__).joinpath("archived_parameters.json").read_text()
    )
    return table[volatility][mean].copy()
