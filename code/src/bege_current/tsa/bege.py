"""The BEGE time-series model: data, specification, estimation and simulation.

``BEGE`` combines a conditional mean, a shape process for the two gamma
shapes, and the BEGE density. Data handling follows statsmodels: pass a
DataFrame with ``endog`` and ``exog`` column names, or the series directly.
"""

import copy
import warnings
from collections.abc import Mapping
from numbers import Integral
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeResult

from ..base.optimizer import DifferentialEvolution, MaximumLikelihood, local_methods
from ..distributions.bege import BEGEDistribution
from ..iolib.summary import ModelSpecification
from ._symbols import symbol
from .data import frequency_name, set_time_index
from .mean import MEANS, ARXMean, ForecastMean, MeanModel
from .volatility import (
    INNOVATION,
    MOMENTS,
    FullBEGE,
    ShapeProcess,
    volatility_from_name,
)

_REJECT = 1e10  # finite, so finite-difference gradients stay usable near the boundary
_QUIET = (
    "delta_grad == 0.0",
    "Values in x were outside bounds",
    "Initial guess is not within the specified bounds",
)


def _is_names(value):
    if isinstance(value, str):
        return True
    return (
        isinstance(value, (list, tuple))
        and len(value) > 0
        and all(isinstance(v, str) for v in value)
    )


def _locate(index, label, side):
    """Position of a start (side='left') or end (side='right') label."""
    if isinstance(label, Integral) and not isinstance(index, pd.RangeIndex):
        if not isinstance(index, (pd.DatetimeIndex, pd.PeriodIndex)):
            return int(label)
    try:
        loc = index.get_loc(label)
    except (KeyError, TypeError, ValueError):
        loc = None
    if isinstance(loc, Integral):
        return int(loc)
    if isinstance(loc, slice):
        return loc.start if side == "left" else loc.stop - 1
    if loc is not None:
        positions = np.flatnonzero(loc)
        return int(positions[0] if side == "left" else positions[-1])
    if isinstance(index, pd.PeriodIndex):
        key = pd.Period(label, freq=index.freq)
    elif isinstance(index, pd.DatetimeIndex):
        key = pd.Timestamp(label)
    else:
        key = label
    position = int(index.searchsorted(key, side=side))
    return position if side == "left" else position - 1


class BEGE:
    """A BEGE time-series model: mean, shape process and BEGE density.

    Parameters
    ----------
    data : DataFrame, Series or array-like
        Observations. With a DataFrame, name the dependent variable in
        ``endog`` and any regressors in ``exog``. A Series or array is the
        dependent variable itself.
    volatility : str or ShapeProcess, default "full"
        ``"constant"``, ``"badgood"``, ``"inflationdeflation"``, ``"full"``
        (also ``"gjr"``) or ``"egarch"``, or a shape-process object.
    mean : str or MeanModel, default "constant"
        ``"zero"``, ``"constant"``, ``"AR"``, ``"ARX"`` or ``"forecast"``,
        or a mean object such as ``ARXMean(lags=[1, 4])``. Supplying
        ``lags`` or ``exog`` without ``mean`` selects an ARX mean.
    endog : str or array-like, optional
        Column of ``data`` to model, or the series when ``data`` is omitted.
    exog : str, list of str or array-like, optional
        Regressors: column names of ``data``, or aligned values. With
        ``mean="forecast"``, the known forecast of each observation.
    lags : int or sequence of int, optional
        AR lags: 4 includes lags 1 to 4 and [1, 4] selects two lags.
        AR and ARX means default to one lag.
    exog_lags : int, sequence or dict, optional
        Lags of the regressors, following statsmodels ``ARDL``: 1 includes
        lags 0 and 1, and [1] uses only the previous value. Default: the
        regressors enter as supplied.
    intercept : bool, default True
        Include an intercept in an AR or ARX mean.
    dates : array-like, optional
        Dates for array data, as in statsmodels.
    freq : str, optional
        Observation frequency, such as ``"Q"``, ``"M"``, ``"Y"`` or ``"D"``.
    missing : {"raise", "drop"}, default "raise"
        ``"drop"`` removes leading and trailing rows with missing values.
        Missing values inside the sample always raise an error, because
        dropping them would join non-adjacent periods.
    hold_back : int, optional
        Initial observations to exclude, as in statsmodels ``AutoReg``.
        Defaults to the largest lag. Use it to compare models with
        different lags on one sample.
    start, end : label, optional
        First and last observation of the estimation sample. Earlier rows
        still supply lagged values.
    x, lagged, distribution
        ``x`` is an older name for ``exog``. ``lagged`` supplies
        precomputed AR lags, which keeps the initial rows. ``distribution``
        replaces the default ``BEGEDistribution``.

    Notes
    -----
    Subclasses can change the model while reusing estimation and reporting.
    Declare additional coefficients in ``extra_parameters`` as
    ``{name: (lower, upper)}`` or ``{name: (lower, upper, start)}`` and
    override ``conditional_inputs``, which maps a parameter vector to the
    residuals, conditional means and shapes. Override ``equations`` to
    describe the new model in summaries.
    """

    extra_parameters = {}

    def __init__(
        self,
        data=None,
        volatility=None,
        mean=None,
        x=None,
        lagged=None,
        distribution=None,
        *,
        endog=None,
        exog=None,
        lags=None,
        exog_lags=None,
        intercept=None,
        dates=None,
        freq=None,
        missing="raise",
        hold_back=None,
        start=None,
        end=None,
        y=None,
    ):
        y_series, exog = self._resolve_data(data, y, endog, exog, x)
        if dates is not None or freq is not None:
            y_series = set_time_index(y_series, dates=dates, freq=freq)
            exog = self._align_dates(exog, y_series.index)
            lagged = self._align_dates(lagged, y_series.index)
        self._check_index(y_series)
        self.mean = self._resolve_mean(mean, lags, intercept, exog_lags, exog)
        self.volatility = self._resolve_volatility(volatility)
        self.distribution = (
            distribution if distribution is not None else BEGEDistribution()
        )
        for value in (exog, lagged):
            if isinstance(
                value, (pd.Series, pd.DataFrame)
            ) and not y_series.index.equals(value.index):
                raise ValueError("Regressor indices must exactly match y")
        if isinstance(self.mean, ForecastMean) and exog is not None:
            shape = np.shape(exog)
            if len(shape) == 2 and shape[1] != 1:
                raise ValueError("ForecastMean requires one forecast column")
        exog_frame = self._exog_frame(exog, y_series)
        exog_names = [] if exog_frame is None else list(exog_frame.columns)
        y_values = y_series.to_numpy(dtype=float)
        x_values = None if exog_frame is None else exog_frame.to_numpy(dtype=float)
        lagged_values = None if lagged is None else np.asarray(lagged, dtype=float)
        design, offset, names = self.mean.regressors(
            y_values, x_values, lagged_values, exog_names
        )
        design, offset = (
            np.asarray(design, dtype=float),
            np.asarray(offset, dtype=float),
        )
        if len(design) != len(y_values) or len(offset) != len(y_values):
            raise ValueError("The mean regressors must have one row per observation")
        first, last = self._sample(
            y_series.index,
            y_values,
            design,
            offset,
            self.mean.hold_back(exog_names, lagged),
            hold_back,
            start,
            end,
            missing,
        )
        rows = slice(first, last + 1)
        self.hold_back = first
        self.y = y_values[rows].copy()
        self.design = design[rows].copy()
        self.offset = offset[rows].copy()
        self.index = y_series.index[rows].copy()
        self._data = y_series.copy()
        self.exog_names = exog_names
        self.mean_names = list(names)
        self.nexog = 0 if isinstance(self.mean, ForecastMean) else len(exog_names)
        self._exog = (
            pd.DataFrame(index=self.index)
            if exog_frame is None
            else pd.DataFrame(
                exog_frame.to_numpy(dtype=float)[rows].copy(),
                index=self.index,
                columns=exog_names,
            )
        )
        self._k_mean = len(self.mean_names)
        self._k_extra = len(self.extra_parameters)
        self.parameter_names = (
            tuple(self.mean_names)
            + tuple(self.extra_parameters)
            + tuple(self.volatility.parameter_names)
        )
        if len(set(self.parameter_names)) != len(self.parameter_names):
            raise ValueError(f"Parameter names must be unique: {self.parameter_names}")

    # -- Construction helpers -------------------------------------------------

    @staticmethod
    def _resolve_data(data, y, endog, exog, x):
        if y is not None:
            if data is not None:
                raise ValueError("Supply observations as y or data, not both")
            data = y
        if x is not None:
            if exog is not None:
                raise ValueError("Supply regressors as x or exog, not both")
            exog = x
        if isinstance(data, pd.DataFrame):
            if endog is None:
                if data.shape[1] != 1:
                    raise ValueError(
                        "data has several columns; choose one series as the "
                        "dependent variable, for example endog="
                        f"{str(data.columns[0])!r}"
                    )
                series = data.iloc[:, 0]
            elif _is_names(endog) and isinstance(endog, str):
                if endog not in data.columns:
                    raise ValueError(f"endog {endog!r} is not a column of data")
                series = data[endog]
            else:
                raise ValueError(
                    "With a DataFrame, give endog as a column name, such as "
                    "endog='Inflation'"
                )
            if _is_names(exog):
                names = [exog] if isinstance(exog, str) else list(exog)
                missing = [n for n in names if n not in data.columns]
                if missing:
                    raise ValueError(f"exog columns not found in data: {missing}")
                exog = data[names]
        else:
            if data is not None and endog is not None:
                raise ValueError(
                    "Supply the dependent variable as data or endog, not both"
                )
            series = data if data is not None else endog
            if series is None:
                raise ValueError(
                    "Supply a time series: BEGE(data, endog='column') or BEGE(series)"
                )
            if isinstance(series, str):
                raise ValueError("endog names a column only when data is a DataFrame")
            if _is_names(exog):
                raise ValueError("exog names columns only when data is a DataFrame")
            if isinstance(series, pd.DataFrame):
                if series.shape[1] != 1:
                    raise ValueError("endog must contain one series")
                series = series.iloc[:, 0]
        if isinstance(series, pd.Series):
            if isinstance(series.index, pd.MultiIndex):
                raise ValueError(
                    "data must be one time series with a single-level index"
                )
            series = series.astype(float).copy()
        else:
            values = np.asarray(series, dtype=float)
            if values.ndim != 1:
                raise ValueError("data must contain one series")
            series = pd.Series(values.copy())
        if series.name is None:
            series.name = "y"
        if len(series) == 0:
            raise ValueError("data must be a nonempty series")
        return series, exog

    @staticmethod
    def _align_dates(value, index):
        if value is None:
            return None
        if isinstance(value, (pd.Series, pd.DataFrame)):
            if isinstance(value.index, (pd.DatetimeIndex, pd.PeriodIndex)):
                return value
            value = value.copy()
            value.index = index
            return value
        return value

    @staticmethod
    def _check_index(series):
        index = series.index
        if index.has_duplicates or index.hasnans or not index.is_monotonic_increasing:
            raise ValueError(
                "Time series index must be unique, increasing, and have no missing labels"
            )
        if isinstance(index, pd.PeriodIndex) and len(index) > 1:
            if not np.all(np.diff(index.asi8) == index.freq.n):
                raise ValueError(
                    "PeriodIndex has gaps; lags and shape recursions require "
                    "consecutive periods"
                )

    @staticmethod
    def _resolve_mean(mean, lags, intercept, exog_lags, exog):
        if isinstance(mean, MeanModel):
            if lags is not None or intercept is not None or exog_lags is not None:
                raise ValueError(
                    "Set lags, exog_lags and intercept on the mean component, "
                    "or use mean='ARX'"
                )
            return copy.deepcopy(mean)
        if mean is None:
            mean = "arx" if lags is not None or exog is not None else "constant"
            if mean == "arx" and lags is None:
                lags = 0
        if not isinstance(mean, str):
            raise ValueError(
                "mean must be a mean component or constant, zero, AR, ARX, forecast"
            )
        choice = mean.strip().lower()
        include_intercept = True if intercept is None else intercept
        if choice in ("ar", "arx"):
            if choice == "ar" and exog is not None:
                raise ValueError("Use mean='ARX' when supplying exog")
            return ARXMean(1 if lags is None else lags, include_intercept, exog_lags)
        if choice in MEANS:
            if lags is not None or intercept is not None or exog_lags is not None:
                raise ValueError(
                    "lags, exog_lags and intercept are options for mean='AR' or mean='ARX'"
                )
            if choice == "constant" and exog is not None:
                raise ValueError(
                    "Use mean='ARX', lags=0 to estimate external predictor coefficients"
                )
            return MEANS[choice]()
        raise ValueError("Unknown mean; choose constant, zero, AR, ARX, or forecast")

    @staticmethod
    def _resolve_volatility(volatility):
        if volatility is None:
            return FullBEGE()
        if isinstance(volatility, str):
            return volatility_from_name(volatility)
        if isinstance(volatility, type) and issubclass(volatility, ShapeProcess):
            return volatility()
        if not isinstance(volatility, ShapeProcess):
            raise ValueError("volatility must be a name or a ShapeProcess")
        return copy.deepcopy(volatility)

    @staticmethod
    def _exog_frame(exog, series):
        if exog is None:
            return None
        if isinstance(exog, pd.DataFrame):
            frame = exog.copy()
        elif isinstance(exog, pd.Series):
            frame = exog.to_frame(exog.name if exog.name is not None else "x1")
        else:
            values = np.asarray(exog, dtype=float)
            if values.ndim == 1:
                values = values[:, None]
            if values.ndim != 2:
                raise ValueError("exog must be one- or two-dimensional")
            frame = pd.DataFrame(
                values, columns=[f"x{i + 1}" for i in range(values.shape[1])]
            )
        if len(frame) != len(series):
            raise ValueError("x must have one row per observation")
        frame.columns = [str(c) for c in frame.columns]
        if len(set(frame.columns)) != frame.shape[1]:
            raise ValueError("Exogenous columns must have unique names")
        return frame.astype(float)

    @staticmethod
    def _sample(index, y, design, offset, required, hold_back, start, end, missing):
        n = len(y)
        if missing not in ("raise", "drop"):
            raise ValueError("missing must be 'raise' or 'drop'")
        if hold_back is not None and start is not None:
            raise ValueError("Supply hold_back or start, not both")
        first = required
        if hold_back is not None:
            if not isinstance(hold_back, Integral) or hold_back < required:
                raise ValueError(
                    f"hold_back must be an integer of at least {required}, the largest lag"
                )
            first = int(hold_back)
        if start is not None:
            position = _locate(index, start, "left")
            if position < required:
                raise ValueError(
                    f"start={start!r} leaves {position} earlier observations; "
                    f"the lags need {required}"
                )
            first = position
        last = n - 1 if end is None else min(_locate(index, end, "right"), n - 1)
        if first >= n:
            raise ValueError("Not enough observations for the mean lags")
        with np.errstate(invalid="ignore"):
            ok = (
                np.isfinite(y)
                & np.isfinite(offset)
                & (np.isfinite(design).all(axis=1) if design.shape[1] else True)
            )
        if missing == "drop":
            while first <= last and not ok[first]:
                first += 1
            while last >= first and not ok[last]:
                last -= 1
        if last < first:
            raise ValueError("The estimation sample contains no complete observations")
        bad = ~ok[first : last + 1]
        if bad.any():
            label = index[first + int(np.argmax(bad))]
            raise ValueError(
                f"The estimation sample has missing values at {label}. Handle missing "
                "values before constructing the model, or pass missing='drop' to "
                "trim them from the start and end of the sample"
            )
        return first, last

    # -- Data and specification -----------------------------------------------

    @property
    def data(self):
        """Original observed Series, including the initial AR observations (a copy)."""
        return self._data.copy()

    @property
    def endog(self):
        """Observed Series in the estimation sample."""
        return pd.Series(self.y.copy(), index=self.index, name=self._data.name)

    @property
    def exog(self):
        """Aligned external regressors in the estimation sample (a copy)."""
        return self._exog.copy()

    @property
    def nobs(self):
        """Number of observations used by the likelihood."""
        return len(self.y)

    @property
    def endog_name(self):
        return str(self._data.name)

    @property
    def freq(self):
        """Observation frequency in words, such as ``"Quarterly"``."""
        return frequency_name(self.index)

    @property
    def sample(self):
        """First and last labels of the estimation sample."""
        return self.index[0], self.index[-1]

    def _parameter_symbol_pairs(self):
        """(Unicode, LaTeX) symbols of every parameter, as the equations write them."""
        volatility = set(self.volatility.parameter_names)
        return {
            name: (
                self.volatility.parameter_symbol(name)
                if name in volatility
                else symbol(name)
            )
            for name in self.parameter_names
        }

    @property
    def parameter_symbols(self):
        """The parameters' symbols, such as ``φₚ⁺`` for ``phi_p_plus``.

        Use them to label tables of estimates in the notation of the printed
        specification, for example ``table.rename(index=model.parameter_symbols)``.
        """
        pairs = self._parameter_symbol_pairs()
        return pd.Series(
            {name: pair[0] for name, pair in pairs.items()}, name="Symbol", dtype=object
        )

    @property
    def mean_terms(self):
        """Map mathematical coefficient names to observed variables and AR lags."""
        labels = self.mean.terms(self.endog_name, self.exog_names)
        return pd.Series(labels, index=self.mean_names, name="Variable", dtype=object)

    @property
    def design_matrix(self):
        """Mean regressors, with coefficient names and estimation dates."""
        return pd.DataFrame(
            self.design.copy(), index=self.index, columns=self.mean_names
        )

    @property
    def mean_description(self):
        """Short mean label, such as ``ARX(1)``, for result headers."""
        n = len(self.mean_names) - int(self.mean.intercept) - self.mean.num_lags
        return self.mean.describe(max(n, 0))

    def equations(self):
        """Rows of (label, Unicode, LaTeX) that write out the model."""
        rows = list(
            self.mean.equation(self.endog_name, self.exog_names, self.mean_names)
        )
        rows.append(INNOVATION)
        rows += list(self.volatility.equations())
        rows += MOMENTS
        return rows

    @property
    def specification(self):
        """The model written in mathematics, printable and notebook-ready."""
        return ModelSpecification(
            f"{self.mean_description} mean · {self.volatility.name}", self.equations()
        )

    def __repr__(self):
        return (
            f"BEGE(endog={self.endog_name!r}, nobs={self.nobs}, "
            f"mean={self.mean_description!r}, exog={self.exog_names!r}, "
            f"volatility={self.volatility.name!r})"
        )

    def _parameter_list(self):
        """Each parameter's symbol with its name in code, such as ``ρ₁ (rho_1)``."""
        return ", ".join(
            symbol if symbol == name else f"{symbol} ({name})"
            for name, symbol in self.parameter_symbols.items()
        )

    def __str__(self):
        first, last = self.sample
        return (
            f"{self.specification}\n"
            f"Sample: {first} – {last} ({self.nobs} observations, {self.freq.lower()})\n"
            f"Parameters: {self._parameter_list()}"
        )

    def _repr_html_(self):
        first, last = self.sample
        note = (
            f"Sample {first} – {last}: {self.nobs} observations, "
            f"{self.freq.lower()}. Parameters: {self._parameter_list()}."
        )
        return self.specification.as_html(note)

    # -- Parameters -------------------------------------------------------------

    @property
    def num_params(self):
        return len(self.parameter_names)

    def split_params(self, params):
        """Split a parameter vector into mean, extra and volatility parts."""
        a = np.asarray(params, dtype=float)
        k, e = self._k_mean, self._k_extra
        return a[:k], dict(zip(self.extra_parameters, a[k : k + e])), a[k + e :]

    @property
    def bounds(self):
        """The parameter space: lower and upper limits for every parameter.

        Only the model's own restrictions appear here: positive scales,
        nonnegative shape intercepts and loadings, persistence in [0, 1] and
        the AR range implied by stationarity. Other limits are infinite. The
        cross-parameter restrictions are in ``constraints``.
        """
        k_exog = len(self.mean_names) - int(self.mean.intercept) - self.mean.num_lags
        extra = [tuple(map(float, v[:2])) for v in self.extra_parameters.values()]
        return (
            list(self.mean.bounds(self.y, max(k_exog, 0)))
            + extra
            + list(self.volatility.bounds)
        )

    def _parameters(self, parameters):
        if isinstance(parameters, (Mapping, pd.Series)):
            if set(parameters.keys()) != set(self.parameter_names):
                raise ValueError(
                    "Parameter names must exactly match model.parameter_names"
                )
            parameters = [parameters[k] for k in self.parameter_names]
        values = np.asarray(parameters, dtype=float)
        if values.shape != (self.num_params,) or not np.isfinite(values).all():
            raise ValueError("Invalid parameter vector")
        return values.copy()

    def _complete(self, parameters):
        """Fill a partial dict of starting values from the default start."""
        if isinstance(parameters, (Mapping, pd.Series)):
            unknown = set(parameters.keys()) - set(self.parameter_names)
            if unknown:
                raise ValueError(f"Unknown parameter names: {sorted(unknown)}")
            values = dict(zip(self.parameter_names, self.starting_values()))
            values.update({k: float(v) for k, v in parameters.items()})
            return self._parameters(values)
        return self._parameters(parameters)

    def constraints(self, parameters):
        """Stationarity and persistence restrictions; all must be positive."""
        m, _, v = self.split_params(parameters)
        return np.r_[self.mean.constraints(m), self.volatility.constraints(v)]

    def _ols(self):
        target = self.y - self.offset
        if not self.design.shape[1]:
            return np.empty(0), np.empty(0), target
        beta, *_ = np.linalg.lstsq(self.design, target, rcond=None)
        resid = target - self.design @ beta
        dof = max(len(target) - len(beta), 1)
        try:
            cov = resid @ resid / dof * np.linalg.inv(self.design.T @ self.design)
            se = np.sqrt(np.clip(np.diag(cov), 0, None))
        except np.linalg.LinAlgError:
            se = 0.1 * np.abs(beta) + 0.01
        return beta, se, resid

    def _stationary(self, beta):
        beta = np.array(beta, dtype=float)
        start = int(self.mean.intercept)
        stop = start + self.mean.num_lags
        for _ in range(60):
            if np.all(self.mean.constraints(beta) > 0):
                return beta
            beta[start:stop] *= 0.8
        beta[start:stop] = 0
        return beta

    def _extra_start(self):
        values = []
        for spec in self.extra_parameters.values():
            lo, hi = float(spec[0]), float(spec[1])
            values.append(float(spec[2]) if len(spec) > 2 else min(max(0.0, lo), hi))
        return np.array(values)

    def _clip(self, a):
        b = np.asarray(self.bounds, dtype=float)
        return np.clip(a, b[:, 0] + 1e-7, b[:, 1] - 1e-7)

    def starting_values(self):
        """Deterministic start: the least-squares mean and the center of the
        random-start region for the shape process.

        ``fit`` does not search from this point; it fills the parameters a
        partial ``start_params`` dict leaves out.
        """
        beta, _, resid = self._ols()
        beta = self._stationary(beta)
        resid = self.y - self.offset - self.design @ beta
        start = np.r_[beta, self._extra_start(), self.volatility.starting_values(resid)]
        return self._clip(start)

    def random_starts(self, n, seed=None):
        """Draw ``n`` random feasible starting vectors.

        Mean coefficients are drawn around least squares, using its standard
        errors, with AR coefficients shrunk until stationary. Shape
        processes draw long-run shapes between 0.3 and 6, a split of the
        least-squares variance between the two components, and total
        persistence between 0.3 and 0.99. Each draw satisfies every model
        restriction.
        """
        rng = np.random.default_rng(seed)
        beta, se, resid = self._ols()
        variance = float(np.var(resid)) if len(resid) else 1.0
        b = np.asarray(self.bounds, dtype=float)
        extra_b = b[self._k_mean : self._k_mean + self._k_extra]
        draws = []
        for _ in range(int(n)):
            for _attempt in range(50):
                m = self._stationary(beta + rng.normal(size=len(beta)) * se)
                e = np.empty(0)
                if self._k_extra:
                    # Middle half of a finite range; otherwise the declared start.
                    finite = np.isfinite(extra_b).all(axis=1)
                    width = np.where(finite, extra_b[:, 1] - extra_b[:, 0], 0.0)
                    low = np.where(finite, extra_b[:, 0] + 0.25 * width, 0.0)
                    draw = rng.uniform(low, low + 0.5 * width)
                    e = np.where(finite, draw, self._extra_start())
                v = self.volatility.random_start(rng, variance)
                a = self._clip(np.r_[m, e, v])
                if np.all(self.constraints(a) > 0):
                    draws.append(a)
                    break
            else:
                raise RuntimeError("Could not draw a feasible random start")
        return np.array(draws).reshape(len(draws), self.num_params)

    # -- Likelihood -------------------------------------------------------------

    def conditional_inputs(self, params):
        """Return residuals, conditional means and the two shape paths.

        ``params`` is a NumPy vector ordered as ``parameter_names``. Use
        ``split_params`` to obtain the mean, extra and volatility parts.
        Override this method in a subclass to change how the model maps
        parameters to the inputs of the BEGE density.
        """
        m, _, v = self.split_params(params)
        mu = self.offset + self.design @ m
        u = self.y - mu
        states = self.volatility.filter(u, v)
        return u, mu, states[:, 0], states[:, 1]

    def scales(self, params):
        """The two gamma scales, the last two parameters."""
        return np.asarray(params, dtype=float)[-2:]

    def _log_densities(self, a):
        if np.any(self.constraints(a) <= 0):
            raise ValueError("Persistence restrictions fail")
        u, _, p, n = self.conditional_inputs(a)
        log_density = self.distribution.logpdf(u, p, n, *self.scales(a))
        if not np.isfinite(log_density).all():
            raise FloatingPointError("Nonfinite log density")
        return log_density

    def evaluate(self, parameters):
        """Evaluate fixed coefficients and return moments and likelihood contributions."""
        a = self._parameters(parameters)
        if np.any(self.constraints(a) <= 0):
            raise ValueError("Mean or shape persistence restrictions fail")
        u, mu, p, n = self.conditional_inputs(a)
        P, N = self.scales(a)
        log_density = self.distribution.logpdf(u, p, n, P, N)
        if not np.isfinite(log_density).all():
            raise FloatingPointError("Nonfinite log density")
        frame = pd.DataFrame(
            {
                "observed": self.y,
                "mean": mu,
                "residual": u,
                "p": p,
                "n": n,
                **self.distribution.moments(p, n, P, N),
                "log_density": log_density,
            },
            index=self.index,
        )
        frame["standardized_residual"] = u / frame.volatility
        frame["uncentered_difference"] = u + p * P - n * N
        return frame

    def log_likelihood(self, parameters):
        """Return the conditional sample log likelihood."""
        return float(np.sum(self._log_densities(self._parameters(parameters))))

    def loglike(self, params):
        """Alias of ``log_likelihood``, following statsmodels."""
        return self.log_likelihood(params)

    def fix(self, parameters):
        """Create a result at supplied coefficients without optimization."""
        from .results import BEGEResult

        a = self._parameters(parameters)
        return BEGEResult(self, a, self.evaluate(a), None, 0.0, [], self.bounds)

    # -- Estimation -------------------------------------------------------------

    def _solver(self, method, maxiter, tol, seed, options):
        if not isinstance(method, str):
            if not hasattr(method, "solve"):
                raise ValueError("method must be a name or an optimizer object")
            return method, getattr(method, "method", type(method).__name__)
        key = method.strip().lower()
        if key in ("de", "de+mle", "de+slsqp", "differential_evolution"):
            solver = DifferentialEvolution(
                maxiter=100 if maxiter is None else maxiter,
                seed=seed,
                polish=key != "de",
                **(options or {}),
            )
            label = "Differential evolution" + (" + SLSQP" if key != "de" else "")
            return solver, label
        methods = local_methods()
        if key not in methods:
            raise ValueError(
                "method must be slsqp, l-bfgs-b, trust-constr, nelder-mead, powell, "
                "tnc, de or de+slsqp"
            )
        solver = MaximumLikelihood(
            methods[key], maxiter=maxiter, tolerance=tol, options=options
        )
        return solver, methods[key]

    @staticmethod
    def _search_box(bounds, draws):
        """A finite box for global search: the range of the feasible random
        draws, widened by half on each side, inside the parameter space."""
        draws = np.asarray(draws, dtype=float)
        if draws.ndim != 2 or len(draws) < 2:
            raise ValueError(
                "Differential evolution needs finite bounds or at least two "
                "feasible random draws; pass bounds= or raise n_candidates"
            )
        low, high = draws.min(axis=0), draws.max(axis=0)
        pad = np.maximum(0.5 * (high - low), 1e-3 * np.maximum(np.abs(high), 1.0))
        box = np.column_stack([low - pad, high + pad])
        finite = np.isfinite(bounds)
        box[finite] = bounds[finite]  # finite limits are kept as they are
        return box

    def fit(
        self,
        start_params=None,
        method="slsqp",
        *,
        n_starts=None,
        n_candidates=None,
        seed=None,
        maxiter=None,
        tol=None,
        cov_type="robust",
        bounds=None,
        options=None,
        starting_values=None,
        optimizer=None,
    ):
        """Estimate by maximum likelihood: one seed, one optimization.

        A call draws ``n_candidates`` random feasible parameter vectors from
        ``seed``, ranks them by log likelihood and starts one local search
        from the best (or one differential-evolution run). The likelihood
        can have several local maxima, so run several seeds and keep the
        fit with the highest log likelihood. The calls are independent and
        single-threaded: spread them over cores or cluster jobs as you
        choose.

        Parameters
        ----------
        start_params : dict, Series or array-like, optional
            Starting values. A dict may name only some parameters; the rest
            come from ``starting_values()``. With starting values and no
            ``n_starts``, a single local search starts there. Without them,
            every search starts from a random draw.
        method : str or optimizer, default "slsqp"
            ``"slsqp"``, ``"l-bfgs-b"``, ``"trust-constr"``, ``"nelder-mead"``,
            ``"powell"``, ``"tnc"``, ``"de"`` (differential evolution) or
            ``"de+slsqp"``, or a ``MaximumLikelihood`` or
            ``DifferentialEvolution`` object.
        n_starts : int, default 1
            Local searches in this call, from the best ``n_starts`` screened
            draws. Running more seeds is usually the better way to search
            more, because each seed draws new candidates.
        n_candidates : int, optional
            Random feasible vectors drawn and ranked by log likelihood. The
            best ``n_starts`` (together with any ``start_params``) begin the
            local searches. Default ``max(100, 20 × number of parameters)``.
        seed : int, optional
            Seed for the random starting values. A fresh seed is drawn and
            reported in the summary when omitted, so any fit can be repeated.
        maxiter, tol, options
            Iteration limit, tolerance and other options for the optimizer.
        cov_type : {"robust", "observed", None}, default "robust"
            Covariance computed after a converged fit. ``None`` skips it.
        bounds : sequence of (lower, upper), optional
            Narrower search bounds than ``model.bounds``, the parameter
            space. Infinite limits are allowed. Differential evolution
            needs a finite box: where a limit is infinite it searches the
            range of the screened random draws, widened by half on each
            side.

        Returns
        -------
        BEGEResult
            Includes ``starts``, a table of every local search. The best
            endpoint is returned even when ``converged`` is False.
        """
        from .results import BEGEResult

        if starting_values is not None:
            if start_params is not None:
                raise ValueError("Supply start_params or starting_values, not both")
            start_params = starting_values
        if optimizer is not None:
            method = optimizer
        if isinstance(method, str) and method.strip().lower() == "mle":
            method = "slsqp"
        if seed is None:
            seed = int(np.random.SeedSequence().entropy % (2**32))
        rng = np.random.default_rng(seed)
        solver, method_name = self._solver(
            method, maxiter, tol, int(rng.integers(2**31)), options
        )
        is_global = isinstance(solver, DifferentialEvolution)
        if n_starts is None:
            n_starts = 1
        if (
            isinstance(n_starts, bool)
            or not isinstance(n_starts, Integral)
            or n_starts < 1
        ):
            raise ValueError("n_starts must be a positive integer")
        if n_candidates is None:
            n_candidates = (
                0
                if (start_params is not None and n_starts == 1)
                else max(100, 20 * self.num_params)
            )
        if not isinstance(n_candidates, Integral) or n_candidates < 0:
            raise ValueError("n_candidates must be a nonnegative integer")

        b = np.asarray(self.bounds if bounds is None else bounds, dtype=float)
        default = np.asarray(self.bounds, dtype=float)
        if (
            b.shape != (self.num_params, 2)
            or np.isnan(b).any()
            or np.any(b[:, 0] >= b[:, 1])
        ):
            raise ValueError("Invalid bounds")
        if start_params is None and n_candidates == 0:
            raise ValueError(
                "n_candidates must be positive when no start_params are given"
            )
        if np.any(b[:, 0] < default[:, 0]) or np.any(b[:, 1] > default[:, 1]):
            raise ValueError("Custom bounds must lie inside the specification bounds")

        best = [-np.inf, None]
        failures = [0]

        def loglik(a):
            try:
                if np.any(a < b[:, 0]) or np.any(a > b[:, 1]):
                    return -np.inf
                if np.any(self.constraints(a) <= 0):
                    return -np.inf
                with np.errstate(all="ignore"):
                    value = float(np.sum(self._log_densities(a)))
            except (ValueError, FloatingPointError, ArithmeticError):
                failures[0] += 1
                return -np.inf
            if value > best[0]:
                best[:] = [value, np.array(a, copy=True)]
            return value

        def objective(a):
            value = loglik(np.asarray(a, dtype=float))
            return -value if np.isfinite(value) else _REJECT

        begin = perf_counter()
        candidates = []
        if start_params is not None:
            user = self._complete(start_params)
            outside = [
                name
                for name, value, (lo, hi) in zip(self.parameter_names, user, b)
                if value < lo or value > hi
            ]
            if outside:
                raise ValueError(f"Starting values lie outside bounds: {outside}")
            if np.any(self.constraints(user) <= 0):
                raise ValueError(
                    "Starting values violate the model restrictions (AR stationarity "
                    "or shape persistence below one); constraint values: "
                    f"{np.round(self.constraints(user), 4).tolist()}"
                )
            self.log_likelihood(user)
            candidates.append(("supplied", user))
        if n_candidates:
            for i, draw in enumerate(self.random_starts(n_candidates, rng)):
                candidates.append((f"random {i + 1}", np.clip(draw, b[:, 0], b[:, 1])))
        scored = [(label, a, loglik(a)) for label, a in candidates]
        chosen_starts = []
        if start_params is not None:
            chosen_starts.append(scored[0])
        ranked = sorted(
            (s for s in scored if s[0] != "supplied" and np.isfinite(s[2])),
            key=lambda s: -s[2],
        )
        for item in ranked:
            if len(chosen_starts) >= n_starts:
                break
            chosen_starts.append(item)
        if not chosen_starts:
            raise RuntimeError("No feasible starting values; check the data and bounds")

        box = b
        if is_global and not np.isfinite(b).all():
            box = self._search_box(
                b, [a for _, a, value in scored if np.isfinite(value)]
            )

        attempts, rows = [], []

        def search(label, start, initial):
            with warnings.catch_warnings():
                for message in _QUIET:
                    warnings.filterwarnings("ignore", message=message)
                r = solver.solve(objective, start, box, self.constraints)
            final = loglik(np.asarray(r.x, dtype=float))
            attempts.append(r)
            rows.append(
                {
                    "start": label,
                    "initial loglik": initial,
                    "final loglik": final,
                    "converged": bool(r.success),
                    "iterations": int(getattr(r, "nit", 0) or 0),
                    "evaluations": int(getattr(r, "nfev", 0) or 0),
                    "message": str(getattr(r, "message", "")),
                }
            )
            return final

        for label, start, initial in chosen_starts:
            search(label, start, initial)
        finals = np.array([row["final loglik"] for row in rows])
        if not np.isfinite(finals).any() and best[1] is None:
            raise RuntimeError("Every local search failed; no finite likelihood found")
        top = np.max(np.where(np.isfinite(finals), finals, -np.inf))
        if best[1] is not None and best[0] > top + 1e-6 and not is_global:
            # A point evaluated during a search beat every endpoint: search again from it.
            search("best evaluated point", best[1].copy(), best[0])
            finals = np.array([row["final loglik"] for row in rows])
        i = int(np.nanargmax(np.where(np.isfinite(finals), finals, -np.inf)))
        best_evaluated = None
        if np.isfinite(finals[i]):
            # Report the best search endpoint. A higher value seen mid-search,
            # typically at a density spike, is kept separately for inspection.
            chosen = attempts[i]
            values = np.array(chosen.x, dtype=float)
            if best[0] > finals[i] + 1e-6:
                best_evaluated = pd.Series(
                    best[1], index=self.parameter_names, name=best[0]
                )
        else:
            chosen = OptimizeResult(
                x=best[1],
                fun=-best[0],
                success=False,
                message="Best finite evaluated candidate retained; no matching endpoint",
                status=-1,
            )
            values = best[1]
        elapsed = perf_counter() - begin
        result = BEGEResult(
            self, values, self.evaluate(values), chosen, elapsed, attempts, b
        )
        result.numerical_failures = failures[0]
        result.seed = seed
        result.method = method_name
        result.n_candidates = int(n_candidates)
        result.starts = pd.DataFrame(rows)
        result.starts.index = pd.RangeIndex(1, len(rows) + 1, name="search")
        result.best_search = i + 1
        result.best_evaluated = best_evaluated
        if cov_type is not None:
            if result.converged:
                try:
                    result.inference(cov_type)
                except ValueError as error:
                    result.inference_error = str(error)
            else:
                result.inference_error = "the optimizer did not report convergence"
        return result

    # -- Simulation -------------------------------------------------------------

    def _expanded_exog(self, exog):
        """Apply the model's exogenous lags to simulation regressors."""
        lag_map = self.mean.exog_lag_map(self.exog_names)
        columns = []
        for j, lags in enumerate(lag_map.values()):
            for lag in lags:
                shifted = np.roll(exog[:, j], lag)
                shifted[:lag] = exog[0, j]
                columns.append(shifted)
        return np.column_stack(columns) if columns else np.zeros((len(exog), 0))

    def simulate(
        self,
        parameters,
        nobs=1000,
        burn=500,
        seed=None,
        x=None,
        initial_y=None,
        *,
        exog=None,
    ):
        """Draw gamma shocks and recursively update means and shapes.

        Supply external predictors through ``exog`` (or its legacy alias ``x``),
        with ``nobs + burn`` rows. ``initial_y`` contains the preceding
        ``max(lags)`` observations, oldest first, including unselected lags.
        Lagged predictors before the first row repeat the first row. A
        subclass that overrides ``conditional_inputs`` should also override
        ``simulate``.
        """
        from .results import SimulationResult

        if exog is not None:
            if x is not None:
                raise ValueError("Supply simulation regressors as x or exog, not both")
            x = exog
        a = self._parameters(parameters)
        if (
            not isinstance(nobs, int)
            or nobs < 1
            or not isinstance(burn, int)
            or burn < 0
        ):
            raise ValueError("Invalid nobs or burn")
        if np.any(self.constraints(a) <= 0):
            raise ValueError("Persistence restrictions fail")
        m, _, v = self.split_params(a)
        v = self.volatility.validate(v)
        total = nobs + burn
        values = np.zeros((total, 0)) if x is None else np.asarray(x, dtype=float)
        if values.ndim == 1:
            values = values[:, None]
        expected = 1 if isinstance(self.mean, ForecastMean) else self.nexog
        if values.shape != (total, expected) or not np.isfinite(values).all():
            raise ValueError(
                "Simulation x must cover nobs + burn rows with the model regressor count"
            )
        regressors = (
            values
            if isinstance(self.mean, ForecastMean)
            else self._expanded_exog(values)
        )
        state = self.volatility.initial(v)
        rng = np.random.default_rng(seed)
        history = list(
            np.zeros(self.mean.lags)
            if initial_y is None
            else np.asarray(initial_y, dtype=float)
        )
        if len(history) != self.mean.lags or not np.isfinite(history).all():
            raise ValueError(
                "initial_y must contain max(lags) observations, oldest first"
            )
        rows = []
        for t in range(total):
            if isinstance(self.mean, ForecastMean):
                mu = regressors[t, 0]
            else:
                design = [1.0] if self.mean.intercept else []
                if self.mean.lags:
                    design += [history[-lag] for lag in self.mean.lag_indices]
                mu = float(np.r_[design, regressors[t]] @ m)
            u = self.distribution.simulate(*state, *v[-2:], rng)
            y = mu + u
            rows.append((y, mu, u, *state))
            if self.mean.lags:
                history.append(y)
            state = self.volatility.step(state, u, v)
            if not np.isfinite(state).all():
                raise FloatingPointError("Simulation generated nonfinite states")
        frame = pd.DataFrame(
            rows[burn:], columns=["observed", "mean", "residual", "p", "n"]
        )
        for key, value in self.distribution.moments(frame.p, frame.n, *v[-2:]).items():
            frame[key] = value
        frame["standardized_residual"] = frame.residual / frame.volatility
        return SimulationResult(
            frame, pd.Series(a, index=self.parameter_names), seed, burn
        )
