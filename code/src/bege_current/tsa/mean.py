"""Mean components: zero, constant, AR and ARX conditional means.

A mean component turns the observed series and any exogenous regressors
into a design matrix. Lags follow the statsmodels conventions: an integer
``lags=4`` includes lags 1 to 4 and a list ``lags=[1, 4]`` selects lags.
Exogenous lags follow ``ARDL``: ``exog_lags=1`` includes each regressor at
lags 0 and 1, and a list selects specific lags (0 is the current value).
"""

from math import comb
from numbers import Integral

import numpy as np

from ._symbols import symbol, variable


def _lag_tuple(lags, *, zero, what):
    """Normalize an integer order or a list of lag numbers."""
    if isinstance(lags, Integral) and not isinstance(lags, (bool, np.bool_)):
        if lags < 0:
            raise ValueError(f"{what} must be nonnegative")
        return tuple(range(0 if zero else 1, int(lags) + 1))
    try:
        indices = tuple(lags)
    except TypeError:
        raise ValueError(
            f"{what} must be an integer or a sequence of lag numbers"
        ) from None
    low = 0 if zero else 1
    if any(
        not isinstance(i, Integral) or isinstance(i, (bool, np.bool_)) or i < low
        for i in indices
    ):
        kind = "nonnegative" if zero else "positive"
        raise ValueError(f"{what} numbers must be {kind} integers")
    if len(set(indices)) != len(indices):
        raise ValueError(f"{what} numbers must be unique")
    return tuple(sorted(int(i) for i in indices))


def _shift(values, lag):
    """Shift a column down by ``lag`` rows, leaving unknown rows missing."""
    if lag == 0:
        return values.copy()
    shifted = np.full(len(values), np.nan)
    shifted[lag:] = values[:-lag]
    return shifted


class MeanModel:
    """Linear conditional mean with an intercept, AR lags and regressors.

    Parameters
    ----------
    lags : int or sequence of int
        AR lags of the dependent variable: 4 means lags 1 to 4 and
        [1, 4] selects lags 1 and 4.
    intercept : bool
        Include the intercept ``c``.
    exog_lags : int, sequence or dict, optional
        Lags of each exogenous regressor, following statsmodels ``ARDL``.
        None (the default) uses each column as supplied. An integer k
        includes lags 0 to k, a list selects lags (0 is the current value),
        and a dict sets the lags for each column name.

    Notes
    -----
    Coefficients are ordered as intercept ``c``, AR coefficients
    ``rho_1, rho_2, ...`` and regressor coefficients ``phi_1, phi_2, ...``.
    Regressor coefficients are numbered by column, then by lag. The AR
    polynomial is constrained to be stationary.

    Subclass and override ``regressors`` to build a different design, or
    ``equation`` to change how the model is written in summaries.
    """

    name = "Linear mean"

    def __init__(self, lags=0, intercept=True, exog_lags=None):
        self.lag_indices = _lag_tuple(lags, zero=False, what="AR lag")
        if not isinstance(intercept, (bool, np.bool_)):
            raise ValueError("intercept must be True or False")
        if isinstance(exog_lags, dict):
            self.exog_lags = {
                key: _lag_tuple(value, zero=True, what="exog lag")
                for key, value in exog_lags.items()
            }
        else:
            self.exog_lags = (
                None
                if exog_lags is None
                else _lag_tuple(exog_lags, zero=True, what="exog lag")
            )
        self.lags = max(self.lag_indices, default=0)
        self.num_lags = len(self.lag_indices)
        self.intercept = bool(intercept)

    # -- Specification ------------------------------------------------------

    def exog_lag_map(self, exog_names):
        """Return the lags used for each exogenous column."""
        if self.exog_lags is None:
            return {name: (0,) for name in exog_names}
        if isinstance(self.exog_lags, dict):
            unknown = set(map(str, self.exog_lags)) - set(map(str, exog_names))
            if unknown:
                raise ValueError(f"exog_lags names unknown columns: {sorted(unknown)}")
            lookup = {str(k): v for k, v in self.exog_lags.items()}
            return {name: lookup.get(str(name), (0,)) for name in exog_names}
        return {name: self.exog_lags for name in exog_names}

    def max_exog_lag(self, exog_names=()):
        lags = self.exog_lag_map(list(exog_names)).values()
        return max((max(v, default=0) for v in lags), default=0)

    def names(self, nexog):
        """Coefficient names for ``nexog`` regressor columns."""
        return (
            (["c"] if self.intercept else [])
            + [f"rho_{i}" for i in self.lag_indices]
            + [f"phi_{i + 1}" for i in range(nexog)]
        )

    def terms(self, endog_name, exog_names):
        """Readable regressors, one per coefficient, as in ``mean_terms``."""
        labels = ["Intercept"] if self.intercept else []
        labels += [f"{endog_name}[t-{lag}]" for lag in self.lag_indices]
        for name, lags in self.exog_lag_map(exog_names).items():
            labels += [str(name) if lag == 0 else f"{name}[t-{lag}]" for lag in lags]
        return labels

    def equation(self, endog_name, exog_names, parameter_names):
        """Return the mean equation as (label, Unicode, LaTeX) rows."""
        left_u, left_l = variable(endog_name)
        pieces_u, pieces_l = [], []
        terms = self.terms(endog_name, exog_names)
        lagged = {
            f"{endog_name}[t-{lag}]": (endog_name, lag) for lag in self.lag_indices
        }
        for name, lags in self.exog_lag_map(exog_names).items():
            for lag in lags:
                label = str(name) if lag == 0 else f"{name}[t-{lag}]"
                lagged[label] = (name, lag)
        for name, term in zip(parameter_names, terms):
            coef_u, coef_l = symbol(name)
            if term == "Intercept":
                pieces_u.append(coef_u)
                pieces_l.append(coef_l)
                continue
            var_u, var_l = variable(*lagged[term]) if term in lagged else (term, term)
            pieces_u.append(f"{coef_u} {var_u}")
            pieces_l.append(rf"{coef_l}\,{var_l}")
        pieces_u.append("uₜ")
        pieces_l.append("u_t")
        return [
            (
                "Mean",
                f"{left_u} = " + " + ".join(pieces_u),
                f"{left_l} = " + " + ".join(pieces_l),
            )
        ]

    def describe(self, nexog=0):
        """Short label such as ``ARX(1)`` used in result headers."""
        if not self.num_lags and not nexog:
            return "Constant" if self.intercept else "Zero"
        lags = ",".join(map(str, self.lag_indices))
        if not self.num_lags:
            return "Regression" + ("" if self.intercept else ", no intercept")
        base = f"AR{'X' if nexog else ''}({lags})"
        return base + ("" if self.intercept else ", no intercept")

    # -- Data ---------------------------------------------------------------

    def hold_back(self, exog_names=(), lagged=None):
        """Initial observations needed to form every lag."""
        ar = 0 if lagged is not None else self.lags
        return max(ar, self.max_exog_lag(exog_names))

    def regressors(self, y, x=None, lagged=None, exog_names=None):
        """Return the full-length design, offset and coefficient names.

        Rows before the first complete lag contain NaN. ``BEGE`` selects
        the estimation sample and checks that its rows are finite.
        """
        y = np.asarray(y, dtype=float)
        if x is None:
            x = np.empty((len(y), 0))
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or len(x) != len(y):
            raise ValueError("x must have one row per observation")
        if exog_names is None:
            exog_names = [f"x{i + 1}" for i in range(x.shape[1])]
        if lagged is None:
            ar = np.column_stack(
                [_shift(y, lag) for lag in self.lag_indices] or [np.empty((len(y), 0))]
            )
        else:
            ar = np.asarray(lagged, dtype=float)
            if ar.ndim == 1 and self.num_lags == 1:
                ar = ar[:, None]
            if ar.shape != (len(y), self.num_lags):
                raise ValueError("lagged must match observations and number of AR lags")
        columns = []
        for j, (name, lags) in enumerate(self.exog_lag_map(exog_names).items()):
            columns += [_shift(x[:, j], lag) for lag in lags]
        exog = np.column_stack(columns) if columns else np.empty((len(y), 0))
        design = np.column_stack(
            ([np.ones((len(y), 1))] if self.intercept else []) + [ar, exog]
        )
        return design, np.zeros(len(y)), self.names(exog.shape[1])

    def design(self, y, x=None, lagged=None):
        """Return the estimation design after omitting initial lag rows.

        Kept for direct use of a component; ``BEGE`` calls ``regressors``.
        """
        y = np.asarray(y, dtype=float)
        x_values = None if x is None else np.asarray(x, dtype=float)
        nexog = (
            0 if x_values is None else (1 if x_values.ndim == 1 else x_values.shape[1])
        )
        names = [f"x{i + 1}" for i in range(nexog)]
        hold_back = self.hold_back(names, lagged)
        if len(y) <= hold_back:
            raise ValueError("Not enough observations for the mean lags")
        design, offset, coefficient_names = self.regressors(y, x, lagged, names)
        design, offset = design[hold_back:], offset[hold_back:]
        if not np.isfinite(design).all():
            raise ValueError("Regressors must be finite")
        return design, offset, hold_back, coefficient_names

    # -- Estimation -----------------------------------------------------------

    def ar_coefficients(self, parameters):
        start = int(self.intercept)
        return np.asarray(parameters[start : start + self.num_lags], dtype=float)

    def constraints(self, parameters):
        r = self.ar_coefficients(parameters)
        if self.lags == 1:
            return np.array([1 - 1e-6 - abs(r[0])])
        if self.lag_indices == (1, 2):
            return np.array([1 - r.sum(), 1 + r[0] - r[1], 1 + r[1]]) - 1e-6
        if self.lags:
            # A stable AR process has all companion eigenvalues inside the unit circle.
            companion = np.zeros((self.lags, self.lags))
            companion[0, np.array(self.lag_indices) - 1] = r
            companion[1:, :-1] = np.eye(self.lags - 1)
            return np.array([1 - 1e-6 - np.max(np.abs(np.linalg.eigvals(companion)))])
        return np.ones(1)

    def bounds(self, y, nexog, exog_scale=None):
        """Finite search bounds, scaled to the data.

        The intercept lies within the largest observation magnitude plus the
        sample range. AR coefficients lie within the binomial bounds implied
        by stationarity. A regressor coefficient may reach 10 standard
        deviations of y per standard deviation of the regressor, and at
        least 10 in absolute value.
        """
        y = np.asarray(y, dtype=float)
        lo, hi = float(np.min(y)), float(np.max(y))
        span = max(abs(lo), abs(hi)) + (hi - lo)
        span = span if span > 0 else 1.0
        result = [(-span, span)] if self.intercept else []
        if self.lags:
            result += [
                (-float(comb(self.lags, i)), float(comb(self.lags, i)))
                for i in self.lag_indices
            ]
        sd = float(np.std(y)) or 1.0
        scales = np.ones(nexog) if exog_scale is None else np.asarray(exog_scale)
        for scale in scales:
            limit = (
                10.0
                if not np.isfinite(scale) or scale <= 0
                else max(10.0, 10 * sd / scale)
            )
            result.append((-limit, limit))
        return result


class ConstantMean(MeanModel):
    """An estimated intercept: ``yₜ = c + uₜ``."""

    name = "Constant mean"

    def __init__(self):
        super().__init__(0, True)


class ZeroMean(MeanModel):
    """Zero mean with no estimated coefficients: ``yₜ = uₜ``."""

    name = "Zero mean"

    def __init__(self):
        super().__init__(0, False)

    def regressors(self, y, x=None, lagged=None, exog_names=None):
        if x is not None:
            raise ValueError("ZeroMean does not take regressors")
        return super().regressors(y, None, lagged)

    def design(self, y, x=None, lagged=None):
        if x is not None:
            raise ValueError("ZeroMean does not take regressors")
        return super().design(y, x, lagged)


class ARXMean(MeanModel):
    """Autoregression with optional intercept and exogenous regressors.

    ``lags=4`` includes lags 1 through 4; ``lags=[1, 4]`` includes only
    lags 1 and 4. Exogenous columns are supplied to ``BEGE(exog=...)``,
    and ``exog_lags`` adds their lags. Coefficients are ordered as
    intercept, ascending AR lags, then exogenous columns. The AR polynomial
    is constrained to be stationary during fitting.
    """

    name = "ARX mean"

    def __init__(self, lags=1, intercept=True, exog_lags=None):
        super().__init__(lags, intercept, exog_lags)


class ForecastMean(ZeroMean):
    """Known forecasts supplied as exog, with no estimated coefficients.

    The conditional mean equals the supplied forecast: ``yₜ = fₜ + uₜ``.
    This is the mean labeled Constant in Inflation_Dynamics.
    """

    name = "Fixed forecast"

    def regressors(self, y, x=None, lagged=None, exog_names=None):
        if x is None:
            raise ValueError("ForecastMean requires forecasts in x")
        values = np.asarray(x, dtype=float)
        if values.ndim not in (1, 2) or (values.ndim == 2 and values.shape[1] != 1):
            raise ValueError("ForecastMean requires one forecast column")
        offset = values.reshape(-1).copy()
        if len(offset) != len(y):
            raise ValueError("Invalid forecast array")
        return np.empty((len(y), 0)), offset, []

    def hold_back(self, exog_names=(), lagged=None):
        return 0

    def terms(self, endog_name, exog_names):
        return []

    def equation(self, endog_name, exog_names, parameter_names):
        left_u, left_l = variable(endog_name)
        name = exog_names[0] if exog_names else "forecast"
        right_u, right_l = variable(name)
        return [("Mean", f"{left_u} = {right_u} + uₜ", f"{left_l} = {right_l} + u_t")]

    def describe(self, nexog=0):
        return "Supplied forecast"

    def design(self, y, x=None, lagged=None):
        design, offset, names = self.regressors(y, x, lagged)
        if not np.isfinite(offset).all():
            raise ValueError("Invalid forecast array")
        return design, offset, 0, names


MEANS = {
    "zero": ZeroMean,
    "constant": ConstantMean,
    "forecast": ForecastMean,
}
