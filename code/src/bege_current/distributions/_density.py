"""Numerically reliable BEGE density evaluation.

The production kernel is the analytical gamma-difference density written in
terms of Tricomi's confluent hypergeometric function ``U``.  The fragile part
of that expression is evaluated by a regime-aware backend:

* The cancellation-safe series of Gil et al. is used on its published small
  parameter box and jointly returns the argument derivative.
* A scaled uniform expansion supplies large-parameter candidates.
* A Temme-style engine handles the moderate region using backward
  Miller recursion in ``a``, Wronskian normalization, and stable forward
  recursion in ``b``.
* A saddle-split positive integral is used on difficult boundaries and after
  any failed certificate. It computes ``log(U)`` directly and cannot suffer
  cancellation in a connection formula.

The regime split and independent recurrence/integral checks follow the
numerical philosophy of Gil, Ruiz-Antolin, Segura & Temme (2023).  This is a
clean implementation of the defining integral, not a copy of their MATLAB
code. Only the current certified analytical policy and its positive-integral
fallback are included in this handoff module.
"""

from __future__ import annotations

import math
import os
import warnings
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
from scipy.integrate import IntegrationWarning, quad, quad_vec
from scipy.special import digamma, gammaln, polygamma, rgamma

try:
    from numba import njit
    HAS_NUMBA_DENSITY = True
except ImportError:  # pragma: no cover - base installation remains valid
    njit = None
    HAS_NUMBA_DENSITY = False


def _density_njit(function):
    """Compile a numerical helper when the optional performance extra exists."""
    return njit(cache=True)(function) if HAS_NUMBA_DENSITY else function


_HYPERU_SMALL_LIMIT = 0.5
_HYPERU_SMALL_Z = 1.0
_HYPERU_ASYMPTOTIC_Z = 80.0
_HYPERU_ASYMPTOTIC_CORRECTION_TOL = 1e-11
_HYPERU_ASYMPTOTIC_MAX_RETAINED_ORDER = 4
_HYPERU_ASYMPTOTIC_COEFFICIENT_RTOL = 2e-7
_HYPERU_RECURRENCE_TOL = 5e-13
_HYPERU_TEMME_RTOL = 2e-12
_HYPERU_TEMME_MAX_INDEX = 8192
_HYPERU_TEMME_PRODUCTION_WORK_LIMIT = _HYPERU_TEMME_MAX_INDEX

_TEMME_ROUTE_INVALID = 0
_TEMME_ROUTE_POLYNOMIAL = 1
_TEMME_ROUTE_MILLER = 2
_TEMME_ROUTE_INDEX_LIMIT = 3
_TEMME_ROUTE_M_SERIES_FAILURE = 4
_TEMME_ROUTE_MILLER_NONCONVERGENCE = 5
_TEMME_ROUTE_B_RECURRENCE_FAILURE = 6
_TEMME_ROUTE_DERIVATIVE_NONCONVERGENCE = 7
_TEMME_ROUTE_NAMES = {
    _TEMME_ROUTE_INVALID: "invalid",
    _TEMME_ROUTE_POLYNOMIAL: "polynomial",
    _TEMME_ROUTE_MILLER: "miller_wronskian",
    _TEMME_ROUTE_INDEX_LIMIT: "index_limit",
    _TEMME_ROUTE_M_SERIES_FAILURE: "m_series_failure",
    _TEMME_ROUTE_MILLER_NONCONVERGENCE: "miller_nonconvergence",
    _TEMME_ROUTE_B_RECURRENCE_FAILURE: "b_recurrence_failure",
    _TEMME_ROUTE_DERIVATIVE_NONCONVERGENCE: "derivative_nonconvergence",
}


class DensityRouteTracker:
    """Accumulate final density and ``U`` routes for diagnostic runs.

    Pass one tracker through ``route_tracker=`` to aggregate counts across
    repeated density or likelihood evaluations. Counts describe the final
    route used for each point, rather than every candidate that was tried.
    ``snapshot`` returns a JSON-serializable copy and never exposes mutable
    internal state.
    """

    def __init__(self):
        self._counts = Counter()

    def record(self, route, count=1):
        """Add ``count`` final evaluations to ``route``."""
        count = int(count)
        if count < 0:
            raise ValueError("route count must be nonnegative")
        if count:
            self._counts[str(route)] += count

    def reset(self):
        """Clear all accumulated counts."""
        self._counts.clear()

    @property
    def counts(self):
        """Return an alphabetically ordered copy of the raw route counts."""
        return dict(sorted(self._counts.items()))

    @property
    def terminal_integral_count(self):
        """Number of production points sent to the terminal integral."""
        return sum(
            count for route, count in self._counts.items()
            if route.startswith("hyperu.terminal_integral.")
        )

    @property
    def uncovered_count(self):
        """Number of points rejected by ``gil_no_integral``."""
        return sum(
            count for route, count in self._counts.items()
            if route.startswith("hyperu.uncovered.")
        )

    def snapshot(self):
        """Return counts plus compact coverage totals."""
        counts = self.counts
        density_points = sum(
            count for route, count in counts.items()
            if route.startswith("density.")
        )
        hyperu_points = sum(
            count for route, count in counts.items()
            if route.startswith("hyperu.")
        )
        terminal = self.terminal_integral_count
        return {
            "counts": counts,
            "density_points": density_points,
            "hyperu_points": hyperu_points,
            "terminal_integral_points": terminal,
            "terminal_integral_fraction": (
                terminal / hyperu_points if hyperu_points else 0.0
            ),
            "uncovered_points": self.uncovered_count,
        }


def _record_route(route_tracker, route, count=1):
    """Record a route without imposing bookkeeping on ordinary evaluations."""
    if route_tracker is not None:
        route_tracker.record(route, count)


def _reciprocal_gamma_difference(x, h):
    """Cancellation-safe ``(rgamma(x+1+h)-rgamma(x+1))/h``.

    This is the ``G(x,h)`` function in the small-parameter construction of
    Gil et al. (2015, 2023).  A fourth-order Taylor expansion is used only
    when the ordinary divided difference would lose digits.
    """
    x = float(x)
    h = float(h)
    f = float(rgamma(x + 1.0))
    if abs(h) > 1e-5:
        return (float(rgamma(x + 1.0 + h)) - f) / h

    psi = float(digamma(x + 1.0))
    psi1 = float(polygamma(1, x + 1.0))
    psi2 = float(polygamma(2, x + 1.0))
    psi3 = float(polygamma(3, x + 1.0))
    f1 = -psi * f
    f2 = (psi**2 - psi1) * f
    f3 = (-psi**3 + 3.0 * psi * psi1 - psi2) * f
    f4 = (
        psi**4 - 6.0 * psi**2 * psi1 + 3.0 * psi1**2
        + 4.0 * psi * psi2 - psi3
    ) * f
    return f1 + 0.5 * h * f2 + h**2 * f3 / 6.0 + h**3 * f4 / 24.0


def _hyperu_small_series_scalar(a, b, z, *, rtol=4e-15, max_terms=200):
    """Small-parameter series for ``U`` and ``d log(U)/dz``.

    Valid on the 2023 paper's dedicated region
    ``0<a<1/2, 0<b<1/2, 0<z<1``.  The recurrence is written for the scaled
    coefficients ``w_m`` and ``B_m/v_m`` so no gamma-sized intermediate is
    formed.  Returns ``(log_u, dlogu_dz, terms)``.
    """
    a = float(a)
    b = float(b)
    z = float(z)
    if not (
        0.0 < a < _HYPERU_SMALL_LIMIT
        and 0.0 < b < _HYPERU_SMALL_LIMIT
        and 0.0 < z < _HYPERU_SMALL_Z
    ):
        return np.nan, np.nan, 0

    r = b - 1.0
    logz = np.log(z)
    q = -0.5 * b * logz
    sinhc = 1.0 if q == 0.0 else np.sinh(q) / q
    z_tilde = -np.exp(q) * logz * sinhc

    g0 = np.exp(gammaln(a + 1.0))
    g1 = _reciprocal_gamma_difference(a, -b)
    g2 = _reciprocal_gamma_difference(0.0, b)
    g3 = _reciprocal_gamma_difference(0.0, -b)
    g4 = 1.0 - b * g0 * g1
    g5 = 1.0 + b * g2
    g6 = 1.0 - b * g3
    if not np.isfinite(g4) or g4 == 0.0:
        return np.nan, np.nan, 0

    w = g0 / (r * g4) * (
        1.0 + r * g2 - g3 - r * g0 * g5 * g1 + z_tilde * g6
    )
    b_over_v = np.exp(
        -b * logz + gammaln(a - b + 1.0) - gammaln(2.0 - b)
    )

    series = 0.0
    derivative_series = 0.0
    series_comp = 0.0
    derivative_comp = 0.0
    z_power_over_factorial = 1.0
    terms = 0
    for m in range(max_terms):
        term = w * z_power_over_factorial
        derivative_term = ((m + 1.0) * w + b_over_v) * z_power_over_factorial

        # Kahan summation is material when the two connection-formula pieces
        # nearly cancel even though the combined U value is positive.
        y = term - series_comp
        t = series + y
        series_comp = (t - series) - y
        series = t
        yd = derivative_term - derivative_comp
        td = derivative_series + yd
        derivative_comp = (td - derivative_series) - yd
        derivative_series = td
        terms = m + 1

        if (
            m >= 3
            and abs(term) <= rtol * max(1.0, abs(series))
            and abs(derivative_term) <= rtol * max(1.0, abs(derivative_series))
        ):
            break

        c_m = (m + 1.0) * (m + 2.0) * (m + a + 1.0)
        a_m = c_m - (m**2 + (a + 2.0) * m + a + 1.0) * b
        d_m = -(m**2 + 2.0 * m * (a + 1.0) + 3.0 * a + 1.0) + (m + 2.0) * b
        denominator = (m + 2.0) * (b + m + 1.0) * (2.0 - b + m)
        w = (a_m * w + d_m * b_over_v) / denominator
        b_over_v *= (a - b + 1.0 + m) / (2.0 - b + m)
        z_power_over_factorial *= z / (m + 1.0)
    else:
        return np.nan, np.nan, terms

    constant = np.exp(gammaln(1.0 - b) - gammaln(a - b + 1.0))
    coefficient = np.exp(
        np.log(np.pi * b)
        - np.log(np.sin(np.pi * b))
        - gammaln(a)
        - gammaln(a - b + 1.0)
    )
    value = constant + coefficient * z * series
    derivative = coefficient * derivative_series
    if not (
        np.isfinite(value) and value > 0.0
        and np.isfinite(derivative) and derivative < 0.0
    ):
        return np.nan, np.nan, terms
    return np.log(value), derivative / value, terms


def _reciprocal_gamma_difference_batch(x, h):
    """Vectorized counterpart of :func:`_reciprocal_gamma_difference`."""
    x, h = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64), np.asarray(h, dtype=np.float64)
    )
    f = rgamma(x + 1.0)
    out = np.empty(x.shape, dtype=np.float64)
    ordinary = np.abs(h) > 1e-5
    out[ordinary] = (
        rgamma(x[ordinary] + 1.0 + h[ordinary]) - f[ordinary]
    ) / h[ordinary]
    if np.any(~ordinary):
        xx = x[~ordinary]
        hh = h[~ordinary]
        ff = f[~ordinary]
        psi = digamma(xx + 1.0)
        psi1 = polygamma(1, xx + 1.0)
        psi2 = polygamma(2, xx + 1.0)
        psi3 = polygamma(3, xx + 1.0)
        f1 = -psi * ff
        f2 = (psi**2 - psi1) * ff
        f3 = (-psi**3 + 3.0 * psi * psi1 - psi2) * ff
        f4 = (
            psi**4 - 6.0 * psi**2 * psi1 + 3.0 * psi1**2
            + 4.0 * psi * psi2 - psi3
        ) * ff
        out[~ordinary] = (
            f1 + 0.5 * hh * f2 + hh**2 * f3 / 6.0 + hh**3 * f4 / 24.0
        )
    return out


def _small_series_initial_conditions_batch(a, b, z):
    """Build the small-series starting values with vectorized SciPy ufuncs."""
    a, b, z = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
        np.asarray(z, dtype=np.float64),
    )
    logz = np.log(z)
    q = -0.5 * b * logz
    sinhc = np.ones(q.shape, dtype=np.float64)
    nonzero = q != 0.0
    sinhc[nonzero] = np.sinh(q[nonzero]) / q[nonzero]
    z_tilde = -np.exp(q) * logz * sinhc

    g0 = np.exp(gammaln(a + 1.0))
    zeros = np.zeros(a.shape, dtype=np.float64)
    g1 = _reciprocal_gamma_difference_batch(a, -b)
    g2 = _reciprocal_gamma_difference_batch(zeros, b)
    g3 = _reciprocal_gamma_difference_batch(zeros, -b)
    g4 = 1.0 - b * g0 * g1
    g5 = 1.0 + b * g2
    g6 = 1.0 - b * g3
    r = b - 1.0
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        w = g0 / (r * g4) * (
            1.0 + r * g2 - g3 - r * g0 * g5 * g1 + z_tilde * g6
        )
        b_over_v = np.exp(
            -b * logz + gammaln(a - b + 1.0) - gammaln(2.0 - b)
        )
        constant = np.exp(gammaln(1.0 - b) - gammaln(a - b + 1.0))
        coefficient = np.exp(
            np.log(np.pi * b) - np.log(np.sin(np.pi * b))
            - gammaln(a) - gammaln(a - b + 1.0)
        )
    return w, b_over_v, constant, coefficient


@_density_njit
def _series_power_coefficient(series, power, degree):
    """Coefficient of ``x**degree`` in a short formal-series power."""
    current = np.zeros(12, dtype=np.float64)
    current[0] = 1.0
    for _ in range(power):
        product = np.zeros(12, dtype=np.float64)
        for left in range(degree + 1):
            if current[left] == 0.0:
                continue
            for right in range(1, degree - left + 1):
                product[left + right] += current[left] * series[right]
        current = product
    return current[degree]


@_density_njit
def _uniform_mapping_coefficients(alpha, beta, mu, t0):
    """Return normalized ``p_0,...,p_5`` from Temme--Veling Appendix A.

    The local map ``phi(t)-phi(t0)=psi(s)-psi(mu)`` is reverted as a formal
    power series.  Its amplitude ``p(s)=s/t*dt/ds`` is then transformed by
    the published integration-by-parts coefficient recursion (A.16).
    """
    coefficients = np.full(6, np.nan, dtype=np.float64)
    if not (mu > 0.0 and t0 > 0.0 and t0 < 1.0):
        return coefficients
    phi = np.zeros(12, dtype=np.float64)
    psi = np.zeros(12, dtype=np.float64)
    for order in range(2, 12):
        sign = 1.0 if order % 2 == 0 else -1.0
        phi[order] = (
            alpha / (order * (1.0 - t0) ** order)
            + sign * mu / (order * t0**order)
        )
        psi[order] = sign / (order * mu ** (order - 1))
    if not (phi[2] > 0.0 and psi[2] > 0.0):
        return coefficients

    # t(s)=t0+sum_{k>=1} t_k (s-mu)^k.  At each degree n>=3,
    # only the quadratic phase term contains the new t_{n-1}, linearly.
    t = np.zeros(12, dtype=np.float64)
    t[1] = math.sqrt(psi[2] / phi[2])
    for degree in range(3, 12):
        known = 0.0
        for power in range(2, degree + 1):
            known += phi[power] * _series_power_coefficient(
                t, power, degree
            )
        denominator = 2.0 * phi[2] * t[1]
        if denominator == 0.0 or not math.isfinite(known):
            return coefficients
        t[degree - 1] = (psi[degree] - known) / denominator

    # Divide (mu+x)t'(x) by t0+t(x)-t0 to obtain amplitude coefficients a_k.
    numerator = np.zeros(11, dtype=np.float64)
    amplitude = np.zeros(11, dtype=np.float64)
    for degree in range(11):
        derivative = (degree + 1.0) * t[degree + 1]
        numerator[degree] += mu * derivative
        if degree + 1 < 11:
            numerator[degree + 1] += derivative
    for degree in range(11):
        value = numerator[degree]
        for shift in range(1, degree + 1):
            value -= t[shift] * amplitude[degree - shift]
        amplitude[degree] = value / t0

    p0 = amplitude[0]
    if not (p0 > 0.0 and math.isfinite(p0)):
        return coefficients
    coefficients[0] = 1.0
    work = amplitude.copy()
    for asymptotic_order in range(1, 6):
        updated = np.zeros(11, dtype=np.float64)
        for degree in range(11 - 2 * asymptotic_order):
            updated[degree] = (
                degree * work[degree + 1]
                + mu * (degree + 1.0) * work[degree + 2]
            )
        work = updated
        coefficients[asymptotic_order] = work[0] / p0
    return coefficients


@_density_njit
def _uniform_explicit_p1_p2(mu, tau):
    """Printed coefficients used to certify the formal-series generator."""
    mt2m1 = mu * tau**2 - 1.0
    mtm1 = mu * tau - 1.0
    if mt2m1 == 0.0 or mtm1 == 0.0:
        return np.nan, np.nan
    p1 = (
        mu * tau**2 * (1.0 - tau)
        * (mu**2 * tau**4 - mu * tau**3 + 8.0 * mu * tau**2 - 9.0 * tau + 1.0)
        / (12.0 * mt2m1**3 * mtm1)
    )
    polynomial = (
        mu**5 * tau**9 - mu**5 * tau**8
        - 2.0 * mu**4 * tau**8 + 18.0 * mu**4 * tau**7
        - 304.0 * mu**4 * tau**6 + mu**3 * tau**7
        - 35.0 * mu**3 * tau**6 + 1396.0 * mu**3 * tau**5
        - 930.0 * mu**3 * tau**4 + 18.0 * mu**2 * tau**5
        - 1892.0 * mu**2 * tau**4 + 2610.0 * mu**2 * tau**3
        - 304.0 * mu**2 * tau**2 + 801.0 * mu * tau**3
        - 2403.0 * mu * tau**2 + 595.0 * mu * tau - mu
        + 720.0 * tau - 288.0
    )
    p2 = (
        mu * tau**4 * (tau - 1.0) * polynomial
        / (288.0 * mt2m1**6 * mtm1**2)
    )
    return p1, p2


@_density_njit
def _uniform_asymptotic_candidate_core(a, b, z):
    """Adaptive order-four expansion plus its first-omitted-term indicator."""
    if not (a > 0.0 and b > 1.0 and b - a > 1.0 and z > 0.0):
        return np.nan, math.inf, 0, math.inf
    paper_b = b - 1.0
    alpha = a / z
    beta = paper_b / z
    mu = (paper_b - a) / z
    discriminant = (beta + 1.0) ** 2 - 4.0 * mu
    if not (mu > 0.0 and discriminant > 0.0):
        return np.nan, math.inf, 0, math.inf
    root = math.sqrt(discriminant)
    t0 = 2.0 * mu / (beta + 1.0 + root)
    tau = t0 / mu
    one_minus_t0 = 1.0 - t0
    denominator0 = beta * mu * tau**2 - 2.0 * mu * tau + 1.0
    if not (tau > 0.0 and one_minus_t0 > 0.0 and denominator0 > 0.0):
        return np.nan, math.inf, 0, math.inf
    normalized = _uniform_mapping_coefficients(alpha, beta, mu, t0)
    printed_p1, printed_p2 = _uniform_explicit_p1_p2(mu, tau)
    if not (
        math.isfinite(normalized[1]) and math.isfinite(normalized[2])
        and math.isfinite(printed_p1) and math.isfinite(printed_p2)
    ):
        return np.nan, math.inf, 0, math.inf
    coefficient_error = max(
        abs(normalized[1] - printed_p1) / max(1.0, abs(printed_p1)),
        abs(normalized[2] - printed_p2) / max(1.0, abs(printed_p2)),
    )
    if coefficient_error > _HYPERU_ASYMPTOTIC_COEFFICIENT_RTOL:
        return np.nan, math.inf, 0, coefficient_error

    asymptotic_sum = 1.0
    sum_abs = 1.0
    retained = 0
    previous_abs = 1.0
    omitted = math.inf
    for order in range(1, 6):
        term = normalized[order] / z**order
        if order % 2 == 1:
            term = -term
        magnitude = abs(term)
        if not math.isfinite(term):
            return np.nan, math.inf, retained, coefficient_error
        if magnitude > previous_abs:
            omitted = magnitude
            break
        if order <= _HYPERU_ASYMPTOTIC_MAX_RETAINED_ORDER:
            asymptotic_sum += term
            sum_abs += magnitude
            retained = order
            previous_abs = magnitude
        else:
            omitted = magnitude
    if not (asymptotic_sum > 0.0 and math.isfinite(omitted)):
        return np.nan, math.inf, retained, coefficient_error
    p0 = one_minus_t0 / math.sqrt(denominator0)
    exponent = (
        mu * (tau - math.log(tau) - 1.0)
        - alpha * math.log(one_minus_t0)
    )
    log_value = (
        z * exponent - a * math.log(z) + math.log(p0)
        + math.log(asymptotic_sum)
    )
    roundoff = 64.0 * np.finfo(np.float64).eps * sum_abs
    indicator = max(omitted / abs(asymptotic_sum), roundoff)
    return log_value, indicator, retained, coefficient_error


@_density_njit
def _uniform_asymptotic_candidate_batch_core(a, b, z):
    count = a.size
    log_value = np.empty(count, dtype=np.float64)
    indicator = np.empty(count, dtype=np.float64)
    retained = np.empty(count, dtype=np.int64)
    coefficient_error = np.empty(count, dtype=np.float64)
    for index in range(count):
        (
            log_value[index], indicator[index], retained[index],
            coefficient_error[index],
        ) = _uniform_asymptotic_candidate_core(a[index], b[index], z[index])
    return log_value, indicator, retained, coefficient_error


def _log_hyperu_uniform_asymptotic_scalar(a, b, z):
    """Order-adaptive Temme--Veling expansion and omission indicator.

    Coefficients through retained order four are generated from the published
    saddle-map and integration-by-parts recurrences.  The fifth term is not
    retained: it estimates truncation error.  Generation is independently
    checked against the printed first two coefficients at every point.
    """
    value, indicator, _, _ = _uniform_asymptotic_candidate_core(
        float(a), float(b), float(z)
    )
    return value, indicator


def _log_hyperu_uniform_asymptotic_batch(a, b, z):
    """Array form of the adaptive large-parameter candidate."""
    a, b, z = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
        np.asarray(z, dtype=np.float64),
    )
    result = _uniform_asymptotic_candidate_batch_core(
        np.ascontiguousarray(a.ravel()),
        np.ascontiguousarray(b.ravel()),
        np.ascontiguousarray(z.ravel()),
    )
    return result[0].reshape(a.shape), result[1].reshape(a.shape)


def _hypergeometric_m_log_and_ratio(a, b, z, *, rtol=2e-16,
                                    max_terms=10000):
    """Return ``log(M(a,b,z))`` and ``M'/M`` from a positive series.

    The Kummer-M series has positive terms for the positive parameters used by
    the Temme reduction.  Summing the terms and their index-weighted sum in a
    shared dynamic scale avoids both cancellation and overflow.  The identity
    ``M'/M = E[k]/z`` then supplies the logarithmic derivative without a
    second series.
    """
    a = float(a)
    b = float(b)
    z = float(z)
    if not (a > 0.0 and b > 0.0 and z > 0.0):
        return np.nan, np.nan, 0

    term = 1.0
    total = 1.0
    index_total = 0.0
    log_scale = 0.0
    declining = False
    scale_threshold = 1e150
    scale_factor = 1e-100
    for k in range(1, max_terms + 1):
        ratio = ((a + k - 1.0) * z) / ((b + k - 1.0) * k)
        if not np.isfinite(ratio) or ratio < 0.0:
            return np.nan, np.nan, k
        if max(term, total, index_total) > scale_threshold:
            term *= scale_factor
            total *= scale_factor
            index_total *= scale_factor
            log_scale -= math.log(scale_factor)
        term *= ratio
        total += term
        index_total += k * term
        declining = declining or ratio < 1.0
        if declining and term <= rtol * total:
            break
    else:
        return np.nan, np.nan, max_terms

    if not (total > 0.0 and np.isfinite(total) and np.isfinite(index_total)):
        return np.nan, np.nan, k
    return math.log(total) + log_scale, index_total / (total * z), k


def _temme_miller_log_derivative(a, b, z, terminal_index):
    """Backward Miller approximation to ``U'(a,b,z)/U(a,b,z)``.

    This is Temme's first-order system (1983, Eqs. 2.7--2.8) for
    ``u_k=(a0)_k U(a0+k,b,z)`` and its argument derivative.  ``a0`` is the
    reduction of ``a`` to ``(0,1]``.  Only a ratio is required, so the arbitrary
    Miller scale cancels.
    """
    k_target = max(0, math.ceil(a) - 1)
    a0 = a - k_target
    if not (0.0 < a0 <= 1.0 and terminal_index > k_target):
        return np.nan

    u_next = 1.0
    nu = a0 + terminal_index
    v_next = -2.0 * nu / (z + math.sqrt(z * z + 4.0 * z * nu))
    for k in range(terminal_index - 1, k_target - 1, -1):
        v = v_next - u_next
        u = (
            -z * v_next + (a0 + k + 1.0 + z - b) * u_next
        ) / (a0 + k)
        if not (np.isfinite(u) and np.isfinite(v)):
            return np.nan
        scale = max(abs(u), abs(v))
        if scale > 1e180:
            u *= 1e-180
            v *= 1e-180
        u_next, v_next = u, v

    if not (u_next > 0.0 and v_next < 0.0):
        return np.nan
    return v_next / u_next


def _log_hyperu_polynomial_case(a, b, z):
    """Exact finite sum when ``b-a-1`` is a nonnegative integer."""
    degree_float = b - a - 1.0
    degree = int(round(degree_float))
    tolerance = 32.0 * np.finfo(float).eps * max(1.0, abs(degree_float))
    if degree < 0 or abs(degree_float - degree) > tolerance:
        return np.nan, np.nan, 0

    log_sum = -np.inf
    log_weighted = -np.inf
    for k in range(degree + 1):
        log_term = (
            gammaln(degree + 1.0) - gammaln(k + 1.0)
            - gammaln(degree - k + 1.0)
            + gammaln(a + k) - gammaln(a)
            - (a + k) * math.log(z)
        )
        log_sum = np.logaddexp(log_sum, log_term)
        log_weighted = np.logaddexp(
            log_weighted, math.log(a + k) + log_term
        )
    return float(log_sum), -math.exp(log_weighted - log_sum) / z, degree + 1


def _log_hyperu_temme_pair_scalar(a, b, z, *, rtol=_HYPERU_TEMME_RTOL,
                                  max_index=_HYPERU_TEMME_MAX_INDEX):
    """Clean-room Temme-style ``(log U, U'/U, diagnostics)`` evaluator.

    The implementation is specialized to positive real ``a,b,z``:

    1. Use Temme's exact finite polynomial when ``b-a-1`` is a nonnegative
       integer.
    2. Reduce ``b`` to ``b0 in (0,1]`` and ``a`` to ``a0 in (0,1]``.
    3. Obtain ``U'/U`` at ``(a,b0,z)`` by backward Miller recursion in ``a``.
       The terminal index is enlarged until both the ratio and the Wronskian-
       normalized log value converge.
    4. Normalize with Temme's Wronskian
       ``U M' - U' M = Gamma(b0)/Gamma(a) z**(-b0) exp(z)``.
    5. Advance from ``b0`` to ``b`` with the subtraction-free forward
       ``(U,U')`` recurrence, carrying only ``log(U)`` and ``U'/U``.

    No external special-function evaluator is used. A nonconvergent result is
    reported as ``NaN`` so the production dispatcher can use its independent
    positive-integral fallback.
    """
    a = float(a)
    b = float(b)
    z = float(z)
    diagnostics = {
        "converged": False,
        "route": "invalid",
        "miller_index": 0,
        "m_series_terms": 0,
        "b_steps": 0,
        "estimated_error": np.inf,
    }
    if not (a > 0.0 and b > 0.0 and z > 0.0):
        return np.nan, np.nan, diagnostics

    polynomial_log, polynomial_ratio, terms = _log_hyperu_polynomial_case(
        a, b, z
    )
    if np.isfinite(polynomial_log):
        diagnostics.update({
            "converged": True,
            "route": "polynomial",
            "m_series_terms": terms,
            "estimated_error": 0.0,
        })
        return polynomial_log, polynomial_ratio, diagnostics

    b_steps = max(0, math.ceil(b) - 1)
    b0 = b - b_steps
    a_steps = max(0, math.ceil(a) - 1)
    if b_steps > max_index or a_steps >= max_index:
        diagnostics["route"] = "index_limit"
        return np.nan, np.nan, diagnostics

    log_m, ratio_m, m_terms = _hypergeometric_m_log_and_ratio(a, b0, z)
    if not (np.isfinite(log_m) and np.isfinite(ratio_m)):
        diagnostics["route"] = "m_series_failure"
        return np.nan, np.nan, diagnostics

    terminal = a_steps + max(24, math.ceil(16.0 / math.sqrt(z)))
    if terminal > max_index:
        diagnostics.update({
            "route": "index_limit",
            "miller_index": terminal,
            "m_series_terms": m_terms,
            "b_steps": b_steps,
        })
        return np.nan, np.nan, diagnostics
    previous_log = np.nan
    previous_ratio = np.nan
    estimated_error = np.inf
    log_u0 = np.nan
    ratio_u = np.nan
    for _ in range(12):
        ratio_u = _temme_miller_log_derivative(a, b0, z, terminal)
        denominator = ratio_m - ratio_u
        if np.isfinite(ratio_u) and denominator > 0.0:
            log_u0 = (
                gammaln(b0) - gammaln(a) - b0 * math.log(z) + z
                - log_m - math.log(denominator)
            )
            if np.isfinite(previous_log):
                log_delta = abs(log_u0 - previous_log)
                ratio_delta = abs(ratio_u - previous_ratio) / max(
                    1.0, abs(ratio_u)
                )
                estimated_error = max(log_delta, ratio_delta)
                if estimated_error <= rtol:
                    break
            previous_log = log_u0
            previous_ratio = ratio_u
        if terminal >= max_index:
            break
        terminal = min(max_index, max(terminal + 12, math.ceil(1.35 * terminal)))
    else:
        estimated_error = np.inf

    if not (
        np.isfinite(log_u0) and np.isfinite(ratio_u)
        and ratio_u < 0.0 and estimated_error <= rtol
    ):
        diagnostics.update({
            "route": "miller_nonconvergence",
            "miller_index": terminal,
            "m_series_terms": m_terms,
            "b_steps": b_steps,
            "estimated_error": estimated_error,
        })
        return np.nan, np.nan, diagnostics

    log_u = log_u0
    for j in range(b_steps):
        scale = 1.0 - ratio_u
        if not (scale > 0.0 and np.isfinite(scale)):
            diagnostics["route"] = "b_recurrence_failure"
            return np.nan, np.nan, diagnostics
        log_u += math.log(scale)
        ratio_u = ((b0 + j) * ratio_u - a) / (z * scale)
        if not (np.isfinite(log_u) and np.isfinite(ratio_u) and ratio_u < 0.0):
            diagnostics["route"] = "b_recurrence_failure"
            return np.nan, np.nan, diagnostics

    diagnostics.update({
        "converged": True,
        "route": "miller_wronskian",
        "miller_index": terminal,
        "m_series_terms": m_terms,
        "b_steps": b_steps,
        "estimated_error": estimated_error,
    })
    return log_u, ratio_u, diagnostics


if HAS_NUMBA_DENSITY:

    @njit(cache=True)
    def _numba_small_series_batch(
        a, b, z, w_initial, b_over_v_initial, constant, coefficient,
        rtol, max_terms,
    ):
        """Compiled recurrence/summation portion of the 2015 small series."""
        count = a.size
        log_u = np.empty(count, dtype=np.float64)
        ratio = np.empty(count, dtype=np.float64)
        terms_used = np.zeros(count, dtype=np.int64)
        for index in range(count):
            w = w_initial[index]
            b_over_v = b_over_v_initial[index]
            series = 0.0
            derivative_series = 0.0
            series_comp = 0.0
            derivative_comp = 0.0
            z_power_over_factorial = 1.0
            converged = False
            terms = 0
            for m in range(max_terms):
                term = w * z_power_over_factorial
                derivative_term = (
                    (m + 1.0) * w + b_over_v
                ) * z_power_over_factorial
                y = term - series_comp
                total = series + y
                series_comp = (total - series) - y
                series = total
                yd = derivative_term - derivative_comp
                derivative_total = derivative_series + yd
                derivative_comp = (
                    (derivative_total - derivative_series) - yd
                )
                derivative_series = derivative_total
                terms = m + 1
                if (
                    m >= 3
                    and abs(term) <= rtol * max(1.0, abs(series))
                    and abs(derivative_term) <= rtol * max(
                        1.0, abs(derivative_series)
                    )
                ):
                    converged = True
                    break

                c_m = (m + 1.0) * (m + 2.0) * (m + a[index] + 1.0)
                a_m = c_m - (
                    m * m + (a[index] + 2.0) * m + a[index] + 1.0
                ) * b[index]
                d_m = -(
                    m * m + 2.0 * m * (a[index] + 1.0)
                    + 3.0 * a[index] + 1.0
                ) + (m + 2.0) * b[index]
                denominator = (
                    (m + 2.0) * (b[index] + m + 1.0)
                    * (2.0 - b[index] + m)
                )
                w = (a_m * w + d_m * b_over_v) / denominator
                b_over_v *= (
                    a[index] - b[index] + 1.0 + m
                ) / (2.0 - b[index] + m)
                z_power_over_factorial *= z[index] / (m + 1.0)

            value = constant[index] + coefficient[index] * z[index] * series
            derivative = coefficient[index] * derivative_series
            terms_used[index] = terms
            if (
                converged and math.isfinite(value) and value > 0.0
                and math.isfinite(derivative) and derivative < 0.0
            ):
                log_u[index] = math.log(value)
                ratio[index] = derivative / value
            else:
                log_u[index] = np.nan
                ratio[index] = np.nan
        return log_u, ratio, terms_used

    @njit(cache=True)
    def _numba_logaddexp(x, y):
        if x == -math.inf:
            return y
        if y == -math.inf:
            return x
        maximum = x if x >= y else y
        return maximum + math.log1p(math.exp(-abs(x - y)))


    @njit(cache=True)
    def _numba_polynomial_case(a, b, z):
        degree_float = b - a - 1.0
        degree = int(round(degree_float))
        tolerance = 32.0 * np.finfo(np.float64).eps * max(
            1.0, abs(degree_float)
        )
        if degree < 0 or abs(degree_float - degree) > tolerance:
            return np.nan, np.nan, 0, False

        log_sum = -math.inf
        log_weighted = -math.inf
        for k in range(degree + 1):
            log_term = (
                math.lgamma(degree + 1.0) - math.lgamma(k + 1.0)
                - math.lgamma(degree - k + 1.0)
                + math.lgamma(a + k) - math.lgamma(a)
                - (a + k) * math.log(z)
            )
            log_sum = _numba_logaddexp(log_sum, log_term)
            log_weighted = _numba_logaddexp(
                log_weighted, math.log(a + k) + log_term
            )
        ratio = -math.exp(log_weighted - log_sum) / z
        return log_sum, ratio, degree + 1, True


    @njit(cache=True)
    def _numba_m_log_and_ratio(a, b, z):
        term = 1.0
        total = 1.0
        index_total = 0.0
        log_scale = 0.0
        declining = False
        terms = 0
        for k in range(1, 10001):
            ratio = ((a + k - 1.0) * z) / ((b + k - 1.0) * k)
            if not math.isfinite(ratio) or ratio < 0.0:
                return np.nan, np.nan, k, False
            if max(term, total, index_total) > 1e150:
                term *= 1e-100
                total *= 1e-100
                index_total *= 1e-100
                log_scale -= math.log(1e-100)
            term *= ratio
            total += term
            index_total += k * term
            declining = declining or ratio < 1.0
            terms = k
            if declining and term <= 2e-16 * total:
                break
        else:
            return np.nan, np.nan, 10000, False

        if not (
            total > 0.0 and math.isfinite(total)
            and math.isfinite(index_total)
        ):
            return np.nan, np.nan, terms, False
        return (
            math.log(total) + log_scale,
            index_total / (total * z),
            terms,
            True,
        )


    @njit(cache=True)
    def _numba_miller_log_derivative(a, b, z, terminal_index):
        k_target = max(0, math.ceil(a) - 1)
        a0 = a - k_target
        if not (0.0 < a0 <= 1.0 and terminal_index > k_target):
            return np.nan

        u_next = 1.0
        nu = a0 + terminal_index
        v_next = -2.0 * nu / (
            z + math.sqrt(z * z + 4.0 * z * nu)
        )
        for k in range(terminal_index - 1, k_target - 1, -1):
            v = v_next - u_next
            u = (
                -z * v_next + (a0 + k + 1.0 + z - b) * u_next
            ) / (a0 + k)
            if not (math.isfinite(u) and math.isfinite(v)):
                return np.nan
            scale = max(abs(u), abs(v))
            if scale > 1e180:
                u *= 1e-180
                v *= 1e-180
            u_next = u
            v_next = v

        if not (u_next > 0.0 and v_next < 0.0):
            return np.nan
        return v_next / u_next


    @njit(cache=True)
    def _numba_temme_pair(a, b, z, rtol, max_index):
        if not (a > 0.0 and b > 0.0 and z > 0.0):
            return np.nan, np.nan, _TEMME_ROUTE_INVALID

        polynomial_log, polynomial_ratio, _, polynomial = (
            _numba_polynomial_case(a, b, z)
        )
        if polynomial:
            return (
                polynomial_log,
                polynomial_ratio,
                _TEMME_ROUTE_POLYNOMIAL,
            )

        b_steps = max(0, math.ceil(b) - 1)
        b0 = b - b_steps
        a_steps = max(0, math.ceil(a) - 1)
        if b_steps > max_index or a_steps >= max_index:
            return np.nan, np.nan, _TEMME_ROUTE_INDEX_LIMIT

        log_m, ratio_m, _, m_ok = _numba_m_log_and_ratio(a, b0, z)
        if not m_ok:
            return np.nan, np.nan, _TEMME_ROUTE_M_SERIES_FAILURE

        terminal = a_steps + max(24, math.ceil(16.0 / math.sqrt(z)))
        if terminal > max_index:
            return np.nan, np.nan, _TEMME_ROUTE_INDEX_LIMIT

        previous_log = np.nan
        previous_ratio = np.nan
        estimated_error = math.inf
        log_u0 = np.nan
        ratio_u = np.nan
        exhausted = True
        for _ in range(12):
            ratio_u = _numba_miller_log_derivative(a, b0, z, terminal)
            denominator = ratio_m - ratio_u
            if math.isfinite(ratio_u) and denominator > 0.0:
                log_u0 = (
                    math.lgamma(b0) - math.lgamma(a) - b0 * math.log(z) + z
                    - log_m - math.log(denominator)
                )
                if math.isfinite(previous_log):
                    log_delta = abs(log_u0 - previous_log)
                    ratio_delta = abs(ratio_u - previous_ratio) / max(
                        1.0, abs(ratio_u)
                    )
                    estimated_error = max(log_delta, ratio_delta)
                    if estimated_error <= rtol:
                        exhausted = False
                        break
                previous_log = log_u0
                previous_ratio = ratio_u
            if terminal >= max_index:
                exhausted = False
                break
            terminal = min(
                max_index,
                max(terminal + 12, math.ceil(1.35 * terminal)),
            )
        if exhausted:
            estimated_error = math.inf

        if not (
            math.isfinite(log_u0) and math.isfinite(ratio_u)
            and ratio_u < 0.0 and estimated_error <= rtol
        ):
            return np.nan, np.nan, _TEMME_ROUTE_MILLER_NONCONVERGENCE

        log_u = log_u0
        for j in range(b_steps):
            scale = 1.0 - ratio_u
            if not (scale > 0.0 and math.isfinite(scale)):
                return np.nan, np.nan, _TEMME_ROUTE_B_RECURRENCE_FAILURE
            log_u += math.log(scale)
            ratio_u = ((b0 + j) * ratio_u - a) / (z * scale)
            if not (
                math.isfinite(log_u) and math.isfinite(ratio_u)
                and ratio_u < 0.0
            ):
                return np.nan, np.nan, _TEMME_ROUTE_B_RECURRENCE_FAILURE

        return log_u, ratio_u, _TEMME_ROUTE_MILLER


    @njit(cache=True)
    def _numba_temme_batch(a, b, z, rtol, max_index):
        count = a.size
        log_u = np.empty(count, dtype=np.float64)
        ratio = np.empty(count, dtype=np.float64)
        route = np.empty(count, dtype=np.int64)
        for index in range(count):
            log_u[index], ratio[index], route[index] = _numba_temme_pair(
                a[index], b[index], z[index], rtol, max_index
            )
        return log_u, ratio, route

else:  # pragma: no cover - exercised in base environments without Numba
    _numba_temme_batch = None
    _numba_small_series_batch = None


def _hyperu_small_series_batch(a, b, z, *, rtol=4e-15, max_terms=200):
    """Batch small-box series with vectorized setup and a compiled value loop."""
    a, b, z = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
        np.asarray(z, dtype=np.float64),
    )
    original_shape = a.shape
    flat_a = np.ascontiguousarray(a.ravel())
    flat_b = np.ascontiguousarray(b.ravel())
    flat_z = np.ascontiguousarray(z.ravel())
    eligible = (
        (flat_a > 0.0) & (flat_a < _HYPERU_SMALL_LIMIT)
        & (flat_b > 0.0) & (flat_b < _HYPERU_SMALL_LIMIT)
        & (flat_z > 0.0) & (flat_z < _HYPERU_SMALL_Z)
    )
    log_u = np.full(flat_a.shape, np.nan, dtype=np.float64)
    ratio = np.full(flat_a.shape, np.nan, dtype=np.float64)
    terms = np.zeros(flat_a.shape, dtype=np.int64)
    indices = np.flatnonzero(eligible)
    if not indices.size:
        return (
            log_u.reshape(original_shape),
            ratio.reshape(original_shape),
            terms.reshape(original_shape),
        )
    aa = flat_a[indices]
    bb = flat_b[indices]
    zz = flat_z[indices]
    initial = _small_series_initial_conditions_batch(aa, bb, zz)
    if _numba_small_series_batch is not None:
        local_log, local_ratio, local_terms = _numba_small_series_batch(
            aa, bb, zz,
            *(np.ascontiguousarray(item) for item in initial),
            rtol, max_terms,
        )
    else:
        local = [
            _hyperu_small_series_scalar(ai, bi, zi, rtol=rtol, max_terms=max_terms)
            for ai, bi, zi in zip(aa, bb, zz)
        ]
        local_log, local_ratio, local_terms = map(np.asarray, zip(*local))
    log_u[indices] = local_log
    ratio[indices] = local_ratio
    terms[indices] = local_terms
    return (
        log_u.reshape(original_shape),
        ratio.reshape(original_shape),
        terms.reshape(original_shape),
    )


def _log_hyperu_temme_batch(a, b, z, *, rtol=_HYPERU_TEMME_RTOL):
    """Batch Temme evaluation with a compiled loop when Numba is available."""
    a, b, z = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
        np.asarray(z, dtype=np.float64),
    )
    flat_a = np.ascontiguousarray(a.ravel())
    flat_b = np.ascontiguousarray(b.ravel())
    flat_z = np.ascontiguousarray(z.ravel())
    if _numba_temme_batch is not None:
        log_u, ratio, route = _numba_temme_batch(
            flat_a, flat_b, flat_z, rtol, _HYPERU_TEMME_MAX_INDEX
        )
    else:
        log_u = np.empty(flat_a.size, dtype=np.float64)
        ratio = np.empty(flat_a.size, dtype=np.float64)
        route = np.empty(flat_a.size, dtype=np.int64)
        route_lookup = {name: code for code, name in _TEMME_ROUTE_NAMES.items()}
        for index in range(flat_a.size):
            log_u[index], ratio[index], info = _log_hyperu_temme_pair_scalar(
                flat_a[index], flat_b[index], flat_z[index], rtol=rtol
            )
            route[index] = route_lookup[info["route"]]
    return (
        log_u.reshape(a.shape),
        ratio.reshape(a.shape),
        route.reshape(a.shape),
    )


def log_hyperu_temme(a, b, z, *, return_derivative=False,
                     rtol=_HYPERU_TEMME_RTOL):
    """Array wrapper for the independent Temme-style engine."""
    log_u, derivative, _ = _log_hyperu_temme_batch(a, b, z, rtol=rtol)
    if return_derivative:
        return log_u, derivative
    return log_u


@_density_njit
def _m_log_ratio_with_shape_derivatives(a, b, z):
    """Positive Kummer-M series and its ``a``/``b`` forward derivatives."""
    term = 1.0
    term_a = 0.0
    term_b = 0.0
    total = 1.0
    total_a = 0.0
    total_b = 0.0
    index_total = 0.0
    index_a = 0.0
    index_b = 0.0
    log_scale = 0.0
    declining = False
    converged = False
    for k in range(1, 10001):
        numerator = a + k - 1.0
        denominator = b + k - 1.0
        factor = numerator * z / (denominator * k)
        if not (factor >= 0.0 and math.isfinite(factor)):
            return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False
        if max(
            abs(term), abs(term_a), abs(term_b), total,
            abs(total_a), abs(total_b), index_total,
            abs(index_a), abs(index_b),
        ) > 1e150:
            term *= 1e-100
            term_a *= 1e-100
            term_b *= 1e-100
            total *= 1e-100
            total_a *= 1e-100
            total_b *= 1e-100
            index_total *= 1e-100
            index_a *= 1e-100
            index_b *= 1e-100
            log_scale -= math.log(1e-100)
        old_term = term
        old_term_a = term_a
        old_term_b = term_b
        factor_a = factor / numerator
        factor_b = -factor / denominator
        term = old_term * factor
        term_a = old_term_a * factor + old_term * factor_a
        term_b = old_term_b * factor + old_term * factor_b
        total += term
        total_a += term_a
        total_b += term_b
        index_total += k * term
        index_a += k * term_a
        index_b += k * term_b
        declining = declining or factor < 1.0
        if declining and term <= 2e-16 * total:
            converged = True
            break
    if not (
        converged and total > 0.0 and math.isfinite(total)
        and math.isfinite(index_total)
    ):
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False
    log_m_a = total_a / total
    log_m_b = total_b / total
    ratio_m = index_total / (total * z)
    ratio_m_a = (
        index_a - index_total * log_m_a
    ) / (total * z)
    ratio_m_b = (
        index_b - index_total * log_m_b
    ) / (total * z)
    return (
        math.log(total) + log_scale, ratio_m, log_m_a, log_m_b,
        ratio_m_a, ratio_m_b, True,
    )


@_density_njit
def _miller_ratio_with_shape_derivatives(a, b, z, terminal_index):
    """Differentiate the backward Miller first-order system in ``a,b``."""
    k_target = max(0, math.ceil(a) - 1)
    a0 = a - k_target
    if not (0.0 < a0 <= 1.0 and terminal_index > k_target):
        return np.nan, np.nan, np.nan, False

    u_next = 1.0
    u_next_a = 0.0
    u_next_b = 0.0
    nu = a0 + terminal_index
    root = math.sqrt(z * z + 4.0 * z * nu)
    denominator = z + root
    v_next = -2.0 * nu / denominator
    v_next_a = -2.0 / denominator + 4.0 * z * nu / (
        root * denominator * denominator
    )
    v_next_b = 0.0

    for k in range(terminal_index - 1, k_target - 1, -1):
        v = v_next - u_next
        v_a = v_next_a - u_next_a
        v_b = v_next_b - u_next_b
        coefficient = a0 + k + 1.0 + z - b
        divisor = a0 + k
        numerator = -z * v_next + coefficient * u_next
        numerator_a = (
            -z * v_next_a + u_next + coefficient * u_next_a
        )
        numerator_b = (
            -z * v_next_b - u_next + coefficient * u_next_b
        )
        u = numerator / divisor
        u_a = (numerator_a * divisor - numerator) / (divisor * divisor)
        u_b = numerator_b / divisor
        if not (
            math.isfinite(u) and math.isfinite(v) and math.isfinite(u_a)
            and math.isfinite(v_a) and math.isfinite(u_b)
            and math.isfinite(v_b)
        ):
            return np.nan, np.nan, np.nan, False
        scale = max(
            abs(u), abs(v), abs(u_a), abs(v_a), abs(u_b), abs(v_b)
        )
        if scale > 1e180:
            u *= 1e-180
            v *= 1e-180
            u_a *= 1e-180
            v_a *= 1e-180
            u_b *= 1e-180
            v_b *= 1e-180
        u_next = u
        v_next = v
        u_next_a = u_a
        v_next_a = v_a
        u_next_b = u_b
        v_next_b = v_b
    if not (u_next > 0.0 and v_next < 0.0):
        return np.nan, np.nan, np.nan, False
    ratio = v_next / u_next
    ratio_a = (v_next_a - ratio * u_next_a) / u_next
    ratio_b = (v_next_b - ratio * u_next_b) / u_next
    return ratio, ratio_a, ratio_b, True


@_density_njit
def _temme_shape_derivative_pair(
    a, b, z, psi_a, psi_b0, rtol, max_index,
):
    """Return ``(logU, L_a, L_b, L_z, route)`` from differentiated recurrences."""
    if not (a > 0.0 and b > 0.0 and z > 0.0):
        return np.nan, np.nan, np.nan, np.nan, _TEMME_ROUTE_INVALID
    # Parameter reduction changes discretely at integers.  Values remain
    # valid there, but this particular differentiated computational graph is
    # not; the public routine uses the smooth positive-integral derivative.
    tolerance = 64.0 * np.finfo(np.float64).eps
    if (
        abs(a - round(a)) <= tolerance * max(1.0, abs(a))
        or abs(b - round(b)) <= tolerance * max(1.0, abs(b))
    ):
        return (
            np.nan, np.nan, np.nan, np.nan,
            _TEMME_ROUTE_DERIVATIVE_NONCONVERGENCE,
        )

    b_steps = max(0, math.ceil(b) - 1)
    b0 = b - b_steps
    a_steps = max(0, math.ceil(a) - 1)
    if b_steps > max_index or a_steps >= max_index:
        return np.nan, np.nan, np.nan, np.nan, _TEMME_ROUTE_INDEX_LIMIT
    (
        log_m, ratio_m, log_m_a, log_m_b, ratio_m_a, ratio_m_b, m_ok,
    ) = _m_log_ratio_with_shape_derivatives(a, b0, z)
    if not m_ok:
        return np.nan, np.nan, np.nan, np.nan, _TEMME_ROUTE_M_SERIES_FAILURE

    terminal = a_steps + max(24, math.ceil(16.0 / math.sqrt(z)))
    if terminal > max_index:
        return np.nan, np.nan, np.nan, np.nan, _TEMME_ROUTE_INDEX_LIMIT
    previous = np.full(4, np.nan, dtype=np.float64)
    estimate = math.inf
    values = np.full(4, np.nan, dtype=np.float64)
    for _ in range(12):
        ratio_u, ratio_u_a, ratio_u_b, miller_ok = (
            _miller_ratio_with_shape_derivatives(a, b0, z, terminal)
        )
        wronskian_denominator = ratio_m - ratio_u
        if miller_ok and wronskian_denominator > 0.0:
            values[0] = (
                math.lgamma(b0) - math.lgamma(a) - b0 * math.log(z) + z
                - log_m - math.log(wronskian_denominator)
            )
            values[1] = (
                -psi_a - log_m_a
                - (ratio_m_a - ratio_u_a) / wronskian_denominator
            )
            values[2] = (
                psi_b0 - math.log(z) - log_m_b
                - (ratio_m_b - ratio_u_b) / wronskian_denominator
            )
            values[3] = ratio_u
            if math.isfinite(previous[0]):
                estimate = 0.0
                for component in range(4):
                    delta = abs(values[component] - previous[component]) / max(
                        1.0, abs(values[component])
                    )
                    estimate = max(estimate, delta)
                if estimate <= max(50.0 * rtol, 5e-11):
                    break
            previous = values.copy()
        if terminal >= max_index:
            break
        terminal = min(
            max_index, max(terminal + 12, math.ceil(1.35 * terminal))
        )
    if not (
        math.isfinite(values[0]) and math.isfinite(values[1])
        and math.isfinite(values[2]) and math.isfinite(values[3])
        and values[3] < 0.0 and estimate <= max(50.0 * rtol, 5e-11)
    ):
        return (
            np.nan, np.nan, np.nan, np.nan,
            _TEMME_ROUTE_DERIVATIVE_NONCONVERGENCE,
        )

    log_u, l_a, l_b, ratio_u = values
    ratio_u_a = ratio_u_a
    ratio_u_b = ratio_u_b
    for j in range(b_steps):
        scale = 1.0 - ratio_u
        if not (scale > 0.0 and math.isfinite(scale)):
            return (
                np.nan, np.nan, np.nan, np.nan,
                _TEMME_ROUTE_B_RECURRENCE_FAILURE,
            )
        log_u += math.log(scale)
        l_a -= ratio_u_a / scale
        l_b -= ratio_u_b / scale
        b_current = b0 + j
        numerator = b_current * ratio_u - a
        next_ratio = numerator / (z * scale)
        next_ratio_a = (
            b_current * ratio_u_a - 1.0
        ) / (z * scale) + numerator * ratio_u_a / (z * scale * scale)
        next_ratio_b = (
            ratio_u + b_current * ratio_u_b
        ) / (z * scale) + numerator * ratio_u_b / (z * scale * scale)
        ratio_u = next_ratio
        ratio_u_a = next_ratio_a
        ratio_u_b = next_ratio_b
        if not (
            math.isfinite(log_u) and math.isfinite(l_a)
            and math.isfinite(l_b) and math.isfinite(ratio_u)
            and math.isfinite(ratio_u_a) and math.isfinite(ratio_u_b)
            and ratio_u < 0.0
        ):
            return (
                np.nan, np.nan, np.nan, np.nan,
                _TEMME_ROUTE_B_RECURRENCE_FAILURE,
            )
    return log_u, l_a, l_b, ratio_u, _TEMME_ROUTE_MILLER


@_density_njit
def _temme_shape_derivative_batch_core(
    a, b, z, psi_a, psi_b0, rtol, max_index,
):
    count = a.size
    values = np.empty((count, 4), dtype=np.float64)
    routes = np.empty(count, dtype=np.int64)
    for index in range(count):
        (
            values[index, 0], values[index, 1], values[index, 2],
            values[index, 3], routes[index],
        ) = _temme_shape_derivative_pair(
            a[index], b[index], z[index], psi_a[index], psi_b0[index],
            rtol, max_index,
        )
    return values, routes


def _log_hyperu_temme_derivative_batch(a, b, z, *, rtol=_HYPERU_TEMME_RTOL):
    """Route-batched ``(logU,L_a,L_b,L_z)`` Temme/Wronskian evaluator."""
    a, b, z = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
        np.asarray(z, dtype=np.float64),
    )
    flat_a = np.ascontiguousarray(a.ravel())
    flat_b = np.ascontiguousarray(b.ravel())
    flat_z = np.ascontiguousarray(z.ravel())
    b_steps = np.maximum(0.0, np.ceil(flat_b) - 1.0)
    b0 = flat_b - b_steps
    values, routes = _temme_shape_derivative_batch_core(
        flat_a, flat_b, flat_z,
        np.ascontiguousarray(digamma(flat_a)),
        np.ascontiguousarray(digamma(b0)),
        rtol, _HYPERU_TEMME_MAX_INDEX,
    )
    return values.reshape(a.shape + (4,)), routes.reshape(a.shape)


def _contiguous_residual_from_logs(log_u, log_next_a, log_prev_b, a):
    """Relative residual of ``a U(a+1,b,z)+U(a,b-1,z)=U(a,b,z)``."""
    if not np.all(np.isfinite([log_u, log_next_a, log_prev_b])):
        return np.inf
    log_ratio = np.logaddexp(np.log(a) + log_next_a, log_prev_b) - log_u
    return abs(np.expm1(log_ratio))


def _log_hyperu_integral_scalar(a, b, z, *, epsrel=2e-12, limit=250):
    """Return ``log(U(a,b,z))`` from a scaled positive integral.

    For ``a > 0`` and ``z > 0``,

    ``Gamma(a) U(a,b,z) = integral exp(-z*t) t**(a-1)
                                      (1+t)**(b-a-1) dt``.

    Setting ``t=exp(s)`` gives an integral over the real line with log
    integrand

    ``h(s) = -z exp(s) + a*s + (b-a-1) log(1+exp(s))``.

    We subtract the exact saddle height before quadrature.  The resulting
    integrand is non-negative and of order one even when ``U`` itself would
    overflow or underflow.  The function is deliberately scalar: it is the
    trustworthy fallback/oracle, while the ordinary regime is vectorized.
    """
    a = float(a)
    b = float(b)
    z = float(z)
    if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(z)):
        return np.nan
    if a <= 0.0 or z <= 0.0:
        return np.nan

    # Positive root of z*t^2 - (b-1-z)*t - a = 0.  The branch avoids
    # cancellation for either sign of d.
    d = b - 1.0 - z
    root = np.hypot(d, 2.0 * np.sqrt(a * z))
    if d >= 0.0:
        t0 = (d + root) / (2.0 * z)
    else:
        t0 = 2.0 * a / (root - d)
    s0 = np.log(t0)

    def log_integrand(s):
        # quad can probe very far into the right tail.  At this point the
        # -z*exp(s) term dominates exactly, so returning -inf is safe.
        if s > 700.0:
            return -np.inf
        t = np.exp(s)
        return -z * t + a * s + (b - a - 1.0) * np.logaddexp(0.0, s)

    h0 = log_integrand(s0)
    try:
        if a < 0.05:
            # As a -> 0 the left tail decays only as exp(a*s).  Map that
            # semi-infinite tail to y in [0,1] so its limiting integrand is
            # constant instead of asking adaptive quadrature to traverse a
            # width of order 1/a in s-space.
            # If the saddle is far to the right, mapping the whole interval
            # (-inf,s0] to y in [0,1] creates a boundary layer at y=1 that
            # fixed-precision quadrature can miss.  End the tail map at zero
            # and integrate the remaining finite interval separately.
            lower_anchor = min(s0, 0.0) - 24.0

            def lower_integrand(y):
                if y <= 0.0:
                    return np.exp(a * lower_anchor - h0) / a
                s = lower_anchor + np.log(y) / a
                return np.exp(
                    log_integrand(s) - h0 - np.log(a) - np.log(y)
                )

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", IntegrationWarning)
                lower, lower_error = quad(
                    lower_integrand, 0.0, 1.0,
                    epsabs=epsrel, epsrel=epsrel, limit=limit,
                )
                middle, middle_error = (0.0, 0.0)
                if lower_anchor < s0:
                    middle, middle_error = quad(
                        lambda s: np.exp(log_integrand(s) - h0),
                        lower_anchor, s0,
                        epsabs=epsrel, epsrel=epsrel, limit=limit,
                    )
                upper, upper_error = quad(
                    lambda s: np.exp(log_integrand(s) - h0),
                    s0, np.inf,
                    epsabs=epsrel, epsrel=epsrel, limit=limit,
                )
            integral = lower + middle + upper
            error = lower_error + middle_error + upper_error
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("error", IntegrationWarning)
                lower, lower_error = quad(
                    lambda s: np.exp(log_integrand(s) - h0),
                    -np.inf, s0,
                    epsabs=epsrel,
                    epsrel=epsrel,
                    limit=limit,
                )
                upper, upper_error = quad(
                    lambda s: np.exp(log_integrand(s) - h0),
                    s0, np.inf,
                    epsabs=epsrel,
                    epsrel=epsrel,
                    limit=limit,
                )
            integral = lower + upper
            error = lower_error + upper_error
    except (IntegrationWarning, ValueError, OverflowError):
        return np.nan

    if not np.isfinite(integral) or integral <= 0.0:
        return np.nan
    # Reject a quadrature result whose own error estimate is not compatible
    # with the requested relative tolerance.
    if np.isfinite(error) and error > max(20.0 * epsrel * integral, 1e-13):
        return np.nan
    return h0 + np.log(integral) - gammaln(a)


def _log_hyperu_integral_task(argument):
    """Pickle-safe process-pool entry point for one value integral."""
    a, b, z, epsrel, limit = argument
    return _log_hyperu_integral_scalar(a, b, z, epsrel=epsrel, limit=limit)


def _evaluate_log_hyperu_integral_group(
    a, b, z, *, epsrel=2e-12, limit=250, workers=1, executor="thread"
):
    """Evaluate an ordered scalar-quadrature group concurrently if requested."""
    workers = int(workers)
    if workers < 1:
        raise ValueError("integral workers must be a positive integer")
    if executor not in {"thread", "process"}:
        raise ValueError("integral executor must be 'thread' or 'process'")
    allocated_slots = os.environ.get("NSLOTS")
    if (
        executor == "process" and allocated_slots is not None
        and workers > int(allocated_slots)
    ):
        raise ValueError(
            f"integral workers ({workers}) exceed SGE NSLOTS ({allocated_slots})"
        )
    arguments = list(zip(
        np.asarray(a, dtype=np.float64).ravel(),
        np.asarray(b, dtype=np.float64).ravel(),
        np.asarray(z, dtype=np.float64).ravel(),
    ))

    def evaluate(argument):
        return _log_hyperu_integral_scalar(
            *argument, epsrel=epsrel, limit=limit
        )

    if workers == 1 or len(arguments) < 2:
        return np.asarray([evaluate(argument) for argument in arguments])
    # map preserves input order for both executor classes.  Processes provide
    # actual CPU parallelism for Python quadrature callbacks; threads are a
    # lower-overhead option for runtimes whose callback releases the GIL.
    if executor == "process":
        tasks = [(*argument, epsrel, limit) for argument in arguments]
        chunksize = max(1, len(tasks) // (8 * workers))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            return np.fromiter(
                pool.map(_log_hyperu_integral_task, tasks, chunksize=chunksize),
                dtype=np.float64,
            )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return np.fromiter(pool.map(evaluate, arguments), dtype=np.float64)


def log_hyperu_integral(
    a, b, z, *, epsrel=2e-12, limit=250, workers=1, executor="thread"
):
    """Vectorized public wrapper for the scaled-integral ``log(U)`` oracle."""
    a, b, z = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
        np.asarray(z, dtype=np.float64),
    )
    out = _evaluate_log_hyperu_integral_group(
        a, b, z, epsrel=epsrel, limit=limit, workers=workers,
        executor=executor,
    )
    return out.reshape(a.shape)


def _log_hyperu_integral_stats_scalar(a, b, z, *, epsrel=3e-11, limit=250):
    """Return ``log(U)`` and its three parameter derivatives.

    Differentiating the positive integral under its integral sign gives

    ``L_a = E[log(t)-log(1+t)]-digamma(a)``,
    ``L_b = E[log(1+t)]``, and ``L_z = -E[t]``,

    where the expectation is under the normalized integral weight.  Thus the
    shape derivatives are analytical expectations, not finite differences of
    a fragile special-function call.
    """
    a = float(a)
    b = float(b)
    z = float(z)
    if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(z)):
        return np.full(4, np.nan)
    if a <= 0.0 or z <= 0.0:
        return np.full(4, np.nan)

    d = b - 1.0 - z
    root = np.hypot(d, 2.0 * np.sqrt(a * z))
    t0 = (d + root) / (2.0 * z) if d >= 0.0 else 2.0 * a / (root - d)
    s0 = np.log(t0)

    def log_integrand(s):
        if s > 700.0:
            return -np.inf
        return (
            -z * np.exp(s) + a * s
            + (b - a - 1.0) * np.logaddexp(0.0, s)
        )

    h0 = log_integrand(s0)

    def weighted(s, log_jacobian=0.0):
        if not np.isfinite(s) or s > 700.0:
            return np.zeros(4)
        log1p = np.logaddexp(0.0, s)
        base = np.exp(log_integrand(s) - h0 + log_jacobian)
        t = np.exp(s)
        return base * np.array([1.0, s - log1p, log1p, -t])

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", IntegrationWarning)
            if a < 0.05:
                lower_anchor = min(s0, 0.0) - 24.0

                def lower_weighted(y):
                    if y <= 0.0:
                        return np.zeros(4)
                    s = lower_anchor + np.log(y) / a
                    return weighted(s, -np.log(a) - np.log(y))

                lower, lower_error = quad_vec(
                    lower_weighted, 0.0, 1.0,
                    epsabs=epsrel, epsrel=epsrel, limit=limit,
                )
                middle = np.zeros(4)
                middle_error = 0.0
                if lower_anchor < s0:
                    middle, middle_error = quad_vec(
                        weighted, lower_anchor, s0,
                        epsabs=epsrel, epsrel=epsrel, limit=limit,
                    )
                upper, upper_error = quad_vec(
                    weighted, s0, np.inf,
                    epsabs=epsrel, epsrel=epsrel, limit=limit,
                )
                moments = lower + middle + upper
                error = lower_error + middle_error + upper_error
            else:
                lower, lower_error = quad_vec(
                    weighted, -np.inf, s0,
                    epsabs=epsrel, epsrel=epsrel, limit=limit,
                )
                upper, upper_error = quad_vec(
                    weighted, s0, np.inf,
                    epsabs=epsrel, epsrel=epsrel, limit=limit,
                )
                moments = lower + upper
                error = lower_error + upper_error
    except (IntegrationWarning, ValueError, OverflowError, FloatingPointError):
        return np.full(4, np.nan)

    integral = moments[0]
    if not np.isfinite(integral) or integral <= 0.0:
        return np.full(4, np.nan)
    if np.isfinite(error) and error > max(50.0 * epsrel * np.linalg.norm(moments), 1e-12):
        return np.full(4, np.nan)
    log_u = h0 + np.log(integral) - gammaln(a)
    return np.array([
        log_u,
        moments[1] / integral - digamma(a),
        moments[2] / integral,
        moments[3] / integral,
    ])


def _log_hyperu_integral_derivative_task(argument):
    """Pickle-safe process-pool entry point for one derivative integral."""
    a, b, z, epsrel, limit = argument
    return _log_hyperu_integral_stats_scalar(
        a, b, z, epsrel=epsrel, limit=limit
    )


def _evaluate_log_hyperu_integral_derivative_group(
    a, b, z, *, epsrel=3e-11, limit=250, workers=1, executor="thread",
):
    """Ordered, optionally parallel group of positive-integral derivatives."""
    workers = int(workers)
    if workers < 1:
        raise ValueError("integral workers must be a positive integer")
    if executor not in {"thread", "process"}:
        raise ValueError("integral executor must be 'thread' or 'process'")
    allocated_slots = os.environ.get("NSLOTS")
    if (
        executor == "process" and allocated_slots is not None
        and workers > int(allocated_slots)
    ):
        raise ValueError(
            f"integral workers ({workers}) exceed SGE NSLOTS ({allocated_slots})"
        )
    arguments = list(zip(
        np.asarray(a, dtype=np.float64).ravel(),
        np.asarray(b, dtype=np.float64).ravel(),
        np.asarray(z, dtype=np.float64).ravel(),
    ))

    def evaluate(argument):
        return _log_hyperu_integral_stats_scalar(
            *argument, epsrel=epsrel, limit=limit
        )

    if workers == 1 or len(arguments) < 2:
        return np.asarray([evaluate(argument) for argument in arguments])
    if executor == "process":
        tasks = [(*argument, epsrel, limit) for argument in arguments]
        chunksize = max(1, len(tasks) // (8 * workers))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            return np.asarray(list(pool.map(
                _log_hyperu_integral_derivative_task, tasks,
                chunksize=chunksize,
            )))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return np.asarray(list(pool.map(evaluate, arguments)))


def log_hyperu_integral_derivatives(
    a, b, z, *, epsrel=3e-11, limit=250, workers=1, executor="thread",
):
    """Vectorized ``(log U, d_a log U, d_b log U, d_z log U)`` oracle."""
    a, b, z = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
        np.asarray(z, dtype=np.float64),
    )
    out = _evaluate_log_hyperu_integral_derivative_group(
        a, b, z, epsrel=epsrel, limit=limit, workers=workers,
        executor=executor,
    )
    return out.reshape(a.shape + (4,))


def log_hyperu_with_derivatives(
    a, b, z, *, method="gil", epsrel=3e-11, integral_workers=1,
    integral_executor="thread", route_tracker=None,
):
    """Production ``(logU,L_a,L_b,L_z)`` with certified integral fallback.

    The ordinary route differentiates the positive-M normalization, backward
    Miller ratios, Wronskian, and forward ``b`` recurrence analytically.  A
    point is admitted only when all four outputs stabilize as the Miller
    terminal index grows.  Boundary, integer-reduction, work-limit, and failed
    certificates are evaluated from the positive integral instead.
    """
    if method not in {"gil", "certified", "temme", "integral"}:
        raise ValueError("derivative method must be 'gil', 'certified', 'temme', or 'integral'")
    a, b, z = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
        np.asarray(z, dtype=np.float64),
    )
    if method == "integral":
        result = log_hyperu_integral_derivatives(
            a, b, z, epsrel=epsrel, workers=integral_workers,
            executor=integral_executor,
        )
        _record_route(route_tracker, "hyperu_derivative.explicit.integral", a.size)
        return result
    if method == "temme":
        result, routes = _log_hyperu_temme_derivative_batch(a, b, z)
        for code, name in _TEMME_ROUTE_NAMES.items():
            _record_route(
                route_tracker, f"hyperu_derivative.explicit.temme.{name}",
                np.count_nonzero(routes == code),
            )
        return result

    flat_a = np.ascontiguousarray(a.ravel())
    flat_b = np.ascontiguousarray(b.ravel())
    flat_z = np.ascontiguousarray(z.ravel())
    result = np.full((flat_a.size, 4), np.nan, dtype=np.float64)
    valid = (flat_a > 0.0) & (flat_z > 0.0)
    boundary = valid & (
        (flat_a < 1e-3) | (flat_b < 1e-3)
        | (np.abs(flat_b - flat_a) < 1e-3)
    )
    work = (
        np.maximum(0.0, np.ceil(flat_a) - 1.0)
        + np.maximum(0.0, np.ceil(flat_b) - 1.0)
        + np.maximum(24.0, np.ceil(16.0 / np.sqrt(np.maximum(flat_z, 1e-300))))
    )
    candidates = np.flatnonzero(
        valid & ~boundary & (work <= _HYPERU_TEMME_PRODUCTION_WORK_LIMIT)
    )
    routes = np.empty(0, dtype=np.int64)
    if candidates.size:
        temme, routes = _log_hyperu_temme_derivative_batch(
            flat_a[candidates], flat_b[candidates], flat_z[candidates]
        )
        temme = temme.reshape((-1, 4))
        routes = routes.ravel()
        success = (
            (routes == _TEMME_ROUTE_MILLER)
            & np.all(np.isfinite(temme), axis=1)
        )
        accepted = candidates[success]
        result[accepted] = temme[success]
        _record_route(
            route_tracker, "hyperu_derivative.temme.miller_wronskian",
            accepted.size,
        )
    unresolved = valid & ~np.all(np.isfinite(result), axis=1)
    fallback = np.flatnonzero(unresolved)
    if fallback.size:
        result[fallback] = _evaluate_log_hyperu_integral_derivative_group(
            flat_a[fallback], flat_b[fallback], flat_z[fallback],
            epsrel=epsrel, workers=integral_workers,
            executor=integral_executor,
        )
        _record_route(
            route_tracker, "hyperu_derivative.terminal_integral", fallback.size
        )
    _record_route(
        route_tracker, "hyperu_derivative.invalid", np.count_nonzero(~valid)
    )
    # The recurrence supplies derivatives of the exact mathematical U, while
    # the ordinary production dispatcher may use the certified small or
    # asymptotic value route.  Return that same production value in column zero
    # so an optimizer using ``jac=True`` sees exactly the objective reported by
    # ``closed_form_log_density``; columns one through three remain the
    # analytical recurrence/integral derivatives.
    production_value = _log_hyperu_production_batched(
        flat_a,
        flat_b,
        flat_z,
        no_integral=False,
        route_tracker=route_tracker,
        terminal_workers=integral_workers,
        terminal_executor=integral_executor,
    )
    result[:, 0] = production_value
    return result.reshape(a.shape + (4,))


def _log_hyperu_scalar(a, b, z, method="gil", *, route_tracker=None):
    """Compute a scalar ``log(U)`` with an explicit numerical policy.

    ``gil`` (and the descriptive alias ``certified``) is the production
    policy.  It dispatches to the cancellation-safe small-parameter series,
    the recurrence-certified large-parameter expansion, or the independent
    Temme-style moderate engine. The positive integral is the final fallback.
    ``gil_no_integral`` follows the identical production policy but returns
    ``NaN`` whenever that policy would enter the terminal integral. It is a
    fail-closed coverage audit, not a production likelihood. ``temme`` selects
    only the moderate engine, and ``integral`` selects only the reference.
    """
    a = float(a)
    b = float(b)
    z = float(z)
    if a <= 0.0 or z <= 0.0:
        _record_route(route_tracker, "hyperu.invalid")
        return np.nan
    if method not in {
        "gil", "certified", "gil_no_integral", "certified_no_integral",
        "temme", "integral",
    }:
        raise ValueError(
            "hyperu method must be 'gil', 'certified', 'gil_no_integral', "
            "'certified_no_integral', 'temme', or 'integral'"
        )

    if method == "integral":
        value = _log_hyperu_integral_scalar(a, b, z)
        _record_route(route_tracker, "hyperu.explicit.integral")
        return value
    if method == "temme":
        value, _, info = _log_hyperu_temme_pair_scalar(a, b, z)
        _record_route(route_tracker, f"hyperu.explicit.temme.{info['route']}")
        return value
    no_integral = method in {"gil_no_integral", "certified_no_integral"}
    if method in {
        "gil", "certified", "gil_no_integral", "certified_no_integral"
    }:
        small_log, _, _ = _hyperu_small_series_scalar(a, b, z)
        if np.isfinite(small_log):
            _record_route(route_tracker, "hyperu.small_series")
            return small_log

        # Contiguous residuals can be deceptively small when several related
        # candidates share the same loss of relative precision near a
        # vanishing shape.  The positive integral is inexpensive in this rare
        # boundary regime and remains well conditioned after the lower-tail map.
        if a < 1e-3 or b < 1e-3 or abs(b - a) < 1e-3:
            if no_integral:
                _record_route(route_tracker, "hyperu.uncovered.boundary")
                return np.nan
            value = _log_hyperu_integral_scalar(a, b, z)
            _record_route(route_tracker, "hyperu.terminal_integral.boundary")
            return value

        if z >= _HYPERU_ASYMPTOTIC_Z:
            large_log, last_correction = _log_hyperu_uniform_asymptotic_scalar(a, b, z)
            large_next, _ = _log_hyperu_uniform_asymptotic_scalar(a + 1.0, b, z)
            large_prev, _ = _log_hyperu_uniform_asymptotic_scalar(a, b - 1.0, z)
            residual = _contiguous_residual_from_logs(
                large_log, large_next, large_prev, a
            )
            if (
                np.isfinite(large_log)
                and last_correction <= _HYPERU_ASYMPTOTIC_CORRECTION_TOL
                and residual <= _HYPERU_RECURRENCE_TOL
            ):
                _record_route(route_tracker, "hyperu.asymptotic")
                return large_log

        # Bound recurrence work by the validated Temme index limit.  Ordinary
        # production arrays execute this loop in one compiled batch when Numba
        # is installed; the same route policy remains available in pure Python.
        recurrence_work = (
            max(0, math.ceil(a) - 1)
            + max(0, math.ceil(b) - 1)
            + max(24, math.ceil(16.0 / math.sqrt(z)))
        )
        if recurrence_work <= _HYPERU_TEMME_PRODUCTION_WORK_LIMIT:
            temme_log, _, temme_info = _log_hyperu_temme_pair_scalar(a, b, z)
            if temme_info["converged"] and np.isfinite(temme_log):
                _record_route(
                    route_tracker, f"hyperu.temme.{temme_info['route']}"
                )
                return temme_log
            terminal_reason = f"temme_failure.{temme_info['route']}"
        else:
            terminal_reason = "work_limit"

    if no_integral:
        _record_route(route_tracker, f"hyperu.uncovered.{terminal_reason}")
        return np.nan
    value = _log_hyperu_integral_scalar(a, b, z)
    _record_route(route_tracker, f"hyperu.terminal_integral.{terminal_reason}")
    return value


def _log_hyperu_production_batched(
    a, b, z, *, no_integral=False, route_tracker=None, terminal_workers=1,
    terminal_executor="thread",
):
    """Evaluate the production policy by numerical route rather than point.

    Route selection is vectorized.  Temme/Miller and the small-series
    recurrences are passed as contiguous arrays to compiled loops when Numba
    is installed.  The adaptive terminal integrals remain independent scalar
    problems but their selected group can be evaluated concurrently.
    """
    a, b, z = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
        np.asarray(z, dtype=np.float64),
    )
    original_shape = a.shape
    flat_a = np.ascontiguousarray(a.ravel())
    flat_b = np.ascontiguousarray(b.ravel())
    flat_z = np.ascontiguousarray(z.ravel())
    count = flat_a.size
    out = np.full(count, np.nan, dtype=np.float64)
    valid = (flat_a > 0.0) & (flat_z > 0.0)
    unresolved = valid.copy()
    _record_route(route_tracker, "hyperu.invalid", np.count_nonzero(~valid))

    # The small-series eligibility box is known before evaluation.  Failed
    # series candidates continue through the same boundary/asymptotic/Temme
    # policy as the scalar dispatcher.
    small_candidates = np.flatnonzero(
        unresolved
        & (flat_a < _HYPERU_SMALL_LIMIT)
        & (flat_b > 0.0)
        & (flat_b < _HYPERU_SMALL_LIMIT)
        & (flat_z < _HYPERU_SMALL_Z)
    )
    if small_candidates.size:
        small_log, _, _ = _hyperu_small_series_batch(
            flat_a[small_candidates],
            flat_b[small_candidates],
            flat_z[small_candidates],
        )
        small_log = np.asarray(small_log).ravel()
        successful = np.isfinite(small_log)
        small_success = small_candidates[successful]
        out[small_success] = small_log[successful]
        unresolved[small_success] = False
    else:
        small_success = np.empty(0, dtype=np.int64)
    _record_route(route_tracker, "hyperu.small_series", small_success.size)

    boundary = unresolved & (
        (flat_a < 1e-3)
        | (flat_b < 1e-3)
        | (np.abs(flat_b - flat_a) < 1e-3)
    )
    boundary_indices = np.flatnonzero(boundary)
    if no_integral:
        _record_route(
            route_tracker, "hyperu.uncovered.boundary", boundary_indices.size
        )
    else:
        out[boundary_indices] = _evaluate_log_hyperu_integral_group(
            flat_a[boundary_indices], flat_b[boundary_indices],
            flat_z[boundary_indices], workers=terminal_workers,
            executor=terminal_executor,
        )
        _record_route(
            route_tracker,
            "hyperu.terminal_integral.boundary",
            boundary_indices.size,
        )
    unresolved[boundary_indices] = False

    asymptotic_indices = np.flatnonzero(
        unresolved & (flat_z >= _HYPERU_ASYMPTOTIC_Z)
    )
    if asymptotic_indices.size:
        aa = flat_a[asymptotic_indices]
        bb = flat_b[asymptotic_indices]
        zz = flat_z[asymptotic_indices]
        large_log, last_correction = _log_hyperu_uniform_asymptotic_batch(
            aa, bb, zz
        )
        large_next, _ = _log_hyperu_uniform_asymptotic_batch(
            aa + 1.0, bb, zz
        )
        large_prev, _ = _log_hyperu_uniform_asymptotic_batch(
            aa, bb - 1.0, zz
        )
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            residual = np.abs(np.expm1(
                np.logaddexp(np.log(aa) + large_next, large_prev) - large_log
            ))
        accepted = (
            np.isfinite(large_log)
            & (last_correction <= _HYPERU_ASYMPTOTIC_CORRECTION_TOL)
            & (residual <= _HYPERU_RECURRENCE_TOL)
        )
        accepted_indices = asymptotic_indices[accepted]
        out[accepted_indices] = large_log[accepted]
        unresolved[accepted_indices] = False
        _record_route(
            route_tracker, "hyperu.asymptotic", accepted_indices.size
        )

    recurrence_work = np.full(count, np.inf, dtype=np.float64)
    work_indices = np.flatnonzero(unresolved)
    if work_indices.size:
        recurrence_work[work_indices] = (
            np.maximum(0.0, np.ceil(flat_a[work_indices]) - 1.0)
            + np.maximum(0.0, np.ceil(flat_b[work_indices]) - 1.0)
            + np.maximum(
                24.0,
                np.ceil(16.0 / np.sqrt(flat_z[work_indices])),
            )
        )
    recurrence = unresolved & (
        recurrence_work <= _HYPERU_TEMME_PRODUCTION_WORK_LIMIT
    )
    recurrence_indices = np.flatnonzero(recurrence)
    terminal_reason = np.full(count, -1, dtype=np.int64)
    terminal_reason[unresolved & ~recurrence] = 0  # work limit

    if recurrence_indices.size:
        temme_log, _, temme_route = _log_hyperu_temme_batch(
            flat_a[recurrence_indices],
            flat_b[recurrence_indices],
            flat_z[recurrence_indices],
        )
        temme_log = np.asarray(temme_log).ravel()
        temme_route = np.asarray(temme_route).ravel()
        temme_success = (
            np.isfinite(temme_log)
            & (
                (temme_route == _TEMME_ROUTE_POLYNOMIAL)
                | (temme_route == _TEMME_ROUTE_MILLER)
            )
        )
        successful_indices = recurrence_indices[temme_success]
        out[successful_indices] = temme_log[temme_success]
        unresolved[successful_indices] = False
        for code in (_TEMME_ROUTE_POLYNOMIAL, _TEMME_ROUTE_MILLER):
            route_count = np.count_nonzero(temme_success & (temme_route == code))
            _record_route(
                route_tracker, f"hyperu.temme.{_TEMME_ROUTE_NAMES[code]}",
                route_count,
            )
        failed_local = ~temme_success
        failed_indices = recurrence_indices[failed_local]
        terminal_reason[failed_indices] = 10 + temme_route[failed_local]

    terminal_indices = np.flatnonzero(unresolved)
    if terminal_indices.size:
        for reason_code in np.unique(terminal_reason[terminal_indices]):
            selected = terminal_indices[
                terminal_reason[terminal_indices] == reason_code
            ]
            if reason_code == 0:
                reason = "work_limit"
            else:
                route_code = int(reason_code - 10)
                reason = f"temme_failure.{_TEMME_ROUTE_NAMES[route_code]}"
            prefix = "hyperu.uncovered" if no_integral else "hyperu.terminal_integral"
            if not no_integral:
                out[selected] = _evaluate_log_hyperu_integral_group(
                    flat_a[selected], flat_b[selected], flat_z[selected],
                    workers=terminal_workers,
                    executor=terminal_executor,
                )
            _record_route(route_tracker, f"{prefix}.{reason}", selected.size)

    return out.reshape(original_shape)


def _log_hyperu_vectorized(
    a, b, z, method="gil", *, route_tracker=None, terminal_workers=1,
    terminal_executor="thread",
):
    """Vectorized ``log(U)`` using the selected backend."""
    a, b, z = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
        np.asarray(z, dtype=np.float64),
    )
    if method == "integral":
        out = log_hyperu_integral(
            a, b, z, workers=terminal_workers, executor=terminal_executor
        )
        _record_route(route_tracker, "hyperu.explicit.integral", a.size)
        return out
    if method == "temme":
        if route_tracker is None:
            return log_hyperu_temme(a, b, z)
        out = np.empty(a.shape, dtype=np.float64)
        for idx in np.ndindex(a.shape):
            out[idx], _, info = _log_hyperu_temme_pair_scalar(
                a[idx], b[idx], z[idx]
            )
            _record_route(
                route_tracker, f"hyperu.explicit.temme.{info['route']}"
            )
        return out
    if method not in {
        "gil", "certified", "gil_no_integral", "certified_no_integral",
        "gil_scalar", "certified_scalar", "gil_no_integral_scalar",
        "certified_no_integral_scalar",
    }:
        raise ValueError(
            "hyperu method must be 'gil', 'certified', 'gil_no_integral', "
            "'certified_no_integral', 'gil_scalar', "
            "'gil_no_integral_scalar', 'temme', or 'integral'"
        )

    if method in {"gil", "certified", "gil_no_integral", "certified_no_integral"}:
        return _log_hyperu_production_batched(
            a,
            b,
            z,
            no_integral=method in {"gil_no_integral", "certified_no_integral"},
            route_tracker=route_tracker,
            terminal_workers=terminal_workers,
            terminal_executor=terminal_executor,
        )

    scalar_method = (
        "gil_no_integral"
        if method in {"gil_no_integral_scalar", "certified_no_integral_scalar"}
        else "gil"
    )
    out = np.empty(a.shape, dtype=np.float64)
    for idx in np.ndindex(a.shape):
        out[idx] = _log_hyperu_scalar(
            a[idx], b[idx], z[idx], method=scalar_method,
            route_tracker=route_tracker,
        )
    return out


def density_engine_info():
    """Return reproducibility metadata for the production density engine."""
    return {
        "dispatcher": "route_batched",
        "temme_loop": "numba" if HAS_NUMBA_DENSITY else "python",
        "numba_available": bool(HAS_NUMBA_DENSITY),
        "temme_compiled": bool(
            HAS_NUMBA_DENSITY
            and getattr(_numba_temme_batch, "signatures", ())
        ),
        "small_series_loop": "numba" if HAS_NUMBA_DENSITY else "python",
        "small_series_compiled": bool(
            HAS_NUMBA_DENSITY
            and getattr(_numba_small_series_batch, "signatures", ())
        ),
        "uniform_asymptotic_max_retained_order": (
            _HYPERU_ASYMPTOTIC_MAX_RETAINED_ORDER
        ),
        "uniform_asymptotic_error_indicator": "first_omitted_term",
        "uniform_asymptotic_indicator_tolerance": (
            _HYPERU_ASYMPTOTIC_CORRECTION_TOL
        ),
        "uniform_asymptotic_recurrence_tolerance": _HYPERU_RECURRENCE_TOL,
        "shape_derivative_engine": "differentiated_temme_wronskian",
        "shape_derivative_compiled": bool(
            HAS_NUMBA_DENSITY
            and getattr(_temme_shape_derivative_batch_core, "signatures", ())
        ),
        "terminal_integral": "scipy.integrate.quad_ordered_thread_or_process_group",
        "terminal_integral_parallel": True,
        "production_fallback_enabled": True,
    }


def log_hyperu_and_z_derivative(
    a, b, z, *, method="gil", route_tracker=None
):
    """Return ``log(U(a,b,z))`` and ``d log(U)/dz``.

    The small region uses the paper's jointly computed series derivative.  In
    all other regions the exact identity
    ``U'(a,b,z)=-a U(a+1,b+1,z)`` is evaluated in log scale.
    """
    a, b, z = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
        np.asarray(z, dtype=np.float64),
    )
    log_u = np.empty(a.shape, dtype=np.float64)
    dlogu_dz = np.empty(a.shape, dtype=np.float64)
    for idx in np.ndindex(a.shape):
        small_log, small_derivative, _ = _hyperu_small_series_scalar(
            a[idx], b[idx], z[idx]
        ) if method in {
            "gil", "certified", "gil_no_integral", "certified_no_integral"
        } else (np.nan, np.nan, 0)
        if np.isfinite(small_log):
            log_u[idx] = small_log
            dlogu_dz[idx] = small_derivative
            _record_route(route_tracker, "hyperu.small_series")
            continue
        if method == "temme":
            base, derivative, info = _log_hyperu_temme_pair_scalar(
                a[idx], b[idx], z[idx]
            )
            log_u[idx] = base
            dlogu_dz[idx] = derivative
            _record_route(
                route_tracker, f"hyperu.explicit.temme.{info['route']}"
            )
            continue
        base = _log_hyperu_scalar(
            a[idx], b[idx], z[idx], method=method,
            route_tracker=route_tracker,
        )
        shifted = _log_hyperu_scalar(
            a[idx] + 1.0, b[idx] + 1.0, z[idx], method=method,
            route_tracker=route_tracker,
        )
        log_u[idx] = base
        dlogu_dz[idx] = (
            -a[idx] * np.exp(shifted - base)
            if np.isfinite(base) and np.isfinite(shifted) else np.nan
        )
    return log_u, dlogu_dz


def closed_form_log_density(
    x, p, n, sigma_p, sigma_n, *, hyperu_method="gil", route_tracker=None,
    terminal_workers=1, terminal_executor="thread",
):
    """Evaluate the analytical BEGE log density.

    The innovation is

    ``X = (G_p-p*sigma_p) - (G_n-n*sigma_n)``,

    with independent gamma variables of shapes ``p,n`` and scales
    ``sigma_p,sigma_n``.  Writing ``d=x+p*sigma_p-n*sigma_n`` and
    ``lambda=1/sigma_p+1/sigma_n`` gives a substantially simpler expression
    than the Whittaker form used in the original implementation.

    At ``d=0`` the exact limiting density is used.  It is infinite when
    ``p+n <= 1``; this is a genuine integrable cusp, not numerical failure.
    """
    x, p, n = np.broadcast_arrays(
        np.atleast_1d(np.asarray(x, dtype=np.float64)),
        np.asarray(p, dtype=np.float64),
        np.asarray(n, dtype=np.float64),
    )
    sigma_p = float(sigma_p)
    sigma_n = float(sigma_n)
    out = np.full(x.shape, np.nan, dtype=np.float64)
    if sigma_p <= 0.0 or sigma_n <= 0.0:
        _record_route(route_tracker, "density.invalid_scale", out.size)
        return out

    valid = (p > 0.0) & (n > 0.0) & np.isfinite(x) & np.isfinite(p) & np.isfinite(n)
    _record_route(route_tracker, "density.invalid_input", np.count_nonzero(~valid))
    if not np.any(valid):
        return out

    lam = 1.0 / sigma_p + 1.0 / sigma_n
    d = x + p * sigma_p - n * sigma_n
    # The tolerance must carry the units of ``x``.  Including a dimensionless
    # floor of one here breaks the exact density scaling identity when every
    # scale is multiplied by a small constant.  ``tiny`` prevents a zero
    # tolerance without changing the result under any representable scaling.
    scale = np.maximum.reduce([
        np.full(x.shape, np.finfo(float).tiny),
        np.abs(x), np.abs(p * sigma_p), np.abs(n * sigma_n),
    ])
    at_origin = valid & (np.abs(d) <= 8.0 * np.finfo(float).eps * scale)
    positive = valid & ~at_origin & (d > 0.0)
    negative = valid & ~at_origin & (d < 0.0)
    regular_origin = at_origin & (p + n > 1.0)
    cusp_origin = at_origin & (p + n <= 1.0)
    _record_route(route_tracker, "density.branch.positive", np.count_nonzero(positive))
    _record_route(route_tracker, "density.branch.negative", np.count_nonzero(negative))
    _record_route(
        route_tracker, "density.branch.origin_regular",
        np.count_nonzero(regular_origin),
    )
    _record_route(
        route_tracker, "density.branch.origin_cusp", np.count_nonzero(cusp_origin)
    )

    if np.any(positive):
        dp = d[positive]
        pp = p[positive]
        nn = n[positive]
        out[positive] = (
            -dp / sigma_p
            + (pp + nn - 1.0) * np.log(dp)
            + _log_hyperu_vectorized(
                nn, pp + nn, lam * dp, method=hyperu_method,
                route_tracker=route_tracker,
                terminal_workers=terminal_workers,
                terminal_executor=terminal_executor,
            )
            - gammaln(pp)
            - pp * np.log(sigma_p)
            - nn * np.log(sigma_n)
        )

    if np.any(negative):
        q = -d[negative]
        pp = p[negative]
        nn = n[negative]
        out[negative] = (
            -q / sigma_n
            + (pp + nn - 1.0) * np.log(q)
            + _log_hyperu_vectorized(
                pp, pp + nn, lam * q, method=hyperu_method,
                route_tracker=route_tracker,
                terminal_workers=terminal_workers,
                terminal_executor=terminal_executor,
            )
            - gammaln(nn)
            - pp * np.log(sigma_p)
            - nn * np.log(sigma_n)
        )

    if np.any(regular_origin):
        pp = p[regular_origin]
        nn = n[regular_origin]
        out[regular_origin] = (
            gammaln(pp + nn - 1.0)
            - gammaln(pp)
            - gammaln(nn)
            - pp * np.log(sigma_p)
            - nn * np.log(sigma_n)
            - (pp + nn - 1.0) * np.log(lam)
        )
    out[cusp_origin] = np.inf
    return out


def closed_form_log_density_with_partials(
    x, p, n, sigma_p, sigma_n, *, hyperu_method="gil", epsrel=3e-11,
    integral_workers=1, integral_executor="thread", route_tracker=None,
):
    """Analytical BEGE log density and primitive partial derivatives.

    The final axis of the returned partial array is ordered as
    ``(x, p, n, sigma_p, sigma_n)``.  Shape derivatives of ``log U`` use
    differentiated Temme/Wronskian recurrences with a positive-integral
    fallback; the remaining chain rule is closed form.  At the zero-measure
    branch point ``d=0`` the ordinary branchwise score need not exist, so
    partials are returned as ``nan``.
    """
    x, p, n = np.broadcast_arrays(
        np.atleast_1d(np.asarray(x, dtype=np.float64)),
        np.asarray(p, dtype=np.float64),
        np.asarray(n, dtype=np.float64),
    )
    sigma_p = float(sigma_p)
    sigma_n = float(sigma_n)
    log_density = np.full(x.shape, np.nan, dtype=np.float64)
    partials = np.full(x.shape + (5,), np.nan, dtype=np.float64)
    if sigma_p <= 0.0 or sigma_n <= 0.0:
        return log_density, partials

    valid = (p > 0.0) & (n > 0.0) & np.isfinite(x) & np.isfinite(p) & np.isfinite(n)
    lam = 1.0 / sigma_p + 1.0 / sigma_n
    d = x + p * sigma_p - n * sigma_n
    scale = np.maximum.reduce([
        np.full(x.shape, np.finfo(float).tiny),
        np.abs(x), np.abs(p * sigma_p), np.abs(n * sigma_n),
    ])
    at_origin = valid & (np.abs(d) <= 8.0 * np.finfo(float).eps * scale)
    positive = valid & ~at_origin & (d > 0.0)
    negative = valid & ~at_origin & (d < 0.0)

    if np.any(positive):
        dp = d[positive]
        pp = p[positive]
        nn = n[positive]
        stats = log_hyperu_with_derivatives(
            nn, pp + nn, lam * dp, method=hyperu_method, epsrel=epsrel,
            integral_workers=integral_workers,
            integral_executor=integral_executor,
            route_tracker=route_tracker,
        )
        log_u, l_a, l_b, l_z = np.moveaxis(stats, -1, 0)
        log_density[positive] = (
            -dp / sigma_p + (pp + nn - 1.0) * np.log(dp) + log_u
            - gammaln(pp) - pp * np.log(sigma_p) - nn * np.log(sigma_n)
        )
        ell_d = -1.0 / sigma_p + (pp + nn - 1.0) / dp + lam * l_z
        branch = np.column_stack([
            ell_d,
            sigma_p * ell_d + np.log(dp) + l_b - digamma(pp) - np.log(sigma_p),
            -sigma_n * ell_d + np.log(dp) + l_b + l_a - np.log(sigma_n),
            pp * ell_d + dp / sigma_p**2 - dp * l_z / sigma_p**2 - pp / sigma_p,
            -nn * ell_d - dp * l_z / sigma_n**2 - nn / sigma_n,
        ])
        partials[positive] = branch

    if np.any(negative):
        q = -d[negative]
        pp = p[negative]
        nn = n[negative]
        stats = log_hyperu_with_derivatives(
            pp, pp + nn, lam * q, method=hyperu_method, epsrel=epsrel,
            integral_workers=integral_workers,
            integral_executor=integral_executor,
            route_tracker=route_tracker,
        )
        log_u, l_a, l_b, l_z = np.moveaxis(stats, -1, 0)
        log_density[negative] = (
            -q / sigma_n + (pp + nn - 1.0) * np.log(q) + log_u
            - gammaln(nn) - pp * np.log(sigma_p) - nn * np.log(sigma_n)
        )
        ell_q = -1.0 / sigma_n + (pp + nn - 1.0) / q + lam * l_z
        branch = np.column_stack([
            -ell_q,
            -sigma_p * ell_q + np.log(q) + l_b + l_a - np.log(sigma_p),
            sigma_n * ell_q + np.log(q) + l_b - digamma(nn) - np.log(sigma_n),
            -pp * ell_q - q * l_z / sigma_p**2 - pp / sigma_p,
            nn * ell_q + q / sigma_n**2 - q * l_z / sigma_n**2 - nn / sigma_n,
        ])
        partials[negative] = branch

    regular_origin = at_origin & (p + n > 1.0)
    if np.any(regular_origin):
        pp = p[regular_origin]
        nn = n[regular_origin]
        log_density[regular_origin] = (
            gammaln(pp + nn - 1.0) - gammaln(pp) - gammaln(nn)
            - pp * np.log(sigma_p) - nn * np.log(sigma_n)
            - (pp + nn - 1.0) * np.log(lam)
        )
    log_density[at_origin & (p + n <= 1.0)] = np.inf
    return log_density, partials


def bege_logpdf(
    innovation,
    p,
    n,
    sigma_p,
    sigma_n,
    *,
    terminal_workers=1,
    terminal_executor="thread",
    route_tracker=None,
):
    """Return the BEGE log density.

    Parameters broadcast over ``innovation``, ``p`` and ``n``. The public
    interface fixes the numerical policy to the current route-batched
    analytical evaluator with a positive-integral terminal fallback.
    """
    return closed_form_log_density(
        innovation,
        p,
        n,
        sigma_p,
        sigma_n,
        hyperu_method="gil",
        route_tracker=route_tracker,
        terminal_workers=terminal_workers,
        terminal_executor=terminal_executor,
    )


def bege_logpdf_with_partials(
    innovation,
    p,
    n,
    sigma_p,
    sigma_n,
    *,
    epsrel=3e-11,
    integral_workers=1,
    integral_executor="thread",
    route_tracker=None,
):
    """Return log densities and analytical primitive derivatives.

    The last axis of ``partials`` is ordered as
    ``(innovation, p, n, sigma_p, sigma_n)``. This stable callable can be
    injected directly into another likelihood or filtering implementation.
    """
    return closed_form_log_density_with_partials(
        innovation,
        p,
        n,
        sigma_p,
        sigma_n,
        hyperu_method="gil",
        epsrel=epsrel,
        integral_workers=integral_workers,
        integral_executor=integral_executor,
        route_tracker=route_tracker,
    )


__all__ = [
    "DensityRouteTracker",
    "bege_logpdf",
    "bege_logpdf_with_partials",
    "density_engine_info",
    "log_hyperu_integral",
    "log_hyperu_integral_derivatives",
]

