"""Functional BEGE distribution interface and a model-composition adapter.

Use the functions directly for density calculations, moments and iid samples.
``BEGEDistribution`` provides the same operations to the ``BEGE`` model.
The numerical special-function implementation is private in ``_density``.
"""

import numpy as np
from scipy.special import gammaln

from ._density import bege_logpdf, bege_logpdf_with_partials


def gamma_peak_log(shape, scale):
    """Log gamma peak, using a Stirling expansion to avoid large cancellation."""
    h = np.asarray(shape, dtype=float)
    result = np.full(h.shape, np.inf)
    regular = (h >= 1) & (h < 1e5)
    k = h[regular] - 1
    result[regular] = (
        np.where(k > 0, k * np.log(np.maximum(k, np.finfo(float).tiny)) - k, 0)
        - gammaln(h[regular])
        - np.log(scale)
    )
    large = h >= 1e5
    k = h[large] - 1
    result[large] = (
        -0.5 * np.log(2 * np.pi * k) - np.log(scale) - 1 / (12 * k) + 1 / (360 * k**3)
    )
    return result


def _checked_logpdf(innovation, p, n, sigma_p, sigma_n, *, check_bound=True, **options):
    values = bege_logpdf(innovation, p, n, sigma_p, sigma_n, **options)
    if check_bound:
        upper = np.minimum(gamma_peak_log(p, sigma_p), gamma_peak_log(n, sigma_n))
        if np.any(values > upper + 1e-8):
            raise FloatingPointError("Density exceeds the independent gamma peak bound")
    return values


def bege_pdf(
    innovation, p, n, sigma_p, sigma_n, *, check_bound=True, **density_options
):
    """Evaluate the centered BEGE probability density as a standalone function.

    Parameters
    ----------
    innovation : array-like
        Points at which to evaluate the density, in the observation units.
    p, n : array-like
        Positive and negative gamma shapes, broadcasting with innovation.
    sigma_p, sigma_n : float
        Positive gamma scales. The innovation is sigma_p * (G_p - p)
        minus sigma_n * (G_n - n), with independent unit-scale gamma draws.
    check_bound : bool, optional
        Reject evaluations above the independent gamma-peak bound (default True).
    **density_options
        Numerical options accepted by ``bege_logpdf``.

    Returns
    -------
    ndarray
        Density values; scalar input produces a length-one array.

    Notes
    -----
    Use ``bege_logpdf`` for log-likelihood arithmetic to avoid tail underflow.
    This bound check does not detect every numerical error; see the numerical
    behavior documentation for the implementation's tested range and limits.
    """
    return np.exp(
        _checked_logpdf(
            innovation,
            p,
            n,
            sigma_p,
            sigma_n,
            check_bound=check_bound,
            **density_options,
        )
    )


def bege_rvs(p, n, sigma_p, sigma_n, *, size=None, random_state=None):
    """Draw independent BEGE innovations from centered gamma differences.

    ``size`` is the number/shape of draws; ``n`` is the negative gamma shape.
    ``random_state`` accepts an integer seed, a NumPy Generator or None.
    A supplied Generator advances in place, allowing reproducible simulations.
    """
    for value in (p, n, sigma_p, sigma_n):
        array = np.asarray(value, dtype=float)
        if not np.isfinite(array).all() or np.any(array <= 0):
            raise ValueError("Gamma shapes and scales must be positive and finite")
    rng = np.random.default_rng(random_state)
    return sigma_p * (rng.gamma(p, size=size) - p) - sigma_n * (
        rng.gamma(n, size=size) - n
    )


def bege_moments(p, n, sigma_p, sigma_n):
    """Return conditional variance, skewness, kurtosis and cumulants.

    Kurtosis includes the normal benchmark of 3. Shapes broadcast; scales
    are the positive gamma scales, in the same units as the innovations.
    """
    p, n = np.broadcast_arrays(np.asarray(p, dtype=float), np.asarray(n, dtype=float))
    vp, vn = p * sigma_p**2, n * sigma_n**2
    var = vp + vn
    k3 = 2 * (p * sigma_p**3 - n * sigma_n**3)
    k4 = 6 * (p * sigma_p**4 + n * sigma_n**4)
    return {
        "variance": var,
        "volatility": np.sqrt(var),
        "skewness": k3 / var**1.5,
        "excess_kurtosis": k4 / var**2,
        "kurtosis": 3 + k4 / var**2,
        "kappa3": k3,
        "kappa4": k4,
        "positive_variance": vp,
        "negative_variance": vn,
    }


class BEGEDistribution:
    """Distribution adapter used by time-series models; functions work independently."""

    name = "BEGE"

    def __init__(self, check_bound=True):
        self.check_bound = bool(check_bound)

    def logpdf(self, innovation, p, n, sigma_p, sigma_n):
        return _checked_logpdf(
            innovation, p, n, sigma_p, sigma_n, check_bound=self.check_bound
        )

    def pdf(self, innovation, p, n, sigma_p, sigma_n):
        """Evaluate density levels; use logpdf for likelihood arithmetic."""
        return bege_pdf(
            innovation, p, n, sigma_p, sigma_n, check_bound=self.check_bound
        )

    def logpdf_with_partials(self, innovation, p, n, sigma_p, sigma_n):
        self.logpdf(innovation, p, n, sigma_p, sigma_n)
        return bege_logpdf_with_partials(innovation, p, n, sigma_p, sigma_n)

    def simulate(self, p, n, sigma_p, sigma_n, rng, size=None):
        """Draw innovations with the supplied NumPy generator."""
        return bege_rvs(p, n, sigma_p, sigma_n, size=size, random_state=rng)

    moments = staticmethod(bege_moments)


__all__ = [
    "bege_pdf",
    "bege_logpdf",
    "bege_logpdf_with_partials",
    "bege_rvs",
    "bege_moments",
    "BEGEDistribution",
]
