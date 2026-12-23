"""Modular BEGE state filter and likelihood with an analytical score."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np

from ..distributions.bege import bege_logpdf, bege_logpdf_with_partials


PARAMETER_NAMES = (
    "mu",
    "p_bar",
    "sigma_p",
    "rho_p",
    "n_bar",
    "sigma_n",
    "rho_n",
    "phi_p_positive",
    "phi_p_negative",
    "phi_n_positive",
    "phi_n_negative",
)

(
    IDX_MU,
    IDX_P_BAR,
    IDX_SIGMA_P,
    IDX_RHO_P,
    IDX_N_BAR,
    IDX_SIGMA_N,
    IDX_RHO_N,
    IDX_PHI_P_POSITIVE,
    IDX_PHI_P_NEGATIVE,
    IDX_PHI_N_POSITIVE,
    IDX_PHI_N_NEGATIVE,
) = range(len(PARAMETER_NAMES))


DEFAULT_BOUNDS = (
    (-50.0, 50.0),
    (1e-8, 5.0),
    (0.01, 50.0),
    (0.0, 0.999),
    (1e-8, 5.0),
    (0.01, 50.0),
    (0.0, 0.999),
    (0.0, 0.5),
    (0.0, 0.5),
    (0.0, 0.5),
    (0.0, 0.5),
)


DensityCallable = Callable[..., np.ndarray]
DensityWithPartialsCallable = Callable[..., tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class FilterResult:
    """Filtered shape paths and, when requested, their sensitivities."""

    p: np.ndarray
    n: np.ndarray
    p_sensitivity: np.ndarray | None = None
    n_sensitivity: np.ndarray | None = None


@dataclass(frozen=True)
class LikelihoodEvaluation:
    """Likelihood value, analytical score, and filtered state information."""

    log_likelihood: float
    gradient: np.ndarray
    observation_scores: np.ndarray
    log_density: np.ndarray
    states: FilterResult


def _coerce_inputs(returns: np.ndarray, parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    data = np.asarray(returns, dtype=np.float64)
    params = np.asarray(parameters, dtype=np.float64)
    if data.ndim != 1 or data.size == 0 or not np.all(np.isfinite(data)):
        raise ValueError("returns must be a nonempty one-dimensional finite array")
    if params.shape != (len(PARAMETER_NAMES),) or not np.all(np.isfinite(params)):
        raise ValueError(f"parameters must contain {len(PARAMETER_NAMES)} finite values")
    if params[IDX_P_BAR] <= 0.0 or params[IDX_N_BAR] <= 0.0:
        raise ValueError("p_bar and n_bar must be strictly positive")
    if params[IDX_SIGMA_P] <= 0.0 or params[IDX_SIGMA_N] <= 0.0:
        raise ValueError("sigma_p and sigma_n must be strictly positive")
    if not (0.0 <= params[IDX_RHO_P] < 1.0):
        raise ValueError("rho_p must lie in [0, 1)")
    if not (0.0 <= params[IDX_RHO_N] < 1.0):
        raise ValueError("rho_n must lie in [0, 1)")
    return data, params


def _initial_shapes(
    params: np.ndarray,
    initial_state: tuple[float, float] | None,
    *,
    sensitivities: bool,
) -> tuple[float, float, np.ndarray | None, np.ndarray | None]:
    size = len(PARAMETER_NAMES)
    if initial_state is not None:
        p0, n0 = map(float, initial_state)
        if not np.isfinite(p0 + n0) or p0 <= 0.0 or n0 <= 0.0:
            raise ValueError("initial_state must contain two positive finite shapes")
        if sensitivities:
            return p0, n0, np.zeros(size), np.zeros(size)
        return p0, n0, None, None

    p_bar = params[IDX_P_BAR]
    n_bar = params[IDX_N_BAR]
    rho_p = params[IDX_RHO_P]
    rho_n = params[IDX_RHO_N]
    p0 = p_bar / (1.0 - rho_p)
    n0 = n_bar / (1.0 - rho_n)
    if not sensitivities:
        return p0, n0, None, None

    p0_sensitivity = np.zeros(size)
    n0_sensitivity = np.zeros(size)
    p0_sensitivity[IDX_P_BAR] = 1.0 / (1.0 - rho_p)
    p0_sensitivity[IDX_RHO_P] = p_bar / (1.0 - rho_p) ** 2
    n0_sensitivity[IDX_N_BAR] = 1.0 / (1.0 - rho_n)
    n0_sensitivity[IDX_RHO_N] = n_bar / (1.0 - rho_n) ** 2
    return p0, n0, p0_sensitivity, n0_sensitivity


def filter_states(
    returns: np.ndarray,
    parameters: np.ndarray,
    *,
    initial_state: tuple[float, float] | None = None,
    state_floor: float = 1e-10,
    with_sensitivities: bool = False,
) -> FilterResult:
    """Filter the BEGE shape recursions.

    If ``initial_state`` is omitted, the presample shapes use the zero-shock
    fixed points ``p_bar/(1-rho_p)`` and ``n_bar/(1-rho_n)``. An explicitly
    supplied initial state is treated as fixed when sensitivities are formed.
    No clipping is performed: a path that crosses ``state_floor`` is rejected.
    """
    if state_floor <= 0.0:
        raise ValueError("state_floor must be strictly positive")
    data, params = _coerce_inputs(returns, parameters)
    count = data.size
    p = np.empty(count)
    n = np.empty(count)
    p0, n0, p0_sensitivity, n0_sensitivity = _initial_shapes(
        params, initial_state, sensitivities=with_sensitivities
    )
    p[0] = p0
    n[0] = n0

    p_sensitivity = np.zeros((count, len(PARAMETER_NAMES))) if with_sensitivities else None
    n_sensitivity = np.zeros((count, len(PARAMETER_NAMES))) if with_sensitivities else None
    if with_sensitivities:
        p_sensitivity[0] = p0_sensitivity
        n_sensitivity[0] = n0_sensitivity

    mu = params[IDX_MU]
    sigma_p = params[IDX_SIGMA_P]
    sigma_n = params[IDX_SIGMA_N]
    rho_p = params[IDX_RHO_P]
    rho_n = params[IDX_RHO_N]
    innovations = data - mu

    for time_index in range(1, count):
        previous_innovation = innovations[time_index - 1]
        positive = previous_innovation >= 0.0
        phi_p_index = IDX_PHI_P_POSITIVE if positive else IDX_PHI_P_NEGATIVE
        phi_n_index = IDX_PHI_N_POSITIVE if positive else IDX_PHI_N_NEGATIVE
        phi_p = params[phi_p_index]
        phi_n = params[phi_n_index]
        squared_shock = previous_innovation**2

        p[time_index] = (
            params[IDX_P_BAR]
            + rho_p * p[time_index - 1]
            + phi_p * squared_shock / (2.0 * sigma_p**2)
        )
        n[time_index] = (
            params[IDX_N_BAR]
            + rho_n * n[time_index - 1]
            + phi_n * squared_shock / (2.0 * sigma_n**2)
        )
        if (
            not np.isfinite(p[time_index] + n[time_index])
            or p[time_index] <= state_floor
            or n[time_index] <= state_floor
        ):
            raise ValueError(f"nonpositive or nonfinite state at observation {time_index}")

        if with_sensitivities:
            p_step = rho_p * p_sensitivity[time_index - 1].copy()
            p_step[IDX_P_BAR] += 1.0
            p_step[IDX_RHO_P] += p[time_index - 1]
            p_step[phi_p_index] += squared_shock / (2.0 * sigma_p**2)
            p_step[IDX_MU] -= phi_p * previous_innovation / sigma_p**2
            p_step[IDX_SIGMA_P] -= phi_p * squared_shock / sigma_p**3
            p_sensitivity[time_index] = p_step

            n_step = rho_n * n_sensitivity[time_index - 1].copy()
            n_step[IDX_N_BAR] += 1.0
            n_step[IDX_RHO_N] += n[time_index - 1]
            n_step[phi_n_index] += squared_shock / (2.0 * sigma_n**2)
            n_step[IDX_MU] -= phi_n * previous_innovation / sigma_n**2
            n_step[IDX_SIGMA_N] -= phi_n * squared_shock / sigma_n**3
            n_sensitivity[time_index] = n_step

    return FilterResult(p, n, p_sensitivity, n_sensitivity)


@dataclass(frozen=True)
class BEGEModel:
    """Composable BEGE likelihood.

    Custom density functions can be injected provided they follow the public
    signatures of :func:`bege_logpdf` and :func:`bege_logpdf_with_partials`.
    """

    initial_state: tuple[float, float] | None = None
    state_floor: float = 1e-10
    density: DensityCallable = bege_logpdf
    density_with_partials: DensityWithPartialsCallable = bege_logpdf_with_partials
    density_options: Mapping[str, Any] = field(default_factory=dict)

    def filter(self, returns: np.ndarray, parameters: np.ndarray) -> FilterResult:
        return filter_states(
            returns,
            parameters,
            initial_state=self.initial_state,
            state_floor=self.state_floor,
        )

    def log_likelihood(self, returns: np.ndarray, parameters: np.ndarray) -> float:
        data, params = _coerce_inputs(returns, parameters)
        states = self.filter(data, params)
        values = np.asarray(
            self.density(
                data - params[IDX_MU],
                states.p,
                states.n,
                params[IDX_SIGMA_P],
                params[IDX_SIGMA_N],
                **dict(self.density_options),
            ),
            dtype=np.float64,
        )
        if values.shape != data.shape or not np.all(np.isfinite(values)):
            raise ValueError("density returned a nonfinite or incorrectly shaped likelihood")
        return float(np.sum(values))

    def log_likelihood_and_score(
        self, returns: np.ndarray, parameters: np.ndarray
    ) -> LikelihoodEvaluation:
        data, params = _coerce_inputs(returns, parameters)
        states = filter_states(
            data,
            params,
            initial_state=self.initial_state,
            state_floor=self.state_floor,
            with_sensitivities=True,
        )
        log_density, partials = self.density_with_partials(
            data - params[IDX_MU],
            states.p,
            states.n,
            params[IDX_SIGMA_P],
            params[IDX_SIGMA_N],
            **dict(self.density_options),
        )
        log_density = np.asarray(log_density, dtype=np.float64)
        partials = np.asarray(partials, dtype=np.float64)
        if log_density.shape != data.shape or partials.shape != (data.size, 5):
            raise ValueError("density derivative callable returned an invalid shape")
        if not np.all(np.isfinite(log_density)) or not np.all(np.isfinite(partials)):
            raise ValueError("density derivative callable returned a nonfinite value")

        scores = (
            partials[:, 1, None] * states.p_sensitivity
            + partials[:, 2, None] * states.n_sensitivity
        )
        scores[:, IDX_MU] -= partials[:, 0]
        scores[:, IDX_SIGMA_P] += partials[:, 3]
        scores[:, IDX_SIGMA_N] += partials[:, 4]
        gradient = np.sum(scores, axis=0)
        return LikelihoodEvaluation(
            float(np.sum(log_density)), gradient, scores, log_density, states
        )


__all__ = [
    "BEGEModel",
    "DEFAULT_BOUNDS",
    "FilterResult",
    "LikelihoodEvaluation",
    "PARAMETER_NAMES",
    "filter_states",
]
