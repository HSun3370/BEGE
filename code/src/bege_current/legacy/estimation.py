"""Small, injectable maximum-likelihood pipeline for the current BEGE model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.optimize import OptimizeResult, minimize

from .model import BEGEModel, DEFAULT_BOUNDS, FilterResult, PARAMETER_NAMES


@dataclass(frozen=True)
class BEGEFit:
    """Result of a BEGE maximum-likelihood fit."""

    parameters: np.ndarray
    log_likelihood: float
    states: FilterResult
    optimizer_result: OptimizeResult

    @property
    def parameter_dict(self) -> dict[str, float]:
        return dict(zip(PARAMETER_NAMES, self.parameters, strict=True))


def default_initial_guess(returns: np.ndarray) -> np.ndarray:
    """Construct a deterministic interior starting point from the data scale."""
    data = np.asarray(returns, dtype=np.float64)
    if data.ndim != 1 or data.size == 0 or not np.all(np.isfinite(data)):
        raise ValueError("returns must be a nonempty one-dimensional finite array")
    variance = max(float(np.var(data)), 1e-4)
    rho_p = 0.90
    rho_n = 0.90
    p_bar = 0.20
    n_bar = 0.20
    presample_total_shape = p_bar / (1.0 - rho_p) + n_bar / (1.0 - rho_n)
    common_scale = max(float(np.sqrt(variance / presample_total_shape)), 0.01)
    return np.array(
        [
            float(np.mean(data)),
            p_bar,
            common_scale,
            rho_p,
            n_bar,
            common_scale,
            rho_n,
            0.05,
            0.05,
            0.05,
            0.05,
        ],
        dtype=np.float64,
    )


def _coerce_starts(
    returns: np.ndarray, initial_parameters: np.ndarray | Sequence[np.ndarray] | None
) -> list[np.ndarray]:
    if initial_parameters is None:
        return [default_initial_guess(returns)]
    array = np.asarray(initial_parameters, dtype=np.float64)
    if array.shape == (len(PARAMETER_NAMES),):
        return [array.copy()]
    if array.ndim == 2 and array.shape[1] == len(PARAMETER_NAMES):
        return [row.copy() for row in array]
    raise ValueError(
        f"initial_parameters must have shape ({len(PARAMETER_NAMES)},) or "
        f"(n_starts, {len(PARAMETER_NAMES)})"
    )


def estimate_bege(
    returns: np.ndarray,
    initial_parameters: np.ndarray | Sequence[np.ndarray] | None = None,
    *,
    model: BEGEModel | None = None,
    bounds: Sequence[tuple[float, float]] = DEFAULT_BOUNDS,
    optimizer_options: dict[str, Any] | None = None,
) -> BEGEFit:
    """Estimate the full 11-parameter BEGE model by maximum likelihood.

    ``model`` is injectable, so another project can supply its own state
    initialization or density callables while retaining this optimization
    wrapper. One starting vector or a matrix of starting vectors can be
    supplied; the best finite local solution is returned.
    """
    data = np.asarray(returns, dtype=np.float64)
    if data.ndim != 1 or data.size == 0 or not np.all(np.isfinite(data)):
        raise ValueError("returns must be a nonempty one-dimensional finite array")
    selected_model = BEGEModel() if model is None else model
    selected_bounds = tuple((float(lo), float(hi)) for lo, hi in bounds)
    if len(selected_bounds) != len(PARAMETER_NAMES):
        raise ValueError(f"bounds must contain {len(PARAMETER_NAMES)} pairs")

    options = {"maxiter": 500, "ftol": 1e-10, "gtol": 1e-6, "maxls": 40}
    if optimizer_options is not None:
        options.update(optimizer_options)

    candidates: list[tuple[float, OptimizeResult]] = []
    for start in _coerce_starts(data, initial_parameters):
        def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
            try:
                evaluation = selected_model.log_likelihood_and_score(data, parameters)
            except (ArithmeticError, FloatingPointError, ValueError):
                return 1e100, np.zeros(len(PARAMETER_NAMES))
            if (
                not np.isfinite(evaluation.log_likelihood)
                or not np.all(np.isfinite(evaluation.gradient))
            ):
                return 1e100, np.zeros(len(PARAMETER_NAMES))
            return -evaluation.log_likelihood, -evaluation.gradient

        result = minimize(
            objective,
            start,
            method="L-BFGS-B",
            jac=True,
            bounds=selected_bounds,
            options=options,
        )
        try:
            log_likelihood = selected_model.log_likelihood(data, result.x)
        except (ArithmeticError, FloatingPointError, ValueError):
            continue
        if np.isfinite(log_likelihood):
            candidates.append((log_likelihood, result))

    if not candidates:
        raise RuntimeError("no starting point produced a finite BEGE likelihood")
    log_likelihood, best = max(candidates, key=lambda item: item[0])
    return BEGEFit(
        np.asarray(best.x, dtype=np.float64),
        float(log_likelihood),
        selected_model.filter(data, best.x),
        best,
    )


__all__ = ["BEGEFit", "default_initial_guess", "estimate_bege"]
