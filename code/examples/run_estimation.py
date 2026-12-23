"""Simulate a BEGE sample and exercise the modular estimation pipeline."""

from __future__ import annotations

import argparse

import numpy as np

from bege_current import PARAMETER_NAMES, estimate_bege


TRUE_PARAMETERS = np.array(
    [
        0.05,
        0.20,
        0.55,
        0.88,
        0.18,
        0.75,
        0.90,
        0.06,
        0.03,
        0.04,
        0.07,
    ]
)


def simulate_bege(
    observations: int, parameters: np.ndarray, *, seed: int = 20260903
) -> np.ndarray:
    """Simulate centered gamma-difference innovations and BEGE states."""
    if observations < 2:
        raise ValueError("observations must be at least two")
    (
        mu,
        p_bar,
        sigma_p,
        rho_p,
        n_bar,
        sigma_n,
        rho_n,
        phi_p_positive,
        phi_p_negative,
        phi_n_positive,
        phi_n_negative,
    ) = np.asarray(parameters, dtype=float)
    rng = np.random.default_rng(seed)
    returns = np.empty(observations)
    p = p_bar / (1.0 - rho_p)
    n = n_bar / (1.0 - rho_n)

    for time_index in range(observations):
        good = rng.gamma(shape=p, scale=sigma_p) - p * sigma_p
        bad = rng.gamma(shape=n, scale=sigma_n) - n * sigma_n
        innovation = good - bad
        returns[time_index] = mu + innovation
        phi_p = phi_p_positive if innovation >= 0.0 else phi_p_negative
        phi_n = phi_n_positive if innovation >= 0.0 else phi_n_negative
        p = p_bar + rho_p * p + phi_p * innovation**2 / (2.0 * sigma_p**2)
        n = n_bar + rho_n * n + phi_n * innovation**2 / (2.0 * sigma_n**2)
    return returns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--observations", type=int, default=200)
    parser.add_argument("--maxiter", type=int, default=100)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    observations = 40 if args.smoke else args.observations
    maxiter = 2 if args.smoke else args.maxiter

    returns = simulate_bege(observations, TRUE_PARAMETERS)
    start = TRUE_PARAMETERS.copy()
    start[[0, 1, 4]] += np.array([0.02, 0.02, -0.01])
    fit = estimate_bege(
        returns,
        start,
        optimizer_options={"maxiter": maxiter},
    )

    print(f"observations: {observations}")
    print(f"log likelihood: {fit.log_likelihood:.6f}")
    print(f"optimizer success: {fit.optimizer_result.success}")
    print(f"optimizer message: {fit.optimizer_result.message}")
    print("\nparameter estimates")
    for name in PARAMETER_NAMES:
        print(f"{name:>20s}: {fit.parameter_dict[name]: .6f}")


if __name__ == "__main__":
    main()
