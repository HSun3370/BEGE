"""Write the simulated monthly data set used by the Getting started pages.

The series y is drawn from a Full BEGE-GJR model with an ARX mean in which
last month's predictor x forecasts y. x is a Gaussian AR(1) with unit
variance. Nothing in the data refers to a particular application, and the
parameters that generated them ship with them, so every estimate in the
guide can be compared with the truth:

    python scripts/build_example_data.py

writes code/src/bege_current/datasets/simulated_monthly.csv and
simulated_monthly.json.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import bege_current.api as bg

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "code/src/bege_current/datasets"
SEED = 7
FIRST = "1926-01"
NOBS = 1200
BURN = 500
PREDICTOR_AR = 0.9
PARAMETERS = {
    # Mean: y_t = c + rho_1 y_{t-1} + phi_1 x_{t-1} + u_t
    "c": 0.6,
    "rho_1": 0.1,
    "phi_1": 0.5,
    # Shapes: positive news raises p (good environment) more, negative news n (bad).
    # In calm periods the shapes settle near p0/(1-rho_p) = 1.5 and
    # n0/(1-rho_n) = 0.6, so p + n stays well above one and the density has
    # no spike.
    "p0": 0.675,
    "n0": 0.33,
    "rho_p": 0.55,
    "rho_n": 0.45,
    "phi_p_plus": 0.30,
    "phi_p_minus": 0.15,
    "phi_n_plus": 0.15,
    "phi_n_minus": 0.40,
    "sigma_p": 1.0,
    "sigma_n": 1.5,
}
SPECIFICATION = {"endog": "y", "exog": "x", "exog_lags": [1], "lags": 1, "volatility": "full"}


def simulate():
    rng = np.random.default_rng(SEED)
    total = NOBS + BURN
    shocks = rng.normal(scale=np.sqrt(1 - PREDICTOR_AR**2), size=total)
    x = np.zeros(total)
    for t in range(1, total):
        x[t] = PREDICTOR_AR * x[t - 1] + shocks[t]
    template = bg.BEGE(
        pd.DataFrame({"y": np.zeros(10), "x": np.zeros(10)}), **SPECIFICATION
    )
    if list(template.parameter_names) != list(PARAMETERS):
        raise RuntimeError(f"Parameter names changed: {template.parameter_names}")
    simulation = template.simulate(PARAMETERS, nobs=NOBS, burn=BURN, seed=SEED, exog=x)
    dates = pd.period_range(FIRST, periods=NOBS, freq="M")
    return pd.DataFrame(
        {"Date": dates.astype(str), "y": simulation.paths.observed.to_numpy(), "x": x[BURN:]}
    )


def main():
    frame = simulate()
    frame.to_csv(TARGET / "simulated_monthly.csv", index=False, float_format="%.6f")
    meta = {
        "description": (
            "Simulated monthly series y with predictor x, drawn from a Full BEGE-GJR "
            "model with an ARX mean: y_t = c + rho_1 y_{t-1} + phi_1 x_{t-1} + u_t. "
            "x is a Gaussian AR(1) with coefficient 0.9 and unit variance."
        ),
        "specification": SPECIFICATION,
        "parameters": PARAMETERS,
        "predictor_ar": PREDICTOR_AR,
        "nobs": NOBS,
        "burn": BURN,
        "first_date": FIRST,
        "seed": SEED,
        "seed_note": (
            "The seed was chosen among ten draws of the same design so that the Full "
            "model's estimates are interior and have standard errors. In half of the "
            "other draws of this length a parameter was estimated on the boundary or an "
            "observation lay at the density's branch point, so standard errors were "
            "withheld."
        ),
        "generator": "scripts/build_example_data.py",
    }
    (TARGET / "simulated_monthly.json").write_text(json.dumps(meta, indent=2) + "\n")
    y = frame.y
    print(
        f"Wrote {len(frame)} months, {frame.Date.iloc[0]} to {frame.Date.iloc[-1]}: "
        f"mean {y.mean():.3f}, sd {y.std():.3f}, skewness {y.skew():.3f}, "
        f"kurtosis {y.kurt() + 3:.3f}"
    )


if __name__ == "__main__":
    main()
