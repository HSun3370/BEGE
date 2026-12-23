# BEGE volatility model

By Geert Bekaert, Eric Engstrom, Andrey Ermolov, Haoyang Sun and Justin Hanzhao Yu. The BEGE model was introduced in Bekaert, Engstrom and
Ermolov (2015, *Journal of Econometrics*).

A modular Python toolkit for financial and macroeconomic research. Compose a
mean equation, a BEGE shape process and a density evaluator, then estimate,
evaluate or simulate with the same model object.

## Install from this repository

```bash
python -m pip install -e "./code[plots,performance]"
```

Python 3.10 or newer is required. This is a local development preview, not a
published release. The distribution name is `bege-current`, version `1.0.0`.

## Five steps

```python
import bege_current.api as bg

data = bg.datasets.load_quarterly_inflation(presample=True)    # 1. data
model = bg.BEGE(data, endog="Inflation", exog="SPF", lags=1,   # 2. specification
                start="1969Q2", volatility="full")
result = model.fit(seed=1)                                     # 3. estimation
print(result.summary())                                        # 4. results
figure = result.plot()                                         # 5. conditional distributions
```

`bg.load_timeseries` reads your own CSV, Excel or Parquet files into a
time-indexed DataFrame. Means are `"zero"`, `"constant"`, AR/ARX with
`lags` (an int or a list) and `exog_lags`, or a supplied `"forecast"`.
Volatility processes are `"constant"`, `"badgood"`, `"inflationdeflation"`,
`"full"` and `"egarch"`. `print(model)` shows the model in equations.

`fit` draws random starting values that satisfy the model's restrictions,
scaled by least-squares estimates so that any units work, ranks them by log
likelihood, runs local searches from the best (`n_starts=5` by
default) and records the seed. Pass `start_params` (complete or partial) to
start from your own values, and `method=` to choose `"slsqp"`, `"l-bfgs-b"`,
`"trust-constr"`, `"tnc"`, `"powell"`, `"nelder-mead"`, `"de"` or
`"de+slsqp"`. A BEGE likelihood can have several local maxima, so compare
seeds or raise `n_starts` for a final estimate.

## Results

```python
print(result.summary())          # equations, estimates, AIC/BIC/HQIC, moment quantiles
result.parameter_table           # estimates, robust standard errors, z, p-values
result.moment_summary()          # quantiles of V_t, S_t, K_t, p_t, n_t over the sample
result.paths                     # every conditional path, indexed by date
result.plot_volatility()         # also plot_moments, plot_shapes, plot_fit, plot
plt.rcParams.update(bg.journal_rc())  # the same journal style for your own figures
```

Robust standard errors are computed after a converged fit, and the summary
states the reason when they cannot be. Inspect convergence and diagnostics
before interpreting estimates: optimizer success does not prove a global
maximum, and the density engine can fail for extreme shapes.

To customize the model, subclass `ShapeProcess` (a new shape recursion) or
`BEGE` (extra parameters or a new conditional mean); see the website's
Advanced page.

## Examples

From the repository root:

```bash
python examples/synthetic_recovery.py --sizes 200 600 --replications 2 --maxiter 60
python examples/quarterly_inflation.py --maxiter 60
```

The package bundles the quarterly inflation snapshot with provenance notes,
used throughout the user manual, and a simulated monthly data set with its
true parameters. `bg.datasets.nber_recessions()` returns NBER recession
dates for shading figures.
Examples include all five specifications. Stock return data and estimation
are reserved for the coauthor in `examples/stock_returns.py`.

The earlier `bege_logpdf`, `bege_logpdf_with_partials`, `BEGEModel`, and
`estimate_bege` interfaces remain available. The generalized model fit uses
numerical gradients; analytical density derivatives remain separately exposed.

Build the website with `python scripts/docs.py build` and preview with
`python scripts/docs.py serve` from the repository root.

## Package layout

The public entry point is `import bege_current.api as bg`.

- `tsa`: the `BEGE` class, mean/shape specifications and fitted results.
- `distributions`: standalone `bege_pdf`, `bege_logpdf`, `bege_rvs` and `bege_moments`.
- `base`: optimizer strategies.
- `graphics` and `iolib`: figures and result tables.
- `datasets`: bundled data and loaders.
- `legacy`: original research interfaces.

For density evaluation alone:

```python
import bege_current.api as bg
pdf = bg.bege_pdf([-.5, 0, .5], p=2, n=1.5, sigma_p=.5, sigma_n=.75)
draws = bg.bege_rvs(2, 1.5, .5, .75, size=1000, random_state=42)
```

Existing top-level, `estimation` and `evaluation` imports remain available.
The website's **Package structure and imports** page maps every implementation
and compatibility path.
