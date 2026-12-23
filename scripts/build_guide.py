"""Build, execute and render the Getting started guide.

One notebook holds the whole guide, so later steps reuse the data, model
and result of earlier ones. Each cell carries the page it belongs to, and
the renderer writes one documentation page per step:

    python scripts/build_guide.py            # execute and render
    python scripts/build_guide.py --render   # render the saved notebook

Requires nbformat, nbclient and ipykernel, plus the package and Matplotlib.
"""

import argparse
import tempfile
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient
from notebook_site import clear_images, render_notebook

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "examples/notebooks/getting_started.ipynb"
PAGES = [
    ("data", "1. Load data"),
    ("specify", "2. Specify the model"),
    ("estimate", "3. Estimate"),
    ("report", "4. Report results"),
    ("analyze", "5. Analyze conditional paths"),
    ("advanced", "Advanced: customize the model"),
]
SEED = 20261222


def cells():
    out = []

    def md(page, text):
        cell = nbf.v4.new_markdown_cell(text.strip())
        cell.metadata["page"] = page
        out.append(cell)

    def code(page, text):
        cell = nbf.v4.new_code_cell(text.strip())
        cell.metadata["page"] = page
        out.append(cell)

    # ------------------------------------------------------------------ data
    md("data", """
# 1. Load data

A BEGE model needs one time series in date order and, optionally, some
regressors. The package follows the statsmodels conventions: the data are a
pandas object with a time index, the modeled series is `endog`, the
regressors are `exog`, and `freq` names the observation frequency.

This guide uses quarterly US CPI inflation and the Survey of Professional
Forecasters (SPF) forecast, which ship with the package. Each step continues
from the previous one; the [complete notebook](../_static/examples/getting-started.ipynb)
runs all of them.

## Read a file

`bg.load_timeseries` reads a CSV, Excel or Parquet file, or takes a
DataFrame you already have. It builds a time index from the date column,
sorts the rows and rejects duplicate dates. The bundled file is a CSV with a
`Date` column.
""")
    code("data", """
%matplotlib inline
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import bege_current.api as bg

plt.rcParams["figure.dpi"] = 110
path = bg.datasets.file_path("quarterly_inflation.csv")
data = bg.load_timeseries(path, date="Date", freq="Q")
data[["Inflation", "SPF"]].head()
""")
    md("data", """
Quarterly, monthly and annual data receive a `PeriodIndex`, so `1969Q2`
names a quarter rather than a day. Other frequencies keep their dates in a
`DatetimeIndex`. The frequency aliases are those of pandas and statsmodels:

| `freq` | Frequency | Index labels |
|---|---|---|
| `"Y"` (or `"A"`) | Annual | `1969` |
| `"Q"` | Quarterly | `1969Q2` |
| `"M"` | Monthly | `1969-04` |
| `"W"` | Weekly | Dates |
| `"D"`, `"B"` | Daily, business daily | Dates |

If `freq` is omitted, it is inferred from regularly spaced dates. If a file
has no date column, give the first period instead:
`bg.load_timeseries(path, first_date="1969Q2", freq="Q")`.
""")
    code("data", """
print(data.index[:3])
print(f"{len(data)} quarters: {data.index[0]} to {data.index[-1]}")
""")
    md("data", """
## Arrays and Series

Arrays work too. As in statsmodels, pass `dates` and `freq` when you build
the model, or attach an index first with `set_time_index`. Without dates,
the model numbers the observations.
""")
    code("data", """
values = data["Inflation"].to_numpy()
series = bg.tsa.set_time_index(values, first_date="1969Q2", freq="Q")
series.index[:3]
""")
    md("data", """
## Presample observations

Lagged terms need earlier observations. The model builds lags itself and,
by default, starts estimation after the first `max(lags)` rows. To estimate
from 1969Q2 with lagged inflation, the bundled loader can also return the two
preceding quarters, rebuilt from the lag columns of the snapshot:
""")
    code("data", """
data = bg.datasets.load_quarterly_inflation(presample=True)
data[["Inflation", "SPF"]].head(4)
""")
    md("data", """
The SPF forecast for 1968Q4 is not in the snapshot, so it is missing. That
row only supplies lagged inflation; [step 2](specify.md) starts the estimation
sample at 1969Q2 with `start="1969Q2"`.

## Missing values

Missing values inside the estimation sample raise an error that names the
first affected date. Pass `missing="drop"` to trim rows with missing values
from the start and end of the sample. Gaps in the middle are never dropped,
because lags and shape recursions would then join periods that are not
adjacent: fill them or shorten the sample. A `PeriodIndex` must have
consecutive periods for the same reason.

## Look at the data

Inflation is the quarterly percentage change of the CPI, so the units are
percentage points (pp) per quarter. SPF is the survey forecast already
aligned with the quarter it forecasts.
""")
    code("data", """
fig, ax = plt.subplots(figsize=(9.5, 3.2), layout="constrained")
ax.plot(data.index.to_timestamp(), data["Inflation"], color="#257de0", lw=1.4, label="Inflation")
ax.plot(data.index.to_timestamp(), data["SPF"], color="#f47230", lw=1.4, label="SPF forecast")
ax.set(ylabel="pp per quarter", title="Quarterly CPI inflation and the SPF forecast")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e7e7e7")
ax.legend(frameon=False, ncols=2, loc="upper right")
plt.show()
""")

    # --------------------------------------------------------------- specify
    md("specify", r"""
# 2. Specify the model

A BEGE model has three parts: a conditional mean $\mu_t$, an innovation
$u_t=y_t-\mu_t$ that follows the BEGE distribution, and a process for the two
gamma shapes $p_t$ and $n_t$. Choose each part by name: name the dependent
variable and the regressors, pick a mean and a volatility process, and the
package writes the equations and prepares the data.
""")
    code("specify", """
model = bg.BEGE(
    data,
    endog="Inflation",
    exog="SPF",
    mean="ARX",
    lags=1,
    volatility="full",
    start="1969Q2",
)
model
""")
    md("specify", """
A notebook displays the model as typeset equations. `print` writes the same
specification in plain text, which also works in a terminal:
""")
    code("specify", "print(model)")
    md("specify", r"""
## Mean processes

| `mean=` | Options | Conditional mean $\mu_t$ |
|---|---|---|
| `"zero"` | | $0$ |
| `"constant"` (default) | | $c$ |
| `"AR"` | `lags`, `intercept` | $c+\sum_i\rho_i y_{t-i}$ |
| `"ARX"` | `lags`, `exog`, `exog_lags`, `intercept` | $c+\sum_i\rho_i y_{t-i}+\sum_j\phi_j x_{j,t}$ |
| `"forecast"` | `exog` with one column | the supplied forecast $f_t$, with no coefficients |

The lag options follow statsmodels. As in `AutoReg`, `lags=4` includes lags
1 to 4 and `lags=[1, 4]` selects lags 1 and 4. As in `ARDL`, `exog_lags=1`
includes each regressor at lags 0 and 1, `exog_lags=[1]` uses only its
previous value, and a dict such as `{"SPF": [0, 4]}` sets lags by column.
Passing `lags` or `exog` without `mean` selects an ARX mean, and
`intercept=False` removes $c$.

An ARX mean with two inflation lags and SPF at lags 0 and 1:
""")
    code("specify", """
arx22 = bg.BEGE(data, endog="Inflation", exog="SPF", lags=2, exog_lags=1, start="1969Q2")
print(arx22.specification.lines()[0])
arx22.mean_terms.to_frame()
""")
    md("specify", """
The model builds the lagged columns itself. Inspect the regressors before
estimating:
""")
    code("specify", "arx22.design_matrix.head(3)")
    md("specify", """
## The estimation sample

By default, estimation starts once every lag is available. `start` sets the
first estimation date instead, and earlier rows still supply lagged values;
`hold_back=2` does the same by count, as in statsmodels `AutoReg`. Use one
sample for every model you plan to compare. `end` stops the sample early.
""")
    code("specify", """
for lags in (1, 2):
    candidate = bg.BEGE(data, endog="Inflation", exog="SPF", lags=lags, start="1969Q2")
    first, last = candidate.sample
    print(f"lags={lags}: {candidate.nobs} quarters, {first} to {last}")
""")
    md("specify", r"""
## Volatility processes

The innovation is $u_t=\sigma_p(G_{p,t}-p_t)-\sigma_n(G_{n,t}-n_t)$ with
$G_{p,t}\sim\Gamma(p_t,1)$ and $G_{n,t}\sim\Gamma(n_t,1)$. Here, as in all
package output, each shape is dated by the observation it governs;
[volatility dynamics](../models.md#dates-in-the-package-output) writes the
same shapes $p_{t-1}$ and $n_{t-1}$, after the date at which they are known.
The volatility process says how the shapes respond to past innovations:

| `volatility=` | Process | Shapes respond to |
|---|---|---|
| `"constant"` | `ConstantBEGE` | nothing: both shapes are fixed |
| `"badgood"` | `BadGoodBEGE` | squared innovations, one loading per shape |
| `"inflationdeflation"` | `InflationDeflationBEGE` | positive shocks move $p_t$, negative shocks move $n_t$ |
| `"full"` (or `"gjr"`) | `FullBEGE` | positive and negative shocks separately, for each shape |
| `"egarch"` | `BEGEEGARCH` | size and sign of the standardized innovation, in logs |

Each process writes its own equations:
""")
    code("specify", """
for name in ["constant", "badgood", "inflationdeflation", "full", "egarch"]:
    process = bg.tsa.volatility_from_name(name)
    print(process.name)
    for _, text, _ in process.equations():
        print("    " + text)
""")
    md("specify", """
The same parts are available as objects, for options that names cannot
carry: `bg.ARXMean(lags=[1, 4], exog_lags=1)` or
`bg.FullBEGE(shape_floor=1e-4, initial_state=[2.0, 1.0])`.

## Parameters and bounds

Parameter names follow the equations: `rho_1` is $\\rho_1$ and `phi_p_plus`
is $\\phi_p^+$. The search bounds scale with the data, so the same
specification works for returns in percent or in decimals.
""")
    code("specify", """
pd.DataFrame(model.bounds, index=model.parameter_names, columns=["lower", "upper"]).round(3)
""")

    # -------------------------------------------------------------- estimate
    md("estimate", """
# 3. Estimate

`fit` estimates every parameter by maximum likelihood:
""")
    code("estimate", f"result = model.fit(seed={SEED})")
    md("estimate", r"""
The log likelihood
$\mathcal L(\theta)=\sum_t\log f(u_t;\,p_t,n_t,\sigma_p,\sigma_n)$ can have
several local maxima, so the starting values matter. `fit` therefore draws
random starting values from stable ranges:

- **Mean coefficients** are drawn around least squares, using its standard
  errors, and AR coefficients are shrunk until the AR process is stationary.
- **Shapes** have long-run levels between 0.3 and 6, and the least-squares
  variance is split at random between the two components to set the scales.
  Persistence is drawn between 0.3 and 0.99, and split at random between
  the autoregressive term and the loadings on the innovations.

Every draw satisfies all restrictions. Of `n_candidates` draws (by default
the larger of 100 and 20 times the number of parameters), the `n_starts`
best (default 5), together with the least-squares start, begin local
searches. `fit` returns the best endpoint. `result.starts` lists every
search:
""")
    code("estimate", "result.starts")
    md("estimate", """
A seed makes the draws reproducible. If you omit it, `fit` draws a fresh
seed and records it, so any run can be repeated:
""")
    code("estimate", """
print(f"converged: {result.converged}, log likelihood: {result.loglikelihood:.3f}, seed: {result.seed}")
""")
    md("estimate", """
## Local maxima

Different seeds draw different starting values, and a BEGE likelihood often
has several nearby local maxima. Compare a few seeds:
""")
    code("estimate", """
{seed: round(model.fit(seed=seed, cov_type=None).loglikelihood, 3) for seed in (1, 2, 3, 4)}
""")
    md("estimate", """
The seeds need not agree. Keep the fit with the highest log likelihood.
For a final estimate, raise `n_starts` (for example to 20) or `n_candidates`,
or try several seeds. Each extra search costs about one second here.
""")
    md("estimate", """
## Your own starting values

Pass a complete set of starting values, for example estimates from earlier
work, and `fit` runs one local search from them:
""")
    code("estimate", """
archived = bg.datasets.archived_parameters("full", "ARX(1,1)")
from_archive = model.fit(start_params=archived)
print(f"{from_archive.loglikelihood:.3f}, converged: {from_archive.converged}")
""")
    md("estimate", """
A dict may also name only some parameters. The others come from
`model.starting_values()`. Add `n_starts` to combine your values with
random starts:
""")
    code("estimate", f"""
partial = model.fit(start_params={{"c": 0.2, "rho_1": 0.1, "phi_1": 0.8}}, n_starts=3, seed={SEED})
partial.starts[["start", "initial loglik", "final loglik", "converged"]]
""")
    md("estimate", """
## Optimization methods

| `method=` | Search | Restrictions |
|---|---|---|
| `"slsqp"` (default) | local, gradient-based | imposed as constraints |
| `"trust-constr"` | local, gradient-based | imposed as constraints |
| `"l-bfgs-b"`, `"tnc"` | local, gradient-based | bounds; other restrictions by rejection |
| `"powell"`, `"nelder-mead"` | local, derivative-free | bounds; other restrictions by rejection |
| `"de"`, `"de+slsqp"` | global differential evolution, optionally refined | imposed as constraints |

Gradients are numerical. `maxiter`, `tol` and `options` pass through to
scipy, and `bounds` can narrow the search region. Compare methods on the
same model:
""")
    code("estimate", f"""
lbfgs = model.fit(method="l-bfgs-b", seed={SEED})
de = model.fit(method="de+slsqp", maxiter=30, seed={SEED})
bg.compare_results({{"SLSQP": result, "L-BFGS-B": lbfgs, "DE + SLSQP": de}}).round(3)
""")
    md("estimate", """
## Convergence and standard errors

`converged` reports the optimizer's own test at the returned endpoint. It
does not prove that the maximum is global. After a converged search, `fit`
computes robust (sandwich) standard errors from numerical scores and the
Hessian. It declines when a parameter sits at a bound, when an innovation
lies at a density spike, or when the information matrix is not positive
definite, and the summary then states the reason. Pass `cov_type=None` to
skip this step, or `cov_type="observed"` for the inverse information matrix.
""")
    code("estimate", "result.diagnostics")

    # ---------------------------------------------------------------- report
    md("report", """
# 4. Report results

`summary()` reports a fit in a fixed order: the model in mathematics, the
parameter estimates, the estimation statistics, and the distribution of
the conditional moments over the sample.
""")
    code("report", "print(result.summary())")
    md("report", r"""
**Model specification** repeats the equations of step 2. **Mean model** and
**Volatility model** give each estimate with its standard error, $z$
statistic, $p$-value and 95% interval. **Estimation** lists the sample, the
optimizer and its status, the number of searches, the seed, and the
information criteria

$$\mathrm{AIC}=2k-2\mathcal L,\qquad \mathrm{BIC}=k\ln T-2\mathcal L,\qquad
\mathrm{HQIC}=2k\ln\ln T-2\mathcal L,$$

for $k$ parameters and $T$ observations; smaller is better.
**Conditional moments over the sample** summarizes the model's own
distribution at each date: the variance $V_t=p_t\sigma_p^2+n_t\sigma_n^2$, the
volatility $\sqrt{V_t}$, the skewness
$S_t=2(p_t\sigma_p^3-n_t\sigma_n^3)/V_t^{3/2}$, the kurtosis
$K_t=3+6(p_t\sigma_p^4+n_t\sigma_n^4)/V_t^2$, and the shapes. These rows
describe how risk changed over time, not uncertainty about the estimates.

In a notebook, the summary displays as a table with typeset equations:
""")
    code("report", "result.summary()")
    md("report", """
## The pieces of the report

Every number in the summary is also available directly, with the
statsmodels names where one exists:
""")
    code("report", "result.parameter_table.round(4)")
    code("report", """
print(f"llf {result.llf:.3f}  aic {result.aic:.3f}  bic {result.bic:.3f}  hqic {result.hqic:.3f}")
result.moment_summary().round(3)
""")
    md("report", """
## Compare models

`compare_results` checks that the models use identical observations and
dates, then lists their likelihoods and information criteria.
""")
    code("report", f"""
results = {{"full": result}}
for name in ["constant", "egarch"]:
    results[name] = bg.BEGE(
        data, endog="Inflation", exog="SPF", lags=1, volatility=name, start="1969Q2"
    ).fit(seed={SEED})
bg.compare_results(results).round(3)
""")
    md("report", """
Check the `Converged` column before ranking models, and read the notes at the
end of each summary. The EGARCH notes explain why its standard errors are
missing: some innovations sit at a density spike, where finite differences
are unreliable.
""")
    code("report", """
print("\\n".join(results["egarch"].summary().notes))
""")
    md("report", """

## Another covariance

`inference` recomputes the standard errors with another covariance type:
""")
    code("report", """
result.inference("observed")[["Estimate", "Std. error"]].T.round(3)
""")
    code("report", 'result.inference("robust");  # restore the default')

    # --------------------------------------------------------------- analyze
    md("analyze", r"""
# 5. Analyze conditional paths

A BEGE model lets the whole distribution of the next innovation change over
time, not only its variance. The result stores the conditional variance,
volatility, skewness and kurtosis at each date, together with the shapes
$p_t$ and $n_t$. `plot()` shows them in one figure. `units` labels the axes
without rescaling the data.
""")
    code("analyze", 'fig = result.plot(units="pp")')
    md("analyze", """
Each method below returns a Matplotlib figure for one question. Shocks to
inflation risk show as spikes in the conditional volatility, drawn here
beside the absolute innovations they respond to:
""")
    code("analyze", 'fig = result.plot_volatility(units="pp")')
    md("analyze", """
How the shape of the distribution moved, with dashed reference lines at the
symmetric and normal values:
""")
    code("analyze", 'fig = result.plot_moments(units="pp")')
    md("analyze", r"""
Which component drove it: a large $n_t$ thickens the left tail of
inflation surprises, and a large $p_t$ the right tail.
""")
    code("analyze", "fig = result.plot_shapes()")
    md("analyze", """
And how well the conditional mean tracks inflation, with the standardized
innovations below:
""")
    code("analyze", 'fig = result.plot_fit(units="pp")')
    md("analyze", """
## Choose panels, dates and titles

`columns` selects any path (or the panels `"mean"`, `"shapes"` and
`"volatility_fit"`), `start` and `end` select dates, and `ncols`, `figsize`
and `title` set the layout. Every figure can be edited or saved as PNG, SVG
or PDF; plotting never changes your global Matplotlib settings.
""")
    code("analyze", """
fig = result.plot(
    ["variance", "skewness", "p", "n"],
    ncols=2,
    start="2000Q1",
    title="Inflation risk since 2000",
    units="pp",
)
fig.savefig("inflation-risk.png", dpi=200, bbox_inches="tight")
""")
    md("analyze", """
## The paths as data

`result.paths` holds every path, indexed by date, for your own analysis:
""")
    code("analyze", """
result.paths[["mean", "variance", "skewness", "kurtosis", "p", "n"]].tail().round(3)
""")
    md("analyze", """
The same series are properties: `conditional_variance`,
`conditional_volatility`, `conditional_skewness`, `conditional_kurtosis`,
`conditional_p`, `conditional_n`, `fittedvalues`, `resid` and
`standardized_residuals`.
""")

    # -------------------------------------------------------------- advanced
    md("advanced", r"""
# Advanced: customize the model

The prepared specifications cover common cases. This page shows three ways
to go further while keeping the precise density: use the density alone,
write a new shape process, or subclass `bg.BEGE` to change the model and
keep estimation, the summary and the plots.

## Use the density alone

`bege_logpdf` evaluates the log density of
$u=\sigma_p(G_p-p)-\sigma_n(G_n-n)$ at any points, and
`bege_logpdf_with_partials` adds its derivatives with respect to
$(u, p, n, \sigma_p, \sigma_n)$. Any likelihood can be built from them. Here,
an iid sample is fitted by scipy with the analytical gradient:
""")
    code("advanced", """
from scipy.optimize import minimize

u = bg.bege_rvs(2.0, 1.0, 0.5, 0.8, size=2000, random_state=1)


def negative_loglik(theta):
    p, n, sigma_p, sigma_n = np.exp(theta)  # positive parameters
    logpdf, partials = bg.bege_logpdf_with_partials(u, p, n, sigma_p, sigma_n)
    gradient = partials[:, 1:].sum(axis=0) * np.exp(theta)  # chain rule
    return -logpdf.sum(), -gradient


fit = minimize(negative_loglik, np.log([1.0, 1.0, 0.5, 0.5]), jac=True, method="BFGS")
pd.Series(np.exp(fit.x), index=["p", "n", "sigma_p", "sigma_n"]).round(3)
""")
    md("advanced", r"""
The estimates are close to the values that generated the sample (2, 1, 0.5
and 0.8). `bege_moments` returns the variance, skewness and kurtosis of any
parameters.

## A new shape process

Subclass `bg.ShapeProcess`, name the parameters (the two scales last), and
write one update step and the first state. This process lets each shape
respond to the absolute innovation instead of its square:

$$p_t=p_0+\rho_p\,p_{t-1}+\phi_p\,|u_{t-1}|/\sigma_p,\qquad
n_t=n_0+\rho_n\,n_{t-1}+\phi_n\,|u_{t-1}|/\sigma_n.$$
""")
    code("advanced", """
class AbsoluteBEGE(bg.ShapeProcess):
    \"\"\"Shapes respond to the absolute value of the last innovation.\"\"\"

    name = "Absolute-value BEGE"
    parameter_names = ("p0", "n0", "rho_p", "rho_n", "phi_p", "phi_n", "sigma_p", "sigma_n")
    start_ranges = {"phi_p": (0.0, 0.5), "phi_n": (0.0, 0.5)}

    def step(self, state, u, params):
        p0, n0, rho_p, rho_n, phi_p, phi_n, sigma_p, sigma_n = params
        p = p0 + rho_p * state[0] + phi_p * abs(u) / sigma_p
        n = n0 + rho_n * state[1] + phi_n * abs(u) / sigma_n
        return np.maximum([p, n], self.shape_floor)

    def initial(self, params):
        p0, n0, rho_p, rho_n = params[:4]
        return np.array([p0 / (1 - rho_p), n0 / (1 - rho_n)])

    def constraints(self, params):
        return 1 - self.margin - np.asarray(params[2:4])  # persistence below one

    def equations(self):
        return [
            ("Shapes", "pₜ = p₀ + ρₚ pₜ₋₁ + φₚ |uₜ₋₁| / σₚ",
             r"p_t = p_0 + \\rho_p\\,p_{t-1} + \\phi_p\\,|u_{t-1}|/\\sigma_p"),
            ("", "nₜ = n₀ + ρₙ nₜ₋₁ + φₙ |uₜ₋₁| / σₙ",
             r"n_t = n_0 + \\rho_n\\,n_{t-1} + \\phi_n\\,|u_{t-1}|/\\sigma_n"),
        ]
""")
    md("advanced", """
The new process works wherever a prepared one does, including random
starting values (drawn from `start_ranges` and default ranges by parameter
name) and the summary:
""")
    code("advanced", f"""
absolute = bg.BEGE(
    data, endog="Inflation", exog="SPF", lags=1, volatility=AbsoluteBEGE(), start="1969Q2"
).fit(seed={SEED})
print(absolute.summary())
""")
    md("advanced", r"""
For a GJR-type recursion, define `coefficients(params)` instead of `step`
and `initial`, as the prepared processes do. The package then filters it
with compiled code.

## A new model: subclass `BEGE`

Changes beyond the shape process, such as a mean that depends on risk,
belong in a subclass of `bg.BEGE`. Declare any new coefficients in
`extra_parameters` with their bounds, and override `conditional_inputs`,
which maps a parameter vector to the residuals, conditional means and
shapes. This BEGE-in-mean model adds $\lambda V_t$ to the mean, so inflation
can rise with inflation uncertainty:

$$\pi_t=c+\rho_1\pi_{t-1}+\phi_1\mathrm{SPF}_t+\lambda V_t+u_t.$$

The variance $V_t$ depends on past innovations, which depend on past means,
so the mean and shapes are computed together, one quarter at a time.
""")
    code("advanced", """
class BEGEInMean(bg.BEGE):
    \"\"\"BEGE model whose conditional mean includes lambda times the variance.\"\"\"

    extra_parameters = {"lam": (-5.0, 5.0)}  # name: (lower, upper)

    def conditional_inputs(self, params):
        mean, extra, vol = self.split_params(params)
        base = self.offset + self.design @ mean  # the ARX part
        sigma_p, sigma_n = vol[-2:]
        state = self.volatility.initial(vol)
        u, mu, shapes = np.empty(self.nobs), np.empty(self.nobs), np.empty((self.nobs, 2))
        for t in range(self.nobs):
            shapes[t] = state
            variance = state[0] * sigma_p**2 + state[1] * sigma_n**2
            mu[t] = base[t] + extra["lam"] * variance
            u[t] = self.y[t] - mu[t]
            state = self.volatility.step(state, u[t], vol)
        return u, mu, shapes[:, 0], shapes[:, 1]

    def equations(self):
        rows = super().equations()
        label, text, latex = rows[0]
        rows[0] = (label, text.replace(" + uₜ", " + λ Vₜ + uₜ"),
                   latex.replace(" + u_t", r" + \\lambda V_t + u_t"))
        return rows
""")
    md("advanced", r"""
With $\lambda=0$ the model is the Full BEGE model of step 3, so its estimates
make a natural starting point; two random starts are added for safety.
""")
    code("advanced", f"""
in_mean_model = BEGEInMean(
    data, endog="Inflation", exog="SPF", lags=1, volatility="full", start="1969Q2"
)
start = dict(result.params, lam=0.0)  # step 3 estimates, with lambda = 0
in_mean = in_mean_model.fit(start_params=start, n_starts=3, seed={SEED})
print(in_mean.summary())
""")
    md("advanced", """
The subclass reuses the data handling, the random starts, every
optimization method, standard errors, the summary (with a table for the
additional parameters) and every plot. Two methods may need attention in a
subclass: `simulate` follows the prepared mean and shape recursions, so
override it for new dynamics; and `constraints` can be extended by calling
`super().constraints(params)` and appending new restrictions, each feasible
when positive.
""")
    code("advanced", "fig = in_mean.plot_moments(units=\"pp\")")
    return out


NAVIGATION = {
    "data": ("getting-started.html", "Overview", "specify.html", "2. Specify the model"),
    "specify": ("data.html", "1. Load data", "estimate.html", "3. Estimate"),
    "estimate": ("specify.html", "2. Specify the model", "report.html", "4. Report results"),
    "report": ("estimate.html", "3. Estimate", "analyze.html", "5. Analyze conditional paths"),
    "analyze": ("report.html", "4. Report results", "advanced.html", "Advanced: customize"),
    "advanced": ("analyze.html", "5. Analyze conditional paths", "../examples/inflation.html",
                 "Inflation example"),
}


def footer(page):
    back, back_label, forward, forward_label = NAVIGATION[page]
    back = "../getting-started.html" if back == "getting-started.html" else back
    return (
        "\n```{raw} html\n"
        '<div class="bege-actions">'
        f'<a class="md-button" href="{back}">← {back_label}</a>'
        f'<a class="md-button md-button--primary" href="{forward}">Next · {forward_label} →</a>'
        "</div>\n```\n\n"
        "The outputs on this page come from the executed "
        "[guide notebook](../_static/examples/getting-started.ipynb).\n"
    )


def execute(kernel="python3"):
    notebook = nbf.v4.new_notebook(
        cells=cells(),
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
    )
    with tempfile.TemporaryDirectory(prefix="bege-guide-") as work:
        NotebookClient(
            notebook, timeout=900, kernel_name=kernel, resources={"metadata": {"path": work}}
        ).execute()
    nbf.validate(notebook)
    errors = [
        o for c in notebook.cells if c.cell_type == "code" for o in c.outputs
        if o.output_type == "error"
    ]
    if errors:
        raise RuntimeError(f"The guide notebook failed: {errors[0]['evalue']}")
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, NOTEBOOK)
    print(f"Executed {sum(c.cell_type == 'code' for c in notebook.cells)} cells: {NOTEBOOK}")


def render():
    target = ROOT / "docs/guide"
    target.mkdir(parents=True, exist_ok=True)
    clear_images("getting-started")
    for page, _ in PAGES:
        render_notebook(NOTEBOOK, target / f"{page}.md", "getting-started", footer(page), page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", default="python3")
    parser.add_argument("--render", action="store_true", help="only render the saved notebook")
    args = parser.parse_args()
    if not args.render:
        execute(args.kernel)
    render()
