"""Build, execute and render the Getting started guide.

One notebook holds the whole guide, so later steps reuse the data, model
and result of earlier ones. Each cell carries the page it belongs to, and
the renderer writes one documentation page per step:

    python scripts/build_guide.py            # execute and render
    python scripts/build_guide.py --render   # render the saved notebook

The guide uses the simulated monthly data bundled with the package, so it
describes no particular application. Requires nbformat, nbclient and
ipykernel, plus the package and Matplotlib.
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
    ("data", "1. Data"),
    ("specify", "2. Specification"),
    ("estimate", "3. Estimation"),
    ("report", "4. Reading the results"),
    ("analyze", "5. Conditional distributions"),
    ("advanced", "Beyond the precanned models"),
]
SEED = 20261222
SPEC = 'endog="y", exog="x", exog_lags=[1], lags=1'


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
    md("data", r"""
```{raw} html
<div class="bege-eyebrow">User manual · Step 1</div>
```

# 1. Data

A BEGE model describes one series $y_t$ observed at a regular frequency: an
excess return, a growth rate, an inflation rate, the change in a yield or a
spread. Predictors $x_t$ may enter its conditional mean. This page states
what the model assumes about the data, reads the example series and takes a
first look at the features the model is built to explain.

## What the model assumes

**A stationary series.** The shapes $p_{t-1}$ and $n_{t-1}$ revert to
long-run levels and the conditional mean is a stationary autoregression.
Model returns, growth rates and changes, not prices or log levels.

**Consecutive periods.** As the conditional variance in a GARCH model, the
shapes are updated every period from the previous shock. A gap would join
two periods that are not adjacent, so a missing value inside the estimation
sample is an error rather than something the package drops: fill it or
shorten the sample. Missing values at the start or the end can be trimmed
with `missing="drop"`.

**Enough observations in the tails.** What separates good from bad
volatility is skewness, kurtosis and their movements over time, which the
relatively few large shocks determine. These parameters are estimated less
precisely than the variance parameters of a GARCH model on the same sample.
The [recovery experiments](../examples/synthetic/index.md) show how the
precision grows with the sample size.

**Frequency.** Temporal aggregation pushes shocks toward normality. At low
frequencies the estimated shapes are larger and the model comes closer to a
Gaussian GARCH model. If both shapes are estimated in the hundreds, the data
show little skewness or excess kurtosis and the BEGE structure is weakly
identified ([numerical behavior](../numerics.md#very-large-shapes)).

**Units.** The scales $\sigma_p$ and $\sigma_n$ and the mean coefficients are
in the units of $y_t$; the shapes, the skewness and the kurtosis are
unit-free. Measuring $y_t$ in percent rather than in decimals multiplies the
scales and the mean coefficients by 100 and changes nothing else. The
parameter space does not depend on the units, so no rescaling is needed.

## The example data

These pages use 1,200 months of simulated data, 1926-01 to 2025-12, that ship
with the package: a series `y` and a persistent predictor `x`. They were drawn
from a Full BEGE-GJR model in which last month's $x$ predicts $y$, positive
news mainly raises the good-environment shape and negative news the
bad-environment shape. `bg.datasets.simulated_parameters()` returns the true
values, so every estimate below can be checked against the truth; nothing in
the estimation uses them. The draw was chosen among ten of the same design
so that every estimate in step 4 is interior and has a standard error. In
half of the other draws a parameter ended on the boundary of the parameter
space or an observation at the density's branch point, cases that
[step 3](estimate.md#standard-errors) explains.
Applications to observed data are in [Numerical examples](../examples/index.md).

## Read the data

`load_timeseries` reads a CSV, Excel or Parquet file, or takes a DataFrame
you already have. It builds a time index from the date column, sorts the
rows and rejects duplicate dates. Monthly, quarterly and annual data receive
a `PeriodIndex`, so `1926-01` names a month rather than a day; `freq` takes
the pandas aliases `"M"`, `"Q"`, `"Y"`, `"W"`, `"D"` and `"B"`. NumPy arrays
work as well, with `dates` and `freq` passed to the model.
""")
    code("data", """
%matplotlib inline
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

import bege_current.api as bg

plt.rcParams["figure.dpi"] = 110
path = bg.datasets.file_path("simulated_monthly.csv")
data = bg.load_timeseries(path, date="Date", freq="M")
print(f"{len(data)} months, {data.index[0]} to {data.index[-1]}")
data.head().round(3)
""")
    md("data", r"""
## A first look

Three features of the raw data motivate a BEGE model: skewness, kurtosis
above the normal value of 3, and serial correlation in squared deviations
from the mean, which signals volatility clustering. A GARCH model with
normal shocks captures the third; a BEGE model lets all three vary
together, through the two shapes.
""")
    code("data", """
def first_look(series):
    squared = (series - series.mean()) ** 2
    return {"Mean": series.mean(), "Std. dev.": series.std(), "Skewness": series.skew(),
            "Kurtosis": series.kurt() + 3, "AC(1)": series.autocorr(),
            "AC(1) of squares": squared.autocorr()}

pd.DataFrame({name: first_look(data[name]) for name in ["y", "x"]}).T.round(3)
""")
    md("data", r"""
The series is negatively skewed and fat-tailed, and its squares are
autocorrelated. The predictor is close to normal and highly persistent, as
valuation ratios and interest-rate spreads typically are. The negative
skewness suggests that bad-environment shocks dominate the large moves;
step 4 measures this directly.
""")
    code("data", """
fig, axes = plt.subplots(2, 1, figsize=(9.5, 4.4), sharex=True, layout="constrained")
for ax, name, color in zip(axes, ["y", "x"], ["#257de0", "#f47230"]):
    ax.plot(data.index.to_timestamp(), data[name], color=color, lw=0.9)
    ax.set_ylabel(name)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e7e7e7")
axes[0].set_title("Simulated monthly series y and predictor x", loc="left", fontsize=11)
plt.show()
""")
    md("data", r"""
## Presample observations and the estimation sample

Lagged terms need earlier observations. The model builds the lagged columns
itself and starts the estimation sample once every lag exists: with one lag
of $y_t$ and of $x_t$, the first month serves only as a lag. `start` sets a
later first date and `end` an earlier last date. Fit every model you intend
to compare on the same sample, because log likelihoods computed on different
observations are not comparable; [step 4](report.md) checks this for you.
""")

    # --------------------------------------------------------------- specify
    md("specify", r"""
```{raw} html
<div class="bege-eyebrow">User manual · Step 2</div>
```

# 2. Specification

A BEGE model has three parts: the conditional mean $\mu_{t-1}$, which removes
the predictable part of $y_t$; the BEGE distribution of the shock
$u_t=y_t-\mu_{t-1}$; and the recursion that moves the two shapes. The
distribution is fixed. The mean and the shape recursion are your choices.
[Volatility dynamics](../models.md) writes every specification out; this page
is about choosing among them.

## The conditional mean

The mean defines the shock. Whatever $\mu_{t-1}$ fails to predict ends up in
$u_t$, and the volatility process will try to explain it: an omitted
autoregressive term appears as serial correlation in the shocks, and an
omitted predictor with an asymmetric effect can appear as skewness. Choose
the mean as you would for a GARCH model, from economics and from the serial
correlation of the standardized shocks ([step 5](analyze.md#is-the-model-adequate)).

The mean can use only information available at the end of period $t-1$:
lags of $y_t$, predictors dated $t-1$ or earlier, or a forecast of $y_t$
made at $t-1$, such as a survey or analyst forecast. A regressor observed
during period $t$ turns $u_t$ into a regression residual rather than news,
and the volatility estimates then describe that residual.

| `mean=` | Conditional mean $\mu_{t-1}$ | Typical use |
|---|---|---|
| `"zero"` | $0$ | demeaned data, high-frequency returns |
| `"constant"` (default) | $c$ | a series with no predictable component |
| `"AR"` | $c+\sum_i\rho_i\,y_{t-i}$ | a persistent series |
| `"ARX"` | $c+\sum_i\rho_i\,y_{t-i}+\sum_j\phi_j\,x_{j,t-\ell_j}$ | predictive regressions |
| `"forecast"` | $f_{t\mid t-1}$ | an external forecast taken as the conditional mean, with no coefficients |

A column passed as `exog` enters at the date of its row; `exog_lags=[1]` uses
its previous value, which is what a predictive regression needs. As in
statsmodels, `lags=12` includes lags 1 to 12 and `lags=[1, 12]` only lags 1
and 12. AR coefficients are constrained to a stationary process.

## The volatility process

Each specification answers a question about how risk responds to news.

- **Constant BEGE**: is the distribution of shocks skewed and fat-tailed but
  constant over time? It is the benchmark against which every form of time
  variation is tested.
- **BadGood BEGE**: do good and bad volatility have their own level,
  persistence and response to the size of the news? A large positive and a
  large negative shock raise each shape by the same amount.
- **InflationDeflation BEGE**: does news of each sign thicken only its own
  tail? Positive shocks raise $p$, negative shocks raise $n$.
- **Full BEGE-GJR**: both shapes respond to both signs, by different amounts.
  It nests the three specifications above and, through its variance, the
  volatility dynamics of the GJR-GARCH model. A volatility response that is
  larger after negative shocks can come from good volatility, bad volatility
  or both, and the model tells them apart.
- **BEGE-EGARCH**: the log shapes respond to the size and the sign of the
  standardized shock. Logs keep the shapes positive without sign
  restrictions. The model is not nested in the GJR family.

A practical sequence is to estimate the Full model and its restrictions on
one sample and let likelihood-ratio tests and information criteria choose
([step 4](report.md#choosing-among-specifications)). The Full model has ten
volatility parameters; in samples of a few hundred observations the
restricted models are often estimated more precisely.

## What the data can tell apart

**Shapes and scales.** A gamma component with shape $k$ and scale $\sigma$
has variance $k\sigma^2$, skewness $2/\sqrt k$ and excess kurtosis $6/k$. Its
size and its form are therefore identified separately, the form by the
higher moments. When the data are close to normal, the shapes are large,
skewness and excess kurtosis are small, and the likelihood is nearly flat in
the direction that keeps $k\sigma^2$ fixed: the variance is estimated
precisely while the shape and the scale are not.

**Boundaries.** Shape intercepts and loadings must be nonnegative to keep the
shapes positive. A loading estimated at zero lies on the boundary of the
parameter space. Its standard error is not reported, and tests of zero
restrictions have nonstandard distributions (step 4).

**The parameter space and nothing more.** `model.bounds` contains only these
restrictions: positive scales, nonnegative shape intercepts and loadings,
persistence in $[0,1]$ and stationary AR coefficients. The intercept and the
regressor coefficients are unrestricted, and no limit depends on the data or
their units. Restrictions that involve several parameters, AR stationarity
and shape persistence below one, enter as constraints.

## Write the model

One call names the series, the mean and the volatility process; the package
builds the lags, selects the sample and writes the model out:
""")
    code("specify", f"""
model = bg.BEGE(data, {SPEC}, volatility="full")
model
""")
    md("specify", r"""
`print(model)` gives the same equations as text, for a terminal. The parameter
tables in step 4 use these symbols. The package dates each shape by the
observation it governs, so $p_t$ above is the shape of the distribution of
$y_t$, which [Volatility dynamics](../models.md#dates-in-the-package-output)
writes $p_{t-1}$, after the date at which it is known. The two are the same
model.

The other specifications differ only in `volatility=`: `"constant"`,
`"badgood"`, `"inflationdeflation"`, `"full"` or `"egarch"`. Options that a
name cannot carry, such as a different floor for the shapes, are passed as
objects, for example `volatility=bg.FullBEGE(shape_floor=1e-3)`.
""")

    # -------------------------------------------------------------- estimate
    md("estimate", r"""
```{raw} html
<div class="bege-eyebrow">User manual · Step 3</div>
```

# 3. Estimation

## The likelihood

Given the parameters $\theta$, the shapes are computed recursively from past
shocks, starting from their long-run level; there are no latent states to
filter. The log likelihood is the sum of the log BEGE densities of the
shocks,

$$\mathcal L(\theta)=\sum_{t=1}^{T}\log f\bigl(y_t-\mu_{t-1};\ p_{t-1},\ n_{t-1},\ \sigma_p,\ \sigma_n\bigr),$$

conditional on the presample observations, exactly as for a GARCH model. The
estimator maximizes $\mathcal L$ over the parameter space, subject to AR
stationarity and shape persistence below one.

## Why one search is not enough

The BEGE likelihood is not concave and often has several local maxima. Two
features of the model are responsible:

- **Flat directions.** Shapes trade off against scales when a component is
  close to normal (step 2), and, as in GARCH models, the persistence of the
  shapes trades off against their response to news.
- **Density spikes.** When $p+n\le1$ at some date, the density of that
  date's shock is unbounded at one point, $u=n\sigma_n-p\sigma_p$. Parameters
  that move the spike onto an observation raise the likelihood without
  limit, as in a mixture of normals with free variances. The random starts
  keep the long-run shapes away from this region, and the summary reports any
  date where $p+n\le1$.

A local optimizer started from one point can therefore stop at a local
maximum. `fit` searches from several random points instead.

## Random starting values

`fit` draws its starting values at random rather than taking values chosen
for a particular data set:

- the mean coefficients are drawn around their least-squares estimates,
  using the least-squares standard errors, and shrunk until the AR part is
  stationary;
- the long-run shapes are drawn between 0.3 and 6, from heavy-tailed to
  nearly normal components, and the least-squares residual variance is split
  at random between the two components, which sets the scales;
- the total persistence of each shape is drawn between 0.3 and 0.99 and
  split at random between the autoregressive term and the loadings.

The only inputs from the data are least-squares estimates, so the same rule
works for any series in any units, and every draw satisfies the model's
restrictions. Of `n_candidates` draws, by default the larger of 100 and 20
times the number of parameters, the `n_starts` with the highest likelihood
(default 5) start local searches. `fit` returns the best endpoint, and
`result.starts` lists every search:
""")
    code("estimate", f"""
result = model.fit(seed={SEED})
result.starts[["start", "initial loglik", "final loglik", "converged", "iterations"]].round(3)
""")
    md("estimate", r"""
Here every search ends at the same log likelihood. The seed makes the draws
reproducible; without one, `fit` draws a seed and
records it in the summary, so every fit can be repeated.

## Has the maximum been found?

**Compare seeds.** Different seeds draw different candidates. When they reach
the same log likelihood, the maximum is probably global; when they do not,
keep the best fit and raise `n_starts` for the final estimate.
""")
    code("estimate", """
seeds = {seed: model.fit(seed=seed, cov_type=None).loglikelihood for seed in (1, 2, 3)}
pd.Series(seeds, name="Log likelihood").rename_axis("Seed").to_frame().round(3)
""")
    md("estimate", r"""
Here the three seeds agree.

**Search more for the final estimate.** The default of five searches is a
quick first pass. For the estimate you report, use more searches and check
that several of them end at the same, highest value:
""")
    code("estimate", f"""
result = model.fit(seed={SEED}, n_starts=10)
reached = (result.starts["final loglik"] > result.llf - 1e-3).sum()
print(f"Log likelihood {{result.llf:.3f}}, reached by {{reached}} of {{len(result.starts)}} searches")
""")
    md("estimate", r"""
The rest of this manual uses this fit.

**Warm-start from a nested model.** Every restricted specification is a point
in the parameter space of the Full model, so the Full maximum is at least as
high as the maximum of any restriction. A Full fit with a lower log
likelihood than a restricted fit has stopped at a local maximum: restart it
from the restricted estimates with `start_params`, which also accepts a dict
that names only some parameters.

**Read the notes.** `converged` reports the optimizer's own test at the
endpoint; it does not show that the maximum is global. The summary notes a
point seen during the search with a higher likelihood that ended no search,
as happens near a density spike.

## Standard errors

After a converged search, `fit` computes the sandwich covariance
$\hat H^{-1}\hat S\hat H^{-1}$ from numerical second derivatives $\hat H$
and the outer product of the scores $\hat S$. Under correct specification it
agrees asymptotically with the inverse information; under a misspecified
density it still estimates the sampling variance of the quasi-maximum
likelihood estimator around its pseudo-true value (White, 1982).
`cov_type="observed"` uses the inverse information instead. The summary
withholds standard errors, and says why, in three cases:

- a parameter is at or next to the boundary of the parameter space, such as
  a loading estimated at zero, where the normal approximation fails;
- an observation lies close to a density spike, where numerical derivatives
  are unreliable;
- the information matrix is not positive definite, a flat direction of the
  likelihood.

## Known parameter values

`model.fix(params)` evaluates the model at given values, such as published
estimates, a calibration or the truth in a simulation. It filters the shapes
and returns the same result object as `fit`, with the summary and the plots,
without estimating anything.

## Other optimizers

`method=` selects the local optimizer: SLSQP (default) and `"trust-constr"`
impose the restrictions as constraints, and `"l-bfgs-b"`, `"tnc"`,
`"powell"` and `"nelder-mead"` reject infeasible points. `"de+slsqp"` runs
differential evolution, a global search over the region spanned by the
random draws, and refines its result with SLSQP. Gradients are numerical.
""")

    # ---------------------------------------------------------------- report
    md("report", r"""
```{raw} html
<div class="bege-eyebrow">User manual · Step 4</div>
```

# 4. Reading the results

`summary()` reports a fit in the layout of statistical packages such as
statsmodels: the model, the estimates, the estimation statistics and the
distribution of the conditional moments over the sample.
""")
    code("report", "print(result.summary())")
    md("report", r"""
- **Model specification** writes the estimated model. The parameter rows below
  use the same symbols.
- **Mean model** and **Volatility model** report each estimate with its
  robust standard error, the $z$ statistic, its two-sided $p$-value from the
  normal distribution and the 95% interval. For intercepts and loadings,
  which cannot be negative, the test against zero is one-sided in substance,
  and close to zero the normal approximation is poor.
- **Estimation** lists the sample, the optimizer, the searches and the seed,
  and the information criteria
  $\mathrm{AIC}=2k-2\mathcal L$, $\mathrm{BIC}=k\ln T-2\mathcal L$ and
  $\mathrm{HQIC}=2k\ln\ln T-2\mathcal L$ for $k$ parameters and $T$
  observations; smaller is better.
- **Conditional moments over the sample** gives the distribution across dates
  of the conditional variance $V_t$, volatility, skewness $S_t$, kurtosis
  $K_t$ and the two shapes. It describes how risk varied over time, not
  uncertainty about the estimates.
- **Notes** state how the standard errors were computed, or why they were not,
  and flag spikes and convergence problems. Read them before the estimates.

In a notebook, `result.summary()` displays as a table with typeset equations.
`result.params`, `result.bse`, `result.parameter_table`, `result.llf`,
`result.aic` and `result.moment_summary()` return the same numbers for your
own tables, and `result.parameter_symbols` labels them in this notation.

## What the estimates say

The loadings are easiest to read through their effect on next month's
distribution. Start from the average shapes over the sample, feed in a shock
of a given size, and compute the moments of the next shock. This is the BEGE
counterpart of the news impact curve of Engle and Ng (1993):
""")
    code("report", """
volatility = result.params[list(model.volatility.parameter_names)].to_numpy()
sigma_p, sigma_n = result.params["sigma_p"], result.params["sigma_n"]
average = result.paths[["p", "n"]].mean().to_numpy()
size = result.resid.std()
rows = {}
for k in (-3, -2, -1, 0, 1, 2, 3):
    p, n = model.volatility.step(average, k * size, volatility)
    moments = bg.bege_moments(p, n, sigma_p, sigma_n)
    rows[f"{k:+d} s.d." if k else "No news"] = {
        "pₜ₊₁": p, "nₜ₊₁": n, "Variance": moments["variance"],
        "Skewness": moments["skewness"], "Kurtosis": moments["kurtosis"]}
pd.DataFrame(rows).T.rename_axis("Shock uₜ").round(3)
""")
    md("report", r"""
Negative news raises mainly the bad-environment shape: the variance rises and
the next shock becomes more negatively skewed. Positive news of the same size
raises mainly the good-environment shape, so the variance also rises, though
by less, and the skewness moves the other way. A Gaussian GJR model captures only the
asymmetry in the variance; the BEGE model also reports which tail the news
thickens.

Because the data are simulated, the estimates can be compared with the
values that generated them. With 1,200 observations every error is smaller
than two standard errors. The two loadings that are small in truth,
$\phi_p^-$ and $\phi_n^+$ at 0.15, are estimated near zero with wide
intervals, which matters for the tests below:
""")
    code("report", """
truth = pd.Series(bg.datasets.simulated_parameters())
check = pd.DataFrame({"True": truth, "Estimate": result.params, "Std. error": result.bse})
check["(Estimate − True) / s.e."] = (check["Estimate"] - check["True"]) / check["Std. error"]
check.rename(index=result.parameter_symbols).round(3)
""")
    md("report", r"""
## Choosing among specifications

`compare_results` lists the log likelihood and the information criteria of
several fits after checking that they use the same observations. The three
GJR restrictions are nested in the Full model, so a likelihood-ratio
statistic $\mathrm{LR}=2(\mathcal L_{\text{Full}}-\mathcal L_{\text{restricted}})$
also compares them, with as many degrees of freedom as restrictions:
""")
    code("report", f"""
names = {{"Full BEGE-GJR": "full", "BadGood": "badgood", "InflationDeflation": "inflationdeflation",
         "Constant": "constant", "BEGE-EGARCH": "egarch"}}
fits = {{"Full BEGE-GJR": result}}
for label, name in list(names.items())[1:]:
    fits[label] = bg.BEGE(data, {SPEC}, volatility=name).fit(seed={SEED})

table = bg.compare_results(fits)[["Parameters", "Log likelihood", "AIC", "BIC"]].rename_axis(None)
nested = ["BadGood", "InflationDeflation", "Constant"]
table.loc[nested, "LR"] = 2 * (result.llf - table.loc[nested, "Log likelihood"])
table.loc[nested, "df"] = len(result.params) - table.loc[nested, "Parameters"]
table["p-value"] = stats.chi2.sf(table["LR"], table["df"])
table = table.rename(columns={{"Parameters": "k"}})  # k as in the AIC formula
table.style.format(precision=3, na_rep="").format(precision=0, subset=["k", "df"], na_rep="")
""")
    md("report", r"""
The reference distributions need care. BadGood imposes
$\phi_j^+=\phi_j^-$, an interior restriction, and its $\chi^2$ test is
standard. InflationDeflation sets two loadings to zero, the boundary of the
parameter space; the statistic then follows a mixture of $\chi^2$
distributions with fewer degrees of freedom (Andrews, 2001), so the
$\chi^2$ $p$-value is conservative. The Constant model sets every loading and
the persistence to zero, and the persistence is then not identified under the
null, the problem studied by Davies (1987); the $\chi^2$ $p$-value is only
indicative. BEGE-EGARCH is not nested in the GJR family and is compared by
information criteria alone.

Here the test rejects BadGood at the 5% level, so the shapes respond
differently to good and bad news, and it rejects the Constant model
decisively. It does not reject InflationDeflation, although the data were
generated with $\phi_p^-=\phi_n^+=0.15$: loadings that small are hard to
detect in 1,200 months, as their standard errors above show, and BIC also
prefers InflationDeflation. BEGE-EGARCH reaches a higher likelihood
than the Full model with the same number of parameters and has the lowest
AIC. Neither result is a failure of the method. The tests have little power
against small loadings, and a non-nested model can fit a finite sample better
than the model that generated it. When specifications are this close, report
the main results under each of them.
""")

    # --------------------------------------------------------------- analyze
    md("analyze", r"""
```{raw} html
<div class="bege-eyebrow">User manual · Step 5</div>
```

# 5. Conditional distributions

In a GARCH model only the conditional variance moves. In a BEGE model the
two shapes move the whole conditional distribution: its variance

$$V_{t-1}=\sigma_p^2\,p_{t-1}+\sigma_n^2\,n_{t-1},$$

its skewness, which is negative when bad-environment risk dominates, and its
kurtosis, which is high when either shape is small. `result.paths` holds the
conditional mean, the two shapes and the conditional moments at every date,
with the residuals and the standardized residuals. `plot()` draws them:
""")
    code("analyze", "fig = result.plot()")
    md("analyze", r"""
Each row of `result.paths` describes the distribution of that date's
observation, formed with information up to the previous date. Large shocks
of either sign raise the variance, negative ones mostly through $n$ and
positive ones mostly through $p$. High variance therefore comes with negative
skewness after bad news and with positive skewness after good news. Kurtosis
is highest in calm periods, when both shapes are small and the gamma
components are far from normal, and falls after large shocks as the shapes
rise.

## Good and bad variance

The variance splits into a good-environment part $\sigma_p^2p_{t-1}$ and a
bad-environment part $\sigma_n^2n_{t-1}$. A Gaussian GARCH model identifies
only their sum; the split is what moves the skewness.
""")
    code("analyze", """
paths, dates = result.paths, result.paths.index.to_timestamp()
good = result.params["sigma_p"] ** 2 * paths["p"]
bad = result.params["sigma_n"] ** 2 * paths["n"]
fig, ax = plt.subplots(figsize=(9.5, 3.2), layout="constrained")
ax.stackplot(dates, good, bad, colors=["#257de0", "#f47230"], alpha=0.85,
             labels=["Good-environment variance", "Bad-environment variance"])
ax.set_title("Conditional variance and its two components", loc="left", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e7e7e7")
ax.legend(frameon=False, loc="upper left", ncols=2)
plt.show()
""")
    md("analyze", r"""
The two parts are of similar size on average, but they move differently:
""")
    code("analyze", """
parts = pd.DataFrame({"Variance Vₜ": good + bad, "Good part σₚ²pₜ": good,
                      "Bad part σₙ²nₜ": bad, "Bad share σₙ²nₜ / Vₜ": bad / (good + bad)})
pd.DataFrame({"Mean": parts.mean(), "Std. dev.": parts.std(),
              "Correlation with Sₜ": parts.corrwith(paths["skewness"])}).round(3)
""")
    md("analyze", r"""
The bad part varies more: it jumps after negative shocks and decays faster,
since $\rho_n$ is below $\rho_p$. The skewness follows the composition of the
variance, not its level: it is strongly negatively correlated with
the bad share and nearly uncorrelated with the variance itself.

## Is the model adequate?

If the model is correctly specified, the standardized shocks
$z_t=u_t/\sqrt{V_{t-1}}$ have mean zero and variance one, and neither $z_t$
nor $z_t^2$ is serially correlated. Ljung–Box statistics with 12 lags compare
the raw data with the standardized shocks:
""")
    code("analyze", """
def ljung_box(series, lags=12):
    T, k = len(series), np.arange(1, lags + 1)
    rho = np.array([series.autocorr(j) for j in k])
    q = T * (T + 2) * np.sum(rho**2 / (T - k))
    return {"Mean": series.mean(), "Variance": series.var(), "Skewness": series.skew(),
            "Kurtosis": series.kurt() + 3, "Q(12)": q, "p-value": stats.chi2.sf(q, lags)}

z = result.standardized_residuals
squared = (data["y"] - data["y"].mean()) ** 2
z_true = model.fix(truth).standardized_residuals  # the shocks at the true parameters
pd.DataFrame({"yₜ": ljung_box(data["y"]), "(yₜ − ȳ)²": ljung_box(squared),
              "zₜ": ljung_box(z), "zₜ²": ljung_box(z**2),
              "zₜ at the true parameters": ljung_box(z_true)}).T.round(3)
""")
    md("analyze", r"""
The observations are autocorrelated, through the predictor and the AR term,
and their squares strongly so. The squared standardized shocks are not, so
the shape recursions account for the volatility clustering. The standardized
shocks themselves fail the test at the 5% level. The data were generated by
this model, and the shocks at the true parameters, in the last row, give a
similar statistic: the autocorrelation is in this sample's draws, not a sign
of misspecification. Only a simulation can make that distinction; with
observed data, a rejection like this is a reason to try more lags in the
mean. The standardized shocks are also skewed and fat-tailed, by design: the
model assumes the BEGE distribution with the filtered shapes, not normality.

## Using the paths

The conditional moments are inputs for further work: conditional skewness as
a state variable in a predictive regression, bad-environment variance in an
asset-pricing test, or volatility forecasts. The series are in
`result.paths` and also available as `conditional_variance`,
`conditional_volatility`, `conditional_skewness`, `conditional_kurtosis`,
`conditional_p`, `conditional_n`, `fittedvalues`, `resid` and
`standardized_residuals`. `plot_moments`, `plot_shapes`, `plot_volatility`
and `plot_fit` draw single panels, and `plot(columns=..., start=..., end=...)`
selects series and dates.
""")

    # -------------------------------------------------------------- advanced
    md("advanced", r"""
```{raw} html
<div class="bege-eyebrow">User manual · Advanced</div>
```

# Beyond the precanned models

The precanned specifications cover the common cases. Three levels of
customization keep the exact density and the estimation machinery: use the
density inside another model, write a new shape recursion, or change the
model itself.

## The density inside another model

When the BEGE distribution is one block of a larger model, such as a
regime-switching model, a panel, a term-structure model or a Bayesian
sampler, use the density directly. `bege_logpdf` evaluates the log density of
$u=\sigma_p(G_p-p)-\sigma_n(G_n-n)$ at any points, and
`bege_logpdf_with_partials` adds its derivatives with respect to
$(u,p,n,\sigma_p,\sigma_n)$, so any likelihood built from it can have an
analytical gradient. A minimal example fits an iid sample by maximum
likelihood:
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
pd.Series(np.exp(fit.x), index=["p", "n", "σₚ", "σₙ"]).rename("Estimate").to_frame().round(3)
""")
    md("advanced", r"""
The estimates are close to the values that generated the sample, 2, 1, 0.5
and 0.8.

## A new shape recursion

A new process is a subclass of `bg.ShapeProcess` that names its parameters,
with the two scales last. For a recursion of the GJR type, in which each
shape responds linearly to its own lag and to the squared positive and
negative shocks, it is enough to say how the parameters map into the four
rows intercept, persistence, loading on $(u^+)^2$ and loading on $(u^-)^2$,
one column per shape. The package then filters it with compiled code and
imposes persistence below one. This process restricts BadGood BEGE to a
common persistence, so good and bad volatility decay at the same rate:

$$p_t=p_0+\rho\,p_{t-1}+\phi_p\,\frac{u_{t-1}^2}{2\sigma_p^2},\qquad
n_t=n_0+\rho\,n_{t-1}+\phi_n\,\frac{u_{t-1}^2}{2\sigma_n^2}.$$
""")
    code("advanced", """
class CommonPersistenceBEGE(bg.ShapeProcess):
    \"\"\"BadGood BEGE with one persistence parameter for both shapes.\"\"\"

    name = "Common-persistence BEGE"
    parameter_names = ("p0", "n0", "rho", "phi_p", "phi_n", "sigma_p", "sigma_n")
    descriptions = {"rho": "Persistence of both shapes"}

    def coefficients(self, a):
        p0, n0, rho, phi_p, phi_n = a[:5]
        # Rows: intercept, persistence, loading on (u⁺)², loading on (u⁻)²; columns: p, n
        return np.array([[p0, n0], [rho, rho], [phi_p, phi_n], [phi_p, phi_n]])

    def equations(self):  # how the summary writes the process
        return [("Shapes", "pₜ = p₀ + ρ pₜ₋₁ + φₚ uₜ₋₁² / (2σₚ²)",
                 r"p_t = p_0 + \\rho\\,p_{t-1} + \\phi_p\\,u_{t-1}^2/(2\\sigma_p^2)"),
                ("", "nₜ = n₀ + ρ nₜ₋₁ + φₙ uₜ₋₁² / (2σₙ²)",
                 r"n_t = n_0 + \\rho\\,n_{t-1} + \\phi_n\\,u_{t-1}^2/(2\\sigma_n^2)")]
""")
    code("advanced", f"""
common = bg.BEGE(data, {SPEC}, volatility=CommonPersistenceBEGE()).fit(seed={SEED})
print(common.summary())
""")
    md("advanced", r"""
The new process works wherever a precanned one does: random starting values,
every optimizer, standard errors, the summary and the plots. Because it
imposes one restriction on BadGood BEGE, $\rho_p=\rho_n$, an interior
restriction, the likelihood-ratio test has the standard $\chi^2(1)$
distribution:
""")
    code("advanced", """
lr = 2 * (fits["BadGood"].llf - common.llf)
print(f"LR = {lr:.3f}, p-value = {stats.chi2.sf(lr, 1):.3f}")
""")
    md("advanced", r"""
The test does not reject a common persistence; the true values, 0.55 and
0.45, are close.

For any other recursion, define `step(state, u, params)`, one update of the
two shapes after a shock, and `initial(params)`, the first state, instead of
`coefficients`; `constraints` (feasible when positive) and `start_ranges`
(ranges for the random starts) add restrictions and starting regions, and
`equations` writes the process into the summary. Such processes are
filtered in Python and are slower to estimate than compiled GJR-type ones.

## A new model: risk in the mean

Changes beyond the shape process belong in a subclass of `bg.BEGE`. A
classic example is a risk–return trade-off, as in the ARCH-in-mean model of
Engle, Lilien and Robins (1987): the conditional mean rises with the
conditional variance,

$$y_t=c+\rho_1\,y_{t-1}+\phi_1\,x_{t-1}+\lambda\,V_{t-1}+u_t .$$

Declare the new coefficient in `extra_parameters` with its bounds and
override `conditional_inputs`, which maps a parameter vector to the shocks,
the conditional means and the shapes. Because $V_{t-1}$ depends on past
shocks, which depend on past means, the mean and the shapes are computed
together, one period at a time.
""")
    code("advanced", """
class BEGEInMean(bg.BEGE):
    \"\"\"BEGE model whose conditional mean includes lambda times the variance.\"\"\"

    extra_parameters = {"lam": (-np.inf, np.inf)}  # name: (lower, upper)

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
With $\lambda=0$ the model is the Full model of step 3, so its estimates are
a natural start; three random starts are added for safety.
""")
    code("advanced", f"""
in_mean = BEGEInMean(data, {SPEC}, volatility="full")
in_mean_fit = in_mean.fit(start_params=dict(result.params, lam=0.0), n_starts=3, seed={SEED})
print(in_mean_fit.summary())
""")
    md("advanced", r"""
The data were generated without a risk premium, and the estimate of
$\lambda$ is small and not significantly different from zero. The subclass reuses the data handling, the random starts, every
optimizer, the standard errors, the summary, with a table for the additional
parameter, and every plot. Two methods may need attention: `simulate`
follows the precanned recursions, so override it for new dynamics, and
`constraints` can be extended by appending new restrictions, feasible when
positive, to `super().constraints(params)`.
""")
    return out


NAVIGATION = {
    "data": ("../getting-started.html", "Overview", "specify.html", "2. Specification"),
    "specify": ("data.html", "1. Data", "estimate.html", "3. Estimation"),
    "estimate": ("specify.html", "2. Specification", "report.html", "4. Reading the results"),
    "report": ("estimate.html", "3. Estimation", "analyze.html", "5. Conditional distributions"),
    "analyze": ("report.html", "4. Reading the results", "advanced.html",
                "Beyond the precanned models"),
    "advanced": ("analyze.html", "5. Conditional distributions", "../examples/index.html",
                 "Numerical examples"),
}


def footer(page):
    back, back_label, forward, forward_label = NAVIGATION[page]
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
            notebook, timeout=1800, kernel_name=kernel, resources={"metadata": {"path": work}}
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
