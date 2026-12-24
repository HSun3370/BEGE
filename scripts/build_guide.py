"""Build, execute and render the Getting started guide.

One notebook holds the whole guide, so later steps reuse the data, model
and result of earlier ones. Each cell carries the page it belongs to, and
the renderer writes one documentation page per step:

    python scripts/build_guide.py            # execute and render
    python scripts/build_guide.py --render   # render the saved notebook

The guide uses the quarterly US CPI inflation data bundled with the package.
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
    ("data", "1. Data"),
    ("specify", "2. Specification"),
    ("estimate", "3. Estimation"),
    ("report", "4. Reading the results"),
    ("analyze", "5. Conditional distributions"),
    ("advanced", "Beyond the precanned models"),
]
SEED = 20261222
SPEC = 'endog="Inflation", exog="SPF", lags=1, start="1969Q2"'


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

These pages use quarterly US CPI inflation from 1969Q2 to 2026Q3, 230
quarters, with the inflation forecast of the Survey of Professional
Forecasters (SPF); both ship with the package. Inflation is the percentage
change of the seasonally adjusted CPI between the last months of two
quarters, in percentage points (pp) per quarter, not annualized. The SPF
column is the median forecast of the GDP price index made in the survey of
the previous quarter for the current one, so it is known before the quarter
begins. The data are the 2026-10-20 vintage.

Inflation is a good example because its risks are asymmetric and change
over time. The large surprises of the 1970s and of 2021–22 were upward, the
largest of all, in 2008Q4, was downward, and calm decades separate them. A
GARCH model sees only that volatility rose; a BEGE model asks whether the
upside or the downside tail thickened. The [inflation example](../examples/inflation.md)
goes further, with other mean specifications and the archived estimates.

## Read the data

`bg.datasets.load_quarterly_inflation()` returns the bundled data. For your
own data, `bg.load_timeseries` reads a CSV, Excel or Parquet file, or takes a
DataFrame you already have: it builds a time index from the date column,
sorts the rows and rejects duplicate dates. Monthly, quarterly and annual
data receive a `PeriodIndex`, so `1969Q2` names a quarter rather than a day;
`freq` takes the pandas aliases `"M"`, `"Q"`, `"Y"`, `"W"`, `"D"` and `"B"`.
NumPy arrays work as well, with `dates` and `freq` passed to the model.
""")
    code("data", """
%matplotlib inline
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import bege_current.api as bg

plt.rcParams.update(bg.journal_rc())  # the style of the package's figures, for ours too
plt.rcParams["figure.dpi"] = 110
data = bg.datasets.load_quarterly_inflation(presample=True)
data[["Inflation", "SPF"]].head(4).round(3)
""")
    md("data", r"""
## Presample observations and the estimation sample

Lagged terms need earlier observations. The model builds the lagged columns
itself and starts the estimation sample once every lag exists. With
`presample=True` the loader adds the two quarters before 1969Q2, rebuilt
from the lag columns of the bundled file, so that a model with up to two lags
of inflation can still be estimated from 1969Q2. The SPF forecast for 1968Q4
is not in the data, which is why that cell is missing: the presample rows
only supply lags, and `start="1969Q2"` in [step 2](specify.md) fixes the
first date of the estimation sample. `end` sets an earlier last date. Fit
every model you intend to compare on the same sample, because log likelihoods
computed on different observations are not comparable; [step 4](report.md)
checks this for you.

## A first look

Three features of the raw data motivate a BEGE model: skewness, kurtosis
above the normal value of 3, and serial correlation in squared deviations
from the mean, which signals volatility clustering. A GARCH model with
normal shocks captures the third; a BEGE model lets all three vary together,
through the two shapes. The forecast error, inflation minus the SPF
forecast, previews the shocks the model will describe:
""")
    code("data", """
sample = data.loc["1969Q2":]
bg.describe({"Inflation": sample["Inflation"], "SPF forecast": sample["SPF"],
             "Inflation − SPF": sample["Inflation"] - sample["SPF"]}).round(3)
""")
    md("data", r"""
Inflation averaged 0.98 pp per quarter, about 4% a year. It is positively
skewed, with a kurtosis of 7.2, and its squares are autocorrelated. The SPF
forecast is much smoother and very persistent. The forecast error is the more
telling series: negatively skewed, because of one quarter, 2008Q4, when
inflation fell to −3.4 pp, and with a kurtosis of 10.7. Its squares show
little first-order autocorrelation, also because of that quarter, but the
figure below shows long volatile and calm periods, and
[step 5](analyze.md#is-the-model-adequate) finds strong clustering in squared
inflation over twelve lags. The SPF forecasts the GDP price index, which has
on average risen more slowly than the CPI, so the error has a positive mean;
the intercept of the mean model absorbs it.
""")
    code("data", """
fig = bg.plot_series(sample[["Inflation", "SPF"]], units="pp per quarter",
                     labels={"Inflation": "CPI inflation", "SPF": "SPF forecast"},
                     shade=bg.datasets.nber_recessions())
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

In the example, the SPF forecast for quarter $t$ comes from the survey taken
during quarter $t-1$ and is stored on the row of quarter $t$. It is therefore
known at $t-1$ and enters without a lag, next to one lag of inflation:

$$\pi_t=c+\rho_1\,\pi_{t-1}+\phi_1\,\mathrm{SPF}_t+u_t .$$

The shock $u_t$ is the part of inflation that neither last quarter's
inflation nor the professional forecasters predicted.

## The volatility process

Each specification answers a question about how risk responds to news.

- **Constant BEGE**: is the distribution of shocks skewed and fat-tailed but
  constant over time? It is the benchmark against which every form of time
  variation is tested.
- **BadGood BEGE**: do good and bad volatility have their own level,
  persistence and response to the size of the news? A large positive and a
  large negative shock raise each shape by the same amount.
- **InflationDeflation BEGE**: does news of each sign thicken only its own
  tail? Positive shocks raise $p$, negative shocks raise $n$. The name comes
  from inflation: inflationary surprises raise upside risk and deflationary
  surprises downside risk.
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

## Reading the two shapes for inflation

The good-environment component $\sigma_p(G_p-p)$ has a long right tail and
the bad-environment component $-\sigma_n(G_n-n)$ a long left tail. For stock
returns the right tail is good news and the left tail bad news, which is
where the names come from, and the package keeps them in its output. For
inflation, read $p$ as **upside risk**, the chance of a large inflationary
surprise, and $n$ as **downside risk**, the chance of a large disinflationary
one. Whether an upside surprise is good or bad news depends on who holds the
risk; the model only measures it.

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
$\pi_t$, which [Volatility dynamics](../models.md#dates-in-the-package-output)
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
maximum. The remedy is the one used for GARCH and mixture models: search from
many starting points and keep the highest maximum.

## One seed, one optimization

A call to `fit` runs one optimization. From `seed` it draws `n_candidates`
random parameter vectors, by default the larger of 100 and 20 times the
number of parameters, ranks them by log likelihood and starts one local
search from the best. The draws do not use values chosen for a particular
data set:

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
restrictions. `result.starts` records the search:
""")
    code("estimate", f"""
result = model.fit(seed={SEED})
result.starts[["start", "initial loglik", "final loglik", "converged", "iterations"]].round(3)
""")
    md("estimate", r"""
The best of the draws, number 212, starts at a log likelihood of −180.951,
and the search climbs to −172.913 in 41 iterations. The same seed repeats the same draws and the same search; without
one, `fit` draws a seed and records it in `result.seed` and in the summary,
so every fit can be repeated.

## A global optimizer in one run

Differential evolution (Storn and Price, 1997) is a global alternative to the
local search. It evolves a population of parameter vectors, here 10 per
parameter: each generation proposes new vectors by adding the scaled
difference of two members to a third, mixes them with the current members,
and keeps a proposal when it raises the likelihood. Infeasible proposals are
rejected. The first population includes the best random draw, and the search
covers the range of the random draws, widened by half on each side, where
the parameter space is unbounded. `method="de+slsqp"` runs 100 generations
and refines the best member with a local search. It is still one
optimization from one seed:
""")
    code("estimate", f"""
de = model.fit(method="de+slsqp", seed={SEED}, cov_type=None)
print(f"Log likelihood {{de.llf:.3f}} after {{de.elapsed:.0f}} s "
      f"and {{de.starts.loc[1, 'evaluations']:,}} likelihood evaluations")
""")
    md("estimate", r"""
Differential evolution ends at −172.734, higher than the local search from
the same seed but short of the highest maximum, which the seeds below find.
With a fixed number of generations a global optimizer offers no guarantee
either: one run of differential evolution is one more optimization, and its
result is compared across seeds like that of a local search. It took 31
seconds, about three times as long as an average local search here.

## Many seeds: you decide how to run them

Every call to `fit` is independent and single-threaded, so a search over
seeds parallelizes without any coordination, and how to run it is left to
you. On one core, a loop is enough; `cov_type=None` skips the standard
errors while searching:

```python
llf = pd.Series({seed: model.fit(seed=seed, cov_type=None).llf for seed in range(1, 21)})
```

On several cores, map the seeds over a pool of processes. Save this as a
script and set the number of workers to the cores you have:

```python
from concurrent.futures import ProcessPoolExecutor

import bege_current.api as bg

data = bg.datasets.load_quarterly_inflation(presample=True)
model = bg.BEGE(data, endog="Inflation", exog="SPF", lags=1, start="1969Q2",
                volatility="full")


def loglik(seed):
    return model.fit(seed=seed, cov_type=None).llf


if __name__ == "__main__":
    seeds = range(1, 201)
    with ProcessPoolExecutor(max_workers=8) as pool:
        llf = dict(zip(seeds, pool.map(loglik, seeds)))
    best = max(llf, key=llf.get)
    print(best, llf[best])
```

Set `OMP_NUM_THREADS=1` before starting, so that the processes do not
compete for threads. A script, rather than a notebook cell, is needed on
macOS and Windows, where worker processes import the function they run;
`joblib` is an alternative. On a cluster, submit one job per seed, or an
array job, and collect the log likelihoods: each job is one `fit` call, and
results can be pickled.

On the machine that built this page, the loop over seeds 1 to 20 took 214
seconds on one core. One seed, seed 9, reached the highest value, −171.62.
Three stopped at −172.73, the value differential evolution found, and 13 at
−172.91, the value of the single search above. A study that ran one seed
would most likely have reported a local maximum.

## Keep the best

Refit the best seed, now with standard errors. The same seed repeats the
same search, so this is the estimate the loop found:
""")
    code("estimate", f"""
first = result  # seed {SEED}, kept for comparison
result = model.fit(seed=9)
print(f"Seed 9: log likelihood {{result.llf:.3f}}; seed {SEED}: {{first.llf:.3f}}")
""")
    md("estimate", r"""
The rest of this manual uses this fit.

## Has the maximum been found?

**Count the seeds that reach it.** When most seeds reach the same highest
value, the maximum is probably global. When few do, as here, run more seeds
for the estimate you report; a few hundred seeds take minutes on a
workstation.

**Look at the competing maximum.** Comparing the highest maximum with the
one most seeds reach, the first fit above, shows what the likelihood finds
hard to decide:
""")
    code("estimate", """
endpoints = pd.DataFrame({"Highest maximum": result.params, "Most common maximum": first.params})
endpoints.loc["Log likelihood"] = [result.llf, first.llf]
endpoints.rename(index=result.parameter_symbols).round(3)
""")
    code("estimate", """
pd.Series({name: result.paths[name].corr(first.paths[name])
           for name in ["variance", "skewness", "kurtosis", "p", "n"]},
          name="Correlation of the two fits' paths").round(3).to_frame().T
""")
    md("estimate", r"""
The two maxima agree on the mean, on the downside shape $n$ and on the
scales, and their variance, skewness and downside-shape paths are almost
perfectly correlated. They disagree about the upside shape $p$. At the
highest maximum it is very persistent ($\rho_p=0.95$) and barely responds to
news; at the most common one it has a larger intercept, less persistence and
responds to upside surprises ($\phi_p^+=0.11$). The two $p$ paths are
uncorrelated, yet the log likelihoods differ by only 1.3. The data identify
the variance and the downside risk of inflation well and the dynamics of
upside risk poorly, the flat direction described above. Conclusions about
the variance and the skewness are therefore robust to which maximum is
found; conclusions about the upside shape need care.

**Warm-start from a nested model.** Every restricted specification is a point
in the parameter space of the Full model, so the Full maximum is at least as
high as the maximum of any restriction. A Full fit with a lower log
likelihood than a restricted fit has stopped at a local maximum: restart it
from the restricted estimates with `start_params`, which also accepts a dict
that names only some parameters. A warm start guarantees the restricted
value, not the global maximum, so treat it as one more starting point.

**Several searches in one call.** `n_starts=k` runs local searches from the
`k` best draws of one seed, one after another, and returns the best
endpoint. It is a convenience for serial work; separate seeds search in the
same way and can run in parallel.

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
`"powell"` and `"nelder-mead"` reject infeasible points; `"de"` and
`"de+slsqp"` run differential evolution without and with the final local
search. Gradients are numerical. `maxiter=` and `options=` set the
optimizer's settings, for example `options={"popsize": 20}` for a larger
differential-evolution population.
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

The loadings are easiest to read through their effect on next quarter's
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
Upside surprises drive the distribution. An inflation surprise one standard
deviation above the forecast raises the downside shape $n$ from 0.44 to 1.28
and the variance by about 80%; three standard deviations raise the variance
eightfold. The next shock also becomes more negatively skewed: after a large
inflationary surprise, the larger risk is a disinflationary surprise, as when
energy-price spikes reverse. Downside surprises of the same size raise both
shapes moderately and the variance by half. A Gaussian GJR model would report
only that volatility responds more to positive inflation surprises; the BEGE
model shows that the response runs through the downside tail.

The estimates divide the work between the two shapes. The upside shape is
persistent ($\rho_p=0.95$) and responds little to news, so upside risk moves
slowly. The downside shape jumps after inflationary surprises
($\phi_n^+=1.06$) and decays quickly ($\rho_n=0.43$), so the bursts of
volatility last a few quarters. Two loadings, $\phi_p^+$ and $\phi_n^-$, are
close to zero and insignificant, which matters for the tests below. In the
mean, the SPF forecast enters with a coefficient of 0.79 and lagged inflation
with 0.11.
""")

    md("report", r"""
## Choosing among specifications

Each alternative is estimated by one call to `fit` with the seed of step 3.
`compare_results` lists the log likelihood and the information criteria of several fits after checking that
they use the same observations. The three
GJR restrictions are nested in the Full model, so a likelihood-ratio
statistic $\mathrm{LR}=2(\mathcal L_{\text{Full}}-\mathcal L_{\text{restricted}})$
also compares them, with as many degrees of freedom as restrictions;
`result.compare_lr_test(restricted)` returns the statistic, its $\chi^2$
$p$-value and the degrees of freedom:
""")
    code("report", f"""
names = {{"Full BEGE-GJR": "full", "BadGood": "badgood", "InflationDeflation": "inflationdeflation",
         "Constant": "constant", "BEGE-EGARCH": "egarch"}}
fits = {{"Full BEGE-GJR": result}}
for label, name in list(names.items())[1:]:
    fits[label] = bg.BEGE(data, {SPEC}, volatility=name).fit(seed={SEED})

table = bg.compare_results(fits)[["Parameters", "Log likelihood", "AIC", "BIC"]].rename_axis(None)
for name in ["BadGood", "InflationDeflation", "Constant"]:  # nested in the Full model
    table.loc[name, ["LR", "p-value", "df"]] = result.compare_lr_test(fits[name])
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

The tests reject every restriction. BadGood is rejected ($p=0.001$): the
shapes respond differently to inflationary and disinflationary surprises.
InflationDeflation is rejected as well ($p=0.010$, a conservative value). It
lets upside surprises raise only upside risk, while the Full estimates have
them raise downside risk, the loading $\phi_n^+$ that InflationDeflation sets
to zero. The two readings imply opposite skewness after an inflationary
surprise, and the likelihood prefers the Full one. The Constant model is
rejected decisively.

The information criteria are less decisive. AIC narrowly prefers
BEGE-EGARCH, whose log likelihood is 0.2 above the Full model's with the same
number of parameters. BIC, which charges $\ln 230\approx5.4$ per parameter
instead of 2, narrowly prefers InflationDeflation, with the Full and EGARCH
models within 1.7 points of it. With 230 quarters, tests and criteria can
disagree like this. Report the main results under the Full model and check
that they hold under the runner-up specifications.

Each alternative here is a single fit. For InflationDeflation and
BEGE-EGARCH this seed does at least as well as any of seeds 1 to 20; for
BadGood and the Constant model it stops at a local maximum, 2.2 and 1.5
below the best values found (−176.565 and −191.397). The tests reject with
either value, but the statistics are smaller at the higher maxima (9.9 for
BadGood). For results you report, search every model over several seeds,
as in step 3.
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

its skewness, which is negative when downside risk dominates, and its
kurtosis, which is high when either shape is small. `result.paths` holds the
conditional mean, the two shapes and the conditional moments at every date,
with the residuals and the standardized residuals. `plot()` draws them in the
style of a journal figure; `shade` marks periods such as NBER recessions,
which `bg.datasets.nber_recessions()` returns:
""")
    code("analyze", 'fig = result.plot(units="pp", shade=bg.datasets.nber_recessions())')
    md("analyze", r"""
Each row of `result.paths` describes the distribution of that quarter's
inflation, formed with information up to the previous quarter. The variance
rises in short bursts, in the mid-1970s, around 1980, in 2005, in 2008 and in
2021–22, each after inflation came in above the forecast. The skewness
alternates. In calm periods the persistent upside shape dominates, and the
distribution is right-skewed: the larger risk is an upside surprise. After an
inflationary surprise the downside shape jumps, the variance rises and the
skewness turns negative for a few quarters. Kurtosis is highest in calm
periods and falls toward 3.5 after large surprises, when the downside shape
is large and its gamma component close to normal. After the disinflationary
surprise of 2008Q4 the upside shape rose and took a decade to decay. Shaded
bands are NBER recessions; some bursts of inflation volatility came with
recessions, others, as in 2005 and 2021–22, did not.

## Upside and downside variance

The variance splits into an upside part $\sigma_p^2p_{t-1}$ and a downside
part $\sigma_n^2n_{t-1}$, the columns `positive_variance` and
`negative_variance` of `result.paths`. A Gaussian GARCH model identifies only
their sum; the split is what moves the skewness.
""")
    code("analyze", """
paths, dates = result.paths, result.paths.index.to_timestamp()
upside, downside = paths["positive_variance"], paths["negative_variance"]
fig, ax = plt.subplots(figsize=(6.5, 2.4), layout="constrained")
ax.stackplot(dates, upside, downside, colors=["#257de0", "#f47230"], alpha=0.85, lw=0,
             labels=[r"Upside part $\\sigma_p^2 p_t$", r"Downside part $\\sigma_n^2 n_t$"])
ax.set(ylabel="(pp)²", title="Conditional variance of inflation and its two parts")
ax.legend(loc="upper left", ncols=2)
plt.show()
""")
    code("analyze", """
parts = pd.DataFrame({"Variance Vₜ": paths["variance"], "Upside part σₚ²pₜ": upside,
                      "Downside part σₙ²nₜ": downside,
                      "Downside share σₙ²nₜ / Vₜ": downside / paths["variance"]})
pd.DataFrame({"Mean": parts.mean(), "Std. dev.": parts.std(),
              "Correlation with Sₜ": parts.corrwith(paths["skewness"])}).round(3)
""")
    md("analyze", r"""
The upside part is almost constant, 0.16 on average with a standard deviation
of 0.05. The downside part is larger on average and carries nearly all the
variation. The skewness follows the composition of the variance: its
correlation with the downside share is −0.95, much stronger than with the
variance itself (−0.57). In this model, inflation uncertainty is a slowly
moving upside risk with bursts of downside risk on top.

## Is the model adequate?

If the model is correctly specified, the standardized shocks
$z_t=u_t/\sqrt{V_{t-1}}$ have mean zero and variance one, and neither $z_t$
nor $z_t^2$ is serially correlated. Ljung–Box statistics with 12 lags compare
the raw data with the standardized shocks:
""")
    code("analyze", """
inflation, z = sample["Inflation"], result.standardized_residuals
series = {"πₜ": inflation, "(πₜ − π̄)²": (inflation - inflation.mean()) ** 2,
          "zₜ": z, "zₜ²": z**2}
moments = bg.describe(series)[["Mean", "Std. dev.", "Skewness", "Kurtosis"]]
pd.concat([moments, bg.ljung_box(series, lags=12)], axis=1).round(3)
""")
    md("analyze", r"""
Inflation and its squares are strongly autocorrelated. The standardized
shocks pass both tests at conventional levels: lagged inflation and the SPF
forecast remove the serial correlation of the level, and the shape recursions
account for the volatility clustering. The standardized shocks have mean
close to zero and standard deviation close to one. Their skewness and kurtosis are not
evidence against the model, which assumes a BEGE distribution with
conditional kurtosis between 3.5 and 7.7, not normality; most of the excess
kurtosis comes from 2008Q4, a shock of about six conditional standard
deviations (Panel F above). If the shocks had failed the first test, more
lags in the mean would be the next step. `result.test_serial_correlation(lags=12)`
returns the two tests on the standardized shocks directly.

## Using the paths

The conditional moments are inputs for further work: conditional skewness as
a measure of the balance of inflation risks, downside variance in an
asset-pricing test, or volatility forecasts. `result.paths` is an ordinary
DataFrame, one row per date, so any figure or regression starts from it. The
precanned plots return Matplotlib figures that can be changed or saved, and
`bg.journal_rc()`, used at the top of this notebook, gives your own figures
the same style. One example plots the skewness against the downside share of
the variance, the relation behind the correlation of −0.95 above:
""")
    code("analyze", """
share = paths["negative_variance"] / paths["variance"]
fig, ax = plt.subplots(figsize=(3.6, 2.7), layout="constrained")
ax.scatter(share, paths["skewness"], s=7, color="#257de0", linewidths=0)
ax.axhline(0, color="#8f8f8f", lw=0.6, ls="--")
ax.set(xlabel=r"Downside share $\\sigma_n^2 n_t / V_t$", ylabel=r"Skewness $S_t$")
plt.show()
""")
    md("analyze", r"""
The series are also available one at a time as `conditional_variance`,
`conditional_volatility`, `conditional_skewness`, `conditional_kurtosis`,
`conditional_p`, `conditional_n`, `fittedvalues`, `resid` and
`standardized_residuals`. `plot_moments`, `plot_shapes`, `plot_volatility`
(the volatility against the absolute shocks) and `plot_fit` draw single
panels; `plot(columns=..., start=..., end=...)`
selects series and dates, `panel_labels=False` drops the panel letters, and
`fig.savefig("figure.pdf")` writes a vector file for a paper.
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
lr, p_value, df = fits["BadGood"].compare_lr_test(common)
print(f"LR = {lr:.3f}, df = {df}, p-value = {p_value:.3f}")
""")
    md("advanced", r"""
With these two single fits the test does not reject a common persistence
($p=0.131$). Both are local maxima, however. At the highest values that 20
seeds found for each model, −176.565 for BadGood and −179.060 for the
common persistence, the statistic is 4.99 and the test rejects at the 5%
level ($p=0.025$): there BadGood makes the upside shape very persistent
($\rho_p=0.965$) and the downside shape much less so ($\rho_n=0.255$), like
the Full model. A likelihood-ratio test is only as reliable as the two
maxima it compares.

For any other recursion, define `step(state, u, params)`, one update of the
two shapes after a shock, and `initial(params)`, the first state, instead of
`coefficients`; `constraints` (feasible when positive) and `start_ranges`
(ranges for the random starts) add restrictions and starting regions, and
`equations` writes the process into the summary. Such processes are
filtered in Python and are slower to estimate than compiled GJR-type ones.

## A new model: risk in the mean

Changes beyond the shape process belong in a subclass of `bg.BEGE`. A
classic question for inflation is whether uncertainty raises inflation
itself, as in the theory of Cukierman and Meltzer (1986), in which a central
bank with discretion inflates more when the public is less certain about its
aims. The in-mean model of Engle, Lilien and Robins (1987) tests this by
letting the conditional mean depend on the conditional variance,

$$\pi_t=c+\rho_1\,\pi_{t-1}+\phi_1\,\mathrm{SPF}_t+\lambda\,V_{t-1}+u_t .$$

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
a natural start: the search begins at the Full maximum and can only climb
from there.
""")
    code("advanced", f"""
in_mean = BEGEInMean(data, {SPEC}, volatility="full")
in_mean_fit = in_mean.fit(start_params=dict(result.params, lam=0.0))
print(in_mean_fit.summary())
""")
    md("advanced", r"""
The estimate of $\lambda$ is positive: a quarter with a conditional variance
one (pp)² higher would have expected inflation 0.24 pp higher. The loading
$\phi_p^+$, which the Full model estimates near zero, is now on the
boundary, so the summary withholds the standard errors and says why
(note 2). A likelihood-ratio test does not need them, and
$\lambda=0$ is an interior restriction, so $\chi^2(1)$ is a reasonable
reference distribution:
""")
    code("advanced", """
lr, p_value, df = in_mean_fit.compare_lr_test(result)
print(f"LR = {lr:.3f}, df = {df}, p-value = {p_value:.3f}")
""")
    md("advanced", r"""
The test does not reject $\lambda=0$: in these data, uncertainty does not
raise expected inflation beyond what lagged inflation and the SPF forecast
already predict. The forecasters may already account for it.

The subclass reuses the data handling, the random starts, every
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
