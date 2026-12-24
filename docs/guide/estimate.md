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

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [5]:</div>
```

```python
result = model.fit(seed=20261222)
result.starts[["start", "initial loglik", "final loglik", "converged", "iterations"]].round(3)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [5]:</div><div class="bege-nb-output"><div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>start</th>
      <th>initial loglik</th>
      <th>final loglik</th>
      <th>converged</th>
      <th>iterations</th>
    </tr>
    <tr>
      <th>search</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>random 212</td>
      <td>-180.951</td>
      <td>-172.913</td>
      <td>True</td>
      <td>41</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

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

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [6]:</div>
```

```python
de = model.fit(method="de+slsqp", seed=20261222, cov_type=None)
print(f"Log likelihood {de.llf:.3f} after {de.elapsed:.0f} s "
      f"and {de.starts.loc[1, 'evaluations']:,} likelihood evaluations")
```


```{raw} html
<div class="bege-nb-output"><pre>Log likelihood -172.734 after 31 s and 8,166 likelihood evaluations
</pre></div>
```

:::::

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

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [7]:</div>
```

```python
first = result  # seed 20261222, kept for comparison
result = model.fit(seed=9)
print(f"Seed 9: log likelihood {result.llf:.3f}; seed 20261222: {first.llf:.3f}")
```


```{raw} html
<div class="bege-nb-output"><pre>Seed 9: log likelihood -171.620; seed 20261222: -172.913
</pre></div>
```

:::::

The rest of this manual uses this fit.

## Has the maximum been found?

**Count the seeds that reach it.** When most seeds reach the same highest
value, the maximum is probably global. When few do, as here, run more seeds
for the estimate you report; a few hundred seeds take minutes on a
workstation.

**Look at the competing maximum.** Comparing the highest maximum with the
one most seeds reach, the first fit above, shows what the likelihood finds
hard to decide:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [8]:</div>
```

```python
endpoints = pd.DataFrame({"Highest maximum": result.params, "Most common maximum": first.params})
endpoints.loc["Log likelihood"] = [result.llf, first.llf]
endpoints.rename(index=result.parameter_symbols).round(3)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [8]:</div><div class="bege-nb-output"><div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Highest maximum</th>
      <th>Most common maximum</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>c</th>
      <td>0.181</td>
      <td>0.115</td>
    </tr>
    <tr>
      <th>ρ₁</th>
      <td>0.108</td>
      <td>0.186</td>
    </tr>
    <tr>
      <th>φ₁</th>
      <td>0.794</td>
      <td>0.785</td>
    </tr>
    <tr>
      <th>p₀</th>
      <td>0.057</td>
      <td>0.845</td>
    </tr>
    <tr>
      <th>n₀</th>
      <td>0.044</td>
      <td>0.033</td>
    </tr>
    <tr>
      <th>ρₚ</th>
      <td>0.955</td>
      <td>0.688</td>
    </tr>
    <tr>
      <th>ρₙ</th>
      <td>0.432</td>
      <td>0.401</td>
    </tr>
    <tr>
      <th>φₚ⁺</th>
      <td>0.001</td>
      <td>0.111</td>
    </tr>
    <tr>
      <th>φₚ⁻</th>
      <td>0.026</td>
      <td>0.023</td>
    </tr>
    <tr>
      <th>φₙ⁺</th>
      <td>1.055</td>
      <td>1.080</td>
    </tr>
    <tr>
      <th>φₙ⁻</th>
      <td>0.051</td>
      <td>0.080</td>
    </tr>
    <tr>
      <th>σₚ</th>
      <td>0.290</td>
      <td>0.220</td>
    </tr>
    <tr>
      <th>σₙ</th>
      <td>0.505</td>
      <td>0.551</td>
    </tr>
    <tr>
      <th>Log likelihood</th>
      <td>-171.620</td>
      <td>-172.913</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [9]:</div>
```

```python
pd.Series({name: result.paths[name].corr(first.paths[name])
           for name in ["variance", "skewness", "kurtosis", "p", "n"]},
          name="Correlation of the two fits' paths").round(3).to_frame().T
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [9]:</div><div class="bege-nb-output"><div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>variance</th>
      <th>skewness</th>
      <th>kurtosis</th>
      <th>p</th>
      <th>n</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Correlation of the two fits' paths</th>
      <td>0.988</td>
      <td>0.954</td>
      <td>0.795</td>
      <td>0.066</td>
      <td>0.986</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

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


```{raw} html
<div class="bege-actions"><a class="md-button" href="specify.html">← 2. Specification</a><a class="md-button md-button--primary" href="report.html">Next · 4. Reading the results →</a></div>
```

The outputs on this page come from the executed [guide notebook](../_static/examples/getting-started.ipynb).
