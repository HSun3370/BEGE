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
      <td>random 187</td>
      <td>-2637.563</td>
      <td>-2625.013</td>
      <td>True</td>
      <td>38</td>
    </tr>
    <tr>
      <th>2</th>
      <td>random 101</td>
      <td>-2637.744</td>
      <td>-2625.013</td>
      <td>True</td>
      <td>32</td>
    </tr>
    <tr>
      <th>3</th>
      <td>random 24</td>
      <td>-2639.440</td>
      <td>-2625.014</td>
      <td>True</td>
      <td>38</td>
    </tr>
    <tr>
      <th>4</th>
      <td>random 21</td>
      <td>-2641.681</td>
      <td>-2625.014</td>
      <td>True</td>
      <td>35</td>
    </tr>
    <tr>
      <th>5</th>
      <td>random 209</td>
      <td>-2642.883</td>
      <td>-2625.013</td>
      <td>True</td>
      <td>42</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

Here every search ends at the same log likelihood. The seed makes the draws
reproducible; without one, `fit` draws a seed and
records it in the summary, so every fit can be repeated.

## Has the maximum been found?

**Compare seeds.** Different seeds draw different candidates. When they reach
the same log likelihood, the maximum is probably global; when they do not,
keep the best fit and raise `n_starts` for the final estimate.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [6]:</div>
```

```python
seeds = {seed: model.fit(seed=seed, cov_type=None).loglikelihood for seed in (1, 2, 3)}
pd.Series(seeds, name="Log likelihood").rename_axis("Seed").to_frame().round(3)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [6]:</div><div class="bege-nb-output"><div>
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
      <th>Log likelihood</th>
    </tr>
    <tr>
      <th>Seed</th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>-2625.013</td>
    </tr>
    <tr>
      <th>2</th>
      <td>-2625.013</td>
    </tr>
    <tr>
      <th>3</th>
      <td>-2625.013</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

Here the three seeds agree.

**Search more for the final estimate.** The default of five searches is a
quick first pass. For the estimate you report, use more searches and check
that several of them end at the same, highest value:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [7]:</div>
```

```python
result = model.fit(seed=20261222, n_starts=10)
reached = (result.starts["final loglik"] > result.llf - 1e-3).sum()
print(f"Log likelihood {result.llf:.3f}, reached by {reached} of {len(result.starts)} searches")
```


```{raw} html
<div class="bege-nb-output"><pre>Log likelihood -2625.013, reached by 10 of 10 searches
</pre></div>
```

:::::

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


```{raw} html
<div class="bege-actions"><a class="md-button" href="specify.html">← 2. Specification</a><a class="md-button md-button--primary" href="report.html">Next · 4. Reading the results →</a></div>
```

The outputs on this page come from the executed [guide notebook](../_static/examples/getting-started.ipynb).
