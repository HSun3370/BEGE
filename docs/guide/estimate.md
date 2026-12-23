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
      <td>random 212</td>
      <td>-180.951</td>
      <td>-172.913</td>
      <td>True</td>
      <td>41</td>
    </tr>
    <tr>
      <th>2</th>
      <td>random 74</td>
      <td>-183.870</td>
      <td>-172.913</td>
      <td>True</td>
      <td>66</td>
    </tr>
    <tr>
      <th>3</th>
      <td>random 33</td>
      <td>-185.472</td>
      <td>-171.620</td>
      <td>True</td>
      <td>74</td>
    </tr>
    <tr>
      <th>4</th>
      <td>random 235</td>
      <td>-185.541</td>
      <td>-172.913</td>
      <td>True</td>
      <td>37</td>
    </tr>
    <tr>
      <th>5</th>
      <td>random 15</td>
      <td>-185.732</td>
      <td>-172.913</td>
      <td>True</td>
      <td>38</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

Only one of the five searches reaches the highest value, −171.62; the other
four stop at −172.91. The seed makes the draws reproducible; without one,
`fit` draws a seed and records it in the summary, so every fit can be
repeated.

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
      <td>-171.620</td>
    </tr>
    <tr>
      <th>2</th>
      <td>-171.620</td>
    </tr>
    <tr>
      <th>3</th>
      <td>-172.913</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

Seeds 1 and 2 reach the same maximum as the first fit from independent
draws; seed 3 stops at the lower one. One seed in three would have reported
the wrong estimate.

**Look at the competing maximum.** Comparing the two endpoints shows what the
likelihood finds hard to decide:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [7]:</div>
```

```python
local = model.fit(seed=3)
endpoints = pd.DataFrame({"Highest maximum": result.params, "Seed 3": local.params})
endpoints.loc["Log likelihood"] = [result.llf, local.llf]
endpoints.rename(index=result.parameter_symbols).round(3)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [7]:</div><div class="bege-nb-output"><div>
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
      <th>Seed 3</th>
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
<div class="bege-nb-prompt">In [8]:</div>
```

```python
pd.Series({name: result.paths[name].corr(local.paths[name])
           for name in ["variance", "skewness", "kurtosis", "p", "n"]},
          name="Correlation of the two fits' paths").round(3).to_frame().T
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
news; at the other it has a larger intercept, less persistence and responds
to upside surprises ($\phi_p^+=0.11$). The two $p$ paths are uncorrelated,
yet the log likelihoods differ by only 1.3. The data identify the variance
and the downside risk of inflation well and the dynamics of upside risk
poorly, the flat direction described above. Conclusions about the variance
and the skewness are therefore robust to which maximum is found; conclusions
about the upside shape need care.

**Search more for the final estimate.** The default of five searches is a
quick first pass. For the estimate you report, use more searches and check
which of them end at the highest value:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [9]:</div>
```

```python
result = model.fit(seed=20261222, n_starts=10)
reached = (result.starts["final loglik"] > result.llf - 1e-3).sum()
print(f"Log likelihood {result.llf:.3f}, reached by {reached} of {len(result.starts)} searches")
```


```{raw} html
<div class="bege-nb-output"><pre>Log likelihood -171.620, reached by 1 of 10 searches
</pre></div>
```

:::::

Ten searches find the same maximum, again from a single search, so the value
rests on seeds 1 and 2 reaching it from independent draws. The rest of this manual uses this fit.

**Warm-start from a nested model.** Every restricted specification is a point
in the parameter space of the Full model, so the Full maximum is at least as
high as the maximum of any restriction. A Full fit with a lower log
likelihood than a restricted fit has stopped at a local maximum: restart it
from the restricted estimates with `start_params`, which also accepts a dict
that names only some parameters. A warm start guarantees the restricted
value, not the global maximum, so treat it as one more starting point.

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
