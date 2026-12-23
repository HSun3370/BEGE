# 3. Estimate

`fit` estimates every parameter by maximum likelihood:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [13]:</div>
```

```python
result = model.fit(seed=20261222)
```

:::::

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

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [14]:</div>
```

```python
result.starts
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [14]:</div><div class="bege-nb-output"><div>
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
      <th>evaluations</th>
      <th>message</th>
    </tr>
    <tr>
      <th>search</th>
      <th></th>
      <th></th>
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
      <td>-180.950540</td>
      <td>-173.003720</td>
      <td>True</td>
      <td>39</td>
      <td>573</td>
      <td>Optimization terminated successfully</td>
    </tr>
    <tr>
      <th>2</th>
      <td>random 74</td>
      <td>-183.870005</td>
      <td>-172.912537</td>
      <td>True</td>
      <td>60</td>
      <td>881</td>
      <td>Optimization terminated successfully</td>
    </tr>
    <tr>
      <th>3</th>
      <td>random 33</td>
      <td>-185.472308</td>
      <td>-176.451902</td>
      <td>True</td>
      <td>92</td>
      <td>1335</td>
      <td>Optimization terminated successfully</td>
    </tr>
    <tr>
      <th>4</th>
      <td>random 235</td>
      <td>-185.541034</td>
      <td>-171.619629</td>
      <td>True</td>
      <td>78</td>
      <td>1167</td>
      <td>Optimization terminated successfully</td>
    </tr>
    <tr>
      <th>5</th>
      <td>random 15</td>
      <td>-185.731728</td>
      <td>-172.912537</td>
      <td>True</td>
      <td>47</td>
      <td>697</td>
      <td>Optimization terminated successfully</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

A seed makes the draws reproducible. If you omit it, `fit` draws a fresh
seed and records it, so any run can be repeated:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [15]:</div>
```

```python
print(f"converged: {result.converged}, log likelihood: {result.loglikelihood:.3f}, seed: {result.seed}")
```


```{raw} html
<div class="bege-nb-output"><pre>converged: True, log likelihood: -171.620, seed: 20261222
</pre></div>
```

:::::

## Local maxima

Different seeds draw different starting values, and a BEGE likelihood often
has several nearby local maxima. Compare a few seeds:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [16]:</div>
```

```python
{seed: round(model.fit(seed=seed, cov_type=None).loglikelihood, 3) for seed in (1, 2, 3, 4)}
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [16]:</div><div class="bege-nb-output"><pre>{1: -172.734, 2: -171.579, 3: -172.913, 4: -172.913}</pre></div>
```

:::::

The seeds need not agree. Keep the fit with the highest log likelihood.
For a final estimate, raise `n_starts` (for example to 20) or `n_candidates`,
or try several seeds. Each extra search costs about one second here.

## Your own starting values

Pass a complete set of starting values, for example estimates from earlier
work, and `fit` runs one local search from them:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [17]:</div>
```

```python
archived = bg.datasets.archived_parameters("full", "ARX(1,1)")
from_archive = model.fit(start_params=archived)
print(f"{from_archive.loglikelihood:.3f}, converged: {from_archive.converged}")
```


```{raw} html
<div class="bege-nb-output"><pre>-171.579, converged: True
</pre></div>
```

:::::

A dict may also name only some parameters. The others come from
`model.starting_values()`. Add `n_starts` to combine your values with
random starts:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [18]:</div>
```

```python
partial = model.fit(start_params={"c": 0.2, "rho_1": 0.1, "phi_1": 0.8}, n_starts=3, seed=20261222)
partial.starts[["start", "initial loglik", "final loglik", "converged"]]
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [18]:</div><div class="bege-nb-output"><div>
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
    </tr>
    <tr>
      <th>search</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>supplied</td>
      <td>-192.846633</td>
      <td>-183.709226</td>
      <td>True</td>
    </tr>
    <tr>
      <th>2</th>
      <td>random 212</td>
      <td>-180.950540</td>
      <td>-173.003720</td>
      <td>True</td>
    </tr>
    <tr>
      <th>3</th>
      <td>random 74</td>
      <td>-183.870005</td>
      <td>-172.912537</td>
      <td>True</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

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

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [19]:</div>
```

```python
lbfgs = model.fit(method="l-bfgs-b", seed=20261222)
de = model.fit(method="de+slsqp", maxiter=30, seed=20261222)
bg.compare_results({"SLSQP": result, "L-BFGS-B": lbfgs, "DE + SLSQP": de}).round(3)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [19]:</div><div class="bege-nb-output"><div>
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
      <th>N</th>
      <th>Parameters</th>
      <th>Log likelihood</th>
      <th>AIC</th>
      <th>BIC</th>
      <th>HQIC</th>
      <th>Converged</th>
      <th>Seconds</th>
    </tr>
    <tr>
      <th>Model</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>SLSQP</th>
      <td>230</td>
      <td>13</td>
      <td>-171.620</td>
      <td>369.239</td>
      <td>413.934</td>
      <td>387.268</td>
      <td>True</td>
      <td>5.041</td>
    </tr>
    <tr>
      <th>L-BFGS-B</th>
      <td>230</td>
      <td>13</td>
      <td>-172.734</td>
      <td>371.467</td>
      <td>416.162</td>
      <td>389.496</td>
      <td>True</td>
      <td>10.676</td>
    </tr>
    <tr>
      <th>DE + SLSQP</th>
      <td>230</td>
      <td>13</td>
      <td>-172.734</td>
      <td>371.467</td>
      <td>416.162</td>
      <td>389.496</td>
      <td>True</td>
      <td>4.995</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

## Convergence and standard errors

`converged` reports the optimizer's own test at the returned endpoint. It
does not prove that the maximum is global. After a converged search, `fit`
computes robust (sandwich) standard errors from numerical scores and the
Hessian. It declines when a parameter sits at a bound, when an innovation
lies at a density spike, or when the information matrix is not positive
definite, and the summary then states the reason. Pass `cov_type=None` to
skip this step, or `cov_type="observed"` for the inverse information matrix.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [20]:</div>
```

```python
result.diagnostics
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [20]:</div><div class="bege-nb-output"><pre>{&#x27;optimizer_success&#x27;: True,
 &#x27;numerical_rejections&#x27;: 5,
 &#x27;minimum_total_shape&#x27;: 1.6118149504778538,
 &#x27;minimum_scaled_gap&#x27;: 0.009416054707688791,
 &#x27;shape_floor_dates&#x27;: 0,
 &#x27;maximum_shape&#x27;: 10.654429858483315}</pre></div>
```

:::::


```{raw} html
<div class="bege-actions"><a class="md-button" href="specify.html">← 2. Specify the model</a><a class="md-button md-button--primary" href="report.html">Next · 4. Report results →</a></div>
```

The outputs on this page come from the executed [guide notebook](../_static/examples/getting-started.ipynb).
