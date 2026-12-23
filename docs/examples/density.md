# BEGE density: plot, simulate and estimate

This notebook shows how the four BEGE parameters change the probability
density, how to draw random observations, and how to estimate all four
parameters by maximum likelihood. The parameters stay constant throughout
this example; time-varying GARCH shapes are a separate application.

## Interactive PDF explorer

Click a preset, or choose the four parameter values below. The PDF and its
moments update together. All settings describe a mean-zero innovation.

```{raw} html
<section class="bege-explorer" data-density-explorer data-source="../_static/examples/density-explorer.json" aria-label="Interactive BEGE density explorer">
  <div class="bege-explorer-presets" role="group" aria-label="Density presets"></div>
  <div class="bege-explorer-parameters"></div>
  <p class="bege-explorer-description">Loading the available density settings…</p>
  <div class="bege-explorer-options">
    <label><input type="checkbox" data-compare checked disabled> Compare with baseline</label>
    <label><input type="checkbox" data-wide disabled> Wider view (−12 to 12)</label>
    <button type="button" data-reset disabled>Reset</button>
  </div>
  <svg class="bege-explorer-chart" viewBox="0 0 840 400" role="img" aria-labelledby="density-explorer-title density-explorer-description">
    <title id="density-explorer-title">BEGE probability density</title>
    <desc id="density-explorer-description">Select a parameter setting to draw its probability density.</desc>
  </svg>
  <div class="bege-explorer-legend"><span class="bege-legend-selected">Selected PDF</span><span class="bege-legend-baseline">Baseline PDF</span></div>
  <div class="bege-explorer-moments">
    <div><span>Variance</span><strong data-moment="variance">—</strong></div>
    <div><span>Skewness</span><strong data-moment="skewness">—</strong></div>
    <div><span>Kurtosis · normal = 3</span><strong data-moment="kurtosis">—</strong></div>
  </div>
  <p class="bege-explorer-note">The vertical axis rescales with your selection. Curves use the original units and show a finite part of the unbounded support.</p>
  <p class="bege-explorer-status" role="status" aria-live="polite"></p>
  <details class="bege-explorer-code"><summary>Use these parameters in Python</summary><pre><code></code></pre></details>
  <button type="button" data-download disabled>Download selected PDF (CSV)</button>
  <noscript><p>Enable JavaScript to use the buttons, or follow the worked examples and PDF plots below.</p></noscript>
</section>
```

## The four parameters

Let $G_p\sim\Gamma(p,1)$ and $G_n\sim\Gamma(n,1)$ be independent. Define

$$u=\sigma_p(G_p-p)-\sigma_n(G_n-n).$$

The **shape** $p$ governs the positive gamma shock and $n$ governs the
negative gamma shock. The positive scales $\sigma_p$ and $\sigma_n$ set their
sizes. Centering both shocks gives $E(u)=0$ for every parameter combination.
The variance is $p\sigma_p^2+n\sigma_n^2$.

Here **$n$ is a shape parameter**, while **$N$ is the sample size**.
The package's constant-shape model calls $p$ and $n$ `p_bar` and `n_bar`.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [1]:</div>
```

```python
%matplotlib inline
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import bege_current.api as bg

plt.rcParams.update({"figure.dpi": 110, "font.size": 10})
parameters = dict(p=2.0, n=1.5, sigma_p=0.5, sigma_n=0.75)
grid = np.linspace(-9, 9, 1601)
```

:::::

## Plot the PDF at chosen parameter values

`bg.bege_pdf` is a standalone function returning the density in levels.
No model or distribution object is needed. For likelihood calculations, use
`bg.bege_logpdf` instead of taking logarithms of small PDF values. The density
evaluator uses the same numerical routines as model estimation.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [2]:</div>
```

```python
pdf = bg.bege_pdf(grid, **parameters)
fig, ax = plt.subplots(figsize=(9, 3.5))
ax.plot(grid, pdf, color="#17656b")
ax.set(xlabel="Centered innovation u", ylabel="Density",
       title="BEGE: p=2, n=1.5, sigma_p=0.5, sigma_n=0.75")
ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")
plt.show()
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/bege-density-notebook-2-0.png" alt="Plot from executed notebook cell 2: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

### Change one parameter at a time

Each panel changes one parameter and holds the other three at the baseline.
The curves use the same original units; they have not been standardized to
unit variance. Their means remain zero, but their dispersion, asymmetry
and tail thickness change. The plots show a finite range of an unbounded
support.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [3]:</div>
```

```python
variations = {
    "p": [1.1, 2.0, 5.0],
    "n": [1.1, 1.5, 5.0],
    "sigma_p": [0.25, 0.5, 1.0],
    "sigma_n": [0.375, 0.75, 1.25],
}
fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
for ax, (name, values) in zip(axes.ravel(), variations.items()):
    for value in values:
        trial = dict(parameters, **{name: value})
        ax.plot(grid, bg.bege_pdf(grid, **trial), label=f"{name}={value:g}")
    ax.set(title=f"Changing {name}", xlabel="Innovation u", ylabel="Density")
    ax.set_xlim(-6, 6)
    ax.legend(frameon=False)
plt.show()
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/bege-density-notebook-3-0.png" alt="Plot from executed notebook cell 3: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

## Draw random observations

Draw the two independent gamma samples and combine them according to the
model. The standalone `bg.bege_rvs` function performs those steps
and accepts a NumPy random generator through `random_state`. Setting a seed makes the draw
reproducible. There is no burn-in for this iid model.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [4]:</div>
```

```python
N = 10000
rng = np.random.default_rng(20261222)
sample = bg.bege_rvs(**parameters, random_state=rng, size=N)

moments = bg.bege_moments(**parameters)
pd.DataFrame({
    "Theoretical": [0.0, moments["variance"], moments["skewness"], moments["kurtosis"]],
    "Sample": [sample.mean(), sample.var(ddof=1),
               pd.Series(sample).skew(), pd.Series(sample).kurt() + 3],
}, index=["Mean", "Variance", "Skewness", "Kurtosis"]).round(4)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [4]:</div><div class="bege-nb-output"><div>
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
      <th>Theoretical</th>
      <th>Sample</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Mean</th>
      <td>0.0000</td>
      <td>-0.0028</td>
    </tr>
    <tr>
      <th>Variance</th>
      <td>1.3438</td>
      <td>1.3504</td>
    </tr>
    <tr>
      <th>Skewness</th>
      <td>-0.4915</td>
      <td>-0.4704</td>
    </tr>
    <tr>
      <th>Kurtosis</th>
      <td>4.9924</td>
      <td>4.9796</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

The histogram is normalized to integrate to one. Its agreement with the
PDF is a sampling check, not an estimation result.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [5]:</div>
```

```python
fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(sample, bins=75, density=True, alpha=0.35, color="#17656b", label="Simulated sample")
ax.plot(grid, bg.bege_pdf(grid, **parameters), color="#17656b", label="True PDF")
ax.set(xlabel="Innovation u", ylabel="Density", xlim=(-6, 6))
ax.legend(frameon=False)
plt.show()
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/bege-density-notebook-5-0.png" alt="Plot from executed notebook cell 5: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

## Recover the parameters by MLE

For independent observations, maximize

$$\ell_N(\theta)=\sum_{i=1}^N\log f(u_i;\theta),\qquad
\theta=(p,n,\sigma_p,\sigma_n).$$

`ConstantBEGE()` estimates two constant shapes and two scales. `ZeroMean()`
keeps the known mean at zero, so all four density parameters are estimated
jointly without an additional mean coefficient. The true parameter vector
is used to generate the sample and assess errors, not to initialize the fit.

For this demonstration, both shapes are restricted to $[1.05,8]$ and both
scales to $[0.1,1.5]$. These fixed bounds contain the truth in their interior
and keep the experiment away from singular likelihood configurations.
They are part of this experiment, not universal bounds for BEGE estimation.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [6]:</div>
```

```python
model = bg.BEGE(data=sample, volatility="constant", mean="zero")
scale_start = np.clip(sample.std(ddof=1) / 2, 0.101, 1.499)
start = [2.0, 2.0, scale_start, scale_start]
bounds = [(1.05, 8.0), (1.05, 8.0), (0.1, 1.5), (0.1, 1.5)]
result = model.fit(
    starting_values=start,
    bounds=bounds,
    optimizer=bg.MaximumLikelihood("L-BFGS-B", maxiter=400, tolerance=1e-12),
    n_starts=3,
    seed=20261222,
)
result.summary()
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [6]:</div><div class="bege-nb-output"><style>
.bege-summary{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;max-width:100%;overflow-x:auto;line-height:1.45;color:inherit}
.bege-summary h2{font-size:1.15rem;font-weight:650;margin:.2rem 0 .7rem}
.bege-summary h3{font-size:.78rem;font-weight:650;letter-spacing:.06em;text-transform:uppercase;opacity:.75;margin:1.1rem 0 .35rem}
.bege-summary table{border-collapse:collapse;margin:.2rem 0 .4rem;width:100%;font-variant-numeric:tabular-nums}
.bege-summary th,.bege-summary td{padding:.28rem .6rem;text-align:right;border-bottom:1px solid #8a9a9a33;white-space:nowrap}
.bege-summary th:first-child,.bege-summary td:first-child{text-align:left}
.bege-summary td.bege-term{text-align:left;opacity:.8}
.bege-summary thead th{border-bottom:1px solid #8a9a9a99;font-weight:600}
.bege-summary table.bege-stats td{border-bottom:1px solid #8a9a9a22}
.bege-summary table.bege-stats td:nth-child(odd){text-align:left;opacity:.8}
.bege-summary table.bege-stats td:nth-child(3){padding-left:2rem}
.bege-spec{display:grid;grid-template-columns:max-content 1fr;gap:.35rem 1.2rem;align-items:center;margin:.3rem 0 .5rem}
.bege-spec .bege-spec-label{font-size:.82rem;opacity:.75}
.bege-spec .math{overflow-x:auto}
.bege-summary ol{font-size:.85rem;margin:.3rem 0;padding-left:1.4rem}
.bege-summary p.bege-note{font-size:.85rem;opacity:.8;margin:.3rem 0}
</style><section class="bege-summary"><h2>BEGE model results: y</h2><h3>Model specification</h3><div class="bege-spec"><div class="bege-spec-label">Mean</div><div><span class="math notranslate nohighlight">\(\displaystyle y_{t} = u_t\)</span></div><div class="bege-spec-label">Innovation</div><div><span class="math notranslate nohighlight">\(\displaystyle u_t = \sigma_p\,(G_{p,t}-p_t) - \sigma_n\,(G_{n,t}-n_t),\quad G_{p,t}\sim\Gamma(p_t,1),\ G_{n,t}\sim\Gamma(n_t,1)\)</span></div><div class="bege-spec-label">Shapes</div><div><span class="math notranslate nohighlight">\(\displaystyle p_t = \bar{p},\quad n_t = \bar{n}\)</span></div><div class="bege-spec-label">Moments</div><div><span class="math notranslate nohighlight">\(\displaystyle V_t = p_t\sigma_p^2 + n_t\sigma_n^2\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle S_t = \frac{2\,(p_t\sigma_p^3 - n_t\sigma_n^3)}{V_t^{3/2}}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle K_t = 3 + \frac{6\,(p_t\sigma_p^4 + n_t\sigma_n^4)}{V_t^{2}}\)</span></div></div><h3>Volatility model</h3><table><thead><tr><th></th><th>Variable</th><th>coef</th><th>std err</th><th>z</th><th>P&gt;|z|</th><th>[0.025</th><th>0.975]</th></tr></thead><tbody><tr><td>p_bar</td><td class="bege-term">p level</td><td>1.9787</td><td>0.2333</td><td>8.481</td><td>0.000</td><td>1.5214</td><td>2.4360</td></tr><tr><td>n_bar</td><td class="bege-term">n level</td><td>1.6398</td><td>0.1371</td><td>11.963</td><td>0.000</td><td>1.3712</td><td>1.9085</td></tr><tr><td>sigma_p</td><td class="bege-term">positive scale</td><td>0.5001</td><td>0.0291</td><td>17.180</td><td>0.000</td><td>0.4430</td><td>0.5571</td></tr><tr><td>sigma_n</td><td class="bege-term">negative scale</td><td>0.7204</td><td>0.0317</td><td>22.738</td><td>0.000</td><td>0.6583</td><td>0.7825</td></tr></tbody></table><h3>Estimation</h3><table class="bege-stats"><tbody><tr><td>Dep. variable</td><td>y</td><td>Log likelihood</td><td>-15303.994</td></tr><tr><td>Mean model</td><td>Zero</td><td>AIC</td><td>30615.988</td></tr><tr><td>Volatility model</td><td>Constant BEGE</td><td>BIC</td><td>30644.829</td></tr><tr><td>Distribution</td><td>BEGE</td><td>HQIC</td><td>30625.750</td></tr><tr><td>Method</td><td>Maximum likelihood</td><td>Df model</td><td>4</td></tr><tr><td>Optimizer</td><td>L-BFGS-B</td><td>Converged</td><td>Yes</td></tr><tr><td>Sample</td><td>0 – 9999</td><td>Local searches</td><td>3 (best: #1)</td></tr><tr><td>Frequency</td><td>None</td><td>Screened starts</td><td>100</td></tr><tr><td>No. observations</td><td>10000</td><td>Random seed</td><td>20261222</td></tr><tr><td>Covariance</td><td>Robust (sandwich)</td><td>Time</td><td>15.38 s</td></tr></tbody></table><h3>Conditional moments over the sample</h3><table><thead><tr><th></th><th>Mean</th><th>Min</th><th>5%</th><th>25%</th><th>Median</th><th>75%</th><th>95%</th><th>Max</th></tr></thead><tbody><tr><td>Variance</td><td>1.346</td><td>1.346</td><td>1.346</td><td>1.346</td><td>1.346</td><td>1.346</td><td>1.346</td><td>1.346</td></tr><tr><td>Volatility</td><td>1.160</td><td>1.160</td><td>1.160</td><td>1.160</td><td>1.160</td><td>1.160</td><td>1.160</td><td>1.160</td></tr><tr><td>Skewness</td><td>-0.4685</td><td>-0.4685</td><td>-0.4685</td><td>-0.4685</td><td>-0.4685</td><td>-0.4685</td><td>-0.4685</td><td>-0.4685</td></tr><tr><td>Kurtosis</td><td>4.873</td><td>4.873</td><td>4.873</td><td>4.873</td><td>4.873</td><td>4.873</td><td>4.873</td><td>4.873</td></tr><tr><td>p (positive shape)</td><td>1.979</td><td>1.979</td><td>1.979</td><td>1.979</td><td>1.979</td><td>1.979</td><td>1.979</td><td>1.979</td></tr><tr><td>n (negative shape)</td><td>1.640</td><td>1.640</td><td>1.640</td><td>1.640</td><td>1.640</td><td>1.640</td><td>1.640</td><td>1.640</td></tr></tbody></table><h3>Notes</h3><ol><li>Optimizer message: CONVERGENCE: RELATIVE REDUCTION OF F &lt;= FACTR*EPSMCH</li><li>Standard errors use the robust sandwich covariance from numerical scores and Hessian.</li><li>Kurtosis includes 3, the normal value. Moment quantiles describe variation over the sample, not parameter uncertainty.</li></ol></section></div>
```

:::::

Compare every estimated coefficient with its generating value. Numerical
optimizer convergence and statistical recovery are different checks.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [7]:</div>
```

```python
truth = pd.Series([parameters[k] for k in ("p", "n", "sigma_p", "sigma_n")],
                  index=model.parameter_names, name="True")
recovery = pd.concat([truth, result.params.rename("Estimated")], axis=1)
recovery["Error"] = recovery["Estimated"] - recovery["True"]
recovery["Relative error (%)"] = 100 * recovery["Error"] / recovery["True"]
recovery.round(5)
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
      <th>True</th>
      <th>Estimated</th>
      <th>Error</th>
      <th>Relative error (%)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>p_bar</th>
      <td>2.00</td>
      <td>1.97871</td>
      <td>-0.02129</td>
      <td>-1.06467</td>
    </tr>
    <tr>
      <th>n_bar</th>
      <td>1.50</td>
      <td>1.63984</td>
      <td>0.13984</td>
      <td>9.32271</td>
    </tr>
    <tr>
      <th>sigma_p</th>
      <td>0.50</td>
      <td>0.50006</td>
      <td>0.00006</td>
      <td>0.01260</td>
    </tr>
    <tr>
      <th>sigma_n</th>
      <td>0.75</td>
      <td>0.72044</td>
      <td>-0.02956</td>
      <td>-3.94073</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

Overlay the fitted and true PDFs. A close density fit need not imply
that every coefficient is equally precise, so keep the parameter comparison
alongside the figure.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [8]:</div>
```

```python
fitted_pdf = bg.bege_pdf(grid, *result.params.to_numpy())
fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(sample, bins=75, density=True, alpha=0.2, color="#17656b", label="Sample")
ax.plot(grid, bg.bege_pdf(grid, **parameters), color="#17656b", label="True PDF")
ax.plot(grid, fitted_pdf, color="#c77c27", linestyle="--", label="MLE PDF")
ax.set(xlabel="Innovation u", ylabel="Density", xlim=(-6, 6))
ax.legend(frameon=False)
plt.show()
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/bege-density-notebook-8-0.png" alt="Plot from executed notebook cell 8: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

## Increase the sample size

A single simulated sample cannot establish consistency. The companion
large-sample recovery example follows all four coefficients from 250 to
100,000 observations over five independent replications. It reports the
complete paths, RMSE and optimizer status, including unfavorable outcomes.

To explore a different density here, edit `parameters` and rerun the cells.
If the new values are outside the estimation bounds, choose an appropriate
estimation region before fitting.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [9]:</div>
```

```python
from pathlib import Path
output = Path("density-example")
output.mkdir(exist_ok=True)
recovery.to_csv(output / "parameter_recovery.csv")
pd.DataFrame({"u": sample}).to_csv(output / "sample.csv", index=False)
result.parameter_table.to_csv(output / "parameter_table.csv")
print(f"Saved {N:,} observations and all four parameter estimates.")
```


```{raw} html
<div class="bege-nb-output"><pre>Saved 10,000 observations and all four parameter estimates.
</pre></div>
```

:::::

## Continue and download

- [Large-sample parameter recovery](synthetic.md)
- [Executed density notebook](../_static/examples/bege-density.ipynb)
- [Simulated observations and MLE estimates](../_static/examples/density-results.zip)
- [How the density is evaluated](../density.md)
