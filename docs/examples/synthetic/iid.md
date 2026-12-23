# iid BEGE

With constant shapes and a zero mean, BEGE observations are independent
draws from one BEGE density. This page evaluates that density, draws a
sample from known parameters, estimates the four parameters and compares the
estimates with the truth. A simulation study then repeats the estimation on
ten samples of up to 100,000 observations.

The true parameters are $p=2$, $n=1.5$, $\sigma_p=0.5$ and $\sigma_n=0.75$
throughout. $T$ is the number of observations, distinct from the negative
shape $n$. The constant-shape model calls $p$ and $n$ `p_bar` and `n_bar`.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [1]:</div>
```

```python
%matplotlib inline
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import bege_current.api as bg

BLUE, ORANGE, GRAY, MUTED, GRID = "#257de0", "#f47230", "#8f8f8f", "#666666", "#e7e7e7"
DASHED = (0, (6, 4))
plt.rcParams["figure.dpi"] = 110


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID)

truth = dict(p=2.0, n=1.5, sigma_p=0.5, sigma_n=0.75)
grid = np.linspace(-6, 6, 1201)
```

:::::

## Evaluate the density

Let $G_p\sim\Gamma(p,1)$ and $G_n\sim\Gamma(n,1)$ be independent. A BEGE
innovation is

$$u=\sigma_p(G_p-p)-\sigma_n(G_n-n),$$

with mean zero and variance $p\sigma_p^2+n\sigma_n^2$; the
[density page](../../index.md) defines it in full. `bg.bege_pdf` evaluates
the density at any points, `bg.bege_logpdf` its logarithm (use it for
likelihoods), and `bg.bege_moments` the moments. None of them needs a model.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [2]:</div>
```

```python
fig, ax = plt.subplots(figsize=(9.5, 3.2), layout="constrained")
ax.plot(grid, bg.bege_pdf(grid, **truth), color=BLUE, lw=1.6)
ax.axvline(0, color=MUTED, lw=1.1, ls=DASHED, label="Mean = 0")
ax.set(xlabel="Innovation u", ylabel="Density",
       title="BEGE density: p = 2, n = 1.5, σp = 0.5, σn = 0.75")
ax.legend(frameon=False)
tidy(ax)
plt.show()
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../../_static/examples/synthetic-iid-notebook-2-0.png" alt="Plot from executed notebook cell 2: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [3]:</div>
```

```python
moments = bg.bege_moments(**truth)
pd.Series({k: moments[k] for k in ("variance", "volatility", "skewness", "kurtosis")}).round(4)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [3]:</div><div class="bege-nb-output"><pre>variance      1.3438
volatility    1.1592
skewness     -0.4915
kurtosis      4.9924
dtype: float64</pre></div>
```

:::::

### Change one parameter at a time

Each panel changes one parameter and holds the other three at the values
above (the middle curve). The curves are not standardized: their means stay
at zero, while dispersion, asymmetry and tail thickness change.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [4]:</div>
```

```python
variations = {"p": [1.1, 2.0, 5.0], "n": [1.1, 1.5, 5.0],
              "sigma_p": [0.25, 0.5, 1.0], "sigma_n": [0.375, 0.75, 1.25]}
shades = ["#9cc3ef", BLUE, "#0d3f7a"]
fig, axes = plt.subplots(2, 2, figsize=(9.5, 5.6), layout="constrained", sharex=True)
for ax, (name, values) in zip(axes.ravel(), variations.items()):
    for value, color in zip(values, shades):
        ax.plot(grid, bg.bege_pdf(grid, **dict(truth, **{name: value})),
                color=color, lw=1.5, label=f"{name} = {value:g}")
    ax.set(title=f"Changing {name}", ylabel="Density")
    ax.legend(frameon=False)
    tidy(ax)
for ax in axes[1]:
    ax.set_xlabel("Innovation u")
plt.show()
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../../_static/examples/synthetic-iid-notebook-4-0.png" alt="Plot from executed notebook cell 4: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

## How the density is evaluated

Define $x=u+p\sigma_p-n\sigma_n$. This is the difference between the two
nonnegative gamma amounts $\sigma_pG_p$ and $\sigma_nG_n$, and its sign
determines the branch of the analytical density. With $g(v;a,s)$ the gamma
density with shape $a$ and scale $s$, the BEGE density is the convolution

$$f_u(u)=\int_{\max(0,-x)}^\infty g(v+x;p,\sigma_p)\,g(v;n,\sigma_n)\,dv .$$

For example, take $p=2$, $n=1$, $\sigma_p=0.5$, $\sigma_n=0.25$ and
$u=-0.25$, so $x=-0.25+2(0.50)-1(0.25)=0.50$. If the negative gamma amount
is $r$, the positive amount must be $r+0.50$. Multiplying their densities
and integrating gives

$$f_u(-0.25)=\int_0^\infty 16e^{-1}(r+0.50)e^{-6r}\,dr=\frac{16}{9e}.$$

The package returns the same value:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [5]:</div>
```

```python
example = dict(p=2.0, n=1.0, sigma_p=0.5, sigma_n=0.25)
print(f"closed form 16/(9e) = {16 / (9 * np.e):.12f}")
print(f"bg.bege_pdf         = {bg.bege_pdf(-0.25, **example).item():.12f}")
```


```{raw} html
<div class="bege-nb-output"><pre>closed form 16/(9e) = 0.654007895416
bg.bege_pdf         = 0.654007895416
</pre></div>
```

:::::

### Arbitrary shapes

For general shapes the implementation expresses the convolution with
Tricomi's confluent hypergeometric function. It selects a small-argument
series, an expansion or a recurrence, and falls back to a rescaled positive
integral for observations none of them resolves. A `DensityRouteTracker`
counts the route accepted for each observation. The counts are diagnostics;
they do not certify the accuracy of every finite value.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [6]:</div>
```

```python
tracker = bg.DensityRouteTracker()
values = bg.bege_logpdf([-0.25, 0.2], p=2.1, n=1.0, sigma_p=0.50, sigma_n=0.25,
                        route_tracker=tracker)
print("log densities:", values.round(6))
print("routes:", tracker.counts)
```


```{raw} html
<div class="bege-nb-output"><pre>log densities: [-0.459065 -0.824681]
routes: {&#x27;density.branch.positive&#x27;: 2, &#x27;hyperu.temme.miller_wronskian&#x27;: 2}
</pre></div>
```

:::::

### First derivatives

`bg.bege_logpdf_with_partials` also returns the derivatives of the **log
density** with respect to the innovation and the four parameters. A model's
score also needs the derivatives of its mean and shape recursions.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [7]:</div>
```

```python
log_density, partials = bg.bege_logpdf_with_partials([-0.25, 0.2], 2.1, 1.0, 0.50, 0.25)
pd.DataFrame(partials, columns=["u", "p", "n", "sigma_p", "sigma_n"],
             index=["u = -0.25", "u = 0.2"]).round(6)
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
      <th>u</th>
      <th>p</th>
      <th>n</th>
      <th>sigma_p</th>
      <th>sigma_n</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>u = -0.25</th>
      <td>-0.472334</td>
      <td>-0.331961</td>
      <td>-0.030047</td>
      <td>-2.152045</td>
      <td>-0.168244</td>
    </tr>
    <tr>
      <th>u = 0.2</th>
      <td>-1.058887</td>
      <td>-0.155990</td>
      <td>0.017162</td>
      <td>-1.651071</td>
      <td>0.149253</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

At $x=0$ the density is infinite when $p+n\le1$, and the derivatives at
that branch point are undefined. See [numerical behavior](../../numerics.md)
for further limits.

## Simulate a sample

`bg.bege_rvs` draws the two gamma shocks and combines them. A NumPy random
generator makes the draw reproducible; there is no burn-in for an iid model.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [8]:</div>
```

```python
T = 5000
y = bg.bege_rvs(**truth, size=T, random_state=np.random.default_rng(42))
pd.DataFrame({
    "Theoretical": [0.0, moments["variance"], moments["skewness"], moments["kurtosis"]],
    "Sample": [y.mean(), y.var(ddof=1), pd.Series(y).skew(), pd.Series(y).kurt() + 3],
}, index=["Mean", "Variance", "Skewness", "Kurtosis"]).round(4)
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
      <th>Theoretical</th>
      <th>Sample</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Mean</th>
      <td>0.0000</td>
      <td>-0.0167</td>
    </tr>
    <tr>
      <th>Variance</th>
      <td>1.3438</td>
      <td>1.3789</td>
    </tr>
    <tr>
      <th>Skewness</th>
      <td>-0.4915</td>
      <td>-0.6002</td>
    </tr>
    <tr>
      <th>Kurtosis</th>
      <td>4.9924</td>
      <td>4.8866</td>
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
fig, ax = plt.subplots(figsize=(9.5, 3.2), layout="constrained")
ax.hist(y, bins=80, density=True, color=GRAY, alpha=0.45, label=f"{T:,} draws")
ax.plot(grid, bg.bege_pdf(grid, **truth), color=BLUE, lw=1.6, label="True density")
ax.set(xlabel="Innovation u", ylabel="Density", xlim=(-6, 6))
ax.legend(frameon=False)
tidy(ax)
plt.show()
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../../_static/examples/synthetic-iid-notebook-9-0.png" alt="Plot from executed notebook cell 9: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

## Estimate and compare with the truth

`mean="zero"` fixes the known mean at zero and `volatility="constant"` keeps
both shapes constant, so the model has exactly the four density parameters.
`fit` screens random feasible starting values, runs five local searches from
the best of them, keeps the best endpoint and computes robust standard
errors.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [10]:</div>
```

```python
model = bg.BEGE(y, mean="zero", volatility="constant")
result = model.fit(seed=20261222)
result.summary()
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [10]:</div><div class="bege-nb-output"><style>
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
</style><section class="bege-summary"><h2>BEGE model results: y</h2><h3>Model specification</h3><div class="bege-spec"><div class="bege-spec-label">Mean</div><div><span class="math notranslate nohighlight">\(\displaystyle y_{t} = u_t\)</span></div><div class="bege-spec-label">Innovation</div><div><span class="math notranslate nohighlight">\(\displaystyle u_t = \sigma_p\,(G_{p,t}-p_t) - \sigma_n\,(G_{n,t}-n_t),\quad G_{p,t}\sim\Gamma(p_t,1),\ G_{n,t}\sim\Gamma(n_t,1)\)</span></div><div class="bege-spec-label">Shapes</div><div><span class="math notranslate nohighlight">\(\displaystyle p_t = \bar{p},\quad n_t = \bar{n}\)</span></div><div class="bege-spec-label">Moments</div><div><span class="math notranslate nohighlight">\(\displaystyle V_t = p_t\sigma_p^2 + n_t\sigma_n^2\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle S_t = \frac{2\,(p_t\sigma_p^3 - n_t\sigma_n^3)}{V_t^{3/2}}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle K_t = 3 + \frac{6\,(p_t\sigma_p^4 + n_t\sigma_n^4)}{V_t^{2}}\)</span></div></div><h3>Volatility model</h3><table><thead><tr><th></th><th>Variable</th><th>coef</th><th>std err</th><th>z</th><th>P&gt;|z|</th><th>[0.025</th><th>0.975]</th></tr></thead><tbody><tr><td>p_bar</td><td class="bege-term">p level</td><td>2.0178</td><td>0.6603</td><td>3.056</td><td>0.002</td><td>0.7237</td><td>3.3119</td></tr><tr><td>n_bar</td><td class="bege-term">n level</td><td>1.4334</td><td>0.2684</td><td>5.340</td><td>0.000</td><td>0.9073</td><td>1.9596</td></tr><tr><td>sigma_p</td><td class="bege-term">positive scale</td><td>0.4848</td><td>0.0678</td><td>7.151</td><td>0.000</td><td>0.3519</td><td>0.6177</td></tr><tr><td>sigma_n</td><td class="bege-term">negative scale</td><td>0.7913</td><td>0.0681</td><td>11.622</td><td>0.000</td><td>0.6578</td><td>0.9247</td></tr></tbody></table><h3>Estimation</h3><table class="bege-stats"><tbody><tr><td>Dep. variable</td><td>y</td><td>Log likelihood</td><td>-7669.048</td></tr><tr><td>Mean model</td><td>Zero</td><td>AIC</td><td>15346.095</td></tr><tr><td>Volatility model</td><td>Constant BEGE</td><td>BIC</td><td>15372.164</td></tr><tr><td>Distribution</td><td>BEGE</td><td>HQIC</td><td>15355.232</td></tr><tr><td>Method</td><td>Maximum likelihood</td><td>Df model</td><td>4</td></tr><tr><td>Optimizer</td><td>SLSQP</td><td>Converged</td><td>Yes</td></tr><tr><td>Sample</td><td>0 – 4999</td><td>Local searches</td><td>5 (best: #4)</td></tr><tr><td>Frequency</td><td>None</td><td>Screened starts</td><td>100</td></tr><tr><td>No. observations</td><td>5000</td><td>Random seed</td><td>20261222</td></tr><tr><td>Covariance</td><td>Robust (sandwich)</td><td>Time</td><td>82.70 s</td></tr></tbody></table><h3>Conditional moments over the sample</h3><table><thead><tr><th></th><th>Mean</th><th>Min</th><th>5%</th><th>25%</th><th>Median</th><th>75%</th><th>95%</th><th>Max</th></tr></thead><tbody><tr><td>Variance</td><td>1.372</td><td>1.372</td><td>1.372</td><td>1.372</td><td>1.372</td><td>1.372</td><td>1.372</td><td>1.372</td></tr><tr><td>Volatility</td><td>1.171</td><td>1.171</td><td>1.171</td><td>1.171</td><td>1.171</td><td>1.171</td><td>1.171</td><td>1.171</td></tr><tr><td>Skewness</td><td>-0.5978</td><td>-0.5978</td><td>-0.5978</td><td>-0.5978</td><td>-0.5978</td><td>-0.5978</td><td>-0.5978</td><td>-0.5978</td></tr><tr><td>Kurtosis</td><td>5.147</td><td>5.147</td><td>5.147</td><td>5.147</td><td>5.147</td><td>5.147</td><td>5.147</td><td>5.147</td></tr><tr><td>p (positive shape)</td><td>2.018</td><td>2.018</td><td>2.018</td><td>2.018</td><td>2.018</td><td>2.018</td><td>2.018</td><td>2.018</td></tr><tr><td>n (negative shape)</td><td>1.433</td><td>1.433</td><td>1.433</td><td>1.433</td><td>1.433</td><td>1.433</td><td>1.433</td><td>1.433</td></tr></tbody></table><h3>Notes</h3><ol><li>Optimizer message: Optimization terminated successfully</li><li>Standard errors use the robust sandwich covariance from numerical scores and Hessian.</li><li>Kurtosis includes 3, the normal value. Moment quantiles describe variation over the sample, not parameter uncertainty.</li></ol></section></div>
```

:::::

Compare each estimate with its true value. The error divided by its
standard error should look like a standard normal draw.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [11]:</div>
```

```python
true = pd.Series([truth[k] for k in ("p", "n", "sigma_p", "sigma_n")], index=model.parameter_names)
comparison = pd.DataFrame({"True": true, "Estimate": result.params,
                           "Std. error": result.parameter_table["Std. error"]})
comparison["Error"] = comparison["Estimate"] - comparison["True"]
comparison["Error / s.e."] = comparison["Error"] / comparison["Std. error"]
print(f"log likelihood: {result.loglikelihood:.2f} at the estimate, "
      f"{model.fix(true).loglikelihood:.2f} at the truth")
comparison.round(4)
```


```{raw} html
<div class="bege-nb-output"><pre>log likelihood: -7669.05 at the estimate, -7671.29 at the truth
</pre></div>
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [11]:</div><div class="bege-nb-output"><div>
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
      <th>Estimate</th>
      <th>Std. error</th>
      <th>Error</th>
      <th>Error / s.e.</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>p_bar</th>
      <td>2.00</td>
      <td>2.0178</td>
      <td>0.6603</td>
      <td>0.0178</td>
      <td>0.0270</td>
    </tr>
    <tr>
      <th>n_bar</th>
      <td>1.50</td>
      <td>1.4334</td>
      <td>0.2684</td>
      <td>-0.0666</td>
      <td>-0.2480</td>
    </tr>
    <tr>
      <th>sigma_p</th>
      <td>0.50</td>
      <td>0.4848</td>
      <td>0.0678</td>
      <td>-0.0152</td>
      <td>-0.2241</td>
    </tr>
    <tr>
      <th>sigma_n</th>
      <td>0.75</td>
      <td>0.7913</td>
      <td>0.0681</td>
      <td>0.0413</td>
      <td>0.6060</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [12]:</div>
```

```python
fig, ax = plt.subplots(figsize=(9.5, 3.2), layout="constrained")
ax.hist(y, bins=80, density=True, color=GRAY, alpha=0.3, label="Sample")
ax.plot(grid, bg.bege_pdf(grid, **truth), color=MUTED, lw=1.3, ls=DASHED, label="True density")
ax.plot(grid, bg.bege_pdf(grid, *result.params), color=BLUE, lw=1.6, label="Estimated density")
ax.set(xlabel="Innovation u", ylabel="Density", xlim=(-6, 6))
ax.legend(frameon=False)
tidy(ax)
plt.show()
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../../_static/examples/synthetic-iid-notebook-12-0.png" alt="Plot from executed notebook cell 12: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

## Recovery as T grows

One sample says little about how close the estimates get on average. The
saved simulation study repeats the estimation on **ten replications**. Each
replication draws one long sample with its own seed and estimates the model
on its first T observations for every T in 250, 1,000, 5,000, 20,000 and 100,000, so within a
replication the samples are nested. Every fit is the default `fit` shown
above, with five local searches from screened random starts and robust
standard errors. The true values are never used as starting values.

The study is `examples/recovery_study.py`; this command reruns it, one
replication per core, and resumes if interrupted:

```bash
python examples/recovery_study.py iid --jobs 10
```

The cell below reads the saved results, which are included in the download
bundle at the end of the page.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [13]:</div>
```

```python
folder = Path("recovery_iid")
if not folder.exists():  # running from examples/notebooks in the repository
    folder = Path("../results/recovery_iid")
settings = json.loads((folder / "run.json").read_text())
estimates = pd.read_csv(folder / "estimates.csv")
runs = pd.read_csv(folder / "runs.csv")
summary = pd.read_csv(folder / "summary.csv")
names = list(settings["truth"])
sizes = sorted(summary.nobs.unique().tolist())
print(f"{len(runs.replication.unique())} replications, T = {sizes}, base seed {settings['seed']}")
```


```{raw} html
<div class="bege-nb-output"><pre>10 replications, T = [250, 1000, 5000, 20000, 100000], base seed 20261222
</pre></div>
```

:::::

### Did every search find the maximum?

The maximized log likelihood can never be below the log likelihood at the
true parameters, which are one feasible point. A fit that ends below it
stopped at a lower local maximum, so the study records both and would rerun
such a replication with ten local searches (`--n-starts 10`). Here every
fit ended above the truth, so none was rerun; the `starts` column shows the
number of local searches used.

The `standard_errors` column counts fits with robust standard errors. The
package declines to compute them when an estimate sits on a bound of the
search region, which is common in small samples, or when an observation
lies within $10^{-5}$ conditional volatilities of the density's branch
point $x=0$, where finite differences are unreliable. The chance of the
latter grows with T.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [14]:</div>
```

```python
check = runs.assign(at_least_truth=runs.loglik >= runs.loglik_at_truth)
check.groupby("nobs").agg(
    replications=("replication", "size"),
    converged=("converged", "sum"),
    standard_errors=("standard_errors", "sum"),
    at_least_truth=("at_least_truth", "sum"),
    starts=("n_starts", lambda s: " or ".join(str(v) for v in sorted(set(s)))),
    mean_seconds=("seconds", "mean"),
).rename_axis("T").round(1)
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
      <th>replications</th>
      <th>converged</th>
      <th>standard_errors</th>
      <th>at_least_truth</th>
      <th>starts</th>
      <th>mean_seconds</th>
    </tr>
    <tr>
      <th>T</th>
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
      <th>250</th>
      <td>10</td>
      <td>10</td>
      <td>8</td>
      <td>10</td>
      <td>5</td>
      <td>4.8</td>
    </tr>
    <tr>
      <th>1000</th>
      <td>10</td>
      <td>10</td>
      <td>10</td>
      <td>10</td>
      <td>5</td>
      <td>16.3</td>
    </tr>
    <tr>
      <th>5000</th>
      <td>10</td>
      <td>10</td>
      <td>9</td>
      <td>10</td>
      <td>5</td>
      <td>95.0</td>
    </tr>
    <tr>
      <th>20000</th>
      <td>10</td>
      <td>10</td>
      <td>8</td>
      <td>10</td>
      <td>5</td>
      <td>362.5</td>
    </tr>
    <tr>
      <th>100000</th>
      <td>10</td>
      <td>10</td>
      <td>6</td>
      <td>10</td>
      <td>5</td>
      <td>1408.7</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

### Estimates against T

Thin gray lines follow each replication as its sample grows, the blue line
is the median across replications, and the dashed line is the true value.
The horizontal axis is logarithmic.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [15]:</div>
```

```python
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator


def size_axis(ax):
    """Logarithmic T axis with a tick at every sample size."""
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{t // 1000}k" if t >= 1000 else str(t) for t in sizes])
    ax.xaxis.set_minor_locator(NullLocator())


nrows = -(-len(names) // 2)
fig, axes = plt.subplots(nrows, 2, figsize=(9.5, 2.3 * nrows + 0.4),
                         layout="constrained", sharex=True)
for ax, name in zip(axes.ravel(), names):
    block = estimates[estimates.parameter == name]
    for _, path in block.groupby("replication"):
        ax.plot(path.nobs, path.estimate, color=GRAY, lw=0.8, alpha=0.6)
    median = block.groupby("nobs").estimate.median()
    ax.plot(median.index, median, color=BLUE, lw=1.6, marker="o", ms=3.5, label="Median estimate")
    ax.axhline(settings["truth"][name], color=MUTED, lw=1.1, ls=DASHED, label="True value")
    ax.set(title=name)
    size_axis(ax)
    tidy(ax)
for ax in axes[-1]:
    ax.set_xlabel("Observations T")
for ax in axes.ravel()[len(names):]:
    ax.axis("off")
handles, labels = axes.ravel()[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
plt.show()
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../../_static/examples/synthetic-iid-notebook-15-0.png" alt="Plot from executed notebook cell 15: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

### Bias and RMSE

Bias is the mean error across the ten replications and RMSE the root mean
squared error. If the estimator is consistent at the usual rate, RMSE falls
roughly like $T^{-1/2}$: by half each time T quadruples. The dashed
reference lines have that slope and pass through the RMSE at the largest T.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [16]:</div>
```

```python
summary.pivot(index="parameter", columns="nobs", values="bias").loc[names].rename_axis(
    columns="T").round(4)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [16]:</div><div class="bege-nb-output"><div>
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
      <th>T</th>
      <th>250</th>
      <th>1000</th>
      <th>5000</th>
      <th>20000</th>
      <th>100000</th>
    </tr>
    <tr>
      <th>parameter</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>p_bar</th>
      <td>1.4855</td>
      <td>0.5416</td>
      <td>0.2593</td>
      <td>0.0647</td>
      <td>0.0035</td>
    </tr>
    <tr>
      <th>n_bar</th>
      <td>0.9005</td>
      <td>0.1790</td>
      <td>-0.1160</td>
      <td>-0.0218</td>
      <td>-0.0103</td>
    </tr>
    <tr>
      <th>sigma_p</th>
      <td>1.0575</td>
      <td>0.0003</td>
      <td>-0.0181</td>
      <td>-0.0064</td>
      <td>-0.0010</td>
    </tr>
    <tr>
      <th>sigma_n</th>
      <td>-0.0218</td>
      <td>-0.0079</td>
      <td>0.0270</td>
      <td>0.0045</td>
      <td>0.0025</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [17]:</div>
```

```python
fig, axes = plt.subplots(nrows, 2, figsize=(9.5, 2.3 * nrows + 0.4),
                         layout="constrained", sharex=True)
for ax, name in zip(axes.ravel(), names):
    block = summary[summary.parameter == name].sort_values("nobs")
    reference = block.rmse.iloc[-1] * np.sqrt(block.nobs.iloc[-1] / block.nobs)
    ax.plot(block.nobs, block.rmse, color=BLUE, lw=1.6, marker="o", ms=3.5, label="RMSE")
    ax.plot(block.nobs, reference, color=MUTED, lw=1.1, ls=DASHED, label="Slope −1/2")
    ax.set(yscale="log", title=name)
    size_axis(ax)
    ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    tidy(ax)
for ax in axes[-1]:
    ax.set_xlabel("Observations T")
for ax in axes.ravel()[len(names):]:
    ax.axis("off")
handles, labels = axes.ravel()[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
plt.show()
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../../_static/examples/synthetic-iid-notebook-17-0.png" alt="Plot from executed notebook cell 17: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

The table gives the RMSE at each T and the slope of log RMSE on log T,
fitted over all sample sizes and over the larger half of them; $-0.5$ is
the $T^{-1/2}$ rate.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [18]:</div>
```

```python
rmse = summary.pivot(index="parameter", columns="nobs", values="rmse").loc[names]


def slope(ts):
    return pd.Series({name: np.polyfit(np.log(ts), np.log(rmse.loc[name, ts]), 1)[0]
                      for name in names})


upper = sizes[len(sizes) // 2:]
rmse["slope, all T"] = slope(sizes)
rmse[f"slope, T ≥ {upper[0]:,}"] = slope(upper)
rmse.rename_axis(columns="T").round(4)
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
      <th>T</th>
      <th>250</th>
      <th>1000</th>
      <th>5000</th>
      <th>20000</th>
      <th>100000</th>
      <th>slope, all T</th>
      <th>slope, T ≥ 5,000</th>
    </tr>
    <tr>
      <th>parameter</th>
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
      <th>p_bar</th>
      <td>3.6878</td>
      <td>1.5874</td>
      <td>0.6139</td>
      <td>0.2508</td>
      <td>0.1064</td>
      <td>-0.5963</td>
      <td>-0.5835</td>
    </tr>
    <tr>
      <th>n_bar</th>
      <td>2.7944</td>
      <td>0.7722</td>
      <td>0.1786</td>
      <td>0.1023</td>
      <td>0.0459</td>
      <td>-0.6830</td>
      <td>-0.4545</td>
    </tr>
    <tr>
      <th>sigma_p</th>
      <td>3.3291</td>
      <td>0.1278</td>
      <td>0.0658</td>
      <td>0.0266</td>
      <td>0.0126</td>
      <td>-0.8431</td>
      <td>-0.5481</td>
    </tr>
    <tr>
      <th>sigma_n</th>
      <td>0.1968</td>
      <td>0.1478</td>
      <td>0.0444</td>
      <td>0.0246</td>
      <td>0.0106</td>
      <td>-0.5113</td>
      <td>-0.4799</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

### Coverage of the 95% intervals

Each fit reports robust standard errors. The interval estimate ± 1.96
standard errors should contain the true value in about 95% of replications.
Each entry is the share of intervals that do, among the fits that report
standard errors. With at most ten intervals per entry, its sampling error is
about ±0.07 around 0.95; the last row pools all parameters.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [19]:</div>
```

```python
coverage = summary.pivot(index="parameter", columns="nobs", values="coverage_95").loc[names]
coverage.loc["all parameters"] = estimates.covered.astype(float).groupby(estimates.nobs).mean()
coverage.rename_axis(columns="T").round(2)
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
      <th>T</th>
      <th>250</th>
      <th>1000</th>
      <th>5000</th>
      <th>20000</th>
      <th>100000</th>
    </tr>
    <tr>
      <th>parameter</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>p_bar</th>
      <td>0.75</td>
      <td>0.80</td>
      <td>0.89</td>
      <td>1.00</td>
      <td>0.67</td>
    </tr>
    <tr>
      <th>n_bar</th>
      <td>0.62</td>
      <td>0.70</td>
      <td>0.89</td>
      <td>0.88</td>
      <td>0.83</td>
    </tr>
    <tr>
      <th>sigma_p</th>
      <td>1.00</td>
      <td>0.90</td>
      <td>0.89</td>
      <td>0.75</td>
      <td>0.83</td>
    </tr>
    <tr>
      <th>sigma_n</th>
      <td>0.88</td>
      <td>0.70</td>
      <td>1.00</td>
      <td>1.00</td>
      <td>0.83</td>
    </tr>
    <tr>
      <th>all parameters</th>
      <td>0.81</td>
      <td>0.78</td>
      <td>0.92</td>
      <td>0.91</td>
      <td>0.79</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

Coverage depends on standard errors that match the actual spread of the
estimates. The ratio of the mean standard error to the RMSE should approach
one as T grows:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [20]:</div>
```

```python
ratio = summary.assign(ratio=summary.mean_std_error / summary.rmse).pivot(
    index="parameter", columns="nobs", values="ratio").loc[names]
ratio.rename_axis(columns="T").round(2)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [20]:</div><div class="bege-nb-output"><div>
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
      <th>T</th>
      <th>250</th>
      <th>1000</th>
      <th>5000</th>
      <th>20000</th>
      <th>100000</th>
    </tr>
    <tr>
      <th>parameter</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>p_bar</th>
      <td>0.81</td>
      <td>0.72</td>
      <td>1.06</td>
      <td>0.81</td>
      <td>0.81</td>
    </tr>
    <tr>
      <th>n_bar</th>
      <td>0.27</td>
      <td>0.59</td>
      <td>1.32</td>
      <td>0.92</td>
      <td>0.95</td>
    </tr>
    <tr>
      <th>sigma_p</th>
      <td>0.06</td>
      <td>0.78</td>
      <td>0.87</td>
      <td>0.81</td>
      <td>0.79</td>
    </tr>
    <tr>
      <th>sigma_n</th>
      <td>1.15</td>
      <td>0.71</td>
      <td>1.38</td>
      <td>1.02</td>
      <td>1.05</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

## What the study shows

Every fit converged and ended above the log likelihood at the truth. Bias
and RMSE fall steadily as T grows. At T = 250 a few fits end far from the
truth, some on a bound of the search region, which inflates the
small-sample RMSE and steepens the slopes fitted over all T. From
T = 5,000 on, the RMSE of every parameter falls at close to the
$T^{-1/2}$ rate.

Coverage is less clear-cut. Pooled over the four parameters it is 0.92 at
T = 5,000 and 0.91 at T = 20,000, but 0.79 at T = 100,000. There only six of
the ten fits report standard errors, because the other four have an
observation within $10^{-5}$ conditional volatilities of the branch point,
and the standard errors of $p$ and $\sigma_p$ average about 80% of their
RMSE. With ten replications the RMSE itself is uncertain by roughly ±20%,
so the study cannot separate a small understatement of the standard errors
from sampling noise; more replications would settle it.

## Downloads

- [Executed notebook](../../_static/examples/synthetic-iid.ipynb)
- [Notebook with the saved study results](../../_static/examples/synthetic-iid-bundle.zip): unzip and open the notebook
- {download}`Simulation study script <../../../examples/recovery_study.py>`

```{raw} html
<div class="bege-actions"><a class="md-button" href="index.html">← 1. Synthetic data</a><a class="md-button md-button--primary" href="gjr-garch.html">Next · Full BEGE-GJR →</a></div>
```
