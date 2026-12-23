# Full BEGE-GJR

In the Full BEGE-GJR model, both shapes respond separately to positive and
negative surprises, so the variance, skewness and kurtosis of the next
surprise all move over time. This page simulates one long path from known
parameters, estimates the model on it and compares the estimates and the
filtered paths with the truth. A simulation study then follows all eleven
estimates as the sample grows from 500 to 32,000 observations.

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

truth = {"c": 0.10, "p0": 0.45, "n0": 0.30, "rho_p": 0.70, "rho_n": 0.60,
         "phi_p_plus": 0.10, "phi_p_minus": 0.20, "phi_n_plus": 0.20, "phi_n_minus": 0.10,
         "sigma_p": 0.45, "sigma_n": 0.30}
template = bg.BEGE(np.zeros(4), volatility="full")
print(template)
```


```{raw} html
<div class="bege-nb-output"><pre>Mean         yₜ = c + uₜ
Innovation   uₜ = σₚ(Gₚ,ₜ − pₜ) − σₙ(Gₙ,ₜ − nₜ),   Gₚ,ₜ ~ Γ(pₜ, 1),  Gₙ,ₜ ~ Γ(nₜ, 1)
Shapes       pₜ = p₀ + ρₚ pₜ₋₁ + [φₚ⁺ (uₜ₋₁⁺)² + φₚ⁻ (uₜ₋₁⁻)²] / (2σₚ²)
             nₜ = n₀ + ρₙ nₜ₋₁ + [φₙ⁺ (uₜ₋₁⁺)² + φₙ⁻ (uₜ₋₁⁻)²] / (2σₙ²)
             uₜ⁺ = max(uₜ, 0),  uₜ⁻ = min(uₜ, 0)
Moments      Vₜ = pₜσₚ² + nₜσₙ²
             Sₜ = 2(pₜσₚ³ − nₜσₙ³) / Vₜ^(3/2)
             Kₜ = 3 + 6(pₜσₚ⁴ + nₜσₙ⁴) / Vₜ²
Sample: 0 – 3 (4 observations, none)
Parameters: c, p0, n0, rho_p, rho_n, phi_p_plus, phi_p_minus, phi_n_plus, phi_n_minus, sigma_p, sigma_n
</pre></div>
```

:::::

The mean is a constant $c$. The negative surprise loads more on $p_t$
($\phi_p^-=0.2$ against $\phi_p^+=0.1$), the positive surprise more on
$n_t$, and the positive shape is the more persistent ($\rho_p=0.7$ against
$\rho_n=0.6$). These are the study's true values; `template` only supplies
the specification, so its placeholder data are never used.

## Simulate one long path

`simulate` draws fresh gamma shocks each period and updates the shapes with
the simulated surprises. The first `burn` draws are discarded, so the path
starts from the model's stationary behavior. `simulation.data` holds the
observations and `simulation.paths` the true mean, shapes and conditional
moments.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [2]:</div>
```

```python
T = 10_000
simulation = template.simulate(truth, nobs=T, burn=1000, seed=42)
y = simulation.data
simulation.paths[["observed", "p", "n", "variance", "skewness", "kurtosis"]].describe().round(3)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [2]:</div><div class="bege-nb-output"><div>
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
      <th>observed</th>
      <th>p</th>
      <th>n</th>
      <th>variance</th>
      <th>skewness</th>
      <th>kurtosis</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>10000.000</td>
      <td>10000.000</td>
      <td>10000.000</td>
      <td>10000.000</td>
      <td>10000.000</td>
      <td>10000.000</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>0.092</td>
      <td>2.275</td>
      <td>2.164</td>
      <td>0.655</td>
      <td>0.654</td>
      <td>4.788</td>
    </tr>
    <tr>
      <th>std</th>
      <td>0.808</td>
      <td>0.785</td>
      <td>1.837</td>
      <td>0.310</td>
      <td>0.209</td>
      <td>0.545</td>
    </tr>
    <tr>
      <th>min</th>
      <td>-3.640</td>
      <td>1.552</td>
      <td>0.794</td>
      <td>0.386</td>
      <td>-0.012</td>
      <td>3.147</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>-0.394</td>
      <td>1.817</td>
      <td>1.175</td>
      <td>0.478</td>
      <td>0.521</td>
      <td>4.413</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>0.013</td>
      <td>2.047</td>
      <td>1.591</td>
      <td>0.563</td>
      <td>0.691</td>
      <td>4.849</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>0.520</td>
      <td>2.444</td>
      <td>2.409</td>
      <td>0.716</td>
      <td>0.821</td>
      <td>5.224</td>
    </tr>
    <tr>
      <th>max</th>
      <td>5.689</td>
      <td>13.206</td>
      <td>37.371</td>
      <td>5.435</td>
      <td>1.001</td>
      <td>5.821</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

Evaluating the model at the true parameters with `fix` filters the shapes
from the simulated data. After the first few observations, where the filter
starts from its long-run level rather than the simulated state, it
reproduces the true paths exactly. So the fixed result can use the package's
plots:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [3]:</div>
```

```python
model = bg.BEGE(y, volatility="full")
at_truth = model.fix(truth)
gap = (at_truth.paths[["p", "n"]] - simulation.paths[["p", "n"]].to_numpy()).abs()
print(f"largest gap in the shapes after observation 50: {gap.iloc[50:].to_numpy().max():.1e}")
at_truth.plot(["mean", "shapes", "volatility_fit", "skewness"], ncols=1, end=999,
              title="Simulated path at the true parameters: first 1,000 observations");
```


```{raw} html
<div class="bege-nb-output"><pre>largest gap in the shapes after observation 50: 2.3e-08
</pre></div>
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../../_static/examples/synthetic-gjr-notebook-3-1.png" alt="Plot from executed notebook cell 3: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

## Estimate and compare with the truth

The model is estimated exactly as on real data: screened random starts,
five local searches and robust standard errors. The true values play no
role in the search.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [4]:</div>
```

```python
result = model.fit(seed=20261222)
result.summary()
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [4]:</div><div class="bege-nb-output"><style>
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
</style><section class="bege-summary"><h2>BEGE model results: observed</h2><h3>Model specification</h3><div class="bege-spec"><div class="bege-spec-label">Mean</div><div><span class="math notranslate nohighlight">\(\displaystyle \mathrm{observed}_{t} = c + u_t\)</span></div><div class="bege-spec-label">Innovation</div><div><span class="math notranslate nohighlight">\(\displaystyle u_t = \sigma_p\,(G_{p,t}-p_t) - \sigma_n\,(G_{n,t}-n_t),\quad G_{p,t}\sim\Gamma(p_t,1),\ G_{n,t}\sim\Gamma(n_t,1)\)</span></div><div class="bege-spec-label">Shapes</div><div><span class="math notranslate nohighlight">\(\displaystyle p_t = p_0 + \rho_p\,p_{t-1} + \frac{\phi_p^{+}(u_{t-1}^{+})^2 + \phi_p^{-}(u_{t-1}^{-})^2}{2\sigma_p^2}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle n_t = n_0 + \rho_n\,n_{t-1} + \frac{\phi_n^{+}(u_{t-1}^{+})^2 + \phi_n^{-}(u_{t-1}^{-})^2}{2\sigma_n^2}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle u_t^{+}=\max(u_t,0),\quad u_t^{-}=\min(u_t,0)\)</span></div><div class="bege-spec-label">Moments</div><div><span class="math notranslate nohighlight">\(\displaystyle V_t = p_t\sigma_p^2 + n_t\sigma_n^2\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle S_t = \frac{2\,(p_t\sigma_p^3 - n_t\sigma_n^3)}{V_t^{3/2}}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle K_t = 3 + \frac{6\,(p_t\sigma_p^4 + n_t\sigma_n^4)}{V_t^{2}}\)</span></div></div><h3>Mean model</h3><table><thead><tr><th></th><th>Variable</th><th>coef</th><th>std err</th><th>z</th><th>P&gt;|z|</th><th>[0.025</th><th>0.975]</th></tr></thead><tbody><tr><td>c</td><td class="bege-term">Intercept</td><td>0.0935</td><td>0.0076</td><td>12.346</td><td>0.000</td><td>0.0787</td><td>0.1084</td></tr></tbody></table><h3>Volatility model</h3><table><thead><tr><th></th><th>Variable</th><th>coef</th><th>std err</th><th>z</th><th>P&gt;|z|</th><th>[0.025</th><th>0.975]</th></tr></thead><tbody><tr><td>p0</td><td class="bege-term">p intercept</td><td>0.4530</td><td>0.1052</td><td>4.306</td><td>0.000</td><td>0.2468</td><td>0.6593</td></tr><tr><td>n0</td><td class="bege-term">n intercept</td><td>0.4650</td><td>0.0962</td><td>4.832</td><td>0.000</td><td>0.2764</td><td>0.6536</td></tr><tr><td>rho_p</td><td class="bege-term">p persistence</td><td>0.6880</td><td>0.0599</td><td>11.477</td><td>0.000</td><td>0.5705</td><td>0.8055</td></tr><tr><td>rho_n</td><td class="bege-term">n persistence</td><td>0.5650</td><td>0.0461</td><td>12.266</td><td>0.000</td><td>0.4747</td><td>0.6553</td></tr><tr><td>phi_p_plus</td><td class="bege-term">p loading, u &gt; 0</td><td>0.0496</td><td>0.0275</td><td>1.807</td><td>0.071</td><td>-0.0042</td><td>0.1035</td></tr><tr><td>phi_p_minus</td><td class="bege-term">p loading, u ≤ 0</td><td>0.1939</td><td>0.0513</td><td>3.782</td><td>0.000</td><td>0.0934</td><td>0.2944</td></tr><tr><td>phi_n_plus</td><td class="bege-term">n loading, u &gt; 0</td><td>0.2591</td><td>0.0331</td><td>7.838</td><td>0.000</td><td>0.1943</td><td>0.3239</td></tr><tr><td>phi_n_minus</td><td class="bege-term">n loading, u ≤ 0</td><td>0.1472</td><td>0.0394</td><td>3.733</td><td>0.000</td><td>0.0699</td><td>0.2245</td></tr><tr><td>sigma_p</td><td class="bege-term">positive scale</td><td>0.4643</td><td>0.0197</td><td>23.603</td><td>0.000</td><td>0.4257</td><td>0.5028</td></tr><tr><td>sigma_n</td><td class="bege-term">negative scale</td><td>0.2518</td><td>0.0205</td><td>12.313</td><td>0.000</td><td>0.2117</td><td>0.2919</td></tr></tbody></table><h3>Estimation</h3><table class="bege-stats"><tbody><tr><td>Dep. variable</td><td>observed</td><td>Log likelihood</td><td>-11316.032</td></tr><tr><td>Mean model</td><td>Constant</td><td>AIC</td><td>22654.064</td></tr><tr><td>Volatility model</td><td>Full BEGE</td><td>BIC</td><td>22733.378</td></tr><tr><td>Distribution</td><td>BEGE</td><td>HQIC</td><td>22680.912</td></tr><tr><td>Method</td><td>Maximum likelihood</td><td>Df model</td><td>11</td></tr><tr><td>Optimizer</td><td>SLSQP</td><td>Converged</td><td>Yes</td></tr><tr><td>Sample</td><td>0 – 9999</td><td>Local searches</td><td>5 (best: #1)</td></tr><tr><td>Frequency</td><td>None</td><td>Screened starts</td><td>220</td></tr><tr><td>No. observations</td><td>10000</td><td>Random seed</td><td>20261222</td></tr><tr><td>Covariance</td><td>Robust (sandwich)</td><td>Time</td><td>388.45 s</td></tr></tbody></table><h3>Conditional moments over the sample</h3><table><thead><tr><th></th><th>Mean</th><th>Min</th><th>5%</th><th>25%</th><th>Median</th><th>75%</th><th>95%</th><th>Max</th></tr></thead><tbody><tr><td>Variance</td><td>0.656</td><td>0.391</td><td>0.424</td><td>0.481</td><td>0.562</td><td>0.713</td><td>1.199</td><td>5.543</td></tr><tr><td>Volatility</td><td>0.795</td><td>0.625</td><td>0.651</td><td>0.693</td><td>0.750</td><td>0.844</td><td>1.095</td><td>2.354</td></tr><tr><td>Skewness</td><td>0.652</td><td>-0.085</td><td>0.176</td><td>0.493</td><td>0.695</td><td>0.849</td><td>0.979</td><td>1.061</td></tr><tr><td>Kurtosis</td><td>4.766</td><td>3.105</td><td>3.701</td><td>4.352</td><td>4.830</td><td>5.238</td><td>5.607</td><td>5.875</td></tr><tr><td>p (positive shape)</td><td>1.998</td><td>1.478</td><td>1.553</td><td>1.666</td><td>1.825</td><td>2.110</td><td>2.989</td><td>11.501</td></tr><tr><td>n (negative shape)</td><td>3.560</td><td>1.138</td><td>1.358</td><td>1.797</td><td>2.529</td><td>3.996</td><td>9.187</td><td>68.084</td></tr></tbody></table><h3>Notes</h3><ol><li>Optimizer message: Optimization terminated successfully</li><li>Standard errors use the robust sandwich covariance from numerical scores and Hessian.</li><li>Kurtosis includes 3, the normal value. Moment quantiles describe variation over the sample, not parameter uncertainty.</li></ol></section></div>
```

:::::

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [5]:</div>
```

```python
true = pd.Series(truth)[list(model.parameter_names)]
comparison = pd.DataFrame({"True": true, "Estimate": result.params,
                           "Std. error": result.parameter_table["Std. error"]})
comparison["Error"] = comparison["Estimate"] - comparison["True"]
comparison["Error / s.e."] = comparison["Error"] / comparison["Std. error"]
print(f"log likelihood: {result.loglikelihood:.2f} at the estimate, "
      f"{at_truth.loglikelihood:.2f} at the truth")
comparison.round(4)
```


```{raw} html
<div class="bege-nb-output"><pre>log likelihood: -11316.03 at the estimate, -11322.88 at the truth
</pre></div>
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
      <th>True</th>
      <th>Estimate</th>
      <th>Std. error</th>
      <th>Error</th>
      <th>Error / s.e.</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>c</th>
      <td>0.10</td>
      <td>0.0935</td>
      <td>0.0076</td>
      <td>-0.0065</td>
      <td>-0.8518</td>
    </tr>
    <tr>
      <th>p0</th>
      <td>0.45</td>
      <td>0.4530</td>
      <td>0.1052</td>
      <td>0.0030</td>
      <td>0.0289</td>
    </tr>
    <tr>
      <th>n0</th>
      <td>0.30</td>
      <td>0.4650</td>
      <td>0.0962</td>
      <td>0.1650</td>
      <td>1.7148</td>
    </tr>
    <tr>
      <th>rho_p</th>
      <td>0.70</td>
      <td>0.6880</td>
      <td>0.0599</td>
      <td>-0.0120</td>
      <td>-0.2006</td>
    </tr>
    <tr>
      <th>rho_n</th>
      <td>0.60</td>
      <td>0.5650</td>
      <td>0.0461</td>
      <td>-0.0350</td>
      <td>-0.7596</td>
    </tr>
    <tr>
      <th>phi_p_plus</th>
      <td>0.10</td>
      <td>0.0496</td>
      <td>0.0275</td>
      <td>-0.0504</td>
      <td>-1.8324</td>
    </tr>
    <tr>
      <th>phi_p_minus</th>
      <td>0.20</td>
      <td>0.1939</td>
      <td>0.0513</td>
      <td>-0.0061</td>
      <td>-0.1190</td>
    </tr>
    <tr>
      <th>phi_n_plus</th>
      <td>0.20</td>
      <td>0.2591</td>
      <td>0.0331</td>
      <td>0.0591</td>
      <td>1.7879</td>
    </tr>
    <tr>
      <th>phi_n_minus</th>
      <td>0.10</td>
      <td>0.1472</td>
      <td>0.0394</td>
      <td>0.0472</td>
      <td>1.1971</td>
    </tr>
    <tr>
      <th>sigma_p</th>
      <td>0.45</td>
      <td>0.4643</td>
      <td>0.0197</td>
      <td>0.0143</td>
      <td>0.7261</td>
    </tr>
    <tr>
      <th>sigma_n</th>
      <td>0.30</td>
      <td>0.2518</td>
      <td>0.0205</td>
      <td>-0.0482</td>
      <td>-2.3555</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

The filtered paths matter as much as the coefficients. Gray lines are the
true shapes and volatility of the simulation, colored lines the paths filtered
at the estimates, over the first 300 observations:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [6]:</div>
```

```python
window = slice(0, 299)
fig, axes = plt.subplots(3, 1, figsize=(9.5, 6.4), layout="constrained", sharex=True)
for ax, column, color, title in zip(
    axes, ["p", "n", "volatility"], [BLUE, ORANGE, BLUE],
    ["Positive shape p", "Negative shape n", "Conditional volatility"],
):
    ax.plot(simulation.paths.loc[window, column], color=GRAY, lw=1.6, label="True")
    ax.plot(result.paths.loc[window, column], color=color, lw=1.1, label="Estimated")
    ax.set(title=title)
    ax.legend(frameon=False, ncols=2, loc="upper right")
    tidy(ax)
axes[-1].set_xlabel("Observation")
plt.show()
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../../_static/examples/synthetic-gjr-notebook-6-0.png" alt="Plot from executed notebook cell 6: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [7]:</div>
```

```python
pd.DataFrame({
    column: {
        "correlation": np.corrcoef(simulation.paths[column], result.paths[column])[0, 1],
        "mean absolute error": (simulation.paths[column] - result.paths[column]).abs().mean(),
        "mean of true path": simulation.paths[column].mean(),
    }
    for column in ["p", "n", "volatility", "skewness", "kurtosis"]
}).round(4)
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
      <th>p</th>
      <th>n</th>
      <th>volatility</th>
      <th>skewness</th>
      <th>kurtosis</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>correlation</th>
      <td>0.9701</td>
      <td>0.9984</td>
      <td>0.9973</td>
      <td>0.9984</td>
      <td>0.9972</td>
    </tr>
    <tr>
      <th>mean absolute error</th>
      <td>0.2769</td>
      <td>1.3957</td>
      <td>0.0079</td>
      <td>0.0326</td>
      <td>0.0488</td>
    </tr>
    <tr>
      <th>mean of true path</th>
      <td>2.2748</td>
      <td>2.1638</td>
      <td>0.7946</td>
      <td>0.6542</td>
      <td>4.7882</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

In this sample the estimated $n_t$ runs above the truth while $\sigma_n$ is
estimated below it: the shapes and scales partly trade off. The volatility
depends on $p_t\sigma_p^2+n_t\sigma_n^2$, so it is tracked far more closely
than either shape, as the table shows.

## Recovery as T grows

One sample says little about how close the estimates get on average. The
saved simulation study repeats the estimation on **ten replications**. Each
replication draws one long sample with its own seed and estimates the model
on its first T observations for every T in 500, 1,000, 2,000, …, 32,000 (doubling), so within a
replication the samples are nested. Every fit is the default `fit` shown
above, with five local searches from screened random starts and robust
standard errors. The true values are never used as starting values.

The study is `examples/recovery_study.py`; this command reruns it, one
replication per core, and resumes if interrupted:

```bash
python examples/recovery_study.py gjr --jobs 10
```

The cell below reads the saved results, which are included in the download
bundle at the end of the page.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [8]:</div>
```

```python
folder = Path("recovery_gjr")
if not folder.exists():  # running from examples/notebooks in the repository
    folder = Path("../results/recovery_gjr")
settings = json.loads((folder / "run.json").read_text())
estimates = pd.read_csv(folder / "estimates.csv")
runs = pd.read_csv(folder / "runs.csv")
summary = pd.read_csv(folder / "summary.csv")
names = list(settings["truth"])
sizes = sorted(summary.nobs.unique().tolist())
print(f"{len(runs.replication.unique())} replications, T = {sizes}, base seed {settings['seed']}")
```


```{raw} html
<div class="bege-nb-output"><pre>10 replications, T = [500, 1000, 2000, 4000, 8000, 16000, 32000], base seed 20261222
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
<div class="bege-nb-prompt">In [9]:</div>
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
      <th>500</th>
      <td>10</td>
      <td>10</td>
      <td>3</td>
      <td>10</td>
      <td>5</td>
      <td>42.7</td>
    </tr>
    <tr>
      <th>1000</th>
      <td>10</td>
      <td>10</td>
      <td>5</td>
      <td>10</td>
      <td>5</td>
      <td>44.4</td>
    </tr>
    <tr>
      <th>2000</th>
      <td>10</td>
      <td>10</td>
      <td>8</td>
      <td>10</td>
      <td>5</td>
      <td>82.5</td>
    </tr>
    <tr>
      <th>4000</th>
      <td>10</td>
      <td>10</td>
      <td>8</td>
      <td>10</td>
      <td>5</td>
      <td>163.1</td>
    </tr>
    <tr>
      <th>8000</th>
      <td>10</td>
      <td>10</td>
      <td>9</td>
      <td>10</td>
      <td>5</td>
      <td>313.2</td>
    </tr>
    <tr>
      <th>16000</th>
      <td>10</td>
      <td>10</td>
      <td>9</td>
      <td>10</td>
      <td>5</td>
      <td>450.4</td>
    </tr>
    <tr>
      <th>32000</th>
      <td>10</td>
      <td>10</td>
      <td>5</td>
      <td>10</td>
      <td>5</td>
      <td>818.5</td>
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
<div class="bege-nb-prompt">In [10]:</div>
```

```python
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator


def size_axis(ax):
    """Logarithmic T axis with a tick at every sample size."""
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{t // 1000}k" if t >= 1000 else str(t) for t in sizes])
    ax.xaxis.set_minor_locator(NullLocator())


nrows = -(-len(names) // 3)
fig, axes = plt.subplots(nrows, 3, figsize=(9.5, 2.3 * nrows + 0.4),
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
<div class="bege-nb-output bege-nb-figure"><img src="../../_static/examples/synthetic-gjr-notebook-10-0.png" alt="Plot from executed notebook cell 10: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

### Bias and RMSE

Bias is the mean error across the ten replications and RMSE the root mean
squared error. If the estimator is consistent at the usual rate, RMSE falls
roughly like $T^{-1/2}$: by half each time T quadruples. The dashed
reference lines have that slope and pass through the RMSE at the largest T.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [11]:</div>
```

```python
summary.pivot(index="parameter", columns="nobs", values="bias").loc[names].rename_axis(
    columns="T").round(4)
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
      <th>T</th>
      <th>500</th>
      <th>1000</th>
      <th>2000</th>
      <th>4000</th>
      <th>8000</th>
      <th>16000</th>
      <th>32000</th>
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
      <th>c</th>
      <td>-0.0154</td>
      <td>-0.0020</td>
      <td>-0.0075</td>
      <td>0.0011</td>
      <td>0.0019</td>
      <td>0.0031</td>
      <td>0.0010</td>
    </tr>
    <tr>
      <th>p0</th>
      <td>0.1835</td>
      <td>0.2413</td>
      <td>0.0525</td>
      <td>0.0698</td>
      <td>0.0542</td>
      <td>0.0243</td>
      <td>0.0188</td>
    </tr>
    <tr>
      <th>n0</th>
      <td>0.1268</td>
      <td>0.0194</td>
      <td>0.1911</td>
      <td>0.0578</td>
      <td>0.0230</td>
      <td>-0.0005</td>
      <td>-0.0008</td>
    </tr>
    <tr>
      <th>rho_p</th>
      <td>-0.0460</td>
      <td>-0.0881</td>
      <td>-0.0146</td>
      <td>-0.0178</td>
      <td>-0.0142</td>
      <td>-0.0096</td>
      <td>-0.0121</td>
    </tr>
    <tr>
      <th>rho_n</th>
      <td>0.0571</td>
      <td>0.0445</td>
      <td>0.0290</td>
      <td>-0.0016</td>
      <td>0.0101</td>
      <td>0.0021</td>
      <td>0.0100</td>
    </tr>
    <tr>
      <th>phi_p_plus</th>
      <td>0.0211</td>
      <td>0.0182</td>
      <td>0.0172</td>
      <td>0.0027</td>
      <td>0.0096</td>
      <td>0.0090</td>
      <td>0.0044</td>
    </tr>
    <tr>
      <th>phi_p_minus</th>
      <td>0.0151</td>
      <td>0.0047</td>
      <td>0.0108</td>
      <td>0.0018</td>
      <td>0.0103</td>
      <td>0.0041</td>
      <td>0.0033</td>
    </tr>
    <tr>
      <th>phi_n_plus</th>
      <td>-0.0264</td>
      <td>-0.0068</td>
      <td>-0.0247</td>
      <td>-0.0050</td>
      <td>-0.0114</td>
      <td>-0.0098</td>
      <td>-0.0037</td>
    </tr>
    <tr>
      <th>phi_n_minus</th>
      <td>-0.0552</td>
      <td>-0.0346</td>
      <td>-0.0121</td>
      <td>0.0029</td>
      <td>-0.0058</td>
      <td>0.0033</td>
      <td>-0.0002</td>
    </tr>
    <tr>
      <th>sigma_p</th>
      <td>-0.0499</td>
      <td>-0.0065</td>
      <td>0.0015</td>
      <td>-0.0117</td>
      <td>-0.0138</td>
      <td>-0.0036</td>
      <td>0.0029</td>
    </tr>
    <tr>
      <th>sigma_n</th>
      <td>0.0136</td>
      <td>0.0181</td>
      <td>0.0158</td>
      <td>0.0027</td>
      <td>-0.0050</td>
      <td>0.0025</td>
      <td>-0.0025</td>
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
fig, axes = plt.subplots(nrows, 3, figsize=(9.5, 2.3 * nrows + 0.4),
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
<div class="bege-nb-output bege-nb-figure"><img src="../../_static/examples/synthetic-gjr-notebook-12-0.png" alt="Plot from executed notebook cell 12: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

The table gives the RMSE at each T and the slope of log RMSE on log T,
fitted over all sample sizes and over the larger half of them; $-0.5$ is
the $T^{-1/2}$ rate.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [13]:</div>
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
<div class="bege-nb-prompt bege-nb-out">Out [13]:</div><div class="bege-nb-output"><div>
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
      <th>500</th>
      <th>1000</th>
      <th>2000</th>
      <th>4000</th>
      <th>8000</th>
      <th>16000</th>
      <th>32000</th>
      <th>slope, all T</th>
      <th>slope, T ≥ 4,000</th>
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
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>c</th>
      <td>0.0310</td>
      <td>0.0184</td>
      <td>0.0189</td>
      <td>0.0141</td>
      <td>0.0065</td>
      <td>0.0071</td>
      <td>0.0052</td>
      <td>-0.4300</td>
      <td>-0.4196</td>
    </tr>
    <tr>
      <th>p0</th>
      <td>0.6305</td>
      <td>0.7124</td>
      <td>0.2524</td>
      <td>0.2096</td>
      <td>0.1252</td>
      <td>0.0509</td>
      <td>0.0402</td>
      <td>-0.7334</td>
      <td>-0.8442</td>
    </tr>
    <tr>
      <th>n0</th>
      <td>0.6297</td>
      <td>0.3901</td>
      <td>0.6676</td>
      <td>0.2881</td>
      <td>0.1156</td>
      <td>0.0632</td>
      <td>0.0372</td>
      <td>-0.7153</td>
      <td>-0.9732</td>
    </tr>
    <tr>
      <th>rho_p</th>
      <td>0.2091</td>
      <td>0.2600</td>
      <td>0.0835</td>
      <td>0.0873</td>
      <td>0.0525</td>
      <td>0.0226</td>
      <td>0.0201</td>
      <td>-0.6377</td>
      <td>-0.7569</td>
    </tr>
    <tr>
      <th>rho_n</th>
      <td>0.1917</td>
      <td>0.1590</td>
      <td>0.0764</td>
      <td>0.0794</td>
      <td>0.0440</td>
      <td>0.0217</td>
      <td>0.0158</td>
      <td>-0.6198</td>
      <td>-0.8014</td>
    </tr>
    <tr>
      <th>phi_p_plus</th>
      <td>0.1215</td>
      <td>0.0772</td>
      <td>0.0634</td>
      <td>0.0530</td>
      <td>0.0308</td>
      <td>0.0210</td>
      <td>0.0133</td>
      <td>-0.5130</td>
      <td>-0.6531</td>
    </tr>
    <tr>
      <th>phi_p_minus</th>
      <td>0.1501</td>
      <td>0.0883</td>
      <td>0.0738</td>
      <td>0.0363</td>
      <td>0.0541</td>
      <td>0.0222</td>
      <td>0.0183</td>
      <td>-0.4838</td>
      <td>-0.4260</td>
    </tr>
    <tr>
      <th>phi_n_plus</th>
      <td>0.1171</td>
      <td>0.0807</td>
      <td>0.0712</td>
      <td>0.0526</td>
      <td>0.0260</td>
      <td>0.0210</td>
      <td>0.0093</td>
      <td>-0.5821</td>
      <td>-0.7808</td>
    </tr>
    <tr>
      <th>phi_n_minus</th>
      <td>0.0886</td>
      <td>0.0556</td>
      <td>0.0534</td>
      <td>0.0353</td>
      <td>0.0385</td>
      <td>0.0230</td>
      <td>0.0125</td>
      <td>-0.4103</td>
      <td>-0.5232</td>
    </tr>
    <tr>
      <th>sigma_p</th>
      <td>0.0871</td>
      <td>0.0678</td>
      <td>0.0798</td>
      <td>0.0520</td>
      <td>0.0280</td>
      <td>0.0164</td>
      <td>0.0114</td>
      <td>-0.5147</td>
      <td>-0.7343</td>
    </tr>
    <tr>
      <th>sigma_n</th>
      <td>0.1239</td>
      <td>0.1230</td>
      <td>0.0833</td>
      <td>0.0441</td>
      <td>0.0280</td>
      <td>0.0216</td>
      <td>0.0144</td>
      <td>-0.5682</td>
      <td>-0.5223</td>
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
<div class="bege-nb-prompt">In [14]:</div>
```

```python
coverage = summary.pivot(index="parameter", columns="nobs", values="coverage_95").loc[names]
coverage.loc["all parameters"] = estimates.covered.astype(float).groupby(estimates.nobs).mean()
coverage.rename_axis(columns="T").round(2)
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
      <th>T</th>
      <th>500</th>
      <th>1000</th>
      <th>2000</th>
      <th>4000</th>
      <th>8000</th>
      <th>16000</th>
      <th>32000</th>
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
      <th>c</th>
      <td>1.00</td>
      <td>1.00</td>
      <td>0.88</td>
      <td>1.00</td>
      <td>1.00</td>
      <td>1.00</td>
      <td>1.00</td>
    </tr>
    <tr>
      <th>p0</th>
      <td>0.67</td>
      <td>0.60</td>
      <td>0.62</td>
      <td>1.00</td>
      <td>1.00</td>
      <td>1.00</td>
      <td>0.80</td>
    </tr>
    <tr>
      <th>n0</th>
      <td>0.33</td>
      <td>0.60</td>
      <td>0.75</td>
      <td>0.88</td>
      <td>1.00</td>
      <td>0.89</td>
      <td>1.00</td>
    </tr>
    <tr>
      <th>rho_p</th>
      <td>0.67</td>
      <td>0.60</td>
      <td>0.88</td>
      <td>0.88</td>
      <td>1.00</td>
      <td>1.00</td>
      <td>0.80</td>
    </tr>
    <tr>
      <th>rho_n</th>
      <td>0.67</td>
      <td>0.60</td>
      <td>1.00</td>
      <td>0.88</td>
      <td>1.00</td>
      <td>1.00</td>
      <td>1.00</td>
    </tr>
    <tr>
      <th>phi_p_plus</th>
      <td>1.00</td>
      <td>0.80</td>
      <td>1.00</td>
      <td>1.00</td>
      <td>1.00</td>
      <td>1.00</td>
      <td>1.00</td>
    </tr>
    <tr>
      <th>phi_p_minus</th>
      <td>0.33</td>
      <td>0.80</td>
      <td>1.00</td>
      <td>1.00</td>
      <td>0.89</td>
      <td>1.00</td>
      <td>1.00</td>
    </tr>
    <tr>
      <th>phi_n_plus</th>
      <td>1.00</td>
      <td>0.80</td>
      <td>0.75</td>
      <td>0.88</td>
      <td>1.00</td>
      <td>1.00</td>
      <td>1.00</td>
    </tr>
    <tr>
      <th>phi_n_minus</th>
      <td>1.00</td>
      <td>0.80</td>
      <td>1.00</td>
      <td>1.00</td>
      <td>1.00</td>
      <td>1.00</td>
      <td>1.00</td>
    </tr>
    <tr>
      <th>sigma_p</th>
      <td>1.00</td>
      <td>1.00</td>
      <td>0.75</td>
      <td>0.75</td>
      <td>0.89</td>
      <td>0.89</td>
      <td>1.00</td>
    </tr>
    <tr>
      <th>sigma_n</th>
      <td>0.67</td>
      <td>1.00</td>
      <td>0.62</td>
      <td>1.00</td>
      <td>1.00</td>
      <td>0.78</td>
      <td>1.00</td>
    </tr>
    <tr>
      <th>all parameters</th>
      <td>0.76</td>
      <td>0.78</td>
      <td>0.84</td>
      <td>0.93</td>
      <td>0.98</td>
      <td>0.96</td>
      <td>0.96</td>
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
<div class="bege-nb-prompt">In [15]:</div>
```

```python
ratio = summary.assign(ratio=summary.mean_std_error / summary.rmse).pivot(
    index="parameter", columns="nobs", values="ratio").loc[names]
ratio.rename_axis(columns="T").round(2)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [15]:</div><div class="bege-nb-output"><div>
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
      <th>500</th>
      <th>1000</th>
      <th>2000</th>
      <th>4000</th>
      <th>8000</th>
      <th>16000</th>
      <th>32000</th>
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
      <th>c</th>
      <td>1.01</td>
      <td>1.30</td>
      <td>0.90</td>
      <td>0.86</td>
      <td>1.31</td>
      <td>0.85</td>
      <td>0.82</td>
    </tr>
    <tr>
      <th>p0</th>
      <td>0.25</td>
      <td>0.23</td>
      <td>0.57</td>
      <td>0.81</td>
      <td>1.22</td>
      <td>1.65</td>
      <td>1.14</td>
    </tr>
    <tr>
      <th>n0</th>
      <td>0.52</td>
      <td>0.34</td>
      <td>0.51</td>
      <td>0.86</td>
      <td>0.85</td>
      <td>0.91</td>
      <td>1.67</td>
    </tr>
    <tr>
      <th>rho_p</th>
      <td>0.34</td>
      <td>0.33</td>
      <td>0.88</td>
      <td>0.97</td>
      <td>1.37</td>
      <td>2.01</td>
      <td>1.13</td>
    </tr>
    <tr>
      <th>rho_n</th>
      <td>0.57</td>
      <td>0.62</td>
      <td>1.69</td>
      <td>1.51</td>
      <td>1.36</td>
      <td>2.15</td>
      <td>2.40</td>
    </tr>
    <tr>
      <th>phi_p_plus</th>
      <td>0.73</td>
      <td>1.12</td>
      <td>0.92</td>
      <td>1.04</td>
      <td>1.35</td>
      <td>1.21</td>
      <td>1.24</td>
    </tr>
    <tr>
      <th>phi_p_minus</th>
      <td>0.58</td>
      <td>1.07</td>
      <td>1.14</td>
      <td>2.35</td>
      <td>1.01</td>
      <td>1.64</td>
      <td>1.21</td>
    </tr>
    <tr>
      <th>phi_n_plus</th>
      <td>0.95</td>
      <td>0.95</td>
      <td>0.84</td>
      <td>1.03</td>
      <td>1.56</td>
      <td>1.22</td>
      <td>2.16</td>
    </tr>
    <tr>
      <th>phi_n_minus</th>
      <td>0.79</td>
      <td>1.02</td>
      <td>1.31</td>
      <td>1.99</td>
      <td>1.00</td>
      <td>1.17</td>
      <td>1.46</td>
    </tr>
    <tr>
      <th>sigma_p</th>
      <td>1.03</td>
      <td>0.82</td>
      <td>0.57</td>
      <td>0.75</td>
      <td>0.86</td>
      <td>0.87</td>
      <td>1.10</td>
    </tr>
    <tr>
      <th>sigma_n</th>
      <td>0.70</td>
      <td>0.55</td>
      <td>0.59</td>
      <td>1.04</td>
      <td>1.09</td>
      <td>0.82</td>
      <td>1.04</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

## What the study shows

Every fit converged and ended above the log likelihood at the truth. The
estimates of all eleven parameters close in on the true values as T grows.
The bias of the shape intercepts $p_0$ and $n_0$, the largest at small T,
falls from about 0.2 to below 0.02, and the RMSE of every parameter falls
roughly like $T^{-1/2}$ or faster.

Below T = 4,000 several fits put an intercept or a loading on a bound of the
search region, usually zero, and report no standard errors, so small-sample
coverage refers to the remaining fits and is low. From T = 4,000 on, pooled
coverage is between 0.93 and 0.98. For several persistence and loading
parameters the standard errors exceed the RMSE, so their intervals are, if
anything, conservative.

At T = 32,000 five of the ten fits have an observation within $10^{-5}$
conditional volatilities of the branch point and report no standard errors.
One more fit, replication 3, has an observation $2.4\times10^{-5}$
volatilities away, just outside that guard. Its standard errors for $p_0$
and $\rho_p$ are about ten times smaller than in the other replications and
change with the finite-difference step; this fit accounts for the misses
for $p_0$ and $\rho_p$ at T = 32,000.

## Downloads

- [Executed notebook](../../_static/examples/synthetic-gjr.ipynb)
- [Notebook with the saved study results](../../_static/examples/synthetic-gjr-bundle.zip): unzip and open the notebook
- {download}`Simulation study script <../../../examples/recovery_study.py>`

```{raw} html
<div class="bege-actions"><a class="md-button" href="iid.html">← iid BEGE</a><a class="md-button md-button--primary" href="../inflation.html">Next · 2. Inflation dynamics →</a></div>
```
