# 2. Inflation dynamics

This example fits all five BEGE volatility processes to quarterly US
inflation, with the same five steps as the
[getting-started guide](../getting-started.md): load the data, specify the
model, estimate, report and analyze. Each step is one or two calls to the
package. At the end we compare the fits with the archived estimates of the
research project, which are summarized after the notebook output.

Install the local package with `pip install -e "./code[plots,performance]"`
before running the notebook. The tables and figures below are saved outputs
of an executed run.

## 1. Load the data

**Download the data:**
[quarterly CPI inflation and the SPF forecast (CSV)](../_static/examples/quarterly-inflation.csv)
· [executed notebook](../_static/examples/quarterly-inflation.ipynb)

The bundled snapshot is the 2026-10-20 `Inflation_Dynamics` vintage. CPI
inflation is the percentage change in seasonally adjusted all-items CPI
between quarter-end months: a quarterly rate, not an annualized one. CPI
comes from the US Bureau of Labor Statistics via
[FRED](https://fred.stlouisfed.org/series/CPIAUCSL). The SPF predictor is
the Philadelphia Fed's median GDP-deflator forecast from the
[Survey of Professional Forecasters](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/survey-of-professional-forecasters),
already aligned with the quarter it forecasts.

`presample=True` adds 1968Q4 and 1969Q1, so the model can build lagged
inflation for the first estimation quarter, 1969Q2. The model builds its own
lags, so only the `Inflation` and `SPF` columns are needed. The CSV download
holds these two columns, presample quarters included, and
`bg.load_timeseries("quarterly-inflation.csv", date="Date", freq="Q")` reads
it into the same frame.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [1]:</div>
```

```python
%matplotlib inline
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import bege_current.api as bg

data = bg.datasets.load_quarterly_inflation(presample=True)
data[["Inflation", "SPF"]].head().style.format("{:.3f}", na_rep="–")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [1]:</div><div class="bege-nb-output"><style type="text/css">
</style>
<table id="T_0a429">
  <thead>
    <tr>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_0a429_level0_col0" class="col_heading level0 col0" >Inflation</th>
      <th id="T_0a429_level0_col1" class="col_heading level0 col1" >SPF</th>
    </tr>
    <tr>
      <th class="index_name level0" >Date</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_0a429_level0_row0" class="row_heading level0 row0" >1968Q4</th>
      <td id="T_0a429_row0_col0" class="data row0 col0" >1.425</td>
      <td id="T_0a429_row0_col1" class="data row0 col1" >–</td>
    </tr>
    <tr>
      <th id="T_0a429_level0_row1" class="row_heading level0 row1" >1969Q1</th>
      <td id="T_0a429_row1_col0" class="data row1 col0" >1.404</td>
      <td id="T_0a429_row1_col1" class="data row1 col1" >0.813</td>
    </tr>
    <tr>
      <th id="T_0a429_level0_row2" class="row_heading level0 row2" >1969Q2</th>
      <td id="T_0a429_row2_col0" class="data row2 col0" >1.385</td>
      <td id="T_0a429_row2_col1" class="data row2 col1" >0.800</td>
    </tr>
    <tr>
      <th id="T_0a429_level0_row3" class="row_heading level0 row3" >1969Q3</th>
      <td id="T_0a429_row3_col0" class="data row3 col0" >1.366</td>
      <td id="T_0a429_row3_col1" class="data row3 col1" >0.794</td>
    </tr>
    <tr>
      <th id="T_0a429_level0_row4" class="row_heading level0 row4" >1969Q4</th>
      <td id="T_0a429_row4_col0" class="data row4 col0" >1.617</td>
      <td id="T_0a429_row4_col1" class="data row4 col1" >0.775</td>
    </tr>
  </tbody>
</table>
</div>
```

:::::

Summarize the 230 estimation quarters. Kurtosis includes 3, the normal
value. These are full-sample statistics; the model's conditional moments
follow later.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [2]:</div>
```

```python
sample = data.loc["1969Q2":, ["Inflation", "SPF"]]
summary = sample.describe().drop("count")
summary.loc["skewness"] = sample.skew()
summary.loc["kurtosis"] = sample.kurt() + 3
summary.style.format("{:.3f}")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [2]:</div><div class="bege-nb-output"><style type="text/css">
</style>
<table id="T_3fffc">
  <thead>
    <tr>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_3fffc_level0_col0" class="col_heading level0 col0" >Inflation</th>
      <th id="T_3fffc_level0_col1" class="col_heading level0 col1" >SPF</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_3fffc_level0_row0" class="row_heading level0 row0" >mean</th>
      <td id="T_3fffc_row0_col0" class="data row0 col0" >0.978</td>
      <td id="T_3fffc_row0_col1" class="data row0 col1" >0.821</td>
    </tr>
    <tr>
      <th id="T_3fffc_level0_row1" class="row_heading level0 row1" >std</th>
      <td id="T_3fffc_row1_col0" class="data row1 col0" >0.836</td>
      <td id="T_3fffc_row1_col1" class="data row1 col1" >0.483</td>
    </tr>
    <tr>
      <th id="T_3fffc_level0_row2" class="row_heading level0 row2" >min</th>
      <td id="T_3fffc_row2_col0" class="data row2 col0" >-3.417</td>
      <td id="T_3fffc_row2_col1" class="data row2 col1" >0.105</td>
    </tr>
    <tr>
      <th id="T_3fffc_level0_row3" class="row_heading level0 row3" >25%</th>
      <td id="T_3fffc_row3_col0" class="data row3 col0" >0.526</td>
      <td id="T_3fffc_row3_col1" class="data row3 col1" >0.481</td>
    </tr>
    <tr>
      <th id="T_3fffc_level0_row4" class="row_heading level0 row4" >50%</th>
      <td id="T_3fffc_row4_col0" class="data row4 col0" >0.791</td>
      <td id="T_3fffc_row4_col1" class="data row4 col1" >0.631</td>
    </tr>
    <tr>
      <th id="T_3fffc_level0_row5" class="row_heading level0 row5" >75%</th>
      <td id="T_3fffc_row5_col0" class="data row5 col0" >1.269</td>
      <td id="T_3fffc_row5_col1" class="data row5 col1" >0.984</td>
    </tr>
    <tr>
      <th id="T_3fffc_level0_row6" class="row_heading level0 row6" >max</th>
      <td id="T_3fffc_row6_col0" class="data row6 col0" >4.161</td>
      <td id="T_3fffc_row6_col1" class="data row6 col1" >2.457</td>
    </tr>
    <tr>
      <th id="T_3fffc_level0_row7" class="row_heading level0 row7" >skewness</th>
      <td id="T_3fffc_row7_col0" class="data row7 col0" >0.407</td>
      <td id="T_3fffc_row7_col1" class="data row7 col1" >1.449</td>
    </tr>
    <tr>
      <th id="T_3fffc_level0_row8" class="row_heading level0 row8" >kurtosis</th>
      <td id="T_3fffc_row8_col0" class="data row8 col0" >7.206</td>
      <td id="T_3fffc_row8_col1" class="data row8 col1" >4.532</td>
    </tr>
  </tbody>
</table>
</div>
```

:::::

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [3]:</div>
```

```python
fig, ax = plt.subplots(figsize=(9.5, 3.4), layout="constrained")
dates = sample.index.to_timestamp()
ax.plot(dates, sample["Inflation"], color="#257de0", lw=1.2, label="CPI inflation")
ax.plot(dates, sample["SPF"], color="#f47230", lw=1.2, label="SPF forecast")
ax.axhline(0, color="#8f8f8f", lw=0.8, ls=(0, (6, 4)))
ax.set_title("Quarterly CPI inflation and the SPF forecast", loc="left", fontweight="bold")
ax.set_ylabel("Percentage points per quarter", color="#666666")
ax.grid(axis="y", color="#e7e7e7", lw=0.8)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.spines["bottom"].set_color("#c2c2c2")
ax.tick_params(length=0, colors="#666666")
ax.legend(frameon=False, loc="upper right", ncols=2)
plt.show()
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/quarterly-inflation-notebook-3-0.png" alt="Plot from executed notebook cell 3: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

## 2. Specify the model

Every model shares the ARX(1) mean

$$\pi_t=c+\rho_1\pi_{t-1}+\phi_1\mathrm{SPF}_t+u_t,$$

and differs only in how the shapes $p_t$ and $n_t$ of the innovation $u_t$
evolve. One dictionary holds the common choices; `print` shows a model in
equations:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [4]:</div>
```

```python
spec = dict(endog="Inflation", exog="SPF", lags=1, start="1969Q2")
print(bg.BEGE(data, volatility="full", **spec))
```


```{raw} html
<div class="bege-nb-output"><pre>Mean         Inflationₜ = c + ρ₁ Inflationₜ₋₁ + φ₁ SPFₜ + uₜ
Innovation   uₜ = σₚ(Gₚ,ₜ − pₜ) − σₙ(Gₙ,ₜ − nₜ),   Gₚ,ₜ ~ Γ(pₜ, 1),  Gₙ,ₜ ~ Γ(nₜ, 1)
Shapes       pₜ = p₀ + ρₚ pₜ₋₁ + [φₚ⁺ (uₜ₋₁⁺)² + φₚ⁻ (uₜ₋₁⁻)²] / (2σₚ²)
             nₜ = n₀ + ρₙ nₜ₋₁ + [φₙ⁺ (uₜ₋₁⁺)² + φₙ⁻ (uₜ₋₁⁻)²] / (2σₙ²)
             uₜ⁺ = max(uₜ, 0),  uₜ⁻ = min(uₜ, 0)
Moments      Vₜ = pₜσₚ² + nₜσₙ²
             Sₜ = 2(pₜσₚ³ − nₜσₙ³) / Vₜ^(3/2)
             Kₜ = 3 + 6(pₜσₚ⁴ + nₜσₙ⁴) / Vₜ²
Sample: 1969Q2 – 2026Q3 (230 observations, quarterly)
Parameters: c, ρ₁ (rho_1), φ₁ (phi_1), p₀ (p0), n₀ (n0), ρₚ (rho_p), ρₙ (rho_n), φₚ⁺ (phi_p_plus), φₚ⁻ (phi_p_minus), φₙ⁺ (phi_n_plus), φₙ⁻ (phi_n_minus), σₚ (sigma_p), σₙ (sigma_n)
</pre></div>
```

:::::

| `volatility=` | Shape dynamics |
|---|---|
| `"constant"` | both shapes fixed |
| `"badgood"` | each shape responds to the squared surprise |
| `"inflationdeflation"` | positive surprises move $p_t$, negative ones move $n_t$ |
| `"full"` | both shapes respond to both signs (BEGE-GJR) |
| `"egarch"` | log shapes respond to the standardized surprise |

## 3. Estimate all five

`fit` screens random feasible starting values, runs five local searches
from the best of them and keeps the best endpoint. One seed makes the run
reproducible. Robust standard errors follow each converged fit.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [5]:</div>
```

```python
names = ["constant", "badgood", "inflationdeflation", "full", "egarch"]
results = {name: bg.BEGE(data, volatility=name, **spec).fit(seed=20261222) for name in names}
comparison = bg.compare_results(results)
comparison[["Parameters", "Log likelihood", "AIC", "BIC", "HQIC"]].style.format(precision=2)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [5]:</div><div class="bege-nb-output"><style type="text/css">
</style>
<table id="T_5ede5">
  <thead>
    <tr>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_5ede5_level0_col0" class="col_heading level0 col0" >Parameters</th>
      <th id="T_5ede5_level0_col1" class="col_heading level0 col1" >Log likelihood</th>
      <th id="T_5ede5_level0_col2" class="col_heading level0 col2" >AIC</th>
      <th id="T_5ede5_level0_col3" class="col_heading level0 col3" >BIC</th>
      <th id="T_5ede5_level0_col4" class="col_heading level0 col4" >HQIC</th>
    </tr>
    <tr>
      <th class="index_name level0" >Model</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
      <th class="blank col4" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_5ede5_level0_row0" class="row_heading level0 row0" >constant</th>
      <td id="T_5ede5_row0_col0" class="data row0 col0" >7</td>
      <td id="T_5ede5_row0_col1" class="data row0 col1" >-191.40</td>
      <td id="T_5ede5_row0_col2" class="data row0 col2" >396.79</td>
      <td id="T_5ede5_row0_col3" class="data row0 col3" >420.86</td>
      <td id="T_5ede5_row0_col4" class="data row0 col4" >406.50</td>
    </tr>
    <tr>
      <th id="T_5ede5_level0_row1" class="row_heading level0 row1" >badgood</th>
      <td id="T_5ede5_row1_col0" class="data row1 col0" >11</td>
      <td id="T_5ede5_row1_col1" class="data row1 col1" >-177.47</td>
      <td id="T_5ede5_row1_col2" class="data row1 col2" >376.94</td>
      <td id="T_5ede5_row1_col3" class="data row1 col3" >414.76</td>
      <td id="T_5ede5_row1_col4" class="data row1 col4" >392.20</td>
    </tr>
    <tr>
      <th id="T_5ede5_level0_row2" class="row_heading level0 row2" >inflationdeflation</th>
      <td id="T_5ede5_row2_col0" class="data row2 col0" >11</td>
      <td id="T_5ede5_row2_col1" class="data row2 col1" >-176.25</td>
      <td id="T_5ede5_row2_col2" class="data row2 col2" >374.50</td>
      <td id="T_5ede5_row2_col3" class="data row2 col3" >412.32</td>
      <td id="T_5ede5_row2_col4" class="data row2 col4" >389.76</td>
    </tr>
    <tr>
      <th id="T_5ede5_level0_row3" class="row_heading level0 row3" >full</th>
      <td id="T_5ede5_row3_col0" class="data row3 col0" >13</td>
      <td id="T_5ede5_row3_col1" class="data row3 col1" >-171.62</td>
      <td id="T_5ede5_row3_col2" class="data row3 col2" >369.24</td>
      <td id="T_5ede5_row3_col3" class="data row3 col3" >413.93</td>
      <td id="T_5ede5_row3_col4" class="data row3 col4" >387.27</td>
    </tr>
    <tr>
      <th id="T_5ede5_level0_row4" class="row_heading level0 row4" >egarch</th>
      <td id="T_5ede5_row4_col0" class="data row4 col0" >13</td>
      <td id="T_5ede5_row4_col1" class="data row4 col1" >-171.43</td>
      <td id="T_5ede5_row4_col2" class="data row4 col2" >368.87</td>
      <td id="T_5ede5_row4_col3" class="data row4 col3" >413.56</td>
      <td id="T_5ede5_row4_col4" class="data row4 col4" >386.90</td>
    </tr>
  </tbody>
</table>
</div>
```

:::::

All five fits converged on the same 230 quarters, so their
likelihoods and information criteria are comparable. `comparison` also
holds the sample size, the convergence flag and the run time of each fit. Full BEGE and BEGE-EGARCH have the
highest log likelihood and the lowest AIC. BIC penalizes their two extra
parameters more heavily and slightly prefers InflationDeflation. Constant
BEGE trails on every criterion: inflation risk changes over time.

## 4. Results for each process

Each summary prints the model in equations, the estimates with robust
standard errors, the estimation statistics and the distribution of the
conditional moments over the sample. Each figure traces the conditional
variance, skewness and kurtosis.

### Constant BEGE

Both shapes stay fixed. This baseline has a changing conditional mean but constant conditional variance, skewness and kurtosis, so its moment paths are flat.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [6]:</div>
```

```python
results["constant"].summary()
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
</style><section class="bege-summary"><h2>BEGE model results: Inflation</h2><h3>Model specification</h3><div class="bege-spec"><div class="bege-spec-label">Mean</div><div><span class="math notranslate nohighlight">\(\displaystyle \mathrm{Inflation}_{t} = c + \rho_{1}\,\mathrm{Inflation}_{t-1} + \phi_{1}\,\mathrm{SPF}_{t} + u_t\)</span></div><div class="bege-spec-label">Innovation</div><div><span class="math notranslate nohighlight">\(\displaystyle u_t = \sigma_p\,(G_{p,t}-p_t) - \sigma_n\,(G_{n,t}-n_t),\quad G_{p,t}\sim\Gamma(p_t,1),\ G_{n,t}\sim\Gamma(n_t,1)\)</span></div><div class="bege-spec-label">Shapes</div><div><span class="math notranslate nohighlight">\(\displaystyle p_t = \bar{p},\quad n_t = \bar{n}\)</span></div><div class="bege-spec-label">Moments</div><div><span class="math notranslate nohighlight">\(\displaystyle V_t = p_t\sigma_p^2 + n_t\sigma_n^2\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle S_t = \frac{2\,(p_t\sigma_p^3 - n_t\sigma_n^3)}{V_t^{3/2}}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle K_t = 3 + \frac{6\,(p_t\sigma_p^4 + n_t\sigma_n^4)}{V_t^{2}}\)</span></div></div><h3>Mean model</h3><table><thead><tr><th></th><th>Variable</th><th>coef</th><th>std err</th><th>z</th><th>P&gt;|z|</th><th>[0.025</th><th>0.975]</th></tr></thead><tbody><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(c\)</span></td><td class="bege-term">Intercept</td><td>0.0538</td><td>0.0692</td><td>0.778</td><td>0.437</td><td>-0.0818</td><td>0.1895</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\rho_{1}\)</span></td><td class="bege-term"><span class="math notranslate nohighlight">\(\mathrm{Inflation}_{t-1}\)</span></td><td>0.2989</td><td>0.0763</td><td>3.920</td><td>0.000</td><td>0.1494</td><td>0.4484</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{1}\)</span></td><td class="bege-term"><span class="math notranslate nohighlight">\(\mathrm{SPF}_{t}\)</span></td><td>0.7694</td><td>0.1033</td><td>7.451</td><td>0.000</td><td>0.5670</td><td>0.9718</td></tr></tbody></table><h3>Volatility model</h3><table><thead><tr><th></th><th>Description</th><th>coef</th><th>std err</th><th>z</th><th>P&gt;|z|</th><th>[0.025</th><th>0.975]</th></tr></thead><tbody><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\bar{p}\)</span></td><td class="bege-term">Good shape: level</td><td>2.6046</td><td>0.5389</td><td>4.833</td><td>0.000</td><td>1.5484</td><td>3.6609</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\bar{n}\)</span></td><td class="bege-term">Bad shape: level</td><td>0.2684</td><td>0.1443</td><td>1.860</td><td>0.063</td><td>-0.0144</td><td>0.5513</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\sigma_{p}\)</span></td><td class="bege-term">Good-environment scale</td><td>0.2818</td><td>0.0453</td><td>6.226</td><td>0.000</td><td>0.1931</td><td>0.3705</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\sigma_{n}\)</span></td><td class="bege-term">Bad-environment scale</td><td>0.7944</td><td>0.3190</td><td>2.491</td><td>0.013</td><td>0.1692</td><td>1.4196</td></tr></tbody></table><h3>Estimation</h3><table class="bege-stats"><tbody><tr><td>Dep. variable</td><td>Inflation</td><td>Log likelihood</td><td>-191.397</td></tr><tr><td>Mean model</td><td>ARX(1)</td><td>AIC</td><td>396.793</td></tr><tr><td>Volatility model</td><td>Constant BEGE</td><td>BIC</td><td>420.860</td></tr><tr><td>Distribution</td><td>BEGE</td><td>HQIC</td><td>406.501</td></tr><tr><td>Method</td><td>Maximum likelihood</td><td>Df model</td><td>7</td></tr><tr><td>Optimizer</td><td>SLSQP</td><td>Converged</td><td>Yes</td></tr><tr><td>Sample</td><td>1969Q2 – 2026Q3</td><td>Local searches</td><td>5 (best: #4)</td></tr><tr><td>Frequency</td><td>Quarterly</td><td>Screened starts</td><td>140</td></tr><tr><td>No. observations</td><td>230</td><td>Random seed</td><td>20261222</td></tr><tr><td>Covariance</td><td>Robust (sandwich)</td><td>Time</td><td>1.79 s</td></tr></tbody></table><h3>Conditional moments over the sample</h3><table><thead><tr><th></th><th>Mean</th><th>Min</th><th>5%</th><th>25%</th><th>Median</th><th>75%</th><th>95%</th><th>Max</th></tr></thead><tbody><tr><td>Variance Vₜ</td><td>0.3763</td><td>0.3763</td><td>0.3763</td><td>0.3763</td><td>0.3763</td><td>0.3763</td><td>0.3763</td><td>0.3763</td></tr><tr><td>Volatility √Vₜ</td><td>0.6134</td><td>0.6134</td><td>0.6134</td><td>0.6134</td><td>0.6134</td><td>0.6134</td><td>0.6134</td><td>0.6134</td></tr><tr><td>Skewness Sₜ</td><td>-0.6610</td><td>-0.6610</td><td>-0.6610</td><td>-0.6610</td><td>-0.6610</td><td>-0.6610</td><td>-0.6610</td><td>-0.6610</td></tr><tr><td>Kurtosis Kₜ</td><td>8.227</td><td>8.227</td><td>8.227</td><td>8.227</td><td>8.227</td><td>8.227</td><td>8.227</td><td>8.227</td></tr><tr><td>Good shape pₜ</td><td>2.605</td><td>2.605</td><td>2.605</td><td>2.605</td><td>2.605</td><td>2.605</td><td>2.605</td><td>2.605</td></tr><tr><td>Bad shape nₜ</td><td>0.2684</td><td>0.2684</td><td>0.2684</td><td>0.2684</td><td>0.2684</td><td>0.2684</td><td>0.2684</td><td>0.2684</td></tr></tbody></table><h3>Notes</h3><ol><li>Optimizer message: Optimization terminated successfully</li><li>Standard errors use the robust sandwich covariance from numerical scores and Hessian.</li><li>Kurtosis includes 3, the normal value. Moment quantiles describe variation over the sample, not parameter uncertainty.</li></ol></section></div>
```

:::::

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [7]:</div>
```

```python
results["constant"].plot_moments(units="pp");
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/quarterly-inflation-notebook-7-0.png" alt="Plot from executed notebook cell 7: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

### BadGood BEGE

Each shape responds to the size of the previous squared innovation, with its own loading. Positive and negative surprises of equal size have the same effect on a given shape.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [8]:</div>
```

```python
results["badgood"].summary()
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [8]:</div><div class="bege-nb-output"><style>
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
</style><section class="bege-summary"><h2>BEGE model results: Inflation</h2><h3>Model specification</h3><div class="bege-spec"><div class="bege-spec-label">Mean</div><div><span class="math notranslate nohighlight">\(\displaystyle \mathrm{Inflation}_{t} = c + \rho_{1}\,\mathrm{Inflation}_{t-1} + \phi_{1}\,\mathrm{SPF}_{t} + u_t\)</span></div><div class="bege-spec-label">Innovation</div><div><span class="math notranslate nohighlight">\(\displaystyle u_t = \sigma_p\,(G_{p,t}-p_t) - \sigma_n\,(G_{n,t}-n_t),\quad G_{p,t}\sim\Gamma(p_t,1),\ G_{n,t}\sim\Gamma(n_t,1)\)</span></div><div class="bege-spec-label">Shapes</div><div><span class="math notranslate nohighlight">\(\displaystyle p_t = p_0 + \rho_p\,p_{t-1} + \frac{\phi_p\,u_{t-1}^2}{2\sigma_p^2}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle n_t = n_0 + \rho_n\,n_{t-1} + \frac{\phi_n\,u_{t-1}^2}{2\sigma_n^2}\)</span></div><div class="bege-spec-label">Moments</div><div><span class="math notranslate nohighlight">\(\displaystyle V_t = p_t\sigma_p^2 + n_t\sigma_n^2\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle S_t = \frac{2\,(p_t\sigma_p^3 - n_t\sigma_n^3)}{V_t^{3/2}}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle K_t = 3 + \frac{6\,(p_t\sigma_p^4 + n_t\sigma_n^4)}{V_t^{2}}\)</span></div></div><h3>Mean model</h3><table><thead><tr><th></th><th>Variable</th><th>coef</th><th>std err</th><th>z</th><th>P&gt;|z|</th><th>[0.025</th><th>0.975]</th></tr></thead><tbody><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(c\)</span></td><td class="bege-term">Intercept</td><td>0.1176</td><td>0.0662</td><td>1.776</td><td>0.076</td><td>-0.0122</td><td>0.2473</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\rho_{1}\)</span></td><td class="bege-term"><span class="math notranslate nohighlight">\(\mathrm{Inflation}_{t-1}\)</span></td><td>0.2311</td><td>0.0818</td><td>2.823</td><td>0.005</td><td>0.0706</td><td>0.3915</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{1}\)</span></td><td class="bege-term"><span class="math notranslate nohighlight">\(\mathrm{SPF}_{t}\)</span></td><td>0.7251</td><td>0.1022</td><td>7.094</td><td>0.000</td><td>0.5248</td><td>0.9255</td></tr></tbody></table><h3>Volatility model</h3><table><thead><tr><th></th><th>Description</th><th>coef</th><th>std err</th><th>z</th><th>P&gt;|z|</th><th>[0.025</th><th>0.975]</th></tr></thead><tbody><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(p_{0}\)</span></td><td class="bege-term">Good shape: intercept</td><td>1.0673</td><td>0.5064</td><td>2.108</td><td>0.035</td><td>0.0748</td><td>2.0598</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(n_{0}\)</span></td><td class="bege-term">Bad shape: intercept</td><td>0.0203</td><td>0.0680</td><td>0.298</td><td>0.765</td><td>-0.1129</td><td>0.1535</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\rho_{p}\)</span></td><td class="bege-term">Good shape: persistence</td><td>0.5621</td><td>0.1516</td><td>3.708</td><td>0.000</td><td>0.2650</td><td>0.8593</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\rho_{n}\)</span></td><td class="bege-term">Bad shape: persistence</td><td>0.2665</td><td>0.0740</td><td>3.599</td><td>0.000</td><td>0.1214</td><td>0.4116</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{p}\)</span></td><td class="bege-term">Good shape: loading on u²</td><td>0.1447</td><td>0.1263</td><td>1.146</td><td>0.252</td><td>-0.1029</td><td>0.3922</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{n}\)</span></td><td class="bege-term">Bad shape: loading on u²</td><td>0.7219</td><td>0.0856</td><td>8.438</td><td>0.000</td><td>0.5542</td><td>0.8896</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\sigma_{p}\)</span></td><td class="bege-term">Good-environment scale</td><td>0.2278</td><td>0.0525</td><td>4.336</td><td>0.000</td><td>0.1248</td><td>0.3308</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\sigma_{n}\)</span></td><td class="bege-term">Bad-environment scale</td><td>0.5236</td><td>0.2079</td><td>2.519</td><td>0.012</td><td>0.1162</td><td>0.9310</td></tr></tbody></table><h3>Estimation</h3><table class="bege-stats"><tbody><tr><td>Dep. variable</td><td>Inflation</td><td>Log likelihood</td><td>-177.472</td></tr><tr><td>Mean model</td><td>ARX(1)</td><td>AIC</td><td>376.945</td></tr><tr><td>Volatility model</td><td>BadGood BEGE</td><td>BIC</td><td>414.763</td></tr><tr><td>Distribution</td><td>BEGE</td><td>HQIC</td><td>392.200</td></tr><tr><td>Method</td><td>Maximum likelihood</td><td>Df model</td><td>11</td></tr><tr><td>Optimizer</td><td>SLSQP</td><td>Converged</td><td>Yes</td></tr><tr><td>Sample</td><td>1969Q2 – 2026Q3</td><td>Local searches</td><td>5 (best: #2)</td></tr><tr><td>Frequency</td><td>Quarterly</td><td>Screened starts</td><td>220</td></tr><tr><td>No. observations</td><td>230</td><td>Random seed</td><td>20261222</td></tr><tr><td>Covariance</td><td>Robust (sandwich)</td><td>Time</td><td>5.35 s</td></tr></tbody></table><h3>Conditional moments over the sample</h3><table><thead><tr><th></th><th>Mean</th><th>Min</th><th>5%</th><th>25%</th><th>Median</th><th>75%</th><th>95%</th><th>Max</th></tr></thead><tbody><tr><td>Variance Vₜ</td><td>0.394</td><td>0.137</td><td>0.146</td><td>0.174</td><td>0.233</td><td>0.383</td><td>1.136</td><td>7.559</td></tr><tr><td>Volatility √Vₜ</td><td>0.572</td><td>0.370</td><td>0.382</td><td>0.418</td><td>0.482</td><td>0.619</td><td>1.066</td><td>2.749</td></tr><tr><td>Skewness Sₜ</td><td>0.0071</td><td>-0.7613</td><td>-0.6223</td><td>-0.4562</td><td>-0.0374</td><td>0.4318</td><td>0.8394</td><td>0.9790</td></tr><tr><td>Kurtosis Kₜ</td><td>5.718</td><td>3.185</td><td>4.110</td><td>5.399</td><td>5.969</td><td>6.233</td><td>6.482</td><td>6.572</td></tr><tr><td>Good shape pₜ</td><td>3.688</td><td>2.463</td><td>2.540</td><td>2.699</td><td>3.040</td><td>3.815</td><td>6.767</td><td>26.807</td></tr><tr><td>Bad shape nₜ</td><td>0.737</td><td>0.031</td><td>0.048</td><td>0.117</td><td>0.277</td><td>0.699</td><td>2.808</td><td>22.495</td></tr></tbody></table><h3>Notes</h3><ol><li>Optimizer message: Optimization terminated successfully</li><li>Standard errors use the robust sandwich covariance from numerical scores and Hessian.</li><li>Kurtosis includes 3, the normal value. Moment quantiles describe variation over the sample, not parameter uncertainty.</li></ol></section></div>
```

:::::

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [9]:</div>
```

```python
results["badgood"].plot_moments(units="pp");
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/quarterly-inflation-notebook-9-0.png" alt="Plot from executed notebook cell 9: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

### InflationDeflation BEGE

Positive surprises update the positive shape and negative surprises update the negative shape, which separates upward from downward inflation risk.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [10]:</div>
```

```python
results["inflationdeflation"].summary()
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
</style><section class="bege-summary"><h2>BEGE model results: Inflation</h2><h3>Model specification</h3><div class="bege-spec"><div class="bege-spec-label">Mean</div><div><span class="math notranslate nohighlight">\(\displaystyle \mathrm{Inflation}_{t} = c + \rho_{1}\,\mathrm{Inflation}_{t-1} + \phi_{1}\,\mathrm{SPF}_{t} + u_t\)</span></div><div class="bege-spec-label">Innovation</div><div><span class="math notranslate nohighlight">\(\displaystyle u_t = \sigma_p\,(G_{p,t}-p_t) - \sigma_n\,(G_{n,t}-n_t),\quad G_{p,t}\sim\Gamma(p_t,1),\ G_{n,t}\sim\Gamma(n_t,1)\)</span></div><div class="bege-spec-label">Shapes</div><div><span class="math notranslate nohighlight">\(\displaystyle p_t = p_0 + \rho_p\,p_{t-1} + \frac{\phi_p^{+}(u_{t-1}^{+})^2}{2\sigma_p^2}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle n_t = n_0 + \rho_n\,n_{t-1} + \frac{\phi_n^{-}(u_{t-1}^{-})^2}{2\sigma_n^2}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle u_t^{+}=\max(u_t,0),\quad u_t^{-}=\min(u_t,0)\)</span></div><div class="bege-spec-label">Moments</div><div><span class="math notranslate nohighlight">\(\displaystyle V_t = p_t\sigma_p^2 + n_t\sigma_n^2\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle S_t = \frac{2\,(p_t\sigma_p^3 - n_t\sigma_n^3)}{V_t^{3/2}}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle K_t = 3 + \frac{6\,(p_t\sigma_p^4 + n_t\sigma_n^4)}{V_t^{2}}\)</span></div></div><h3>Mean model</h3><table><thead><tr><th></th><th>Variable</th><th>coef</th><th>std err</th><th>z</th><th>P&gt;|z|</th><th>[0.025</th><th>0.975]</th></tr></thead><tbody><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(c\)</span></td><td class="bege-term">Intercept</td><td>0.1361</td><td>0.1503</td><td>0.906</td><td>0.365</td><td>-0.1585</td><td>0.4307</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\rho_{1}\)</span></td><td class="bege-term"><span class="math notranslate nohighlight">\(\mathrm{Inflation}_{t-1}\)</span></td><td>0.2510</td><td>0.2097</td><td>1.197</td><td>0.231</td><td>-0.1600</td><td>0.6620</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{1}\)</span></td><td class="bege-term"><span class="math notranslate nohighlight">\(\mathrm{SPF}_{t}\)</span></td><td>0.6702</td><td>0.3656</td><td>1.833</td><td>0.067</td><td>-0.0464</td><td>1.3868</td></tr></tbody></table><h3>Volatility model</h3><table><thead><tr><th></th><th>Description</th><th>coef</th><th>std err</th><th>z</th><th>P&gt;|z|</th><th>[0.025</th><th>0.975]</th></tr></thead><tbody><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(p_{0}\)</span></td><td class="bege-term">Good shape: intercept</td><td>2.6611</td><td>5.1872</td><td>0.513</td><td>0.608</td><td>-7.5058</td><td>12.8281</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(n_{0}\)</span></td><td class="bege-term">Bad shape: intercept</td><td>0.0652</td><td>0.1240</td><td>0.526</td><td>0.599</td><td>-0.1779</td><td>0.3083</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\rho_{p}\)</span></td><td class="bege-term">Good shape: persistence</td><td>0.4450</td><td>0.3480</td><td>1.279</td><td>0.201</td><td>-0.2370</td><td>1.1271</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\rho_{n}\)</span></td><td class="bege-term">Bad shape: persistence</td><td>0.0330</td><td>0.0550</td><td>0.600</td><td>0.548</td><td>-0.0748</td><td>0.1408</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{p}^{+}\)</span></td><td class="bege-term">Good shape: loading, u &gt; 0</td><td>0.8112</td><td>0.8621</td><td>0.941</td><td>0.347</td><td>-0.8785</td><td>2.5009</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{n}^{-}\)</span></td><td class="bege-term">Bad shape: loading, u ≤ 0</td><td>1.0177</td><td>1.0252</td><td>0.993</td><td>0.321</td><td>-0.9917</td><td>3.0271</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\sigma_{p}\)</span></td><td class="bege-term">Good-environment scale</td><td>0.1543</td><td>0.1186</td><td>1.302</td><td>0.193</td><td>-0.0781</td><td>0.3867</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\sigma_{n}\)</span></td><td class="bege-term">Bad-environment scale</td><td>0.8572</td><td>0.6086</td><td>1.408</td><td>0.159</td><td>-0.3357</td><td>2.0502</td></tr></tbody></table><h3>Estimation</h3><table class="bege-stats"><tbody><tr><td>Dep. variable</td><td>Inflation</td><td>Log likelihood</td><td>-176.252</td></tr><tr><td>Mean model</td><td>ARX(1)</td><td>AIC</td><td>374.503</td></tr><tr><td>Volatility model</td><td>InflationDeflation BEGE</td><td>BIC</td><td>412.322</td></tr><tr><td>Distribution</td><td>BEGE</td><td>HQIC</td><td>389.759</td></tr><tr><td>Method</td><td>Maximum likelihood</td><td>Df model</td><td>11</td></tr><tr><td>Optimizer</td><td>SLSQP</td><td>Converged</td><td>Yes</td></tr><tr><td>Sample</td><td>1969Q2 – 2026Q3</td><td>Local searches</td><td>5 (best: #3)</td></tr><tr><td>Frequency</td><td>Quarterly</td><td>Screened starts</td><td>220</td></tr><tr><td>No. observations</td><td>230</td><td>Random seed</td><td>20261222</td></tr><tr><td>Covariance</td><td>Robust (sandwich)</td><td>Time</td><td>6.46 s</td></tr></tbody></table><h3>Conditional moments over the sample</h3><table><thead><tr><th></th><th>Mean</th><th>Min</th><th>5%</th><th>25%</th><th>Median</th><th>75%</th><th>95%</th><th>Max</th></tr></thead><tbody><tr><td>Variance Vₜ</td><td>0.414</td><td>0.164</td><td>0.169</td><td>0.195</td><td>0.251</td><td>0.412</td><td>1.084</td><td>8.895</td></tr><tr><td>Volatility √Vₜ</td><td>0.590</td><td>0.405</td><td>0.411</td><td>0.442</td><td>0.501</td><td>0.642</td><td>1.041</td><td>2.982</td></tr><tr><td>Skewness Sₜ</td><td>-0.592</td><td>-1.735</td><td>-1.561</td><td>-0.945</td><td>-0.579</td><td>-0.119</td><td>0.201</td><td>0.208</td></tr><tr><td>Kurtosis Kₜ</td><td>8.466</td><td>3.134</td><td>3.503</td><td>5.805</td><td>8.972</td><td>11.271</td><td>12.509</td><td>12.946</td></tr><tr><td>Good shape pₜ</td><td>11.103</td><td>4.798</td><td>4.819</td><td>5.203</td><td>6.574</td><td>10.706</td><td>32.825</td><td>78.239</td></tr><tr><td>Bad shape nₜ</td><td>0.203</td><td>0.067</td><td>0.067</td><td>0.068</td><td>0.073</td><td>0.126</td><td>0.597</td><td>11.795</td></tr></tbody></table><h3>Notes</h3><ol><li>Optimizer message: Optimization terminated successfully</li><li>Standard errors use the robust sandwich covariance from numerical scores and Hessian.</li><li>Kurtosis includes 3, the normal value. Moment quantiles describe variation over the sample, not parameter uncertainty.</li></ol></section></div>
```

:::::

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [11]:</div>
```

```python
results["inflationdeflation"].plot_moments(units="pp");
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/quarterly-inflation-notebook-11-0.png" alt="Plot from executed notebook cell 11: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

### Full BEGE

Both shapes respond separately to positive and negative surprises: four loadings let each sign of surprise move both components.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [12]:</div>
```

```python
results["full"].summary()
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [12]:</div><div class="bege-nb-output"><style>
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
</style><section class="bege-summary"><h2>BEGE model results: Inflation</h2><h3>Model specification</h3><div class="bege-spec"><div class="bege-spec-label">Mean</div><div><span class="math notranslate nohighlight">\(\displaystyle \mathrm{Inflation}_{t} = c + \rho_{1}\,\mathrm{Inflation}_{t-1} + \phi_{1}\,\mathrm{SPF}_{t} + u_t\)</span></div><div class="bege-spec-label">Innovation</div><div><span class="math notranslate nohighlight">\(\displaystyle u_t = \sigma_p\,(G_{p,t}-p_t) - \sigma_n\,(G_{n,t}-n_t),\quad G_{p,t}\sim\Gamma(p_t,1),\ G_{n,t}\sim\Gamma(n_t,1)\)</span></div><div class="bege-spec-label">Shapes</div><div><span class="math notranslate nohighlight">\(\displaystyle p_t = p_0 + \rho_p\,p_{t-1} + \frac{\phi_p^{+}(u_{t-1}^{+})^2 + \phi_p^{-}(u_{t-1}^{-})^2}{2\sigma_p^2}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle n_t = n_0 + \rho_n\,n_{t-1} + \frac{\phi_n^{+}(u_{t-1}^{+})^2 + \phi_n^{-}(u_{t-1}^{-})^2}{2\sigma_n^2}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle u_t^{+}=\max(u_t,0),\quad u_t^{-}=\min(u_t,0)\)</span></div><div class="bege-spec-label">Moments</div><div><span class="math notranslate nohighlight">\(\displaystyle V_t = p_t\sigma_p^2 + n_t\sigma_n^2\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle S_t = \frac{2\,(p_t\sigma_p^3 - n_t\sigma_n^3)}{V_t^{3/2}}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle K_t = 3 + \frac{6\,(p_t\sigma_p^4 + n_t\sigma_n^4)}{V_t^{2}}\)</span></div></div><h3>Mean model</h3><table><thead><tr><th></th><th>Variable</th><th>coef</th><th>std err</th><th>z</th><th>P&gt;|z|</th><th>[0.025</th><th>0.975]</th></tr></thead><tbody><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(c\)</span></td><td class="bege-term">Intercept</td><td>0.1810</td><td>0.0672</td><td>2.694</td><td>0.007</td><td>0.0493</td><td>0.3126</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\rho_{1}\)</span></td><td class="bege-term"><span class="math notranslate nohighlight">\(\mathrm{Inflation}_{t-1}\)</span></td><td>0.1079</td><td>0.0538</td><td>2.005</td><td>0.045</td><td>0.0024</td><td>0.2134</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{1}\)</span></td><td class="bege-term"><span class="math notranslate nohighlight">\(\mathrm{SPF}_{t}\)</span></td><td>0.7936</td><td>0.0891</td><td>8.905</td><td>0.000</td><td>0.6189</td><td>0.9683</td></tr></tbody></table><h3>Volatility model</h3><table><thead><tr><th></th><th>Description</th><th>coef</th><th>std err</th><th>z</th><th>P&gt;|z|</th><th>[0.025</th><th>0.975]</th></tr></thead><tbody><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(p_{0}\)</span></td><td class="bege-term">Good shape: intercept</td><td>0.0566</td><td>0.0170</td><td>3.325</td><td>0.001</td><td>0.0233</td><td>0.0900</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(n_{0}\)</span></td><td class="bege-term">Bad shape: intercept</td><td>0.0440</td><td>0.0416</td><td>1.058</td><td>0.290</td><td>-0.0376</td><td>0.1256</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\rho_{p}\)</span></td><td class="bege-term">Good shape: persistence</td><td>0.9546</td><td>0.0132</td><td>72.113</td><td>0.000</td><td>0.9286</td><td>0.9805</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\rho_{n}\)</span></td><td class="bege-term">Bad shape: persistence</td><td>0.4319</td><td>0.0429</td><td>10.076</td><td>0.000</td><td>0.3479</td><td>0.5159</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{p}^{+}\)</span></td><td class="bege-term">Good shape: loading, u &gt; 0</td><td>0.0006</td><td>0.0044</td><td>0.140</td><td>0.889</td><td>-0.0081</td><td>0.0093</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{p}^{-}\)</span></td><td class="bege-term">Good shape: loading, u ≤ 0</td><td>0.0258</td><td>0.0115</td><td>2.242</td><td>0.025</td><td>0.0032</td><td>0.0484</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{n}^{+}\)</span></td><td class="bege-term">Bad shape: loading, u &gt; 0</td><td>1.0552</td><td>0.0908</td><td>11.625</td><td>0.000</td><td>0.8773</td><td>1.2332</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{n}^{-}\)</span></td><td class="bege-term">Bad shape: loading, u ≤ 0</td><td>0.0508</td><td>0.0737</td><td>0.689</td><td>0.491</td><td>-0.0937</td><td>0.1952</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\sigma_{p}\)</span></td><td class="bege-term">Good-environment scale</td><td>0.2902</td><td>0.0615</td><td>4.722</td><td>0.000</td><td>0.1697</td><td>0.4106</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\sigma_{n}\)</span></td><td class="bege-term">Bad-environment scale</td><td>0.5051</td><td>0.0871</td><td>5.801</td><td>0.000</td><td>0.3344</td><td>0.6757</td></tr></tbody></table><h3>Estimation</h3><table class="bege-stats"><tbody><tr><td>Dep. variable</td><td>Inflation</td><td>Log likelihood</td><td>-171.620</td></tr><tr><td>Mean model</td><td>ARX(1)</td><td>AIC</td><td>369.239</td></tr><tr><td>Volatility model</td><td>Full BEGE</td><td>BIC</td><td>413.934</td></tr><tr><td>Distribution</td><td>BEGE</td><td>HQIC</td><td>387.268</td></tr><tr><td>Method</td><td>Maximum likelihood</td><td>Df model</td><td>13</td></tr><tr><td>Optimizer</td><td>SLSQP</td><td>Converged</td><td>Yes</td></tr><tr><td>Sample</td><td>1969Q2 – 2026Q3</td><td>Local searches</td><td>5 (best: #4)</td></tr><tr><td>Frequency</td><td>Quarterly</td><td>Screened starts</td><td>260</td></tr><tr><td>No. observations</td><td>230</td><td>Random seed</td><td>20261222</td></tr><tr><td>Covariance</td><td>Robust (sandwich)</td><td>Time</td><td>4.90 s</td></tr></tbody></table><h3>Conditional moments over the sample</h3><table><thead><tr><th></th><th>Mean</th><th>Min</th><th>5%</th><th>25%</th><th>Median</th><th>75%</th><th>95%</th><th>Max</th></tr></thead><tbody><tr><td>Variance Vₜ</td><td>0.395</td><td>0.150</td><td>0.158</td><td>0.191</td><td>0.247</td><td>0.405</td><td>1.164</td><td>2.842</td></tr><tr><td>Volatility √Vₜ</td><td>0.583</td><td>0.387</td><td>0.397</td><td>0.437</td><td>0.497</td><td>0.636</td><td>1.079</td><td>1.686</td></tr><tr><td>Skewness Sₜ</td><td>0.0983</td><td>-0.8735</td><td>-0.8075</td><td>-0.5526</td><td>0.1794</td><td>0.7069</td><td>0.8882</td><td>0.9460</td></tr><tr><td>Kurtosis Kₜ</td><td>6.117</td><td>3.523</td><td>4.197</td><td>5.467</td><td>6.297</td><td>6.951</td><td>7.384</td><td>7.672</td></tr><tr><td>Good shape pₜ</td><td>1.919</td><td>1.440</td><td>1.488</td><td>1.568</td><td>1.733</td><td>2.048</td><td>3.085</td><td>4.253</td></tr><tr><td>Bad shape nₜ</td><td>0.914</td><td>0.080</td><td>0.089</td><td>0.126</td><td>0.284</td><td>0.876</td><td>4.016</td><td>10.654</td></tr></tbody></table><h3>Notes</h3><ol><li>Optimizer message: Optimization terminated successfully</li><li>Standard errors use the robust sandwich covariance from numerical scores and Hessian.</li><li>Kurtosis includes 3, the normal value. Moment quantiles describe variation over the sample, not parameter uncertainty.</li></ol></section></div>
```

:::::

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [13]:</div>
```

```python
results["full"].plot_moments(units="pp");
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/quarterly-inflation-notebook-13-0.png" alt="Plot from executed notebook cell 13: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

### BEGE-EGARCH

The log shapes respond to the size and sign of the standardized innovation. Both recursions use the same surprise, scaled by the conditional standard deviation.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [14]:</div>
```

```python
results["egarch"].summary()
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [14]:</div><div class="bege-nb-output"><style>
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
</style><section class="bege-summary"><h2>BEGE model results: Inflation</h2><h3>Model specification</h3><div class="bege-spec"><div class="bege-spec-label">Mean</div><div><span class="math notranslate nohighlight">\(\displaystyle \mathrm{Inflation}_{t} = c + \rho_{1}\,\mathrm{Inflation}_{t-1} + \phi_{1}\,\mathrm{SPF}_{t} + u_t\)</span></div><div class="bege-spec-label">Innovation</div><div><span class="math notranslate nohighlight">\(\displaystyle u_t = \sigma_p\,(G_{p,t}-p_t) - \sigma_n\,(G_{n,t}-n_t),\quad G_{p,t}\sim\Gamma(p_t,1),\ G_{n,t}\sim\Gamma(n_t,1)\)</span></div><div class="bege-spec-label">Shapes</div><div><span class="math notranslate nohighlight">\(\displaystyle \ln p_t = \omega_p + \beta_p\ln p_{t-1} + \alpha_p\big(|z_{t-1}|-\sqrt{2/\pi}\big) + \gamma_p\,z_{t-1}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle \ln n_t = \omega_n + \beta_n\ln n_{t-1} + \alpha_n\big(|z_{t-1}|-\sqrt{2/\pi}\big) + \gamma_n\,z_{t-1}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle z_t = u_t\big/\sqrt{p_t\sigma_p^2 + n_t\sigma_n^2}\)</span></div><div class="bege-spec-label">Moments</div><div><span class="math notranslate nohighlight">\(\displaystyle V_t = p_t\sigma_p^2 + n_t\sigma_n^2\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle S_t = \frac{2\,(p_t\sigma_p^3 - n_t\sigma_n^3)}{V_t^{3/2}}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle K_t = 3 + \frac{6\,(p_t\sigma_p^4 + n_t\sigma_n^4)}{V_t^{2}}\)</span></div></div><h3>Mean model</h3><table><thead><tr><th></th><th>Variable</th><th>coef</th><th>std err</th><th>z</th><th>P&gt;|z|</th><th>[0.025</th><th>0.975]</th></tr></thead><tbody><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(c\)</span></td><td class="bege-term">Intercept</td><td>0.1269</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\rho_{1}\)</span></td><td class="bege-term"><span class="math notranslate nohighlight">\(\mathrm{Inflation}_{t-1}\)</span></td><td>0.1459</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{1}\)</span></td><td class="bege-term"><span class="math notranslate nohighlight">\(\mathrm{SPF}_{t}\)</span></td><td>0.7959</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr></tbody></table><h3>Volatility model</h3><table><thead><tr><th></th><th>Description</th><th>coef</th><th>std err</th><th>z</th><th>P&gt;|z|</th><th>[0.025</th><th>0.975]</th></tr></thead><tbody><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\omega_{p}\)</span></td><td class="bege-term">Ln good shape: intercept</td><td>0.4792</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\omega_{n}\)</span></td><td class="bege-term">Ln bad shape: intercept</td><td>-0.1237</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\beta_{p}\)</span></td><td class="bege-term">Ln good shape: persistence</td><td>8.686e-07</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\beta_{n}\)</span></td><td class="bege-term">Ln bad shape: persistence</td><td>0.8305</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\alpha_{p}\)</span></td><td class="bege-term">Ln good shape: size effect</td><td>0.0002</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\alpha_{n}\)</span></td><td class="bege-term">Ln bad shape: size effect</td><td>0.7171</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\gamma_{p}\)</span></td><td class="bege-term">Ln good shape: sign effect</td><td>-0.4060</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\gamma_{n}\)</span></td><td class="bege-term">Ln bad shape: sign effect</td><td>0.4081</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\sigma_{p}\)</span></td><td class="bege-term">Good-environment scale</td><td>0.3036</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\sigma_{n}\)</span></td><td class="bege-term">Bad-environment scale</td><td>0.6929</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr></tbody></table><h3>Estimation</h3><table class="bege-stats"><tbody><tr><td>Dep. variable</td><td>Inflation</td><td>Log likelihood</td><td>-171.435</td></tr><tr><td>Mean model</td><td>ARX(1)</td><td>AIC</td><td>368.870</td></tr><tr><td>Volatility model</td><td>BEGE EGARCH</td><td>BIC</td><td>413.565</td></tr><tr><td>Distribution</td><td>BEGE</td><td>HQIC</td><td>386.899</td></tr><tr><td>Method</td><td>Maximum likelihood</td><td>Df model</td><td>13</td></tr><tr><td>Optimizer</td><td>SLSQP</td><td>Converged</td><td>Yes</td></tr><tr><td>Sample</td><td>1969Q2 – 2026Q3</td><td>Local searches</td><td>6 (best: #4)</td></tr><tr><td>Frequency</td><td>Quarterly</td><td>Screened starts</td><td>260</td></tr><tr><td>No. observations</td><td>230</td><td>Random seed</td><td>20261222</td></tr><tr><td>Covariance</td><td>Not computed</td><td>Time</td><td>14.62 s</td></tr></tbody></table><h3>Conditional moments over the sample</h3><table><thead><tr><th></th><th>Mean</th><th>Min</th><th>5%</th><th>25%</th><th>Median</th><th>75%</th><th>95%</th><th>Max</th></tr></thead><tbody><tr><td>Variance Vₜ</td><td>0.508</td><td>0.154</td><td>0.179</td><td>0.224</td><td>0.295</td><td>0.492</td><td>1.796</td><td>4.749</td></tr><tr><td>Volatility √Vₜ</td><td>0.649</td><td>0.393</td><td>0.424</td><td>0.473</td><td>0.543</td><td>0.702</td><td>1.340</td><td>2.179</td></tr><tr><td>Skewness Sₜ</td><td>-0.416</td><td>-1.643</td><td>-1.372</td><td>-1.088</td><td>-0.554</td><td>0.233</td><td>0.746</td><td>0.869</td></tr><tr><td>Kurtosis Kₜ</td><td>7.718</td><td>3.603</td><td>4.468</td><td>6.641</td><td>7.970</td><td>8.786</td><td>10.480</td><td>11.885</td></tr><tr><td>Good shape pₜ</td><td>1.723</td><td>0.336</td><td>0.905</td><td>1.283</td><td>1.608</td><td>1.950</td><td>2.763</td><td>12.020</td></tr><tr><td>Bad shape nₜ</td><td>0.727</td><td>0.045</td><td>0.056</td><td>0.118</td><td>0.261</td><td>0.674</td><td>3.231</td><td>9.828</td></tr></tbody></table><h3>Notes</h3><ol><li>Optimizer message: Optimization terminated successfully</li><li>A point evaluated during the search had a higher log likelihood (-171.415) but did not end any local search, as at a density spike. It is in result.best_evaluated.</li><li>Standard errors were not computed: too close to a branch point for this finite-difference inference.</li><li>Kurtosis includes 3, the normal value. Moment quantiles describe variation over the sample, not parameter uncertainty.</li></ol></section></div>
```

:::::

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [15]:</div>
```

```python
results["egarch"].plot_moments(units="pp");
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/quarterly-inflation-notebook-15-0.png" alt="Plot from executed notebook cell 15: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

The EGARCH notes explain why its standard errors are missing: a few
innovations sit near a density spike, where finite-difference derivatives
are unreliable. Its point estimates are still the best endpoint of the
searches.

## 5. Analyze the Full BEGE paths

The plotting methods return Matplotlib figures. `plot_shapes` shows the
positive and negative shapes, `plot_volatility` the conditional volatility
against absolute innovations, and `plot_fit` the fitted mean and
standardized innovations.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [16]:</div>
```

```python
full = results["full"]
full.plot_shapes();
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/quarterly-inflation-notebook-16-0.png" alt="Plot from executed notebook cell 16: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [17]:</div>
```

```python
full.plot_volatility(units="pp");
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/quarterly-inflation-notebook-17-0.png" alt="Plot from executed notebook cell 17: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [18]:</div>
```

```python
full.plot_fit(units="pp");
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/quarterly-inflation-notebook-18-0.png" alt="Plot from executed notebook cell 18: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

`plot()` puts every path on one figure. Pass `start` and `end` to focus
on a subsample or `columns` to choose the panels.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [19]:</div>
```

```python
full.plot(units="pp");
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/quarterly-inflation-notebook-19-0.png" alt="Plot from executed notebook cell 19: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

The paths are also available as data, indexed by quarter:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [20]:</div>
```

```python
full.paths[["variance", "skewness", "kurtosis", "p", "n"]].tail().style.format("{:.3f}")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [20]:</div><div class="bege-nb-output"><style type="text/css">
</style>
<table id="T_479a5">
  <thead>
    <tr>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_479a5_level0_col0" class="col_heading level0 col0" >variance</th>
      <th id="T_479a5_level0_col1" class="col_heading level0 col1" >skewness</th>
      <th id="T_479a5_level0_col2" class="col_heading level0 col2" >kurtosis</th>
      <th id="T_479a5_level0_col3" class="col_heading level0 col3" >p</th>
      <th id="T_479a5_level0_col4" class="col_heading level0 col4" >n</th>
    </tr>
    <tr>
      <th class="index_name level0" >Date</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
      <th class="blank col4" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_479a5_level0_row0" class="row_heading level0 row0" >2025Q3</th>
      <td id="T_479a5_row0_col0" class="data row0 col0" >0.174</td>
      <td id="T_479a5_row0_col1" class="data row0 col1" >0.762</td>
      <td id="T_479a5_row0_col2" class="data row0 col2" >6.883</td>
      <td id="T_479a5_row0_col3" class="data row0 col3" >1.722</td>
      <td id="T_479a5_row0_col4" class="data row0 col4" >0.113</td>
    </tr>
    <tr>
      <th id="T_479a5_level0_row1" class="row_heading level0 row1" >2025Q4</th>
      <td id="T_479a5_row1_col0" class="data row1 col0" >0.167</td>
      <td id="T_479a5_row1_col1" class="data row1 col1" >0.859</td>
      <td id="T_479a5_row1_col2" class="data row1 col2" >6.902</td>
      <td id="T_479a5_row1_col3" class="data row1 col3" >1.701</td>
      <td id="T_479a5_row1_col4" class="data row1 col4" >0.094</td>
    </tr>
    <tr>
      <th id="T_479a5_level0_row2" class="row_heading level0 row2" >2026Q1</th>
      <td id="T_479a5_row2_col0" class="data row2 col0" >0.165</td>
      <td id="T_479a5_row2_col1" class="data row2 col1" >0.881</td>
      <td id="T_479a5_row2_col2" class="data row2 col2" >6.923</td>
      <td id="T_479a5_row2_col3" class="data row2 col3" >1.689</td>
      <td id="T_479a5_row2_col4" class="data row2 col4" >0.091</td>
    </tr>
    <tr>
      <th id="T_479a5_level0_row3" class="row_heading level0 row3" >2026Q2</th>
      <td id="T_479a5_row3_col0" class="data row3 col0" >0.315</td>
      <td id="T_479a5_row3_col1" class="data row3 col1" >-0.536</td>
      <td id="T_479a5_row3_col2" class="data row3 col2" >6.404</td>
      <td id="T_479a5_row3_col3" class="data row3 col3" >1.670</td>
      <td id="T_479a5_row3_col4" class="data row3 col4" >0.685</td>
    </tr>
    <tr>
      <th id="T_479a5_level0_row4" class="row_heading level0 row4" >2026Q3</th>
      <td id="T_479a5_row4_col0" class="data row4 col0" >0.226</td>
      <td id="T_479a5_row4_col1" class="data row4 col1" >-0.067</td>
      <td id="T_479a5_row4_col2" class="data row4 col2" >6.976</td>
      <td id="T_479a5_row4_col3" class="data row4 col3" >1.653</td>
      <td id="T_479a5_row4_col4" class="data row4 col4" >0.341</td>
    </tr>
  </tbody>
</table>
</div>
```

:::::

## Compare with the archived research estimates

The `Inflation_Dynamics` project estimated the same models with a
10,000-start search. `fix` evaluates a model at given coefficients, and
`fit(start_params=...)` starts a single local search from them:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [21]:</div>
```

```python
rows = {}
for name, result in results.items():
    archived = bg.datasets.archived_parameters(name, "ARX(1,1)")
    rows[name] = {
        "This fit (5 starts)": result.loglikelihood,
        "Archived estimate": result.model.fix(archived).loglikelihood,
        "Fit from archived start": result.model.fit(start_params=archived, cov_type=None).loglikelihood,
    }
pd.DataFrame(rows).T.style.format("{:.3f}")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [21]:</div><div class="bege-nb-output"><style type="text/css">
</style>
<table id="T_d74a8">
  <thead>
    <tr>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_d74a8_level0_col0" class="col_heading level0 col0" >This fit (5 starts)</th>
      <th id="T_d74a8_level0_col1" class="col_heading level0 col1" >Archived estimate</th>
      <th id="T_d74a8_level0_col2" class="col_heading level0 col2" >Fit from archived start</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_d74a8_level0_row0" class="row_heading level0 row0" >constant</th>
      <td id="T_d74a8_row0_col0" class="data row0 col0" >-191.397</td>
      <td id="T_d74a8_row0_col1" class="data row0 col1" >-191.397</td>
      <td id="T_d74a8_row0_col2" class="data row0 col2" >-191.397</td>
    </tr>
    <tr>
      <th id="T_d74a8_level0_row1" class="row_heading level0 row1" >badgood</th>
      <td id="T_d74a8_row1_col0" class="data row1 col0" >-177.472</td>
      <td id="T_d74a8_row1_col1" class="data row1 col1" >-176.457</td>
      <td id="T_d74a8_row1_col2" class="data row1 col2" >-176.457</td>
    </tr>
    <tr>
      <th id="T_d74a8_level0_row2" class="row_heading level0 row2" >inflationdeflation</th>
      <td id="T_d74a8_row2_col0" class="data row2 col0" >-176.252</td>
      <td id="T_d74a8_row2_col1" class="data row2 col1" >-176.297</td>
      <td id="T_d74a8_row2_col2" class="data row2 col2" >-176.252</td>
    </tr>
    <tr>
      <th id="T_d74a8_level0_row3" class="row_heading level0 row3" >full</th>
      <td id="T_d74a8_row3_col0" class="data row3 col0" >-171.620</td>
      <td id="T_d74a8_row3_col1" class="data row3 col1" >-171.587</td>
      <td id="T_d74a8_row3_col2" class="data row3 col2" >-171.579</td>
    </tr>
    <tr>
      <th id="T_d74a8_level0_row4" class="row_heading level0 row4" >egarch</th>
      <td id="T_d74a8_row4_col0" class="data row4 col0" >-171.435</td>
      <td id="T_d74a8_row4_col1" class="data row4 col1" >-167.342</td>
      <td id="T_d74a8_row4_col2" class="data row4 col2" >-167.230</td>
    </tr>
  </tbody>
</table>
</div>
```

:::::

The five-start fits match the archived estimate for Constant BEGE,
come within 0.05 of it for Full BEGE and InflationDeflation (above it for
InflationDeflation), and fall about one point short for BadGood. A local
search from an archived estimate returns to it or improves on it slightly.
For a final estimate, raise `n_starts` or compare several seeds.

The archived EGARCH estimate is about four points higher for another
reason. In 1986Q4 its shapes sum to less than one, where the density is
unbounded, and that quarter's innovation lies almost exactly at the spike:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [22]:</div>
```

```python
spike = results["egarch"].model.fix(bg.datasets.archived_parameters("egarch", "ARX(1,1)"))
print(f"smallest scaled distance to the spike: {spike.diagnostics['minimum_scaled_gap']:.1e}")
spike.paths.loc[["1986Q3", "1986Q4", "1987Q1"], ["residual", "p", "n", "log_density"]].style.format("{:.3f}")
```


```{raw} html
<div class="bege-nb-output"><pre>smallest scaled distance to the spike: 4.8e-08
</pre></div>
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [22]:</div><div class="bege-nb-output"><style type="text/css">
</style>
<table id="T_91f02">
  <thead>
    <tr>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_91f02_level0_col0" class="col_heading level0 col0" >residual</th>
      <th id="T_91f02_level0_col1" class="col_heading level0 col1" >p</th>
      <th id="T_91f02_level0_col2" class="col_heading level0 col2" >n</th>
      <th id="T_91f02_level0_col3" class="col_heading level0 col3" >log_density</th>
    </tr>
    <tr>
      <th class="index_name level0" >Date</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_91f02_level0_row0" class="row_heading level0 row0" >1986Q3</th>
      <td id="T_91f02_row0_col0" class="data row0 col0" >-0.140</td>
      <td id="T_91f02_row0_col1" class="data row0 col1" >0.216</td>
      <td id="T_91f02_row0_col2" class="data row0 col2" >0.962</td>
      <td id="T_91f02_row0_col3" class="data row0 col3" >-0.478</td>
    </tr>
    <tr>
      <th id="T_91f02_level0_row1" class="row_heading level0 row1" >1986Q4</th>
      <td id="T_91f02_row1_col0" class="data row1 col0" >0.174</td>
      <td id="T_91f02_row1_col1" class="data row1 col1" >0.257</td>
      <td id="T_91f02_row1_col2" class="data row1 col2" >0.582</td>
      <td id="T_91f02_row1_col3" class="data row1 col3" >4.086</td>
    </tr>
    <tr>
      <th id="T_91f02_level0_row2" class="row_heading level0 row2" >1987Q1</th>
      <td id="T_91f02_row2_col0" class="data row2 col0" >0.448</td>
      <td id="T_91f02_row2_col1" class="data row2 col1" >0.410</td>
      <td id="T_91f02_row2_col2" class="data row2 col2" >0.546</td>
      <td id="T_91f02_row2_col3" class="data row2 col3" >-1.251</td>
    </tr>
  </tbody>
</table>
</div>
```

:::::

A typical quarter contributes a log density near −0.7; 1986Q4
contributes 4.1. A routine search does not end at such a point, which is why
the EGARCH summary above notes a higher value seen during the search.

The research project's reference Full BEGE-GJR fit has an ARX(2,2) mean,
which adds a second inflation lag and lagged SPF. `exog_lags=1` adds the
lagged regressor, and the archived coefficients reproduce the research log
likelihood:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [23]:</div>
```

```python
arx22 = bg.BEGE(data, endog="Inflation", exog="SPF", lags=2, exog_lags=1,
                volatility="full", start="1969Q2")
reference = arx22.fix(bg.datasets.archived_parameters("full", "ARX(2,2)"))
print(arx22.equations()[0][1])
print(f"log likelihood {reference.loglikelihood:.5f}, AIC {reference.aic:.3f}, BIC {reference.bic:.3f}")
```


```{raw} html
<div class="bege-nb-output"><pre>Inflationₜ = c + ρ₁ Inflationₜ₋₁ + ρ₂ Inflationₜ₋₂ + φ₁ SPFₜ + φ₂ SPFₜ₋₁ + uₜ
log likelihood -168.96990, AIC 367.940, BIC 419.511
</pre></div>
```

:::::

## Save the results

Write coefficients, quarterly paths, summaries and diagnostics to an
`inflation-results` folder in the working directory.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [24]:</div>
```

```python
output = Path("inflation-results")
output.mkdir(exist_ok=True)
for name, result in results.items():
    result.parameter_table.to_csv(output / f"{name}_parameters.csv")
    result.paths.to_csv(output / f"{name}_paths.csv")
    (output / f"{name}_summary.html").write_text(result.summary().as_html())
    (output / f"{name}_summary.txt").write_text(str(result.summary()))
    (output / f"{name}_diagnostics.json").write_text(json.dumps(result.diagnostics, indent=2))
    figure = result.plot(units="pp")
    figure.savefig(output / f"{name}_paths.png", dpi=160)
    plt.close(figure)
comparison.to_csv(output / "comparison.csv")
data[["Inflation", "SPF"]].to_csv(output / "quarterly_inflation.csv", index_label="Date")
summary.to_csv(output / "data_summary.csv", index_label="Statistic")
settings = dict(specifications=names, mean="ARX(1,1)", method="slsqp", n_starts=5,
                seed=20261222, cov_type="robust", output="inflation-results")
(output / "run.json").write_text(json.dumps(settings, indent=2))
print(f"Saved {len(results)} models and {len(sample)} quarterly observations.")
```


```{raw} html
<div class="bege-nb-output"><pre>Saved 5 models and 230 quarterly observations.
</pre></div>
```

:::::

```{include} ../_includes/inflation-reference.md
```

## Downloads

- [Executed Jupyter notebook](../_static/examples/quarterly-inflation.ipynb)
- [Quarterly inflation data](../_static/examples/quarterly-inflation.csv)
- [Descriptive statistics](../_static/examples/quarterly-inflation-summary.csv)
- [All estimation results and paths](../_static/examples/inflation-results.zip)
- {download}`Command-line estimation script <../../examples/quarterly_inflation.py>`

The page follows the code-and-output presentation of the
[statsmodels worked examples](https://www.statsmodels.org/stable/examples/notebooks/generated/markov_autoregression.html).
All data, estimates and figures shown here come from the BEGE notebook.
