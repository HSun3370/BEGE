# 2. Inflation dynamics

This example estimates the five BEGE volatility processes on quarterly US
CPI inflation, 1969Q2 to 2026Q3. The Full BEGE-GJR model is worked through in
full; the other four are compared with it in one table of estimates, one
figure and one table of conditional moments. The
[user manual](../getting-started.md) uses the same data and explains each
step in detail. The data, the executed notebook and every result can be
downloaded at the end of the page.

## 1. Data

CPI inflation is the percentage change in seasonally adjusted all-items CPI
between quarter-end months, a quarterly rate (BLS, via
[FRED](https://fred.stlouisfed.org/series/CPIAUCSL)). The predictor is the
median GDP-deflator forecast of the
[Survey of Professional Forecasters](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/survey-of-professional-forecasters),
aligned with the quarter it forecasts. The bundled snapshot is the
2026-10-20 vintage; `presample=True` adds the two quarters before 1969Q2 that
the lags need.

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

plt.rcParams.update(bg.journal_rc())  # the style of the package's figures
data = bg.datasets.load_quarterly_inflation(presample=True)
sample = data.loc["1969Q2":, ["Inflation", "SPF"]]
summary = bg.describe(sample)
summary.round(3)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [1]:</div><div class="bege-nb-output"><div>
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
      <th>Obs.</th>
      <th>Mean</th>
      <th>Std. dev.</th>
      <th>Skewness</th>
      <th>Kurtosis</th>
      <th>AC(1)</th>
      <th>AC(1) of squares</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Inflation</th>
      <td>230</td>
      <td>0.978</td>
      <td>0.836</td>
      <td>0.407</td>
      <td>7.206</td>
      <td>0.589</td>
      <td>0.279</td>
    </tr>
    <tr>
      <th>SPF</th>
      <td>230</td>
      <td>0.821</td>
      <td>0.483</td>
      <td>1.449</td>
      <td>4.532</td>
      <td>0.970</td>
      <td>0.938</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [2]:</div>
```

```python
recessions = bg.datasets.nber_recessions()
fig = bg.plot_series(sample, units="pp per quarter", shade=recessions,
                     labels={"Inflation": "CPI inflation", "SPF": "SPF forecast"})
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/quarterly-inflation-notebook-2-0.png" alt="Plot from executed notebook cell 2: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

Inflation is positively skewed and fat-tailed, and its squares are
autocorrelated: the conditional distribution changes over time. Shaded
quarters are NBER recessions.

## 2. Five specifications

Every model has the ARX(1) mean
$\pi_t=c+\rho_1\pi_{t-1}+\phi_1\mathrm{SPF}_t+u_t$ and BEGE shocks $u_t$;
they differ in how the good- and bad-environment shapes $p_t$ and $n_t$
evolve ([Volatility dynamics](../models.md)).

| Model | `volatility=` | Shape dynamics | $k$ |
|---|---|---|---:|
| Full BEGE-GJR | `"full"` | both shapes respond to positive and to negative surprises | 13 |
| BEGE-EGARCH | `"egarch"` | log shapes respond to the size and sign of the standardized surprise | 13 |
| BadGood | `"badgood"` | each shape responds to the squared surprise | 11 |
| InflationDeflation | `"inflationdeflation"` | positive surprises move $p_t$, negative ones $n_t$ | 11 |
| Constant | `"constant"` | both shapes fixed | 7 |

BadGood, InflationDeflation and Constant are restrictions of the Full model;
BEGE-EGARCH is not nested in it.

## 3. Estimation

Each model is estimated by one call to `fit`: one optimization from random
starting values drawn with a fixed seed, followed by robust standard errors
([Estimation](../guide/estimate.md)). The likelihood can have several local
maxima, so a study would compare several seeds and keep the best; the
manual shows how.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [3]:</div>
```

```python
spec = dict(endog="Inflation", exog="SPF", lags=1, start="1969Q2")
names = {"Full": "full", "EGARCH": "egarch", "BadGood": "badgood",
         "InflationDeflation": "inflationdeflation", "Constant": "constant"}
results = {label: bg.BEGE(data, volatility=name, **spec).fit(seed=20261222)
           for label, name in names.items()}
```

:::::

## 4. The Full BEGE-GJR model

The summary gives the model in equations, the estimates with robust standard
errors, the fit statistics and the distribution of the conditional moments
over the sample.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [4]:</div>
```

```python
full = results["Full"]
full.summary()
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
</style><section class="bege-summary"><h2>BEGE model results: Inflation</h2><h3>Model specification</h3><div class="bege-spec"><div class="bege-spec-label">Mean</div><div><span class="math notranslate nohighlight">\(\displaystyle \mathrm{Inflation}_{t} = c + \rho_{1}\,\mathrm{Inflation}_{t-1} + \phi_{1}\,\mathrm{SPF}_{t} + u_t\)</span></div><div class="bege-spec-label">Innovation</div><div><span class="math notranslate nohighlight">\(\displaystyle u_t = \sigma_p\,(G_{p,t}-p_t) - \sigma_n\,(G_{n,t}-n_t),\quad G_{p,t}\sim\Gamma(p_t,1),\ G_{n,t}\sim\Gamma(n_t,1)\)</span></div><div class="bege-spec-label">Shapes</div><div><span class="math notranslate nohighlight">\(\displaystyle p_t = p_0 + \rho_p\,p_{t-1} + \frac{\phi_p^{+}(u_{t-1}^{+})^2 + \phi_p^{-}(u_{t-1}^{-})^2}{2\sigma_p^2}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle n_t = n_0 + \rho_n\,n_{t-1} + \frac{\phi_n^{+}(u_{t-1}^{+})^2 + \phi_n^{-}(u_{t-1}^{-})^2}{2\sigma_n^2}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle u_t^{+}=\max(u_t,0),\quad u_t^{-}=\min(u_t,0)\)</span></div><div class="bege-spec-label">Moments</div><div><span class="math notranslate nohighlight">\(\displaystyle V_t = p_t\sigma_p^2 + n_t\sigma_n^2\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle S_t = \frac{2\,(p_t\sigma_p^3 - n_t\sigma_n^3)}{V_t^{3/2}}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle K_t = 3 + \frac{6\,(p_t\sigma_p^4 + n_t\sigma_n^4)}{V_t^{2}}\)</span></div></div><h3>Mean model</h3><table><thead><tr><th></th><th>Variable</th><th>coef</th><th>std err</th><th>z</th><th>P&gt;|z|</th><th>[0.025</th><th>0.975]</th></tr></thead><tbody><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(c\)</span></td><td class="bege-term">Intercept</td><td>0.1147</td><td>0.0704</td><td>1.629</td><td>0.103</td><td>-0.0233</td><td>0.2527</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\rho_{1}\)</span></td><td class="bege-term"><span class="math notranslate nohighlight">\(\mathrm{Inflation}_{t-1}\)</span></td><td>0.1861</td><td>0.0764</td><td>2.436</td><td>0.015</td><td>0.0363</td><td>0.3359</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{1}\)</span></td><td class="bege-term"><span class="math notranslate nohighlight">\(\mathrm{SPF}_{t}\)</span></td><td>0.7848</td><td>0.0978</td><td>8.024</td><td>0.000</td><td>0.5931</td><td>0.9765</td></tr></tbody></table><h3>Volatility model</h3><table><thead><tr><th></th><th>Description</th><th>coef</th><th>std err</th><th>z</th><th>P&gt;|z|</th><th>[0.025</th><th>0.975]</th></tr></thead><tbody><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(p_{0}\)</span></td><td class="bege-term">Good shape: intercept</td><td>0.8454</td><td>0.6492</td><td>1.302</td><td>0.193</td><td>-0.4271</td><td>2.1179</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(n_{0}\)</span></td><td class="bege-term">Bad shape: intercept</td><td>0.0335</td><td>0.0397</td><td>0.843</td><td>0.399</td><td>-0.0444</td><td>0.1113</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\rho_{p}\)</span></td><td class="bege-term">Good shape: persistence</td><td>0.6880</td><td>0.2094</td><td>3.286</td><td>0.001</td><td>0.2776</td><td>1.0984</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\rho_{n}\)</span></td><td class="bege-term">Bad shape: persistence</td><td>0.4011</td><td>0.1173</td><td>3.419</td><td>0.001</td><td>0.1711</td><td>0.6310</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{p}^{+}\)</span></td><td class="bege-term">Good shape: loading, u &gt; 0</td><td>0.1112</td><td>0.1193</td><td>0.932</td><td>0.351</td><td>-0.1227</td><td>0.3451</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{p}^{-}\)</span></td><td class="bege-term">Good shape: loading, u ≤ 0</td><td>0.0230</td><td>0.0615</td><td>0.374</td><td>0.708</td><td>-0.0975</td><td>0.1435</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{n}^{+}\)</span></td><td class="bege-term">Bad shape: loading, u &gt; 0</td><td>1.0802</td><td>0.1712</td><td>6.309</td><td>0.000</td><td>0.7446</td><td>1.4158</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{n}^{-}\)</span></td><td class="bege-term">Bad shape: loading, u ≤ 0</td><td>0.0798</td><td>0.1162</td><td>0.686</td><td>0.492</td><td>-0.1480</td><td>0.3076</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\sigma_{p}\)</span></td><td class="bege-term">Good-environment scale</td><td>0.2201</td><td>0.0564</td><td>3.901</td><td>0.000</td><td>0.1095</td><td>0.3306</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\sigma_{n}\)</span></td><td class="bege-term">Bad-environment scale</td><td>0.5514</td><td>0.1849</td><td>2.982</td><td>0.003</td><td>0.1890</td><td>0.9138</td></tr></tbody></table><h3>Estimation</h3><table class="bege-stats"><tbody><tr><td>Dep. variable</td><td>Inflation</td><td>Log likelihood</td><td>-172.913</td></tr><tr><td>Mean model</td><td>ARX(1)</td><td>AIC</td><td>371.825</td></tr><tr><td>Volatility model</td><td>Full BEGE</td><td>BIC</td><td>416.520</td></tr><tr><td>Distribution</td><td>BEGE</td><td>HQIC</td><td>389.854</td></tr><tr><td>Method</td><td>Maximum likelihood</td><td>Df model</td><td>13</td></tr><tr><td>Optimizer</td><td>SLSQP</td><td>Converged</td><td>Yes</td></tr><tr><td>Sample</td><td>1969Q2 – 2026Q3</td><td>Local searches</td><td>1 (best: #1)</td></tr><tr><td>Frequency</td><td>Quarterly</td><td>Screened starts</td><td>260</td></tr><tr><td>No. observations</td><td>230</td><td>Random seed</td><td>20261222</td></tr><tr><td>Covariance</td><td>Robust (sandwich)</td><td>Time</td><td>2.69 s</td></tr></tbody></table><h3>Conditional moments over the sample</h3><table><thead><tr><th></th><th>Mean</th><th>Min</th><th>5%</th><th>25%</th><th>Median</th><th>75%</th><th>95%</th><th>Max</th></tr></thead><tbody><tr><td>Variance Vₜ</td><td>0.387</td><td>0.151</td><td>0.155</td><td>0.171</td><td>0.224</td><td>0.399</td><td>1.172</td><td>2.679</td></tr><tr><td>Volatility √Vₜ</td><td>0.574</td><td>0.388</td><td>0.393</td><td>0.414</td><td>0.473</td><td>0.632</td><td>1.083</td><td>1.637</td></tr><tr><td>Skewness Sₜ</td><td>-0.0971</td><td>-0.8776</td><td>-0.7831</td><td>-0.5640</td><td>-0.0966</td><td>0.3723</td><td>0.6052</td><td>0.6684</td></tr><tr><td>Kurtosis Kₜ</td><td>5.933</td><td>3.595</td><td>4.210</td><td>5.702</td><td>6.194</td><td>6.393</td><td>6.701</td><td>6.874</td></tr><tr><td>Good shape pₜ</td><td>3.597</td><td>2.747</td><td>2.768</td><td>2.890</td><td>3.120</td><td>3.709</td><td>6.339</td><td>8.738</td></tr><tr><td>Bad shape nₜ</td><td>0.701</td><td>0.058</td><td>0.067</td><td>0.103</td><td>0.230</td><td>0.670</td><td>2.791</td><td>7.582</td></tr></tbody></table><h3>Notes</h3><ol><li>Optimizer message: Optimization terminated successfully</li><li>Standard errors use the robust sandwich covariance from numerical scores and Hessian.</li><li>Kurtosis includes 3, the normal value. Moment quantiles describe variation over the sample, not parameter uncertainty.</li></ol></section></div>
```

:::::

The SPF forecast carries most of the conditional mean ($\phi_1=0.78$).
In the shapes one loading stands out: an inflationary surprise raises the
bad-environment shape ($\phi_n^+=1.08$, standard error 0.17), so the next
quarter's distribution has more variance and more downside risk. The other
loadings are small and imprecise. This search ends at the local maximum that
most seeds reach, $-172.91$; the manual's [Estimation](../guide/estimate.md)
step shows a higher one, $-171.62$, which differs mainly in the dynamics of
the good-environment shape.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [5]:</div>
```

```python
fig = full.plot(units="pp", shade=recessions)
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/quarterly-inflation-notebook-5-0.png" alt="Plot from executed notebook cell 5: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

The variance peaks in 1974, 1979–80, 2005–06 and 2021–22, after large
inflationary surprises, and the skewness turns negative at the same time:
in the tenth of quarters with the highest variance it lies between −0.76 and
−0.53, while in other quarters it averages zero. High inflation
uncertainty comes with downside risk.

## 5. Comparing the five models

### Estimates

`bg.compare_estimates` sets the estimates side by side, standard errors in
parentheses; the symbols are those of the summaries above. `print` gives
text and `.as_latex()` a table for a paper.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [6]:</div>
```

```python
estimates = bg.compare_estimates(results, descriptions=False)
estimates
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [6]:</div><div class="bege-nb-output"><style>
.bege-compare{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;max-width:100%;overflow-x:auto;color:inherit;line-height:1.35}
.bege-compare table{border-collapse:collapse;border-top:1.5px solid currentColor;border-bottom:1.5px solid currentColor;font-variant-numeric:tabular-nums lining-nums;margin:.2rem 0 .3rem}
.bege-compare caption{caption-side:top;text-align:left;font-weight:600;padding:0 0 .45rem}
.bege-compare th,.bege-compare td{padding:.1rem .75rem;text-align:right;white-space:nowrap;border:0;vertical-align:baseline}
.bege-compare thead th{border-bottom:1px solid #8a9a9a;font-weight:600;padding:.4rem .75rem .3rem}
.bege-compare thead th:first-child,.bege-compare td.bege-symbol,.bege-compare td.bege-term{text-align:left}
.bege-compare td.bege-term{opacity:.72;padding-left:0}
.bege-compare tr.bege-group td{text-align:left;font-style:italic;font-weight:600;opacity:.75;padding:.65rem .75rem .12rem}
.bege-compare tr.bege-se td{font-size:.86em;opacity:.68;padding-bottom:.32rem}
.bege-compare tr.bege-first-stat td{border-top:1px solid #8a9a9a;padding-top:.35rem}
.bege-compare tr.bege-stat td:first-child{text-align:left}
.bege-compare tr:last-child td{padding-bottom:.35rem}
.bege-compare p.bege-note{font-size:.8em;opacity:.75;margin:.3rem 0 0;white-space:normal;max-width:46rem}
</style><div class="bege-compare"><table><thead><tr><th></th><th>Full</th><th>EGARCH</th><th>BadGood</th><th>InflationDeflation</th><th>Constant</th></tr></thead><tbody><tr class="bege-group"><td colspan="6">Mean</td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(c\)</span></td><td>0.115</td><td>0.127</td><td>0.133</td><td>0.136</td><td>0.117</td></tr><tr class="bege-se"><td></td><td>(0.070)</td><td>(—)</td><td>(0.102)</td><td>(0.150)</td><td>(0.092)</td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(\rho_{1}\)</span></td><td>0.186</td><td>0.141</td><td>0.196</td><td>0.251</td><td>0.296</td></tr><tr class="bege-se"><td></td><td>(0.076)</td><td>(—)</td><td>(0.102)</td><td>(0.210)</td><td>(0.112)</td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{1}\)</span></td><td>0.785</td><td>0.801</td><td>0.746</td><td>0.670</td><td>0.696</td></tr><tr class="bege-se"><td></td><td>(0.098)</td><td>(—)</td><td>(0.127)</td><td>(0.366)</td><td>(0.143)</td></tr><tr class="bege-group"><td colspan="6">Good shape <span class="math notranslate nohighlight">\(p_t\)</span></td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(\bar{p}\)</span></td><td></td><td></td><td></td><td></td><td>1.367</td></tr><tr class="bege-se"><td></td><td></td><td></td><td></td><td></td><td>(0.448)</td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(p_{0}\)</span></td><td>0.845</td><td></td><td>0.703</td><td>2.661</td><td></td></tr><tr class="bege-se"><td></td><td>(0.649)</td><td></td><td>(0.329)</td><td>(5.194)</td><td></td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(\rho_{p}\)</span></td><td>0.688</td><td></td><td>0.594</td><td>0.445</td><td></td></tr><tr class="bege-se"><td></td><td>(0.209)</td><td></td><td>(0.171)</td><td>(0.348)</td><td></td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{p}\)</span></td><td></td><td></td><td>0.115</td><td></td><td></td></tr><tr class="bege-se"><td></td><td></td><td></td><td>(0.138)</td><td></td><td></td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{p}^{+}\)</span></td><td>0.111</td><td></td><td></td><td>0.811</td><td></td></tr><tr class="bege-se"><td></td><td>(0.119)</td><td></td><td></td><td>(0.863)</td><td></td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{p}^{-}\)</span></td><td>0.023</td><td></td><td></td><td></td><td></td></tr><tr class="bege-se"><td></td><td>(0.061)</td><td></td><td></td><td></td><td></td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(\omega_{p}\)</span></td><td></td><td>0.501</td><td></td><td></td><td></td></tr><tr class="bege-se"><td></td><td></td><td>(—)</td><td></td><td></td><td></td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(\beta_{p}\)</span></td><td></td><td>0.000</td><td></td><td></td><td></td></tr><tr class="bege-se"><td></td><td></td><td>(—)</td><td></td><td></td><td></td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(\alpha_{p}\)</span></td><td></td><td>0.000</td><td></td><td></td><td></td></tr><tr class="bege-se"><td></td><td></td><td>(—)</td><td></td><td></td><td></td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(\gamma_{p}\)</span></td><td></td><td>−0.404</td><td></td><td></td><td></td></tr><tr class="bege-se"><td></td><td></td><td>(—)</td><td></td><td></td><td></td></tr><tr class="bege-group"><td colspan="6">Bad shape <span class="math notranslate nohighlight">\(n_t\)</span></td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(\bar{n}\)</span></td><td></td><td></td><td></td><td></td><td>0.678</td></tr><tr class="bege-se"><td></td><td></td><td></td><td></td><td></td><td>(0.262)</td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(n_{0}\)</span></td><td>0.033</td><td></td><td>0.131</td><td>0.065</td><td></td></tr><tr class="bege-se"><td></td><td>(0.040)</td><td></td><td>(0.075)</td><td>(0.124)</td><td></td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(\rho_{n}\)</span></td><td>0.401</td><td></td><td>0.259</td><td>0.033</td><td></td></tr><tr class="bege-se"><td></td><td>(0.117)</td><td></td><td>(0.099)</td><td>(0.055)</td><td></td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{n}\)</span></td><td></td><td></td><td>0.686</td><td></td><td></td></tr><tr class="bege-se"><td></td><td></td><td></td><td>(0.094)</td><td></td><td></td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{n}^{+}\)</span></td><td>1.080</td><td></td><td></td><td></td><td></td></tr><tr class="bege-se"><td></td><td>(0.171)</td><td></td><td></td><td></td><td></td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{n}^{-}\)</span></td><td>0.080</td><td></td><td></td><td>1.018</td><td></td></tr><tr class="bege-se"><td></td><td>(0.116)</td><td></td><td></td><td>(1.026)</td><td></td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(\omega_{n}\)</span></td><td></td><td>−0.118</td><td></td><td></td><td></td></tr><tr class="bege-se"><td></td><td></td><td>(—)</td><td></td><td></td><td></td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(\beta_{n}\)</span></td><td></td><td>0.832</td><td></td><td></td><td></td></tr><tr class="bege-se"><td></td><td></td><td>(—)</td><td></td><td></td><td></td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(\alpha_{n}\)</span></td><td></td><td>0.714</td><td></td><td></td><td></td></tr><tr class="bege-se"><td></td><td></td><td>(—)</td><td></td><td></td><td></td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(\gamma_{n}\)</span></td><td></td><td>0.405</td><td></td><td></td><td></td></tr><tr class="bege-se"><td></td><td></td><td>(—)</td><td></td><td></td><td></td></tr><tr class="bege-group"><td colspan="6">Scales</td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(\sigma_{p}\)</span></td><td>0.220</td><td>0.299</td><td>0.269</td><td>0.154</td><td>0.383</td></tr><tr class="bege-se"><td></td><td>(0.056)</td><td>(—)</td><td>(0.063)</td><td>(0.119)</td><td>(0.087)</td></tr><tr class="bege-estimate"><td class="bege-symbol"><span class="math notranslate nohighlight">\(\sigma_{n}\)</span></td><td>0.551</td><td>0.698</td><td>0.458</td><td>0.857</td><td>0.491</td></tr><tr class="bege-se"><td></td><td>(0.185)</td><td>(—)</td><td>(0.211)</td><td>(0.609)</td><td>(0.154)</td></tr><tr class="bege-stat bege-first-stat"><td colspan="1">Log likelihood</td><td>−172.913</td><td><strong>−171.412</strong></td><td>−178.794</td><td>−176.252</td><td>−192.888</td></tr><tr class="bege-stat"><td colspan="1">Parameters</td><td>13</td><td>13</td><td>11</td><td>11</td><td>7</td></tr><tr class="bege-stat"><td colspan="1">AIC</td><td>371.825</td><td><strong>368.825</strong></td><td>379.588</td><td>374.503</td><td>399.776</td></tr><tr class="bege-stat"><td colspan="1">BIC</td><td>416.520</td><td>413.520</td><td>417.407</td><td><strong>412.322</strong></td><td>423.842</td></tr><tr class="bege-stat"><td colspan="1">Observations</td><td>230</td><td>230</td><td>230</td><td>230</td><td>230</td></tr></tbody></table><p class="bege-note">Robust (sandwich) standard errors in parentheses.</p><p class="bege-note">A dash marks a standard error that was withheld; the model&#x27;s summary gives the reason.</p><p class="bege-note">Bold: the highest log likelihood and the lowest information criteria.</p></div></div>
```

:::::

The mean coefficients are similar across models. The shape processes
differ in form but agree on the main fact: surprises raise downside risk.
In the Full model an inflationary surprise raises $n_t$; BadGood, which
cannot tell the sign, puts a large loading on the squared surprise for
$n_t$ (0.69) and a small one for $p_t$; InflationDeflation lets
disinflationary surprises raise $n_t$ ($\phi_n^-=1.02$). BEGE-EGARCH has the
highest log likelihood and the lowest AIC; its standard errors are
withheld because the fit sits next to a density spike (see its summary).
BIC prefers InflationDeflation, and the Constant model is last on every
criterion.

### Conditional moments

`bg.plot_comparison` draws the conditional variance, skewness and kurtosis
of every model in one figure, and `bg.compare_moments` summarizes their
distribution over the sample.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [7]:</div>
```

```python
fig = bg.plot_comparison(results, units="pp", shade=recessions)
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/quarterly-inflation-notebook-7-0.png" alt="Plot from executed notebook cell 7: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [8]:</div>
```

```python
moments = bg.compare_moments(results)
moments.style.format("{:.2f}")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [8]:</div><div class="bege-nb-output"><style type="text/css">
</style>
<table id="T_223a0">
  <thead>
    <tr>
      <th class="blank" >&nbsp;</th>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_223a0_level0_col0" class="col_heading level0 col0" >Full</th>
      <th id="T_223a0_level0_col1" class="col_heading level0 col1" >EGARCH</th>
      <th id="T_223a0_level0_col2" class="col_heading level0 col2" >BadGood</th>
      <th id="T_223a0_level0_col3" class="col_heading level0 col3" >InflationDeflation</th>
      <th id="T_223a0_level0_col4" class="col_heading level0 col4" >Constant</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_223a0_level0_row0" class="row_heading level0 row0" rowspan="4">Variance Vₜ</th>
      <th id="T_223a0_level1_row0" class="row_heading level1 row0" >Mean</th>
      <td id="T_223a0_row0_col0" class="data row0 col0" >0.39</td>
      <td id="T_223a0_row0_col1" class="data row0 col1" >0.51</td>
      <td id="T_223a0_row0_col2" class="data row0 col2" >0.40</td>
      <td id="T_223a0_row0_col3" class="data row0 col3" >0.41</td>
      <td id="T_223a0_row0_col4" class="data row0 col4" >0.36</td>
    </tr>
    <tr>
      <th id="T_223a0_level1_row1" class="row_heading level1 row1" >5%</th>
      <td id="T_223a0_row1_col0" class="data row1 col0" >0.15</td>
      <td id="T_223a0_row1_col1" class="data row1 col1" >0.18</td>
      <td id="T_223a0_row1_col2" class="data row1 col2" >0.17</td>
      <td id="T_223a0_row1_col3" class="data row1 col3" >0.17</td>
      <td id="T_223a0_row1_col4" class="data row1 col4" >0.36</td>
    </tr>
    <tr>
      <th id="T_223a0_level1_row2" class="row_heading level1 row2" >Median</th>
      <td id="T_223a0_row2_col0" class="data row2 col0" >0.22</td>
      <td id="T_223a0_row2_col1" class="data row2 col1" >0.30</td>
      <td id="T_223a0_row2_col2" class="data row2 col2" >0.26</td>
      <td id="T_223a0_row2_col3" class="data row2 col3" >0.25</td>
      <td id="T_223a0_row2_col4" class="data row2 col4" >0.36</td>
    </tr>
    <tr>
      <th id="T_223a0_level1_row3" class="row_heading level1 row3" >95%</th>
      <td id="T_223a0_row3_col0" class="data row3 col0" >1.17</td>
      <td id="T_223a0_row3_col1" class="data row3 col1" >1.83</td>
      <td id="T_223a0_row3_col2" class="data row3 col2" >1.10</td>
      <td id="T_223a0_row3_col3" class="data row3 col3" >1.08</td>
      <td id="T_223a0_row3_col4" class="data row3 col4" >0.36</td>
    </tr>
    <tr>
      <th id="T_223a0_level0_row4" class="row_heading level0 row4" rowspan="4">Skewness Sₜ</th>
      <th id="T_223a0_level1_row4" class="row_heading level1 row4" >Mean</th>
      <td id="T_223a0_row4_col0" class="data row4 col0" >-0.10</td>
      <td id="T_223a0_row4_col1" class="data row4 col1" >-0.46</td>
      <td id="T_223a0_row4_col2" class="data row4 col2" >-0.06</td>
      <td id="T_223a0_row4_col3" class="data row4 col3" >-0.59</td>
      <td id="T_223a0_row4_col4" class="data row4 col4" >-0.03</td>
    </tr>
    <tr>
      <th id="T_223a0_level1_row5" class="row_heading level1 row5" >5%</th>
      <td id="T_223a0_row5_col0" class="data row5 col0" >-0.78</td>
      <td id="T_223a0_row5_col1" class="data row5 col1" >-1.39</td>
      <td id="T_223a0_row5_col2" class="data row5 col2" >-0.53</td>
      <td id="T_223a0_row5_col3" class="data row5 col3" >-1.56</td>
      <td id="T_223a0_row5_col4" class="data row5 col4" >-0.03</td>
    </tr>
    <tr>
      <th id="T_223a0_level1_row6" class="row_heading level1 row6" >Median</th>
      <td id="T_223a0_row6_col0" class="data row6 col0" >-0.10</td>
      <td id="T_223a0_row6_col1" class="data row6 col1" >-0.60</td>
      <td id="T_223a0_row6_col2" class="data row6 col2" >-0.07</td>
      <td id="T_223a0_row6_col3" class="data row6 col3" >-0.58</td>
      <td id="T_223a0_row6_col4" class="data row6 col4" >-0.03</td>
    </tr>
    <tr>
      <th id="T_223a0_level1_row7" class="row_heading level1 row7" >95%</th>
      <td id="T_223a0_row7_col0" class="data row7 col0" >0.61</td>
      <td id="T_223a0_row7_col1" class="data row7 col1" >0.70</td>
      <td id="T_223a0_row7_col2" class="data row7 col2" >0.44</td>
      <td id="T_223a0_row7_col3" class="data row7 col3" >0.20</td>
      <td id="T_223a0_row7_col4" class="data row7 col4" >-0.03</td>
    </tr>
    <tr>
      <th id="T_223a0_level0_row8" class="row_heading level0 row8" rowspan="4">Kurtosis Kₜ</th>
      <th id="T_223a0_level1_row8" class="row_heading level1 row8" >Mean</th>
      <td id="T_223a0_row8_col0" class="data row8 col0" >5.93</td>
      <td id="T_223a0_row8_col1" class="data row8 col1" >7.76</td>
      <td id="T_223a0_row8_col2" class="data row8 col2" >5.71</td>
      <td id="T_223a0_row8_col3" class="data row8 col3" >8.47</td>
      <td id="T_223a0_row8_col4" class="data row8 col4" >6.12</td>
    </tr>
    <tr>
      <th id="T_223a0_level1_row9" class="row_heading level1 row9" >5%</th>
      <td id="T_223a0_row9_col0" class="data row9 col0" >4.21</td>
      <td id="T_223a0_row9_col1" class="data row9 col1" >4.47</td>
      <td id="T_223a0_row9_col2" class="data row9 col2" >3.94</td>
      <td id="T_223a0_row9_col3" class="data row9 col3" >3.50</td>
      <td id="T_223a0_row9_col4" class="data row9 col4" >6.12</td>
    </tr>
    <tr>
      <th id="T_223a0_level1_row10" class="row_heading level1 row10" >Median</th>
      <td id="T_223a0_row10_col0" class="data row10 col0" >6.19</td>
      <td id="T_223a0_row10_col1" class="data row10 col1" >8.02</td>
      <td id="T_223a0_row10_col2" class="data row10 col2" >5.95</td>
      <td id="T_223a0_row10_col3" class="data row10 col3" >8.97</td>
      <td id="T_223a0_row10_col4" class="data row10 col4" >6.12</td>
    </tr>
    <tr>
      <th id="T_223a0_level1_row11" class="row_heading level1 row11" >95%</th>
      <td id="T_223a0_row11_col0" class="data row11 col0" >6.70</td>
      <td id="T_223a0_row11_col1" class="data row11 col1" >10.57</td>
      <td id="T_223a0_row11_col2" class="data row11 col2" >6.68</td>
      <td id="T_223a0_row11_col3" class="data row11 col3" >12.51</td>
      <td id="T_223a0_row11_col4" class="data row11 col4" >6.12</td>
    </tr>
  </tbody>
</table>
</div>
```

:::::

The variance paths nearly coincide: every model with time-varying shapes
finds the same calm and volatile periods. The models disagree about the
shape of the distribution. Full and BadGood keep the kurtosis between about
4 and 7 and the skewness mostly between −0.8 and 0.6. BEGE-EGARCH and
InflationDeflation have fatter tails (median kurtosis 8 to 9) and mostly
negative skewness (median −0.6). The Constant model has one distribution for
every quarter. Conclusions about the variance are robust to the
specification; conclusions about skewness and tails depend on it.

## 6. The archived research estimates

The research project estimated the same models with a 10,000-start search.
`fix` evaluates a model at given coefficients, and `fit(start_params=...)`
runs one local search from them:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [9]:</div>
```

```python
rows = {}
for label, name in names.items():
    model, archived = results[label].model, bg.datasets.archived_parameters(name, "ARX(1,1)")
    rows[label] = {
        "This fit": results[label].llf,
        "Archived estimate": model.fix(archived).llf,
        "Search from archived": model.fit(start_params=archived, cov_type=None).llf,
    }
pd.DataFrame(rows).T.style.format("{:.3f}")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [9]:</div><div class="bege-nb-output"><style type="text/css">
</style>
<table id="T_41c4b">
  <thead>
    <tr>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_41c4b_level0_col0" class="col_heading level0 col0" >This fit</th>
      <th id="T_41c4b_level0_col1" class="col_heading level0 col1" >Archived estimate</th>
      <th id="T_41c4b_level0_col2" class="col_heading level0 col2" >Search from archived</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_41c4b_level0_row0" class="row_heading level0 row0" >Full</th>
      <td id="T_41c4b_row0_col0" class="data row0 col0" >-172.913</td>
      <td id="T_41c4b_row0_col1" class="data row0 col1" >-171.587</td>
      <td id="T_41c4b_row0_col2" class="data row0 col2" >-171.579</td>
    </tr>
    <tr>
      <th id="T_41c4b_level0_row1" class="row_heading level0 row1" >EGARCH</th>
      <td id="T_41c4b_row1_col0" class="data row1 col0" >-171.412</td>
      <td id="T_41c4b_row1_col1" class="data row1 col1" >-167.342</td>
      <td id="T_41c4b_row1_col2" class="data row1 col2" >-166.696</td>
    </tr>
    <tr>
      <th id="T_41c4b_level0_row2" class="row_heading level0 row2" >BadGood</th>
      <td id="T_41c4b_row2_col0" class="data row2 col0" >-178.794</td>
      <td id="T_41c4b_row2_col1" class="data row2 col1" >-176.457</td>
      <td id="T_41c4b_row2_col2" class="data row2 col2" >-176.457</td>
    </tr>
    <tr>
      <th id="T_41c4b_level0_row3" class="row_heading level0 row3" >InflationDeflation</th>
      <td id="T_41c4b_row3_col0" class="data row3 col0" >-176.252</td>
      <td id="T_41c4b_row3_col1" class="data row3 col1" >-176.297</td>
      <td id="T_41c4b_row3_col2" class="data row3 col2" >-176.252</td>
    </tr>
    <tr>
      <th id="T_41c4b_level0_row4" class="row_heading level0 row4" >Constant</th>
      <td id="T_41c4b_row4_col0" class="data row4 col0" >-192.888</td>
      <td id="T_41c4b_row4_col1" class="data row4 col1" >-191.397</td>
      <td id="T_41c4b_row4_col2" class="data row4 col2" >-191.397</td>
    </tr>
  </tbody>
</table>
</div>
```

:::::

For Full, BadGood and the Constant model the archived estimates are higher
than this page's single fits, by 1.3, 2.3 and 1.5, and a local search from
them returns to them or climbs slightly. For InflationDeflation the single
fit is slightly higher than the archive. The archived EGARCH estimate is
about four points higher for another reason: in 1986Q4 its shapes sum to
less than one, where the density is unbounded, and that quarter's shock lies
almost exactly at the spike; a search from it climbs further up the spike.
One fit per model is a first look. A study searches each model over several
seeds, as the manual shows, or starts from the best values known.

## 7. Save the results

Write the coefficients, quarterly paths, summaries and the comparison tables
to an `inflation-results` folder.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [10]:</div>
```

```python
output = Path("inflation-results")
output.mkdir(exist_ok=True)
for label, name in names.items():
    result = results[label]
    result.parameter_table.to_csv(output / f"{name}_parameters.csv")
    result.paths.to_csv(output / f"{name}_paths.csv")
    (output / f"{name}_summary.html").write_text(result.summary().as_html())
    (output / f"{name}_summary.txt").write_text(str(result.summary()))
    (output / f"{name}_diagnostics.json").write_text(json.dumps(result.diagnostics, indent=2))
pd.concat({"Estimate": estimates.estimates, "Std. error": estimates.std_errors},
          axis=1).to_csv(output / "estimates.csv")
(output / "estimates.tex").write_text(estimates.as_latex())
(output / "estimates.txt").write_text(str(estimates))
estimates.statistics.to_csv(output / "comparison.csv")
moments.to_csv(output / "moments.csv")
fig.savefig(output / "moments_comparison.pdf")
data[["Inflation", "SPF"]].to_csv(output / "quarterly_inflation.csv", index_label="Date")
summary.to_csv(output / "data_summary.csv", index_label="Series")
settings = dict(specifications=list(names.values()), mean="ARX(1,1)", method="slsqp",
                seed=20261222, cov_type="robust")
(output / "run.json").write_text(json.dumps(settings, indent=2))
print(f"Saved {len(results)} models and {len(sample)} quarters.")
```


```{raw} html
<div class="bege-nb-output"><pre>Saved 5 models and 230 quarters.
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
