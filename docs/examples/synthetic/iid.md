# iid BEGE

With constant shape parameters and a zero mean, BEGE observations are
independent draws from one BEGE density. This page evaluates that density,
draws a sample from known parameters, estimates the four parameters by
maximum likelihood and compares the estimates with the truth. A simulation
study then repeats the estimation on 100 samples of up to 100,000
observations.

The true parameters are $p=2$, $n=1.5$, $\sigma_p=0.5$ and $\sigma_n=0.75$
throughout. $T$ is the number of observations, distinct from the
bad-environment shape $n$. The package's constant-shape model calls $p$ and
$n$ `p_bar` and `n_bar`.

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

BLUE, ORANGE, GRAY, MUTED, GRID, INK = "#257de0", "#f47230", "#8f8f8f", "#666666", "#e7e7e7", "#191919"
DASHED = (0, (6, 4))
plt.rcParams.update(bg.journal_rc())  # the package's figure style: serif type, open axes
plt.rcParams["figure.dpi"] = 110

# Parameter names as symbols: Unicode for tables, Matplotlib mathtext for figures.
SYMBOL = {"p_bar": "p", "n_bar": "n", "c": "c", "p0": "p₀", "n0": "n₀",
          "rho_p": "ρₚ", "rho_n": "ρₙ", "phi_p_plus": "φₚ⁺", "phi_p_minus": "φₚ⁻",
          "phi_n_plus": "φₙ⁺", "phi_n_minus": "φₙ⁻", "sigma_p": "σₚ", "sigma_n": "σₙ"}
TEX = {"p_bar": "$p$", "n_bar": "$n$", "c": "$c$", "p0": "$p_0$", "n0": "$n_0$",
       "rho_p": r"$\rho_p$", "rho_n": r"$\rho_n$", "phi_p_plus": r"$\phi_p^{+}$",
       "phi_p_minus": r"$\phi_p^{-}$", "phi_n_plus": r"$\phi_n^{+}$",
       "phi_n_minus": r"$\phi_n^{-}$", "sigma_p": r"$\sigma_p$", "sigma_n": r"$\sigma_n$"}


def table(frame, digits=3, caption=None, label=None):
    """Show a DataFrame with fixed decimals, minus signs and thousands separators.

    ``digits`` is one number or a dict by column; ``label`` names the index
    column, which is otherwise hidden.
    """
    def number(value, places):
        if isinstance(value, (str, bool, np.bool_)):
            return value
        if pd.isna(value):
            return "–"
        if isinstance(value, (int, np.integer)):
            return f"{value:,}"
        text = f"{value:,.{places}f}"
        return text.lstrip("-") if float(text.replace(",", "")) == 0 else text.replace("-", "−")

    if label is not None:
        frame = frame.rename_axis(label).reset_index()
    styler = frame.style.hide(axis="index")
    if label is not None and not pd.api.types.is_numeric_dtype(frame[label]):
        styler = styler.set_table_styles([{"selector": "td.col0, th.col0",
                                           "props": "text-align: left"}])
    for column in frame.columns:
        places = digits.get(column, 3) if isinstance(digits, dict) else digits
        styler = styler.format(lambda v, d=places: number(v, d), subset=[column])
    styler = styler.format_index(
        lambda c: f"{c:,}" if isinstance(c, (int, np.integer)) else c, axis=1)
    return styler.set_caption(caption) if caption else styler

truth = dict(p=2.0, n=1.5, sigma_p=0.5, sigma_n=0.75)
```

:::::

## Evaluate the density

Let $G_p\sim\Gamma(p,1)$ and $G_n\sim\Gamma(n,1)$ be independent. The BEGE
shock is

$$u=\sigma_p(G_p-p)-\sigma_n(G_n-n),$$

with mean zero and variance $p\sigma_p^2+n\sigma_n^2$; the
[BEGE density](../../density.md) page defines it in full. `bg.bege_pdf`
evaluates the density at any points, `bg.bege_logpdf` its logarithm (use it
for likelihoods), and `bg.bege_moments` the moments. None of them needs a
model. To see the whole curve, and how it changes with each parameter, use
the [interactive PDF explorer](../../density.md#interactive-pdf-explorer).

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [2]:</div>
```

```python
points = np.array([-3.0, -1.5, 0.0, 1.5, 3.0])
table(pd.DataFrame({"Shock u": points, "Density": bg.bege_pdf(points, **truth),
                    "Log density": bg.bege_logpdf(points, **truth)}),
      digits=4, caption="The true density at five points")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [2]:</div><div class="bege-nb-output"><style type="text/css">
</style>
<table id="T_ef0c6">
  <caption>The true density at five points</caption>
  <thead>
    <tr>
      <th id="T_ef0c6_level0_col0" class="col_heading level0 col0" >Shock u</th>
      <th id="T_ef0c6_level0_col1" class="col_heading level0 col1" >Density</th>
      <th id="T_ef0c6_level0_col2" class="col_heading level0 col2" >Log density</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td id="T_ef0c6_row0_col0" class="data row0 col0" >−3.0000</td>
      <td id="T_ef0c6_row0_col1" class="data row0 col1" >0.0187</td>
      <td id="T_ef0c6_row0_col2" class="data row0 col2" >−3.9800</td>
    </tr>
    <tr>
      <td id="T_ef0c6_row1_col0" class="data row1 col0" >−1.5000</td>
      <td id="T_ef0c6_row1_col1" class="data row1 col1" >0.1064</td>
      <td id="T_ef0c6_row1_col2" class="data row1 col2" >−2.2403</td>
    </tr>
    <tr>
      <td id="T_ef0c6_row2_col0" class="data row2 col0" >0.0000</td>
      <td id="T_ef0c6_row2_col1" class="data row2 col1" >0.4333</td>
      <td id="T_ef0c6_row2_col2" class="data row2 col2" >−0.8362</td>
    </tr>
    <tr>
      <td id="T_ef0c6_row3_col0" class="data row3 col0" >1.5000</td>
      <td id="T_ef0c6_row3_col1" class="data row3 col1" >0.1181</td>
      <td id="T_ef0c6_row3_col2" class="data row3 col2" >−2.1366</td>
    </tr>
    <tr>
      <td id="T_ef0c6_row4_col0" class="data row4 col0" >3.0000</td>
      <td id="T_ef0c6_row4_col1" class="data row4 col1" >0.0107</td>
      <td id="T_ef0c6_row4_col2" class="data row4 col2" >−4.5367</td>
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
moments = bg.bege_moments(**truth)
table(pd.DataFrame([moments])[["variance", "volatility", "skewness", "kurtosis"]].rename(
          columns={"variance": "Variance", "volatility": "Standard deviation",
                   "skewness": "Skewness", "kurtosis": "Kurtosis"}),
      digits=4, caption="Moments of the true density; kurtosis includes the normal value of 3")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [3]:</div><div class="bege-nb-output"><style type="text/css">
</style>
<table id="T_770b1">
  <caption>Moments of the true density; kurtosis includes the normal value of 3</caption>
  <thead>
    <tr>
      <th id="T_770b1_level0_col0" class="col_heading level0 col0" >Variance</th>
      <th id="T_770b1_level0_col1" class="col_heading level0 col1" >Standard deviation</th>
      <th id="T_770b1_level0_col2" class="col_heading level0 col2" >Skewness</th>
      <th id="T_770b1_level0_col3" class="col_heading level0 col3" >Kurtosis</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td id="T_770b1_row0_col0" class="data row0 col0" >1.3438</td>
      <td id="T_770b1_row0_col1" class="data row0 col1" >1.1592</td>
      <td id="T_770b1_row0_col2" class="data row0 col2" >−0.4915</td>
      <td id="T_770b1_row0_col3" class="data row0 col3" >4.9924</td>
    </tr>
  </tbody>
</table>
</div>
```

:::::

## How the density is evaluated

Define $x=u+p\sigma_p-n\sigma_n$. This is the difference between the two
nonnegative gamma amounts $\sigma_pG_p$ and $\sigma_nG_n$, and its sign
determines the branch of the analytical density. With $g(v;k,s)$ the gamma
density with shape $k$ and scale $s$, the BEGE density is the convolution

$$f(u)=\int_{\max(0,-x)}^\infty g(v+x;p,\sigma_p)\,g(v;n,\sigma_n)\,dv .$$

For example, take $p=2$, $n=1$, $\sigma_p=0.5$, $\sigma_n=0.25$ and
$u=-0.25$, so $x=-0.25+2(0.50)-1(0.25)=0.50$, on the positive branch. If the
bad-environment amount is $v$, the good-environment amount must be
$v+0.50$. Multiplying their densities and integrating gives

$$f(-0.25)=\int_0^\infty 16e^{-1}(v+0.50)e^{-6v}\,dv=\frac{16}{9e}.$$

The package returns the same value:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [4]:</div>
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

For general shapes the implementation evaluates the
[Tricomi-function representation](../../density.md#positive-and-negative-branches)
of each branch on the log scale. It selects a small-argument series, an
expansion or a recurrence, and falls back to a rescaled positive integral for
observations none of them resolves. A `DensityRouteTracker` counts the route
accepted for each observation. The counts are diagnostics; they do not
certify the accuracy of every finite value.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [5]:</div>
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
density** with respect to the shock and the four parameters. A model's score
also needs the derivatives of its mean and shape recursions.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [6]:</div>
```

```python
log_density, partials = bg.bege_logpdf_with_partials([-0.25, 0.2], 2.1, 1.0, 0.50, 0.25)
table(pd.DataFrame(partials, columns=["∂/∂u", "∂/∂p", "∂/∂n", "∂/∂σₚ", "∂/∂σₙ"],
                   index=["−0.25", "0.20"]),
      digits=6, label="Shock u",
      caption="Derivatives of log f at p = 2.1, n = 1, σₚ = 0.5, σₙ = 0.25")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [6]:</div><div class="bege-nb-output"><style type="text/css">
#T_f7bd2 td.col0 {
  text-align: left;
}
#T_f7bd2  th.col0 {
  text-align: left;
}
</style>
<table id="T_f7bd2">
  <caption>Derivatives of log f at p = 2.1, n = 1, σₚ = 0.5, σₙ = 0.25</caption>
  <thead>
    <tr>
      <th id="T_f7bd2_level0_col0" class="col_heading level0 col0" >Shock u</th>
      <th id="T_f7bd2_level0_col1" class="col_heading level0 col1" >∂/∂u</th>
      <th id="T_f7bd2_level0_col2" class="col_heading level0 col2" >∂/∂p</th>
      <th id="T_f7bd2_level0_col3" class="col_heading level0 col3" >∂/∂n</th>
      <th id="T_f7bd2_level0_col4" class="col_heading level0 col4" >∂/∂σₚ</th>
      <th id="T_f7bd2_level0_col5" class="col_heading level0 col5" >∂/∂σₙ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td id="T_f7bd2_row0_col0" class="data row0 col0" >−0.25</td>
      <td id="T_f7bd2_row0_col1" class="data row0 col1" >−0.472334</td>
      <td id="T_f7bd2_row0_col2" class="data row0 col2" >−0.331961</td>
      <td id="T_f7bd2_row0_col3" class="data row0 col3" >−0.030047</td>
      <td id="T_f7bd2_row0_col4" class="data row0 col4" >−2.152045</td>
      <td id="T_f7bd2_row0_col5" class="data row0 col5" >−0.168244</td>
    </tr>
    <tr>
      <td id="T_f7bd2_row1_col0" class="data row1 col0" >0.20</td>
      <td id="T_f7bd2_row1_col1" class="data row1 col1" >−1.058887</td>
      <td id="T_f7bd2_row1_col2" class="data row1 col2" >−0.155990</td>
      <td id="T_f7bd2_row1_col3" class="data row1 col3" >0.017162</td>
      <td id="T_f7bd2_row1_col4" class="data row1 col4" >−1.651071</td>
      <td id="T_f7bd2_row1_col5" class="data row1 col5" >0.149253</td>
    </tr>
  </tbody>
</table>
</div>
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
<div class="bege-nb-prompt">In [7]:</div>
```

```python
T = 5000
y = bg.bege_rvs(**truth, size=T, random_state=np.random.default_rng(42))
table(pd.DataFrame({
    "True density": [0.0, moments["variance"], moments["skewness"], moments["kurtosis"]],
    "Sample": [y.mean(), y.var(ddof=1), pd.Series(y).skew(), pd.Series(y).kurt() + 3],
}, index=["Mean", "Variance", "Skewness", "Kurtosis"]), digits=4, label="Moment",
      caption=f"Sample moments of {T:,} draws")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [7]:</div><div class="bege-nb-output"><style type="text/css">
#T_9f9ce td.col0 {
  text-align: left;
}
#T_9f9ce  th.col0 {
  text-align: left;
}
</style>
<table id="T_9f9ce">
  <caption>Sample moments of 5,000 draws</caption>
  <thead>
    <tr>
      <th id="T_9f9ce_level0_col0" class="col_heading level0 col0" >Moment</th>
      <th id="T_9f9ce_level0_col1" class="col_heading level0 col1" >True density</th>
      <th id="T_9f9ce_level0_col2" class="col_heading level0 col2" >Sample</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td id="T_9f9ce_row0_col0" class="data row0 col0" >Mean</td>
      <td id="T_9f9ce_row0_col1" class="data row0 col1" >0.0000</td>
      <td id="T_9f9ce_row0_col2" class="data row0 col2" >−0.0167</td>
    </tr>
    <tr>
      <td id="T_9f9ce_row1_col0" class="data row1 col0" >Variance</td>
      <td id="T_9f9ce_row1_col1" class="data row1 col1" >1.3438</td>
      <td id="T_9f9ce_row1_col2" class="data row1 col2" >1.3789</td>
    </tr>
    <tr>
      <td id="T_9f9ce_row2_col0" class="data row2 col0" >Skewness</td>
      <td id="T_9f9ce_row2_col1" class="data row2 col1" >−0.4915</td>
      <td id="T_9f9ce_row2_col2" class="data row2 col2" >−0.6002</td>
    </tr>
    <tr>
      <td id="T_9f9ce_row3_col0" class="data row3 col0" >Kurtosis</td>
      <td id="T_9f9ce_row3_col1" class="data row3 col1" >4.9924</td>
      <td id="T_9f9ce_row3_col2" class="data row3 col2" >4.8866</td>
    </tr>
  </tbody>
</table>
</div>
```

:::::

## Estimate and compare with the truth

`mean="zero"` fixes the known mean at zero and `volatility="constant"` keeps
both shapes constant, so the model has exactly the four density parameters.
`fit` screens random feasible starting values and starts a local search
from the best of them; `n_starts=5` runs five searches from the five best
and keeps the best endpoint. Robust standard errors follow.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [8]:</div>
```

```python
model = bg.BEGE(y, mean="zero", volatility="constant")
result = model.fit(seed=20261222, n_starts=5)
result.summary()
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
</style><section class="bege-summary"><h2>BEGE model results: y</h2><h3>Model specification</h3><div class="bege-spec"><div class="bege-spec-label">Mean</div><div><span class="math notranslate nohighlight">\(\displaystyle y_{t} = u_t\)</span></div><div class="bege-spec-label">Innovation</div><div><span class="math notranslate nohighlight">\(\displaystyle u_t = \sigma_p\,(G_{p,t}-p_t) - \sigma_n\,(G_{n,t}-n_t),\quad G_{p,t}\sim\Gamma(p_t,1),\ G_{n,t}\sim\Gamma(n_t,1)\)</span></div><div class="bege-spec-label">Shapes</div><div><span class="math notranslate nohighlight">\(\displaystyle p_t = \bar{p},\quad n_t = \bar{n}\)</span></div><div class="bege-spec-label">Moments</div><div><span class="math notranslate nohighlight">\(\displaystyle V_t = p_t\sigma_p^2 + n_t\sigma_n^2\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle S_t = \frac{2\,(p_t\sigma_p^3 - n_t\sigma_n^3)}{V_t^{3/2}}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle K_t = 3 + \frac{6\,(p_t\sigma_p^4 + n_t\sigma_n^4)}{V_t^{2}}\)</span></div></div><h3>Volatility model</h3><table><thead><tr><th></th><th>Description</th><th>coef</th><th>std err</th><th>z</th><th>P&gt;|z|</th><th>[0.025</th><th>0.975]</th></tr></thead><tbody><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\bar{p}\)</span></td><td class="bege-term">Good shape: level</td><td>2.0178</td><td>0.6598</td><td>3.058</td><td>0.002</td><td>0.7246</td><td>3.3110</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\bar{n}\)</span></td><td class="bege-term">Bad shape: level</td><td>1.4334</td><td>0.2682</td><td>5.344</td><td>0.000</td><td>0.9077</td><td>1.9592</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\sigma_{p}\)</span></td><td class="bege-term">Good-environment scale</td><td>0.4848</td><td>0.0677</td><td>7.156</td><td>0.000</td><td>0.3520</td><td>0.6176</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\sigma_{n}\)</span></td><td class="bege-term">Bad-environment scale</td><td>0.7913</td><td>0.0680</td><td>11.631</td><td>0.000</td><td>0.6579</td><td>0.9246</td></tr></tbody></table><h3>Estimation</h3><table class="bege-stats"><tbody><tr><td>Dep. variable</td><td>y</td><td>Log likelihood</td><td>-7669.048</td></tr><tr><td>Mean model</td><td>Zero</td><td>AIC</td><td>15346.095</td></tr><tr><td>Volatility model</td><td>Constant BEGE</td><td>BIC</td><td>15372.164</td></tr><tr><td>Distribution</td><td>BEGE</td><td>HQIC</td><td>15355.232</td></tr><tr><td>Method</td><td>Maximum likelihood</td><td>Df model</td><td>4</td></tr><tr><td>Optimizer</td><td>SLSQP</td><td>Converged</td><td>Yes</td></tr><tr><td>Sample</td><td>0 – 4999</td><td>Local searches</td><td>5 (best: #1)</td></tr><tr><td>Frequency</td><td>None</td><td>Screened starts</td><td>100</td></tr><tr><td>No. observations</td><td>5000</td><td>Random seed</td><td>20261222</td></tr><tr><td>Covariance</td><td>Robust (sandwich)</td><td>Time</td><td>84.71 s</td></tr></tbody></table><h3>Conditional moments over the sample</h3><table><thead><tr><th></th><th>Mean</th><th>Min</th><th>5%</th><th>25%</th><th>Median</th><th>75%</th><th>95%</th><th>Max</th></tr></thead><tbody><tr><td>Variance Vₜ</td><td>1.372</td><td>1.372</td><td>1.372</td><td>1.372</td><td>1.372</td><td>1.372</td><td>1.372</td><td>1.372</td></tr><tr><td>Volatility √Vₜ</td><td>1.171</td><td>1.171</td><td>1.171</td><td>1.171</td><td>1.171</td><td>1.171</td><td>1.171</td><td>1.171</td></tr><tr><td>Skewness Sₜ</td><td>-0.5978</td><td>-0.5978</td><td>-0.5978</td><td>-0.5978</td><td>-0.5978</td><td>-0.5978</td><td>-0.5978</td><td>-0.5978</td></tr><tr><td>Kurtosis Kₜ</td><td>5.147</td><td>5.147</td><td>5.147</td><td>5.147</td><td>5.147</td><td>5.147</td><td>5.147</td><td>5.147</td></tr><tr><td>Good shape pₜ</td><td>2.018</td><td>2.018</td><td>2.018</td><td>2.018</td><td>2.018</td><td>2.018</td><td>2.018</td><td>2.018</td></tr><tr><td>Bad shape nₜ</td><td>1.433</td><td>1.433</td><td>1.433</td><td>1.433</td><td>1.433</td><td>1.433</td><td>1.433</td><td>1.433</td></tr></tbody></table><h3>Notes</h3><ol><li>Optimizer message: Optimization terminated successfully</li><li>Standard errors use the robust sandwich covariance from numerical scores and Hessian.</li><li>Kurtosis includes 3, the normal value. Moment quantiles describe variation over the sample, not parameter uncertainty.</li></ol></section></div>
```

:::::

Compare each estimate with its true value. The error divided by its
standard error should look like a standard normal draw.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [9]:</div>
```

```python
true = pd.Series([truth[k] for k in ("p", "n", "sigma_p", "sigma_n")], index=model.parameter_names)
comparison = pd.DataFrame({"True": true, "Estimate": result.params,
                           "Std. error": result.parameter_table["Std. error"]})
comparison["Error"] = comparison["Estimate"] - comparison["True"]
comparison["Error / s.e."] = comparison["Error"] / comparison["Std. error"]
print(f"log likelihood: {result.loglikelihood:,.2f} at the estimate, "
      f"{model.fix(true).loglikelihood:,.2f} at the truth")
table(comparison.rename(index=SYMBOL), digits={"Error / s.e.": 2}, label="Parameter")
```


```{raw} html
<div class="bege-nb-output"><pre>log likelihood: -7,669.05 at the estimate, -7,671.29 at the truth
</pre></div>
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [9]:</div><div class="bege-nb-output"><style type="text/css">
#T_017b6 td.col0 {
  text-align: left;
}
#T_017b6  th.col0 {
  text-align: left;
}
</style>
<table id="T_017b6">
  <thead>
    <tr>
      <th id="T_017b6_level0_col0" class="col_heading level0 col0" >Parameter</th>
      <th id="T_017b6_level0_col1" class="col_heading level0 col1" >True</th>
      <th id="T_017b6_level0_col2" class="col_heading level0 col2" >Estimate</th>
      <th id="T_017b6_level0_col3" class="col_heading level0 col3" >Std. error</th>
      <th id="T_017b6_level0_col4" class="col_heading level0 col4" >Error</th>
      <th id="T_017b6_level0_col5" class="col_heading level0 col5" >Error / s.e.</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td id="T_017b6_row0_col0" class="data row0 col0" >p</td>
      <td id="T_017b6_row0_col1" class="data row0 col1" >2.000</td>
      <td id="T_017b6_row0_col2" class="data row0 col2" >2.018</td>
      <td id="T_017b6_row0_col3" class="data row0 col3" >0.660</td>
      <td id="T_017b6_row0_col4" class="data row0 col4" >0.018</td>
      <td id="T_017b6_row0_col5" class="data row0 col5" >0.03</td>
    </tr>
    <tr>
      <td id="T_017b6_row1_col0" class="data row1 col0" >n</td>
      <td id="T_017b6_row1_col1" class="data row1 col1" >1.500</td>
      <td id="T_017b6_row1_col2" class="data row1 col2" >1.433</td>
      <td id="T_017b6_row1_col3" class="data row1 col3" >0.268</td>
      <td id="T_017b6_row1_col4" class="data row1 col4" >−0.067</td>
      <td id="T_017b6_row1_col5" class="data row1 col5" >−0.25</td>
    </tr>
    <tr>
      <td id="T_017b6_row2_col0" class="data row2 col0" >σₚ</td>
      <td id="T_017b6_row2_col1" class="data row2 col1" >0.500</td>
      <td id="T_017b6_row2_col2" class="data row2 col2" >0.485</td>
      <td id="T_017b6_row2_col3" class="data row2 col3" >0.068</td>
      <td id="T_017b6_row2_col4" class="data row2 col4" >−0.015</td>
      <td id="T_017b6_row2_col5" class="data row2 col5" >−0.22</td>
    </tr>
    <tr>
      <td id="T_017b6_row3_col0" class="data row3 col0" >σₙ</td>
      <td id="T_017b6_row3_col1" class="data row3 col1" >0.750</td>
      <td id="T_017b6_row3_col2" class="data row3 col2" >0.791</td>
      <td id="T_017b6_row3_col3" class="data row3 col3" >0.068</td>
      <td id="T_017b6_row3_col4" class="data row3 col4" >0.041</td>
      <td id="T_017b6_row3_col5" class="data row3 col5" >0.61</td>
    </tr>
  </tbody>
</table>
</div>
```

:::::

The estimates also imply the moments of the shock. The table compares them
with the moments of the true density and of the sample:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [10]:</div>
```

```python
estimated = dict(zip(["p", "n", "sigma_p", "sigma_n"], result.params))
implied = pd.DataFrame({"True parameters": bg.bege_moments(**truth),
                        "Estimates": bg.bege_moments(**estimated)})
implied = implied.loc[["variance", "skewness", "kurtosis"]]
implied["Sample"] = [y.var(ddof=1), pd.Series(y).skew(), pd.Series(y).kurt() + 3]
table(implied.rename(index=str.capitalize), digits=4, label="Moment",
      caption="Moments implied by the true and the estimated parameters, and sample moments")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [10]:</div><div class="bege-nb-output"><style type="text/css">
#T_9c386 td.col0 {
  text-align: left;
}
#T_9c386  th.col0 {
  text-align: left;
}
</style>
<table id="T_9c386">
  <caption>Moments implied by the true and the estimated parameters, and sample moments</caption>
  <thead>
    <tr>
      <th id="T_9c386_level0_col0" class="col_heading level0 col0" >Moment</th>
      <th id="T_9c386_level0_col1" class="col_heading level0 col1" >True parameters</th>
      <th id="T_9c386_level0_col2" class="col_heading level0 col2" >Estimates</th>
      <th id="T_9c386_level0_col3" class="col_heading level0 col3" >Sample</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td id="T_9c386_row0_col0" class="data row0 col0" >Variance</td>
      <td id="T_9c386_row0_col1" class="data row0 col1" >1.3438</td>
      <td id="T_9c386_row0_col2" class="data row0 col2" >1.3717</td>
      <td id="T_9c386_row0_col3" class="data row0 col3" >1.3789</td>
    </tr>
    <tr>
      <td id="T_9c386_row1_col0" class="data row1 col0" >Skewness</td>
      <td id="T_9c386_row1_col1" class="data row1 col1" >−0.4915</td>
      <td id="T_9c386_row1_col2" class="data row1 col2" >−0.5978</td>
      <td id="T_9c386_row1_col3" class="data row1 col3" >−0.6002</td>
    </tr>
    <tr>
      <td id="T_9c386_row2_col0" class="data row2 col0" >Kurtosis</td>
      <td id="T_9c386_row2_col1" class="data row2 col1" >4.9924</td>
      <td id="T_9c386_row2_col2" class="data row2 col2" >5.1472</td>
      <td id="T_9c386_row2_col3" class="data row2 col3" >4.8866</td>
    </tr>
  </tbody>
</table>
</div>
```

:::::

## Recovery as T grows

One sample says little about how close the estimates get on average. The
saved simulation study repeats the estimation on **100 replications**. Each
replication draws one long sample with its own seed and estimates the model
on its first T observations for every T in 250, 500, 1,000, 2,000, 5,000, 10,000, 20,000, 50,000 and 100,000, so within a
replication the samples are nested. Every fit is the `fit` call shown
above, with five local searches (`n_starts=5`) from screened random starts
and robust standard errors. The true values are never used as starting values.

The study is `examples/recovery_study.py`; this command reruns it, one
replication per core, and resumes if interrupted:

```bash
python examples/recovery_study.py iid --jobs 10
```

The cell below reads the saved results, which are included in the download
bundle at the end of the page.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [11]:</div>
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
print(f"{len(runs.replication.unique())} replications, T = {', '.join(f'{t:,}' for t in sizes)}, "
      f"base seed {settings['seed']}")
```


```{raw} html
<div class="bege-nb-output"><pre>100 replications, T = 250, 500, 1,000, 2,000, 5,000, 10,000, 20,000, 50,000, 100,000, base seed 20261222
</pre></div>
```

:::::

### Did every search find the maximum?

The maximized log likelihood can never be below the log likelihood at the
true parameters, which are one feasible point. A fit that ends below it
stopped at a lower local maximum, so the study records both and would rerun
such a replication with ten local searches (`--n-starts 10`). Here every
fit ended above the truth, so none was rerun.

The column "With s.e." counts fits that report robust standard errors. The
package declines to compute them when an estimate sits on the boundary of
the parameter space, which is common in small samples, or when an observation
lies within $10^{-5}$ conditional volatilities of the density's branch
point $x=0$, where finite differences are unreliable. The chance of the
latter grows with T.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [12]:</div>
```

```python
check = runs.assign(at_least_truth=runs.loglik >= runs.loglik_at_truth).groupby("nobs").agg(
    replications=("replication", "size"),
    converged=("converged", "sum"),
    standard_errors=("standard_errors", "sum"),
    at_least_truth=("at_least_truth", "sum"),
    starts=("n_starts", "max"),
    seconds=("seconds", "mean"),
)
check.columns = ["Fits", "Converged", "With s.e.", "≥ truth", "Searches", "Time (s)"]
table(check, digits=0, label="T",
      caption="Fits per sample size: converged, with standard errors, at or above "
              "the log likelihood at the truth; local searches and mean time per fit")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [12]:</div><div class="bege-nb-output"><style type="text/css">
</style>
<table id="T_83ab6">
  <caption>Fits per sample size: converged, with standard errors, at or above the log likelihood at the truth; local searches and mean time per fit</caption>
  <thead>
    <tr>
      <th id="T_83ab6_level0_col0" class="col_heading level0 col0" >T</th>
      <th id="T_83ab6_level0_col1" class="col_heading level0 col1" >Fits</th>
      <th id="T_83ab6_level0_col2" class="col_heading level0 col2" >Converged</th>
      <th id="T_83ab6_level0_col3" class="col_heading level0 col3" >With s.e.</th>
      <th id="T_83ab6_level0_col4" class="col_heading level0 col4" >≥ truth</th>
      <th id="T_83ab6_level0_col5" class="col_heading level0 col5" >Searches</th>
      <th id="T_83ab6_level0_col6" class="col_heading level0 col6" >Time (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td id="T_83ab6_row0_col0" class="data row0 col0" >250</td>
      <td id="T_83ab6_row0_col1" class="data row0 col1" >100</td>
      <td id="T_83ab6_row0_col2" class="data row0 col2" >100</td>
      <td id="T_83ab6_row0_col3" class="data row0 col3" >92</td>
      <td id="T_83ab6_row0_col4" class="data row0 col4" >100</td>
      <td id="T_83ab6_row0_col5" class="data row0 col5" >5</td>
      <td id="T_83ab6_row0_col6" class="data row0 col6" >7</td>
    </tr>
    <tr>
      <td id="T_83ab6_row1_col0" class="data row1 col0" >500</td>
      <td id="T_83ab6_row1_col1" class="data row1 col1" >100</td>
      <td id="T_83ab6_row1_col2" class="data row1 col2" >100</td>
      <td id="T_83ab6_row1_col3" class="data row1 col3" >98</td>
      <td id="T_83ab6_row1_col4" class="data row1 col4" >100</td>
      <td id="T_83ab6_row1_col5" class="data row1 col5" >5</td>
      <td id="T_83ab6_row1_col6" class="data row1 col6" >10</td>
    </tr>
    <tr>
      <td id="T_83ab6_row2_col0" class="data row2 col0" >1,000</td>
      <td id="T_83ab6_row2_col1" class="data row2 col1" >100</td>
      <td id="T_83ab6_row2_col2" class="data row2 col2" >100</td>
      <td id="T_83ab6_row2_col3" class="data row2 col3" >99</td>
      <td id="T_83ab6_row2_col4" class="data row2 col4" >100</td>
      <td id="T_83ab6_row2_col5" class="data row2 col5" >5</td>
      <td id="T_83ab6_row2_col6" class="data row2 col6" >20</td>
    </tr>
    <tr>
      <td id="T_83ab6_row3_col0" class="data row3 col0" >2,000</td>
      <td id="T_83ab6_row3_col1" class="data row3 col1" >100</td>
      <td id="T_83ab6_row3_col2" class="data row3 col2" >100</td>
      <td id="T_83ab6_row3_col3" class="data row3 col3" >97</td>
      <td id="T_83ab6_row3_col4" class="data row3 col4" >100</td>
      <td id="T_83ab6_row3_col5" class="data row3 col5" >5</td>
      <td id="T_83ab6_row3_col6" class="data row3 col6" >42</td>
    </tr>
    <tr>
      <td id="T_83ab6_row4_col0" class="data row4 col0" >5,000</td>
      <td id="T_83ab6_row4_col1" class="data row4 col1" >100</td>
      <td id="T_83ab6_row4_col2" class="data row4 col2" >100</td>
      <td id="T_83ab6_row4_col3" class="data row4 col3" >95</td>
      <td id="T_83ab6_row4_col4" class="data row4 col4" >100</td>
      <td id="T_83ab6_row4_col5" class="data row4 col5" >5</td>
      <td id="T_83ab6_row4_col6" class="data row4 col6" >101</td>
    </tr>
    <tr>
      <td id="T_83ab6_row5_col0" class="data row5 col0" >10,000</td>
      <td id="T_83ab6_row5_col1" class="data row5 col1" >100</td>
      <td id="T_83ab6_row5_col2" class="data row5 col2" >100</td>
      <td id="T_83ab6_row5_col3" class="data row5 col3" >91</td>
      <td id="T_83ab6_row5_col4" class="data row5 col4" >100</td>
      <td id="T_83ab6_row5_col5" class="data row5 col5" >5</td>
      <td id="T_83ab6_row5_col6" class="data row5 col6" >229</td>
    </tr>
    <tr>
      <td id="T_83ab6_row6_col0" class="data row6 col0" >20,000</td>
      <td id="T_83ab6_row6_col1" class="data row6 col1" >100</td>
      <td id="T_83ab6_row6_col2" class="data row6 col2" >100</td>
      <td id="T_83ab6_row6_col3" class="data row6 col3" >81</td>
      <td id="T_83ab6_row6_col4" class="data row6 col4" >100</td>
      <td id="T_83ab6_row6_col5" class="data row6 col5" >5</td>
      <td id="T_83ab6_row6_col6" class="data row6 col6" >465</td>
    </tr>
    <tr>
      <td id="T_83ab6_row7_col0" class="data row7 col0" >50,000</td>
      <td id="T_83ab6_row7_col1" class="data row7 col1" >100</td>
      <td id="T_83ab6_row7_col2" class="data row7 col2" >100</td>
      <td id="T_83ab6_row7_col3" class="data row7 col3" >54</td>
      <td id="T_83ab6_row7_col4" class="data row7 col4" >100</td>
      <td id="T_83ab6_row7_col5" class="data row7 col5" >5</td>
      <td id="T_83ab6_row7_col6" class="data row7 col6" >1,252</td>
    </tr>
    <tr>
      <td id="T_83ab6_row8_col0" class="data row8 col0" >100,000</td>
      <td id="T_83ab6_row8_col1" class="data row8 col1" >100</td>
      <td id="T_83ab6_row8_col2" class="data row8 col2" >100</td>
      <td id="T_83ab6_row8_col3" class="data row8 col3" >41</td>
      <td id="T_83ab6_row8_col4" class="data row8 col4" >100</td>
      <td id="T_83ab6_row8_col5" class="data row8 col5" >5</td>
      <td id="T_83ab6_row8_col6" class="data row8 col6" >2,323</td>
    </tr>
  </tbody>
</table>
</div>
```

:::::

### Estimates against T

Each thin gray line follows one replication as its sample grows. The blue
line is the median across replications, the shaded bands contain the middle
90% and the middle 50% of the estimates at each T, and the dashed line is
the true value. The horizontal axis is logarithmic. The vertical axis covers
the 90% band, so a few small-sample paths leave the panel.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [13]:</div>
```

```python
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator


def size_axis(ax):
    """Logarithmic T axis with a tick at every sample size."""
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{t // 1000}k" if t >= 1000 else str(t) for t in sizes])
    ax.xaxis.set_minor_locator(NullLocator())


def finish(fig, axes, ncols):
    """Label the bottom axes, hide unused panels and add one legend."""
    for ax in axes[-1]:
        ax.set_xlabel("Observations T")
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=ncols)


nrows = -(-len(names) // 2)
paths_alpha = 0.6 if runs.replication.nunique() <= 20 else 0.15
fig, axes = plt.subplots(nrows, 2, figsize=(9.5, 2.3 * nrows + 0.4),
                         layout="constrained", sharex=True)
for ax, name in zip(axes.ravel(), names):
    wide = estimates[estimates.parameter == name].pivot(
        index="replication", columns="nobs", values="estimate")
    band = wide.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    for _, path in wide.iterrows():
        ax.plot(sizes, path, color=GRAY, lw=0.6, alpha=paths_alpha)
    ax.fill_between(sizes, band.loc[0.05], band.loc[0.95], color=BLUE, alpha=0.16, lw=0,
                    label="Middle 90%")
    ax.fill_between(sizes, band.loc[0.25], band.loc[0.75], color=BLUE, alpha=0.30, lw=0,
                    label="Middle 50%")
    ax.plot(sizes, band.loc[0.5], color=BLUE, lw=1.6, marker="o", ms=3.5, label="Median estimate")
    true_value = settings["truth"][name]
    ax.axhline(true_value, color=MUTED, lw=1.1, ls=DASHED, label="True value")
    low = min(band.loc[0.05].min(), true_value)
    high = max(band.loc[0.95].max(), true_value)
    ax.set_ylim(low - 0.08 * (high - low), high + 0.08 * (high - low))
    ax.set_title(TEX[name], loc="left")
    size_axis(ax)
finish(fig, axes, 4)
plt.show()
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../../_static/examples/synthetic-iid-notebook-13-0.png" alt="Plot from executed notebook cell 13: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

### Bias and RMSE

Bias is the mean error across the replications and RMSE the root mean
squared error. If the estimator is consistent at the usual rate, RMSE falls
roughly like $T^{-1/2}$: by half each time T quadruples. The dashed
reference lines have that slope and pass through the RMSE at the largest T.
The shaded band is a 90% bootstrap interval for the RMSE, from resampling
the replications.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [14]:</div>
```

```python
bias = summary.pivot(index="parameter", columns="nobs", values="bias").loc[names]
table(bias.rename(index=SYMBOL), label="Parameter",
      caption="Bias (mean estimate minus true value), by sample size T")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [14]:</div><div class="bege-nb-output"><style type="text/css">
#T_d4eff td.col0 {
  text-align: left;
}
#T_d4eff  th.col0 {
  text-align: left;
}
</style>
<table id="T_d4eff">
  <caption>Bias (mean estimate minus true value), by sample size T</caption>
  <thead>
    <tr>
      <th id="T_d4eff_level0_col0" class="col_heading level0 col0" >Parameter</th>
      <th id="T_d4eff_level0_col1" class="col_heading level0 col1" >250</th>
      <th id="T_d4eff_level0_col2" class="col_heading level0 col2" >500</th>
      <th id="T_d4eff_level0_col3" class="col_heading level0 col3" >1,000</th>
      <th id="T_d4eff_level0_col4" class="col_heading level0 col4" >2,000</th>
      <th id="T_d4eff_level0_col5" class="col_heading level0 col5" >5,000</th>
      <th id="T_d4eff_level0_col6" class="col_heading level0 col6" >10,000</th>
      <th id="T_d4eff_level0_col7" class="col_heading level0 col7" >20,000</th>
      <th id="T_d4eff_level0_col8" class="col_heading level0 col8" >50,000</th>
      <th id="T_d4eff_level0_col9" class="col_heading level0 col9" >100,000</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td id="T_d4eff_row0_col0" class="data row0 col0" >p</td>
      <td id="T_d4eff_row0_col1" class="data row0 col1" >2.239</td>
      <td id="T_d4eff_row0_col2" class="data row0 col2" >0.999</td>
      <td id="T_d4eff_row0_col3" class="data row0 col3" >0.224</td>
      <td id="T_d4eff_row0_col4" class="data row0 col4" >0.030</td>
      <td id="T_d4eff_row0_col5" class="data row0 col5" >0.014</td>
      <td id="T_d4eff_row0_col6" class="data row0 col6" >0.037</td>
      <td id="T_d4eff_row0_col7" class="data row0 col7" >0.003</td>
      <td id="T_d4eff_row0_col8" class="data row0 col8" >0.001</td>
      <td id="T_d4eff_row0_col9" class="data row0 col9" >0.006</td>
    </tr>
    <tr>
      <td id="T_d4eff_row1_col0" class="data row1 col0" >n</td>
      <td id="T_d4eff_row1_col1" class="data row1 col1" >0.792</td>
      <td id="T_d4eff_row1_col2" class="data row1 col2" >0.027</td>
      <td id="T_d4eff_row1_col3" class="data row1 col3" >0.039</td>
      <td id="T_d4eff_row1_col4" class="data row1 col4" >0.019</td>
      <td id="T_d4eff_row1_col5" class="data row1 col5" >−0.018</td>
      <td id="T_d4eff_row1_col6" class="data row1 col6" >−0.019</td>
      <td id="T_d4eff_row1_col7" class="data row1 col7" >−0.008</td>
      <td id="T_d4eff_row1_col8" class="data row1 col8" >0.003</td>
      <td id="T_d4eff_row1_col9" class="data row1 col9" >0.002</td>
    </tr>
    <tr>
      <td id="T_d4eff_row2_col0" class="data row2 col0" >σₚ</td>
      <td id="T_d4eff_row2_col1" class="data row2 col1" >0.462</td>
      <td id="T_d4eff_row2_col2" class="data row2 col2" >0.030</td>
      <td id="T_d4eff_row2_col3" class="data row2 col3" >0.018</td>
      <td id="T_d4eff_row2_col4" class="data row2 col4" >0.011</td>
      <td id="T_d4eff_row2_col5" class="data row2 col5" >0.004</td>
      <td id="T_d4eff_row2_col6" class="data row2 col6" >−0.001</td>
      <td id="T_d4eff_row2_col7" class="data row2 col7" >0.001</td>
      <td id="T_d4eff_row2_col8" class="data row2 col8" >0.000</td>
      <td id="T_d4eff_row2_col9" class="data row2 col9" >−0.001</td>
    </tr>
    <tr>
      <td id="T_d4eff_row3_col0" class="data row3 col0" >σₙ</td>
      <td id="T_d4eff_row3_col1" class="data row3 col1" >0.102</td>
      <td id="T_d4eff_row3_col2" class="data row3 col2" >0.079</td>
      <td id="T_d4eff_row3_col3" class="data row3 col3" >0.013</td>
      <td id="T_d4eff_row3_col4" class="data row3 col4" >0.005</td>
      <td id="T_d4eff_row3_col5" class="data row3 col5" >0.009</td>
      <td id="T_d4eff_row3_col6" class="data row3 col6" >0.007</td>
      <td id="T_d4eff_row3_col7" class="data row3 col7" >0.003</td>
      <td id="T_d4eff_row3_col8" class="data row3 col8" >0.000</td>
      <td id="T_d4eff_row3_col9" class="data row3 col9" >0.000</td>
    </tr>
  </tbody>
</table>
</div>
```

:::::

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [15]:</div>
```

```python
rng = np.random.default_rng(0)
fig, axes = plt.subplots(nrows, 2, figsize=(9.5, 2.3 * nrows + 0.4),
                         layout="constrained", sharex=True)
for ax, name in zip(axes.ravel(), names):
    errors = estimates[estimates.parameter == name].pivot(
        index="replication", columns="nobs", values="error").to_numpy()
    draws = rng.integers(0, len(errors), size=(2000, len(errors)))
    boot = np.sqrt(np.mean(errors[draws] ** 2, axis=1))  # bootstrap draws × sizes
    rmse_t = np.sqrt(np.mean(errors**2, axis=0))
    reference = rmse_t[-1] * np.sqrt(sizes[-1] / np.array(sizes))
    ax.fill_between(sizes, *np.percentile(boot, [5, 95], axis=0), color=BLUE, alpha=0.18, lw=0,
                    label="90% bootstrap band")
    ax.plot(sizes, rmse_t, color=BLUE, lw=1.6, marker="o", ms=3.5, label="RMSE")
    ax.plot(sizes, reference, color=MUTED, lw=1.1, ls=DASHED, label="Slope −1/2")
    ax.set_yscale("log")
    ax.set_title(TEX[name], loc="left")
    size_axis(ax)
    ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
finish(fig, axes, 3)
plt.show()
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../../_static/examples/synthetic-iid-notebook-15-0.png" alt="Plot from executed notebook cell 15: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

The tables give the RMSE at each T and the slope of log RMSE on log T,
fitted over all sample sizes and over the larger half of them; $-0.5$ is
the $T^{-1/2}$ rate.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [16]:</div>
```

```python
rmse = summary.pivot(index="parameter", columns="nobs", values="rmse").loc[names]
table(rmse.rename(index=SYMBOL), digits=3, label="Parameter",
      caption="RMSE by sample size T")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [16]:</div><div class="bege-nb-output"><style type="text/css">
#T_0b069 td.col0 {
  text-align: left;
}
#T_0b069  th.col0 {
  text-align: left;
}
</style>
<table id="T_0b069">
  <caption>RMSE by sample size T</caption>
  <thead>
    <tr>
      <th id="T_0b069_level0_col0" class="col_heading level0 col0" >Parameter</th>
      <th id="T_0b069_level0_col1" class="col_heading level0 col1" >250</th>
      <th id="T_0b069_level0_col2" class="col_heading level0 col2" >500</th>
      <th id="T_0b069_level0_col3" class="col_heading level0 col3" >1,000</th>
      <th id="T_0b069_level0_col4" class="col_heading level0 col4" >2,000</th>
      <th id="T_0b069_level0_col5" class="col_heading level0 col5" >5,000</th>
      <th id="T_0b069_level0_col6" class="col_heading level0 col6" >10,000</th>
      <th id="T_0b069_level0_col7" class="col_heading level0 col7" >20,000</th>
      <th id="T_0b069_level0_col8" class="col_heading level0 col8" >50,000</th>
      <th id="T_0b069_level0_col9" class="col_heading level0 col9" >100,000</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td id="T_0b069_row0_col0" class="data row0 col0" >p</td>
      <td id="T_0b069_row0_col1" class="data row0 col1" >11.128</td>
      <td id="T_0b069_row0_col2" class="data row0 col2" >3.804</td>
      <td id="T_0b069_row0_col3" class="data row0 col3" >1.492</td>
      <td id="T_0b069_row0_col4" class="data row0 col4" >0.672</td>
      <td id="T_0b069_row0_col5" class="data row0 col5" >0.382</td>
      <td id="T_0b069_row0_col6" class="data row0 col6" >0.302</td>
      <td id="T_0b069_row0_col7" class="data row0 col7" >0.211</td>
      <td id="T_0b069_row0_col8" class="data row0 col8" >0.115</td>
      <td id="T_0b069_row0_col9" class="data row0 col9" >0.085</td>
    </tr>
    <tr>
      <td id="T_0b069_row1_col0" class="data row1 col0" >n</td>
      <td id="T_0b069_row1_col1" class="data row1 col1" >5.259</td>
      <td id="T_0b069_row1_col2" class="data row1 col2" >1.210</td>
      <td id="T_0b069_row1_col3" class="data row1 col3" >0.493</td>
      <td id="T_0b069_row1_col4" class="data row1 col4" >0.321</td>
      <td id="T_0b069_row1_col5" class="data row1 col5" >0.173</td>
      <td id="T_0b069_row1_col6" class="data row1 col6" >0.139</td>
      <td id="T_0b069_row1_col7" class="data row1 col7" >0.098</td>
      <td id="T_0b069_row1_col8" class="data row1 col8" >0.066</td>
      <td id="T_0b069_row1_col9" class="data row1 col9" >0.045</td>
    </tr>
    <tr>
      <td id="T_0b069_row2_col0" class="data row2 col0" >σₚ</td>
      <td id="T_0b069_row2_col1" class="data row2 col1" >3.877</td>
      <td id="T_0b069_row2_col2" class="data row2 col2" >0.179</td>
      <td id="T_0b069_row2_col3" class="data row2 col3" >0.109</td>
      <td id="T_0b069_row2_col4" class="data row2 col4" >0.073</td>
      <td id="T_0b069_row2_col5" class="data row2 col5" >0.045</td>
      <td id="T_0b069_row2_col6" class="data row2 col6" >0.034</td>
      <td id="T_0b069_row2_col7" class="data row2 col7" >0.025</td>
      <td id="T_0b069_row2_col8" class="data row2 col8" >0.014</td>
      <td id="T_0b069_row2_col9" class="data row2 col9" >0.010</td>
    </tr>
    <tr>
      <td id="T_0b069_row3_col0" class="data row3 col0" >σₙ</td>
      <td id="T_0b069_row3_col1" class="data row3 col1" >0.307</td>
      <td id="T_0b069_row3_col2" class="data row3 col2" >0.232</td>
      <td id="T_0b069_row3_col3" class="data row3 col3" >0.119</td>
      <td id="T_0b069_row3_col4" class="data row3 col4" >0.077</td>
      <td id="T_0b069_row3_col5" class="data row3 col5" >0.048</td>
      <td id="T_0b069_row3_col6" class="data row3 col6" >0.037</td>
      <td id="T_0b069_row3_col7" class="data row3 col7" >0.025</td>
      <td id="T_0b069_row3_col8" class="data row3 col8" >0.016</td>
      <td id="T_0b069_row3_col9" class="data row3 col9" >0.011</td>
    </tr>
  </tbody>
</table>
</div>
```

:::::

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [17]:</div>
```

```python
def slope(ts):
    return pd.Series({name: np.polyfit(np.log(ts), np.log(rmse.loc[name, ts]), 1)[0]
                      for name in names})


upper = sizes[len(sizes) // 2:]
slopes = pd.DataFrame({"All T": slope(sizes), f"T ≥ {upper[0]:,}": slope(upper)})
table(slopes.rename(index=SYMBOL), digits=2, label="Parameter",
      caption="Slope of log RMSE on log T")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [17]:</div><div class="bege-nb-output"><style type="text/css">
#T_f2d9c td.col0 {
  text-align: left;
}
#T_f2d9c  th.col0 {
  text-align: left;
}
</style>
<table id="T_f2d9c">
  <caption>Slope of log RMSE on log T</caption>
  <thead>
    <tr>
      <th id="T_f2d9c_level0_col0" class="col_heading level0 col0" >Parameter</th>
      <th id="T_f2d9c_level0_col1" class="col_heading level0 col1" >All T</th>
      <th id="T_f2d9c_level0_col2" class="col_heading level0 col2" >T ≥ 5,000</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td id="T_f2d9c_row0_col0" class="data row0 col0" >p</td>
      <td id="T_f2d9c_row0_col1" class="data row0 col1" >−0.76</td>
      <td id="T_f2d9c_row0_col2" class="data row0 col2" >−0.52</td>
    </tr>
    <tr>
      <td id="T_f2d9c_row1_col0" class="data row1 col0" >n</td>
      <td id="T_f2d9c_row1_col1" class="data row1 col1" >−0.70</td>
      <td id="T_f2d9c_row1_col2" class="data row1 col2" >−0.45</td>
    </tr>
    <tr>
      <td id="T_f2d9c_row2_col0" class="data row2 col0" >σₚ</td>
      <td id="T_f2d9c_row2_col1" class="data row2 col1" >−0.77</td>
      <td id="T_f2d9c_row2_col2" class="data row2 col2" >−0.51</td>
    </tr>
    <tr>
      <td id="T_f2d9c_row3_col0" class="data row3 col0" >σₙ</td>
      <td id="T_f2d9c_row3_col1" class="data row3 col1" >−0.55</td>
      <td id="T_f2d9c_row3_col2" class="data row3 col2" >−0.49</td>
    </tr>
  </tbody>
</table>
</div>
```

:::::

### Coverage of the 95% intervals

Each fit reports robust standard errors. The interval estimate ± 1.96
standard errors should contain the true value in about 95% of replications.
Each entry is the share of intervals that do, among the fits that report
standard errors. With at most 100 intervals per entry, its sampling
error is about ±0.02 around 0.95; the last row pools all
parameters.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [18]:</div>
```

```python
coverage = summary.pivot(index="parameter", columns="nobs", values="coverage_95").loc[names]
coverage = coverage.rename(index=SYMBOL)
coverage.loc["All parameters"] = estimates.covered.astype(float).groupby(estimates.nobs).mean()
table(coverage, digits=2, label="Parameter",
      caption="Share of 95% intervals that contain the true value, by sample size T")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [18]:</div><div class="bege-nb-output"><style type="text/css">
#T_cc532 td.col0 {
  text-align: left;
}
#T_cc532  th.col0 {
  text-align: left;
}
</style>
<table id="T_cc532">
  <caption>Share of 95% intervals that contain the true value, by sample size T</caption>
  <thead>
    <tr>
      <th id="T_cc532_level0_col0" class="col_heading level0 col0" >Parameter</th>
      <th id="T_cc532_level0_col1" class="col_heading level0 col1" >250</th>
      <th id="T_cc532_level0_col2" class="col_heading level0 col2" >500</th>
      <th id="T_cc532_level0_col3" class="col_heading level0 col3" >1,000</th>
      <th id="T_cc532_level0_col4" class="col_heading level0 col4" >2,000</th>
      <th id="T_cc532_level0_col5" class="col_heading level0 col5" >5,000</th>
      <th id="T_cc532_level0_col6" class="col_heading level0 col6" >10,000</th>
      <th id="T_cc532_level0_col7" class="col_heading level0 col7" >20,000</th>
      <th id="T_cc532_level0_col8" class="col_heading level0 col8" >50,000</th>
      <th id="T_cc532_level0_col9" class="col_heading level0 col9" >100,000</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td id="T_cc532_row0_col0" class="data row0 col0" >p</td>
      <td id="T_cc532_row0_col1" class="data row0 col1" >0.75</td>
      <td id="T_cc532_row0_col2" class="data row0 col2" >0.78</td>
      <td id="T_cc532_row0_col3" class="data row0 col3" >0.85</td>
      <td id="T_cc532_row0_col4" class="data row0 col4" >0.84</td>
      <td id="T_cc532_row0_col5" class="data row0 col5" >0.91</td>
      <td id="T_cc532_row0_col6" class="data row0 col6" >0.90</td>
      <td id="T_cc532_row0_col7" class="data row0 col7" >0.91</td>
      <td id="T_cc532_row0_col8" class="data row0 col8" >0.94</td>
      <td id="T_cc532_row0_col9" class="data row0 col9" >0.93</td>
    </tr>
    <tr>
      <td id="T_cc532_row1_col0" class="data row1 col0" >n</td>
      <td id="T_cc532_row1_col1" class="data row1 col1" >0.72</td>
      <td id="T_cc532_row1_col2" class="data row1 col2" >0.74</td>
      <td id="T_cc532_row1_col3" class="data row1 col3" >0.89</td>
      <td id="T_cc532_row1_col4" class="data row1 col4" >0.89</td>
      <td id="T_cc532_row1_col5" class="data row1 col5" >0.91</td>
      <td id="T_cc532_row1_col6" class="data row1 col6" >0.92</td>
      <td id="T_cc532_row1_col7" class="data row1 col7" >0.93</td>
      <td id="T_cc532_row1_col8" class="data row1 col8" >0.94</td>
      <td id="T_cc532_row1_col9" class="data row1 col9" >0.93</td>
    </tr>
    <tr>
      <td id="T_cc532_row2_col0" class="data row2 col0" >σₚ</td>
      <td id="T_cc532_row2_col1" class="data row2 col1" >0.91</td>
      <td id="T_cc532_row2_col2" class="data row2 col2" >0.82</td>
      <td id="T_cc532_row2_col3" class="data row2 col3" >0.91</td>
      <td id="T_cc532_row2_col4" class="data row2 col4" >0.93</td>
      <td id="T_cc532_row2_col5" class="data row2 col5" >0.92</td>
      <td id="T_cc532_row2_col6" class="data row2 col6" >0.93</td>
      <td id="T_cc532_row2_col7" class="data row2 col7" >0.90</td>
      <td id="T_cc532_row2_col8" class="data row2 col8" >0.94</td>
      <td id="T_cc532_row2_col9" class="data row2 col9" >0.95</td>
    </tr>
    <tr>
      <td id="T_cc532_row3_col0" class="data row3 col0" >σₙ</td>
      <td id="T_cc532_row3_col1" class="data row3 col1" >0.80</td>
      <td id="T_cc532_row3_col2" class="data row3 col2" >0.87</td>
      <td id="T_cc532_row3_col3" class="data row3 col3" >0.92</td>
      <td id="T_cc532_row3_col4" class="data row3 col4" >0.94</td>
      <td id="T_cc532_row3_col5" class="data row3 col5" >0.92</td>
      <td id="T_cc532_row3_col6" class="data row3 col6" >0.92</td>
      <td id="T_cc532_row3_col7" class="data row3 col7" >0.91</td>
      <td id="T_cc532_row3_col8" class="data row3 col8" >0.94</td>
      <td id="T_cc532_row3_col9" class="data row3 col9" >0.95</td>
    </tr>
    <tr>
      <td id="T_cc532_row4_col0" class="data row4 col0" >All parameters</td>
      <td id="T_cc532_row4_col1" class="data row4 col1" >0.80</td>
      <td id="T_cc532_row4_col2" class="data row4 col2" >0.80</td>
      <td id="T_cc532_row4_col3" class="data row4 col3" >0.89</td>
      <td id="T_cc532_row4_col4" class="data row4 col4" >0.90</td>
      <td id="T_cc532_row4_col5" class="data row4 col5" >0.91</td>
      <td id="T_cc532_row4_col6" class="data row4 col6" >0.92</td>
      <td id="T_cc532_row4_col7" class="data row4 col7" >0.91</td>
      <td id="T_cc532_row4_col8" class="data row4 col8" >0.94</td>
      <td id="T_cc532_row4_col9" class="data row4 col9" >0.94</td>
    </tr>
  </tbody>
</table>
</div>
```

:::::

Coverage depends on standard errors that match the actual spread of the
estimates. The ratio of the mean standard error to the RMSE should approach
one as T grows:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [19]:</div>
```

```python
ratio = summary.assign(ratio=summary.mean_std_error / summary.rmse).pivot(
    index="parameter", columns="nobs", values="ratio").loc[names]
table(ratio.rename(index=SYMBOL), digits=2, label="Parameter",
      caption="Mean standard error divided by RMSE, by sample size T")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [19]:</div><div class="bege-nb-output"><style type="text/css">
#T_7156c td.col0 {
  text-align: left;
}
#T_7156c  th.col0 {
  text-align: left;
}
</style>
<table id="T_7156c">
  <caption>Mean standard error divided by RMSE, by sample size T</caption>
  <thead>
    <tr>
      <th id="T_7156c_level0_col0" class="col_heading level0 col0" >Parameter</th>
      <th id="T_7156c_level0_col1" class="col_heading level0 col1" >250</th>
      <th id="T_7156c_level0_col2" class="col_heading level0 col2" >500</th>
      <th id="T_7156c_level0_col3" class="col_heading level0 col3" >1,000</th>
      <th id="T_7156c_level0_col4" class="col_heading level0 col4" >2,000</th>
      <th id="T_7156c_level0_col5" class="col_heading level0 col5" >5,000</th>
      <th id="T_7156c_level0_col6" class="col_heading level0 col6" >10,000</th>
      <th id="T_7156c_level0_col7" class="col_heading level0 col7" >20,000</th>
      <th id="T_7156c_level0_col8" class="col_heading level0 col8" >50,000</th>
      <th id="T_7156c_level0_col9" class="col_heading level0 col9" >100,000</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td id="T_7156c_row0_col0" class="data row0 col0" >p</td>
      <td id="T_7156c_row0_col1" class="data row0 col1" >0.49</td>
      <td id="T_7156c_row0_col2" class="data row0 col2" >0.59</td>
      <td id="T_7156c_row0_col3" class="data row0 col3" >0.65</td>
      <td id="T_7156c_row0_col4" class="data row0 col4" >1.03</td>
      <td id="T_7156c_row0_col5" class="data row0 col5" >1.02</td>
      <td id="T_7156c_row0_col6" class="data row0 col6" >0.94</td>
      <td id="T_7156c_row0_col7" class="data row0 col7" >0.88</td>
      <td id="T_7156c_row0_col8" class="data row0 col8" >1.01</td>
      <td id="T_7156c_row0_col9" class="data row0 col9" >1.00</td>
    </tr>
    <tr>
      <td id="T_7156c_row1_col0" class="data row1 col0" >n</td>
      <td id="T_7156c_row1_col1" class="data row1 col1" >0.26</td>
      <td id="T_7156c_row1_col2" class="data row1 col2" >0.42</td>
      <td id="T_7156c_row1_col3" class="data row1 col3" >0.80</td>
      <td id="T_7156c_row1_col4" class="data row1 col4" >1.02</td>
      <td id="T_7156c_row1_col5" class="data row1 col5" >1.12</td>
      <td id="T_7156c_row1_col6" class="data row1 col6" >1.03</td>
      <td id="T_7156c_row1_col7" class="data row1 col7" >0.98</td>
      <td id="T_7156c_row1_col8" class="data row1 col8" >0.92</td>
      <td id="T_7156c_row1_col9" class="data row1 col9" >0.96</td>
    </tr>
    <tr>
      <td id="T_7156c_row2_col0" class="data row2 col0" >σₚ</td>
      <td id="T_7156c_row2_col1" class="data row2 col1" >0.39</td>
      <td id="T_7156c_row2_col2" class="data row2 col2" >0.71</td>
      <td id="T_7156c_row2_col3" class="data row2 col3" >0.87</td>
      <td id="T_7156c_row2_col4" class="data row2 col4" >1.02</td>
      <td id="T_7156c_row2_col5" class="data row2 col5" >0.97</td>
      <td id="T_7156c_row2_col6" class="data row2 col6" >0.95</td>
      <td id="T_7156c_row2_col7" class="data row2 col7" >0.88</td>
      <td id="T_7156c_row2_col8" class="data row2 col8" >0.99</td>
      <td id="T_7156c_row2_col9" class="data row2 col9" >0.98</td>
    </tr>
    <tr>
      <td id="T_7156c_row3_col0" class="data row3 col0" >σₙ</td>
      <td id="T_7156c_row3_col1" class="data row3 col1" >0.81</td>
      <td id="T_7156c_row3_col2" class="data row3 col2" >0.72</td>
      <td id="T_7156c_row3_col3" class="data row3 col3" >0.88</td>
      <td id="T_7156c_row3_col4" class="data row3 col4" >1.09</td>
      <td id="T_7156c_row3_col5" class="data row3 col5" >1.04</td>
      <td id="T_7156c_row3_col6" class="data row3 col6" >1.00</td>
      <td id="T_7156c_row3_col7" class="data row3 col7" >0.99</td>
      <td id="T_7156c_row3_col8" class="data row3 col8" >0.95</td>
      <td id="T_7156c_row3_col9" class="data row3 col9" >0.99</td>
    </tr>
  </tbody>
</table>
</div>
```

:::::

## What the study shows

All 900 fits converged and every one ended above the log likelihood at the
truth. The bands narrow steadily around the true values. In small samples a
few fits end far from the truth: at T = 250 three of the 100 fits estimate a
shape in the dozens, one near 100, and one fit at T = 500 estimates $p$ near
25. A gamma component with a large shape is close to normal, and a few
hundred observations cannot tell it from a moderate shape. These fits
dominate the small-sample bias and RMSE, so the median, the line in the
first figure, is the better guide there: at T = 250 the median estimate of
$p$ is 1.79, while the mean is 4.24. From T = 5,000 on, the RMSE of every
parameter falls at close to the $T^{-1/2}$ rate, with slopes between −0.45
and −0.52.

The standard errors become accurate as T grows. At T = 50,000 and
T = 100,000 the mean standard error is between 0.92 and 1.01 times the RMSE
for every parameter, and the pooled coverage of the 95% intervals is 0.94 at
both sizes, after 0.89 to 0.92 between T = 1,000 and T = 20,000 and 0.80
below. At large T, however, the standard errors are often withheld, because
an observation falls within $10^{-5}$ conditional volatilities of the branch
point, where finite differences are unreliable: 19 fits at T = 20,000, 46 at
T = 50,000 and 59 at T = 100,000. A longer sample gives more observations
the chance to land near that point. Coverage at the largest sizes therefore
rests on 54 and 41 fits, and its sampling error is about ±0.03.

## Downloads

- [Executed notebook](../../_static/examples/synthetic-iid.ipynb)
- [Notebook with the saved study results](../../_static/examples/synthetic-iid-bundle.zip): unzip and open the notebook
- {download}`Simulation study script <../../../examples/recovery_study.py>`

```{raw} html
<div class="bege-actions"><a class="md-button" href="index.html">← 1. Synthetic data</a><a class="md-button md-button--primary" href="gjr-garch.html">Next · Full BEGE-GJR →</a></div>
```
