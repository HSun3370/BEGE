# Full BEGE-GJR

In the Full BEGE-GJR model, both shape parameters respond separately to
positive and negative shocks, so the conditional variance, skewness and
kurtosis all move over time. This page simulates one long path from known
parameters, estimates the model on it and compares the estimates and the
filtered paths with the truth. A simulation study then follows all eleven
estimates as the sample grows from 500 to 32,000 observations.

The data-generating process is the
[Full BEGE-GJR model](../../models.md#full-bege-gjr) with a constant mean,

$$y_t=c+u_t,\qquad
p_t=p_0+\rho_p\,p_{t-1}+\frac{\phi_p^+(u_t^+)^2+\phi_p^-(u_t^-)^2}{2\sigma_p^2},\qquad
n_t=n_0+\rho_n\,n_{t-1}+\frac{\phi_n^+(u_t^+)^2+\phi_n^-(u_t^-)^2}{2\sigma_n^2},$$

where the shock $u_t$ is BEGE distributed with shapes $p_{t-1}$ and
$n_{t-1}$ and scales $\sigma_p$ and $\sigma_n$. The true values are:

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

from matplotlib import font_manager

BLUE, ORANGE, GRAY, MUTED, GRID, INK = "#257de0", "#f47230", "#8f8f8f", "#666666", "#e7e7e7", "#191919"
DASHED = (0, (6, 4))
installed = {font.name for font in font_manager.fontManager.ttflist}
plt.rcParams.update({
    "font.family": [f for f in ("Helvetica Neue", "Helvetica", "Arial", "Liberation Sans")
                    if f in installed] + ["DejaVu Sans"],
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.labelsize": 8.5, "axes.labelcolor": MUTED,
    "axes.edgecolor": "#c2c2c2", "axes.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "xtick.color": MUTED, "ytick.color": MUTED,
    "legend.fontsize": 8.5, "legend.frameon": False, "figure.dpi": 110,
})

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

truth = {"c": 0.10, "p0": 0.45, "n0": 0.30, "rho_p": 0.70, "rho_n": 0.60,
         "phi_p_plus": 0.10, "phi_p_minus": 0.20, "phi_n_plus": 0.20, "phi_n_minus": 0.10,
         "sigma_p": 0.45, "sigma_n": 0.30}
template = bg.BEGE(np.zeros(4), volatility="full")  # the specification; its data are not used
table(pd.DataFrame([truth]).rename(columns=SYMBOL), digits=2)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [1]:</div><div class="bege-nb-output"><style type="text/css">
</style>
<table id="T_b2aa3">
  <thead>
    <tr>
      <th id="T_b2aa3_level0_col0" class="col_heading level0 col0" >c</th>
      <th id="T_b2aa3_level0_col1" class="col_heading level0 col1" >p₀</th>
      <th id="T_b2aa3_level0_col2" class="col_heading level0 col2" >n₀</th>
      <th id="T_b2aa3_level0_col3" class="col_heading level0 col3" >ρₚ</th>
      <th id="T_b2aa3_level0_col4" class="col_heading level0 col4" >ρₙ</th>
      <th id="T_b2aa3_level0_col5" class="col_heading level0 col5" >φₚ⁺</th>
      <th id="T_b2aa3_level0_col6" class="col_heading level0 col6" >φₚ⁻</th>
      <th id="T_b2aa3_level0_col7" class="col_heading level0 col7" >φₙ⁺</th>
      <th id="T_b2aa3_level0_col8" class="col_heading level0 col8" >φₙ⁻</th>
      <th id="T_b2aa3_level0_col9" class="col_heading level0 col9" >σₚ</th>
      <th id="T_b2aa3_level0_col10" class="col_heading level0 col10" >σₙ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td id="T_b2aa3_row0_col0" class="data row0 col0" >0.10</td>
      <td id="T_b2aa3_row0_col1" class="data row0 col1" >0.45</td>
      <td id="T_b2aa3_row0_col2" class="data row0 col2" >0.30</td>
      <td id="T_b2aa3_row0_col3" class="data row0 col3" >0.70</td>
      <td id="T_b2aa3_row0_col4" class="data row0 col4" >0.60</td>
      <td id="T_b2aa3_row0_col5" class="data row0 col5" >0.10</td>
      <td id="T_b2aa3_row0_col6" class="data row0 col6" >0.20</td>
      <td id="T_b2aa3_row0_col7" class="data row0 col7" >0.20</td>
      <td id="T_b2aa3_row0_col8" class="data row0 col8" >0.10</td>
      <td id="T_b2aa3_row0_col9" class="data row0 col9" >0.45</td>
      <td id="T_b2aa3_row0_col10" class="data row0 col10" >0.30</td>
    </tr>
  </tbody>
</table>
</div>
```

:::::

Negative shocks raise the good-environment shape more than positive shocks
do ($\phi_p^-=0.2$ against $\phi_p^+=0.1$), positive shocks raise the
bad-environment shape more ($\phi_n^+=0.2$ against $\phi_n^-=0.1$), and the
good-environment shape is the more persistent ($\rho_p=0.7$ against
$\rho_n=0.6$).

## Simulate one long path

`simulate` draws fresh gamma shocks each period and updates the shapes with
the simulated shocks. The first `burn` draws are discarded, so the path
starts from the model's stationary behavior. `simulation.data` holds the
observations and `simulation.paths` the true conditional mean, shapes and
moments, each stored on the date of the observation it describes.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [2]:</div>
```

```python
T = 10_000
simulation = template.simulate(truth, nobs=T, burn=1000, seed=42)
y = simulation.data
paths = simulation.paths[["observed", "p", "n", "variance", "skewness", "kurtosis"]]
table(pd.DataFrame({"Mean": paths.mean(), "Std. dev.": paths.std(),
                    "5%": paths.quantile(0.05), "Median": paths.median(),
                    "95%": paths.quantile(0.95)})
      .rename(index={"observed": "Observed y", "p": "Good-environment shape p",
                     "n": "Bad-environment shape n", "variance": "Conditional variance",
                     "skewness": "Conditional skewness", "kurtosis": "Conditional kurtosis"}),
      label="Series", caption=f"Simulated path: {T:,} observations after a burn-in of 1,000")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [2]:</div><div class="bege-nb-output"><style type="text/css">
#T_cb5e7 td.col0 {
  text-align: left;
}
#T_cb5e7  th.col0 {
  text-align: left;
}
</style>
<table id="T_cb5e7">
  <caption>Simulated path: 10,000 observations after a burn-in of 1,000</caption>
  <thead>
    <tr>
      <th id="T_cb5e7_level0_col0" class="col_heading level0 col0" >Series</th>
      <th id="T_cb5e7_level0_col1" class="col_heading level0 col1" >Mean</th>
      <th id="T_cb5e7_level0_col2" class="col_heading level0 col2" >Std. dev.</th>
      <th id="T_cb5e7_level0_col3" class="col_heading level0 col3" >5%</th>
      <th id="T_cb5e7_level0_col4" class="col_heading level0 col4" >Median</th>
      <th id="T_cb5e7_level0_col5" class="col_heading level0 col5" >95%</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td id="T_cb5e7_row0_col0" class="data row0 col0" >Observed y</td>
      <td id="T_cb5e7_row0_col1" class="data row0 col1" >0.092</td>
      <td id="T_cb5e7_row0_col2" class="data row0 col2" >0.808</td>
      <td id="T_cb5e7_row0_col3" class="data row0 col3" >−1.100</td>
      <td id="T_cb5e7_row0_col4" class="data row0 col4" >0.013</td>
      <td id="T_cb5e7_row0_col5" class="data row0 col5" >1.532</td>
    </tr>
    <tr>
      <td id="T_cb5e7_row1_col0" class="data row1 col0" >Good-environment shape p</td>
      <td id="T_cb5e7_row1_col1" class="data row1 col1" >2.275</td>
      <td id="T_cb5e7_row1_col2" class="data row1 col2" >0.785</td>
      <td id="T_cb5e7_row1_col3" class="data row1 col3" >1.653</td>
      <td id="T_cb5e7_row1_col4" class="data row1 col4" >2.047</td>
      <td id="T_cb5e7_row1_col5" class="data row1 col5" >3.624</td>
    </tr>
    <tr>
      <td id="T_cb5e7_row2_col0" class="data row2 col0" >Bad-environment shape n</td>
      <td id="T_cb5e7_row2_col1" class="data row2 col1" >2.164</td>
      <td id="T_cb5e7_row2_col2" class="data row2 col2" >1.837</td>
      <td id="T_cb5e7_row2_col3" class="data row2 col3" >0.924</td>
      <td id="T_cb5e7_row2_col4" class="data row2 col4" >1.591</td>
      <td id="T_cb5e7_row2_col5" class="data row2 col5" >5.319</td>
    </tr>
    <tr>
      <td id="T_cb5e7_row3_col0" class="data row3 col0" >Conditional variance</td>
      <td id="T_cb5e7_row3_col1" class="data row3 col1" >0.655</td>
      <td id="T_cb5e7_row3_col2" class="data row3 col2" >0.310</td>
      <td id="T_cb5e7_row3_col3" class="data row3 col3" >0.420</td>
      <td id="T_cb5e7_row3_col4" class="data row3 col4" >0.563</td>
      <td id="T_cb5e7_row3_col5" class="data row3 col5" >1.205</td>
    </tr>
    <tr>
      <td id="T_cb5e7_row4_col0" class="data row4 col0" >Conditional skewness</td>
      <td id="T_cb5e7_row4_col1" class="data row4 col1" >0.654</td>
      <td id="T_cb5e7_row4_col2" class="data row4 col2" >0.209</td>
      <td id="T_cb5e7_row4_col3" class="data row4 col3" >0.249</td>
      <td id="T_cb5e7_row4_col4" class="data row4 col4" >0.691</td>
      <td id="T_cb5e7_row4_col5" class="data row4 col5" >0.930</td>
    </tr>
    <tr>
      <td id="T_cb5e7_row5_col0" class="data row5 col0" >Conditional kurtosis</td>
      <td id="T_cb5e7_row5_col1" class="data row5 col1" >4.788</td>
      <td id="T_cb5e7_row5_col2" class="data row5 col2" >0.545</td>
      <td id="T_cb5e7_row5_col3" class="data row5 col3" >3.784</td>
      <td id="T_cb5e7_row5_col4" class="data row5 col4" >4.849</td>
      <td id="T_cb5e7_row5_col5" class="data row5 col5" >5.570</td>
    </tr>
  </tbody>
</table>
</div>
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
</style><section class="bege-summary"><h2>BEGE model results: observed</h2><h3>Model specification</h3><div class="bege-spec"><div class="bege-spec-label">Mean</div><div><span class="math notranslate nohighlight">\(\displaystyle \mathrm{observed}_{t} = c + u_t\)</span></div><div class="bege-spec-label">Innovation</div><div><span class="math notranslate nohighlight">\(\displaystyle u_t = \sigma_p\,(G_{p,t}-p_t) - \sigma_n\,(G_{n,t}-n_t),\quad G_{p,t}\sim\Gamma(p_t,1),\ G_{n,t}\sim\Gamma(n_t,1)\)</span></div><div class="bege-spec-label">Shapes</div><div><span class="math notranslate nohighlight">\(\displaystyle p_t = p_0 + \rho_p\,p_{t-1} + \frac{\phi_p^{+}(u_{t-1}^{+})^2 + \phi_p^{-}(u_{t-1}^{-})^2}{2\sigma_p^2}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle n_t = n_0 + \rho_n\,n_{t-1} + \frac{\phi_n^{+}(u_{t-1}^{+})^2 + \phi_n^{-}(u_{t-1}^{-})^2}{2\sigma_n^2}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle u_t^{+}=\max(u_t,0),\quad u_t^{-}=\min(u_t,0)\)</span></div><div class="bege-spec-label">Moments</div><div><span class="math notranslate nohighlight">\(\displaystyle V_t = p_t\sigma_p^2 + n_t\sigma_n^2\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle S_t = \frac{2\,(p_t\sigma_p^3 - n_t\sigma_n^3)}{V_t^{3/2}}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle K_t = 3 + \frac{6\,(p_t\sigma_p^4 + n_t\sigma_n^4)}{V_t^{2}}\)</span></div></div><h3>Mean model</h3><table><thead><tr><th></th><th>Variable</th><th>coef</th><th>std err</th><th>z</th><th>P&gt;|z|</th><th>[0.025</th><th>0.975]</th></tr></thead><tbody><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(c\)</span></td><td class="bege-term">Intercept</td><td>0.0935</td><td>0.0076</td><td>12.346</td><td>0.000</td><td>0.0787</td><td>0.1084</td></tr></tbody></table><h3>Volatility model</h3><table><thead><tr><th></th><th>Description</th><th>coef</th><th>std err</th><th>z</th><th>P&gt;|z|</th><th>[0.025</th><th>0.975]</th></tr></thead><tbody><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(p_{0}\)</span></td><td class="bege-term">Good shape: intercept</td><td>0.4530</td><td>0.1052</td><td>4.305</td><td>0.000</td><td>0.2468</td><td>0.6593</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(n_{0}\)</span></td><td class="bege-term">Bad shape: intercept</td><td>0.4650</td><td>0.0963</td><td>4.831</td><td>0.000</td><td>0.2764</td><td>0.6537</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\rho_{p}\)</span></td><td class="bege-term">Good shape: persistence</td><td>0.6880</td><td>0.0600</td><td>11.474</td><td>0.000</td><td>0.5705</td><td>0.8055</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\rho_{n}\)</span></td><td class="bege-term">Bad shape: persistence</td><td>0.5650</td><td>0.0461</td><td>12.264</td><td>0.000</td><td>0.4747</td><td>0.6553</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{p}^{+}\)</span></td><td class="bege-term">Good shape: loading, u &gt; 0</td><td>0.0496</td><td>0.0275</td><td>1.807</td><td>0.071</td><td>-0.0042</td><td>0.1035</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{p}^{-}\)</span></td><td class="bege-term">Good shape: loading, u ≤ 0</td><td>0.1939</td><td>0.0513</td><td>3.781</td><td>0.000</td><td>0.0934</td><td>0.2944</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{n}^{+}\)</span></td><td class="bege-term">Bad shape: loading, u &gt; 0</td><td>0.2591</td><td>0.0331</td><td>7.838</td><td>0.000</td><td>0.1943</td><td>0.3239</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\phi_{n}^{-}\)</span></td><td class="bege-term">Bad shape: loading, u ≤ 0</td><td>0.1472</td><td>0.0394</td><td>3.732</td><td>0.000</td><td>0.0699</td><td>0.2245</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\sigma_{p}\)</span></td><td class="bege-term">Good-environment scale</td><td>0.4643</td><td>0.0197</td><td>23.604</td><td>0.000</td><td>0.4257</td><td>0.5028</td></tr><tr><td class="bege-symbol"><span class="math notranslate nohighlight">\(\sigma_{n}\)</span></td><td class="bege-term">Bad-environment scale</td><td>0.2518</td><td>0.0205</td><td>12.313</td><td>0.000</td><td>0.2117</td><td>0.2919</td></tr></tbody></table><h3>Estimation</h3><table class="bege-stats"><tbody><tr><td>Dep. variable</td><td>observed</td><td>Log likelihood</td><td>-11316.032</td></tr><tr><td>Mean model</td><td>Constant</td><td>AIC</td><td>22654.064</td></tr><tr><td>Volatility model</td><td>Full BEGE</td><td>BIC</td><td>22733.378</td></tr><tr><td>Distribution</td><td>BEGE</td><td>HQIC</td><td>22680.912</td></tr><tr><td>Method</td><td>Maximum likelihood</td><td>Df model</td><td>11</td></tr><tr><td>Optimizer</td><td>SLSQP</td><td>Converged</td><td>Yes</td></tr><tr><td>Sample</td><td>0 – 9999</td><td>Local searches</td><td>5 (best: #5)</td></tr><tr><td>Frequency</td><td>None</td><td>Screened starts</td><td>220</td></tr><tr><td>No. observations</td><td>10000</td><td>Random seed</td><td>20261222</td></tr><tr><td>Covariance</td><td>Robust (sandwich)</td><td>Time</td><td>353.90 s</td></tr></tbody></table><h3>Conditional moments over the sample</h3><table><thead><tr><th></th><th>Mean</th><th>Min</th><th>5%</th><th>25%</th><th>Median</th><th>75%</th><th>95%</th><th>Max</th></tr></thead><tbody><tr><td>Variance Vₜ</td><td>0.656</td><td>0.391</td><td>0.424</td><td>0.481</td><td>0.562</td><td>0.713</td><td>1.199</td><td>5.543</td></tr><tr><td>Volatility √Vₜ</td><td>0.795</td><td>0.625</td><td>0.651</td><td>0.693</td><td>0.750</td><td>0.844</td><td>1.095</td><td>2.354</td></tr><tr><td>Skewness Sₜ</td><td>0.652</td><td>-0.085</td><td>0.176</td><td>0.493</td><td>0.695</td><td>0.849</td><td>0.979</td><td>1.061</td></tr><tr><td>Kurtosis Kₜ</td><td>4.766</td><td>3.105</td><td>3.701</td><td>4.352</td><td>4.830</td><td>5.238</td><td>5.607</td><td>5.875</td></tr><tr><td>Good shape pₜ</td><td>1.998</td><td>1.478</td><td>1.553</td><td>1.666</td><td>1.825</td><td>2.110</td><td>2.989</td><td>11.501</td></tr><tr><td>Bad shape nₜ</td><td>3.560</td><td>1.138</td><td>1.358</td><td>1.797</td><td>2.529</td><td>3.996</td><td>9.187</td><td>68.084</td></tr></tbody></table><h3>Notes</h3><ol><li>Optimizer message: Optimization terminated successfully</li><li>Standard errors use the robust sandwich covariance from numerical scores and Hessian.</li><li>Kurtosis includes 3, the normal value. Moment quantiles describe variation over the sample, not parameter uncertainty.</li></ol></section></div>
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
print(f"log likelihood: {result.loglikelihood:,.2f} at the estimate, "
      f"{at_truth.loglikelihood:,.2f} at the truth")
table(comparison.rename(index=SYMBOL), digits={"Error / s.e.": 2}, label="Parameter")
```


```{raw} html
<div class="bege-nb-output"><pre>log likelihood: -11,316.03 at the estimate, -11,322.88 at the truth
</pre></div>
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [5]:</div><div class="bege-nb-output"><style type="text/css">
#T_1a506 td.col0 {
  text-align: left;
}
#T_1a506  th.col0 {
  text-align: left;
}
</style>
<table id="T_1a506">
  <thead>
    <tr>
      <th id="T_1a506_level0_col0" class="col_heading level0 col0" >Parameter</th>
      <th id="T_1a506_level0_col1" class="col_heading level0 col1" >True</th>
      <th id="T_1a506_level0_col2" class="col_heading level0 col2" >Estimate</th>
      <th id="T_1a506_level0_col3" class="col_heading level0 col3" >Std. error</th>
      <th id="T_1a506_level0_col4" class="col_heading level0 col4" >Error</th>
      <th id="T_1a506_level0_col5" class="col_heading level0 col5" >Error / s.e.</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td id="T_1a506_row0_col0" class="data row0 col0" >c</td>
      <td id="T_1a506_row0_col1" class="data row0 col1" >0.100</td>
      <td id="T_1a506_row0_col2" class="data row0 col2" >0.094</td>
      <td id="T_1a506_row0_col3" class="data row0 col3" >0.008</td>
      <td id="T_1a506_row0_col4" class="data row0 col4" >−0.006</td>
      <td id="T_1a506_row0_col5" class="data row0 col5" >−0.85</td>
    </tr>
    <tr>
      <td id="T_1a506_row1_col0" class="data row1 col0" >p₀</td>
      <td id="T_1a506_row1_col1" class="data row1 col1" >0.450</td>
      <td id="T_1a506_row1_col2" class="data row1 col2" >0.453</td>
      <td id="T_1a506_row1_col3" class="data row1 col3" >0.105</td>
      <td id="T_1a506_row1_col4" class="data row1 col4" >0.003</td>
      <td id="T_1a506_row1_col5" class="data row1 col5" >0.03</td>
    </tr>
    <tr>
      <td id="T_1a506_row2_col0" class="data row2 col0" >n₀</td>
      <td id="T_1a506_row2_col1" class="data row2 col1" >0.300</td>
      <td id="T_1a506_row2_col2" class="data row2 col2" >0.465</td>
      <td id="T_1a506_row2_col3" class="data row2 col3" >0.096</td>
      <td id="T_1a506_row2_col4" class="data row2 col4" >0.165</td>
      <td id="T_1a506_row2_col5" class="data row2 col5" >1.71</td>
    </tr>
    <tr>
      <td id="T_1a506_row3_col0" class="data row3 col0" >ρₚ</td>
      <td id="T_1a506_row3_col1" class="data row3 col1" >0.700</td>
      <td id="T_1a506_row3_col2" class="data row3 col2" >0.688</td>
      <td id="T_1a506_row3_col3" class="data row3 col3" >0.060</td>
      <td id="T_1a506_row3_col4" class="data row3 col4" >−0.012</td>
      <td id="T_1a506_row3_col5" class="data row3 col5" >−0.20</td>
    </tr>
    <tr>
      <td id="T_1a506_row4_col0" class="data row4 col0" >ρₙ</td>
      <td id="T_1a506_row4_col1" class="data row4 col1" >0.600</td>
      <td id="T_1a506_row4_col2" class="data row4 col2" >0.565</td>
      <td id="T_1a506_row4_col3" class="data row4 col3" >0.046</td>
      <td id="T_1a506_row4_col4" class="data row4 col4" >−0.035</td>
      <td id="T_1a506_row4_col5" class="data row4 col5" >−0.76</td>
    </tr>
    <tr>
      <td id="T_1a506_row5_col0" class="data row5 col0" >φₚ⁺</td>
      <td id="T_1a506_row5_col1" class="data row5 col1" >0.100</td>
      <td id="T_1a506_row5_col2" class="data row5 col2" >0.050</td>
      <td id="T_1a506_row5_col3" class="data row5 col3" >0.027</td>
      <td id="T_1a506_row5_col4" class="data row5 col4" >−0.050</td>
      <td id="T_1a506_row5_col5" class="data row5 col5" >−1.83</td>
    </tr>
    <tr>
      <td id="T_1a506_row6_col0" class="data row6 col0" >φₚ⁻</td>
      <td id="T_1a506_row6_col1" class="data row6 col1" >0.200</td>
      <td id="T_1a506_row6_col2" class="data row6 col2" >0.194</td>
      <td id="T_1a506_row6_col3" class="data row6 col3" >0.051</td>
      <td id="T_1a506_row6_col4" class="data row6 col4" >−0.006</td>
      <td id="T_1a506_row6_col5" class="data row6 col5" >−0.12</td>
    </tr>
    <tr>
      <td id="T_1a506_row7_col0" class="data row7 col0" >φₙ⁺</td>
      <td id="T_1a506_row7_col1" class="data row7 col1" >0.200</td>
      <td id="T_1a506_row7_col2" class="data row7 col2" >0.259</td>
      <td id="T_1a506_row7_col3" class="data row7 col3" >0.033</td>
      <td id="T_1a506_row7_col4" class="data row7 col4" >0.059</td>
      <td id="T_1a506_row7_col5" class="data row7 col5" >1.79</td>
    </tr>
    <tr>
      <td id="T_1a506_row8_col0" class="data row8 col0" >φₙ⁻</td>
      <td id="T_1a506_row8_col1" class="data row8 col1" >0.100</td>
      <td id="T_1a506_row8_col2" class="data row8 col2" >0.147</td>
      <td id="T_1a506_row8_col3" class="data row8 col3" >0.039</td>
      <td id="T_1a506_row8_col4" class="data row8 col4" >0.047</td>
      <td id="T_1a506_row8_col5" class="data row8 col5" >1.20</td>
    </tr>
    <tr>
      <td id="T_1a506_row9_col0" class="data row9 col0" >σₚ</td>
      <td id="T_1a506_row9_col1" class="data row9 col1" >0.450</td>
      <td id="T_1a506_row9_col2" class="data row9 col2" >0.464</td>
      <td id="T_1a506_row9_col3" class="data row9 col3" >0.020</td>
      <td id="T_1a506_row9_col4" class="data row9 col4" >0.014</td>
      <td id="T_1a506_row9_col5" class="data row9 col5" >0.73</td>
    </tr>
    <tr>
      <td id="T_1a506_row10_col0" class="data row10 col0" >σₙ</td>
      <td id="T_1a506_row10_col1" class="data row10 col1" >0.300</td>
      <td id="T_1a506_row10_col2" class="data row10 col2" >0.252</td>
      <td id="T_1a506_row10_col3" class="data row10 col3" >0.020</td>
      <td id="T_1a506_row10_col4" class="data row10 col4" >−0.048</td>
      <td id="T_1a506_row10_col5" class="data row10 col5" >−2.36</td>
    </tr>
  </tbody>
</table>
</div>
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
    ["Good-environment shape $p$", "Bad-environment shape $n$", "Conditional volatility"],
):
    ax.plot(simulation.paths.loc[window, column], color=GRAY, lw=1.6, label="True")
    ax.plot(result.paths.loc[window, column], color=color, lw=1.1, label="Estimated")
    ax.set_title(title, loc="left")
    ax.legend(ncols=2, loc="upper right")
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
columns = {"p": "Good-environment shape p", "n": "Bad-environment shape n",
           "volatility": "Conditional volatility", "skewness": "Conditional skewness",
           "kurtosis": "Conditional kurtosis"}
table(pd.DataFrame({
    "Correlation": {columns[c]: np.corrcoef(simulation.paths[c], result.paths[c])[0, 1]
                    for c in columns},
    "Mean absolute error": {columns[c]: (simulation.paths[c] - result.paths[c]).abs().mean()
                            for c in columns},
    "Mean of true path": {columns[c]: simulation.paths[c].mean() for c in columns},
}), digits=4, label="Path", caption="Filtered paths at the estimates against the true paths")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [7]:</div><div class="bege-nb-output"><style type="text/css">
#T_8ab1b td.col0 {
  text-align: left;
}
#T_8ab1b  th.col0 {
  text-align: left;
}
</style>
<table id="T_8ab1b">
  <caption>Filtered paths at the estimates against the true paths</caption>
  <thead>
    <tr>
      <th id="T_8ab1b_level0_col0" class="col_heading level0 col0" >Path</th>
      <th id="T_8ab1b_level0_col1" class="col_heading level0 col1" >Correlation</th>
      <th id="T_8ab1b_level0_col2" class="col_heading level0 col2" >Mean absolute error</th>
      <th id="T_8ab1b_level0_col3" class="col_heading level0 col3" >Mean of true path</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td id="T_8ab1b_row0_col0" class="data row0 col0" >Good-environment shape p</td>
      <td id="T_8ab1b_row0_col1" class="data row0 col1" >0.9701</td>
      <td id="T_8ab1b_row0_col2" class="data row0 col2" >0.2769</td>
      <td id="T_8ab1b_row0_col3" class="data row0 col3" >2.2748</td>
    </tr>
    <tr>
      <td id="T_8ab1b_row1_col0" class="data row1 col0" >Bad-environment shape n</td>
      <td id="T_8ab1b_row1_col1" class="data row1 col1" >0.9984</td>
      <td id="T_8ab1b_row1_col2" class="data row1 col2" >1.3957</td>
      <td id="T_8ab1b_row1_col3" class="data row1 col3" >2.1638</td>
    </tr>
    <tr>
      <td id="T_8ab1b_row2_col0" class="data row2 col0" >Conditional volatility</td>
      <td id="T_8ab1b_row2_col1" class="data row2 col1" >0.9973</td>
      <td id="T_8ab1b_row2_col2" class="data row2 col2" >0.0079</td>
      <td id="T_8ab1b_row2_col3" class="data row2 col3" >0.7946</td>
    </tr>
    <tr>
      <td id="T_8ab1b_row3_col0" class="data row3 col0" >Conditional skewness</td>
      <td id="T_8ab1b_row3_col1" class="data row3 col1" >0.9984</td>
      <td id="T_8ab1b_row3_col2" class="data row3 col2" >0.0326</td>
      <td id="T_8ab1b_row3_col3" class="data row3 col3" >0.6542</td>
    </tr>
    <tr>
      <td id="T_8ab1b_row4_col0" class="data row4 col0" >Conditional kurtosis</td>
      <td id="T_8ab1b_row4_col1" class="data row4 col1" >0.9972</td>
      <td id="T_8ab1b_row4_col2" class="data row4 col2" >0.0488</td>
      <td id="T_8ab1b_row4_col3" class="data row4 col3" >4.7882</td>
    </tr>
  </tbody>
</table>
</div>
```

:::::

In this sample the estimated bad-environment shape runs above the truth while
$\sigma_n$ is estimated below it: shapes and scales partly trade off. The
conditional variance depends on $\sigma_p^2p_{t-1}+\sigma_n^2n_{t-1}$, so it
is tracked far more closely than either shape, as the table shows.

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
print(f"{len(runs.replication.unique())} replications, T = {', '.join(f'{t:,}' for t in sizes)}, "
      f"base seed {settings['seed']}")
```


```{raw} html
<div class="bege-nb-output"><pre>10 replications, T = 500, 1,000, 2,000, 4,000, 8,000, 16,000, 32,000, base seed 20261222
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
<div class="bege-nb-prompt">In [9]:</div>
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
<div class="bege-nb-prompt bege-nb-out">Out [9]:</div><div class="bege-nb-output"><style type="text/css">
</style>
<table id="T_63fe4">
  <caption>Fits per sample size: converged, with standard errors, at or above the log likelihood at the truth; local searches and mean time per fit</caption>
  <thead>
    <tr>
      <th id="T_63fe4_level0_col0" class="col_heading level0 col0" >T</th>
      <th id="T_63fe4_level0_col1" class="col_heading level0 col1" >Fits</th>
      <th id="T_63fe4_level0_col2" class="col_heading level0 col2" >Converged</th>
      <th id="T_63fe4_level0_col3" class="col_heading level0 col3" >With s.e.</th>
      <th id="T_63fe4_level0_col4" class="col_heading level0 col4" >≥ truth</th>
      <th id="T_63fe4_level0_col5" class="col_heading level0 col5" >Searches</th>
      <th id="T_63fe4_level0_col6" class="col_heading level0 col6" >Time (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td id="T_63fe4_row0_col0" class="data row0 col0" >500</td>
      <td id="T_63fe4_row0_col1" class="data row0 col1" >10</td>
      <td id="T_63fe4_row0_col2" class="data row0 col2" >10</td>
      <td id="T_63fe4_row0_col3" class="data row0 col3" >3</td>
      <td id="T_63fe4_row0_col4" class="data row0 col4" >10</td>
      <td id="T_63fe4_row0_col5" class="data row0 col5" >5</td>
      <td id="T_63fe4_row0_col6" class="data row0 col6" >19</td>
    </tr>
    <tr>
      <td id="T_63fe4_row1_col0" class="data row1 col0" >1,000</td>
      <td id="T_63fe4_row1_col1" class="data row1 col1" >10</td>
      <td id="T_63fe4_row1_col2" class="data row1 col2" >10</td>
      <td id="T_63fe4_row1_col3" class="data row1 col3" >5</td>
      <td id="T_63fe4_row1_col4" class="data row1 col4" >10</td>
      <td id="T_63fe4_row1_col5" class="data row1 col5" >5</td>
      <td id="T_63fe4_row1_col6" class="data row1 col6" >30</td>
    </tr>
    <tr>
      <td id="T_63fe4_row2_col0" class="data row2 col0" >2,000</td>
      <td id="T_63fe4_row2_col1" class="data row2 col1" >10</td>
      <td id="T_63fe4_row2_col2" class="data row2 col2" >10</td>
      <td id="T_63fe4_row2_col3" class="data row2 col3" >7</td>
      <td id="T_63fe4_row2_col4" class="data row2 col4" >10</td>
      <td id="T_63fe4_row2_col5" class="data row2 col5" >5</td>
      <td id="T_63fe4_row2_col6" class="data row2 col6" >53</td>
    </tr>
    <tr>
      <td id="T_63fe4_row3_col0" class="data row3 col0" >4,000</td>
      <td id="T_63fe4_row3_col1" class="data row3 col1" >10</td>
      <td id="T_63fe4_row3_col2" class="data row3 col2" >10</td>
      <td id="T_63fe4_row3_col3" class="data row3 col3" >8</td>
      <td id="T_63fe4_row3_col4" class="data row3 col4" >10</td>
      <td id="T_63fe4_row3_col5" class="data row3 col5" >5</td>
      <td id="T_63fe4_row3_col6" class="data row3 col6" >100</td>
    </tr>
    <tr>
      <td id="T_63fe4_row4_col0" class="data row4 col0" >8,000</td>
      <td id="T_63fe4_row4_col1" class="data row4 col1" >10</td>
      <td id="T_63fe4_row4_col2" class="data row4 col2" >10</td>
      <td id="T_63fe4_row4_col3" class="data row4 col3" >9</td>
      <td id="T_63fe4_row4_col4" class="data row4 col4" >10</td>
      <td id="T_63fe4_row4_col5" class="data row4 col5" >5</td>
      <td id="T_63fe4_row4_col6" class="data row4 col6" >188</td>
    </tr>
    <tr>
      <td id="T_63fe4_row5_col0" class="data row5 col0" >16,000</td>
      <td id="T_63fe4_row5_col1" class="data row5 col1" >10</td>
      <td id="T_63fe4_row5_col2" class="data row5 col2" >10</td>
      <td id="T_63fe4_row5_col3" class="data row5 col3" >9</td>
      <td id="T_63fe4_row5_col4" class="data row5 col4" >10</td>
      <td id="T_63fe4_row5_col5" class="data row5 col5" >5</td>
      <td id="T_63fe4_row5_col6" class="data row5 col6" >423</td>
    </tr>
    <tr>
      <td id="T_63fe4_row6_col0" class="data row6 col0" >32,000</td>
      <td id="T_63fe4_row6_col1" class="data row6 col1" >10</td>
      <td id="T_63fe4_row6_col2" class="data row6 col2" >10</td>
      <td id="T_63fe4_row6_col3" class="data row6 col3" >5</td>
      <td id="T_63fe4_row6_col4" class="data row6 col4" >10</td>
      <td id="T_63fe4_row6_col5" class="data row6 col5" >5</td>
      <td id="T_63fe4_row6_col6" class="data row6 col6" >791</td>
    </tr>
  </tbody>
</table>
</div>
```

:::::

### Estimates against T

Thin gray lines follow each replication as its sample grows, the blue line
is the median across replications, and the dashed line is the true value.
The horizontal axis is logarithmic. Where a few small-sample estimates lie so
far out that they would flatten the rest of a panel, the panel is cut and
triangles at its edge mark those estimates.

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


def vertical_range(values, true_value):
    """Cut a panel only when a few outliers would flatten the other estimates."""
    low, high = np.percentile(values, [5, 95])
    low, high = min(low, true_value), max(high, true_value)
    if values.max() - values.min() <= 3 * (high - low):
        return None
    pad = 0.3 * (high - low)
    return low - pad, high + pad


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
    span = vertical_range(block.estimate.to_numpy(), settings["truth"][name])
    if span is not None:
        ax.set_ylim(*span)
        for side, marker in ((0, "v"), (1, "^")):
            out = block[block.estimate < span[0]] if side == 0 else block[block.estimate > span[1]]
            ax.scatter(out.nobs, np.full(len(out), span[side]), marker=marker, s=22, color=GRAY,
                       clip_on=False, zorder=3, label="Estimate off the scale")
    ax.set_title(TEX[name], loc="left")
    size_axis(ax)
for ax in axes[-1]:
    ax.set_xlabel("Observations T")
for ax in axes.ravel()[len(names):]:
    ax.axis("off")
legend = {}
for ax in axes.ravel():
    for handle, label in zip(*ax.get_legend_handles_labels()):
        legend.setdefault(label, handle)
fig.legend(legend.values(), legend.keys(), loc="outside lower center", ncols=len(legend))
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
bias = summary.pivot(index="parameter", columns="nobs", values="bias").loc[names]
table(bias.rename(index=SYMBOL), label="Parameter",
      caption="Bias (mean estimate minus true value), by sample size T")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [11]:</div><div class="bege-nb-output"><style type="text/css">
#T_255cc td.col0 {
  text-align: left;
}
#T_255cc  th.col0 {
  text-align: left;
}
</style>
<table id="T_255cc">
  <caption>Bias (mean estimate minus true value), by sample size T</caption>
  <thead>
    <tr>
      <th id="T_255cc_level0_col0" class="col_heading level0 col0" >Parameter</th>
      <th id="T_255cc_level0_col1" class="col_heading level0 col1" >500</th>
      <th id="T_255cc_level0_col2" class="col_heading level0 col2" >1,000</th>
      <th id="T_255cc_level0_col3" class="col_heading level0 col3" >2,000</th>
      <th id="T_255cc_level0_col4" class="col_heading level0 col4" >4,000</th>
      <th id="T_255cc_level0_col5" class="col_heading level0 col5" >8,000</th>
      <th id="T_255cc_level0_col6" class="col_heading level0 col6" >16,000</th>
      <th id="T_255cc_level0_col7" class="col_heading level0 col7" >32,000</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td id="T_255cc_row0_col0" class="data row0 col0" >c</td>
      <td id="T_255cc_row0_col1" class="data row0 col1" >−0.015</td>
      <td id="T_255cc_row0_col2" class="data row0 col2" >−0.002</td>
      <td id="T_255cc_row0_col3" class="data row0 col3" >−0.008</td>
      <td id="T_255cc_row0_col4" class="data row0 col4" >0.001</td>
      <td id="T_255cc_row0_col5" class="data row0 col5" >0.002</td>
      <td id="T_255cc_row0_col6" class="data row0 col6" >0.003</td>
      <td id="T_255cc_row0_col7" class="data row0 col7" >0.001</td>
    </tr>
    <tr>
      <td id="T_255cc_row1_col0" class="data row1 col0" >p₀</td>
      <td id="T_255cc_row1_col1" class="data row1 col1" >0.184</td>
      <td id="T_255cc_row1_col2" class="data row1 col2" >0.241</td>
      <td id="T_255cc_row1_col3" class="data row1 col3" >0.052</td>
      <td id="T_255cc_row1_col4" class="data row1 col4" >0.070</td>
      <td id="T_255cc_row1_col5" class="data row1 col5" >0.054</td>
      <td id="T_255cc_row1_col6" class="data row1 col6" >0.024</td>
      <td id="T_255cc_row1_col7" class="data row1 col7" >0.019</td>
    </tr>
    <tr>
      <td id="T_255cc_row2_col0" class="data row2 col0" >n₀</td>
      <td id="T_255cc_row2_col1" class="data row2 col1" >0.127</td>
      <td id="T_255cc_row2_col2" class="data row2 col2" >0.019</td>
      <td id="T_255cc_row2_col3" class="data row2 col3" >0.191</td>
      <td id="T_255cc_row2_col4" class="data row2 col4" >0.058</td>
      <td id="T_255cc_row2_col5" class="data row2 col5" >0.023</td>
      <td id="T_255cc_row2_col6" class="data row2 col6" >0.000</td>
      <td id="T_255cc_row2_col7" class="data row2 col7" >−0.001</td>
    </tr>
    <tr>
      <td id="T_255cc_row3_col0" class="data row3 col0" >ρₚ</td>
      <td id="T_255cc_row3_col1" class="data row3 col1" >−0.046</td>
      <td id="T_255cc_row3_col2" class="data row3 col2" >−0.088</td>
      <td id="T_255cc_row3_col3" class="data row3 col3" >−0.015</td>
      <td id="T_255cc_row3_col4" class="data row3 col4" >−0.018</td>
      <td id="T_255cc_row3_col5" class="data row3 col5" >−0.014</td>
      <td id="T_255cc_row3_col6" class="data row3 col6" >−0.010</td>
      <td id="T_255cc_row3_col7" class="data row3 col7" >−0.012</td>
    </tr>
    <tr>
      <td id="T_255cc_row4_col0" class="data row4 col0" >ρₙ</td>
      <td id="T_255cc_row4_col1" class="data row4 col1" >0.057</td>
      <td id="T_255cc_row4_col2" class="data row4 col2" >0.044</td>
      <td id="T_255cc_row4_col3" class="data row4 col3" >0.029</td>
      <td id="T_255cc_row4_col4" class="data row4 col4" >−0.002</td>
      <td id="T_255cc_row4_col5" class="data row4 col5" >0.010</td>
      <td id="T_255cc_row4_col6" class="data row4 col6" >0.002</td>
      <td id="T_255cc_row4_col7" class="data row4 col7" >0.010</td>
    </tr>
    <tr>
      <td id="T_255cc_row5_col0" class="data row5 col0" >φₚ⁺</td>
      <td id="T_255cc_row5_col1" class="data row5 col1" >0.021</td>
      <td id="T_255cc_row5_col2" class="data row5 col2" >0.018</td>
      <td id="T_255cc_row5_col3" class="data row5 col3" >0.017</td>
      <td id="T_255cc_row5_col4" class="data row5 col4" >0.003</td>
      <td id="T_255cc_row5_col5" class="data row5 col5" >0.010</td>
      <td id="T_255cc_row5_col6" class="data row5 col6" >0.009</td>
      <td id="T_255cc_row5_col7" class="data row5 col7" >0.004</td>
    </tr>
    <tr>
      <td id="T_255cc_row6_col0" class="data row6 col0" >φₚ⁻</td>
      <td id="T_255cc_row6_col1" class="data row6 col1" >0.015</td>
      <td id="T_255cc_row6_col2" class="data row6 col2" >0.005</td>
      <td id="T_255cc_row6_col3" class="data row6 col3" >0.011</td>
      <td id="T_255cc_row6_col4" class="data row6 col4" >0.002</td>
      <td id="T_255cc_row6_col5" class="data row6 col5" >0.010</td>
      <td id="T_255cc_row6_col6" class="data row6 col6" >0.004</td>
      <td id="T_255cc_row6_col7" class="data row6 col7" >0.003</td>
    </tr>
    <tr>
      <td id="T_255cc_row7_col0" class="data row7 col0" >φₙ⁺</td>
      <td id="T_255cc_row7_col1" class="data row7 col1" >−0.026</td>
      <td id="T_255cc_row7_col2" class="data row7 col2" >−0.007</td>
      <td id="T_255cc_row7_col3" class="data row7 col3" >−0.025</td>
      <td id="T_255cc_row7_col4" class="data row7 col4" >−0.005</td>
      <td id="T_255cc_row7_col5" class="data row7 col5" >−0.011</td>
      <td id="T_255cc_row7_col6" class="data row7 col6" >−0.010</td>
      <td id="T_255cc_row7_col7" class="data row7 col7" >−0.004</td>
    </tr>
    <tr>
      <td id="T_255cc_row8_col0" class="data row8 col0" >φₙ⁻</td>
      <td id="T_255cc_row8_col1" class="data row8 col1" >−0.055</td>
      <td id="T_255cc_row8_col2" class="data row8 col2" >−0.035</td>
      <td id="T_255cc_row8_col3" class="data row8 col3" >−0.012</td>
      <td id="T_255cc_row8_col4" class="data row8 col4" >0.003</td>
      <td id="T_255cc_row8_col5" class="data row8 col5" >−0.006</td>
      <td id="T_255cc_row8_col6" class="data row8 col6" >0.003</td>
      <td id="T_255cc_row8_col7" class="data row8 col7" >0.000</td>
    </tr>
    <tr>
      <td id="T_255cc_row9_col0" class="data row9 col0" >σₚ</td>
      <td id="T_255cc_row9_col1" class="data row9 col1" >−0.050</td>
      <td id="T_255cc_row9_col2" class="data row9 col2" >−0.006</td>
      <td id="T_255cc_row9_col3" class="data row9 col3" >0.001</td>
      <td id="T_255cc_row9_col4" class="data row9 col4" >−0.012</td>
      <td id="T_255cc_row9_col5" class="data row9 col5" >−0.014</td>
      <td id="T_255cc_row9_col6" class="data row9 col6" >−0.004</td>
      <td id="T_255cc_row9_col7" class="data row9 col7" >0.003</td>
    </tr>
    <tr>
      <td id="T_255cc_row10_col0" class="data row10 col0" >σₙ</td>
      <td id="T_255cc_row10_col1" class="data row10 col1" >0.014</td>
      <td id="T_255cc_row10_col2" class="data row10 col2" >0.018</td>
      <td id="T_255cc_row10_col3" class="data row10 col3" >0.016</td>
      <td id="T_255cc_row10_col4" class="data row10 col4" >0.003</td>
      <td id="T_255cc_row10_col5" class="data row10 col5" >−0.005</td>
      <td id="T_255cc_row10_col6" class="data row10 col6" >0.002</td>
      <td id="T_255cc_row10_col7" class="data row10 col7" >−0.002</td>
    </tr>
  </tbody>
</table>
</div>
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
    ax.set_yscale("log")
    ax.set_title(TEX[name], loc="left")
    size_axis(ax)
    ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
for ax in axes[-1]:
    ax.set_xlabel("Observations T")
for ax in axes.ravel()[len(names):]:
    ax.axis("off")
handles, labels = axes.ravel()[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=2)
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
rmse["Slope, all T"] = slope(sizes)
rmse[f"Slope, T ≥ {upper[0]:,}"] = slope(upper)
table(rmse.rename(index=SYMBOL), digits=dict.fromkeys(sizes, 4), label="Parameter",
      caption="RMSE by sample size T, and the slope of log RMSE on log T")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [13]:</div><div class="bege-nb-output"><style type="text/css">
#T_ead1a td.col0 {
  text-align: left;
}
#T_ead1a  th.col0 {
  text-align: left;
}
</style>
<table id="T_ead1a">
  <caption>RMSE by sample size T, and the slope of log RMSE on log T</caption>
  <thead>
    <tr>
      <th id="T_ead1a_level0_col0" class="col_heading level0 col0" >Parameter</th>
      <th id="T_ead1a_level0_col1" class="col_heading level0 col1" >500</th>
      <th id="T_ead1a_level0_col2" class="col_heading level0 col2" >1,000</th>
      <th id="T_ead1a_level0_col3" class="col_heading level0 col3" >2,000</th>
      <th id="T_ead1a_level0_col4" class="col_heading level0 col4" >4,000</th>
      <th id="T_ead1a_level0_col5" class="col_heading level0 col5" >8,000</th>
      <th id="T_ead1a_level0_col6" class="col_heading level0 col6" >16,000</th>
      <th id="T_ead1a_level0_col7" class="col_heading level0 col7" >32,000</th>
      <th id="T_ead1a_level0_col8" class="col_heading level0 col8" >Slope, all T</th>
      <th id="T_ead1a_level0_col9" class="col_heading level0 col9" >Slope, T ≥ 4,000</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td id="T_ead1a_row0_col0" class="data row0 col0" >c</td>
      <td id="T_ead1a_row0_col1" class="data row0 col1" >0.0310</td>
      <td id="T_ead1a_row0_col2" class="data row0 col2" >0.0184</td>
      <td id="T_ead1a_row0_col3" class="data row0 col3" >0.0189</td>
      <td id="T_ead1a_row0_col4" class="data row0 col4" >0.0141</td>
      <td id="T_ead1a_row0_col5" class="data row0 col5" >0.0065</td>
      <td id="T_ead1a_row0_col6" class="data row0 col6" >0.0071</td>
      <td id="T_ead1a_row0_col7" class="data row0 col7" >0.0052</td>
      <td id="T_ead1a_row0_col8" class="data row0 col8" >−0.430</td>
      <td id="T_ead1a_row0_col9" class="data row0 col9" >−0.420</td>
    </tr>
    <tr>
      <td id="T_ead1a_row1_col0" class="data row1 col0" >p₀</td>
      <td id="T_ead1a_row1_col1" class="data row1 col1" >0.6305</td>
      <td id="T_ead1a_row1_col2" class="data row1 col2" >0.7124</td>
      <td id="T_ead1a_row1_col3" class="data row1 col3" >0.2524</td>
      <td id="T_ead1a_row1_col4" class="data row1 col4" >0.2096</td>
      <td id="T_ead1a_row1_col5" class="data row1 col5" >0.1252</td>
      <td id="T_ead1a_row1_col6" class="data row1 col6" >0.0509</td>
      <td id="T_ead1a_row1_col7" class="data row1 col7" >0.0402</td>
      <td id="T_ead1a_row1_col8" class="data row1 col8" >−0.733</td>
      <td id="T_ead1a_row1_col9" class="data row1 col9" >−0.844</td>
    </tr>
    <tr>
      <td id="T_ead1a_row2_col0" class="data row2 col0" >n₀</td>
      <td id="T_ead1a_row2_col1" class="data row2 col1" >0.6297</td>
      <td id="T_ead1a_row2_col2" class="data row2 col2" >0.3901</td>
      <td id="T_ead1a_row2_col3" class="data row2 col3" >0.6676</td>
      <td id="T_ead1a_row2_col4" class="data row2 col4" >0.2881</td>
      <td id="T_ead1a_row2_col5" class="data row2 col5" >0.1156</td>
      <td id="T_ead1a_row2_col6" class="data row2 col6" >0.0632</td>
      <td id="T_ead1a_row2_col7" class="data row2 col7" >0.0372</td>
      <td id="T_ead1a_row2_col8" class="data row2 col8" >−0.715</td>
      <td id="T_ead1a_row2_col9" class="data row2 col9" >−0.973</td>
    </tr>
    <tr>
      <td id="T_ead1a_row3_col0" class="data row3 col0" >ρₚ</td>
      <td id="T_ead1a_row3_col1" class="data row3 col1" >0.2091</td>
      <td id="T_ead1a_row3_col2" class="data row3 col2" >0.2600</td>
      <td id="T_ead1a_row3_col3" class="data row3 col3" >0.0835</td>
      <td id="T_ead1a_row3_col4" class="data row3 col4" >0.0873</td>
      <td id="T_ead1a_row3_col5" class="data row3 col5" >0.0525</td>
      <td id="T_ead1a_row3_col6" class="data row3 col6" >0.0226</td>
      <td id="T_ead1a_row3_col7" class="data row3 col7" >0.0201</td>
      <td id="T_ead1a_row3_col8" class="data row3 col8" >−0.638</td>
      <td id="T_ead1a_row3_col9" class="data row3 col9" >−0.757</td>
    </tr>
    <tr>
      <td id="T_ead1a_row4_col0" class="data row4 col0" >ρₙ</td>
      <td id="T_ead1a_row4_col1" class="data row4 col1" >0.1917</td>
      <td id="T_ead1a_row4_col2" class="data row4 col2" >0.1590</td>
      <td id="T_ead1a_row4_col3" class="data row4 col3" >0.0764</td>
      <td id="T_ead1a_row4_col4" class="data row4 col4" >0.0794</td>
      <td id="T_ead1a_row4_col5" class="data row4 col5" >0.0440</td>
      <td id="T_ead1a_row4_col6" class="data row4 col6" >0.0217</td>
      <td id="T_ead1a_row4_col7" class="data row4 col7" >0.0158</td>
      <td id="T_ead1a_row4_col8" class="data row4 col8" >−0.620</td>
      <td id="T_ead1a_row4_col9" class="data row4 col9" >−0.801</td>
    </tr>
    <tr>
      <td id="T_ead1a_row5_col0" class="data row5 col0" >φₚ⁺</td>
      <td id="T_ead1a_row5_col1" class="data row5 col1" >0.1215</td>
      <td id="T_ead1a_row5_col2" class="data row5 col2" >0.0772</td>
      <td id="T_ead1a_row5_col3" class="data row5 col3" >0.0634</td>
      <td id="T_ead1a_row5_col4" class="data row5 col4" >0.0530</td>
      <td id="T_ead1a_row5_col5" class="data row5 col5" >0.0308</td>
      <td id="T_ead1a_row5_col6" class="data row5 col6" >0.0210</td>
      <td id="T_ead1a_row5_col7" class="data row5 col7" >0.0133</td>
      <td id="T_ead1a_row5_col8" class="data row5 col8" >−0.513</td>
      <td id="T_ead1a_row5_col9" class="data row5 col9" >−0.653</td>
    </tr>
    <tr>
      <td id="T_ead1a_row6_col0" class="data row6 col0" >φₚ⁻</td>
      <td id="T_ead1a_row6_col1" class="data row6 col1" >0.1501</td>
      <td id="T_ead1a_row6_col2" class="data row6 col2" >0.0883</td>
      <td id="T_ead1a_row6_col3" class="data row6 col3" >0.0738</td>
      <td id="T_ead1a_row6_col4" class="data row6 col4" >0.0363</td>
      <td id="T_ead1a_row6_col5" class="data row6 col5" >0.0541</td>
      <td id="T_ead1a_row6_col6" class="data row6 col6" >0.0222</td>
      <td id="T_ead1a_row6_col7" class="data row6 col7" >0.0183</td>
      <td id="T_ead1a_row6_col8" class="data row6 col8" >−0.484</td>
      <td id="T_ead1a_row6_col9" class="data row6 col9" >−0.426</td>
    </tr>
    <tr>
      <td id="T_ead1a_row7_col0" class="data row7 col0" >φₙ⁺</td>
      <td id="T_ead1a_row7_col1" class="data row7 col1" >0.1171</td>
      <td id="T_ead1a_row7_col2" class="data row7 col2" >0.0807</td>
      <td id="T_ead1a_row7_col3" class="data row7 col3" >0.0712</td>
      <td id="T_ead1a_row7_col4" class="data row7 col4" >0.0526</td>
      <td id="T_ead1a_row7_col5" class="data row7 col5" >0.0260</td>
      <td id="T_ead1a_row7_col6" class="data row7 col6" >0.0210</td>
      <td id="T_ead1a_row7_col7" class="data row7 col7" >0.0093</td>
      <td id="T_ead1a_row7_col8" class="data row7 col8" >−0.582</td>
      <td id="T_ead1a_row7_col9" class="data row7 col9" >−0.781</td>
    </tr>
    <tr>
      <td id="T_ead1a_row8_col0" class="data row8 col0" >φₙ⁻</td>
      <td id="T_ead1a_row8_col1" class="data row8 col1" >0.0886</td>
      <td id="T_ead1a_row8_col2" class="data row8 col2" >0.0556</td>
      <td id="T_ead1a_row8_col3" class="data row8 col3" >0.0534</td>
      <td id="T_ead1a_row8_col4" class="data row8 col4" >0.0353</td>
      <td id="T_ead1a_row8_col5" class="data row8 col5" >0.0385</td>
      <td id="T_ead1a_row8_col6" class="data row8 col6" >0.0230</td>
      <td id="T_ead1a_row8_col7" class="data row8 col7" >0.0125</td>
      <td id="T_ead1a_row8_col8" class="data row8 col8" >−0.410</td>
      <td id="T_ead1a_row8_col9" class="data row8 col9" >−0.523</td>
    </tr>
    <tr>
      <td id="T_ead1a_row9_col0" class="data row9 col0" >σₚ</td>
      <td id="T_ead1a_row9_col1" class="data row9 col1" >0.0871</td>
      <td id="T_ead1a_row9_col2" class="data row9 col2" >0.0678</td>
      <td id="T_ead1a_row9_col3" class="data row9 col3" >0.0798</td>
      <td id="T_ead1a_row9_col4" class="data row9 col4" >0.0520</td>
      <td id="T_ead1a_row9_col5" class="data row9 col5" >0.0280</td>
      <td id="T_ead1a_row9_col6" class="data row9 col6" >0.0164</td>
      <td id="T_ead1a_row9_col7" class="data row9 col7" >0.0114</td>
      <td id="T_ead1a_row9_col8" class="data row9 col8" >−0.515</td>
      <td id="T_ead1a_row9_col9" class="data row9 col9" >−0.734</td>
    </tr>
    <tr>
      <td id="T_ead1a_row10_col0" class="data row10 col0" >σₙ</td>
      <td id="T_ead1a_row10_col1" class="data row10 col1" >0.1239</td>
      <td id="T_ead1a_row10_col2" class="data row10 col2" >0.1230</td>
      <td id="T_ead1a_row10_col3" class="data row10 col3" >0.0833</td>
      <td id="T_ead1a_row10_col4" class="data row10 col4" >0.0441</td>
      <td id="T_ead1a_row10_col5" class="data row10 col5" >0.0280</td>
      <td id="T_ead1a_row10_col6" class="data row10 col6" >0.0216</td>
      <td id="T_ead1a_row10_col7" class="data row10 col7" >0.0144</td>
      <td id="T_ead1a_row10_col8" class="data row10 col8" >−0.568</td>
      <td id="T_ead1a_row10_col9" class="data row10 col9" >−0.522</td>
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
standard errors. With at most ten intervals per entry, its sampling error is
about ±0.07 around 0.95; the last row pools all parameters.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [14]:</div>
```

```python
coverage = summary.pivot(index="parameter", columns="nobs", values="coverage_95").loc[names]
coverage = coverage.rename(index=SYMBOL)
coverage.loc["All parameters"] = estimates.covered.astype(float).groupby(estimates.nobs).mean()
table(coverage, digits=2, label="Parameter",
      caption="Share of 95% intervals that contain the true value, by sample size T")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [14]:</div><div class="bege-nb-output"><style type="text/css">
#T_afca7 td.col0 {
  text-align: left;
}
#T_afca7  th.col0 {
  text-align: left;
}
</style>
<table id="T_afca7">
  <caption>Share of 95% intervals that contain the true value, by sample size T</caption>
  <thead>
    <tr>
      <th id="T_afca7_level0_col0" class="col_heading level0 col0" >Parameter</th>
      <th id="T_afca7_level0_col1" class="col_heading level0 col1" >500</th>
      <th id="T_afca7_level0_col2" class="col_heading level0 col2" >1,000</th>
      <th id="T_afca7_level0_col3" class="col_heading level0 col3" >2,000</th>
      <th id="T_afca7_level0_col4" class="col_heading level0 col4" >4,000</th>
      <th id="T_afca7_level0_col5" class="col_heading level0 col5" >8,000</th>
      <th id="T_afca7_level0_col6" class="col_heading level0 col6" >16,000</th>
      <th id="T_afca7_level0_col7" class="col_heading level0 col7" >32,000</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td id="T_afca7_row0_col0" class="data row0 col0" >c</td>
      <td id="T_afca7_row0_col1" class="data row0 col1" >1.00</td>
      <td id="T_afca7_row0_col2" class="data row0 col2" >1.00</td>
      <td id="T_afca7_row0_col3" class="data row0 col3" >0.86</td>
      <td id="T_afca7_row0_col4" class="data row0 col4" >1.00</td>
      <td id="T_afca7_row0_col5" class="data row0 col5" >1.00</td>
      <td id="T_afca7_row0_col6" class="data row0 col6" >1.00</td>
      <td id="T_afca7_row0_col7" class="data row0 col7" >1.00</td>
    </tr>
    <tr>
      <td id="T_afca7_row1_col0" class="data row1 col0" >p₀</td>
      <td id="T_afca7_row1_col1" class="data row1 col1" >0.67</td>
      <td id="T_afca7_row1_col2" class="data row1 col2" >0.60</td>
      <td id="T_afca7_row1_col3" class="data row1 col3" >0.71</td>
      <td id="T_afca7_row1_col4" class="data row1 col4" >1.00</td>
      <td id="T_afca7_row1_col5" class="data row1 col5" >1.00</td>
      <td id="T_afca7_row1_col6" class="data row1 col6" >1.00</td>
      <td id="T_afca7_row1_col7" class="data row1 col7" >0.80</td>
    </tr>
    <tr>
      <td id="T_afca7_row2_col0" class="data row2 col0" >n₀</td>
      <td id="T_afca7_row2_col1" class="data row2 col1" >0.33</td>
      <td id="T_afca7_row2_col2" class="data row2 col2" >0.60</td>
      <td id="T_afca7_row2_col3" class="data row2 col3" >0.71</td>
      <td id="T_afca7_row2_col4" class="data row2 col4" >0.88</td>
      <td id="T_afca7_row2_col5" class="data row2 col5" >1.00</td>
      <td id="T_afca7_row2_col6" class="data row2 col6" >0.89</td>
      <td id="T_afca7_row2_col7" class="data row2 col7" >1.00</td>
    </tr>
    <tr>
      <td id="T_afca7_row3_col0" class="data row3 col0" >ρₚ</td>
      <td id="T_afca7_row3_col1" class="data row3 col1" >0.67</td>
      <td id="T_afca7_row3_col2" class="data row3 col2" >0.60</td>
      <td id="T_afca7_row3_col3" class="data row3 col3" >0.86</td>
      <td id="T_afca7_row3_col4" class="data row3 col4" >0.88</td>
      <td id="T_afca7_row3_col5" class="data row3 col5" >1.00</td>
      <td id="T_afca7_row3_col6" class="data row3 col6" >1.00</td>
      <td id="T_afca7_row3_col7" class="data row3 col7" >0.80</td>
    </tr>
    <tr>
      <td id="T_afca7_row4_col0" class="data row4 col0" >ρₙ</td>
      <td id="T_afca7_row4_col1" class="data row4 col1" >0.67</td>
      <td id="T_afca7_row4_col2" class="data row4 col2" >0.60</td>
      <td id="T_afca7_row4_col3" class="data row4 col3" >1.00</td>
      <td id="T_afca7_row4_col4" class="data row4 col4" >0.88</td>
      <td id="T_afca7_row4_col5" class="data row4 col5" >1.00</td>
      <td id="T_afca7_row4_col6" class="data row4 col6" >1.00</td>
      <td id="T_afca7_row4_col7" class="data row4 col7" >1.00</td>
    </tr>
    <tr>
      <td id="T_afca7_row5_col0" class="data row5 col0" >φₚ⁺</td>
      <td id="T_afca7_row5_col1" class="data row5 col1" >1.00</td>
      <td id="T_afca7_row5_col2" class="data row5 col2" >0.80</td>
      <td id="T_afca7_row5_col3" class="data row5 col3" >1.00</td>
      <td id="T_afca7_row5_col4" class="data row5 col4" >1.00</td>
      <td id="T_afca7_row5_col5" class="data row5 col5" >1.00</td>
      <td id="T_afca7_row5_col6" class="data row5 col6" >1.00</td>
      <td id="T_afca7_row5_col7" class="data row5 col7" >1.00</td>
    </tr>
    <tr>
      <td id="T_afca7_row6_col0" class="data row6 col0" >φₚ⁻</td>
      <td id="T_afca7_row6_col1" class="data row6 col1" >0.33</td>
      <td id="T_afca7_row6_col2" class="data row6 col2" >0.80</td>
      <td id="T_afca7_row6_col3" class="data row6 col3" >1.00</td>
      <td id="T_afca7_row6_col4" class="data row6 col4" >1.00</td>
      <td id="T_afca7_row6_col5" class="data row6 col5" >0.89</td>
      <td id="T_afca7_row6_col6" class="data row6 col6" >1.00</td>
      <td id="T_afca7_row6_col7" class="data row6 col7" >1.00</td>
    </tr>
    <tr>
      <td id="T_afca7_row7_col0" class="data row7 col0" >φₙ⁺</td>
      <td id="T_afca7_row7_col1" class="data row7 col1" >1.00</td>
      <td id="T_afca7_row7_col2" class="data row7 col2" >0.80</td>
      <td id="T_afca7_row7_col3" class="data row7 col3" >0.71</td>
      <td id="T_afca7_row7_col4" class="data row7 col4" >0.88</td>
      <td id="T_afca7_row7_col5" class="data row7 col5" >1.00</td>
      <td id="T_afca7_row7_col6" class="data row7 col6" >1.00</td>
      <td id="T_afca7_row7_col7" class="data row7 col7" >1.00</td>
    </tr>
    <tr>
      <td id="T_afca7_row8_col0" class="data row8 col0" >φₙ⁻</td>
      <td id="T_afca7_row8_col1" class="data row8 col1" >1.00</td>
      <td id="T_afca7_row8_col2" class="data row8 col2" >0.80</td>
      <td id="T_afca7_row8_col3" class="data row8 col3" >1.00</td>
      <td id="T_afca7_row8_col4" class="data row8 col4" >1.00</td>
      <td id="T_afca7_row8_col5" class="data row8 col5" >1.00</td>
      <td id="T_afca7_row8_col6" class="data row8 col6" >1.00</td>
      <td id="T_afca7_row8_col7" class="data row8 col7" >1.00</td>
    </tr>
    <tr>
      <td id="T_afca7_row9_col0" class="data row9 col0" >σₚ</td>
      <td id="T_afca7_row9_col1" class="data row9 col1" >1.00</td>
      <td id="T_afca7_row9_col2" class="data row9 col2" >1.00</td>
      <td id="T_afca7_row9_col3" class="data row9 col3" >0.71</td>
      <td id="T_afca7_row9_col4" class="data row9 col4" >0.75</td>
      <td id="T_afca7_row9_col5" class="data row9 col5" >0.89</td>
      <td id="T_afca7_row9_col6" class="data row9 col6" >0.89</td>
      <td id="T_afca7_row9_col7" class="data row9 col7" >1.00</td>
    </tr>
    <tr>
      <td id="T_afca7_row10_col0" class="data row10 col0" >σₙ</td>
      <td id="T_afca7_row10_col1" class="data row10 col1" >0.67</td>
      <td id="T_afca7_row10_col2" class="data row10 col2" >1.00</td>
      <td id="T_afca7_row10_col3" class="data row10 col3" >0.71</td>
      <td id="T_afca7_row10_col4" class="data row10 col4" >1.00</td>
      <td id="T_afca7_row10_col5" class="data row10 col5" >1.00</td>
      <td id="T_afca7_row10_col6" class="data row10 col6" >0.78</td>
      <td id="T_afca7_row10_col7" class="data row10 col7" >1.00</td>
    </tr>
    <tr>
      <td id="T_afca7_row11_col0" class="data row11 col0" >All parameters</td>
      <td id="T_afca7_row11_col1" class="data row11 col1" >0.76</td>
      <td id="T_afca7_row11_col2" class="data row11 col2" >0.78</td>
      <td id="T_afca7_row11_col3" class="data row11 col3" >0.84</td>
      <td id="T_afca7_row11_col4" class="data row11 col4" >0.93</td>
      <td id="T_afca7_row11_col5" class="data row11 col5" >0.98</td>
      <td id="T_afca7_row11_col6" class="data row11 col6" >0.96</td>
      <td id="T_afca7_row11_col7" class="data row11 col7" >0.96</td>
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
<div class="bege-nb-prompt">In [15]:</div>
```

```python
ratio = summary.assign(ratio=summary.mean_std_error / summary.rmse).pivot(
    index="parameter", columns="nobs", values="ratio").loc[names]
table(ratio.rename(index=SYMBOL), digits=2, label="Parameter",
      caption="Mean standard error divided by RMSE, by sample size T")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [15]:</div><div class="bege-nb-output"><style type="text/css">
#T_db63b td.col0 {
  text-align: left;
}
#T_db63b  th.col0 {
  text-align: left;
}
</style>
<table id="T_db63b">
  <caption>Mean standard error divided by RMSE, by sample size T</caption>
  <thead>
    <tr>
      <th id="T_db63b_level0_col0" class="col_heading level0 col0" >Parameter</th>
      <th id="T_db63b_level0_col1" class="col_heading level0 col1" >500</th>
      <th id="T_db63b_level0_col2" class="col_heading level0 col2" >1,000</th>
      <th id="T_db63b_level0_col3" class="col_heading level0 col3" >2,000</th>
      <th id="T_db63b_level0_col4" class="col_heading level0 col4" >4,000</th>
      <th id="T_db63b_level0_col5" class="col_heading level0 col5" >8,000</th>
      <th id="T_db63b_level0_col6" class="col_heading level0 col6" >16,000</th>
      <th id="T_db63b_level0_col7" class="col_heading level0 col7" >32,000</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td id="T_db63b_row0_col0" class="data row0 col0" >c</td>
      <td id="T_db63b_row0_col1" class="data row0 col1" >1.01</td>
      <td id="T_db63b_row0_col2" class="data row0 col2" >1.30</td>
      <td id="T_db63b_row0_col3" class="data row0 col3" >0.90</td>
      <td id="T_db63b_row0_col4" class="data row0 col4" >0.86</td>
      <td id="T_db63b_row0_col5" class="data row0 col5" >1.31</td>
      <td id="T_db63b_row0_col6" class="data row0 col6" >0.85</td>
      <td id="T_db63b_row0_col7" class="data row0 col7" >0.82</td>
    </tr>
    <tr>
      <td id="T_db63b_row1_col0" class="data row1 col0" >p₀</td>
      <td id="T_db63b_row1_col1" class="data row1 col1" >0.25</td>
      <td id="T_db63b_row1_col2" class="data row1 col2" >0.23</td>
      <td id="T_db63b_row1_col3" class="data row1 col3" >0.62</td>
      <td id="T_db63b_row1_col4" class="data row1 col4" >0.81</td>
      <td id="T_db63b_row1_col5" class="data row1 col5" >1.22</td>
      <td id="T_db63b_row1_col6" class="data row1 col6" >1.64</td>
      <td id="T_db63b_row1_col7" class="data row1 col7" >1.14</td>
    </tr>
    <tr>
      <td id="T_db63b_row2_col0" class="data row2 col0" >n₀</td>
      <td id="T_db63b_row2_col1" class="data row2 col1" >0.52</td>
      <td id="T_db63b_row2_col2" class="data row2 col2" >0.34</td>
      <td id="T_db63b_row2_col3" class="data row2 col3" >0.30</td>
      <td id="T_db63b_row2_col4" class="data row2 col4" >0.86</td>
      <td id="T_db63b_row2_col5" class="data row2 col5" >0.85</td>
      <td id="T_db63b_row2_col6" class="data row2 col6" >0.91</td>
      <td id="T_db63b_row2_col7" class="data row2 col7" >1.64</td>
    </tr>
    <tr>
      <td id="T_db63b_row3_col0" class="data row3 col0" >ρₚ</td>
      <td id="T_db63b_row3_col1" class="data row3 col1" >0.34</td>
      <td id="T_db63b_row3_col2" class="data row3 col2" >0.33</td>
      <td id="T_db63b_row3_col3" class="data row3 col3" >0.90</td>
      <td id="T_db63b_row3_col4" class="data row3 col4" >0.97</td>
      <td id="T_db63b_row3_col5" class="data row3 col5" >1.37</td>
      <td id="T_db63b_row3_col6" class="data row3 col6" >1.99</td>
      <td id="T_db63b_row3_col7" class="data row3 col7" >1.13</td>
    </tr>
    <tr>
      <td id="T_db63b_row4_col0" class="data row4 col0" >ρₙ</td>
      <td id="T_db63b_row4_col1" class="data row4 col1" >0.57</td>
      <td id="T_db63b_row4_col2" class="data row4 col2" >0.62</td>
      <td id="T_db63b_row4_col3" class="data row4 col3" >1.68</td>
      <td id="T_db63b_row4_col4" class="data row4 col4" >1.51</td>
      <td id="T_db63b_row4_col5" class="data row4 col5" >1.36</td>
      <td id="T_db63b_row4_col6" class="data row4 col6" >2.14</td>
      <td id="T_db63b_row4_col7" class="data row4 col7" >2.36</td>
    </tr>
    <tr>
      <td id="T_db63b_row5_col0" class="data row5 col0" >φₚ⁺</td>
      <td id="T_db63b_row5_col1" class="data row5 col1" >0.73</td>
      <td id="T_db63b_row5_col2" class="data row5 col2" >1.12</td>
      <td id="T_db63b_row5_col3" class="data row5 col3" >0.92</td>
      <td id="T_db63b_row5_col4" class="data row5 col4" >1.04</td>
      <td id="T_db63b_row5_col5" class="data row5 col5" >1.34</td>
      <td id="T_db63b_row5_col6" class="data row5 col6" >1.20</td>
      <td id="T_db63b_row5_col7" class="data row5 col7" >1.24</td>
    </tr>
    <tr>
      <td id="T_db63b_row6_col0" class="data row6 col0" >φₚ⁻</td>
      <td id="T_db63b_row6_col1" class="data row6 col1" >0.58</td>
      <td id="T_db63b_row6_col2" class="data row6 col2" >1.07</td>
      <td id="T_db63b_row6_col3" class="data row6 col3" >1.09</td>
      <td id="T_db63b_row6_col4" class="data row6 col4" >2.35</td>
      <td id="T_db63b_row6_col5" class="data row6 col5" >1.01</td>
      <td id="T_db63b_row6_col6" class="data row6 col6" >1.63</td>
      <td id="T_db63b_row6_col7" class="data row6 col7" >1.21</td>
    </tr>
    <tr>
      <td id="T_db63b_row7_col0" class="data row7 col0" >φₙ⁺</td>
      <td id="T_db63b_row7_col1" class="data row7 col1" >0.95</td>
      <td id="T_db63b_row7_col2" class="data row7 col2" >0.95</td>
      <td id="T_db63b_row7_col3" class="data row7 col3" >0.81</td>
      <td id="T_db63b_row7_col4" class="data row7 col4" >1.03</td>
      <td id="T_db63b_row7_col5" class="data row7 col5" >1.56</td>
      <td id="T_db63b_row7_col6" class="data row7 col6" >1.21</td>
      <td id="T_db63b_row7_col7" class="data row7 col7" >2.14</td>
    </tr>
    <tr>
      <td id="T_db63b_row8_col0" class="data row8 col0" >φₙ⁻</td>
      <td id="T_db63b_row8_col1" class="data row8 col1" >0.79</td>
      <td id="T_db63b_row8_col2" class="data row8 col2" >1.02</td>
      <td id="T_db63b_row8_col3" class="data row8 col3" >1.11</td>
      <td id="T_db63b_row8_col4" class="data row8 col4" >1.99</td>
      <td id="T_db63b_row8_col5" class="data row8 col5" >1.00</td>
      <td id="T_db63b_row8_col6" class="data row8 col6" >1.17</td>
      <td id="T_db63b_row8_col7" class="data row8 col7" >1.45</td>
    </tr>
    <tr>
      <td id="T_db63b_row9_col0" class="data row9 col0" >σₚ</td>
      <td id="T_db63b_row9_col1" class="data row9 col1" >1.03</td>
      <td id="T_db63b_row9_col2" class="data row9 col2" >0.82</td>
      <td id="T_db63b_row9_col3" class="data row9 col3" >0.51</td>
      <td id="T_db63b_row9_col4" class="data row9 col4" >0.74</td>
      <td id="T_db63b_row9_col5" class="data row9 col5" >0.86</td>
      <td id="T_db63b_row9_col6" class="data row9 col6" >0.87</td>
      <td id="T_db63b_row9_col7" class="data row9 col7" >1.10</td>
    </tr>
    <tr>
      <td id="T_db63b_row10_col0" class="data row10 col0" >σₙ</td>
      <td id="T_db63b_row10_col1" class="data row10 col1" >0.70</td>
      <td id="T_db63b_row10_col2" class="data row10 col2" >0.55</td>
      <td id="T_db63b_row10_col3" class="data row10 col3" >0.61</td>
      <td id="T_db63b_row10_col4" class="data row10 col4" >1.04</td>
      <td id="T_db63b_row10_col5" class="data row10 col5" >1.09</td>
      <td id="T_db63b_row10_col6" class="data row10 col6" >0.82</td>
      <td id="T_db63b_row10_col7" class="data row10 col7" >1.04</td>
    </tr>
  </tbody>
</table>
</div>
```

:::::

## What the study shows

Every fit converged and ended above the log likelihood at the truth. The
estimates of all eleven parameters close in on the true values as T grows.
The bias of the shape intercepts $p_0$ and $n_0$, the largest at small T,
falls from about 0.2 to below 0.02, and the RMSE of every parameter falls
roughly like $T^{-1/2}$ or faster.

Below T = 4,000 several fits put an intercept or a loading on the boundary
of the parameter space, zero, and report no standard errors (one more, at
T = 2,000, has an observation too close to the branch point), so small-sample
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
