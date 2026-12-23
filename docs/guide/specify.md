# 2. Specify the model

A BEGE model has three parts: a conditional mean $\mu_t$, an innovation
$u_t=y_t-\mu_t$ that follows the BEGE distribution, and a process for the two
gamma shapes $p_t$ and $n_t$. Choose each part by name: name the dependent
variable and the regressors, pick a mean and a volatility process, and the
package writes the equations and prepares the data.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [6]:</div>
```

```python
model = bg.BEGE(
    data,
    endog="Inflation",
    exog="SPF",
    mean="ARX",
    lags=1,
    volatility="full",
    start="1969Q2",
)
model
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
</style><section class="bege-summary"><h2>ARX(1) mean · Full BEGE</h2><div class="bege-spec"><div class="bege-spec-label">Mean</div><div><span class="math notranslate nohighlight">\(\displaystyle \mathrm{Inflation}_{t} = c + \rho_{1}\,\mathrm{Inflation}_{t-1} + \phi_{1}\,\mathrm{SPF}_{t} + u_t\)</span></div><div class="bege-spec-label">Innovation</div><div><span class="math notranslate nohighlight">\(\displaystyle u_t = \sigma_p\,(G_{p,t}-p_t) - \sigma_n\,(G_{n,t}-n_t),\quad G_{p,t}\sim\Gamma(p_t,1),\ G_{n,t}\sim\Gamma(n_t,1)\)</span></div><div class="bege-spec-label">Shapes</div><div><span class="math notranslate nohighlight">\(\displaystyle p_t = p_0 + \rho_p\,p_{t-1} + \frac{\phi_p^{+}(u_{t-1}^{+})^2 + \phi_p^{-}(u_{t-1}^{-})^2}{2\sigma_p^2}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle n_t = n_0 + \rho_n\,n_{t-1} + \frac{\phi_n^{+}(u_{t-1}^{+})^2 + \phi_n^{-}(u_{t-1}^{-})^2}{2\sigma_n^2}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle u_t^{+}=\max(u_t,0),\quad u_t^{-}=\min(u_t,0)\)</span></div><div class="bege-spec-label">Moments</div><div><span class="math notranslate nohighlight">\(\displaystyle V_t = p_t\sigma_p^2 + n_t\sigma_n^2\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle S_t = \frac{2\,(p_t\sigma_p^3 - n_t\sigma_n^3)}{V_t^{3/2}}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle K_t = 3 + \frac{6\,(p_t\sigma_p^4 + n_t\sigma_n^4)}{V_t^{2}}\)</span></div></div><p class="bege-note">Sample 1969Q2 – 2026Q3: 230 observations, quarterly. Parameters: c, rho_1, phi_1, p0, n0, rho_p, rho_n, phi_p_plus, phi_p_minus, phi_n_plus, phi_n_minus, sigma_p, sigma_n.</p></section></div>
```

:::::

A notebook displays the model as typeset equations. `print` writes the same
specification in plain text, which also works in a terminal:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [7]:</div>
```

```python
print(model)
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
Parameters: c, rho_1, phi_1, p0, n0, rho_p, rho_n, phi_p_plus, phi_p_minus, phi_n_plus, phi_n_minus, sigma_p, sigma_n
</pre></div>
```

:::::

## Mean processes

| `mean=` | Options | Conditional mean $\mu_t$ |
|---|---|---|
| `"zero"` | | $0$ |
| `"constant"` (default) | | $c$ |
| `"AR"` | `lags`, `intercept` | $c+\sum_i\rho_i y_{t-i}$ |
| `"ARX"` | `lags`, `exog`, `exog_lags`, `intercept` | $c+\sum_i\rho_i y_{t-i}+\sum_j\phi_j x_{j,t}$ |
| `"forecast"` | `exog` with one column | the supplied forecast $f_t$, with no coefficients |

The lag options follow statsmodels. As in `AutoReg`, `lags=4` includes lags
1 to 4 and `lags=[1, 4]` selects lags 1 and 4. As in `ARDL`, `exog_lags=1`
includes each regressor at lags 0 and 1, `exog_lags=[1]` uses only its
previous value, and a dict such as `{"SPF": [0, 4]}` sets lags by column.
Passing `lags` or `exog` without `mean` selects an ARX mean, and
`intercept=False` removes $c$.

An ARX mean with two inflation lags and SPF at lags 0 and 1:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [8]:</div>
```

```python
arx22 = bg.BEGE(data, endog="Inflation", exog="SPF", lags=2, exog_lags=1, start="1969Q2")
print(arx22.specification.lines()[0])
arx22.mean_terms.to_frame()
```


```{raw} html
<div class="bege-nb-output"><pre>Mean         Inflationₜ = c + ρ₁ Inflationₜ₋₁ + ρ₂ Inflationₜ₋₂ + φ₁ SPFₜ + φ₂ SPFₜ₋₁ + uₜ
</pre></div>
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
      <th>Variable</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>c</th>
      <td>Intercept</td>
    </tr>
    <tr>
      <th>rho_1</th>
      <td>Inflation[t-1]</td>
    </tr>
    <tr>
      <th>rho_2</th>
      <td>Inflation[t-2]</td>
    </tr>
    <tr>
      <th>phi_1</th>
      <td>SPF</td>
    </tr>
    <tr>
      <th>phi_2</th>
      <td>SPF[t-1]</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

The model builds the lagged columns itself. Inspect the regressors before
estimating:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [9]:</div>
```

```python
arx22.design_matrix.head(3)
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
      <th>c</th>
      <th>rho_1</th>
      <th>rho_2</th>
      <th>phi_1</th>
      <th>phi_2</th>
    </tr>
    <tr>
      <th>Date</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1969Q2</th>
      <td>1.0</td>
      <td>1.404494</td>
      <td>1.424501</td>
      <td>0.800000</td>
      <td>0.813008</td>
    </tr>
    <tr>
      <th>1969Q3</th>
      <td>1.0</td>
      <td>1.385042</td>
      <td>1.404494</td>
      <td>0.793651</td>
      <td>0.800000</td>
    </tr>
    <tr>
      <th>1969Q4</th>
      <td>1.0</td>
      <td>1.366120</td>
      <td>1.385042</td>
      <td>0.775194</td>
      <td>0.793651</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

## The estimation sample

By default, estimation starts once every lag is available. `start` sets the
first estimation date instead, and earlier rows still supply lagged values;
`hold_back=2` does the same by count, as in statsmodels `AutoReg`. Use one
sample for every model you plan to compare. `end` stops the sample early.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [10]:</div>
```

```python
for lags in (1, 2):
    candidate = bg.BEGE(data, endog="Inflation", exog="SPF", lags=lags, start="1969Q2")
    first, last = candidate.sample
    print(f"lags={lags}: {candidate.nobs} quarters, {first} to {last}")
```


```{raw} html
<div class="bege-nb-output"><pre>lags=1: 230 quarters, 1969Q2 to 2026Q3
lags=2: 230 quarters, 1969Q2 to 2026Q3
</pre></div>
```

:::::

## Volatility processes

The innovation is $u_t=\sigma_p(G_{p,t}-p_t)-\sigma_n(G_{n,t}-n_t)$ with
$G_{p,t}\sim\Gamma(p_t,1)$ and $G_{n,t}\sim\Gamma(n_t,1)$. Here, as in all
package output, each shape is dated by the observation it governs;
[volatility dynamics](../models.md#dates-in-the-package-output) writes the
same shapes $p_{t-1}$ and $n_{t-1}$, after the date at which they are known.
The volatility process says how the shapes respond to past innovations:

| `volatility=` | Process | Shapes respond to |
|---|---|---|
| `"constant"` | `ConstantBEGE` | nothing: both shapes are fixed |
| `"badgood"` | `BadGoodBEGE` | squared innovations, one loading per shape |
| `"inflationdeflation"` | `InflationDeflationBEGE` | positive shocks move $p_t$, negative shocks move $n_t$ |
| `"full"` (or `"gjr"`) | `FullBEGE` | positive and negative shocks separately, for each shape |
| `"egarch"` | `BEGEEGARCH` | size and sign of the standardized innovation, in logs |

Each process writes its own equations:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [11]:</div>
```

```python
for name in ["constant", "badgood", "inflationdeflation", "full", "egarch"]:
    process = bg.tsa.volatility_from_name(name)
    print(process.name)
    for _, text, _ in process.equations():
        print("    " + text)
```


```{raw} html
<div class="bege-nb-output"><pre>Constant BEGE
    pₜ = p̄,   nₜ = n̄
BadGood BEGE
    pₜ = p₀ + ρₚ pₜ₋₁ + φₚ uₜ₋₁² / (2σₚ²)
    nₜ = n₀ + ρₙ nₜ₋₁ + φₙ uₜ₋₁² / (2σₙ²)
InflationDeflation BEGE
    pₜ = p₀ + ρₚ pₜ₋₁ + φₚ⁺ (uₜ₋₁⁺)² / (2σₚ²)
    nₜ = n₀ + ρₙ nₜ₋₁ + φₙ⁻ (uₜ₋₁⁻)² / (2σₙ²)
    uₜ⁺ = max(uₜ, 0),  uₜ⁻ = min(uₜ, 0)
Full BEGE
    pₜ = p₀ + ρₚ pₜ₋₁ + [φₚ⁺ (uₜ₋₁⁺)² + φₚ⁻ (uₜ₋₁⁻)²] / (2σₚ²)
    nₜ = n₀ + ρₙ nₜ₋₁ + [φₙ⁺ (uₜ₋₁⁺)² + φₙ⁻ (uₜ₋₁⁻)²] / (2σₙ²)
    uₜ⁺ = max(uₜ, 0),  uₜ⁻ = min(uₜ, 0)
BEGE EGARCH
    ln pₜ = ωₚ + βₚ ln pₜ₋₁ + αₚ(|zₜ₋₁| − √(2/π)) + γₚ zₜ₋₁
    ln nₜ = ωₙ + βₙ ln nₜ₋₁ + αₙ(|zₜ₋₁| − √(2/π)) + γₙ zₜ₋₁
    zₜ = uₜ / √(pₜσₚ² + nₜσₙ²)
</pre></div>
```

:::::

The same parts are available as objects, for options that names cannot
carry: `bg.ARXMean(lags=[1, 4], exog_lags=1)` or
`bg.FullBEGE(shape_floor=1e-4, initial_state=[2.0, 1.0])`.

## Parameters and bounds

Parameter names follow the equations: `rho_1` is $\rho_1$ and `phi_p_plus`
is $\phi_p^+$. The search bounds scale with the data, so the same
specification works for returns in percent or in decimals.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [12]:</div>
```

```python
pd.DataFrame(model.bounds, index=model.parameter_names, columns=["lower", "upper"]).round(3)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [12]:</div><div class="bege-nb-output"><div>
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
      <th>lower</th>
      <th>upper</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>c</th>
      <td>-11.739</td>
      <td>11.739</td>
    </tr>
    <tr>
      <th>rho_1</th>
      <td>-1.000</td>
      <td>1.000</td>
    </tr>
    <tr>
      <th>phi_1</th>
      <td>-17.299</td>
      <td>17.299</td>
    </tr>
    <tr>
      <th>p0</th>
      <td>0.000</td>
      <td>10.000</td>
    </tr>
    <tr>
      <th>n0</th>
      <td>0.000</td>
      <td>10.000</td>
    </tr>
    <tr>
      <th>rho_p</th>
      <td>0.000</td>
      <td>1.000</td>
    </tr>
    <tr>
      <th>rho_n</th>
      <td>0.000</td>
      <td>1.000</td>
    </tr>
    <tr>
      <th>phi_p_plus</th>
      <td>0.000</td>
      <td>2.000</td>
    </tr>
    <tr>
      <th>phi_p_minus</th>
      <td>0.000</td>
      <td>2.000</td>
    </tr>
    <tr>
      <th>phi_n_plus</th>
      <td>0.000</td>
      <td>2.000</td>
    </tr>
    <tr>
      <th>phi_n_minus</th>
      <td>0.000</td>
      <td>2.000</td>
    </tr>
    <tr>
      <th>sigma_p</th>
      <td>0.000</td>
      <td>8.337</td>
    </tr>
    <tr>
      <th>sigma_n</th>
      <td>0.000</td>
      <td>8.337</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::


```{raw} html
<div class="bege-actions"><a class="md-button" href="data.html">← 1. Load data</a><a class="md-button md-button--primary" href="estimate.html">Next · 3. Estimate →</a></div>
```

The outputs on this page come from the executed [guide notebook](../_static/examples/getting-started.ipynb).
