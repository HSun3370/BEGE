```{raw} html
<div class="bege-eyebrow">User manual · Step 2</div>
```

# 2. Specification

A BEGE model has three parts: the conditional mean $\mu_{t-1}$, which removes
the predictable part of $y_t$; the BEGE distribution of the shock
$u_t=y_t-\mu_{t-1}$; and the recursion that moves the two shapes. The
distribution is fixed. The mean and the shape recursion are your choices.
[Volatility dynamics](../models.md) writes every specification out; this page
is about choosing among them.

## The conditional mean

The mean defines the shock. Whatever $\mu_{t-1}$ fails to predict ends up in
$u_t$, and the volatility process will try to explain it: an omitted
autoregressive term appears as serial correlation in the shocks, and an
omitted predictor with an asymmetric effect can appear as skewness. Choose
the mean as you would for a GARCH model, from economics and from the serial
correlation of the standardized shocks ([step 5](analyze.md#is-the-model-adequate)).

The mean can use only information available at the end of period $t-1$:
lags of $y_t$, predictors dated $t-1$ or earlier, or a forecast of $y_t$
made at $t-1$, such as a survey or analyst forecast. A regressor observed
during period $t$ turns $u_t$ into a regression residual rather than news,
and the volatility estimates then describe that residual.

| `mean=` | Conditional mean $\mu_{t-1}$ | Typical use |
|---|---|---|
| `"zero"` | $0$ | demeaned data, high-frequency returns |
| `"constant"` (default) | $c$ | a series with no predictable component |
| `"AR"` | $c+\sum_i\rho_i\,y_{t-i}$ | a persistent series |
| `"ARX"` | $c+\sum_i\rho_i\,y_{t-i}+\sum_j\phi_j\,x_{j,t-\ell_j}$ | predictive regressions |
| `"forecast"` | $f_{t\mid t-1}$ | an external forecast taken as the conditional mean, with no coefficients |

A column passed as `exog` enters at the date of its row; `exog_lags=[1]` uses
its previous value, which is what a predictive regression needs. As in
statsmodels, `lags=12` includes lags 1 to 12 and `lags=[1, 12]` only lags 1
and 12. AR coefficients are constrained to a stationary process.

In the example, the SPF forecast for quarter $t$ comes from the survey taken
during quarter $t-1$ and is stored on the row of quarter $t$. It is therefore
known at $t-1$ and enters without a lag, next to one lag of inflation:

$$\pi_t=c+\rho_1\,\pi_{t-1}+\phi_1\,\mathrm{SPF}_t+u_t .$$

The shock $u_t$ is the part of inflation that neither last quarter's
inflation nor the professional forecasters predicted.

## The volatility process

Each specification answers a question about how risk responds to news.

- **Constant BEGE**: is the distribution of shocks skewed and fat-tailed but
  constant over time? It is the benchmark against which every form of time
  variation is tested.
- **BadGood BEGE**: do good and bad volatility have their own level,
  persistence and response to the size of the news? A large positive and a
  large negative shock raise each shape by the same amount.
- **InflationDeflation BEGE**: does news of each sign thicken only its own
  tail? Positive shocks raise $p$, negative shocks raise $n$. The name comes
  from inflation: inflationary surprises raise upside risk and deflationary
  surprises downside risk.
- **Full BEGE-GJR**: both shapes respond to both signs, by different amounts.
  It nests the three specifications above and, through its variance, the
  volatility dynamics of the GJR-GARCH model. A volatility response that is
  larger after negative shocks can come from good volatility, bad volatility
  or both, and the model tells them apart.
- **BEGE-EGARCH**: the log shapes respond to the size and the sign of the
  standardized shock. Logs keep the shapes positive without sign
  restrictions. The model is not nested in the GJR family.

A practical sequence is to estimate the Full model and its restrictions on
one sample and let likelihood-ratio tests and information criteria choose
([step 4](report.md#choosing-among-specifications)). The Full model has ten
volatility parameters; in samples of a few hundred observations the
restricted models are often estimated more precisely.

## Reading the two shapes for inflation

The good-environment component $\sigma_p(G_p-p)$ has a long right tail and
the bad-environment component $-\sigma_n(G_n-n)$ a long left tail. For stock
returns the right tail is good news and the left tail bad news, which is
where the names come from, and the package keeps them in its output. For
inflation, read $p$ as **upside risk**, the chance of a large inflationary
surprise, and $n$ as **downside risk**, the chance of a large disinflationary
one. Whether an upside surprise is good or bad news depends on who holds the
risk; the model only measures it.

## What the data can tell apart

**Shapes and scales.** A gamma component with shape $k$ and scale $\sigma$
has variance $k\sigma^2$, skewness $2/\sqrt k$ and excess kurtosis $6/k$. Its
size and its form are therefore identified separately, the form by the
higher moments. When the data are close to normal, the shapes are large,
skewness and excess kurtosis are small, and the likelihood is nearly flat in
the direction that keeps $k\sigma^2$ fixed: the variance is estimated
precisely while the shape and the scale are not.

**Boundaries.** Shape intercepts and loadings must be nonnegative to keep the
shapes positive. A loading estimated at zero lies on the boundary of the
parameter space. Its standard error is not reported, and tests of zero
restrictions have nonstandard distributions (step 4).

**The parameter space and nothing more.** `model.bounds` contains only these
restrictions: positive scales, nonnegative shape intercepts and loadings,
persistence in $[0,1]$ and stationary AR coefficients. The intercept and the
regressor coefficients are unrestricted, and no limit depends on the data or
their units. Restrictions that involve several parameters, AR stationarity
and shape persistence below one, enter as constraints.

## Write the model

One call names the series, the mean and the volatility process; the package
builds the lags, selects the sample and writes the model out:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [4]:</div>
```

```python
model = bg.BEGE(data, endog="Inflation", exog="SPF", lags=1, start="1969Q2", volatility="full")
model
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
</style><section class="bege-summary"><h2>ARX(1) mean · Full BEGE</h2><div class="bege-spec"><div class="bege-spec-label">Mean</div><div><span class="math notranslate nohighlight">\(\displaystyle \mathrm{Inflation}_{t} = c + \rho_{1}\,\mathrm{Inflation}_{t-1} + \phi_{1}\,\mathrm{SPF}_{t} + u_t\)</span></div><div class="bege-spec-label">Innovation</div><div><span class="math notranslate nohighlight">\(\displaystyle u_t = \sigma_p\,(G_{p,t}-p_t) - \sigma_n\,(G_{n,t}-n_t),\quad G_{p,t}\sim\Gamma(p_t,1),\ G_{n,t}\sim\Gamma(n_t,1)\)</span></div><div class="bege-spec-label">Shapes</div><div><span class="math notranslate nohighlight">\(\displaystyle p_t = p_0 + \rho_p\,p_{t-1} + \frac{\phi_p^{+}(u_{t-1}^{+})^2 + \phi_p^{-}(u_{t-1}^{-})^2}{2\sigma_p^2}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle n_t = n_0 + \rho_n\,n_{t-1} + \frac{\phi_n^{+}(u_{t-1}^{+})^2 + \phi_n^{-}(u_{t-1}^{-})^2}{2\sigma_n^2}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle u_t^{+}=\max(u_t,0),\quad u_t^{-}=\min(u_t,0)\)</span></div><div class="bege-spec-label">Moments</div><div><span class="math notranslate nohighlight">\(\displaystyle V_t = p_t\sigma_p^2 + n_t\sigma_n^2\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle S_t = \frac{2\,(p_t\sigma_p^3 - n_t\sigma_n^3)}{V_t^{3/2}}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle K_t = 3 + \frac{6\,(p_t\sigma_p^4 + n_t\sigma_n^4)}{V_t^{2}}\)</span></div></div><p class="bege-note">Sample 1969Q2 – 2026Q3: 230 observations, quarterly. Parameters: c, ρ₁ (rho_1), φ₁ (phi_1), p₀ (p0), n₀ (n0), ρₚ (rho_p), ρₙ (rho_n), φₚ⁺ (phi_p_plus), φₚ⁻ (phi_p_minus), φₙ⁺ (phi_n_plus), φₙ⁻ (phi_n_minus), σₚ (sigma_p), σₙ (sigma_n).</p></section></div>
```

:::::

`print(model)` gives the same equations as text, for a terminal. The parameter
tables in step 4 use these symbols. The package dates each shape by the
observation it governs, so $p_t$ above is the shape of the distribution of
$\pi_t$, which [Volatility dynamics](../models.md#dates-in-the-package-output)
writes $p_{t-1}$, after the date at which it is known. The two are the same
model.

The other specifications differ only in `volatility=`: `"constant"`,
`"badgood"`, `"inflationdeflation"`, `"full"` or `"egarch"`. Options that a
name cannot carry, such as a different floor for the shapes, are passed as
objects, for example `volatility=bg.FullBEGE(shape_floor=1e-3)`.


```{raw} html
<div class="bege-actions"><a class="md-button" href="data.html">← 1. Data</a><a class="md-button md-button--primary" href="estimate.html">Next · 3. Estimation →</a></div>
```

The outputs on this page come from the executed [guide notebook](../_static/examples/getting-started.ipynb).
