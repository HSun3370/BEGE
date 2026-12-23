# 4. Report results

`summary()` reports a fit in a fixed order: the model in mathematics, the
parameter estimates, the estimation statistics, and the distribution of
the conditional moments over the sample.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [21]:</div>
```

```python
print(result.summary())
```


```{raw} html
<div class="bege-nb-output"><pre>=======================================================================================
                             BEGE model results: Inflation
=======================================================================================
Model specification
---------------------------------------------------------------------------------------
Mean         Inflationₜ = c + ρ₁ Inflationₜ₋₁ + φ₁ SPFₜ + uₜ
Innovation   uₜ = σₚ(Gₚ,ₜ − pₜ) − σₙ(Gₙ,ₜ − nₜ),   Gₚ,ₜ ~ Γ(pₜ, 1),  Gₙ,ₜ ~ Γ(nₜ, 1)
Shapes       pₜ = p₀ + ρₚ pₜ₋₁ + [φₚ⁺ (uₜ₋₁⁺)² + φₚ⁻ (uₜ₋₁⁻)²] / (2σₚ²)
             nₜ = n₀ + ρₙ nₜ₋₁ + [φₙ⁺ (uₜ₋₁⁺)² + φₙ⁻ (uₜ₋₁⁻)²] / (2σₙ²)
             uₜ⁺ = max(uₜ, 0),  uₜ⁻ = min(uₜ, 0)
Moments      Vₜ = pₜσₚ² + nₜσₙ²
             Sₜ = 2(pₜσₚ³ − nₜσₙ³) / Vₜ^(3/2)
             Kₜ = 3 + 6(pₜσₚ⁴ + nₜσₙ⁴) / Vₜ²
=======================================================================================
Mean model
---------------------------------------------------------------------------------------
                           coef   std err       z  P&gt;|z|    [0.025    0.975]
c      Intercept         0.1810    0.0672   2.694  0.007    0.0493    0.3126
rho_1  Inflation[t-1]    0.1079    0.0538   2.005  0.045    0.0024    0.2134
phi_1  SPF               0.7936    0.0891   8.905  0.000    0.6189    0.9683
=======================================================================================
Volatility model
---------------------------------------------------------------------------------------
                                   coef   std err       z  P&gt;|z|    [0.025    0.975]
p0           p intercept         0.0566    0.0170   3.325  0.001    0.0233    0.0900
n0           n intercept         0.0440    0.0416   1.058  0.290   -0.0376    0.1256
rho_p        p persistence       0.9546    0.0132  72.113  0.000    0.9286    0.9805
rho_n        n persistence       0.4319    0.0429  10.076  0.000    0.3479    0.5159
phi_p_plus   p loading, u &gt; 0    0.0006    0.0044   0.140  0.889   -0.0081    0.0093
phi_p_minus  p loading, u ≤ 0    0.0258    0.0115   2.242  0.025    0.0032    0.0484
phi_n_plus   n loading, u &gt; 0    1.0552    0.0908  11.625  0.000    0.8773    1.2332
phi_n_minus  n loading, u ≤ 0    0.0508    0.0737   0.689  0.491   -0.0937    0.1952
sigma_p      positive scale      0.2902    0.0615   4.722  0.000    0.1697    0.4106
sigma_n      negative scale      0.5051    0.0871   5.801  0.000    0.3344    0.6757
=======================================================================================
Estimation
---------------------------------------------------------------------------------------
Dep. variable:                   Inflation   Log likelihood:                   -171.620
Mean model:                         ARX(1)   AIC:                               369.239
Volatility model:                Full BEGE   BIC:                               413.934
Distribution:                         BEGE   HQIC:                              387.268
Method:                 Maximum likelihood   Df model:                               13
Optimizer:                           SLSQP   Converged:                             Yes
Sample:                    1969Q2 – 2026Q3   Local searches:               5 (best: #4)
Frequency:                       Quarterly   Screened starts:                       260
No. observations:                      230   Random seed:                      20261222
Covariance:              Robust (sandwich)   Time:                               5.04 s
=======================================================================================
Conditional moments over the sample
---------------------------------------------------------------------------------------
                        Mean      Min       5%      25%  Median     75%     95%     Max
Variance               0.395    0.150    0.158    0.191   0.247   0.405   1.164   2.842
Volatility             0.583    0.387    0.397    0.437   0.497   0.636   1.079   1.686
Skewness              0.0983  -0.8735  -0.8075  -0.5526  0.1794  0.7069  0.8882  0.9460
Kurtosis               6.117    3.523    4.197    5.467   6.297   6.951   7.384   7.672
p (positive shape)     1.919    1.440    1.488    1.568   1.733   2.048   3.085   4.253
n (negative shape)     0.914    0.080    0.089    0.126   0.284   0.876   4.016  10.654
=======================================================================================
Notes:
[1] Optimizer message: Optimization terminated successfully
[2] Standard errors use the robust sandwich covariance from numerical scores and
    Hessian.
[3] Kurtosis includes 3, the normal value. Moment quantiles describe variation over the
    sample, not parameter uncertainty.
</pre></div>
```

:::::

**Model specification** repeats the equations of step 2. **Mean model** and
**Volatility model** give each estimate with its standard error, $z$
statistic, $p$-value and 95% interval. **Estimation** lists the sample, the
optimizer and its status, the number of searches, the seed, and the
information criteria

$$\mathrm{AIC}=2k-2\mathcal L,\qquad \mathrm{BIC}=k\ln T-2\mathcal L,\qquad
\mathrm{HQIC}=2k\ln\ln T-2\mathcal L,$$

for $k$ parameters and $T$ observations; smaller is better.
**Conditional moments over the sample** summarizes the model's own
distribution at each date: the variance $V_t=p_t\sigma_p^2+n_t\sigma_n^2$, the
volatility $\sqrt{V_t}$, the skewness
$S_t=2(p_t\sigma_p^3-n_t\sigma_n^3)/V_t^{3/2}$, the kurtosis
$K_t=3+6(p_t\sigma_p^4+n_t\sigma_n^4)/V_t^2$, and the shapes. These rows
describe how risk changed over time, not uncertainty about the estimates.

In a notebook, the summary displays as a table with typeset equations:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [22]:</div>
```

```python
result.summary()
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [22]:</div><div class="bege-nb-output"><style>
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
</style><section class="bege-summary"><h2>BEGE model results: Inflation</h2><h3>Model specification</h3><div class="bege-spec"><div class="bege-spec-label">Mean</div><div><span class="math notranslate nohighlight">\(\displaystyle \mathrm{Inflation}_{t} = c + \rho_{1}\,\mathrm{Inflation}_{t-1} + \phi_{1}\,\mathrm{SPF}_{t} + u_t\)</span></div><div class="bege-spec-label">Innovation</div><div><span class="math notranslate nohighlight">\(\displaystyle u_t = \sigma_p\,(G_{p,t}-p_t) - \sigma_n\,(G_{n,t}-n_t),\quad G_{p,t}\sim\Gamma(p_t,1),\ G_{n,t}\sim\Gamma(n_t,1)\)</span></div><div class="bege-spec-label">Shapes</div><div><span class="math notranslate nohighlight">\(\displaystyle p_t = p_0 + \rho_p\,p_{t-1} + \frac{\phi_p^{+}(u_{t-1}^{+})^2 + \phi_p^{-}(u_{t-1}^{-})^2}{2\sigma_p^2}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle n_t = n_0 + \rho_n\,n_{t-1} + \frac{\phi_n^{+}(u_{t-1}^{+})^2 + \phi_n^{-}(u_{t-1}^{-})^2}{2\sigma_n^2}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle u_t^{+}=\max(u_t,0),\quad u_t^{-}=\min(u_t,0)\)</span></div><div class="bege-spec-label">Moments</div><div><span class="math notranslate nohighlight">\(\displaystyle V_t = p_t\sigma_p^2 + n_t\sigma_n^2\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle S_t = \frac{2\,(p_t\sigma_p^3 - n_t\sigma_n^3)}{V_t^{3/2}}\)</span></div><div class="bege-spec-label"></div><div><span class="math notranslate nohighlight">\(\displaystyle K_t = 3 + \frac{6\,(p_t\sigma_p^4 + n_t\sigma_n^4)}{V_t^{2}}\)</span></div></div><h3>Mean model</h3><table><thead><tr><th></th><th>Variable</th><th>coef</th><th>std err</th><th>z</th><th>P&gt;|z|</th><th>[0.025</th><th>0.975]</th></tr></thead><tbody><tr><td>c</td><td class="bege-term">Intercept</td><td>0.1810</td><td>0.0672</td><td>2.694</td><td>0.007</td><td>0.0493</td><td>0.3126</td></tr><tr><td>rho_1</td><td class="bege-term">Inflation[t-1]</td><td>0.1079</td><td>0.0538</td><td>2.005</td><td>0.045</td><td>0.0024</td><td>0.2134</td></tr><tr><td>phi_1</td><td class="bege-term">SPF</td><td>0.7936</td><td>0.0891</td><td>8.905</td><td>0.000</td><td>0.6189</td><td>0.9683</td></tr></tbody></table><h3>Volatility model</h3><table><thead><tr><th></th><th>Variable</th><th>coef</th><th>std err</th><th>z</th><th>P&gt;|z|</th><th>[0.025</th><th>0.975]</th></tr></thead><tbody><tr><td>p0</td><td class="bege-term">p intercept</td><td>0.0566</td><td>0.0170</td><td>3.325</td><td>0.001</td><td>0.0233</td><td>0.0900</td></tr><tr><td>n0</td><td class="bege-term">n intercept</td><td>0.0440</td><td>0.0416</td><td>1.058</td><td>0.290</td><td>-0.0376</td><td>0.1256</td></tr><tr><td>rho_p</td><td class="bege-term">p persistence</td><td>0.9546</td><td>0.0132</td><td>72.113</td><td>0.000</td><td>0.9286</td><td>0.9805</td></tr><tr><td>rho_n</td><td class="bege-term">n persistence</td><td>0.4319</td><td>0.0429</td><td>10.076</td><td>0.000</td><td>0.3479</td><td>0.5159</td></tr><tr><td>phi_p_plus</td><td class="bege-term">p loading, u &gt; 0</td><td>0.0006</td><td>0.0044</td><td>0.140</td><td>0.889</td><td>-0.0081</td><td>0.0093</td></tr><tr><td>phi_p_minus</td><td class="bege-term">p loading, u ≤ 0</td><td>0.0258</td><td>0.0115</td><td>2.242</td><td>0.025</td><td>0.0032</td><td>0.0484</td></tr><tr><td>phi_n_plus</td><td class="bege-term">n loading, u &gt; 0</td><td>1.0552</td><td>0.0908</td><td>11.625</td><td>0.000</td><td>0.8773</td><td>1.2332</td></tr><tr><td>phi_n_minus</td><td class="bege-term">n loading, u ≤ 0</td><td>0.0508</td><td>0.0737</td><td>0.689</td><td>0.491</td><td>-0.0937</td><td>0.1952</td></tr><tr><td>sigma_p</td><td class="bege-term">positive scale</td><td>0.2902</td><td>0.0615</td><td>4.722</td><td>0.000</td><td>0.1697</td><td>0.4106</td></tr><tr><td>sigma_n</td><td class="bege-term">negative scale</td><td>0.5051</td><td>0.0871</td><td>5.801</td><td>0.000</td><td>0.3344</td><td>0.6757</td></tr></tbody></table><h3>Estimation</h3><table class="bege-stats"><tbody><tr><td>Dep. variable</td><td>Inflation</td><td>Log likelihood</td><td>-171.620</td></tr><tr><td>Mean model</td><td>ARX(1)</td><td>AIC</td><td>369.239</td></tr><tr><td>Volatility model</td><td>Full BEGE</td><td>BIC</td><td>413.934</td></tr><tr><td>Distribution</td><td>BEGE</td><td>HQIC</td><td>387.268</td></tr><tr><td>Method</td><td>Maximum likelihood</td><td>Df model</td><td>13</td></tr><tr><td>Optimizer</td><td>SLSQP</td><td>Converged</td><td>Yes</td></tr><tr><td>Sample</td><td>1969Q2 – 2026Q3</td><td>Local searches</td><td>5 (best: #4)</td></tr><tr><td>Frequency</td><td>Quarterly</td><td>Screened starts</td><td>260</td></tr><tr><td>No. observations</td><td>230</td><td>Random seed</td><td>20261222</td></tr><tr><td>Covariance</td><td>Robust (sandwich)</td><td>Time</td><td>5.04 s</td></tr></tbody></table><h3>Conditional moments over the sample</h3><table><thead><tr><th></th><th>Mean</th><th>Min</th><th>5%</th><th>25%</th><th>Median</th><th>75%</th><th>95%</th><th>Max</th></tr></thead><tbody><tr><td>Variance</td><td>0.395</td><td>0.150</td><td>0.158</td><td>0.191</td><td>0.247</td><td>0.405</td><td>1.164</td><td>2.842</td></tr><tr><td>Volatility</td><td>0.583</td><td>0.387</td><td>0.397</td><td>0.437</td><td>0.497</td><td>0.636</td><td>1.079</td><td>1.686</td></tr><tr><td>Skewness</td><td>0.0983</td><td>-0.8735</td><td>-0.8075</td><td>-0.5526</td><td>0.1794</td><td>0.7069</td><td>0.8882</td><td>0.9460</td></tr><tr><td>Kurtosis</td><td>6.117</td><td>3.523</td><td>4.197</td><td>5.467</td><td>6.297</td><td>6.951</td><td>7.384</td><td>7.672</td></tr><tr><td>p (positive shape)</td><td>1.919</td><td>1.440</td><td>1.488</td><td>1.568</td><td>1.733</td><td>2.048</td><td>3.085</td><td>4.253</td></tr><tr><td>n (negative shape)</td><td>0.914</td><td>0.080</td><td>0.089</td><td>0.126</td><td>0.284</td><td>0.876</td><td>4.016</td><td>10.654</td></tr></tbody></table><h3>Notes</h3><ol><li>Optimizer message: Optimization terminated successfully</li><li>Standard errors use the robust sandwich covariance from numerical scores and Hessian.</li><li>Kurtosis includes 3, the normal value. Moment quantiles describe variation over the sample, not parameter uncertainty.</li></ol></section></div>
```

:::::

## The pieces of the report

Every number in the summary is also available directly, with the
statsmodels names where one exists:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [23]:</div>
```

```python
result.parameter_table.round(4)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [23]:</div><div class="bege-nb-output"><div>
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
      <th>Estimate</th>
      <th>Std. error</th>
      <th>z</th>
      <th>p-value</th>
      <th>Lower 95%</th>
      <th>Upper 95%</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>c</th>
      <td>0.1810</td>
      <td>0.0672</td>
      <td>2.6945</td>
      <td>0.0070</td>
      <td>0.0493</td>
      <td>0.3126</td>
    </tr>
    <tr>
      <th>rho_1</th>
      <td>0.1079</td>
      <td>0.0538</td>
      <td>2.0050</td>
      <td>0.0450</td>
      <td>0.0024</td>
      <td>0.2134</td>
    </tr>
    <tr>
      <th>phi_1</th>
      <td>0.7936</td>
      <td>0.0891</td>
      <td>8.9051</td>
      <td>0.0000</td>
      <td>0.6189</td>
      <td>0.9683</td>
    </tr>
    <tr>
      <th>p0</th>
      <td>0.0566</td>
      <td>0.0170</td>
      <td>3.3248</td>
      <td>0.0009</td>
      <td>0.0233</td>
      <td>0.0900</td>
    </tr>
    <tr>
      <th>n0</th>
      <td>0.0440</td>
      <td>0.0416</td>
      <td>1.0577</td>
      <td>0.2902</td>
      <td>-0.0376</td>
      <td>0.1256</td>
    </tr>
    <tr>
      <th>rho_p</th>
      <td>0.9546</td>
      <td>0.0132</td>
      <td>72.1129</td>
      <td>0.0000</td>
      <td>0.9286</td>
      <td>0.9805</td>
    </tr>
    <tr>
      <th>rho_n</th>
      <td>0.4319</td>
      <td>0.0429</td>
      <td>10.0760</td>
      <td>0.0000</td>
      <td>0.3479</td>
      <td>0.5159</td>
    </tr>
    <tr>
      <th>phi_p_plus</th>
      <td>0.0006</td>
      <td>0.0044</td>
      <td>0.1396</td>
      <td>0.8890</td>
      <td>-0.0081</td>
      <td>0.0093</td>
    </tr>
    <tr>
      <th>phi_p_minus</th>
      <td>0.0258</td>
      <td>0.0115</td>
      <td>2.2416</td>
      <td>0.0250</td>
      <td>0.0032</td>
      <td>0.0484</td>
    </tr>
    <tr>
      <th>phi_n_plus</th>
      <td>1.0552</td>
      <td>0.0908</td>
      <td>11.6248</td>
      <td>0.0000</td>
      <td>0.8773</td>
      <td>1.2332</td>
    </tr>
    <tr>
      <th>phi_n_minus</th>
      <td>0.0508</td>
      <td>0.0737</td>
      <td>0.6890</td>
      <td>0.4908</td>
      <td>-0.0937</td>
      <td>0.1952</td>
    </tr>
    <tr>
      <th>sigma_p</th>
      <td>0.2902</td>
      <td>0.0615</td>
      <td>4.7216</td>
      <td>0.0000</td>
      <td>0.1697</td>
      <td>0.4106</td>
    </tr>
    <tr>
      <th>sigma_n</th>
      <td>0.5051</td>
      <td>0.0871</td>
      <td>5.8008</td>
      <td>0.0000</td>
      <td>0.3344</td>
      <td>0.6757</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [24]:</div>
```

```python
print(f"llf {result.llf:.3f}  aic {result.aic:.3f}  bic {result.bic:.3f}  hqic {result.hqic:.3f}")
result.moment_summary().round(3)
```


```{raw} html
<div class="bege-nb-output"><pre>llf -171.620  aic 369.239  bic 413.934  hqic 387.268
</pre></div>
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [24]:</div><div class="bege-nb-output"><div>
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
      <th>Mean</th>
      <th>Min</th>
      <th>5%</th>
      <th>25%</th>
      <th>Median</th>
      <th>75%</th>
      <th>95%</th>
      <th>Max</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Variance</th>
      <td>0.395</td>
      <td>0.150</td>
      <td>0.158</td>
      <td>0.191</td>
      <td>0.247</td>
      <td>0.405</td>
      <td>1.164</td>
      <td>2.842</td>
    </tr>
    <tr>
      <th>Volatility</th>
      <td>0.583</td>
      <td>0.387</td>
      <td>0.397</td>
      <td>0.437</td>
      <td>0.497</td>
      <td>0.636</td>
      <td>1.079</td>
      <td>1.686</td>
    </tr>
    <tr>
      <th>Skewness</th>
      <td>0.098</td>
      <td>-0.874</td>
      <td>-0.807</td>
      <td>-0.553</td>
      <td>0.179</td>
      <td>0.707</td>
      <td>0.888</td>
      <td>0.946</td>
    </tr>
    <tr>
      <th>Kurtosis</th>
      <td>6.117</td>
      <td>3.523</td>
      <td>4.197</td>
      <td>5.467</td>
      <td>6.297</td>
      <td>6.951</td>
      <td>7.384</td>
      <td>7.672</td>
    </tr>
    <tr>
      <th>p (positive shape)</th>
      <td>1.919</td>
      <td>1.440</td>
      <td>1.488</td>
      <td>1.568</td>
      <td>1.733</td>
      <td>2.048</td>
      <td>3.085</td>
      <td>4.253</td>
    </tr>
    <tr>
      <th>n (negative shape)</th>
      <td>0.914</td>
      <td>0.080</td>
      <td>0.089</td>
      <td>0.126</td>
      <td>0.284</td>
      <td>0.876</td>
      <td>4.016</td>
      <td>10.654</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

## Compare models

`compare_results` checks that the models use identical observations and
dates, then lists their likelihoods and information criteria.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [25]:</div>
```

```python
results = {"full": result}
for name in ["constant", "egarch"]:
    results[name] = bg.BEGE(
        data, endog="Inflation", exog="SPF", lags=1, volatility=name, start="1969Q2"
    ).fit(seed=20261222)
bg.compare_results(results).round(3)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [25]:</div><div class="bege-nb-output"><div>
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
      <th>full</th>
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
      <th>constant</th>
      <td>230</td>
      <td>7</td>
      <td>-191.397</td>
      <td>396.793</td>
      <td>420.860</td>
      <td>406.501</td>
      <td>True</td>
      <td>1.696</td>
    </tr>
    <tr>
      <th>egarch</th>
      <td>230</td>
      <td>13</td>
      <td>-171.435</td>
      <td>368.870</td>
      <td>413.565</td>
      <td>386.899</td>
      <td>True</td>
      <td>15.022</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

Check the `Converged` column before ranking models, and read the notes at the
end of each summary. The EGARCH notes explain why its standard errors are
missing: some innovations sit at a density spike, where finite differences
are unreliable.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [26]:</div>
```

```python
print("\n".join(results["egarch"].summary().notes))
```


```{raw} html
<div class="bege-nb-output"><pre>Optimizer message: Optimization terminated successfully
A point evaluated during the search had a higher log likelihood (-171.415) but did not end any local search, as at a density spike. It is in result.best_evaluated.
Standard errors were not computed: too close to a branch point for this finite-difference inference.
Kurtosis includes 3, the normal value. Moment quantiles describe variation over the sample, not parameter uncertainty.
</pre></div>
```

:::::

## Another covariance

`inference` recomputes the standard errors with another covariance type:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [27]:</div>
```

```python
result.inference("observed")[["Estimate", "Std. error"]].T.round(3)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [27]:</div><div class="bege-nb-output"><div>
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
      <th>phi_1</th>
      <th>p0</th>
      <th>n0</th>
      <th>rho_p</th>
      <th>rho_n</th>
      <th>phi_p_plus</th>
      <th>phi_p_minus</th>
      <th>phi_n_plus</th>
      <th>phi_n_minus</th>
      <th>sigma_p</th>
      <th>sigma_n</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Estimate</th>
      <td>0.181</td>
      <td>0.108</td>
      <td>0.794</td>
      <td>0.057</td>
      <td>0.044</td>
      <td>0.955</td>
      <td>0.432</td>
      <td>0.001</td>
      <td>0.026</td>
      <td>1.055</td>
      <td>0.051</td>
      <td>0.290</td>
      <td>0.505</td>
    </tr>
    <tr>
      <th>Std. error</th>
      <td>0.066</td>
      <td>0.056</td>
      <td>0.091</td>
      <td>0.035</td>
      <td>0.036</td>
      <td>0.022</td>
      <td>0.066</td>
      <td>0.006</td>
      <td>0.013</td>
      <td>0.136</td>
      <td>0.076</td>
      <td>0.052</td>
      <td>0.094</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [28]:</div>
```

```python
result.inference("robust");  # restore the default
```

:::::


```{raw} html
<div class="bege-actions"><a class="md-button" href="estimate.html">← 3. Estimate</a><a class="md-button md-button--primary" href="analyze.html">Next · 5. Analyze conditional paths →</a></div>
```

The outputs on this page come from the executed [guide notebook](../_static/examples/getting-started.ipynb).
