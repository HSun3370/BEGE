```{raw} html
<div class="bege-eyebrow">User manual · Step 4</div>
```

# 4. Reading the results

`summary()` reports a fit in the layout of statistical packages such as
statsmodels: the model, the estimates, the estimation statistics and the
distribution of the conditional moments over the sample.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [8]:</div>
```

```python
print(result.summary())
```


```{raw} html
<div class="bege-nb-output"><pre>=======================================================================================
                                 BEGE model results: y
=======================================================================================
Model specification
---------------------------------------------------------------------------------------
Mean         yₜ = c + ρ₁ yₜ₋₁ + φ₁ xₜ₋₁ + uₜ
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
c     Intercept    0.5015    0.0648   7.737  0.000    0.3745    0.6285
ρ₁    yₜ₋₁         0.1568    0.0308   5.092  0.000    0.0964    0.2172
φ₁    xₜ₋₁         0.5220    0.0472  11.064  0.000    0.4295    0.6145
=======================================================================================
Volatility model
---------------------------------------------------------------------------------------
                                      coef   std err       z  P&gt;|z|    [0.025    0.975]
p₀    Good shape: intercept         0.5284    0.1999   2.643  0.008    0.1366    0.9202
n₀    Bad shape: intercept          0.3111    0.1193   2.607  0.009    0.0772    0.5450
ρₚ    Good shape: persistence       0.6784    0.0707   9.596  0.000    0.5398    0.8170
ρₙ    Bad shape: persistence        0.4587    0.1168   3.927  0.000    0.2298    0.6876
φₚ⁺   Good shape: loading, u &gt; 0    0.2671    0.0773   3.454  0.001    0.1155    0.4186
φₚ⁻   Good shape: loading, u ≤ 0    0.0600    0.0532   1.127  0.260   -0.0443    0.1643
φₙ⁺   Bad shape: loading, u &gt; 0     0.0557    0.1078   0.517  0.605   -0.1556    0.2670
φₙ⁻   Bad shape: loading, u ≤ 0     0.5028    0.1208   4.164  0.000    0.2661    0.7394
σₚ    Good-environment scale        0.9194    0.1067   8.615  0.000    0.7102    1.1286
σₙ    Bad-environment scale         1.6036    0.2249   7.130  0.000    1.1628    2.0445
=======================================================================================
Estimation
---------------------------------------------------------------------------------------
Dep. variable:                           y   Log likelihood:                  -2625.013
Mean model:                         ARX(1)   AIC:                              5276.027
Volatility model:                Full BEGE   BIC:                              5342.187
Distribution:                         BEGE   HQIC:                             5300.950
Method:                 Maximum likelihood   Df model:                               13
Optimizer:                           SLSQP   Converged:                             Yes
Sample:                  1926-02 – 2025-12   Local searches:             10 (best: #10)
Frequency:                         Monthly   Screened starts:                       260
No. observations:                     1199   Random seed:                      20261222
Covariance:              Robust (sandwich)   Time:                             160.87 s
=======================================================================================
Conditional moments over the sample
---------------------------------------------------------------------------------------
                     Mean      Min       5%      25%   Median      75%     95%     Max
Variance Vₜ         5.718    2.941    3.203    3.677    4.515    6.283  12.587  31.748
Volatility √Vₜ      2.318    1.715    1.790    1.917    2.125    2.507   3.548   5.635
Skewness Sₜ       -0.2882  -0.6870  -0.6131  -0.4376  -0.3110  -0.1536  0.0938  0.2234
Kurtosis Kₜ         5.146    3.335    3.800    4.580    5.222    5.763   6.200   6.520
Good shape pₜ       3.298    1.699    1.863    2.150    2.642    3.620   6.790  20.219
Bad shape nₜ        1.139    0.579    0.605    0.667    0.798    1.161   3.006   9.485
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

- **Model specification** writes the estimated model. The parameter rows below
  use the same symbols.
- **Mean model** and **Volatility model** report each estimate with its
  robust standard error, the $z$ statistic, its two-sided $p$-value from the
  normal distribution and the 95% interval. For intercepts and loadings,
  which cannot be negative, the test against zero is one-sided in substance,
  and close to zero the normal approximation is poor.
- **Estimation** lists the sample, the optimizer, the searches and the seed,
  and the information criteria
  $\mathrm{AIC}=2k-2\mathcal L$, $\mathrm{BIC}=k\ln T-2\mathcal L$ and
  $\mathrm{HQIC}=2k\ln\ln T-2\mathcal L$ for $k$ parameters and $T$
  observations; smaller is better.
- **Conditional moments over the sample** gives the distribution across dates
  of the conditional variance $V_t$, volatility, skewness $S_t$, kurtosis
  $K_t$ and the two shapes. It describes how risk varied over time, not
  uncertainty about the estimates.
- **Notes** state how the standard errors were computed, or why they were not,
  and flag spikes and convergence problems. Read them before the estimates.

In a notebook, `result.summary()` displays as a table with typeset equations.
`result.params`, `result.bse`, `result.parameter_table`, `result.llf`,
`result.aic` and `result.moment_summary()` return the same numbers for your
own tables, and `result.parameter_symbols` labels them in this notation.

## What the estimates say

The loadings are easiest to read through their effect on next month's
distribution. Start from the average shapes over the sample, feed in a shock
of a given size, and compute the moments of the next shock. This is the BEGE
counterpart of the news impact curve of Engle and Ng (1993):

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [9]:</div>
```

```python
volatility = result.params[list(model.volatility.parameter_names)].to_numpy()
sigma_p, sigma_n = result.params["sigma_p"], result.params["sigma_n"]
average = result.paths[["p", "n"]].mean().to_numpy()
size = result.resid.std()
rows = {}
for k in (-3, -2, -1, 0, 1, 2, 3):
    p, n = model.volatility.step(average, k * size, volatility)
    moments = bg.bege_moments(p, n, sigma_p, sigma_n)
    rows[f"{k:+d} s.d." if k else "No news"] = {
        "pₜ₊₁": p, "nₜ₊₁": n, "Variance": moments["variance"],
        "Skewness": moments["skewness"], "Kurtosis": moments["kurtosis"]}
pd.DataFrame(rows).T.rename_axis("Shock uₜ").round(3)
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
      <th>pₜ₊₁</th>
      <th>nₜ₊₁</th>
      <th>Variance</th>
      <th>Skewness</th>
      <th>Kurtosis</th>
    </tr>
    <tr>
      <th>Shock uₜ</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>-3 s.d.</th>
      <td>4.541</td>
      <td>5.723</td>
      <td>18.556</td>
      <td>-0.502</td>
      <td>3.716</td>
    </tr>
    <tr>
      <th>-2 s.d.</th>
      <td>3.555</td>
      <td>3.007</td>
      <td>10.737</td>
      <td>-0.548</td>
      <td>4.167</td>
    </tr>
    <tr>
      <th>-1 s.d.</th>
      <td>2.963</td>
      <td>1.377</td>
      <td>6.046</td>
      <td>-0.454</td>
      <td>4.842</td>
    </tr>
    <tr>
      <th>No news</th>
      <td>2.766</td>
      <td>0.834</td>
      <td>4.482</td>
      <td>-0.272</td>
      <td>5.237</td>
    </tr>
    <tr>
      <th>+1 s.d.</th>
      <td>3.644</td>
      <td>0.894</td>
      <td>5.379</td>
      <td>-0.137</td>
      <td>4.766</td>
    </tr>
    <tr>
      <th>+2 s.d.</th>
      <td>6.278</td>
      <td>1.074</td>
      <td>8.070</td>
      <td>0.039</td>
      <td>4.068</td>
    </tr>
    <tr>
      <th>+3 s.d.</th>
      <td>10.668</td>
      <td>1.375</td>
      <td>12.554</td>
      <td>0.118</td>
      <td>3.636</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

Negative news raises mainly the bad-environment shape: the variance rises and
the next shock becomes more negatively skewed. Positive news of the same size
raises mainly the good-environment shape, so the variance also rises, though
by less, and the skewness moves the other way. A Gaussian GJR model captures only the
asymmetry in the variance; the BEGE model also reports which tail the news
thickens.

Because the data are simulated, the estimates can be compared with the
values that generated them. With 1,200 observations every error is smaller
than two standard errors. The two loadings that are small in truth,
$\phi_p^-$ and $\phi_n^+$ at 0.15, are estimated near zero with wide
intervals, which matters for the tests below:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [10]:</div>
```

```python
truth = pd.Series(bg.datasets.simulated_parameters())
check = pd.DataFrame({"True": truth, "Estimate": result.params, "Std. error": result.bse})
check["(Estimate − True) / s.e."] = (check["Estimate"] - check["True"]) / check["Std. error"]
check.rename(index=result.parameter_symbols).round(3)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [10]:</div><div class="bege-nb-output"><div>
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
      <th>(Estimate − True) / s.e.</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>c</th>
      <td>0.600</td>
      <td>0.502</td>
      <td>0.065</td>
      <td>-1.520</td>
    </tr>
    <tr>
      <th>ρ₁</th>
      <td>0.100</td>
      <td>0.157</td>
      <td>0.031</td>
      <td>1.844</td>
    </tr>
    <tr>
      <th>φ₁</th>
      <td>0.500</td>
      <td>0.522</td>
      <td>0.047</td>
      <td>0.467</td>
    </tr>
    <tr>
      <th>p₀</th>
      <td>0.675</td>
      <td>0.528</td>
      <td>0.200</td>
      <td>-0.734</td>
    </tr>
    <tr>
      <th>n₀</th>
      <td>0.330</td>
      <td>0.311</td>
      <td>0.119</td>
      <td>-0.159</td>
    </tr>
    <tr>
      <th>ρₚ</th>
      <td>0.550</td>
      <td>0.678</td>
      <td>0.071</td>
      <td>1.816</td>
    </tr>
    <tr>
      <th>ρₙ</th>
      <td>0.450</td>
      <td>0.459</td>
      <td>0.117</td>
      <td>0.074</td>
    </tr>
    <tr>
      <th>φₚ⁺</th>
      <td>0.300</td>
      <td>0.267</td>
      <td>0.077</td>
      <td>-0.426</td>
    </tr>
    <tr>
      <th>φₚ⁻</th>
      <td>0.150</td>
      <td>0.060</td>
      <td>0.053</td>
      <td>-1.691</td>
    </tr>
    <tr>
      <th>φₙ⁺</th>
      <td>0.150</td>
      <td>0.056</td>
      <td>0.108</td>
      <td>-0.875</td>
    </tr>
    <tr>
      <th>φₙ⁻</th>
      <td>0.400</td>
      <td>0.503</td>
      <td>0.121</td>
      <td>0.851</td>
    </tr>
    <tr>
      <th>σₚ</th>
      <td>1.000</td>
      <td>0.919</td>
      <td>0.107</td>
      <td>-0.755</td>
    </tr>
    <tr>
      <th>σₙ</th>
      <td>1.500</td>
      <td>1.604</td>
      <td>0.225</td>
      <td>0.461</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

## Choosing among specifications

`compare_results` lists the log likelihood and the information criteria of
several fits after checking that they use the same observations. The three
GJR restrictions are nested in the Full model, so a likelihood-ratio
statistic $\mathrm{LR}=2(\mathcal L_{\text{Full}}-\mathcal L_{\text{restricted}})$
also compares them, with as many degrees of freedom as restrictions:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [11]:</div>
```

```python
names = {"Full BEGE-GJR": "full", "BadGood": "badgood", "InflationDeflation": "inflationdeflation",
         "Constant": "constant", "BEGE-EGARCH": "egarch"}
fits = {"Full BEGE-GJR": result}
for label, name in list(names.items())[1:]:
    fits[label] = bg.BEGE(data, endog="y", exog="x", exog_lags=[1], lags=1, volatility=name).fit(seed=20261222)

table = bg.compare_results(fits)[["Parameters", "Log likelihood", "AIC", "BIC"]].rename_axis(None)
nested = ["BadGood", "InflationDeflation", "Constant"]
table.loc[nested, "LR"] = 2 * (result.llf - table.loc[nested, "Log likelihood"])
table.loc[nested, "df"] = len(result.params) - table.loc[nested, "Parameters"]
table["p-value"] = stats.chi2.sf(table["LR"], table["df"])
table = table.rename(columns={"Parameters": "k"})  # k as in the AIC formula
table.style.format(precision=3, na_rep="").format(precision=0, subset=["k", "df"], na_rep="")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [11]:</div><div class="bege-nb-output"><style type="text/css">
</style>
<table id="T_fe7dc">
  <thead>
    <tr>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_fe7dc_level0_col0" class="col_heading level0 col0" >k</th>
      <th id="T_fe7dc_level0_col1" class="col_heading level0 col1" >Log likelihood</th>
      <th id="T_fe7dc_level0_col2" class="col_heading level0 col2" >AIC</th>
      <th id="T_fe7dc_level0_col3" class="col_heading level0 col3" >BIC</th>
      <th id="T_fe7dc_level0_col4" class="col_heading level0 col4" >LR</th>
      <th id="T_fe7dc_level0_col5" class="col_heading level0 col5" >df</th>
      <th id="T_fe7dc_level0_col6" class="col_heading level0 col6" >p-value</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_fe7dc_level0_row0" class="row_heading level0 row0" >Full BEGE-GJR</th>
      <td id="T_fe7dc_row0_col0" class="data row0 col0" >13</td>
      <td id="T_fe7dc_row0_col1" class="data row0 col1" >-2625.013</td>
      <td id="T_fe7dc_row0_col2" class="data row0 col2" >5276.027</td>
      <td id="T_fe7dc_row0_col3" class="data row0 col3" >5342.187</td>
      <td id="T_fe7dc_row0_col4" class="data row0 col4" ></td>
      <td id="T_fe7dc_row0_col5" class="data row0 col5" ></td>
      <td id="T_fe7dc_row0_col6" class="data row0 col6" ></td>
    </tr>
    <tr>
      <th id="T_fe7dc_level0_row1" class="row_heading level0 row1" >BadGood</th>
      <td id="T_fe7dc_row1_col0" class="data row1 col0" >11</td>
      <td id="T_fe7dc_row1_col1" class="data row1 col1" >-2628.728</td>
      <td id="T_fe7dc_row1_col2" class="data row1 col2" >5279.456</td>
      <td id="T_fe7dc_row1_col3" class="data row1 col3" >5335.438</td>
      <td id="T_fe7dc_row1_col4" class="data row1 col4" >7.430</td>
      <td id="T_fe7dc_row1_col5" class="data row1 col5" >2</td>
      <td id="T_fe7dc_row1_col6" class="data row1 col6" >0.024</td>
    </tr>
    <tr>
      <th id="T_fe7dc_level0_row2" class="row_heading level0 row2" >InflationDeflation</th>
      <td id="T_fe7dc_row2_col0" class="data row2 col0" >11</td>
      <td id="T_fe7dc_row2_col1" class="data row2 col1" >-2625.624</td>
      <td id="T_fe7dc_row2_col2" class="data row2 col2" >5273.248</td>
      <td id="T_fe7dc_row2_col3" class="data row2 col3" >5329.229</td>
      <td id="T_fe7dc_row2_col4" class="data row2 col4" >1.221</td>
      <td id="T_fe7dc_row2_col5" class="data row2 col5" >2</td>
      <td id="T_fe7dc_row2_col6" class="data row2 col6" >0.543</td>
    </tr>
    <tr>
      <th id="T_fe7dc_level0_row3" class="row_heading level0 row3" >Constant</th>
      <td id="T_fe7dc_row3_col0" class="data row3 col0" >7</td>
      <td id="T_fe7dc_row3_col1" class="data row3 col1" >-2682.713</td>
      <td id="T_fe7dc_row3_col2" class="data row3 col2" >5379.425</td>
      <td id="T_fe7dc_row3_col3" class="data row3 col3" >5415.050</td>
      <td id="T_fe7dc_row3_col4" class="data row3 col4" >115.399</td>
      <td id="T_fe7dc_row3_col5" class="data row3 col5" >6</td>
      <td id="T_fe7dc_row3_col6" class="data row3 col6" >0.000</td>
    </tr>
    <tr>
      <th id="T_fe7dc_level0_row4" class="row_heading level0 row4" >BEGE-EGARCH</th>
      <td id="T_fe7dc_row4_col0" class="data row4 col0" >13</td>
      <td id="T_fe7dc_row4_col1" class="data row4 col1" >-2623.396</td>
      <td id="T_fe7dc_row4_col2" class="data row4 col2" >5272.792</td>
      <td id="T_fe7dc_row4_col3" class="data row4 col3" >5338.952</td>
      <td id="T_fe7dc_row4_col4" class="data row4 col4" ></td>
      <td id="T_fe7dc_row4_col5" class="data row4 col5" ></td>
      <td id="T_fe7dc_row4_col6" class="data row4 col6" ></td>
    </tr>
  </tbody>
</table>
</div>
```

:::::

The reference distributions need care. BadGood imposes
$\phi_j^+=\phi_j^-$, an interior restriction, and its $\chi^2$ test is
standard. InflationDeflation sets two loadings to zero, the boundary of the
parameter space; the statistic then follows a mixture of $\chi^2$
distributions with fewer degrees of freedom (Andrews, 2001), so the
$\chi^2$ $p$-value is conservative. The Constant model sets every loading and
the persistence to zero, and the persistence is then not identified under the
null, the problem studied by Davies (1987); the $\chi^2$ $p$-value is only
indicative. BEGE-EGARCH is not nested in the GJR family and is compared by
information criteria alone.

Here the test rejects BadGood at the 5% level, so the shapes respond
differently to good and bad news, and it rejects the Constant model
decisively. It does not reject InflationDeflation, although the data were
generated with $\phi_p^-=\phi_n^+=0.15$: loadings that small are hard to
detect in 1,200 months, as their standard errors above show, and BIC also
prefers InflationDeflation. BEGE-EGARCH reaches a higher likelihood
than the Full model with the same number of parameters and has the lowest
AIC. Neither result is a failure of the method. The tests have little power
against small loadings, and a non-nested model can fit a finite sample better
than the model that generated it. When specifications are this close, report
the main results under each of them.


```{raw} html
<div class="bege-actions"><a class="md-button" href="estimate.html">← 3. Estimation</a><a class="md-button md-button--primary" href="analyze.html">Next · 5. Conditional distributions →</a></div>
```

The outputs on this page come from the executed [guide notebook](../_static/examples/getting-started.ipynb).
