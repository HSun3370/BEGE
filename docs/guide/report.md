```{raw} html
<div class="bege-eyebrow">User manual · Step 4</div>
```

# 4. Reading the results

`summary()` reports a fit in the layout of statistical packages such as
statsmodels: the model, the estimates, the estimation statistics and the
distribution of the conditional moments over the sample.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [10]:</div>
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
c     Intercept       0.1810    0.0672   2.694  0.007    0.0493    0.3126
ρ₁    Inflationₜ₋₁    0.1079    0.0538   2.005  0.045    0.0024    0.2134
φ₁    SPFₜ            0.7936    0.0891   8.905  0.000    0.6189    0.9683
=======================================================================================
Volatility model
---------------------------------------------------------------------------------------
                                      coef   std err       z  P&gt;|z|    [0.025    0.975]
p₀    Good shape: intercept         0.0566    0.0170   3.325  0.001    0.0233    0.0900
n₀    Bad shape: intercept          0.0440    0.0416   1.058  0.290   -0.0376    0.1256
ρₚ    Good shape: persistence       0.9546    0.0132  72.122  0.000    0.9286    0.9805
ρₙ    Bad shape: persistence        0.4319    0.0429  10.076  0.000    0.3479    0.5159
φₚ⁺   Good shape: loading, u &gt; 0    0.0006    0.0044   0.140  0.889   -0.0081    0.0093
φₚ⁻   Good shape: loading, u ≤ 0    0.0258    0.0115   2.242  0.025    0.0032    0.0484
φₙ⁺   Bad shape: loading, u &gt; 0     1.0552    0.0908  11.624  0.000    0.8773    1.2332
φₙ⁻   Bad shape: loading, u ≤ 0     0.0508    0.0737   0.689  0.491   -0.0937    0.1952
σₚ    Good-environment scale        0.2902    0.0615   4.722  0.000    0.1697    0.4106
σₙ    Bad-environment scale         0.5051    0.0871   5.801  0.000    0.3344    0.6757
=======================================================================================
Estimation
---------------------------------------------------------------------------------------
Dep. variable:                   Inflation   Log likelihood:                   -171.620
Mean model:                         ARX(1)   AIC:                               369.239
Volatility model:                Full BEGE   BIC:                               413.934
Distribution:                         BEGE   HQIC:                              387.268
Method:                 Maximum likelihood   Df model:                               13
Optimizer:                           SLSQP   Converged:                             Yes
Sample:                    1969Q2 – 2026Q3   Local searches:               1 (best: #1)
Frequency:                       Quarterly   Screened starts:                       260
No. observations:                      230   Random seed:                             9
Covariance:              Robust (sandwich)   Time:                               3.62 s
=======================================================================================
Conditional moments over the sample
---------------------------------------------------------------------------------------
                    Mean      Min       5%      25%  Median     75%     95%     Max
Variance Vₜ        0.395    0.150    0.158    0.191   0.247   0.405   1.164   2.842
Volatility √Vₜ     0.583    0.387    0.397    0.437   0.497   0.636   1.079   1.686
Skewness Sₜ       0.0983  -0.8735  -0.8075  -0.5526  0.1794  0.7069  0.8882  0.9460
Kurtosis Kₜ        6.117    3.523    4.197    5.467   6.297   6.951   7.384   7.672
Good shape pₜ      1.919    1.440    1.488    1.568   1.733   2.048   3.085   4.253
Bad shape nₜ       0.914    0.080    0.089    0.126   0.284   0.876   4.016  10.654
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

The loadings are easiest to read through their effect on next quarter's
distribution. Start from the average shapes over the sample, feed in a shock
of a given size, and compute the moments of the next shock. This is the BEGE
counterpart of the news impact curve of Engle and Ng (1993):

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [11]:</div>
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
      <td>2.448</td>
      <td>0.802</td>
      <td>0.411</td>
      <td>-0.331</td>
      <td>5.473</td>
    </tr>
    <tr>
      <th>-2 s.d.</th>
      <td>2.137</td>
      <td>0.600</td>
      <td>0.333</td>
      <td>-0.261</td>
      <td>5.932</td>
    </tr>
    <tr>
      <th>-1 s.d.</th>
      <td>1.951</td>
      <td>0.479</td>
      <td>0.286</td>
      <td>-0.183</td>
      <td>6.290</td>
    </tr>
    <tr>
      <th>No news</th>
      <td>1.889</td>
      <td>0.439</td>
      <td>0.271</td>
      <td>-0.147</td>
      <td>6.428</td>
    </tr>
    <tr>
      <th>+1 s.d.</th>
      <td>1.890</td>
      <td>1.278</td>
      <td>0.485</td>
      <td>-0.701</td>
      <td>5.461</td>
    </tr>
    <tr>
      <th>+2 s.d.</th>
      <td>1.895</td>
      <td>3.796</td>
      <td>1.128</td>
      <td>-0.739</td>
      <td>4.228</td>
    </tr>
    <tr>
      <th>+3 s.d.</th>
      <td>1.902</td>
      <td>7.993</td>
      <td>2.199</td>
      <td>-0.603</td>
      <td>3.662</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

Upside surprises drive the distribution. An inflation surprise one standard
deviation above the forecast raises the downside shape $n$ from 0.44 to 1.28
and the variance by about 80%; three standard deviations raise the variance
eightfold. The next shock also becomes more negatively skewed: after a large
inflationary surprise, the larger risk is a disinflationary surprise, as when
energy-price spikes reverse. Downside surprises of the same size raise both
shapes moderately and the variance by half. A Gaussian GJR model would report
only that volatility responds more to positive inflation surprises; the BEGE
model shows that the response runs through the downside tail.

The estimates divide the work between the two shapes. The upside shape is
persistent ($\rho_p=0.95$) and responds little to news, so upside risk moves
slowly. The downside shape jumps after inflationary surprises
($\phi_n^+=1.06$) and decays quickly ($\rho_n=0.43$), so the bursts of
volatility last a few quarters. Two loadings, $\phi_p^+$ and $\phi_n^-$, are
close to zero and insignificant, which matters for the tests below. In the
mean, the SPF forecast enters with a coefficient of 0.79 and lagged inflation
with 0.11.

## Choosing among specifications

Each alternative is estimated by one call to `fit` with the seed of step 3.
`compare_results` lists the log likelihood and the information criteria of several fits after checking that
they use the same observations. The three
GJR restrictions are nested in the Full model, so a likelihood-ratio
statistic $\mathrm{LR}=2(\mathcal L_{\text{Full}}-\mathcal L_{\text{restricted}})$
also compares them, with as many degrees of freedom as restrictions;
`result.compare_lr_test(restricted)` returns the statistic, its $\chi^2$
$p$-value and the degrees of freedom:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [12]:</div>
```

```python
names = {"Full BEGE-GJR": "full", "BadGood": "badgood", "InflationDeflation": "inflationdeflation",
         "Constant": "constant", "BEGE-EGARCH": "egarch"}
fits = {"Full BEGE-GJR": result}
for label, name in list(names.items())[1:]:
    fits[label] = bg.BEGE(data, endog="Inflation", exog="SPF", lags=1, start="1969Q2", volatility=name).fit(seed=20261222)

table = bg.compare_results(fits)[["Parameters", "Log likelihood", "AIC", "BIC"]].rename_axis(None)
for name in ["BadGood", "InflationDeflation", "Constant"]:  # nested in the Full model
    table.loc[name, ["LR", "p-value", "df"]] = result.compare_lr_test(fits[name])
table = table.rename(columns={"Parameters": "k"})  # k as in the AIC formula
table.style.format(precision=3, na_rep="").format(precision=0, subset=["k", "df"], na_rep="")
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [12]:</div><div class="bege-nb-output"><style type="text/css">
</style>
<table id="T_f0d6c">
  <thead>
    <tr>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_f0d6c_level0_col0" class="col_heading level0 col0" >k</th>
      <th id="T_f0d6c_level0_col1" class="col_heading level0 col1" >Log likelihood</th>
      <th id="T_f0d6c_level0_col2" class="col_heading level0 col2" >AIC</th>
      <th id="T_f0d6c_level0_col3" class="col_heading level0 col3" >BIC</th>
      <th id="T_f0d6c_level0_col4" class="col_heading level0 col4" >LR</th>
      <th id="T_f0d6c_level0_col5" class="col_heading level0 col5" >p-value</th>
      <th id="T_f0d6c_level0_col6" class="col_heading level0 col6" >df</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_f0d6c_level0_row0" class="row_heading level0 row0" >Full BEGE-GJR</th>
      <td id="T_f0d6c_row0_col0" class="data row0 col0" >13</td>
      <td id="T_f0d6c_row0_col1" class="data row0 col1" >-171.620</td>
      <td id="T_f0d6c_row0_col2" class="data row0 col2" >369.239</td>
      <td id="T_f0d6c_row0_col3" class="data row0 col3" >413.934</td>
      <td id="T_f0d6c_row0_col4" class="data row0 col4" ></td>
      <td id="T_f0d6c_row0_col5" class="data row0 col5" ></td>
      <td id="T_f0d6c_row0_col6" class="data row0 col6" ></td>
    </tr>
    <tr>
      <th id="T_f0d6c_level0_row1" class="row_heading level0 row1" >BadGood</th>
      <td id="T_f0d6c_row1_col0" class="data row1 col0" >11</td>
      <td id="T_f0d6c_row1_col1" class="data row1 col1" >-178.794</td>
      <td id="T_f0d6c_row1_col2" class="data row1 col2" >379.588</td>
      <td id="T_f0d6c_row1_col3" class="data row1 col3" >417.407</td>
      <td id="T_f0d6c_row1_col4" class="data row1 col4" >14.348</td>
      <td id="T_f0d6c_row1_col5" class="data row1 col5" >0.001</td>
      <td id="T_f0d6c_row1_col6" class="data row1 col6" >2</td>
    </tr>
    <tr>
      <th id="T_f0d6c_level0_row2" class="row_heading level0 row2" >InflationDeflation</th>
      <td id="T_f0d6c_row2_col0" class="data row2 col0" >11</td>
      <td id="T_f0d6c_row2_col1" class="data row2 col1" >-176.252</td>
      <td id="T_f0d6c_row2_col2" class="data row2 col2" >374.503</td>
      <td id="T_f0d6c_row2_col3" class="data row2 col3" >412.322</td>
      <td id="T_f0d6c_row2_col4" class="data row2 col4" >9.264</td>
      <td id="T_f0d6c_row2_col5" class="data row2 col5" >0.010</td>
      <td id="T_f0d6c_row2_col6" class="data row2 col6" >2</td>
    </tr>
    <tr>
      <th id="T_f0d6c_level0_row3" class="row_heading level0 row3" >Constant</th>
      <td id="T_f0d6c_row3_col0" class="data row3 col0" >7</td>
      <td id="T_f0d6c_row3_col1" class="data row3 col1" >-192.888</td>
      <td id="T_f0d6c_row3_col2" class="data row3 col2" >399.776</td>
      <td id="T_f0d6c_row3_col3" class="data row3 col3" >423.842</td>
      <td id="T_f0d6c_row3_col4" class="data row3 col4" >42.537</td>
      <td id="T_f0d6c_row3_col5" class="data row3 col5" >0.000</td>
      <td id="T_f0d6c_row3_col6" class="data row3 col6" >6</td>
    </tr>
    <tr>
      <th id="T_f0d6c_level0_row4" class="row_heading level0 row4" >BEGE-EGARCH</th>
      <td id="T_f0d6c_row4_col0" class="data row4 col0" >13</td>
      <td id="T_f0d6c_row4_col1" class="data row4 col1" >-171.412</td>
      <td id="T_f0d6c_row4_col2" class="data row4 col2" >368.825</td>
      <td id="T_f0d6c_row4_col3" class="data row4 col3" >413.520</td>
      <td id="T_f0d6c_row4_col4" class="data row4 col4" ></td>
      <td id="T_f0d6c_row4_col5" class="data row4 col5" ></td>
      <td id="T_f0d6c_row4_col6" class="data row4 col6" ></td>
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

The tests reject every restriction. BadGood is rejected ($p=0.001$): the
shapes respond differently to inflationary and disinflationary surprises.
InflationDeflation is rejected as well ($p=0.010$, a conservative value). It
lets upside surprises raise only upside risk, while the Full estimates have
them raise downside risk, the loading $\phi_n^+$ that InflationDeflation sets
to zero. The two readings imply opposite skewness after an inflationary
surprise, and the likelihood prefers the Full one. The Constant model is
rejected decisively.

The information criteria are less decisive. AIC narrowly prefers
BEGE-EGARCH, whose log likelihood is 0.2 above the Full model's with the same
number of parameters. BIC, which charges $\ln 230\approx5.4$ per parameter
instead of 2, narrowly prefers InflationDeflation, with the Full and EGARCH
models within 1.7 points of it. With 230 quarters, tests and criteria can
disagree like this. Report the main results under the Full model and check
that they hold under the runner-up specifications.

Each alternative here is a single fit. For InflationDeflation and
BEGE-EGARCH this seed does at least as well as any of seeds 1 to 20; for
BadGood and the Constant model it stops at a local maximum, 2.2 and 1.5
below the best values found (−176.565 and −191.397). The tests reject with
either value, but the statistics are smaller at the higher maxima (9.9 for
BadGood). For results you report, search every model over several seeds,
as in step 3.


```{raw} html
<div class="bege-actions"><a class="md-button" href="estimate.html">← 3. Estimation</a><a class="md-button md-button--primary" href="analyze.html">Next · 5. Conditional distributions →</a></div>
```

The outputs on this page come from the executed [guide notebook](../_static/examples/getting-started.ipynb).
