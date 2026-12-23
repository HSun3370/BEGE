```{raw} html
<div class="bege-eyebrow">User manual · Step 5</div>
```

# 5. Conditional distributions

In a GARCH model only the conditional variance moves. In a BEGE model the
two shapes move the whole conditional distribution: its variance

$$V_{t-1}=\sigma_p^2\,p_{t-1}+\sigma_n^2\,n_{t-1},$$

its skewness, which is negative when bad-environment risk dominates, and its
kurtosis, which is high when either shape is small. `result.paths` holds the
conditional mean, the two shapes and the conditional moments at every date,
with the residuals and the standardized residuals. `plot()` draws them:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [12]:</div>
```

```python
fig = result.plot()
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/getting-started-notebook-12-0.png" alt="Plot from executed notebook cell 12: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

Each row of `result.paths` describes the distribution of that date's
observation, formed with information up to the previous date. Large shocks
of either sign raise the variance, negative ones mostly through $n$ and
positive ones mostly through $p$. High variance therefore comes with negative
skewness after bad news and with positive skewness after good news. Kurtosis
is highest in calm periods, when both shapes are small and the gamma
components are far from normal, and falls after large shocks as the shapes
rise.

## Good and bad variance

The variance splits into a good-environment part $\sigma_p^2p_{t-1}$ and a
bad-environment part $\sigma_n^2n_{t-1}$. A Gaussian GARCH model identifies
only their sum; the split is what moves the skewness.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [13]:</div>
```

```python
paths, dates = result.paths, result.paths.index.to_timestamp()
good = result.params["sigma_p"] ** 2 * paths["p"]
bad = result.params["sigma_n"] ** 2 * paths["n"]
fig, ax = plt.subplots(figsize=(9.5, 3.2), layout="constrained")
ax.stackplot(dates, good, bad, colors=["#257de0", "#f47230"], alpha=0.85,
             labels=["Good-environment variance", "Bad-environment variance"])
ax.set_title("Conditional variance and its two components", loc="left", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e7e7e7")
ax.legend(frameon=False, loc="upper left", ncols=2)
plt.show()
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/getting-started-notebook-13-0.png" alt="Plot from executed notebook cell 13: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

The two parts are of similar size on average, but they move differently:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [14]:</div>
```

```python
parts = pd.DataFrame({"Variance Vₜ": good + bad, "Good part σₚ²pₜ": good,
                      "Bad part σₙ²nₜ": bad, "Bad share σₙ²nₜ / Vₜ": bad / (good + bad)})
pd.DataFrame({"Mean": parts.mean(), "Std. dev.": parts.std(),
              "Correlation with Sₜ": parts.corrwith(paths["skewness"])}).round(3)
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
      <th></th>
      <th>Mean</th>
      <th>Std. dev.</th>
      <th>Correlation with Sₜ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Variance Vₜ</th>
      <td>5.718</td>
      <td>3.478</td>
      <td>0.067</td>
    </tr>
    <tr>
      <th>Good part σₚ²pₜ</th>
      <td>2.788</td>
      <td>1.593</td>
      <td>0.576</td>
    </tr>
    <tr>
      <th>Bad part σₙ²nₜ</th>
      <td>2.930</td>
      <td>2.553</td>
      <td>-0.269</td>
    </tr>
    <tr>
      <th>Bad share σₙ²nₜ / Vₜ</th>
      <td>0.494</td>
      <td>0.110</td>
      <td>-0.921</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

The bad part varies more: it jumps after negative shocks and decays faster,
since $\rho_n$ is below $\rho_p$. The skewness follows the composition of the
variance, not its level: it is strongly negatively correlated with
the bad share and nearly uncorrelated with the variance itself.

## Is the model adequate?

If the model is correctly specified, the standardized shocks
$z_t=u_t/\sqrt{V_{t-1}}$ have mean zero and variance one, and neither $z_t$
nor $z_t^2$ is serially correlated. Ljung–Box statistics with 12 lags compare
the raw data with the standardized shocks:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [15]:</div>
```

```python
def ljung_box(series, lags=12):
    T, k = len(series), np.arange(1, lags + 1)
    rho = np.array([series.autocorr(j) for j in k])
    q = T * (T + 2) * np.sum(rho**2 / (T - k))
    return {"Mean": series.mean(), "Variance": series.var(), "Skewness": series.skew(),
            "Kurtosis": series.kurt() + 3, "Q(12)": q, "p-value": stats.chi2.sf(q, lags)}

z = result.standardized_residuals
squared = (data["y"] - data["y"].mean()) ** 2
z_true = model.fix(truth).standardized_residuals  # the shocks at the true parameters
pd.DataFrame({"yₜ": ljung_box(data["y"]), "(yₜ − ȳ)²": ljung_box(squared),
              "zₜ": ljung_box(z), "zₜ²": ljung_box(z**2),
              "zₜ at the true parameters": ljung_box(z_true)}).T.round(3)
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
      <th></th>
      <th>Mean</th>
      <th>Variance</th>
      <th>Skewness</th>
      <th>Kurtosis</th>
      <th>Q(12)</th>
      <th>p-value</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>yₜ</th>
      <td>0.564</td>
      <td>6.183</td>
      <td>-0.276</td>
      <td>4.232</td>
      <td>98.157</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>(yₜ − ȳ)²</th>
      <td>6.178</td>
      <td>123.054</td>
      <td>3.747</td>
      <td>21.779</td>
      <td>202.651</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>zₜ</th>
      <td>0.005</td>
      <td>0.975</td>
      <td>-0.233</td>
      <td>4.183</td>
      <td>26.008</td>
      <td>0.011</td>
    </tr>
    <tr>
      <th>zₜ²</th>
      <td>0.974</td>
      <td>3.008</td>
      <td>4.048</td>
      <td>28.185</td>
      <td>5.943</td>
      <td>0.919</td>
    </tr>
    <tr>
      <th>zₜ at the true parameters</th>
      <td>-0.025</td>
      <td>1.001</td>
      <td>-0.231</td>
      <td>4.245</td>
      <td>27.456</td>
      <td>0.007</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

The observations are autocorrelated, through the predictor and the AR term,
and their squares strongly so. The squared standardized shocks are not, so
the shape recursions account for the volatility clustering. The standardized
shocks themselves fail the test at the 5% level. The data were generated by
this model, and the shocks at the true parameters, in the last row, give a
similar statistic: the autocorrelation is in this sample's draws, not a sign
of misspecification. Only a simulation can make that distinction; with
observed data, a rejection like this is a reason to try more lags in the
mean. The standardized shocks are also skewed and fat-tailed, by design: the
model assumes the BEGE distribution with the filtered shapes, not normality.

## Using the paths

The conditional moments are inputs for further work: conditional skewness as
a state variable in a predictive regression, bad-environment variance in an
asset-pricing test, or volatility forecasts. The series are in
`result.paths` and also available as `conditional_variance`,
`conditional_volatility`, `conditional_skewness`, `conditional_kurtosis`,
`conditional_p`, `conditional_n`, `fittedvalues`, `resid` and
`standardized_residuals`. `plot_moments`, `plot_shapes`, `plot_volatility`
and `plot_fit` draw single panels, and `plot(columns=..., start=..., end=...)`
selects series and dates.


```{raw} html
<div class="bege-actions"><a class="md-button" href="report.html">← 4. Reading the results</a><a class="md-button md-button--primary" href="advanced.html">Next · Beyond the precanned models →</a></div>
```

The outputs on this page come from the executed [guide notebook](../_static/examples/getting-started.ipynb).
