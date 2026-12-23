```{raw} html
<div class="bege-eyebrow">User manual · Step 5</div>
```

# 5. Conditional distributions

In a GARCH model only the conditional variance moves. In a BEGE model the
two shapes move the whole conditional distribution: its variance

$$V_{t-1}=\sigma_p^2\,p_{t-1}+\sigma_n^2\,n_{t-1},$$

its skewness, which is negative when downside risk dominates, and its
kurtosis, which is high when either shape is small. `result.paths` holds the
conditional mean, the two shapes and the conditional moments at every date,
with the residuals and the standardized residuals. `plot()` draws them in the
style of a journal figure; `shade` marks periods such as NBER recessions,
which `bg.datasets.nber_recessions()` returns:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [13]:</div>
```

```python
fig = result.plot(units="pp", shade=bg.datasets.nber_recessions())
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/getting-started-notebook-13-0.png" alt="Plot from executed notebook cell 13: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

Each row of `result.paths` describes the distribution of that quarter's
inflation, formed with information up to the previous quarter. The variance
rises in short bursts, in the mid-1970s, around 1980, in 2005, in 2008 and in
2021–22, each after inflation came in above the forecast. The skewness
alternates. In calm periods the persistent upside shape dominates, and the
distribution is right-skewed: the larger risk is an upside surprise. After an
inflationary surprise the downside shape jumps, the variance rises and the
skewness turns negative for a few quarters. Kurtosis is highest in calm
periods and falls toward 3.5 after large surprises, when the downside shape
is large and its gamma component close to normal. After the disinflationary
surprise of 2008Q4 the upside shape rose and took a decade to decay. Shaded
bands are NBER recessions; some bursts of inflation volatility came with
recessions, others, as in 2005 and 2021–22, did not.

## Upside and downside variance

The variance splits into an upside part $\sigma_p^2p_{t-1}$ and a downside
part $\sigma_n^2n_{t-1}$, the columns `positive_variance` and
`negative_variance` of `result.paths`. A Gaussian GARCH model identifies only
their sum; the split is what moves the skewness.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [14]:</div>
```

```python
paths, dates = result.paths, result.paths.index.to_timestamp()
upside, downside = paths["positive_variance"], paths["negative_variance"]
fig, ax = plt.subplots(figsize=(6.5, 2.4), layout="constrained")
ax.stackplot(dates, upside, downside, colors=["#257de0", "#f47230"], alpha=0.85, lw=0,
             labels=[r"Upside part $\sigma_p^2 p_t$", r"Downside part $\sigma_n^2 n_t$"])
ax.set(ylabel="(pp)²", title="Conditional variance of inflation and its two parts")
ax.legend(loc="upper left", ncols=2)
plt.show()
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/getting-started-notebook-14-0.png" alt="Plot from executed notebook cell 14: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [15]:</div>
```

```python
parts = pd.DataFrame({"Variance Vₜ": paths["variance"], "Upside part σₚ²pₜ": upside,
                      "Downside part σₙ²nₜ": downside,
                      "Downside share σₙ²nₜ / Vₜ": downside / paths["variance"]})
pd.DataFrame({"Mean": parts.mean(), "Std. dev.": parts.std(),
              "Correlation with Sₜ": parts.corrwith(paths["skewness"])}).round(3)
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
      <th>Std. dev.</th>
      <th>Correlation with Sₜ</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Variance Vₜ</th>
      <td>0.395</td>
      <td>0.404</td>
      <td>-0.574</td>
    </tr>
    <tr>
      <th>Upside part σₚ²pₜ</th>
      <td>0.162</td>
      <td>0.045</td>
      <td>0.191</td>
    </tr>
    <tr>
      <th>Downside part σₙ²nₜ</th>
      <td>0.233</td>
      <td>0.408</td>
      <td>-0.590</td>
    </tr>
    <tr>
      <th>Downside share σₙ²nₜ / Vₜ</th>
      <td>0.392</td>
      <td>0.255</td>
      <td>-0.954</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

The upside part is almost constant, 0.16 on average with a standard deviation
of 0.05. The downside part is larger on average and carries nearly all the
variation. The skewness follows the composition of the variance: its
correlation with the downside share is −0.95, much stronger than with the
variance itself (−0.57). In this model, inflation uncertainty is a slowly
moving upside risk with bursts of downside risk on top.

## Is the model adequate?

If the model is correctly specified, the standardized shocks
$z_t=u_t/\sqrt{V_{t-1}}$ have mean zero and variance one, and neither $z_t$
nor $z_t^2$ is serially correlated. Ljung–Box statistics with 12 lags compare
the raw data with the standardized shocks:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [16]:</div>
```

```python
def ljung_box(series, lags=12):
    T, k = len(series), np.arange(1, lags + 1)
    rho = np.array([series.autocorr(j) for j in k])
    q = T * (T + 2) * np.sum(rho**2 / (T - k))
    return {"Mean": series.mean(), "Variance": series.var(), "Skewness": series.skew(),
            "Kurtosis": series.kurt() + 3, "Q(12)": q, "p-value": stats.chi2.sf(q, lags)}

inflation = sample["Inflation"]
z = result.standardized_residuals
pd.DataFrame({"πₜ": ljung_box(inflation), "(πₜ − π̄)²": ljung_box((inflation - inflation.mean()) ** 2),
              "zₜ": ljung_box(z), "zₜ²": ljung_box(z**2)}).T.round(3)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [16]:</div><div class="bege-nb-output"><div>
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
      <th>πₜ</th>
      <td>0.978</td>
      <td>0.698</td>
      <td>0.407</td>
      <td>7.206</td>
      <td>465.621</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>(πₜ − π̄)²</th>
      <td>0.695</td>
      <td>2.954</td>
      <td>6.862</td>
      <td>67.169</td>
      <td>54.940</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>zₜ</th>
      <td>0.018</td>
      <td>1.081</td>
      <td>-0.357</td>
      <td>8.866</td>
      <td>17.195</td>
      <td>0.142</td>
    </tr>
    <tr>
      <th>zₜ²</th>
      <td>1.077</td>
      <td>8.948</td>
      <td>8.465</td>
      <td>88.759</td>
      <td>2.773</td>
      <td>0.997</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

Inflation and its squares are strongly autocorrelated. The standardized
shocks pass both tests at conventional levels: lagged inflation and the SPF
forecast remove the serial correlation of the level, and the shape recursions
account for the volatility clustering. The standardized shocks have mean
close to zero and variance close to one. Their skewness and kurtosis are not
evidence against the model, which assumes a BEGE distribution with
conditional kurtosis between 3.5 and 7.7, not normality; most of the excess
kurtosis comes from 2008Q4, a shock of about six conditional standard
deviations (Panel F above). If the shocks had failed the first test, more
lags in the mean would be the next step.

## Using the paths

The conditional moments are inputs for further work: conditional skewness as
a measure of the balance of inflation risks, downside variance in an
asset-pricing test, or volatility forecasts. `result.paths` is an ordinary
DataFrame, one row per date, so any figure or regression starts from it. The
precanned plots return Matplotlib figures that can be changed or saved, and
`bg.journal_rc()`, used at the top of this notebook, gives your own figures
the same style. One example compares the conditional volatility with the size
of the shocks it is meant to anticipate:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [17]:</div>
```

```python
fig, ax = plt.subplots(figsize=(6.5, 2.4), layout="constrained")
ax.plot(dates, paths["residual"].abs(), color="#8f8f8f", lw=0.8, label=r"Absolute shock $|u_t|$")
ax.plot(dates, paths["volatility"], color="#257de0", label=r"Conditional volatility $\sqrt{V_t}$")
ax.set(ylabel="pp per quarter", title="Shocks and their predicted size")
ax.legend(loc="upper left", ncols=2)
plt.show()
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/getting-started-notebook-17-0.png" alt="Plot from executed notebook cell 17: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

The series are also available one at a time as `conditional_variance`,
`conditional_volatility`, `conditional_skewness`, `conditional_kurtosis`,
`conditional_p`, `conditional_n`, `fittedvalues`, `resid` and
`standardized_residuals`. `plot_moments`, `plot_shapes`, `plot_volatility`
and `plot_fit` draw single panels; `plot(columns=..., start=..., end=...)`
selects series and dates, `panel_labels=False` drops the panel letters, and
`fig.savefig("figure.pdf")` writes a vector file for a paper.


```{raw} html
<div class="bege-actions"><a class="md-button" href="report.html">← 4. Reading the results</a><a class="md-button md-button--primary" href="advanced.html">Next · Beyond the precanned models →</a></div>
```

The outputs on this page come from the executed [guide notebook](../_static/examples/getting-started.ipynb).
