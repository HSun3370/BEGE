# 5. Analyze conditional paths

A BEGE model lets the whole distribution of the next innovation change over
time, not only its variance. The result stores the conditional variance,
volatility, skewness and kurtosis at each date, together with the shapes
$p_t$ and $n_t$. `plot()` shows them in one figure. `units` labels the axes
without rescaling the data.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [29]:</div>
```

```python
fig = result.plot(units="pp")
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/getting-started-notebook-29-0.png" alt="Plot from executed notebook cell 29: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

Each method below returns a Matplotlib figure for one question. Shocks to
inflation risk show as spikes in the conditional volatility, drawn here
beside the absolute innovations they respond to:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [30]:</div>
```

```python
fig = result.plot_volatility(units="pp")
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/getting-started-notebook-30-0.png" alt="Plot from executed notebook cell 30: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

How the shape of the distribution moved, with dashed reference lines at the
symmetric and normal values:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [31]:</div>
```

```python
fig = result.plot_moments(units="pp")
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/getting-started-notebook-31-0.png" alt="Plot from executed notebook cell 31: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

Which component drove it: a large $n_t$ thickens the left tail of
inflation surprises, and a large $p_t$ the right tail.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [32]:</div>
```

```python
fig = result.plot_shapes()
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/getting-started-notebook-32-0.png" alt="Plot from executed notebook cell 32: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

And how well the conditional mean tracks inflation, with the standardized
innovations below:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [33]:</div>
```

```python
fig = result.plot_fit(units="pp")
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/getting-started-notebook-33-0.png" alt="Plot from executed notebook cell 33: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

## Choose panels, dates and titles

`columns` selects any path (or the panels `"mean"`, `"shapes"` and
`"volatility_fit"`), `start` and `end` select dates, and `ncols`, `figsize`
and `title` set the layout. Every figure can be edited or saved as PNG, SVG
or PDF; plotting never changes your global Matplotlib settings.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [34]:</div>
```

```python
fig = result.plot(
    ["variance", "skewness", "p", "n"],
    ncols=2,
    start="2000Q1",
    title="Inflation risk since 2000",
    units="pp",
)
fig.savefig("inflation-risk.png", dpi=200, bbox_inches="tight")
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/getting-started-notebook-34-0.png" alt="Plot from executed notebook cell 34: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

## The paths as data

`result.paths` holds every path, indexed by date, for your own analysis:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [35]:</div>
```

```python
result.paths[["mean", "variance", "skewness", "kurtosis", "p", "n"]].tail().round(3)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [35]:</div><div class="bege-nb-output"><div>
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
      <th>mean</th>
      <th>variance</th>
      <th>skewness</th>
      <th>kurtosis</th>
      <th>p</th>
      <th>n</th>
    </tr>
    <tr>
      <th>Date</th>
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
      <th>2025Q3</th>
      <td>0.844</td>
      <td>0.174</td>
      <td>0.762</td>
      <td>6.883</td>
      <td>1.722</td>
      <td>0.113</td>
    </tr>
    <tr>
      <th>2025Q4</th>
      <td>0.790</td>
      <td>0.167</td>
      <td>0.859</td>
      <td>6.902</td>
      <td>1.701</td>
      <td>0.094</td>
    </tr>
    <tr>
      <th>2026Q1</th>
      <td>0.768</td>
      <td>0.165</td>
      <td>0.881</td>
      <td>6.923</td>
      <td>1.689</td>
      <td>0.091</td>
    </tr>
    <tr>
      <th>2026Q2</th>
      <td>0.815</td>
      <td>0.315</td>
      <td>-0.536</td>
      <td>6.404</td>
      <td>1.670</td>
      <td>0.685</td>
    </tr>
    <tr>
      <th>2026Q3</th>
      <td>0.850</td>
      <td>0.226</td>
      <td>-0.067</td>
      <td>6.976</td>
      <td>1.653</td>
      <td>0.341</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

The same series are properties: `conditional_variance`,
`conditional_volatility`, `conditional_skewness`, `conditional_kurtosis`,
`conditional_p`, `conditional_n`, `fittedvalues`, `resid` and
`standardized_residuals`.


```{raw} html
<div class="bege-actions"><a class="md-button" href="report.html">← 4. Report results</a><a class="md-button md-button--primary" href="advanced.html">Next · Advanced: customize →</a></div>
```

The outputs on this page come from the executed [guide notebook](../_static/examples/getting-started.ipynb).
