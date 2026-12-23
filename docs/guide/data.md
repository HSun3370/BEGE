```{raw} html
<div class="bege-eyebrow">User manual · Step 1</div>
```

# 1. Data

A BEGE model describes one series $y_t$ observed at a regular frequency: an
excess return, a growth rate, an inflation rate, the change in a yield or a
spread. Predictors $x_t$ may enter its conditional mean. This page states
what the model assumes about the data, reads the example series and takes a
first look at the features the model is built to explain.

## What the model assumes

**A stationary series.** The shapes $p_{t-1}$ and $n_{t-1}$ revert to
long-run levels and the conditional mean is a stationary autoregression.
Model returns, growth rates and changes, not prices or log levels.

**Consecutive periods.** As the conditional variance in a GARCH model, the
shapes are updated every period from the previous shock. A gap would join
two periods that are not adjacent, so a missing value inside the estimation
sample is an error rather than something the package drops: fill it or
shorten the sample. Missing values at the start or the end can be trimmed
with `missing="drop"`.

**Enough observations in the tails.** What separates good from bad
volatility is skewness, kurtosis and their movements over time, which the
relatively few large shocks determine. These parameters are estimated less
precisely than the variance parameters of a GARCH model on the same sample.
The [recovery experiments](../examples/synthetic/index.md) show how the
precision grows with the sample size.

**Frequency.** Temporal aggregation pushes shocks toward normality. At low
frequencies the estimated shapes are larger and the model comes closer to a
Gaussian GARCH model. If both shapes are estimated in the hundreds, the data
show little skewness or excess kurtosis and the BEGE structure is weakly
identified ([numerical behavior](../numerics.md#very-large-shapes)).

**Units.** The scales $\sigma_p$ and $\sigma_n$ and the mean coefficients are
in the units of $y_t$; the shapes, the skewness and the kurtosis are
unit-free. Measuring $y_t$ in percent rather than in decimals multiplies the
scales and the mean coefficients by 100 and changes nothing else. The
parameter space does not depend on the units, so no rescaling is needed.

## The example data

These pages use 1,200 months of simulated data, 1926-01 to 2025-12, that ship
with the package: a series `y` and a persistent predictor `x`. They were drawn
from a Full BEGE-GJR model in which last month's $x$ predicts $y$, positive
news mainly raises the good-environment shape and negative news the
bad-environment shape. `bg.datasets.simulated_parameters()` returns the true
values, so every estimate below can be checked against the truth; nothing in
the estimation uses them. The draw was chosen among ten of the same design
so that every estimate in step 4 is interior and has a standard error. In
half of the other draws a parameter ended on the boundary of the parameter
space or an observation at the density's branch point, cases that
[step 3](estimate.md#standard-errors) explains.
Applications to observed data are in [Numerical examples](../examples/index.md).

## Read the data

`load_timeseries` reads a CSV, Excel or Parquet file, or takes a DataFrame
you already have. It builds a time index from the date column, sorts the
rows and rejects duplicate dates. Monthly, quarterly and annual data receive
a `PeriodIndex`, so `1926-01` names a month rather than a day; `freq` takes
the pandas aliases `"M"`, `"Q"`, `"Y"`, `"W"`, `"D"` and `"B"`. NumPy arrays
work as well, with `dates` and `freq` passed to the model.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [1]:</div>
```

```python
%matplotlib inline
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

import bege_current.api as bg

plt.rcParams["figure.dpi"] = 110
path = bg.datasets.file_path("simulated_monthly.csv")
data = bg.load_timeseries(path, date="Date", freq="M")
print(f"{len(data)} months, {data.index[0]} to {data.index[-1]}")
data.head().round(3)
```


```{raw} html
<div class="bege-nb-output"><pre>1200 months, 1926-01 to 2025-12
</pre></div>
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [1]:</div><div class="bege-nb-output"><div>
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
      <th>y</th>
      <th>x</th>
    </tr>
    <tr>
      <th>Date</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1926-01</th>
      <td>-1.695</td>
      <td>-1.566</td>
    </tr>
    <tr>
      <th>1926-02</th>
      <td>-0.161</td>
      <td>-2.066</td>
    </tr>
    <tr>
      <th>1926-03</th>
      <td>-1.088</td>
      <td>-2.286</td>
    </tr>
    <tr>
      <th>1926-04</th>
      <td>0.169</td>
      <td>-1.453</td>
    </tr>
    <tr>
      <th>1926-05</th>
      <td>-2.652</td>
      <td>-0.950</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

## A first look

Three features of the raw data motivate a BEGE model: skewness, kurtosis
above the normal value of 3, and serial correlation in squared deviations
from the mean, which signals volatility clustering. A GARCH model with
normal shocks captures the third; a BEGE model lets all three vary
together, through the two shapes.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [2]:</div>
```

```python
def first_look(series):
    squared = (series - series.mean()) ** 2
    return {"Mean": series.mean(), "Std. dev.": series.std(), "Skewness": series.skew(),
            "Kurtosis": series.kurt() + 3, "AC(1)": series.autocorr(),
            "AC(1) of squares": squared.autocorr()}

pd.DataFrame({name: first_look(data[name]) for name in ["y", "x"]}).T.round(3)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [2]:</div><div class="bege-nb-output"><div>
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
      <th>Skewness</th>
      <th>Kurtosis</th>
      <th>AC(1)</th>
      <th>AC(1) of squares</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>y</th>
      <td>0.564</td>
      <td>2.487</td>
      <td>-0.276</td>
      <td>4.232</td>
      <td>0.221</td>
      <td>0.288</td>
    </tr>
    <tr>
      <th>x</th>
      <td>-0.095</td>
      <td>1.086</td>
      <td>-0.049</td>
      <td>2.532</td>
      <td>0.916</td>
      <td>0.807</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

The series is negatively skewed and fat-tailed, and its squares are
autocorrelated. The predictor is close to normal and highly persistent, as
valuation ratios and interest-rate spreads typically are. The negative
skewness suggests that bad-environment shocks dominate the large moves;
step 4 measures this directly.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [3]:</div>
```

```python
fig, axes = plt.subplots(2, 1, figsize=(9.5, 4.4), sharex=True, layout="constrained")
for ax, name, color in zip(axes, ["y", "x"], ["#257de0", "#f47230"]):
    ax.plot(data.index.to_timestamp(), data[name], color=color, lw=0.9)
    ax.set_ylabel(name)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e7e7e7")
axes[0].set_title("Simulated monthly series y and predictor x", loc="left", fontsize=11)
plt.show()
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/getting-started-notebook-3-0.png" alt="Plot from executed notebook cell 3: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

## Presample observations and the estimation sample

Lagged terms need earlier observations. The model builds the lagged columns
itself and starts the estimation sample once every lag exists: with one lag
of $y_t$ and of $x_t$, the first month serves only as a lag. `start` sets a
later first date and `end` an earlier last date. Fit every model you intend
to compare on the same sample, because log likelihoods computed on different
observations are not comparable; [step 4](report.md) checks this for you.


```{raw} html
<div class="bege-actions"><a class="md-button" href="../getting-started.html">← Overview</a><a class="md-button md-button--primary" href="specify.html">Next · 2. Specification →</a></div>
```

The outputs on this page come from the executed [guide notebook](../_static/examples/getting-started.ipynb).
