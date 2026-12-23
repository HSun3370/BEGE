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

These pages use quarterly US CPI inflation from 1969Q2 to 2026Q3, 230
quarters, with the inflation forecast of the Survey of Professional
Forecasters (SPF); both ship with the package. Inflation is the percentage
change of the seasonally adjusted CPI between the last months of two
quarters, in percentage points (pp) per quarter, not annualized. The SPF
column is the median forecast of the GDP price index made in the survey of
the previous quarter for the current one, so it is known before the quarter
begins. The data are the 2026-10-20 vintage.

Inflation is a good example because its risks are asymmetric and change
over time. The large surprises of the 1970s and of 2021–22 were upward, the
largest of all, in 2008Q4, was downward, and calm decades separate them. A
GARCH model sees only that volatility rose; a BEGE model asks whether the
upside or the downside tail thickened. The [inflation example](../examples/inflation.md)
goes further, with other mean specifications and the archived estimates.

## Read the data

`bg.datasets.load_quarterly_inflation()` returns the bundled data. For your
own data, `bg.load_timeseries` reads a CSV, Excel or Parquet file, or takes a
DataFrame you already have: it builds a time index from the date column,
sorts the rows and rejects duplicate dates. Monthly, quarterly and annual
data receive a `PeriodIndex`, so `1969Q2` names a quarter rather than a day;
`freq` takes the pandas aliases `"M"`, `"Q"`, `"Y"`, `"W"`, `"D"` and `"B"`.
NumPy arrays work as well, with `dates` and `freq` passed to the model.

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

plt.rcParams.update(bg.journal_rc())  # the style of the package's figures, for ours too
plt.rcParams["figure.dpi"] = 110
data = bg.datasets.load_quarterly_inflation(presample=True)
data[["Inflation", "SPF"]].head(4).round(3)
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
      <th>Inflation</th>
      <th>SPF</th>
    </tr>
    <tr>
      <th>Date</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1968Q4</th>
      <td>1.425</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>1969Q1</th>
      <td>1.404</td>
      <td>0.813</td>
    </tr>
    <tr>
      <th>1969Q2</th>
      <td>1.385</td>
      <td>0.800</td>
    </tr>
    <tr>
      <th>1969Q3</th>
      <td>1.366</td>
      <td>0.794</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

## Presample observations and the estimation sample

Lagged terms need earlier observations. The model builds the lagged columns
itself and starts the estimation sample once every lag exists. With
`presample=True` the loader adds the two quarters before 1969Q2, rebuilt
from the lag columns of the bundled file, so that a model with up to two lags
of inflation can still be estimated from 1969Q2. The SPF forecast for 1968Q4
is not in the data, which is why that cell is missing: the presample rows
only supply lags, and `start="1969Q2"` in [step 2](specify.md) fixes the
first date of the estimation sample. `end` sets an earlier last date. Fit
every model you intend to compare on the same sample, because log likelihoods
computed on different observations are not comparable; [step 4](report.md)
checks this for you.

## A first look

Three features of the raw data motivate a BEGE model: skewness, kurtosis
above the normal value of 3, and serial correlation in squared deviations
from the mean, which signals volatility clustering. A GARCH model with
normal shocks captures the third; a BEGE model lets all three vary together,
through the two shapes. The forecast error, inflation minus the SPF
forecast, previews the shocks the model will describe:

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

sample = data.loc["1969Q2":]
columns = {"Inflation": sample["Inflation"], "SPF forecast": sample["SPF"],
           "Inflation − SPF": sample["Inflation"] - sample["SPF"]}
pd.DataFrame({name: first_look(series) for name, series in columns.items()}).T.round(3)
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
      <th>Inflation</th>
      <td>0.978</td>
      <td>0.836</td>
      <td>0.407</td>
      <td>7.206</td>
      <td>0.589</td>
      <td>0.279</td>
    </tr>
    <tr>
      <th>SPF forecast</th>
      <td>0.821</td>
      <td>0.483</td>
      <td>1.449</td>
      <td>4.532</td>
      <td>0.970</td>
      <td>0.938</td>
    </tr>
    <tr>
      <th>Inflation − SPF</th>
      <td>0.157</td>
      <td>0.647</td>
      <td>-0.693</td>
      <td>10.702</td>
      <td>0.267</td>
      <td>0.047</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

Inflation averaged 0.98 pp per quarter, about 4% a year. It is positively
skewed, with a kurtosis of 7.2, and its squares are autocorrelated. The SPF
forecast is much smoother and very persistent. The forecast error is the more
telling series: negatively skewed, because of one quarter, 2008Q4, when
inflation fell to −3.4 pp, and with a kurtosis of 10.7. Its squares show
little first-order autocorrelation, also because of that quarter, but the
figure below shows long volatile and calm periods, and
[step 5](analyze.md#is-the-model-adequate) finds strong clustering in squared
inflation over twelve lags. The SPF forecasts the GDP price index, which has
on average risen more slowly than the CPI, so the error has a positive mean;
the intercept of the mean model absorbs it.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [3]:</div>
```

```python
dates = sample.index.to_timestamp()
fig, ax = plt.subplots(figsize=(6.5, 2.5), layout="constrained")
ax.plot(dates, sample["Inflation"], color="#257de0", label="CPI inflation")
ax.plot(dates, sample["SPF"], color="#f47230", label="SPF forecast")
ax.axhline(0, color="#8f8f8f", lw=0.6, ls="--")
ax.set(ylabel="pp per quarter", title="Quarterly CPI inflation and the SPF forecast")
ax.legend(loc="upper right", ncols=2)
plt.show()
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/getting-started-notebook-3-0.png" alt="Plot from executed notebook cell 3: the example data, density, parameter recovery or conditional moments."></div>
```

:::::


```{raw} html
<div class="bege-actions"><a class="md-button" href="../getting-started.html">← Overview</a><a class="md-button md-button--primary" href="specify.html">Next · 2. Specification →</a></div>
```

The outputs on this page come from the executed [guide notebook](../_static/examples/getting-started.ipynb).
