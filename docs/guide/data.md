# 1. Load data

A BEGE model needs one time series in date order and, optionally, some
regressors. The package follows the statsmodels conventions: the data are a
pandas object with a time index, the modeled series is `endog`, the
regressors are `exog`, and `freq` names the observation frequency.

This guide uses quarterly US CPI inflation and the Survey of Professional
Forecasters (SPF) forecast, which ship with the package. Each step continues
from the previous one; the [complete notebook](../_static/examples/getting-started.ipynb)
runs all of them.

## Read a file

`bg.load_timeseries` reads a CSV, Excel or Parquet file, or takes a
DataFrame you already have. It builds a time index from the date column,
sorts the rows and rejects duplicate dates. The bundled file is a CSV with a
`Date` column.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [1]:</div>
```

```python
%matplotlib inline
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import bege_current.api as bg

plt.rcParams["figure.dpi"] = 110
path = bg.datasets.file_path("quarterly_inflation.csv")
data = bg.load_timeseries(path, date="Date", freq="Q")
data[["Inflation", "SPF"]].head()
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
      <th>1969Q2</th>
      <td>1.385042</td>
      <td>0.800000</td>
    </tr>
    <tr>
      <th>1969Q3</th>
      <td>1.366120</td>
      <td>0.793651</td>
    </tr>
    <tr>
      <th>1969Q4</th>
      <td>1.617251</td>
      <td>0.775194</td>
    </tr>
    <tr>
      <th>1970Q1</th>
      <td>1.591512</td>
      <td>0.763359</td>
    </tr>
    <tr>
      <th>1970Q2</th>
      <td>1.305483</td>
      <td>0.757576</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

Quarterly, monthly and annual data receive a `PeriodIndex`, so `1969Q2`
names a quarter rather than a day. Other frequencies keep their dates in a
`DatetimeIndex`. The frequency aliases are those of pandas and statsmodels:

| `freq` | Frequency | Index labels |
|---|---|---|
| `"Y"` (or `"A"`) | Annual | `1969` |
| `"Q"` | Quarterly | `1969Q2` |
| `"M"` | Monthly | `1969-04` |
| `"W"` | Weekly | Dates |
| `"D"`, `"B"` | Daily, business daily | Dates |

If `freq` is omitted, it is inferred from regularly spaced dates. If a file
has no date column, give the first period instead:
`bg.load_timeseries(path, first_date="1969Q2", freq="Q")`.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [2]:</div>
```

```python
print(data.index[:3])
print(f"{len(data)} quarters: {data.index[0]} to {data.index[-1]}")
```


```{raw} html
<div class="bege-nb-output"><pre>PeriodIndex([&#x27;1969Q2&#x27;, &#x27;1969Q3&#x27;, &#x27;1969Q4&#x27;], dtype=&#x27;period[Q-DEC]&#x27;, name=&#x27;Date&#x27;)
230 quarters: 1969Q2 to 2026Q3
</pre></div>
```

:::::

## Arrays and Series

Arrays work too. As in statsmodels, pass `dates` and `freq` when you build
the model, or attach an index first with `set_time_index`. Without dates,
the model numbers the observations.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [3]:</div>
```

```python
values = data["Inflation"].to_numpy()
series = bg.tsa.set_time_index(values, first_date="1969Q2", freq="Q")
series.index[:3]
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [3]:</div><div class="bege-nb-output"><pre>PeriodIndex([&#x27;1969Q2&#x27;, &#x27;1969Q3&#x27;, &#x27;1969Q4&#x27;], dtype=&#x27;period[Q-DEC]&#x27;)</pre></div>
```

:::::

## Presample observations

Lagged terms need earlier observations. The model builds lags itself and,
by default, starts estimation after the first `max(lags)` rows. To estimate
from 1969Q2 with lagged inflation, the bundled loader can also return the two
preceding quarters, rebuilt from the lag columns of the snapshot:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [4]:</div>
```

```python
data = bg.datasets.load_quarterly_inflation(presample=True)
data[["Inflation", "SPF"]].head(4)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [4]:</div><div class="bege-nb-output"><div>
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
      <td>1.424501</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>1969Q1</th>
      <td>1.404494</td>
      <td>0.813008</td>
    </tr>
    <tr>
      <th>1969Q2</th>
      <td>1.385042</td>
      <td>0.800000</td>
    </tr>
    <tr>
      <th>1969Q3</th>
      <td>1.366120</td>
      <td>0.793651</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

The SPF forecast for 1968Q4 is not in the snapshot, so it is missing. That
row only supplies lagged inflation; [step 2](specify.md) starts the estimation
sample at 1969Q2 with `start="1969Q2"`.

## Missing values

Missing values inside the estimation sample raise an error that names the
first affected date. Pass `missing="drop"` to trim rows with missing values
from the start and end of the sample. Gaps in the middle are never dropped,
because lags and shape recursions would then join periods that are not
adjacent: fill them or shorten the sample. A `PeriodIndex` must have
consecutive periods for the same reason.

## Look at the data

Inflation is the quarterly percentage change of the CPI, so the units are
percentage points (pp) per quarter. SPF is the survey forecast already
aligned with the quarter it forecasts.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [5]:</div>
```

```python
fig, ax = plt.subplots(figsize=(9.5, 3.2), layout="constrained")
ax.plot(data.index.to_timestamp(), data["Inflation"], color="#257de0", lw=1.4, label="Inflation")
ax.plot(data.index.to_timestamp(), data["SPF"], color="#f47230", lw=1.4, label="SPF forecast")
ax.set(ylabel="pp per quarter", title="Quarterly CPI inflation and the SPF forecast")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e7e7e7")
ax.legend(frameon=False, ncols=2, loc="upper right")
plt.show()
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/getting-started-notebook-5-0.png" alt="Plot from executed notebook cell 5: the example data, density, parameter recovery or conditional moments."></div>
```

:::::


```{raw} html
<div class="bege-actions"><a class="md-button" href="../getting-started.html">← Overview</a><a class="md-button md-button--primary" href="specify.html">Next · 2. Specify the model →</a></div>
```

The outputs on this page come from the executed [guide notebook](../_static/examples/getting-started.ipynb).
