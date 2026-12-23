# Large-sample parameter recovery

Do all four BEGE density parameters approach their generating values as the
sample grows? This experiment estimates $(p,n,\sigma_p,\sigma_n)$ jointly
at **$N=250,1{,}000,5{,}000,20{,}000,100{,}000$**, over **five independent
replications**. Within each replication, smaller samples are prefixes of
the same long draw. Every reported estimate is retained.

Here $N$ is the sample size and $n$ is the negative-shock shape. The mean is
known to be zero and the four density parameters are constant. This study
therefore concerns iid density estimation, not the additional persistence
and response coefficients of a dynamic GARCH model.

## Design and reproducibility

The true values are $p=2$, $n=1.5$, $\sigma_p=0.5$, $\sigma_n=0.75$.
The fixed estimation box is $p,n\in[1.05,8]$ and
$\sigma_p,\sigma_n\in[0.1,1.5]$. The truth is in its interior.
These restrictions exclude the singular likelihood region for this exercise.

Each fit maximizes the sample likelihood using bounded L-BFGS-B with up to
400 iterations. Three data-scaled starts are tried; from the second sample
size onward, the preceding smaller-sample estimate supplies a fourth start.
The candidate with the highest evaluated likelihood is retained. The true
parameter values are never supplied to the optimizer as starting values.

Download the reproducibility bundle to obtain this notebook, the study
script and the saved CSV files in one folder. The default cell below reads
the completed experiment. Set `RUN_STUDY = True` to rerun all 25 fits.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [1]:</div>
```

```python
%matplotlib inline
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from density_recovery import run

plt.rcParams.update({"figure.dpi": 110, "font.size": 10})
RUN_STUDY = False
folder = Path("density-recovery")
if RUN_STUDY:
    run(sizes=[250, 1000, 5000, 20000, 100000], replications=5,
        seed=20261222, maxiter=400, output=folder)

settings = json.loads((folder / "run.json").read_text())
estimates = pd.read_csv(folder / "estimates.csv")
runs = pd.read_csv(folder / "runs.csv")
summary = pd.read_csv(folder / "summary.csv")
parameter_names = ["p_bar", "n_bar", "sigma_p", "sigma_n"]
labels = ["p", "n", "sigma_p", "sigma_n"]
pd.DataFrame({"True value": settings["truth"]})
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
      <th>True value</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>p_bar</th>
      <td>2.00</td>
    </tr>
    <tr>
      <th>n_bar</th>
      <td>1.50</td>
    </tr>
    <tr>
      <th>sigma_p</th>
      <td>0.50</td>
    </tr>
    <tr>
      <th>sigma_n</th>
      <td>0.75</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

## Follow every parameter as N grows

Thin lines show every replication. The thick line shows the median estimate,
and the dashed horizontal line shows the true value. No replication is
selected for display on the basis of its recovery performance. The
horizontal axis is logarithmic.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [2]:</div>
```

```python
fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
for ax, parameter, label in zip(axes.ravel(), parameter_names, labels):
    block = estimates.loc[estimates.parameter == parameter]
    for replication, path in block.groupby("replication"):
        path = path.sort_values("N")
        ax.plot(path.N, path.estimate, color="#88b3ac", alpha=0.7, linewidth=1)
    centers = block.groupby("N").estimate.median()
    ax.plot(centers.index, centers, color="#17656b", marker="o", label="Median estimate")
    ax.axhline(settings["truth"][parameter], color="#c77c27", linestyle="--", label="True value")
    ax.set(xscale="log", xlabel="Sample size N", ylabel="Parameter estimate", title=label)
    ax.legend(frameon=False, fontsize=8)
plt.show()
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/parameter-recovery-notebook-2-0.png" alt="Plot from executed notebook cell 2: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

### Mean estimates by sample size

The table shows the mean across all five replications, including any
unconverged or boundary candidates. Compare the last row with the true
values above. Five replications are enough for a worked example, not a
precise Monte Carlo assessment.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [3]:</div>
```

```python
summary.pivot(index="N", columns="parameter", values="mean_estimate")[parameter_names].round(5)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [3]:</div><div class="bege-nb-output"><div>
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
      <th>parameter</th>
      <th>p_bar</th>
      <th>n_bar</th>
      <th>sigma_p</th>
      <th>sigma_n</th>
    </tr>
    <tr>
      <th>N</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>250</th>
      <td>1.38731</td>
      <td>2.60574</td>
      <td>0.55335</td>
      <td>0.69423</td>
    </tr>
    <tr>
      <th>1000</th>
      <td>2.01942</td>
      <td>1.80089</td>
      <td>0.52406</td>
      <td>0.69435</td>
    </tr>
    <tr>
      <th>5000</th>
      <td>1.68391</td>
      <td>1.60695</td>
      <td>0.53773</td>
      <td>0.73100</td>
    </tr>
    <tr>
      <th>20000</th>
      <td>1.91997</td>
      <td>1.44861</td>
      <td>0.51279</td>
      <td>0.76651</td>
    </tr>
    <tr>
      <th>100000</th>
      <td>2.01284</td>
      <td>1.48988</td>
      <td>0.49858</td>
      <td>0.75302</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

## Measure recovery errors

For each coefficient, report

$$\mathrm{RMSE}_N=\sqrt{\frac{1}{R}\sum_{r=1}^{R}
(\hat\theta_{N,r}-\theta_0)^2},\qquad R=5.$$

Lower RMSE means closer recovery across replications. The dashed guide has
slope $N^{-1/2}$ and is anchored to the first RMSE for each parameter. It is
a rate-of-convergence reference, not a fitted line or a guaranteed error bound.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [4]:</div>
```

```python
fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
for ax, parameter, label in zip(axes.ravel(), parameter_names, labels):
    block = summary.loc[summary.parameter == parameter].sort_values("N")
    guide = block.rmse.iloc[0] * np.sqrt(block.N.iloc[0] / block.N)
    ax.loglog(block.N, block.rmse, marker="o", color="#17656b", label="RMSE, all replications")
    ax.loglog(block.N, guide, linestyle="--", color="#999999", label="N^(-1/2) reference")
    ax.set(xlabel="Sample size N", ylabel="RMSE", title=label)
    ax.legend(frameon=False, fontsize=8)
plt.show()
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/parameter-recovery-notebook-4-0.png" alt="Plot from executed notebook cell 4: the example data, density, parameter recovery or conditional moments."></div>
```

:::::

### Recovery at the largest sample size

Compare the mean estimate, bias and RMSE at the largest N. Relative RMSE
expresses the error as a percentage of the absolute true value.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [5]:</div>
```

```python
largest = summary.loc[summary.N == summary.N.max()].set_index("parameter").loc[parameter_names].copy()
last = largest[["true", "mean_estimate", "bias", "rmse"]].copy()
last["Relative RMSE (%)"] = 100 * last.rmse / abs(last.true)
last.round(5)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [5]:</div><div class="bege-nb-output"><div>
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
      <th>true</th>
      <th>mean_estimate</th>
      <th>bias</th>
      <th>rmse</th>
      <th>Relative RMSE (%)</th>
    </tr>
    <tr>
      <th>parameter</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>p_bar</th>
      <td>2.00</td>
      <td>2.01284</td>
      <td>0.01284</td>
      <td>0.06550</td>
      <td>3.27511</td>
    </tr>
    <tr>
      <th>n_bar</th>
      <td>1.50</td>
      <td>1.48988</td>
      <td>-0.01012</td>
      <td>0.03436</td>
      <td>2.29059</td>
    </tr>
    <tr>
      <th>sigma_p</th>
      <td>0.50</td>
      <td>0.49858</td>
      <td>-0.00142</td>
      <td>0.00887</td>
      <td>1.77402</td>
    </tr>
    <tr>
      <th>sigma_n</th>
      <td>0.75</td>
      <td>0.75302</td>
      <td>0.00302</td>
      <td>0.00864</td>
      <td>1.15178</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

### Optimizer status and boundary estimates

A successful numerical stopping rule does not establish statistical
consistency or a global maximum. Boundary estimates in small samples also
matter when interpreting the recovery plots. This table keeps those outcomes
visible instead of dropping them from the reported errors.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [6]:</div>
```

```python
runs.groupby("N").agg(
    replications=("replication", "size"),
    converged=("converged", "sum"),
    boundary_estimates=("at_bound", "sum"),
    mean_seconds=("seconds", "mean"),
).round(2)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [6]:</div><div class="bege-nb-output"><div>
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
      <th>replications</th>
      <th>converged</th>
      <th>boundary_estimates</th>
      <th>mean_seconds</th>
    </tr>
    <tr>
      <th>N</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>250</th>
      <td>5</td>
      <td>5</td>
      <td>3</td>
      <td>0.66</td>
    </tr>
    <tr>
      <th>1000</th>
      <td>5</td>
      <td>5</td>
      <td>1</td>
      <td>2.51</td>
    </tr>
    <tr>
      <th>5000</th>
      <td>5</td>
      <td>5</td>
      <td>0</td>
      <td>11.31</td>
    </tr>
    <tr>
      <th>20000</th>
      <td>5</td>
      <td>5</td>
      <td>0</td>
      <td>42.30</td>
    </tr>
    <tr>
      <th>100000</th>
      <td>5</td>
      <td>5</td>
      <td>0</td>
      <td>209.42</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

## What this experiment establishes

Check whether every parameter's RMSE is smaller at the largest sample size
than at the smallest. This comparison uses all replications and does not
require errors to fall at every intermediate sample size.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [7]:</div>
```

```python
first = summary.loc[summary.N == summary.N.min()].set_index("parameter").loc[parameter_names]
check = pd.DataFrame({"RMSE at smallest N": first.rmse, "RMSE at largest N": largest.rmse})
check["Ratio (largest / smallest)"] = check.iloc[:, 1] / check.iloc[:, 0]
check["Lower at largest N"] = check.iloc[:, 1] < check.iloc[:, 0]
check.round(5)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [7]:</div><div class="bege-nb-output"><div>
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
      <th>RMSE at smallest N</th>
      <th>RMSE at largest N</th>
      <th>Ratio (largest / smallest)</th>
      <th>Lower at largest N</th>
    </tr>
    <tr>
      <th>parameter</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>p_bar</th>
      <td>0.78483</td>
      <td>0.06550</td>
      <td>0.08346</td>
      <td>True</td>
    </tr>
    <tr>
      <th>n_bar</th>
      <td>2.33045</td>
      <td>0.03436</td>
      <td>0.01474</td>
      <td>True</td>
    </tr>
    <tr>
      <th>sigma_p</th>
      <td>0.14436</td>
      <td>0.00887</td>
      <td>0.06144</td>
      <td>True</td>
    </tr>
    <tr>
      <th>sigma_n</th>
      <td>0.22709</td>
      <td>0.00864</td>
      <td>0.03804</td>
      <td>True</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

Consistency is an asymptotic statement: under identification, correct
specification, suitable regularity conditions and adequate likelihood
maximization, estimates concentrate around the true values as N increases.
A finite simulation can provide evidence of that behavior, but cannot prove
that every estimate will equal the truth or improve monotonically.

This demonstration estimates all four density parameters jointly. It does
not establish recovery for all dynamic GARCH coefficients. The separate
dynamic-model exercise retains its own parameter-recovery results.
Increase the replication count, change the generating parameters and extend
the sample-size grid to assess how broadly the evidence applies.

## Downloads and related examples

- [Reproducibility bundle: notebook, script, estimates and diagnostics](../_static/examples/parameter-recovery-bundle.zip)
- [Executed recovery notebook](../_static/examples/parameter-recovery.ipynb)
- {download}`Study script <../../examples/density_recovery.py>`
- [Plot the PDF, draw a sample and estimate the parameters](density.md)
- [Dynamic GARCH specifications: separate simulation exercise](dynamic-recovery.md)
