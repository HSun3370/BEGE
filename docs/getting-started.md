```{raw} html
<div class="bege-eyebrow">Getting started · Overview</div>
```

# Getting started

The package estimates BEGE time-series models in five steps, in the style of
statsmodels: load the data, specify the model, estimate it, report the
results and analyze the conditional paths. Mean and volatility processes are
precanned, so a model takes one line. Every step has its own page with
executed code; this page installs the package and shows the whole workflow.

## Install the local package

Use Python 3.10 or newer. From the root of this repository,

```bash
python -m venv .venv-dev
source .venv-dev/bin/activate
python -m pip install -e "./code[plots,performance]"
```

On Windows, activate with `.venv-dev\Scripts\Activate.ps1`. The
`performance` extra installs Numba, which compiles the shape recursions.

The distribution name is `bege-current` and the Python import is
`bege_current`. These are the existing names, pending the release decision.

## The workflow in five steps

```python
import bege_current.api as bg

# 1. Load data: a time-indexed DataFrame (bg.load_timeseries reads your own files)
data = bg.datasets.load_quarterly_inflation(presample=True)

# 2. Specify: ARX(1) mean with the SPF forecast, Full BEGE volatility
model = bg.BEGE(data, endog="Inflation", exog="SPF", lags=1,
                volatility="full", start="1969Q2")
print(model)                     # the model in equations

# 3. Estimate by maximum likelihood from screened random starts
result = model.fit(seed=1)

# 4. Report: specification, estimates, statistics and moment quantiles
print(result.summary())

# 5. Analyze: conditional variance, skewness, kurtosis and shapes over time
result.plot_moments()
```

| Step | What it covers |
|---|---|
| [1. Load data](guide/data.md) | Reading files, dates and frequencies, missing values |
| [2. Specify the model](guide/specify.md) | Zero, constant and ARX means with any lags; the five volatility processes |
| [3. Estimate](guide/estimate.md) | Random starting values, your own starting values, optimization methods |
| [4. Report results](guide/report.md) | The summary, information criteria, conditional-moment quantiles, comparisons |
| [5. Analyze conditional paths](guide/analyze.md) | Plots of volatility, skewness, kurtosis and the shapes $p_t$, $n_t$ |
| [Advanced](guide/advanced.md) | The density alone, custom volatility processes, subclassing `BEGE` |

The [inflation example](examples/inflation.md) applies the same calls to
all five volatility processes and reproduces the archived estimates.

## Use only the density

The density functions work on their own, for example inside another
estimation system. For an innovation of −0.25, shapes 2 and 1, and scales
0.50 and 0.25, the density is exactly $16/(9e)$:

```{doctest}
>>> import numpy as np
>>> from bege_current.api import bege_logpdf
>>> value = bege_logpdf(-0.25, 2., 1., .50, .25)
>>> bool(np.allclose(value, np.log(16 / (9 * np.e)), atol=1e-12))
True
```

The innovation and shapes broadcast; both scales are scalars:

```python
u = np.array([-1.0, 0.2, 1.5])
p = np.array([2.0, 2.1, 2.2])
n = np.array([1.5, 1.6, 1.7])
log_density = bege_logpdf(u, p, n, sigma_p=0.8, sigma_n=1.1)
```

The function returns a NumPy array, including a length-one array for scalar
inputs. See [how the density is evaluated](examples/synthetic/iid.md#how-the-density-is-evaluated) for the numerical methods and
[the advanced guide](guide/advanced.md) for a density-only likelihood.

## Evaluate known coefficients

`fix` evaluates a model at given coefficients without estimating:

```{doctest}
>>> from bege_current.api import BEGE, ConstantBEGE
>>> model = BEGE([0.1, -0.2, 0.3], volatility=ConstantBEGE())
>>> fixed = model.fix({"c": 0., "p_bar": 2., "n_bar": 1., "sigma_p": .5, "sigma_n": .25})
>>> bool(np.allclose(fixed.conditional_variance, .5625))
True
>>> bool(np.allclose(model.evaluate(fixed.params).p, 2.))
True
```

```{raw} html
<div class="bege-actions"><a class="md-button md-button--primary" href="guide/data.html">Next · 1. Load data →</a></div>
```
