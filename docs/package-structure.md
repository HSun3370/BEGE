# Package structure and imports

BEGE follows the public-API and subject-area organization used by
[statsmodels](https://www.statsmodels.org/stable/api-structure.html).
Use one convenient import in notebooks; import directly from the implementation
module when writing reusable Python code. The package name remains
`bege_current` during the local release preview.

## One public API

```python
import bege_current.api as bg

data = bg.datasets.load_quarterly_inflation(presample=True)
model = bg.BEGE(data, endog="Inflation", exog="SPF", lags=1,
                volatility="full", start="1969Q2")
result = model.fit(seed=1)
print(result.summary())
figure = result.plot_moments()
```

`BEGE` is the model class. It holds the time series, mean specification,
shape process and distribution adapter. `fit()` returns a `BEGEResult`
containing estimated coefficients, conditional paths and diagnostics.
`bg.tsa.BEGE` refers to the same class.

Density evaluation does not require constructing a model:

```python
pdf = bg.bege_pdf([-1.0, 0.0, 1.0], p=2, n=1.5, sigma_p=.5, sigma_n=.75)
draws = bg.bege_rvs(2, 1.5, .5, .75, size=1000, random_state=42)
moments = bg.bege_moments(2, 1.5, .5, .75)
```

The functional density and moment implementations are also used by the
`BEGEDistribution` adapter inside a model. Model log-density evaluation
retains its gamma-peak bound check. The original numerical density kernel
and its derivative calculations are unchanged by this reorganization.

## Source layout

```text
code/
├── pyproject.toml                 # Dependencies and build/lint configuration
├── README.md
└── src/bege_current/
    ├── __init__.py                # Version and lazy compatibility exports
    ├── api.py                     # Recommended public entry point
    ├── _version.py
    ├── tsa/
    │   ├── api.py                 # Time-series public API
    │   ├── data.py                # load_timeseries, time indexes, frequencies
    │   ├── bege.py                # BEGE model: fit, evaluate, fix, simulate
    │   ├── mean.py                # Zero, constant, ARX and forecast means
    │   ├── volatility.py          # Five shape processes and the ShapeProcess base
    │   ├── _symbols.py            # Parameter symbols for printed equations
    │   ├── stattools.py           # describe, ljung_box
    │   └── results.py             # Results, inference, tests and comparisons
    ├── distributions/
    │   ├── api.py
    │   ├── bege.py                # PDF, log-PDF exports, draws and moments
    │   └── _density.py            # Private numerical density engine
    ├── base/
    │   └── optimizer.py           # Local MLE and differential evolution
    ├── graphics/
    │   ├── api.py
    │   └── tsaplots.py            # Journal-style path, comparison and data figures
    ├── iolib/
    │   └── summary.py             # Summaries and comparison tables (text, HTML, LaTeX)
    ├── datasets/                  # Bundled inflation data and loaders
    ├── legacy/                    # Original research model and estimator
    └── …                          # Compatibility modules listed below
```

| Area | Responsibility |
|---|---|
| Data | `tsa/data.py` and the bundled `datasets/` |
| Estimation | `tsa/bege.py`, mean/shape components and `base/optimizer.py` |
| Density | Standalone functions in `distributions/bege.py` |
| Evaluation | `tsa/results.py`, `tsa/stattools.py`, `graphics/tsaplots.py` and `iolib/summary.py` |
| Examples | Repository-level `examples/` scripts and executed notebooks |
| Tests | Repository-level `tests/`, including import and compatibility tests |
| Documentation | Repository-level `docs/` and generated website |

Only the Python package and its bundled datasets go into the wheel. Example
runs, the paper, local environments and website build outputs are outside the
installed package. This preserves the existing separation between estimation,
evaluation and examples while making each source module's purpose explicit.

## What the package does and what your code does

The package holds everything that is the same in every application; the
examples hold only choices that belong to one study.

| The package | Your code (as in the examples) |
|---|---|
| The model, its likelihood and its restrictions: `bg.BEGE` with a mean and a shape process | The data, the sample and the specification |
| One optimization per call: `fit(seed=...)`, local or differential evolution | How many seeds to run, on how many cores or cluster jobs, and which fit to keep |
| Robust or observed standard errors, the summary and its notes | Which models to compare and which tests to report |
| Tests: `result.compare_lr_test`, `result.test_serial_correlation`, `bg.ljung_box`, `bg.describe` | Interpreting the reference distribution, for example at the boundary |
| Tables: `bg.compare_results`, `bg.compare_estimates` (text, HTML and LaTeX), `bg.compare_moments`, `result.moment_summary` | Captions, and tables built from `result.paths` |
| Figures: `result.plot`, `bg.plot_comparison`, `bg.plot_series`, `bg.journal_rc`, `bg.datasets.nber_recessions` | Figures of your own, from `result.paths` in the same style |
| Extension points: `bg.ShapeProcess` and subclasses of `bg.BEGE` | New shape processes and new models |

A loop over seeds is a few lines, and how to spread it over cores depends on
the machine, so the package leaves it to you; the
[Estimation](guide/estimate.md) step shows a loop, a process pool and a
cluster array.

## Direct imports

```python
from bege_current.tsa.bege import BEGE
from bege_current.tsa.mean import ARXMean
from bege_current.distributions.bege import bege_pdf, bege_logpdf, bege_rvs
from bege_current.base.optimizer import DifferentialEvolution
```

Internal modules use these direct paths. They do not import through `api.py`
or through compatibility modules. Importing `bege_current` itself loads only
package metadata; a direct density import does not load the time-series or
reporting modules. Matplotlib is optional and is imported when plotting.

## Existing code continues to work

The following paths re-export the canonical objects. They do not contain a
second estimator or density implementation.

| Existing path | Canonical implementation |
|---|---|
| `bege_current.BEGE` | `bege_current.tsa.bege.BEGE` |
| `bege_current.estimation.base` | `bege_current.tsa.bege` |
| `bege_current.estimation.mean` | `bege_current.tsa.mean` |
| `bege_current.estimation.volatility` | `bege_current.tsa.volatility` |
| `bege_current.estimation.distribution` | `bege_current.distributions.bege` |
| `bege_current.estimation.optimizers` | `bege_current.base.optimizer` |
| `bege_current.evaluation.results` | `bege_current.tsa.results` |
| `bege_current.evaluation.plots` | `bege_current.graphics.tsaplots` |
| `bege_current.density` | Distribution functions and numerical diagnostics |
| `bege_current.model.BEGEModel` | `bege_current.legacy.model.BEGEModel` |
| `bege_current._legacy_estimation` | `bege_current.legacy.estimation` |

Previously saved model/result objects retain resolvable class paths. The
legacy research model keeps its original state initialization convention;
new code should use `bg.BEGE`. The [API reference](api.md) documents the
canonical implementations, and [contributing](contributing.md) explains the
checks required when changing the package.
