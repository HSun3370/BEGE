# API reference

Use `import bege_current.api as bg` for interactive work. The same objects
are available through the direct implementation paths documented below.
See [package structure and imports](package-structure.md) for the source map
and [numerical behavior](numerics.md) for the density implementation's limits.

## Data

```{eval-rst}
.. automodule:: bege_current.tsa.data
   :members: load_timeseries, set_time_index, frequency_name
```

## Model class and components

```{eval-rst}
.. automodule:: bege_current.tsa.bege
   :members: BEGE

.. automodule:: bege_current.tsa.mean
   :members: MeanModel, ConstantMean, ZeroMean, ARXMean, ForecastMean

.. automodule:: bege_current.tsa.volatility
   :members: ShapeProcess, ConstantBEGE, BadGoodBEGE, InflationDeflationBEGE, FullBEGE, BEGEEGARCH, volatility_from_name
```

## Standalone density, sampling and moments

```{eval-rst}
.. automodule:: bege_current.distributions.bege
   :members: bege_pdf, bege_logpdf, bege_logpdf_with_partials, bege_rvs, bege_moments, BEGEDistribution
   :imported-members:
```

## Optimization

```{eval-rst}
.. automodule:: bege_current.base.optimizer
   :members: MaximumLikelihood, DifferentialEvolution
```

## Results and tests

```{eval-rst}
.. automodule:: bege_current.tsa.results
   :members: BEGEResult, SimulationResult

.. automodule:: bege_current.tsa.stattools
   :members: describe, ljung_box
```

## Comparing models

```{eval-rst}
.. autofunction:: bege_current.tsa.results.compare_results

.. autofunction:: bege_current.tsa.results.compare_estimates

.. autofunction:: bege_current.tsa.results.compare_moments

.. autoclass:: bege_current.iolib.summary.EstimatesTable
   :members: as_text, as_html, as_latex
```

## Summaries and figures

```{eval-rst}
.. automodule:: bege_current.iolib.summary
   :members: ResultSummary, ModelSpecification

.. automodule:: bege_current.graphics.tsaplots
   :members: plot_paths, plot_comparison, plot_series, journal_rc, journal_style
```

Every figure is drawn from `result.paths`, an ordinary DataFrame, so the
data behind it can be plotted or exported in any other way.
`plt.rcParams.update(bg.journal_rc())` styles your own figures like the
package's, and `shade=bg.datasets.nber_recessions()` marks recessions on any
path plot or comparison.

## Datasets

```{eval-rst}
.. automodule:: bege_current.datasets
   :members: load_quarterly_inflation, inflation_model, archived_parameters, nber_recessions, load_simulated_monthly, simulated_parameters, file_path
```

## Numerical diagnostics

```{eval-rst}
.. automodule:: bege_current.distributions.api
   :members: DensityRouteTracker, density_engine_info, log_hyperu_integral, log_hyperu_integral_derivatives
   :imported-members:
```

## Legacy research interfaces

Existing imports remain available; new applications should use `bg.BEGE`.

```{eval-rst}
.. automodule:: bege_current.legacy.model
   :members: BEGEModel, FilterResult, LikelihoodEvaluation, filter_states

.. automodule:: bege_current.legacy.estimation
   :members: BEGEFit, default_initial_guess, estimate_bege
```
