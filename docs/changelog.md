# Change log

## Learn BEGE rewritten for economists

- A new opening page introduces the model and the package, with four cards
  (Learn BEGE, user manual, examples, reference), the authors, the citation
  and a disclaimer.
- A new page, The BEGE density, presents the model in paragraphs: notation,
  the cumulants and their two-factor structure, the Gaussian limit, and the
  density as a convolution with a positive and a negative branch written
  with Tricomi's function, linked to the Whittaker form of Bekaert, Engstrom
  and Ermolov (2015).
- The interactive density explorer, in the probability-density section, is
  the only picture of the density on the site. It shows the two building
  blocks alone (one scale set to zero) and four characteristic cases
  (Gaussian limit, excess kurtosis, bad and good environment), and compares
  every density with a normal density of the same variance. The iid example
  reports the density in tables instead of figures.
- "BEGE-GARCH and BEGE-EGARCH" and "Other BEGE volatility models" are merged
  into one page, Volatility dynamics: the model $y_t=\mu_{t-1}+u_t$ with all
  notation, the log likelihood, Full BEGE-GJR, its three restrictions and
  BEGE-EGARCH. The archived inflation estimates moved to the inflation example.
- A new Examples gallery shows a figure for each example.
- Tables use one booktabs style across the site, and the example notebooks
  label parameters with their symbols and format every number. The
  inflation example formats its tables, keeps the model comparison to the
  information criteria and draws the data in the package's plot style; the
  research reference figure uses the same palette.

## Examples restructure

- The Examples section now has three entries: 1. Synthetic data, 2.
  Inflation dynamics and 3. Stock return dynamics (in preparation).
- Synthetic data has two executed pages, iid BEGE and Full BEGE-GJR. Each
  simulates from known parameters, estimates the model and compares the
  estimates with the truth, then shows a ten-replication simulation study
  (`examples/recovery_study.py`): estimates, bias, RMSE and 95% coverage as
  the sample size T grows.
- The iid BEGE page absorbs the density-evaluation page and the earlier
  density and parameter-recovery examples.
- The inflation example offers its data download at the top and shows only
  the columns the model uses.

## Five-step workflow

- Added `load_timeseries`, `set_time_index` and `frequency_name`, with
  statsmodels conventions for `endog`, `exog`, `dates`, `freq` and `missing`.
- `BEGE` takes a DataFrame with `endog` and `exog` column names, AutoReg-style
  `lags`, ARDL-style `exog_lags`, `hold_back` and `start`/`end` sample limits.
- `print(model)` and every summary show the model as equations, in Unicode
  in a terminal and typeset in a notebook.
- `fit` screens random feasible starting values from stable ranges, runs
  several local searches and records the seed. Partial starting values,
  six local methods and differential evolution are supported.
- Robust standard errors are computed after a converged fit. Summaries add
  HQIC, the estimation sample, the search record and quantiles of the
  conditional variance, skewness, kurtosis and shapes.
- Added `plot_volatility`, `plot_shapes` and a restyled `plot_moments`.
- `ShapeProcess` and `BEGE` can be subclassed with a recursion, extra
  parameters or a new conditional mean.
- Replaced the Use the package pages with a six-page guide built from one
  executed notebook; rewrote the inflation example with the new calls.

## Density-first learning sequence

- Rebuilt the homepage around the BEGE definition, notation, moment formulas and interactive PDF explorer.
- Added a second page introducing Full BEGE-GJR and BEGE-EGARCH, with selected quarterly inflation research estimates and analysis.
- Added source snapshots, reproducible reference paths and later tutorial links; moved the other volatility models after the main illustration.

## Package organization

- Added `bege_current.api` and focused time-series, distribution and graphics APIs.
- Moved `BEGE` into `tsa/bege.py`, with separate results, optimizer and reporting modules.
- Added standalone `bege_pdf`, `bege_rvs` and `bege_moments` functions.
- Isolated the original research interfaces under `legacy` and retained old import paths.
- Preserved the numerical density engine and added import/serialization compatibility checks.

## Time-series interface and figures

- Added `data`, `exog`, string mean choices and AR lag options to `BEGE`.
- Added named data, estimation-sample and coefficient-to-variable properties.
- Extended ARX to higher-order and selected lags, including simulation and stationarity checks.
- Added date-aware `plot_moments()` and `plot_fit()` methods and redesigned the path dashboard.
- Updated the executed inflation example to use the simpler interface and built-in plots.

## Interactive PDF explorer

- Added six clickable presets and individual shape/scale buttons covering
  256 evaluated density settings.
- Added live moment summaries, baseline comparison, a wider plotting range,
  matching Python code and CSV downloads.

## Density and large-sample recovery

- Added PDF evaluation and vectorized iid draws to `BEGEDistribution`.
- Added an executed PDF, sampling and four-parameter MLE tutorial.
- Added a five-replication recovery study extending to 100,000 observations,
  with all parameter paths, errors, optimizer diagnostics and reproducible files.
- Kept the dynamic GARCH simulation exercise separate from iid density recovery.

## Notebook examples

- Added an executed quarterly inflation notebook with descriptive statistics,
  five fitted-model summaries, conditional-moment plots and downloadable results.
- Added notebook input/output styling and scrolling for wide tables on mobile.
- Fixed the conditional kurtosis property to return the stored series.

## Modular package and examples

- Added composable mean, shape-process, distribution and optimizer classes.
- Added Constant, BadGood, InflationDeflation, Full BEGE and BEGE-EGARCH.
- Added local MLE, differential evolution and combined searches.
- Added result tables, moments, diagnostic plots and optional numerical inference.
- Added a gamma-peak bound check around density evaluation in model fits.
- Added simulation recovery and quarterly inflation examples with saved results.
- Preserved the legacy estimator and density interfaces.

## Release preparation

- Added searchable documentation, worked examples and a generated API reference.
- Added local preview, documentation checks and distribution builds.
- Added opt-in deployment templates for GitHub Pages and package publishing.
- Documented numerical limitations observed in the research experiments.

## Existing source snapshot

The source identifies itself as version 1.0.0. This is the current development
snapshot's version, and is not a claim that a public release exists.
The numerical algorithms have not been changed by the documentation work.
