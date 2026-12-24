# Change log

## One seed per call, and model comparisons in the package

- `fit` now runs one optimization per call: one local search from the best
  of its screened random draws, or one differential-evolution run
  (`n_starts` defaults to 1, previously 5). A search over seeds is a loop,
  and how to spread it over cores or cluster jobs is left to the user; the
  Estimation step shows a loop, a process pool and a cluster array, and
  illustrates differential evolution in one run.
- New in the package, previously written out in the examples:
  `result.compare_lr_test(restricted)` (likelihood-ratio test of a nested
  model, as in statsmodels), `result.test_serial_correlation(lags)`
  (Ljung–Box tests on the standardized residuals and their squares),
  `bg.describe` and `bg.ljung_box` for any series, `bg.compare_estimates`
  (estimates of several models side by side with standard errors in
  parentheses, as text, HTML or a booktabs LaTeX table),
  `bg.compare_moments` (conditional moments over the sample, by model),
  `bg.plot_comparison` (the conditional variance, skewness and kurtosis of
  several models in one journal-style figure) and `bg.plot_series` (data in
  the same style). Package structure documents what the package does and
  what user code does.
- The user manual and the inflation example estimate each model with one
  call to `fit`. The manual reports a 20-seed search of the Full model run
  outside the page, in which only seed 9 reaches the highest maximum, and
  refits that seed.
- 2. Inflation dynamics is shorter: the Full model is the worked example,
  and the five models are compared in one table of estimates, one figure
  and one table of conditional moments. `examples/quarterly_inflation.py`
  estimates the five models from the command line, with `--seeds` and
  `--jobs`.

## General estimation defaults and a rewritten user manual

- `model.bounds` is now the parameter space and nothing more: positive
  scales, nonnegative shape intercepts and loadings, persistence in
  $[0,1]$, stationary AR coefficients; intercepts, regressor coefficients and
  the EGARCH $\omega_j$ and $\gamma_j$ are unrestricted. The limits inherited
  from the inflation research code (scales at most 2 or 10 standard
  deviations, shape intercepts and levels at most 10, loadings at most 2,
  $\omega_j\in[-5,5]$, $\gamma_j\in[-2,2]$, data-scaled boxes for the mean)
  are gone, and no limit depends on the data or their units.
- `fit` starts every local search from a screened random draw, or from
  `start_params`. The deterministic start built from the research code's
  default shape values is gone. `starting_values()` now returns the center
  of the random-start region, used only to complete a partial
  `start_params` dict. Differential evolution searches the range of the
  random draws, widened by half, where a limit is infinite.
- Summaries label parameters by the symbols of the printed specification
  (ρ₁, φₚ⁺, σₙ, typeset in notebooks), regressors as dated variables (yₜ₋₁,
  xₜ₋₁), parameter descriptions in terms of the good and bad environment,
  and the conditional-moment rows as Vₜ, √Vₜ, Sₜ, Kₜ, pₜ and nₜ.
  `parameter_symbols` labels your own tables the same way, and
  `print(model)` lists each symbol with its name in code. Custom shape
  processes can describe their parameters through `descriptions`.
- The user manual (Getting started) explains each modeling choice and its
  econometrics with little code: what the model assumes about the data, the
  information set for the mean, what each volatility specification asks of
  the data, identification and boundaries, why the likelihood needs random
  starts, sandwich standard errors and when they are withheld, the news
  impact of shocks, tests of nested specifications with boundary and
  nuisance-parameter caveats, and residual diagnostics. It uses quarterly
  inflation throughout and shows how the inflation likelihood's two local
  maxima differ.
- Figures of conditional paths follow the conventions of journal figures:
  serif type, lettered panels, no gridlines, open axes, reference lines for
  symmetry and normal kurtosis, and optional shaded periods (`shade=`).
  `bg.journal_rc()` and `bg.journal_style()` give your own figures the same
  style, and `bg.datasets.nber_recessions()` returns NBER recession dates.
  The data behind every figure are in `result.paths`.
- A simulated monthly data set, `simulated_monthly.csv` (1,200 months of a
  series `y` and a predictor `x`, with `datasets.load_simulated_monthly()`
  and the true values in `datasets.simulated_parameters()`), is bundled as a
  test case with known parameters.
- The inflation example shows its archived estimates in the new summary
  layout; the numbers are unchanged.
- Both simulation studies now have 100 replications (the iid study also
  nine sample sizes, 250 to 100,000). The figures of estimates against T
  show every replication with the median and bands for the middle 50% and
  90%, and the RMSE figure a bootstrap band. With 100 replications the
  coverage of the 95% intervals reaches 0.94 at the largest sizes in both
  studies.
- Both simulation studies were rerun with the new defaults. Every Full
  BEGE-GJR fit reaches the same maximum as before. In the iid study only
  T = 250 changes: two fits that had stopped at the old upper limit of 10 on
  a shape now reach higher maxima with much larger shapes.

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
