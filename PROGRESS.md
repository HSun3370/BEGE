# Progress and next steps

Status as of 2026-12-22 (evening). Repository: <https://github.com/HSun3370/BEGE>.
Website: <https://hsun3370.github.io/BEGE/> (rebuilt and deployed by
`.github/workflows/pages.yml` on every push to `main`).

**Branches.** `main` is what the website shows. `UserManuel` is the working
branch for the simulation studies and the Examples restructure below. Merge
it into `main` to publish the result.

The project covers the whole BEGE volatility model; the density is one part.
Authors, alphabetically: Geert Bekaert, Eric Engstrom, Andrey Ermolov,
Haoyang Sun and Justin Hanzhao Yu.

## Done

**Package (`code/src/bege_current`)**: the five-step workflow.

1. Load: `bg.load_timeseries` reads CSV/Excel/Parquet into a time-indexed
   DataFrame (statsmodels conventions: `endog`, `exog`, `dates`, `freq`,
   `missing`).
2. Specify: `bg.BEGE(data, endog=..., exog=..., lags=..., exog_lags=...,
   volatility=...)` with precanned means (zero, constant, AR/ARX, supplied
   forecast) and five volatility processes; `print(model)` shows the
   equations.
3. Estimate: `fit()` screens random feasible starting values, runs several
   local searches and records the seed; partial or full `start_params`;
   SLSQP, L-BFGS-B, trust-constr, TNC, Powell, Nelder-Mead, DE.
4. Report: `summary()` prints the equations, estimates with robust standard
   errors, log likelihood, AIC/BIC/HQIC, convergence and quantiles of the
   conditional variance, skewness, kurtosis, p and n.
5. Analyze: `plot_volatility`, `plot_moments`, `plot_shapes`, `plot_fit`,
   `plot`.
6. Customization: subclass `ShapeProcess` or `BEGE`.

**Website (`docs/`)**:

- Getting started: an overview page plus guide pages 1–5 and Advanced,
  built from one executed notebook (`scripts/build_guide.py`).
- The inflation example uses the precanned calls
  (`scripts/build_inflation_notebook.py`).
- Every code block folds into a click-to-open bar
  (`docs/_static/code-fold.js`).
- "Volatility dynamics" (`docs/models.md`) writes out each model's equations,
  parameters, restrictions and starting state.
- The five authors, in alphabetical order, are listed on the opening page,
  the "Authors and citation" page, `docs/conf.py`, `code/pyproject.toml`
  and both READMEs.
- Checked in Chromium and WebKit, desktop and phone width: menu links,
  in-page links and code bars work. On a phone the menu opens inside the
  current section; its back arrow leads to the other sections.

Checks: `python -m pytest tests` (86 pass) and `python scripts/docs.py build`
(HTML and doctests, warnings treated as errors) pass.

## Done on `UserManuel`: simulation studies and Examples restructure

Ready to merge into `main` (merging deploys the website).

**Examples section** (`docs/index.md` toctree "Numerical examples"):

1. **Synthetic data** (`docs/examples/synthetic/index.md`) with two executed
   pages built by `scripts/build_synthetic_notebooks.py`:
   - `iid.md` (iid BEGE): evaluate the density (absorbs the former
     "Evaluating the density" page), simulate with `bg.bege_rvs`, fit
     `bg.BEGE(y, mean="zero", volatility="constant")`, compare with the truth,
     then the recovery study.
   - `gjr-garch.md` (Full BEGE-GJR): simulate one 10,000-observation path,
     fit it, compare estimates and filtered paths with the truth, then the
     recovery study.
2. **Inflation dynamics** (`docs/examples/inflation.md`): retitled, data
   download at the top of section 1, lag columns hidden, and the CSV download
   now includes the two presample quarters so that `bg.load_timeseries`
   reproduces the page's data. The estimates are those of the committed
   (Mac) run; see the numerical point on platforms below.
3. **Stock return dynamics** (`docs/examples/stocks.md`): placeholder.

Removed: `docs/density.md`, `docs/examples/{density,synthetic,dynamic-recovery,index}.md`,
`scripts/build_density_notebooks.py`, `scripts/render_density.py`, the two
notebooks and static assets they produced, and `examples/results/density`.
`examples/density_recovery.py` and `examples/synthetic_recovery.py` (with
their results) remain as command-line examples but no page uses them.

## Done on `UserManuel`: Learn BEGE for economists

- Notation follows the coauthors' convention: $y_t=\mu_{t-1}+u_t$, with the
  shapes $p_{t-1}, n_{t-1}$ of $u_t$ dated when they are known (as in BEE
  2015). Package output still dates shapes by the observation they govern;
  `docs/models.md#dates-in-the-package-output` explains the mapping. Still open:
  $G$ or $\Gamma$ for the gamma variables (the site uses $G$ for the
  variables and $\Gamma(k,1)$ for the distribution).
- Opening page (`docs/index.md`): intro, four entry cards, author cards
  linked to the authors' pages (Justin Hanzhao Yu has no link yet; Haoyang
  Sun links to GitHub until a personal page is chosen), citation, and the
  Bee Gees disclaimer with the photo the user supplied
  (`docs/_static/bee-gees.jpg`, from `BeeGees.png`). Its copyright holder is
  unknown: confirm the right to publish it before merging into `main`.
- The BEGE density (`docs/density.md`): notation in paragraphs, cumulants,
  density with the Tricomi branches (checked against `bege_pdf` to 6e-8) and
  the explorer. The explorer (`scripts/density_explorer.py`,
  `docs/_static/density-explorer.js`) is the only picture of the density on
  the site, by request: no static density figures anywhere, including the
  iid example (tables instead). It offers σ = 0, so each building block can
  be shown alone (SciPy gamma densities, since the package requires positive
  scales), plus the four cases of the BEGE lecture slides (parameter values
  fitted to the slide curves: same variance, different shapes), and compares
  with a normal density of the same variance. Slide decks are git-ignored
  (`*.pptx`).
- `docs/estimation/specifications.md` merged into `docs/models.md`; the
  inflation reference section is now included at the end of
  `docs/examples/inflation.md` (`scripts/render_inflation.py`).
- Examples gallery `docs/examples/index.md`, thumbnails from
  `scripts/build_gallery.py` (also run by `render_examples.py`).
- Booktabs table CSS in `docs/_static/bege.css`; the synthetic notebooks use
  a `table()` helper (Styler) and the package's plot style. The inflation
  notebook formats its tables with `DataFrame.style` (no helper, to keep the
  tutorial short).
- Inflation notebook outputs are still the Mac run. Re-executing it on the
  Linux server (2026-12-23, same seed) reached different optima: Full BEGE
  −172.91 instead of −171.62, EGARCH and some standard errors also differ.
  So only the display cells (data tables, data figure, comparison, paths
  tail, archived comparison) were refreshed, the fit-dependent ones from the
  saved Mac results in `examples/results/inflation`. Rerun the notebook on
  the Mac before changing estimation cells.
- `scripts/build_reference_models.py`: right-aligned numbers, true minus
  signs, $\mathrm{SPF}$, and the reference path figure in the package palette
  and style. Running it rewrites the archived reference CSVs with last-digit
  float noise; restore `examples/results/inflation_reference` and the copies
  in `docs/_static/reference` (zip, manifest, quantiles) with git afterwards.
- Andrey Ermolov's affiliation is now Fordham University.

## Done on `UserManuel`: general defaults and the user manual

- **Bounds are the parameter space.** `ShapeProcess.bounds` and
  `MeanModel.bounds` keep only the model's restrictions (positive scales,
  nonnegative intercepts and loadings, persistence in [0, 1], the AR range);
  every other limit is infinite. Removed: the research code's scale cap of 2
  (widened to 10 s.d.), the cap of 10 on shape intercepts and levels, 2 on
  loadings and EGARCH α, ±5 on ω, ±2 on γ, and the data-scaled boxes for
  intercepts and regressor coefficients. No published inflation estimate was
  at one of those caps.
- **Random starts only.** `fit` no longer adds the deterministic "least
  squares" start, whose shape values came from the Inflation_Dynamics
  defaults. `starting_values()` is now the center of the random-start region
  and only completes partial `start_params`. Differential evolution gets a
  finite box from the random draws. Extra parameters with infinite bounds
  start at their declared value.
- **Greek labels.** Summaries print the symbols of the specification
  (`parameter_symbols`), dated regressors, good/bad descriptions and
  moment rows Vₜ, √Vₜ, Sₜ, Kₜ, pₜ, nₜ. `print(model)` lists `ρ₁ (rho_1)` etc.
  `ShapeProcess.descriptions` lets a custom process describe its parameters.
- **User manual on inflation again (2026-12-23).** The manual briefly used a
  simulated monthly data set; at the user's request it is back on quarterly
  CPI inflation with the SPF forecast (`endog="Inflation", exog="SPF",
  lags=1, start="1969Q2"`), keeping the idea-focused structure, the general
  estimator and the Greek output. With seed 20261222 one of five searches
  reaches the Full maximum −171.62 and four stop at −172.91; seeds 1 and 2
  reach −171.62, seed 3 does not. The estimation page compares the two
  maxima (same downside shape and variance path, different upside-shape
  dynamics). `scripts/build_example_data.py` still writes
  `simulated_monthly.csv`/`.json` (Full BEGE-GJR, ARX(1) mean, T = 1,200,
  seed 7 of ten draws); the data stay bundled with
  `load_simulated_monthly()`/`simulated_parameters()` and a test, but no page
  uses them.
- **Inflation page restyled, not re-estimated.** The five summary cells were
  rebuilt from the archived Mac results (estimates and standard errors from
  `examples/results/inflation/*_parameters.csv`, statistics and notes copied
  from the archived summaries, moments from `fix` at the archived estimates,
  checked identical) and cell 7 (`print(model)`) was regenerated. The
  inflation notebook still reflects the previous estimator (least-squares
  start); rerun it on the Mac to bring the estimation cells up to date.
  On 2026-12-23 its ten figures were redrawn in the journal style the same
  way: each model evaluated with `fix` at `examples/results/inflation/<name>_parameters.csv`
  (paths within 3e-14 of the archived `<name>_paths.csv`), then only the
  figure cells executed (data figure and setup cell restyled in
  `scripts/build_inflation_notebook.py` too). The reference-model figure
  (`scripts/build_reference_models.py`) is also journal style. Rerunning
  `render_examples.py` re-evaluates the reference models and rewrites
  `examples/results/inflation_reference/*` and `docs/_static/reference/*`
  with differences in the 16th digit; those files were restored to the
  committed versions.

- **Journal-style figures (2026-12-23).** `graphics/tsaplots.py` was
  rewritten: serif type (Times New Roman, Times, Liberation Serif, Nimbus
  Roman, STIX, DejaVu Serif, the first installed), STIX math, lettered panel
  titles ("Panel A: Conditional variance $V_t$"), open axes without
  gridlines, outward ticks, dashed reference lines labeled "symmetric",
  "normal" and ±2, and no status header (the old "Fixed coefficients /
  Optimizer converged" subfigure is gone). `plot()`/`plot_*` take
  `shade=` (pairs of dates or a DataFrame with peak/trough) and
  `panel_labels=`. `bg.journal_rc()` (an rcParams dict) and
  `bg.journal_style()` (a context manager) style users' own figures; the
  font family is a list of concrete names, because a generic "serif" is
  resolved at draw time, after a context has exited. `bg.datasets.nber_recessions()`
  holds the 16 NBER peak/trough pairs since 1926 (checked against the NBER
  chronology, 2020-02 to 2020-04 the last). The guide and the synthetic
  pages use `plt.rcParams.update(bg.journal_rc())` for their own figures.

## Simulation studies (`examples/recovery_study.py`)

| Design | Model | Sizes T | Replications | Truth |
|---|---|---|---|---|
| `iid` | zero mean, Constant BEGE | 250, 500, 1,000, 2,000, 5,000, 10,000, 20,000, 50,000, 100,000 | 100 | p=2, n=1.5, σp=0.5, σn=0.75 |
| `gjr` | constant mean, Full BEGE-GJR | 500, 1,000, …, 32,000 | 100 | see `DESIGNS` in the script |

Results are in `examples/results/recovery_iid/` and `recovery_gjr/`
(`run.json`, `estimates.csv`, `runs.csv` with an `n_starts` column,
`summary.csv`, `parts/`). The GJR `path_0.csv` (8.9 MB, the simulated path
of replication 0) is not committed and no page uses it; it is deterministic:
`bg.BEGE(np.zeros(4), volatility="full").simulate(truth, nobs=32000, burn=1000, seed=20261222).paths`.

**How they were run (2026-12-22).** On the Columbia Business School
ResearchGrid. The interactive node caps each user at one core, so each
design ran as a 10-task SGE array on `debian.q` (one replication per task,
the "split across machines" procedure: `--first r --replications 1` into
separate folders, then the parts merged and combined). Batch jobs need
`OMP_NUM_THREADS=1` (and the OpenBLAS/MKL equivalents) exported, or NumPy
fails to start. Per replication about 30 minutes on an AMD EPYC 9354 core;
5.2 core-hours (iid) and 5.3 core-hours (GJR); 37 and 35 minutes wall time.

**Rerun with the general defaults (2026-12-23).** Both studies were rerun
after the bounds became the parameter space and the least-squares start was
removed (`recovery_v2.sh`, same seeds and settings, output merged into
`examples/results/recovery_*`): 4.1 core-hours (iid) and 4.5 (GJR), 31
minutes wall time for both arrays together. GJR: every fit reached the same
maximum as before (log likelihoods within 2e-8, estimates within 1e-4);
replication 6 at T = 2,000 now falls inside the branch-point guard, so 46
instead of 47 fits have standard errors. iid: identical for T ≥ 1,000. At
T = 250 the two fits that had stopped at the old cap of 10 now reach higher
interior maxima (replication 3: p̄ ≈ 98, σp ≈ 0.08; replication 8:
n̄ ≈ 32, p̄ ≈ 0.003, σp ≈ 39) and report standard errors; the T = 250 RMSE
of p̄ rose from 3.7 to 30.5.

**100 replications (2026-12-23).** At the user's request both studies were
extended to 100 replications (iid also to nine sizes) for figures with
quantile bands and more paths. `recovery_v3.sh`: 100-task SGE arrays on
`debian.q` (AMD EPYC 7532), output in a `v3/<design>/rep_r` folder per
replication outside the repository. Replications 0–9 were seeded with the
v2 parts, so only the new (replication, T) pairs ran: 850 iid fits (119.5
core-hours) and 630 GJR fits (81.0 core-hours); all 900 + 700 fits
together represent 123.6 and 85.5 core-hours. Wall time 1 h 35 min (iid,
15:56–17:31) and 1 h 07 min (GJR, 16:04–17:11). Mean minutes per fit at
the largest sizes: 38.7 (iid, T = 100,000) and 24.5 (GJR, T = 32,000).
Seeds as before (simulation seed + replication; fit seed
seed + 1000·(r+1) + T), so replications 0–9 are unchanged.

**Findings (100 replications).**
- All 1,600 fits converged and every fit ended above the log likelihood at
  the truth, so no replication needed `--n-starts 10`.
- iid: at T = 250 three fits estimate a shape in the dozens (replications
  3, 8, 25) and one at T = 500 (replication 92, p̄ ≈ 25); median p̄ 1.79,
  mean 4.24 at T = 250. RMSE slopes −0.45 to −0.52 for T ≥ 5,000. Pooled
  coverage 0.80, 0.80, 0.89, 0.90, 0.91, 0.92, 0.91, 0.94, 0.94; se/RMSE
  0.92–1.01 at T ≥ 50,000. The ten-replication worry (coverage 0.79 at
  T = 100,000) was noise. Standard errors withheld for 8, 2, 1, 3, 5, 9, 19,
  46 and 59 fits, almost all by the branch-point guard.
- GJR: median within 0.01 of the truth for every parameter from T = 8,000;
  bias of p₀ 0.17 → 0.015 and of ρp −0.12 → −0.007. RMSE slopes −0.46 to
  −0.68 for T ≥ 4,000. Pooled coverage 0.86, 0.84, 0.87, 0.91, 0.92, 0.93,
  0.94; se/RMSE 0.95–1.08 at T = 32,000, up to 1.73 (p₀, ρp) at T = 8,000.
  Standard errors withheld for 80, 46, 15, 7, 6, 10 and 34 fits: boundary
  estimates at small T (67 at T = 500), the branch-point guard at large T.
- The figures show every replication path in gray with 25–75% and 5–95%
  bands and the median; the RMSE figure has a 90% bootstrap band over
  replications (2,000 draws).

To rerun a study: `python examples/recovery_study.py <design> --jobs 10`
(resumes; to redo a replication delete its two files in `parts/`).

## Regenerating the pages

| Page | Command |
|---|---|
| Simulated monthly data (bundled, not used by the site) | `python scripts/build_example_data.py` (deterministic) |
| Guide (Getting started 1–5, Advanced) | `python scripts/build_guide.py` (`--render` to re-render only) |
| Synthetic data (iid BEGE, Full BEGE-GJR) | `python scripts/build_synthetic_notebooks.py` (`--which iid`/`gjr`, `--render`) |
| Inflation dynamics | `python scripts/build_inflation_notebook.py && python scripts/render_examples.py` (see the platform note below) |
| All example pages from saved notebooks | `python scripts/render_examples.py` |
| Density explorer data (density page) | `python scripts/density_explorer.py` |
| Examples gallery thumbnails | `python scripts/build_gallery.py` |
| Site | `python scripts/docs.py build` then `python scripts/docs.py serve` |

Build the notebooks on the ResearchGrid login node, not on the SGE compute
nodes: the compute nodes lack fonts the figures use (no Arial), so matplotlib
falls back to another font and prints `findfont` warnings into the plot
cells. On the login node the guide takes about 8.5 minutes (505 s on
2026-12-23).

## Known numerical points

- **Seeds can depend on the machine.** The Full inflation fit is
  multimodal (maxima −171.62 and −172.91). On the login node seeds 1 and 2
  reach −171.62 and seed 3 stops at −172.91, as the guide shows. One SGE
  probe of the same call ended at −172.86 with seed 2 (another SGE probe
  matched the login node). Rounding differences between machines probably
  change which basin a search ends in, so the guide's prose holds for the
  login node, where it was executed.
- **Platforms can disagree.** Re-executing the inflation notebook on the
  ResearchGrid server (Linux, Python 3.12, NumPy 2.5) gave the same Constant,
  BadGood and InflationDeflation estimates, but the five-start Full BEGE
  search ended at a lower maximum (−172.91 instead of −171.62) and EGARCH
  slightly higher. The page's prose describes the committed Mac run, so
  that run was kept; regenerate the inflation notebook only on a machine
  that reproduces it, or with more starts and updated prose.
- **Standard errors near the branch point.** `inference` refuses when an
  observation lies within 1e-5 conditional volatilities of x = 0. The chance
  grows with T (4 of 10 iid fits at T = 100,000, 5 of 10 GJR fits at
  T = 32,000). Just outside the guard the finite differences straddle the
  branch point: GJR replication 3 at T = 32,000 (closest gap 2.35e-5) reports
  standard errors for p0 and ρp about ten times too small, and they change
  with the step (s.e.(ρp) 0.0023, 0.0036, 0.0062 at steps 1e-5, 3e-5, 1e-4).
  Analytic scores (`bege_logpdf_with_partials` through the recursions) or a
  wider guard would fix this.
- **Seeds can disagree.** A BEGE likelihood often has several local maxima,
  and different seeds can end at different ones. For final estimates, raise
  `n_starts` or compare seeds.
- **The archived BEGE-EGARCH inflation estimate sits at a density spike.** In
  1986Q4 the shapes sum to less than 1 and the innovation lies at the spike.
  Routine searches do not end there.
- **A shape process in |u| gave implausible standard errors.** A custom
  process with loadings on |uₜ₋₁|/σ instead of u²ₜ₋₁/(2σ²), tried for the
  Advanced page on the earlier 600-month data, converged with standard
  errors that were far too small (s.e.(c) about 0.0005, against 0.09 in
  every GJR fit). The cause was not found; the kink at u = 0 is not enough
  of an explanation, since BEGE-EGARCH also uses |z| and behaves. The page
  uses a common-persistence process instead. Worth a look before anyone
  recommends |u| loadings.
- **Very large shapes.** Nearly normal data push both shapes toward infinity.
  Once the shapes reach the thousands, the density engine returns non-finite
  values, and `fit` rejects those points.

## Not in the public repository

`paper/` (the manuscript, the response PDF and correspondence), the
root-level drafts and the referee report, and `scripts/build_responses.py`
are listed in `.gitignore`. They stay in the local working copy only.

## Open decisions

- **License:** none has been chosen. The repository is public, but without a
  license the code is all rights reserved.
- **Names:** the package name (`bege-current`), the import name
  (`bege_current`) and the version (1.0.0) are still provisional.
