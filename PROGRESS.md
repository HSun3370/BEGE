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
- **User manual on generic data.** `scripts/build_example_data.py` writes
  `code/src/bege_current/datasets/simulated_monthly.csv` (1,200 months, 1926-01 to 2025-12, y and
  a Gaussian AR(1) predictor x, Full BEGE-GJR with ARX(1) mean) and
  `simulated_monthly.json` (truth, seed, a note on how the seed was chosen).
  The calm-period shapes are 1.5 and 0.6 so that p + n stays above one: an
  earlier design with smaller intercepts let the optimizer put a density
  spike on an observation. A second design at T = 600 (bad shape more
  persistent) had a nearly symmetric global maximum unlike the truth, and a
  5-start fit stopped below it, so the LR tests in the guide pointed the
  wrong way. The bundled design has asymmetric loadings (φp⁺ .30, φp⁻ .15,
  φn⁺ .15, φn⁻ .40) and T = 1,200. Seed 7 was chosen among ten draws
  (a screen of seeds 1–10 with n_starts = 10 each, run outside the repository):
  the Full fit is interior with standard errors in seeds 3, 5, 7 and 8 and
  withheld in the other six; seed 7 has the smallest largest t-error
  (1.84). The JSON and the data page disclose the selection. `scripts/build_guide.py` was rewritten around the
  econometric choices, with few code cells.
- **Inflation page restyled, not re-estimated.** The five summary cells were
  rebuilt from the archived Mac results (estimates and standard errors from
  `examples/results/inflation/*_parameters.csv`, statistics and notes copied
  from the archived summaries, moments from `fix` at the archived estimates,
  checked identical) and cell 7 (`print(model)`) was regenerated. The
  inflation notebook still reflects the previous estimator (least-squares
  start); rerun it on the Mac to bring the estimation cells up to date.

## Simulation studies (`examples/recovery_study.py`)

| Design | Model | Sizes T | Replications | Truth |
|---|---|---|---|---|
| `iid` | zero mean, Constant BEGE | 250, 1,000, 5,000, 20,000, 100,000 | 10 | p=2, n=1.5, σp=0.5, σn=0.75 |
| `gjr` | constant mean, Full BEGE-GJR | 500, 1,000, …, 32,000 | 10 | see `DESIGNS` in the script |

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

**Findings.**
- All 120 fits converged and every fit ended above the log likelihood at the
  truth, so no replication needed `--n-starts 10`.
- Bias and RMSE shrink with T for every parameter. iid: RMSE slopes on log T
  between −0.45 and −0.58 for T ≥ 5,000. GJR: slopes between −0.41 and
  −0.73 over all T.
- GJR coverage approaches 0.95: pooled 0.93–0.98 for T ≥ 4,000 (several
  standard errors exceed the RMSE, i.e. conservative).
- iid coverage does not clearly approach 0.95: pooled 0.92, 0.91, 0.79 at
  T = 5,000, 20,000, 100,000. At T = 100,000 only 6 of 10 fits have standard
  errors, and for p and σp the mean standard error is about 0.8 × RMSE.
  Ten replications cannot separate this from noise; more replications would.
- Standard errors are missing for 7 of 50 iid fits and 24 of 70 GJR fits:
  estimates on the boundary of the parameter space at small T, and the
  branch-point guard at large T (see below).

To rerun a study: `python examples/recovery_study.py <design> --jobs 10`
(resumes; to redo a replication delete its two files in `parts/`).

## Regenerating the pages

| Page | Command |
|---|---|
| Example data for the guide | `python scripts/build_example_data.py` (deterministic; rerun the guide after it) |
| Guide (Getting started 1–5, Advanced) | `python scripts/build_guide.py` (`--render` to re-render only) |
| Synthetic data (iid BEGE, Full BEGE-GJR) | `python scripts/build_synthetic_notebooks.py` (`--which iid`/`gjr`, `--render`) |
| Inflation dynamics | `python scripts/build_inflation_notebook.py && python scripts/render_examples.py` (see the platform note below) |
| All example pages from saved notebooks | `python scripts/render_examples.py` |
| Density explorer data (density page) | `python scripts/density_explorer.py` |
| Examples gallery thumbnails | `python scripts/build_gallery.py` |
| Site | `python scripts/docs.py build` then `python scripts/docs.py serve` |

Build the notebooks on the ResearchGrid login node, not on the SGE compute
nodes: the compute nodes have no Arial, so matplotlib falls back to another
font and prints `findfont` warnings into the plot cells. The guide takes
about 7 minutes on the login node.

## Known numerical points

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
