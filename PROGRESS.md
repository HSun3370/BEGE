# Progress and next steps

Status as of 2026-12-22. Repository: <https://github.com/HSun3370/BEGE>.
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
- "Other BEGE volatility models" writes out each model's equations,
  parameters, restrictions and starting state.
- The five authors, in alphabetical order, are listed on the home page,
  the "Authors and citation" page, `docs/conf.py`, `code/pyproject.toml`
  and both READMEs.
- Checked in Chromium and WebKit, desktop and phone width: menu links,
  in-page links and code bars work. On a phone the menu opens inside the
  current section; its back arrow leads to the other sections.

Checks: `python -m pytest tests` (86 pass) and `python scripts/docs.py build`
(HTML and doctests, warnings treated as errors) pass.

## In progress: Examples restructure

Requested layout of the Examples section:

1. **Synthetic data**: simulate from known parameters, estimate, and compare
   with the truth.
   - iid BEGE (also absorbs the "Evaluating the density" page, `docs/density.md`).
   - Full BEGE-GJR GARCH: long simulated paths, showing the estimates
     converging to the true values as T grows.
2. **Inflation dynamics**: data download, load, fit, report and conditional
   paths. This is the current `docs/examples/inflation.md`; it needs a
   retitle, a data download near the top and the lag columns hidden.
3. **Stock return dynamics**: a blank placeholder for the coauthor.

Section 1 needs the two simulation studies below. They are too slow for a
laptop, so they are set up to run on a server.

## Run the simulation studies on a server

```bash
git clone https://github.com/HSun3370/BEGE.git
cd BEGE
git switch UserManuel
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e "./code[plots,performance]"
python -m pytest tests -q                     # about 15 seconds
```

Run both studies in the background (or inside `tmux`/`screen`):

```bash
nohup python examples/recovery_study.py gjr --jobs 10 > gjr.log 2>&1 &
nohup python examples/recovery_study.py iid --jobs 10 > iid.log 2>&1 &
tail -f gjr.log
```

| Design | Model | Sizes T | Replications | Truth |
|---|---|---|---|---|
| `iid` | zero mean, Constant BEGE | 250, 1,000, 5,000, 20,000, 100,000 | 10 | p=2, n=1.5, σp=0.5, σn=0.75 |
| `gjr` | constant mean, Full BEGE-GJR | 500, 1,000, …, 32,000 | 10 | see `DESIGNS` in the script |

Each replication simulates one long sample and estimates on its first T
observations for every T, with the default `fit` (five local searches from
screened random starts, robust standard errors). Each replication runs in its
own process on one core.

**Expected time.** A Full GJR fit costs about 0.01 s per observation on one
core: 10 s at T=1,000, 42 s at T=4,000 and about 5–6 minutes at T=32,000. One
replication covers 63,500 observations in total, about 15–25 minutes. With at
least 10 cores all replications run at once, so the GJR study takes roughly
20–30 minutes. The iid study is much cheaper per observation; it was not
timed at N=100,000.

**Resume and split.**
- Every fit is saved as soon as it finishes, in
  `examples/results/recovery_<design>/parts/`. Rerunning the same command
  skips saved fits.
- To split across machines, run `--first 0 --replications 5` on one machine
  and `--first 5 --replications 5` on another.
- Then copy all `parts/` files into one folder and run
  `python examples/recovery_study.py gjr --combine`.
- To redo one replication, delete its two files in `parts/`.

**Outputs** (small CSV files) in `examples/results/recovery_gjr/` and
`examples/results/recovery_iid/`:

| File | Contents |
|---|---|
| `run.json` | design, truth, sizes, seeds |
| `estimates.csv` | every estimate, its standard error, error and 95% coverage flag |
| `runs.csv` | log likelihood at the estimate and at the truth, convergence, seconds |
| `summary.csv` | mean, median, bias, RMSE, mean standard error and 95% coverage by parameter and T |
| `path_0.csv` | (GJR) the simulated observations and true shapes of replication 0 |

Check `runs.csv`: if `loglik` is below `loglik_at_truth`, that search missed
the maximum. Rerun the affected replication with more starts, for example
`--n-starts 10`.

Commit the results so the website can use them:

```bash
git add examples/results/recovery_gjr examples/results/recovery_iid
git commit -m "Add simulation recovery results"
git push origin UserManuel
```

## After the studies: remaining website work

1. Write `scripts/build_synthetic_notebooks.py` to build two executed
   notebooks from the saved results, as `scripts/build_guide.py` does for the
   guide.
   - **iid BEGE**: evaluate the density (the content of `docs/density.md`),
     simulate with `bg.bege_rvs`, fit with
     `bg.BEGE(y, mean="zero", volatility="constant").fit(seed=...)`, compare
     with the truth, then the recovery plots.
   - **Full GJR**: simulate one path with `model.simulate(truth, ...)`, plot
     it, fit it and compare with the truth, then the recovery plots.
   - Recovery plots for both: estimates against T with the truth line, RMSE
     against T with a T^(-1/2) reference, and a coverage table.
2. Restructure `docs/examples/`:
   - New pages: `synthetic/index.md` (1. Synthetic data) with children
     `synthetic/iid.md` and `synthetic/gjr-garch.md`, rendered with
     `notebook_site.render_notebook(..., prefix="../../")`.
   - Rename `inflation.md` to 2. Inflation dynamics and `stocks.md` to
     3. Stock return dynamics (placeholder).
   - In `docs/index.md`, change the "Numerical examples" toctree to these
     three entries.
   - Delete `docs/density.md`, `docs/examples/density.md`,
     `docs/examples/synthetic.md`, `docs/examples/dynamic-recovery.md` and
     `docs/examples/index.md`, then fix the links to them (grep for
     `density.md`, `synthetic.md`, `dynamic-recovery`).
   - Update `scripts/render_examples.py` for the new pages and download
     bundles.
3. Rebuild with `python scripts/docs.py build` (it must pass with no
   warnings), push `UserManuel`, then merge it into `main`; Pages deploys
   automatically from `main`.

## Regenerating the existing pages

| Page | Command |
|---|---|
| Guide (Getting started 1–5, Advanced) | `python scripts/build_guide.py` (`--render` to re-render only) |
| Inflation example | `python scripts/build_inflation_notebook.py && python scripts/render_examples.py` |
| Density notebook | `python scripts/build_density_notebooks.py --which density` |
| Site | `python scripts/docs.py build` then `python scripts/docs.py serve` |

## Known numerical points

- **Seeds can disagree.** A BEGE likelihood often has several local maxima,
  and different seeds can end at different ones. For final estimates, raise
  `n_starts` or compare seeds.
- **The archived BEGE-EGARCH inflation estimate sits at a density spike.** In
  1986Q4 the shapes sum to less than 1 and the innovation lies at the spike.
  Routine searches do not end there.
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
