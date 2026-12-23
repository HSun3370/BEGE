"""Build, execute and render the Synthetic data examples.

Two executed notebooks, one page each:

* ``synthetic_iid.ipynb`` → ``docs/examples/synthetic/iid.md``: evaluate the
  BEGE density, simulate an iid sample, estimate it and compare with the
  truth, then the saved recovery study.
* ``synthetic_gjr.ipynb`` → ``docs/examples/synthetic/gjr-garch.md``: simulate
  one long Full BEGE-GJR path, estimate it and compare with the truth, then
  the saved recovery study.

The recovery sections read the results of ``examples/recovery_study.py``,
saved in ``examples/results/recovery_iid`` and ``examples/results/recovery_gjr``.

    python scripts/build_synthetic_notebooks.py              # execute and render both
    python scripts/build_synthetic_notebooks.py --which gjr  # execute one, render both
    python scripts/build_synthetic_notebooks.py --render     # render the saved notebooks

Requires nbformat, nbclient and ipykernel, plus the package and Matplotlib.
"""

import argparse
import shutil
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import nbformat as nbf
from nbclient import NotebookClient
from notebook_site import render_notebook

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "examples/notebooks"
RESULTS = ROOT / "examples/results"
PAGES = ROOT / "docs/examples/synthetic"
ASSETS = ROOT / "docs/_static/examples"
SEED = 20261222
# The saved study files the notebooks read; parts/ and path_0.csv stay in the repository.
STUDY_FILES = ("run.json", "estimates.csv", "runs.csv", "summary.csv")

# name: (notebook, page, slug, results folder, back link, next link)
EXAMPLES = {
    "iid": (
        "synthetic_iid",
        "iid.md",
        "synthetic-iid",
        "recovery_iid",
        ("index.html", "1. Synthetic data"),
        ("gjr-garch.html", "Full BEGE-GJR"),
    ),
    "gjr": (
        "synthetic_gjr",
        "gjr-garch.md",
        "synthetic-gjr",
        "recovery_gjr",
        ("iid.html", "iid BEGE"),
        ("../inflation.html", "2. Inflation dynamics"),
    ),
}

STYLE = """
BLUE, ORANGE, GRAY, MUTED, GRID = "#257de0", "#f47230", "#8f8f8f", "#666666", "#e7e7e7"
DASHED = (0, (6, 4))
plt.rcParams["figure.dpi"] = 110


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID)
"""


def recovery_cells(md, code, design, ncols, sizes_text, findings):
    """Cells shared by both pages: load the saved study and plot recovery."""
    md(f"""
## Recovery as T grows

One sample says little about how close the estimates get on average. The
saved simulation study repeats the estimation on **ten replications**. Each
replication draws one long sample with its own seed and estimates the model
on its first T observations for every T in {sizes_text}, so within a
replication the samples are nested. Every fit is the default `fit` shown
above, with five local searches from screened random starts and robust
standard errors. The true values are never used as starting values.

The study is `examples/recovery_study.py`; this command reruns it, one
replication per core, and resumes if interrupted:

```bash
python examples/recovery_study.py {design} --jobs 10
```

The cell below reads the saved results, which are included in the download
bundle at the end of the page.
""")
    code(f"""
folder = Path("recovery_{design}")
if not folder.exists():  # running from examples/notebooks in the repository
    folder = Path("../results/recovery_{design}")
settings = json.loads((folder / "run.json").read_text())
estimates = pd.read_csv(folder / "estimates.csv")
runs = pd.read_csv(folder / "runs.csv")
summary = pd.read_csv(folder / "summary.csv")
names = list(settings["truth"])
sizes = sorted(summary.nobs.unique().tolist())
print(f"{{len(runs.replication.unique())}} replications, T = {{sizes}}, base seed {{settings['seed']}}")
""")
    md("""
### Did every search find the maximum?

The maximized log likelihood can never be below the log likelihood at the
true parameters, which are one feasible point. A fit that ends below it
stopped at a lower local maximum, so the study records both and would rerun
such a replication with ten local searches (`--n-starts 10`). Here every
fit ended above the truth, so none was rerun; the `starts` column shows the
number of local searches used.

The `standard_errors` column counts fits with robust standard errors. The
package declines to compute them when an estimate sits on a bound of the
search region, which is common in small samples, or when an observation
lies within $10^{-5}$ conditional volatilities of the density's branch
point $x=0$, where finite differences are unreliable. The chance of the
latter grows with T.
""")
    code("""
check = runs.assign(at_least_truth=runs.loglik >= runs.loglik_at_truth)
check.groupby("nobs").agg(
    replications=("replication", "size"),
    converged=("converged", "sum"),
    standard_errors=("standard_errors", "sum"),
    at_least_truth=("at_least_truth", "sum"),
    starts=("n_starts", lambda s: " or ".join(str(v) for v in sorted(set(s)))),
    mean_seconds=("seconds", "mean"),
).rename_axis("T").round(1)
""")
    md("""
### Estimates against T

Thin gray lines follow each replication as its sample grows, the blue line
is the median across replications, and the dashed line is the true value.
The horizontal axis is logarithmic.
""")
    code(f"""
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator


def size_axis(ax):
    \"\"\"Logarithmic T axis with a tick at every sample size.\"\"\"
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{{t // 1000}}k" if t >= 1000 else str(t) for t in sizes])
    ax.xaxis.set_minor_locator(NullLocator())


nrows = -(-len(names) // {ncols})
fig, axes = plt.subplots(nrows, {ncols}, figsize=(9.5, 2.3 * nrows + 0.4),
                         layout="constrained", sharex=True)
for ax, name in zip(axes.ravel(), names):
    block = estimates[estimates.parameter == name]
    for _, path in block.groupby("replication"):
        ax.plot(path.nobs, path.estimate, color=GRAY, lw=0.8, alpha=0.6)
    median = block.groupby("nobs").estimate.median()
    ax.plot(median.index, median, color=BLUE, lw=1.6, marker="o", ms=3.5, label="Median estimate")
    ax.axhline(settings["truth"][name], color=MUTED, lw=1.1, ls=DASHED, label="True value")
    ax.set(title=name)
    size_axis(ax)
    tidy(ax)
for ax in axes[-1]:
    ax.set_xlabel("Observations T")
for ax in axes.ravel()[len(names):]:
    ax.axis("off")
handles, labels = axes.ravel()[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
plt.show()
""")
    md("""
### Bias and RMSE

Bias is the mean error across the ten replications and RMSE the root mean
squared error. If the estimator is consistent at the usual rate, RMSE falls
roughly like $T^{-1/2}$: by half each time T quadruples. The dashed
reference lines have that slope and pass through the RMSE at the largest T.
""")
    code("""
summary.pivot(index="parameter", columns="nobs", values="bias").loc[names].rename_axis(
    columns="T").round(4)
""")
    code(f"""
fig, axes = plt.subplots(nrows, {ncols}, figsize=(9.5, 2.3 * nrows + 0.4),
                         layout="constrained", sharex=True)
for ax, name in zip(axes.ravel(), names):
    block = summary[summary.parameter == name].sort_values("nobs")
    reference = block.rmse.iloc[-1] * np.sqrt(block.nobs.iloc[-1] / block.nobs)
    ax.plot(block.nobs, block.rmse, color=BLUE, lw=1.6, marker="o", ms=3.5, label="RMSE")
    ax.plot(block.nobs, reference, color=MUTED, lw=1.1, ls=DASHED, label="Slope −1/2")
    ax.set(yscale="log", title=name)
    size_axis(ax)
    ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{{v:g}}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    tidy(ax)
for ax in axes[-1]:
    ax.set_xlabel("Observations T")
for ax in axes.ravel()[len(names):]:
    ax.axis("off")
handles, labels = axes.ravel()[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
plt.show()
""")
    md("""
The table gives the RMSE at each T and the slope of log RMSE on log T,
fitted over all sample sizes and over the larger half of them; $-0.5$ is
the $T^{-1/2}$ rate.
""")
    code("""
rmse = summary.pivot(index="parameter", columns="nobs", values="rmse").loc[names]


def slope(ts):
    return pd.Series({name: np.polyfit(np.log(ts), np.log(rmse.loc[name, ts]), 1)[0]
                      for name in names})


upper = sizes[len(sizes) // 2:]
rmse["slope, all T"] = slope(sizes)
rmse[f"slope, T ≥ {upper[0]:,}"] = slope(upper)
rmse.rename_axis(columns="T").round(4)
""")
    md("""
### Coverage of the 95% intervals

Each fit reports robust standard errors. The interval estimate ± 1.96
standard errors should contain the true value in about 95% of replications.
Each entry is the share of intervals that do, among the fits that report
standard errors. With at most ten intervals per entry, its sampling error is
about ±0.07 around 0.95; the last row pools all parameters.
""")
    code("""
coverage = summary.pivot(index="parameter", columns="nobs", values="coverage_95").loc[names]
coverage.loc["all parameters"] = estimates.covered.astype(float).groupby(estimates.nobs).mean()
coverage.rename_axis(columns="T").round(2)
""")
    md("""
Coverage depends on standard errors that match the actual spread of the
estimates. The ratio of the mean standard error to the RMSE should approach
one as T grows:
""")
    code("""
ratio = summary.assign(ratio=summary.mean_std_error / summary.rmse).pivot(
    index="parameter", columns="nobs", values="ratio").loc[names]
ratio.rename_axis(columns="T").round(2)
""")
    md(findings)


def iid_cells():
    cells = []

    def md(text):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text):
        cells.append(nbf.v4.new_code_cell(text.strip()))

    md(r"""
# iid BEGE

With constant shapes and a zero mean, BEGE observations are independent
draws from one BEGE density. This page evaluates that density, draws a
sample from known parameters, estimates the four parameters and compares the
estimates with the truth. A simulation study then repeats the estimation on
ten samples of up to 100,000 observations.

The true parameters are $p=2$, $n=1.5$, $\sigma_p=0.5$ and $\sigma_n=0.75$
throughout. $T$ is the number of observations, distinct from the negative
shape $n$. The constant-shape model calls $p$ and $n$ `p_bar` and `n_bar`.
""")
    code("""
%matplotlib inline
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import bege_current.api as bg
""" + STYLE + """
truth = dict(p=2.0, n=1.5, sigma_p=0.5, sigma_n=0.75)
grid = np.linspace(-6, 6, 1201)
""")
    md(r"""
## Evaluate the density

Let $G_p\sim\Gamma(p,1)$ and $G_n\sim\Gamma(n,1)$ be independent. A BEGE
innovation is

$$u=\sigma_p(G_p-p)-\sigma_n(G_n-n),$$

with mean zero and variance $p\sigma_p^2+n\sigma_n^2$; the
[density page](../../index.md) defines it in full. `bg.bege_pdf` evaluates
the density at any points, `bg.bege_logpdf` its logarithm (use it for
likelihoods), and `bg.bege_moments` the moments. None of them needs a model.
""")
    code("""
fig, ax = plt.subplots(figsize=(9.5, 3.2), layout="constrained")
ax.plot(grid, bg.bege_pdf(grid, **truth), color=BLUE, lw=1.6)
ax.axvline(0, color=MUTED, lw=1.1, ls=DASHED, label="Mean = 0")
ax.set(xlabel="Innovation u", ylabel="Density",
       title="BEGE density: p = 2, n = 1.5, σp = 0.5, σn = 0.75")
ax.legend(frameon=False)
tidy(ax)
plt.show()
""")
    code("""
moments = bg.bege_moments(**truth)
pd.Series({k: moments[k] for k in ("variance", "volatility", "skewness", "kurtosis")}).round(4)
""")
    md("""
### Change one parameter at a time

Each panel changes one parameter and holds the other three at the values
above (the middle curve). The curves are not standardized: their means stay
at zero, while dispersion, asymmetry and tail thickness change.
""")
    code("""
variations = {"p": [1.1, 2.0, 5.0], "n": [1.1, 1.5, 5.0],
              "sigma_p": [0.25, 0.5, 1.0], "sigma_n": [0.375, 0.75, 1.25]}
shades = ["#9cc3ef", BLUE, "#0d3f7a"]
fig, axes = plt.subplots(2, 2, figsize=(9.5, 5.6), layout="constrained", sharex=True)
for ax, (name, values) in zip(axes.ravel(), variations.items()):
    for value, color in zip(values, shades):
        ax.plot(grid, bg.bege_pdf(grid, **dict(truth, **{name: value})),
                color=color, lw=1.5, label=f"{name} = {value:g}")
    ax.set(title=f"Changing {name}", ylabel="Density")
    ax.legend(frameon=False)
    tidy(ax)
for ax in axes[1]:
    ax.set_xlabel("Innovation u")
plt.show()
""")
    md(r"""
## How the density is evaluated

Define $x=u+p\sigma_p-n\sigma_n$. This is the difference between the two
nonnegative gamma amounts $\sigma_pG_p$ and $\sigma_nG_n$, and its sign
determines the branch of the analytical density. With $g(v;a,s)$ the gamma
density with shape $a$ and scale $s$, the BEGE density is the convolution

$$f_u(u)=\int_{\max(0,-x)}^\infty g(v+x;p,\sigma_p)\,g(v;n,\sigma_n)\,dv .$$

For example, take $p=2$, $n=1$, $\sigma_p=0.5$, $\sigma_n=0.25$ and
$u=-0.25$, so $x=-0.25+2(0.50)-1(0.25)=0.50$. If the negative gamma amount
is $r$, the positive amount must be $r+0.50$. Multiplying their densities
and integrating gives

$$f_u(-0.25)=\int_0^\infty 16e^{-1}(r+0.50)e^{-6r}\,dr=\frac{16}{9e}.$$

The package returns the same value:
""")
    code("""
example = dict(p=2.0, n=1.0, sigma_p=0.5, sigma_n=0.25)
print(f"closed form 16/(9e) = {16 / (9 * np.e):.12f}")
print(f"bg.bege_pdf         = {bg.bege_pdf(-0.25, **example).item():.12f}")
""")
    md("""
### Arbitrary shapes

For general shapes the implementation expresses the convolution with
Tricomi's confluent hypergeometric function. It selects a small-argument
series, an expansion or a recurrence, and falls back to a rescaled positive
integral for observations none of them resolves. A `DensityRouteTracker`
counts the route accepted for each observation. The counts are diagnostics;
they do not certify the accuracy of every finite value.
""")
    code("""
tracker = bg.DensityRouteTracker()
values = bg.bege_logpdf([-0.25, 0.2], p=2.1, n=1.0, sigma_p=0.50, sigma_n=0.25,
                        route_tracker=tracker)
print("log densities:", values.round(6))
print("routes:", tracker.counts)
""")
    md("""
### First derivatives

`bg.bege_logpdf_with_partials` also returns the derivatives of the **log
density** with respect to the innovation and the four parameters. A model's
score also needs the derivatives of its mean and shape recursions.
""")
    code("""
log_density, partials = bg.bege_logpdf_with_partials([-0.25, 0.2], 2.1, 1.0, 0.50, 0.25)
pd.DataFrame(partials, columns=["u", "p", "n", "sigma_p", "sigma_n"],
             index=["u = -0.25", "u = 0.2"]).round(6)
""")
    md("""
At $x=0$ the density is infinite when $p+n\\le1$, and the derivatives at
that branch point are undefined. See [numerical behavior](../../numerics.md)
for further limits.

## Simulate a sample

`bg.bege_rvs` draws the two gamma shocks and combines them. A NumPy random
generator makes the draw reproducible; there is no burn-in for an iid model.
""")
    code("""
T = 5000
y = bg.bege_rvs(**truth, size=T, random_state=np.random.default_rng(42))
pd.DataFrame({
    "Theoretical": [0.0, moments["variance"], moments["skewness"], moments["kurtosis"]],
    "Sample": [y.mean(), y.var(ddof=1), pd.Series(y).skew(), pd.Series(y).kurt() + 3],
}, index=["Mean", "Variance", "Skewness", "Kurtosis"]).round(4)
""")
    code("""
fig, ax = plt.subplots(figsize=(9.5, 3.2), layout="constrained")
ax.hist(y, bins=80, density=True, color=GRAY, alpha=0.45, label=f"{T:,} draws")
ax.plot(grid, bg.bege_pdf(grid, **truth), color=BLUE, lw=1.6, label="True density")
ax.set(xlabel="Innovation u", ylabel="Density", xlim=(-6, 6))
ax.legend(frameon=False)
tidy(ax)
plt.show()
""")
    md("""
## Estimate and compare with the truth

`mean="zero"` fixes the known mean at zero and `volatility="constant"` keeps
both shapes constant, so the model has exactly the four density parameters.
`fit` screens random feasible starting values, runs five local searches from
the best of them, keeps the best endpoint and computes robust standard
errors.
""")
    code(f"""
model = bg.BEGE(y, mean="zero", volatility="constant")
result = model.fit(seed={SEED})
result.summary()
""")
    md("""
Compare each estimate with its true value. The error divided by its
standard error should look like a standard normal draw.
""")
    code("""
true = pd.Series([truth[k] for k in ("p", "n", "sigma_p", "sigma_n")], index=model.parameter_names)
comparison = pd.DataFrame({"True": true, "Estimate": result.params,
                           "Std. error": result.parameter_table["Std. error"]})
comparison["Error"] = comparison["Estimate"] - comparison["True"]
comparison["Error / s.e."] = comparison["Error"] / comparison["Std. error"]
print(f"log likelihood: {result.loglikelihood:.2f} at the estimate, "
      f"{model.fix(true).loglikelihood:.2f} at the truth")
comparison.round(4)
""")
    code("""
fig, ax = plt.subplots(figsize=(9.5, 3.2), layout="constrained")
ax.hist(y, bins=80, density=True, color=GRAY, alpha=0.3, label="Sample")
ax.plot(grid, bg.bege_pdf(grid, **truth), color=MUTED, lw=1.3, ls=DASHED, label="True density")
ax.plot(grid, bg.bege_pdf(grid, *result.params), color=BLUE, lw=1.6, label="Estimated density")
ax.set(xlabel="Innovation u", ylabel="Density", xlim=(-6, 6))
ax.legend(frameon=False)
tidy(ax)
plt.show()
""")
    recovery_cells(md, code, "iid", 2, "250, 1,000, 5,000, 20,000 and 100,000", r"""
## What the study shows

Every fit converged and ended above the log likelihood at the truth. Bias
and RMSE fall steadily as T grows. At T = 250 a few fits end far from the
truth, some on a bound of the search region, which inflates the
small-sample RMSE and steepens the slopes fitted over all T. From
T = 5,000 on, the RMSE of every parameter falls at close to the
$T^{-1/2}$ rate.

Coverage is less clear-cut. Pooled over the four parameters it is 0.92 at
T = 5,000 and 0.91 at T = 20,000, but 0.79 at T = 100,000. There only six of
the ten fits report standard errors, because the other four have an
observation within $10^{-5}$ conditional volatilities of the branch point,
and the standard errors of $p$ and $\sigma_p$ average about 80% of their
RMSE. With ten replications the RMSE itself is uncertain by roughly ±20%,
so the study cannot separate a small understatement of the standard errors
from sampling noise; more replications would settle it.
""")
    return cells


def gjr_cells():
    cells = []

    def md(text):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text):
        cells.append(nbf.v4.new_code_cell(text.strip()))

    md(r"""
# Full BEGE-GJR

In the Full BEGE-GJR model, both shapes respond separately to positive and
negative surprises, so the variance, skewness and kurtosis of the next
surprise all move over time. This page simulates one long path from known
parameters, estimates the model on it and compares the estimates and the
filtered paths with the truth. A simulation study then follows all eleven
estimates as the sample grows from 500 to 32,000 observations.
""")
    code("""
%matplotlib inline
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import bege_current.api as bg
""" + STYLE + """
truth = {"c": 0.10, "p0": 0.45, "n0": 0.30, "rho_p": 0.70, "rho_n": 0.60,
         "phi_p_plus": 0.10, "phi_p_minus": 0.20, "phi_n_plus": 0.20, "phi_n_minus": 0.10,
         "sigma_p": 0.45, "sigma_n": 0.30}
template = bg.BEGE(np.zeros(4), volatility="full")
print(template)
""")
    md(r"""
The mean is a constant $c$. The negative surprise loads more on $p_t$
($\phi_p^-=0.2$ against $\phi_p^+=0.1$), the positive surprise more on
$n_t$, and the positive shape is the more persistent ($\rho_p=0.7$ against
$\rho_n=0.6$). These are the study's true values; `template` only supplies
the specification, so its placeholder data are never used.

## Simulate one long path

`simulate` draws fresh gamma shocks each period and updates the shapes with
the simulated surprises. The first `burn` draws are discarded, so the path
starts from the model's stationary behavior. `simulation.data` holds the
observations and `simulation.paths` the true mean, shapes and conditional
moments.
""")
    code("""
T = 10_000
simulation = template.simulate(truth, nobs=T, burn=1000, seed=42)
y = simulation.data
simulation.paths[["observed", "p", "n", "variance", "skewness", "kurtosis"]].describe().round(3)
""")
    md("""
Evaluating the model at the true parameters with `fix` filters the shapes
from the simulated data. After the first few observations, where the filter
starts from its long-run level rather than the simulated state, it
reproduces the true paths exactly. So the fixed result can use the package's
plots:
""")
    code("""
model = bg.BEGE(y, volatility="full")
at_truth = model.fix(truth)
gap = (at_truth.paths[["p", "n"]] - simulation.paths[["p", "n"]].to_numpy()).abs()
print(f"largest gap in the shapes after observation 50: {gap.iloc[50:].to_numpy().max():.1e}")
at_truth.plot(["mean", "shapes", "volatility_fit", "skewness"], ncols=1, end=999,
              title="Simulated path at the true parameters: first 1,000 observations");
""")
    md("""
## Estimate and compare with the truth

The model is estimated exactly as on real data: screened random starts,
five local searches and robust standard errors. The true values play no
role in the search.
""")
    code(f"""
result = model.fit(seed={SEED})
result.summary()
""")
    code("""
true = pd.Series(truth)[list(model.parameter_names)]
comparison = pd.DataFrame({"True": true, "Estimate": result.params,
                           "Std. error": result.parameter_table["Std. error"]})
comparison["Error"] = comparison["Estimate"] - comparison["True"]
comparison["Error / s.e."] = comparison["Error"] / comparison["Std. error"]
print(f"log likelihood: {result.loglikelihood:.2f} at the estimate, "
      f"{at_truth.loglikelihood:.2f} at the truth")
comparison.round(4)
""")
    md("""
The filtered paths matter as much as the coefficients. Gray lines are the
true shapes and volatility of the simulation, colored lines the paths filtered
at the estimates, over the first 300 observations:
""")
    code("""
window = slice(0, 299)
fig, axes = plt.subplots(3, 1, figsize=(9.5, 6.4), layout="constrained", sharex=True)
for ax, column, color, title in zip(
    axes, ["p", "n", "volatility"], [BLUE, ORANGE, BLUE],
    ["Positive shape p", "Negative shape n", "Conditional volatility"],
):
    ax.plot(simulation.paths.loc[window, column], color=GRAY, lw=1.6, label="True")
    ax.plot(result.paths.loc[window, column], color=color, lw=1.1, label="Estimated")
    ax.set(title=title)
    ax.legend(frameon=False, ncols=2, loc="upper right")
    tidy(ax)
axes[-1].set_xlabel("Observation")
plt.show()
""")
    code("""
pd.DataFrame({
    column: {
        "correlation": np.corrcoef(simulation.paths[column], result.paths[column])[0, 1],
        "mean absolute error": (simulation.paths[column] - result.paths[column]).abs().mean(),
        "mean of true path": simulation.paths[column].mean(),
    }
    for column in ["p", "n", "volatility", "skewness", "kurtosis"]
}).round(4)
""")
    md(r"""
In this sample the estimated $n_t$ runs above the truth while $\sigma_n$ is
estimated below it: the shapes and scales partly trade off. The volatility
depends on $p_t\sigma_p^2+n_t\sigma_n^2$, so it is tracked far more closely
than either shape, as the table shows.
""")
    recovery_cells(md, code, "gjr", 3, "500, 1,000, 2,000, …, 32,000 (doubling)", r"""
## What the study shows

Every fit converged and ended above the log likelihood at the truth. The
estimates of all eleven parameters close in on the true values as T grows.
The bias of the shape intercepts $p_0$ and $n_0$, the largest at small T,
falls from about 0.2 to below 0.02, and the RMSE of every parameter falls
roughly like $T^{-1/2}$ or faster.

Below T = 4,000 several fits put an intercept or a loading on a bound of the
search region, usually zero, and report no standard errors, so small-sample
coverage refers to the remaining fits and is low. From T = 4,000 on, pooled
coverage is between 0.93 and 0.98. For several persistence and loading
parameters the standard errors exceed the RMSE, so their intervals are, if
anything, conservative.

At T = 32,000 five of the ten fits have an observation within $10^{-5}$
conditional volatilities of the branch point and report no standard errors.
One more fit, replication 3, has an observation $2.4\times10^{-5}$
volatilities away, just outside that guard. Its standard errors for $p_0$
and $\rho_p$ are about ten times smaller than in the other replications and
change with the finite-difference step; this fit accounts for the misses
for $p_0$ and $\rho_p$ at T = 32,000.
""")
    return cells


def execute(name, kernel="python3"):
    notebook_name, _, _, folder, _, _ = EXAMPLES[name]
    cells = iid_cells() if name == "iid" else gjr_cells()
    notebook = nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
    )
    with tempfile.TemporaryDirectory(prefix="bege-synthetic-") as work:
        (Path(work) / folder).mkdir()
        for file in STUDY_FILES:
            shutil.copy2(RESULTS / folder / file, Path(work) / folder / file)
        NotebookClient(
            notebook, timeout=3600, kernel_name=kernel, resources={"metadata": {"path": work}}
        ).execute()
    nbf.validate(notebook)
    errors = [
        o for c in notebook.cells if c.cell_type == "code" for o in c.outputs
        if o.output_type == "error"
    ]
    if errors:
        raise RuntimeError(f"The {name} notebook failed: {errors[0]['evalue']}")
    target = NOTEBOOKS / f"{notebook_name}.ipynb"
    nbf.write(notebook, target)
    print(f"Executed {sum(c.cell_type == 'code' for c in cells)} cells: {target}", flush=True)


def footer(name):
    notebook_name, _, slug, _, (back, back_label), (forward, forward_label) = EXAMPLES[name]
    return (
        "## Downloads\n\n"
        f"- [Executed notebook](../../_static/examples/{slug}.ipynb)\n"
        f"- [Notebook with the saved study results](../../_static/examples/{slug}-bundle.zip):"
        " unzip and open the notebook\n"
        "- {download}`Simulation study script <../../../examples/recovery_study.py>`\n"
        "\n```{raw} html\n"
        '<div class="bege-actions">'
        f'<a class="md-button" href="{back}">← {back_label}</a>'
        f'<a class="md-button md-button--primary" href="{forward}">Next · {forward_label} →</a>'
        "</div>\n```\n"
    )


def bundle(name):
    """Zip the executed notebook, the study script and the saved study results."""
    notebook_name, _, slug, folder, _, _ = EXAMPLES[name]
    with ZipFile(ASSETS / f"{slug}-bundle.zip", "w", ZIP_DEFLATED) as archive:
        archive.write(NOTEBOOKS / f"{notebook_name}.ipynb", f"{slug}/{notebook_name}.ipynb")
        archive.write(ROOT / "examples/recovery_study.py", f"{slug}/recovery_study.py")
        for file in STUDY_FILES:
            archive.write(RESULTS / folder / file, f"{slug}/{folder}/{file}")
        archive.writestr(
            f"{slug}/README.txt",
            f"Install the BEGE package with its plots extra, then open {notebook_name}.ipynb\n"
            f"in this folder. It reads the saved study results in {folder}/.\n"
            f"To rerun the study: python recovery_study.py {name} --jobs 10\n",
        )


def render():
    PAGES.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    for name, (notebook_name, page, slug, _, _, _) in EXAMPLES.items():
        render_notebook(
            NOTEBOOKS / f"{notebook_name}.ipynb", PAGES / page, slug, footer(name),
            prefix="../../",
        )
        bundle(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kernel", default="python3")
    parser.add_argument("--which", choices=["iid", "gjr", "all"], default="all")
    parser.add_argument("--render", action="store_true", help="only render the saved notebooks")
    args = parser.parse_args()
    if not args.render:
        for name in (["iid", "gjr"] if args.which == "all" else [args.which]):
            execute(name, args.kernel)
    render()
