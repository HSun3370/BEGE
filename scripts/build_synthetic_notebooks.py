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

# Shared by both notebooks: the package's plot palette and style, parameter
# symbols, and a table formatter.
STYLE = r'''
BLUE, ORANGE, GRAY, MUTED, GRID, INK = "#257de0", "#f47230", "#8f8f8f", "#666666", "#e7e7e7", "#191919"
DASHED = (0, (6, 4))
plt.rcParams.update(bg.journal_rc())  # the package's figure style: serif type, open axes
plt.rcParams["figure.dpi"] = 110

# Parameter names as symbols: Unicode for tables, Matplotlib mathtext for figures.
SYMBOL = {"p_bar": "p", "n_bar": "n", "c": "c", "p0": "p₀", "n0": "n₀",
          "rho_p": "ρₚ", "rho_n": "ρₙ", "phi_p_plus": "φₚ⁺", "phi_p_minus": "φₚ⁻",
          "phi_n_plus": "φₙ⁺", "phi_n_minus": "φₙ⁻", "sigma_p": "σₚ", "sigma_n": "σₙ"}
TEX = {"p_bar": "$p$", "n_bar": "$n$", "c": "$c$", "p0": "$p_0$", "n0": "$n_0$",
       "rho_p": r"$\rho_p$", "rho_n": r"$\rho_n$", "phi_p_plus": r"$\phi_p^{+}$",
       "phi_p_minus": r"$\phi_p^{-}$", "phi_n_plus": r"$\phi_n^{+}$",
       "phi_n_minus": r"$\phi_n^{-}$", "sigma_p": r"$\sigma_p$", "sigma_n": r"$\sigma_n$"}


def table(frame, digits=3, caption=None, label=None):
    """Show a DataFrame with fixed decimals, minus signs and thousands separators.

    ``digits`` is one number or a dict by column; ``label`` names the index
    column, which is otherwise hidden.
    """
    def number(value, places):
        if isinstance(value, (str, bool, np.bool_)):
            return value
        if pd.isna(value):
            return "–"
        if isinstance(value, (int, np.integer)):
            return f"{value:,}"
        text = f"{value:,.{places}f}"
        return text.lstrip("-") if float(text.replace(",", "")) == 0 else text.replace("-", "−")

    if label is not None:
        frame = frame.rename_axis(label).reset_index()
    styler = frame.style.hide(axis="index")
    if label is not None and not pd.api.types.is_numeric_dtype(frame[label]):
        styler = styler.set_table_styles([{"selector": "td.col0, th.col0",
                                           "props": "text-align: left"}])
    for column in frame.columns:
        places = digits.get(column, 3) if isinstance(digits, dict) else digits
        styler = styler.format(lambda v, d=places: number(v, d), subset=[column])
    styler = styler.format_index(
        lambda c: f"{c:,}" if isinstance(c, (int, np.integer)) else c, axis=1)
    return styler.set_caption(caption) if caption else styler
'''


REPLICATIONS = {"iid": 100, "gjr": 100}


def recovery_cells(md, code, design, ncols, sizes_text, findings):
    """Cells shared by both pages: load the saved study and plot recovery."""
    count = REPLICATIONS[design]
    words = "ten" if count == 10 else f"{count:,}"
    coverage_se = (0.95 * 0.05 / count) ** 0.5
    md(f"""
## Recovery as T grows

One sample says little about how close the estimates get on average. The
saved simulation study repeats the estimation on **{words} replications**. Each
replication draws one long sample with its own seed and estimates the model
on its first T observations for every T in {sizes_text}, so within a
replication the samples are nested. Every fit is the `fit` call shown
above, with five local searches (`n_starts=5`) from screened random starts
and robust standard errors. The true values are never used as starting values.

The study is `examples/recovery_study.py`; this command reruns it, one
replication per core, and resumes if interrupted:

```bash
python examples/recovery_study.py {design} --jobs {min(count, 10)}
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
print(f"{{len(runs.replication.unique())}} replications, T = {{', '.join(f'{{t:,}}' for t in sizes)}}, "
      f"base seed {{settings['seed']}}")
""")
    md("""
### Did every search find the maximum?

The maximized log likelihood can never be below the log likelihood at the
true parameters, which are one feasible point. A fit that ends below it
stopped at a lower local maximum, so the study records both and would rerun
such a replication with ten local searches (`--n-starts 10`). Here every
fit ended above the truth, so none was rerun.

The column "With s.e." counts fits that report robust standard errors. The
package declines to compute them when an estimate sits on the boundary of
the parameter space, which is common in small samples, or when an observation
lies within $10^{-5}$ conditional volatilities of the density's branch
point $x=0$, where finite differences are unreliable. The chance of the
latter grows with T.
""")
    code("""
check = runs.assign(at_least_truth=runs.loglik >= runs.loglik_at_truth).groupby("nobs").agg(
    replications=("replication", "size"),
    converged=("converged", "sum"),
    standard_errors=("standard_errors", "sum"),
    at_least_truth=("at_least_truth", "sum"),
    starts=("n_starts", "max"),
    seconds=("seconds", "mean"),
)
check.columns = ["Fits", "Converged", "With s.e.", "≥ truth", "Searches", "Time (s)"]
table(check, digits=0, label="T",
      caption="Fits per sample size: converged, with standard errors, at or above "
              "the log likelihood at the truth; local searches and mean time per fit")
""")
    md("""
### Estimates against T

Each thin gray line follows one replication as its sample grows. The blue
line is the median across replications, the shaded bands contain the middle
90% and the middle 50% of the estimates at each T, and the dashed line is
the true value. The horizontal axis is logarithmic. The vertical axis covers
the 90% band, so a few small-sample paths leave the panel.
""")
    code(f"""
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator


def size_axis(ax):
    \"\"\"Logarithmic T axis with a tick at every sample size.\"\"\"
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{{t // 1000}}k" if t >= 1000 else str(t) for t in sizes])
    ax.xaxis.set_minor_locator(NullLocator())


def finish(fig, axes, ncols):
    \"\"\"Label the bottom axes, hide unused panels and add one legend.\"\"\"
    for ax in axes[-1]:
        ax.set_xlabel("Observations T")
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=ncols)


nrows = -(-len(names) // {ncols})
paths_alpha = 0.6 if runs.replication.nunique() <= 20 else 0.15
fig, axes = plt.subplots(nrows, {ncols}, figsize=(9.5, 2.3 * nrows + 0.4),
                         layout="constrained", sharex=True)
for ax, name in zip(axes.ravel(), names):
    wide = estimates[estimates.parameter == name].pivot(
        index="replication", columns="nobs", values="estimate")
    band = wide.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    for _, path in wide.iterrows():
        ax.plot(sizes, path, color=GRAY, lw=0.6, alpha=paths_alpha)
    ax.fill_between(sizes, band.loc[0.05], band.loc[0.95], color=BLUE, alpha=0.16, lw=0,
                    label="Middle 90%")
    ax.fill_between(sizes, band.loc[0.25], band.loc[0.75], color=BLUE, alpha=0.30, lw=0,
                    label="Middle 50%")
    ax.plot(sizes, band.loc[0.5], color=BLUE, lw=1.6, marker="o", ms=3.5, label="Median estimate")
    true_value = settings["truth"][name]
    ax.axhline(true_value, color=MUTED, lw=1.1, ls=DASHED, label="True value")
    low = min(band.loc[0.05].min(), true_value)
    high = max(band.loc[0.95].max(), true_value)
    ax.set_ylim(low - 0.08 * (high - low), high + 0.08 * (high - low))
    ax.set_title(TEX[name], loc="left")
    size_axis(ax)
finish(fig, axes, 4)
plt.show()
""")
    md("""
### Bias and RMSE

Bias is the mean error across the replications and RMSE the root mean
squared error. If the estimator is consistent at the usual rate, RMSE falls
roughly like $T^{-1/2}$: by half each time T quadruples. The dashed
reference lines have that slope and pass through the RMSE at the largest T.
The shaded band is a 90% bootstrap interval for the RMSE, from resampling
the replications.
""")
    code("""
bias = summary.pivot(index="parameter", columns="nobs", values="bias").loc[names]
table(bias.rename(index=SYMBOL), label="Parameter",
      caption="Bias (mean estimate minus true value), by sample size T")
""")
    code(f"""
rng = np.random.default_rng(0)
fig, axes = plt.subplots(nrows, {ncols}, figsize=(9.5, 2.3 * nrows + 0.4),
                         layout="constrained", sharex=True)
for ax, name in zip(axes.ravel(), names):
    errors = estimates[estimates.parameter == name].pivot(
        index="replication", columns="nobs", values="error").to_numpy()
    draws = rng.integers(0, len(errors), size=(2000, len(errors)))
    boot = np.sqrt(np.mean(errors[draws] ** 2, axis=1))  # bootstrap draws × sizes
    rmse_t = np.sqrt(np.mean(errors**2, axis=0))
    reference = rmse_t[-1] * np.sqrt(sizes[-1] / np.array(sizes))
    ax.fill_between(sizes, *np.percentile(boot, [5, 95], axis=0), color=BLUE, alpha=0.18, lw=0,
                    label="90% bootstrap band")
    ax.plot(sizes, rmse_t, color=BLUE, lw=1.6, marker="o", ms=3.5, label="RMSE")
    ax.plot(sizes, reference, color=MUTED, lw=1.1, ls=DASHED, label="Slope −1/2")
    ax.set_yscale("log")
    ax.set_title(TEX[name], loc="left")
    size_axis(ax)
    ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{{v:g}}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
finish(fig, axes, 3)
plt.show()
""")
    md("""
The tables give the RMSE at each T and the slope of log RMSE on log T,
fitted over all sample sizes and over the larger half of them; $-0.5$ is
the $T^{-1/2}$ rate.
""")
    code("""
rmse = summary.pivot(index="parameter", columns="nobs", values="rmse").loc[names]
table(rmse.rename(index=SYMBOL), digits=3, label="Parameter",
      caption="RMSE by sample size T")
""")
    code("""
def slope(ts):
    return pd.Series({name: np.polyfit(np.log(ts), np.log(rmse.loc[name, ts]), 1)[0]
                      for name in names})


upper = sizes[len(sizes) // 2:]
slopes = pd.DataFrame({"All T": slope(sizes), f"T ≥ {upper[0]:,}": slope(upper)})
table(slopes.rename(index=SYMBOL), digits=2, label="Parameter",
      caption="Slope of log RMSE on log T")
""")
    md(f"""
### Coverage of the 95% intervals

Each fit reports robust standard errors. The interval estimate ± 1.96
standard errors should contain the true value in about 95% of replications.
Each entry is the share of intervals that do, among the fits that report
standard errors. With at most {words} intervals per entry, its sampling
error is about ±{coverage_se:.2f} around 0.95; the last row pools all
parameters.
""")
    code("""
coverage = summary.pivot(index="parameter", columns="nobs", values="coverage_95").loc[names]
coverage = coverage.rename(index=SYMBOL)
coverage.loc["All parameters"] = estimates.covered.astype(float).groupby(estimates.nobs).mean()
table(coverage, digits=2, label="Parameter",
      caption="Share of 95% intervals that contain the true value, by sample size T")
""")
    md("""
Coverage depends on standard errors that match the actual spread of the
estimates. The ratio of the mean standard error to the RMSE should approach
one as T grows:
""")
    code("""
ratio = summary.assign(ratio=summary.mean_std_error / summary.rmse).pivot(
    index="parameter", columns="nobs", values="ratio").loc[names]
table(ratio.rename(index=SYMBOL), digits=2, label="Parameter",
      caption="Mean standard error divided by RMSE, by sample size T")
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

With constant shape parameters and a zero mean, BEGE observations are
independent draws from one BEGE density. This page evaluates that density,
draws a sample from known parameters, estimates the four parameters by
maximum likelihood and compares the estimates with the truth. A simulation
study then repeats the estimation on 100 samples of up to 100,000
observations.

The true parameters are $p=2$, $n=1.5$, $\sigma_p=0.5$ and $\sigma_n=0.75$
throughout. $T$ is the number of observations, distinct from the
bad-environment shape $n$. The package's constant-shape model calls $p$ and
$n$ `p_bar` and `n_bar`.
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
""")
    md(r"""
## Evaluate the density

Let $G_p\sim\Gamma(p,1)$ and $G_n\sim\Gamma(n,1)$ be independent. The BEGE
shock is

$$u=\sigma_p(G_p-p)-\sigma_n(G_n-n),$$

with mean zero and variance $p\sigma_p^2+n\sigma_n^2$; the
[BEGE density](../../density.md) page defines it in full. `bg.bege_pdf`
evaluates the density at any points, `bg.bege_logpdf` its logarithm (use it
for likelihoods), and `bg.bege_moments` the moments. None of them needs a
model. To see the whole curve, and how it changes with each parameter, use
the [interactive PDF explorer](../../density.md#interactive-pdf-explorer).
""")
    code("""
points = np.array([-3.0, -1.5, 0.0, 1.5, 3.0])
table(pd.DataFrame({"Shock u": points, "Density": bg.bege_pdf(points, **truth),
                    "Log density": bg.bege_logpdf(points, **truth)}),
      digits=4, caption="The true density at five points")
""")
    code("""
moments = bg.bege_moments(**truth)
table(pd.DataFrame([moments])[["variance", "volatility", "skewness", "kurtosis"]].rename(
          columns={"variance": "Variance", "volatility": "Standard deviation",
                   "skewness": "Skewness", "kurtosis": "Kurtosis"}),
      digits=4, caption="Moments of the true density; kurtosis includes the normal value of 3")
""")
    md(r"""
## How the density is evaluated

Define $x=u+p\sigma_p-n\sigma_n$. This is the difference between the two
nonnegative gamma amounts $\sigma_pG_p$ and $\sigma_nG_n$, and its sign
determines the branch of the analytical density. With $g(v;k,s)$ the gamma
density with shape $k$ and scale $s$, the BEGE density is the convolution

$$f(u)=\int_{\max(0,-x)}^\infty g(v+x;p,\sigma_p)\,g(v;n,\sigma_n)\,dv .$$

For example, take $p=2$, $n=1$, $\sigma_p=0.5$, $\sigma_n=0.25$ and
$u=-0.25$, so $x=-0.25+2(0.50)-1(0.25)=0.50$, on the positive branch. If the
bad-environment amount is $v$, the good-environment amount must be
$v+0.50$. Multiplying their densities and integrating gives

$$f(-0.25)=\int_0^\infty 16e^{-1}(v+0.50)e^{-6v}\,dv=\frac{16}{9e}.$$

The package returns the same value:
""")
    code("""
example = dict(p=2.0, n=1.0, sigma_p=0.5, sigma_n=0.25)
print(f"closed form 16/(9e) = {16 / (9 * np.e):.12f}")
print(f"bg.bege_pdf         = {bg.bege_pdf(-0.25, **example).item():.12f}")
""")
    md("""
### Arbitrary shapes

For general shapes the implementation evaluates the
[Tricomi-function representation](../../density.md#positive-and-negative-branches)
of each branch on the log scale. It selects a small-argument series, an
expansion or a recurrence, and falls back to a rescaled positive integral for
observations none of them resolves. A `DensityRouteTracker` counts the route
accepted for each observation. The counts are diagnostics; they do not
certify the accuracy of every finite value.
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
density** with respect to the shock and the four parameters. A model's score
also needs the derivatives of its mean and shape recursions.
""")
    code("""
log_density, partials = bg.bege_logpdf_with_partials([-0.25, 0.2], 2.1, 1.0, 0.50, 0.25)
table(pd.DataFrame(partials, columns=["∂/∂u", "∂/∂p", "∂/∂n", "∂/∂σₚ", "∂/∂σₙ"],
                   index=["−0.25", "0.20"]),
      digits=6, label="Shock u",
      caption="Derivatives of log f at p = 2.1, n = 1, σₚ = 0.5, σₙ = 0.25")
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
table(pd.DataFrame({
    "True density": [0.0, moments["variance"], moments["skewness"], moments["kurtosis"]],
    "Sample": [y.mean(), y.var(ddof=1), pd.Series(y).skew(), pd.Series(y).kurt() + 3],
}, index=["Mean", "Variance", "Skewness", "Kurtosis"]), digits=4, label="Moment",
      caption=f"Sample moments of {T:,} draws")
""")
    md("""
## Estimate and compare with the truth

`mean="zero"` fixes the known mean at zero and `volatility="constant"` keeps
both shapes constant, so the model has exactly the four density parameters.
`fit` screens random feasible starting values and starts a local search
from the best of them; `n_starts=5` runs five searches from the five best
and keeps the best endpoint. Robust standard errors follow.
""")
    code(f"""
model = bg.BEGE(y, mean="zero", volatility="constant")
result = model.fit(seed={SEED}, n_starts=5)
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
print(f"log likelihood: {result.loglikelihood:,.2f} at the estimate, "
      f"{model.fix(true).loglikelihood:,.2f} at the truth")
table(comparison.rename(index=SYMBOL), digits={"Error / s.e.": 2}, label="Parameter")
""")
    md("""
The estimates also imply the moments of the shock. The table compares them
with the moments of the true density and of the sample:
""")
    code("""
estimated = dict(zip(["p", "n", "sigma_p", "sigma_n"], result.params))
implied = pd.DataFrame({"True parameters": bg.bege_moments(**truth),
                        "Estimates": bg.bege_moments(**estimated)})
implied = implied.loc[["variance", "skewness", "kurtosis"]]
implied["Sample"] = [y.var(ddof=1), pd.Series(y).skew(), pd.Series(y).kurt() + 3]
table(implied.rename(index=str.capitalize), digits=4, label="Moment",
      caption="Moments implied by the true and the estimated parameters, and sample moments")
""")
    recovery_cells(md, code, "iid", 2, "250, 500, 1,000, 2,000, 5,000, 10,000, 20,000, 50,000 and 100,000", r"""
## What the study shows

All 900 fits converged and every one ended above the log likelihood at the
truth. The bands narrow steadily around the true values. In small samples a
few fits end far from the truth: at T = 250 three of the 100 fits estimate a
shape in the dozens, one near 100, and one fit at T = 500 estimates $p$ near
25. A gamma component with a large shape is close to normal, and a few
hundred observations cannot tell it from a moderate shape. These fits
dominate the small-sample bias and RMSE, so the median, the line in the
first figure, is the better guide there: at T = 250 the median estimate of
$p$ is 1.79, while the mean is 4.24. From T = 5,000 on, the RMSE of every
parameter falls at close to the $T^{-1/2}$ rate, with slopes between −0.45
and −0.52.

The standard errors become accurate as T grows. At T = 50,000 and
T = 100,000 the mean standard error is between 0.92 and 1.01 times the RMSE
for every parameter, and the pooled coverage of the 95% intervals is 0.94 at
both sizes, after 0.89 to 0.92 between T = 1,000 and T = 20,000 and 0.80
below. At large T, however, the standard errors are often withheld, because
an observation falls within $10^{-5}$ conditional volatilities of the branch
point, where finite differences are unreliable: 19 fits at T = 20,000, 46 at
T = 50,000 and 59 at T = 100,000. A longer sample gives more observations
the chance to land near that point. Coverage at the largest sizes therefore
rests on 54 and 41 fits, and its sampling error is about ±0.03.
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

In the Full BEGE-GJR model, both shape parameters respond separately to
positive and negative shocks, so the conditional variance, skewness and
kurtosis all move over time. This page simulates one long path from known
parameters, estimates the model on it and compares the estimates and the
filtered paths with the truth. A simulation study then follows all eleven
estimates as the sample grows from 500 to 32,000 observations.

The data-generating process is the
[Full BEGE-GJR model](../../models.md#full-bege-gjr) with a constant mean,

$$y_t=c+u_t,\qquad
p_t=p_0+\rho_p\,p_{t-1}+\frac{\phi_p^+(u_t^+)^2+\phi_p^-(u_t^-)^2}{2\sigma_p^2},\qquad
n_t=n_0+\rho_n\,n_{t-1}+\frac{\phi_n^+(u_t^+)^2+\phi_n^-(u_t^-)^2}{2\sigma_n^2},$$

where the shock $u_t$ is BEGE distributed with shapes $p_{t-1}$ and
$n_{t-1}$ and scales $\sigma_p$ and $\sigma_n$. The true values are:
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
template = bg.BEGE(np.zeros(4), volatility="full")  # the specification; its data are not used
table(pd.DataFrame([truth]).rename(columns=SYMBOL), digits=2)
""")
    md(r"""
Negative shocks raise the good-environment shape more than positive shocks
do ($\phi_p^-=0.2$ against $\phi_p^+=0.1$), positive shocks raise the
bad-environment shape more ($\phi_n^+=0.2$ against $\phi_n^-=0.1$), and the
good-environment shape is the more persistent ($\rho_p=0.7$ against
$\rho_n=0.6$).

## Simulate one long path

`simulate` draws fresh gamma shocks each period and updates the shapes with
the simulated shocks. The first `burn` draws are discarded, so the path
starts from the model's stationary behavior. `simulation.data` holds the
observations and `simulation.paths` the true conditional mean, shapes and
moments, each stored on the date of the observation it describes.
""")
    code("""
T = 10_000
simulation = template.simulate(truth, nobs=T, burn=1000, seed=42)
y = simulation.data
paths = simulation.paths[["observed", "p", "n", "variance", "skewness", "kurtosis"]]
table(pd.DataFrame({"Mean": paths.mean(), "Std. dev.": paths.std(),
                    "5%": paths.quantile(0.05), "Median": paths.median(),
                    "95%": paths.quantile(0.95)})
      .rename(index={"observed": "Observed y", "p": "Good-environment shape p",
                     "n": "Bad-environment shape n", "variance": "Conditional variance",
                     "skewness": "Conditional skewness", "kurtosis": "Conditional kurtosis"}),
      label="Series", caption=f"Simulated path: {T:,} observations after a burn-in of 1,000")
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
five local searches (`n_starts=5`) and robust standard errors. The true values play no
role in the search.
""")
    code(f"""
result = model.fit(seed={SEED}, n_starts=5)
result.summary()
""")
    code("""
true = pd.Series(truth)[list(model.parameter_names)]
comparison = pd.DataFrame({"True": true, "Estimate": result.params,
                           "Std. error": result.parameter_table["Std. error"]})
comparison["Error"] = comparison["Estimate"] - comparison["True"]
comparison["Error / s.e."] = comparison["Error"] / comparison["Std. error"]
print(f"log likelihood: {result.loglikelihood:,.2f} at the estimate, "
      f"{at_truth.loglikelihood:,.2f} at the truth")
table(comparison.rename(index=SYMBOL), digits={"Error / s.e.": 2}, label="Parameter")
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
    ["Good-environment shape $p$", "Bad-environment shape $n$", "Conditional volatility"],
):
    ax.plot(simulation.paths.loc[window, column], color=GRAY, lw=1.6, label="True")
    ax.plot(result.paths.loc[window, column], color=color, lw=1.1, label="Estimated")
    ax.set_title(title, loc="left")
    ax.legend(ncols=2, loc="upper right")
axes[-1].set_xlabel("Observation")
plt.show()
""")
    code("""
columns = {"p": "Good-environment shape p", "n": "Bad-environment shape n",
           "volatility": "Conditional volatility", "skewness": "Conditional skewness",
           "kurtosis": "Conditional kurtosis"}
table(pd.DataFrame({
    "Correlation": {columns[c]: np.corrcoef(simulation.paths[c], result.paths[c])[0, 1]
                    for c in columns},
    "Mean absolute error": {columns[c]: (simulation.paths[c] - result.paths[c]).abs().mean()
                            for c in columns},
    "Mean of true path": {columns[c]: simulation.paths[c].mean() for c in columns},
}), digits=4, label="Path", caption="Filtered paths at the estimates against the true paths")
""")
    md(r"""
In this sample the estimated bad-environment shape runs above the truth while
$\sigma_n$ is estimated below it: shapes and scales partly trade off. The
conditional variance depends on $\sigma_p^2p_{t-1}+\sigma_n^2n_{t-1}$, so it
is tracked far more closely than either shape, as the table shows.
""")
    recovery_cells(md, code, "gjr", 3, "500, 1,000, 2,000, …, 32,000 (doubling)", r"""
## What the study shows

All 700 fits converged and every one ended above the log likelihood at the
truth, so no replication was rerun. The estimates of all eleven parameters
close in on the true values as T grows: the bands in the first figure narrow
around the truth, and from T = 8,000 on the median estimate of every
parameter is within 0.01 of its true value. The largest small-sample biases
are in the good-environment shape: at T = 500 its intercept $p_0$ is
overestimated by 0.17 and its persistence $\rho_p$ underestimated by 0.12,
and both biases are below 0.02 at T = 32,000. The RMSE of every parameter
falls at close to the $T^{-1/2}$ rate; from T = 4,000 on the slopes lie
between −0.46 and −0.68.

Standard errors are often withheld at both ends of the range, for different
reasons. In small samples many fits put an intercept or a loading on the
boundary of the parameter space, zero: 67 of the 100 fits at T = 500 and 37
at T = 1,000. In large samples an observation more often falls within
$10^{-5}$ conditional volatilities of the branch point: 10 fits at
T = 16,000 and 34 at T = 32,000. Coverage refers to the remaining fits.
Pooled over the eleven parameters it is 0.84 to 0.87 below T = 4,000 and
rises from 0.91 to 0.94 between T = 4,000 and T = 32,000. At T = 32,000 the
mean standard error is between 0.95 and 1.08 times the RMSE for every
parameter. At intermediate sizes the standard errors of $p_0$ and $\rho_p$
exceed their RMSE by up to 70%, so those intervals are, if anything,
conservative.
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
