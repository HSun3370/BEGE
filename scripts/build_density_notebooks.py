"""Build executed BEGE density and large-sample parameter-recovery tutorials."""

from pathlib import Path
import argparse
import shutil
import tempfile
import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def execute(cells, name, kernel, prepare=None, collect=None):
    notebook = nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
    )
    with tempfile.TemporaryDirectory(prefix="bege-example-") as temporary:
        folder = Path(temporary)
        if prepare:
            prepare(folder)
        NotebookClient(
            notebook,
            timeout=1800,
            kernel_name=kernel,
            resources={"metadata": {"path": temporary}},
        ).execute()
        nbf.validate(notebook)
        assert not any(
            o.output_type == "error"
            for c in notebook.cells
            if c.cell_type == "code"
            for o in c.outputs
        )
        if collect:
            collect(folder)
        target = ROOT / "examples/notebooks" / f"{name}.ipynb"
        nbf.write(notebook, target)
    print(
        f"Executed {name}: {sum(c.cell_type == 'code' for c in cells)} cells.",
        flush=True,
    )


def density(kernel):
    cells = []

    def md(s):
        cells.append(nbf.v4.new_markdown_cell(s.strip()))

    def code(s):
        cells.append(nbf.v4.new_code_cell(s.strip()))

    md(r"""# BEGE density: plot, simulate and estimate

This notebook shows how the four BEGE parameters change the probability
density, how to draw random observations, and how to estimate all four
parameters by maximum likelihood. The parameters stay constant throughout
this example; time-varying GARCH shapes are a separate application.

## The four parameters

Let $G_p\sim\Gamma(p,1)$ and $G_n\sim\Gamma(n,1)$ be independent. Define

$$u=\sigma_p(G_p-p)-\sigma_n(G_n-n).$$

The **shape** $p$ governs the positive gamma shock and $n$ governs the
negative gamma shock. The positive scales $\sigma_p$ and $\sigma_n$ set their
sizes. Centering both shocks gives $E(u)=0$ for every parameter combination.
The variance is $p\sigma_p^2+n\sigma_n^2$.

Here **$n$ is a shape parameter**, while **$N$ is the sample size**.
The package's constant-shape model calls $p$ and $n$ `p_bar` and `n_bar`.
""")
    code("""%matplotlib inline
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import bege_current.api as bg

plt.rcParams.update({"figure.dpi": 110, "font.size": 10})
parameters = dict(p=2.0, n=1.5, sigma_p=0.5, sigma_n=0.75)
grid = np.linspace(-9, 9, 1601)
""")
    md("""## Plot the PDF at chosen parameter values

`bg.bege_pdf` is a standalone function returning the density in levels.
No model or distribution object is needed. For likelihood calculations, use
`bg.bege_logpdf` instead of taking logarithms of small PDF values. The density
evaluator uses the same numerical routines as model estimation.""")
    code("""pdf = bg.bege_pdf(grid, **parameters)
fig, ax = plt.subplots(figsize=(9, 3.5))
ax.plot(grid, pdf, color="#17656b")
ax.set(xlabel="Centered innovation u", ylabel="Density",
       title="BEGE: p=2, n=1.5, sigma_p=0.5, sigma_n=0.75")
ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")
plt.show()
""")
    md("""### Change one parameter at a time

Each panel changes one parameter and holds the other three at the baseline.
The curves use the same original units; they have not been standardized to
unit variance. Their means remain zero, but their dispersion, asymmetry
and tail thickness change. The plots show a finite range of an unbounded
support.""")
    code("""variations = {
    "p": [1.1, 2.0, 5.0],
    "n": [1.1, 1.5, 5.0],
    "sigma_p": [0.25, 0.5, 1.0],
    "sigma_n": [0.375, 0.75, 1.25],
}
fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
for ax, (name, values) in zip(axes.ravel(), variations.items()):
    for value in values:
        trial = dict(parameters, **{name: value})
        ax.plot(grid, bg.bege_pdf(grid, **trial), label=f"{name}={value:g}")
    ax.set(title=f"Changing {name}", xlabel="Innovation u", ylabel="Density")
    ax.set_xlim(-6, 6)
    ax.legend(frameon=False)
plt.show()
""")
    md("""## Draw random observations

Draw the two independent gamma samples and combine them according to the
model. The standalone `bg.bege_rvs` function performs those steps
and accepts a NumPy random generator through `random_state`. Setting a seed makes the draw
reproducible. There is no burn-in for this iid model.""")
    code("""N = 10000
rng = np.random.default_rng(20261222)
sample = bg.bege_rvs(**parameters, random_state=rng, size=N)

moments = bg.bege_moments(**parameters)
pd.DataFrame({
    "Theoretical": [0.0, moments["variance"], moments["skewness"], moments["kurtosis"]],
    "Sample": [sample.mean(), sample.var(ddof=1),
               pd.Series(sample).skew(), pd.Series(sample).kurt() + 3],
}, index=["Mean", "Variance", "Skewness", "Kurtosis"]).round(4)
""")
    md("""The histogram is normalized to integrate to one. Its agreement with the
PDF is a sampling check, not an estimation result.""")
    code("""fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(sample, bins=75, density=True, alpha=0.35, color="#17656b", label="Simulated sample")
ax.plot(grid, bg.bege_pdf(grid, **parameters), color="#17656b", label="True PDF")
ax.set(xlabel="Innovation u", ylabel="Density", xlim=(-6, 6))
ax.legend(frameon=False)
plt.show()
""")
    md(r"""## Recover the parameters by MLE

For independent observations, maximize

$$\ell_N(\theta)=\sum_{i=1}^N\log f(u_i;\theta),\qquad
\theta=(p,n,\sigma_p,\sigma_n).$$

`ConstantBEGE()` estimates two constant shapes and two scales. `ZeroMean()`
keeps the known mean at zero, so all four density parameters are estimated
jointly without an additional mean coefficient. The true parameter vector
is used to generate the sample and assess errors, not to initialize the fit.

For this demonstration, both shapes are restricted to $[1.05,8]$ and both
scales to $[0.1,1.5]$. These fixed bounds contain the truth in their interior
and keep the experiment away from singular likelihood configurations.
They are part of this experiment, not universal bounds for BEGE estimation.
""")
    code("""model = bg.BEGE(data=sample, volatility="constant", mean="zero")
scale_start = np.clip(sample.std(ddof=1) / 2, 0.101, 1.499)
start = [2.0, 2.0, scale_start, scale_start]
bounds = [(1.05, 8.0), (1.05, 8.0), (0.1, 1.5), (0.1, 1.5)]
result = model.fit(
    starting_values=start,
    bounds=bounds,
    optimizer=bg.MaximumLikelihood("L-BFGS-B", maxiter=400, tolerance=1e-12),
    n_starts=3,
    seed=20261222,
)
result.summary()
""")
    md("""Compare every estimated coefficient with its generating value. Numerical
optimizer convergence and statistical recovery are different checks.""")
    code("""truth = pd.Series([parameters[k] for k in ("p", "n", "sigma_p", "sigma_n")],
                  index=model.parameter_names, name="True")
recovery = pd.concat([truth, result.params.rename("Estimated")], axis=1)
recovery["Error"] = recovery["Estimated"] - recovery["True"]
recovery["Relative error (%)"] = 100 * recovery["Error"] / recovery["True"]
recovery.round(5)
""")
    md("""Overlay the fitted and true PDFs. A close density fit need not imply
that every coefficient is equally precise, so keep the parameter comparison
alongside the figure.""")
    code("""fitted_pdf = bg.bege_pdf(grid, *result.params.to_numpy())
fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(sample, bins=75, density=True, alpha=0.2, color="#17656b", label="Sample")
ax.plot(grid, bg.bege_pdf(grid, **parameters), color="#17656b", label="True PDF")
ax.plot(grid, fitted_pdf, color="#c77c27", linestyle="--", label="MLE PDF")
ax.set(xlabel="Innovation u", ylabel="Density", xlim=(-6, 6))
ax.legend(frameon=False)
plt.show()
""")
    md("""## Increase the sample size

A single simulated sample cannot establish consistency. The companion
large-sample recovery example follows all four coefficients from 250 to
100,000 observations over five independent replications. It reports the
complete paths, RMSE and optimizer status, including unfavorable outcomes.

To explore a different density here, edit `parameters` and rerun the cells.
If the new values are outside the estimation bounds, choose an appropriate
estimation region before fitting.""")
    code("""from pathlib import Path
output = Path("density-example")
output.mkdir(exist_ok=True)
recovery.to_csv(output / "parameter_recovery.csv")
pd.DataFrame({"u": sample}).to_csv(output / "sample.csv", index=False)
result.parameter_table.to_csv(output / "parameter_table.csv")
print(f"Saved {N:,} observations and all four parameter estimates.")
""")

    def collect(folder):
        target = ROOT / "examples/results/density"
        target.mkdir(parents=True, exist_ok=True)
        for p in (folder / "density-example").iterdir():
            shutil.copy2(p, target / p.name)

    execute(cells, "bege_density", kernel, collect=collect)


def recovery(kernel):
    cells = []

    def md(s):
        cells.append(nbf.v4.new_markdown_cell(s.strip()))

    def code(s):
        cells.append(nbf.v4.new_code_cell(s.strip()))

    md(r"""# Large-sample parameter recovery

Do all four BEGE density parameters approach their generating values as the
sample grows? This experiment estimates $(p,n,\sigma_p,\sigma_n)$ jointly
at **$N=250,1{,}000,5{,}000,20{,}000,100{,}000$**, over **five independent
replications**. Within each replication, smaller samples are prefixes of
the same long draw. Every reported estimate is retained.

Here $N$ is the sample size and $n$ is the negative-shock shape. The mean is
known to be zero and the four density parameters are constant. This study
therefore concerns iid density estimation, not the additional persistence
and response coefficients of a dynamic GARCH model.

## Design and reproducibility

The true values are $p=2$, $n=1.5$, $\sigma_p=0.5$, $\sigma_n=0.75$.
The fixed estimation box is $p,n\in[1.05,8]$ and
$\sigma_p,\sigma_n\in[0.1,1.5]$. The truth is in its interior.
These restrictions exclude the singular likelihood region for this exercise.

Each fit maximizes the sample likelihood using bounded L-BFGS-B with up to
400 iterations. Three data-scaled starts are tried; from the second sample
size onward, the preceding smaller-sample estimate supplies a fourth start.
The candidate with the highest evaluated likelihood is retained. The true
parameter values are never supplied to the optimizer as starting values.

Download the reproducibility bundle to obtain this notebook, the study
script and the saved CSV files in one folder. The default cell below reads
the completed experiment. Set `RUN_STUDY = True` to rerun all 25 fits.
""")
    code("""%matplotlib inline
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from density_recovery import run

plt.rcParams.update({"figure.dpi": 110, "font.size": 10})
RUN_STUDY = False
folder = Path("density-recovery")
if RUN_STUDY:
    run(sizes=[250, 1000, 5000, 20000, 100000], replications=5,
        seed=20261222, maxiter=400, output=folder)

settings = json.loads((folder / "run.json").read_text())
estimates = pd.read_csv(folder / "estimates.csv")
runs = pd.read_csv(folder / "runs.csv")
summary = pd.read_csv(folder / "summary.csv")
parameter_names = ["p_bar", "n_bar", "sigma_p", "sigma_n"]
labels = ["p", "n", "sigma_p", "sigma_n"]
pd.DataFrame({"True value": settings["truth"]})
""")
    md("""## Follow every parameter as N grows

Thin lines show every replication. The thick line shows the median estimate,
and the dashed horizontal line shows the true value. No replication is
selected for display on the basis of its recovery performance. The
horizontal axis is logarithmic.""")
    code("""fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
for ax, parameter, label in zip(axes.ravel(), parameter_names, labels):
    block = estimates.loc[estimates.parameter == parameter]
    for replication, path in block.groupby("replication"):
        path = path.sort_values("N")
        ax.plot(path.N, path.estimate, color="#88b3ac", alpha=0.7, linewidth=1)
    centers = block.groupby("N").estimate.median()
    ax.plot(centers.index, centers, color="#17656b", marker="o", label="Median estimate")
    ax.axhline(settings["truth"][parameter], color="#c77c27", linestyle="--", label="True value")
    ax.set(xscale="log", xlabel="Sample size N", ylabel="Parameter estimate", title=label)
    ax.legend(frameon=False, fontsize=8)
plt.show()
""")
    md("""### Mean estimates by sample size

The table shows the mean across all five replications, including any
unconverged or boundary candidates. Compare the last row with the true
values above. Five replications are enough for a worked example, not a
precise Monte Carlo assessment.""")
    code("""summary.pivot(index="N", columns="parameter", values="mean_estimate")[parameter_names].round(5)
""")
    md(r"""## Measure recovery errors

For each coefficient, report

$$\mathrm{RMSE}_N=\sqrt{\frac{1}{R}\sum_{r=1}^{R}
(\hat\theta_{N,r}-\theta_0)^2},\qquad R=5.$$

Lower RMSE means closer recovery across replications. The dashed guide has
slope $N^{-1/2}$ and is anchored to the first RMSE for each parameter. It is
a rate-of-convergence reference, not a fitted line or a guaranteed error bound.
""")
    code("""fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
for ax, parameter, label in zip(axes.ravel(), parameter_names, labels):
    block = summary.loc[summary.parameter == parameter].sort_values("N")
    guide = block.rmse.iloc[0] * np.sqrt(block.N.iloc[0] / block.N)
    ax.loglog(block.N, block.rmse, marker="o", color="#17656b", label="RMSE, all replications")
    ax.loglog(block.N, guide, linestyle="--", color="#999999", label="N^(-1/2) reference")
    ax.set(xlabel="Sample size N", ylabel="RMSE", title=label)
    ax.legend(frameon=False, fontsize=8)
plt.show()
""")
    md("""### Recovery at the largest sample size

Compare the mean estimate, bias and RMSE at the largest N. Relative RMSE
expresses the error as a percentage of the absolute true value.""")
    code("""largest = summary.loc[summary.N == summary.N.max()].set_index("parameter").loc[parameter_names].copy()
last = largest[["true", "mean_estimate", "bias", "rmse"]].copy()
last["Relative RMSE (%)"] = 100 * last.rmse / abs(last.true)
last.round(5)
""")
    md("""### Optimizer status and boundary estimates

A successful numerical stopping rule does not establish statistical
consistency or a global maximum. Boundary estimates in small samples also
matter when interpreting the recovery plots. This table keeps those outcomes
visible instead of dropping them from the reported errors.""")
    code("""runs.groupby("N").agg(
    replications=("replication", "size"),
    converged=("converged", "sum"),
    boundary_estimates=("at_bound", "sum"),
    mean_seconds=("seconds", "mean"),
).round(2)
""")
    md("""## What this experiment establishes

Check whether every parameter's RMSE is smaller at the largest sample size
than at the smallest. This comparison uses all replications and does not
require errors to fall at every intermediate sample size.""")
    code("""first = summary.loc[summary.N == summary.N.min()].set_index("parameter").loc[parameter_names]
check = pd.DataFrame({"RMSE at smallest N": first.rmse, "RMSE at largest N": largest.rmse})
check["Ratio (largest / smallest)"] = check.iloc[:, 1] / check.iloc[:, 0]
check["Lower at largest N"] = check.iloc[:, 1] < check.iloc[:, 0]
check.round(5)
""")
    md("""Consistency is an asymptotic statement: under identification, correct
specification, suitable regularity conditions and adequate likelihood
maximization, estimates concentrate around the true values as N increases.
A finite simulation can provide evidence of that behavior, but cannot prove
that every estimate will equal the truth or improve monotonically.

This demonstration estimates all four density parameters jointly. It does
not establish recovery for all dynamic GARCH coefficients. The separate
dynamic-model exercise retains its own parameter-recovery results.
Increase the replication count, change the generating parameters and extend
the sample-size grid to assess how broadly the evidence applies.""")

    def prepare(folder):
        shutil.copytree(
            ROOT / "examples/results/density_recovery", folder / "density-recovery"
        )
        shutil.copy2(
            ROOT / "examples/density_recovery.py", folder / "density_recovery.py"
        )

    execute(cells, "parameter_recovery", kernel, prepare=prepare)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", default="python3")
    parser.add_argument(
        "--which", choices=["density", "recovery", "all"], default="all"
    )
    args = parser.parse_args()
    if args.which in ["density", "all"]:
        density(args.kernel)
    if args.which in ["recovery", "all"]:
        recovery(args.kernel)
