"""Execute the quarterly inflation notebook and refresh its saved example results.

Requires nbformat, nbclient and ipykernel, plus the package and Matplotlib.
Execution is explicit; ordinary documentation builds use the saved notebook.
"""

import argparse
import shutil
import tempfile
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261222

PROCESSES = [
    (
        "constant",
        "Constant BEGE",
        ("Both shapes stay fixed. This baseline has a changing conditional "
        "mean but constant conditional variance, skewness and kurtosis, so "
        "its moment paths are flat."),
    ),
    (
        "badgood",
        "BadGood BEGE",
        ("Each shape responds to the size of the previous squared innovation, "
        "with its own loading. Positive and negative surprises of equal size "
        "have the same effect on a given shape."),
    ),
    (
        "inflationdeflation",
        "InflationDeflation BEGE",
        ("Positive surprises update the positive shape and negative surprises "
        "update the negative shape, which separates upward from downward "
        "inflation risk."),
    ),
    (
        "full",
        "Full BEGE",
        ("Both shapes respond separately to positive and negative surprises: "
        "four loadings let each sign of surprise move both components."),
    ),
    (
        "egarch",
        "BEGE-EGARCH",
        ("The log shapes respond to the size and sign of the standardized "
        "innovation. Both recursions use the same surprise, scaled by the "
        "conditional standard deviation."),
    ),
]


def cells():
    """Return the notebook cells, unexecuted."""
    cells = []

    def md(text):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text):
        cells.append(nbf.v4.new_code_cell(text.strip()))

    md("""# 2. Inflation dynamics

This example fits all five BEGE volatility processes to quarterly US
inflation, with the same five steps as the
[getting-started guide](../getting-started.md): load the data, specify the
model, estimate, report and analyze. Each step is one or two calls to the
package. At the end we compare the fits with the archived estimates of the
research project, which are summarized after the notebook output.

Install the local package with `pip install -e "./code[plots,performance]"`
before running the notebook. The tables and figures below are saved outputs
of an executed run.""")

    # 1. Data -------------------------------------------------------------------
    md("""## 1. Load the data

**Download the data:**
[quarterly CPI inflation and the SPF forecast (CSV)](../_static/examples/quarterly-inflation.csv)
· [executed notebook](../_static/examples/quarterly-inflation.ipynb)

The bundled snapshot is the 2026-10-20 `Inflation_Dynamics` vintage. CPI
inflation is the percentage change in seasonally adjusted all-items CPI
between quarter-end months: a quarterly rate, not an annualized one. CPI
comes from the US Bureau of Labor Statistics via
[FRED](https://fred.stlouisfed.org/series/CPIAUCSL). The SPF predictor is
the Philadelphia Fed's median GDP-deflator forecast from the
[Survey of Professional Forecasters](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/survey-of-professional-forecasters),
already aligned with the quarter it forecasts.

`presample=True` adds 1968Q4 and 1969Q1, so the model can build lagged
inflation for the first estimation quarter, 1969Q2. The model builds its own
lags, so only the `Inflation` and `SPF` columns are needed. The CSV download
holds these two columns, presample quarters included, and
`bg.load_timeseries("quarterly-inflation.csv", date="Date", freq="Q")` reads
it into the same frame.""")
    code("""%matplotlib inline
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import bege_current.api as bg

data = bg.datasets.load_quarterly_inflation(presample=True)
data[["Inflation", "SPF"]].head().style.format("{:.3f}", na_rep="–")
""")
    md("""Summarize the 230 estimation quarters. Kurtosis includes 3, the normal
value. These are full-sample statistics; the model's conditional moments
follow later.""")
    code("""sample = data.loc["1969Q2":, ["Inflation", "SPF"]]
summary = sample.describe().drop("count")
summary.loc["skewness"] = sample.skew()
summary.loc["kurtosis"] = sample.kurt() + 3
summary.style.format("{:.3f}")
""")
    code("""fig, ax = plt.subplots(figsize=(9.5, 3.4), layout="constrained")
dates = sample.index.to_timestamp()
ax.plot(dates, sample["Inflation"], color="#257de0", lw=1.2, label="CPI inflation")
ax.plot(dates, sample["SPF"], color="#f47230", lw=1.2, label="SPF forecast")
ax.axhline(0, color="#8f8f8f", lw=0.8, ls=(0, (6, 4)))
ax.set_title("Quarterly CPI inflation and the SPF forecast", loc="left", fontweight="bold")
ax.set_ylabel("Percentage points per quarter", color="#666666")
ax.grid(axis="y", color="#e7e7e7", lw=0.8)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.spines["bottom"].set_color("#c2c2c2")
ax.tick_params(length=0, colors="#666666")
ax.legend(frameon=False, loc="upper right", ncols=2)
plt.show()
""")

    # 2. Specification ----------------------------------------------------------
    md(r"""## 2. Specify the model

Every model shares the ARX(1) mean

$$\pi_t=c+\rho_1\pi_{t-1}+\phi_1\mathrm{SPF}_t+u_t,$$

and differs only in how the shapes $p_t$ and $n_t$ of the innovation $u_t$
evolve. One dictionary holds the common choices; `print` shows a model in
equations:""")
    code("""spec = dict(endog="Inflation", exog="SPF", lags=1, start="1969Q2")
print(bg.BEGE(data, volatility="full", **spec))
""")
    md("""| `volatility=` | Shape dynamics |
|---|---|
| `"constant"` | both shapes fixed |
| `"badgood"` | each shape responds to the squared surprise |
| `"inflationdeflation"` | positive surprises move $p_t$, negative ones move $n_t$ |
| `"full"` | both shapes respond to both signs (BEGE-GJR) |
| `"egarch"` | log shapes respond to the standardized surprise |""")

    # 3. Estimation -------------------------------------------------------------
    md("""## 3. Estimate all five

`fit` screens random feasible starting values, runs five local searches
from the best of them and keeps the best endpoint. One seed makes the run
reproducible. Robust standard errors follow each converged fit.""")
    code(f"""names = ["constant", "badgood", "inflationdeflation", "full", "egarch"]
results = {{name: bg.BEGE(data, volatility=name, **spec).fit(seed={SEED}) for name in names}}
comparison = bg.compare_results(results)
comparison[["Parameters", "Log likelihood", "AIC", "BIC", "HQIC"]].style.format(precision=2)
""")
    md("""All five fits converged on the same 230 quarters, so their
likelihoods and information criteria are comparable. `comparison` also
holds the sample size, the convergence flag and the run time of each fit. Full BEGE and BEGE-EGARCH have the
highest log likelihood and the lowest AIC. BIC penalizes their two extra
parameters more heavily and slightly prefers InflationDeflation. Constant
BEGE trails on every criterion: inflation risk changes over time.""")

    # 4. Results ----------------------------------------------------------------
    md("""## 4. Results for each process

Each summary prints the model in equations, the estimates with robust
standard errors, the estimation statistics and the distribution of the
conditional moments over the sample. Each figure traces the conditional
variance, skewness and kurtosis.""")
    for key, title, description in PROCESSES:
        md(f"### {title}\n\n{description}")
        code(f'results["{key}"].summary()')
        code(f'results["{key}"].plot_moments(units="pp");')
    md("""The EGARCH notes explain why its standard errors are missing: a few
innovations sit near a density spike, where finite-difference derivatives
are unreliable. Its point estimates are still the best endpoint of the
searches.""")

    # 5. Analysis ---------------------------------------------------------------
    md("""## 5. Analyze the Full BEGE paths

The plotting methods return Matplotlib figures. `plot_shapes` shows the
positive and negative shapes, `plot_volatility` the conditional volatility
against absolute innovations, and `plot_fit` the fitted mean and
standardized innovations.""")
    code("""full = results["full"]
full.plot_shapes();""")
    code('full.plot_volatility(units="pp");')
    code('full.plot_fit(units="pp");')
    md("""`plot()` puts every path on one figure. Pass `start` and `end` to focus
on a subsample or `columns` to choose the panels.""")
    code('full.plot(units="pp");')
    md("""The paths are also available as data, indexed by quarter:""")
    code('full.paths[["variance", "skewness", "kurtosis", "p", "n"]].tail().style.format("{:.3f}")')

    # Archived estimates --------------------------------------------------------
    md("""## Compare with the archived research estimates

The `Inflation_Dynamics` project estimated the same models with a
10,000-start search. `fix` evaluates a model at given coefficients, and
`fit(start_params=...)` starts a single local search from them:""")
    code("""rows = {}
for name, result in results.items():
    archived = bg.datasets.archived_parameters(name, "ARX(1,1)")
    rows[name] = {
        "This fit (5 starts)": result.loglikelihood,
        "Archived estimate": result.model.fix(archived).loglikelihood,
        "Fit from archived start": result.model.fit(start_params=archived, cov_type=None).loglikelihood,
    }
pd.DataFrame(rows).T.style.format("{:.3f}")
""")
    md("""The five-start fits match the archived estimate for Constant BEGE,
come within 0.05 of it for Full BEGE and InflationDeflation (above it for
InflationDeflation), and fall about one point short for BadGood. A local
search from an archived estimate returns to it or improves on it slightly.
For a final estimate, raise `n_starts` or compare several seeds.

The archived EGARCH estimate is about four points higher for another
reason. In 1986Q4 its shapes sum to less than one, where the density is
unbounded, and that quarter's innovation lies almost exactly at the spike:""")
    code("""spike = results["egarch"].model.fix(bg.datasets.archived_parameters("egarch", "ARX(1,1)"))
print(f"smallest scaled distance to the spike: {spike.diagnostics['minimum_scaled_gap']:.1e}")
spike.paths.loc[["1986Q3", "1986Q4", "1987Q1"], ["residual", "p", "n", "log_density"]].style.format("{:.3f}")
""")
    md("""A typical quarter contributes a log density near −0.7; 1986Q4
contributes 4.1. A routine search does not end at such a point, which is why
the EGARCH summary above notes a higher value seen during the search.

The research project's reference Full BEGE-GJR fit has an ARX(2,2) mean,
which adds a second inflation lag and lagged SPF. `exog_lags=1` adds the
lagged regressor, and the archived coefficients reproduce the research log
likelihood:""")
    code("""arx22 = bg.BEGE(data, endog="Inflation", exog="SPF", lags=2, exog_lags=1,
                volatility="full", start="1969Q2")
reference = arx22.fix(bg.datasets.archived_parameters("full", "ARX(2,2)"))
print(arx22.equations()[0][1])
print(f"log likelihood {reference.loglikelihood:.5f}, AIC {reference.aic:.3f}, BIC {reference.bic:.3f}")
""")

    # Save ----------------------------------------------------------------------
    md("""## Save the results

Write coefficients, quarterly paths, summaries and diagnostics to an
`inflation-results` folder in the working directory.""")
    code(f"""output = Path("inflation-results")
output.mkdir(exist_ok=True)
for name, result in results.items():
    result.parameter_table.to_csv(output / f"{{name}}_parameters.csv")
    result.paths.to_csv(output / f"{{name}}_paths.csv")
    (output / f"{{name}}_summary.html").write_text(result.summary().as_html())
    (output / f"{{name}}_summary.txt").write_text(str(result.summary()))
    (output / f"{{name}}_diagnostics.json").write_text(json.dumps(result.diagnostics, indent=2))
    figure = result.plot(units="pp")
    figure.savefig(output / f"{{name}}_paths.png", dpi=160)
    plt.close(figure)
comparison.to_csv(output / "comparison.csv")
data[["Inflation", "SPF"]].to_csv(output / "quarterly_inflation.csv", index_label="Date")
summary.to_csv(output / "data_summary.csv", index_label="Statistic")
settings = dict(specifications=names, mean="ARX(1,1)", method="slsqp", n_starts=5,
                seed={SEED}, cov_type="robust", output="inflation-results")
(output / "run.json").write_text(json.dumps(settings, indent=2))
print(f"Saved {{len(results)}} models and {{len(sample)}} quarterly observations.")
""")
    return cells


def build(kernel="python3"):
    cells_ = cells()
    notebook = nbf.v4.new_notebook(
        cells=cells_,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
    )
    target = ROOT / "examples/notebooks/quarterly_inflation.ipynb"
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bege-inflation-") as work:
        client = NotebookClient(
            notebook,
            timeout=900,
            kernel_name=kernel,
            resources={"metadata": {"path": work}},
        )
        client.execute()
        nbf.validate(notebook)
        assert not any(
            o.output_type == "error"
            for c in notebook.cells
            if c.cell_type == "code"
            for o in c.outputs
        )
        saved = ROOT / "examples/results/inflation"
        saved.mkdir(parents=True, exist_ok=True)
        for path in (Path(work) / "inflation-results").iterdir():
            shutil.copy2(path, saved / path.name)
        nbf.write(notebook, target)
    print(f"Executed {sum(c.cell_type == 'code' for c in cells_)} cells: {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", default="python3")
    build(parser.parse_args().kernel)
