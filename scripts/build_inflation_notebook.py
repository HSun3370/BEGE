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
SEED = 20261222  # one seed, one optimization per model


def cells():
    """Return the notebook cells, unexecuted."""
    cells = []

    def md(text):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text):
        cells.append(nbf.v4.new_code_cell(text.strip()))

    md("""# 2. Inflation dynamics

This example estimates the five BEGE volatility processes on quarterly US
CPI inflation, 1969Q2 to 2026Q3. The Full BEGE-GJR model is worked through in
full; the other four are compared with it in one table of estimates, one
figure and one table of conditional moments. The
[user manual](../getting-started.md) uses the same data and explains each
step in detail. The data, the executed notebook and every result can be
downloaded at the end of the page.""")

    # 1. Data -------------------------------------------------------------------
    md("""## 1. Data

CPI inflation is the percentage change in seasonally adjusted all-items CPI
between quarter-end months, a quarterly rate (BLS, via
[FRED](https://fred.stlouisfed.org/series/CPIAUCSL)). The predictor is the
median GDP-deflator forecast of the
[Survey of Professional Forecasters](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/survey-of-professional-forecasters),
aligned with the quarter it forecasts. The bundled snapshot is the
2026-10-20 vintage; `presample=True` adds the two quarters before 1969Q2 that
the lags need.""")
    code("""%matplotlib inline
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import bege_current.api as bg

plt.rcParams.update(bg.journal_rc())  # the style of the package's figures
data = bg.datasets.load_quarterly_inflation(presample=True)
sample = data.loc["1969Q2":, ["Inflation", "SPF"]]
summary = bg.describe(sample)
summary.round(3)
""")
    code("""recessions = bg.datasets.nber_recessions()
fig = bg.plot_series(sample, units="pp per quarter", shade=recessions,
                     labels={"Inflation": "CPI inflation", "SPF": "SPF forecast"})
""")
    md("""Inflation is positively skewed and fat-tailed, and its squares are
autocorrelated: the conditional distribution changes over time. Shaded
quarters are NBER recessions.""")

    # 2. Specifications ---------------------------------------------------------
    md(r"""## 2. Five specifications

Every model has the ARX(1) mean
$\pi_t=c+\rho_1\pi_{t-1}+\phi_1\mathrm{SPF}_t+u_t$ and BEGE shocks $u_t$;
they differ in how the good- and bad-environment shapes $p_t$ and $n_t$
evolve ([Volatility dynamics](../models.md)).

| Model | `volatility=` | Shape dynamics | $k$ |
|---|---|---|---:|
| Full BEGE-GJR | `"full"` | both shapes respond to positive and to negative surprises | 13 |
| BEGE-EGARCH | `"egarch"` | log shapes respond to the size and sign of the standardized surprise | 13 |
| BadGood | `"badgood"` | each shape responds to the squared surprise | 11 |
| InflationDeflation | `"inflationdeflation"` | positive surprises move $p_t$, negative ones $n_t$ | 11 |
| Constant | `"constant"` | both shapes fixed | 7 |

BadGood, InflationDeflation and Constant are restrictions of the Full model;
BEGE-EGARCH is not nested in it.""")

    # 3. Estimation -------------------------------------------------------------
    md("""## 3. Estimation

Each model is estimated by one call to `fit`: one optimization from random
starting values drawn with a fixed seed, followed by robust standard errors
([Estimation](../guide/estimate.md)). The likelihood can have several local
maxima, so a study would compare several seeds and keep the best; the
manual shows how.""")
    code(f"""spec = dict(endog="Inflation", exog="SPF", lags=1, start="1969Q2")
names = {{"Full": "full", "EGARCH": "egarch", "BadGood": "badgood",
         "InflationDeflation": "inflationdeflation", "Constant": "constant"}}
results = {{label: bg.BEGE(data, volatility=name, **spec).fit(seed={SEED})
           for label, name in names.items()}}
""")

    # 4. Full model -------------------------------------------------------------
    md("""## 4. The Full BEGE-GJR model

The summary gives the model in equations, the estimates with robust standard
errors, the fit statistics and the distribution of the conditional moments
over the sample.""")
    code("""full = results["Full"]
full.summary()""")
    md(r"""The SPF forecast carries most of the conditional mean ($\phi_1=0.78$).
In the shapes one loading stands out: an inflationary surprise raises the
bad-environment shape ($\phi_n^+=1.08$, standard error 0.17), so the next
quarter's distribution has more variance and more downside risk. The other
loadings are small and imprecise. This search ends at the local maximum that
most seeds reach, $-172.91$; the manual's [Estimation](../guide/estimate.md)
step shows a higher one, $-171.62$, which differs mainly in the dynamics of
the good-environment shape.""")
    code("""fig = full.plot(units="pp", shade=recessions)""")
    md("""The variance peaks in 1974, 1979–80, 2005–06 and 2021–22, after large
inflationary surprises, and the skewness turns negative at the same time:
in the tenth of quarters with the highest variance it lies between −0.76 and
−0.53, while in other quarters it averages zero. High inflation
uncertainty comes with downside risk.""")

    # 5. Comparison -------------------------------------------------------------
    md("""## 5. Comparing the five models

### Estimates

`bg.compare_estimates` sets the estimates side by side, standard errors in
parentheses; the symbols are those of the summaries above. `print` gives
text and `.as_latex()` a table for a paper.""")
    code("""estimates = bg.compare_estimates(results, descriptions=False)
estimates""")
    md(r"""The mean coefficients are similar across models. The shape processes
differ in form but agree on the main fact: surprises raise downside risk.
In the Full model an inflationary surprise raises $n_t$; BadGood, which
cannot tell the sign, puts a large loading on the squared surprise for
$n_t$ (0.69) and a small one for $p_t$; InflationDeflation lets
disinflationary surprises raise $n_t$ ($\phi_n^-=1.02$). BEGE-EGARCH has the
highest log likelihood and the lowest AIC; its standard errors are
withheld because the fit sits next to a density spike (see its summary).
BIC prefers InflationDeflation, and the Constant model is last on every
criterion.""")
    md("""### Conditional moments

`bg.plot_comparison` draws the conditional variance, skewness and kurtosis
of every model in one figure, and `bg.compare_moments` summarizes their
distribution over the sample.""")
    code("""fig = bg.plot_comparison(results, units="pp", shade=recessions)""")
    code("""moments = bg.compare_moments(results)
moments.style.format("{:.2f}")""")
    md("""The variance paths nearly coincide: every model with time-varying shapes
finds the same calm and volatile periods. The models disagree about the
shape of the distribution. Full and BadGood keep the kurtosis between about
4 and 7 and the skewness mostly between −0.8 and 0.6. BEGE-EGARCH and
InflationDeflation have fatter tails (median kurtosis 8 to 9) and mostly
negative skewness (median −0.6). The Constant model has one distribution for
every quarter. Conclusions about the variance are robust to the
specification; conclusions about skewness and tails depend on it.""")

    # Archived estimates --------------------------------------------------------
    md("""## 6. The archived research estimates

The research project estimated the same models with a 10,000-start search.
`fix` evaluates a model at given coefficients, and `fit(start_params=...)`
runs one local search from them:""")
    code("""rows = {}
for label, name in names.items():
    model, archived = results[label].model, bg.datasets.archived_parameters(name, "ARX(1,1)")
    rows[label] = {
        "This fit": results[label].llf,
        "Archived estimate": model.fix(archived).llf,
        "Search from archived": model.fit(start_params=archived, cov_type=None).llf,
    }
pd.DataFrame(rows).T.style.format("{:.3f}")
""")
    md("""For Full, BadGood and the Constant model the archived estimates are higher
than this page's single fits, by 1.3, 2.3 and 1.5, and a local search from
them returns to them or climbs slightly. For InflationDeflation the single
fit is slightly higher than the archive. The archived EGARCH estimate is
about four points higher for another reason: in 1986Q4 its shapes sum to
less than one, where the density is unbounded, and that quarter's shock lies
almost exactly at the spike; a search from it climbs further up the spike.
One fit per model is a first look. A study searches each model over several
seeds, as the manual shows, or starts from the best values known.""")

    # Save ----------------------------------------------------------------------
    md("""## 7. Save the results

Write the coefficients, quarterly paths, summaries and the comparison tables
to an `inflation-results` folder.""")
    code(f"""output = Path("inflation-results")
output.mkdir(exist_ok=True)
for label, name in names.items():
    result = results[label]
    result.parameter_table.to_csv(output / f"{{name}}_parameters.csv")
    result.paths.to_csv(output / f"{{name}}_paths.csv")
    (output / f"{{name}}_summary.html").write_text(result.summary().as_html())
    (output / f"{{name}}_summary.txt").write_text(str(result.summary()))
    (output / f"{{name}}_diagnostics.json").write_text(json.dumps(result.diagnostics, indent=2))
pd.concat({{"Estimate": estimates.estimates, "Std. error": estimates.std_errors}},
          axis=1).to_csv(output / "estimates.csv")
(output / "estimates.tex").write_text(estimates.as_latex())
(output / "estimates.txt").write_text(str(estimates))
estimates.statistics.to_csv(output / "comparison.csv")
moments.to_csv(output / "moments.csv")
fig.savefig(output / "moments_comparison.pdf")
data[["Inflation", "SPF"]].to_csv(output / "quarterly_inflation.csv", index_label="Date")
summary.to_csv(output / "data_summary.csv", index_label="Series")
settings = dict(specifications=list(names.values()), mean="ARX(1,1)", method="slsqp",
                seed={SEED}, cov_type="robust")
(output / "run.json").write_text(json.dumps(settings, indent=2))
print(f"Saved {{len(results)}} models and {{len(sample)}} quarters.")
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
            timeout=3600,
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
