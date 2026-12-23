"""Build the teaching-page inflation references from saved research estimates.

No optimization is performed. Source rows are versioned beside the generated
outputs so the page can be rebuilt without the Inflation_Dynamics checkout.
"""

from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import json
import shutil

import numpy as np
import pandas as pd

from bege_current.datasets import inflation_model, load_quarterly_inflation

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "examples/results/inflation_reference"
ASSETS = ROOT / "docs/_static/reference"
SOURCES = OUTPUT / "sources"
MODELS = {
    "full": ("Full BEGE-GJR", "Full_BEGE", "Full BEGE"),
    "egarch": ("BEGE-EGARCH", "BEGE_EGARCH", "BEGE-EGARCH"),
}
SYMBOLS = {
    "c": "c",
    "rho_1": r"\rho_1",
    "rho_2": r"\rho_2",
    "phi_1": r"\phi_1",
    "phi_2": r"\phi_2",
    "p0": "p_0",
    "n0": "n_0",
    "rho_p": r"\rho_p",
    "rho_n": r"\rho_n",
    "phi_p_plus": r"\phi_p^+",
    "phi_p_minus": r"\phi_p^-",
    "phi_n_plus": r"\phi_n^+",
    "phi_n_minus": r"\phi_n^-",
    "sigma_p": r"\sigma_p",
    "sigma_n": r"\sigma_n",
    "omega_p": r"\omega_p",
    "omega_n": r"\omega_n",
    "beta_p": r"\beta_p",
    "beta_n": r"\beta_n",
    "alpha_p": r"\alpha_p",
    "alpha_n": r"\alpha_n",
    "gamma_p": r"\gamma_p",
    "gamma_n": r"\gamma_n",
}


def table(frame):
    lines = [
        "| " + " | ".join(map(str, frame.columns)) + " |",
        "| " + " | ".join(["---"] * len(frame.columns)) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append(
            "| "
            + " | ".join(
                f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v)
                for v in row
            )
            + " |"
        )
    return "\n".join(lines)


def plot_references(results):
    import matplotlib.pyplot as plt
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
    from matplotlib.ticker import MaxNLocator

    with plt.rc_context(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "text.color": "#253c45",
            "axes.labelcolor": "#526b72",
        }
    ):
        fig, axes = plt.subplots(
            3, 1, figsize=(10, 8), sharex=True, layout="constrained"
        )
        for key, color, style in [
            ("full", "#17656b", "-"),
            ("egarch", "#c47732", "--"),
        ]:
            paths = results[key].paths
            for ax, column in zip(axes, ["variance", "skewness", "kurtosis"]):
                ax.plot(
                    paths.index.to_timestamp(),
                    paths[column],
                    color=color,
                    linestyle=style,
                    lw=1.35,
                    label=MODELS[key][0],
                )
        for ax, label in zip(
            axes,
            [
                "Conditional variance (pp²)",
                "Conditional skewness",
                "Conditional kurtosis",
            ],
        ):
            ax.set_title(label, loc="left", fontsize=11, pad=10)
            ax.grid(axis="y", color="#e5ebec", lw=0.7)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, colors="#526b72")
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.margins(x=0.01, y=0.12)
        axes[0].set_ylim(bottom=0)
        axes[0].legend(frameon=False, ncols=2, loc="upper right")
        axes[1].axhline(0, color="#839197", lw=0.9, linestyle=":")
        axes[2].axhline(3, color="#839197", lw=0.9, linestyle=":", label="Normal = 3")
        axes[2].legend(frameon=False, loc="upper right", fontsize=9)
        locator = AutoDateLocator(minticks=4, maxticks=7)
        axes[2].xaxis.set_major_locator(locator)
        axes[2].xaxis.set_major_formatter(ConciseDateFormatter(locator))
        fig.suptitle(
            "Quarterly inflation · selected research estimates\n1969Q2–2026Q3 · 230 observations",
            x=0.02,
            ha="left",
            fontsize=13,
        )
        fig.supxlabel("Quarter", fontsize=10)
        fig.savefig(ASSETS / "inflation-reference-paths.svg")
        fig.savefig(ASSETS / "inflation-reference-paths.png", dpi=170)
        plt.close(fig)


def build_reference_models():
    ASSETS.mkdir(parents=True, exist_ok=True)
    results, metrics, metadata, parameters = {}, [], {}, {}
    selection = pd.read_csv(SOURCES / "all_combinations.csv")
    vintage = json.loads((SOURCES / "data_vintage.json").read_text())
    data = load_quarterly_inflation()
    assert len(data) == vintage["quarterly"]["nobs"] == 230
    assert str(data.index[0]) == vintage["quarterly"]["start"]
    assert str(data.index[-1]) == vintage["quarterly"]["end"]
    for key, (label, folder, selection_label) in MODELS.items():
        source = SOURCES / f"{key}_best.csv"
        frame = pd.read_csv(source)
        assert len(frame) == 1
        row = frame.iloc[0]
        for flag in [
            "success",
            "selection_bounds_ok",
            "selection_constraints_ok",
            "selection_mean_stationary",
            "selection_eligible",
        ]:
            assert bool(row[flag]), (key, flag)
        model = inflation_model(key, row.mean_type)
        values = {name: float(row["param_" + name]) for name in model.parameter_names}
        result = model.fix(values)
        assert np.isfinite(result.paths.to_numpy()).all()
        assert (result.paths[["p", "n", "variance"]].to_numpy() > 0).all()
        np.testing.assert_allclose(result.loglikelihood, row.loglik, rtol=0, atol=1e-8)
        family = selection.loc[selection.specification == selection_label]
        np.testing.assert_allclose(family.loglik.max(), row.loglik, rtol=0, atol=1e-8)
        k = len(model.parameter_names)
        np.testing.assert_allclose(
            [2 * k - 2 * row.loglik, k * np.log(result.nobs) - 2 * row.loglik],
            [row.AIC, row.BIC],
            rtol=0,
            atol=1e-8,
        )
        results[key] = result
        metrics.append(
            {
                "Model": label,
                "Mean": row.mean_type,
                "Parameters": k,
                "Log likelihood": float(row.loglik),
                "AIC": float(row.AIC),
                "BIC": float(row.BIC),
            }
        )
        params = pd.DataFrame(
            {
                "Parameter": [f"${SYMBOLS[name]}$" for name in model.parameter_names],
                "Estimate": [values[name] for name in model.parameter_names],
                "Source std. error": [
                    float(row["se_" + name]) for name in model.parameter_names
                ],
            }
        )
        parameters[key] = params
        params.assign(name=model.parameter_names).to_csv(
            OUTPUT / f"{key}_parameters.csv", index=False
        )
        result.paths.to_csv(OUTPUT / f"{key}_paths.csv")
        metadata[key] = {
            "label": label,
            "mean": row.mean_type,
            "source": f"BEGE_GARCH/{folder}/results/best_loglik_with_se.csv",
            "source_sha256": sha256(source.read_bytes()).hexdigest(),
            "seed": int(row.seed),
            "draw": int(row.draw),
            "source_loglik": float(row.loglik),
            "reevaluated_loglik": result.loglikelihood,
            "absolute_loglik_difference": abs(result.loglikelihood - row.loglik),
            "standard_error_method": row.se_method,
            "source_hessian_ridge": float(row.se_hessian_ridge),
            "source_opg_ridge": None
            if pd.isna(row.se_opg_ridge)
            else float(row.se_opg_ridge),
            "source_admissible": True,
            "parameters": values,
        }
    comparison = pd.DataFrame(metrics)
    comparison.to_csv(OUTPUT / "comparison.csv", index=False)
    quantiles = []
    for key, result in results.items():
        for column, label in [
            ("variance", "Variance (pp²)"),
            ("skewness", "Skewness"),
            ("kurtosis", "Kurtosis (normal = 3)"),
        ]:
            q = result.paths[column].quantile([0.05, 0.5, 0.95])
            quantiles.append(
                {
                    "Model": MODELS[key][0],
                    "Moment": label,
                    "5%": q.iloc[0],
                    "Median": q.iloc[1],
                    "95%": q.iloc[2],
                }
            )
    quantiles = pd.DataFrame(quantiles)
    quantiles.to_csv(OUTPUT / "moment_quantiles.csv", index=False)
    manifest = {
        "data_vintage": vintage["vintage"],
        "sample": vintage["quarterly"],
        "selection": "Highest saved admissible log likelihood within each of Full BEGE and BEGE-EGARCH",
        "source_repository": "https://github.com/HSun3370/Inflation_Dynamics",
        "new_estimation_performed": False,
        "models": metadata,
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    plot_references(results)
    a, e = metadata["full"]["parameters"], metadata["egarch"]["parameters"]
    content = (
        """## Selected quarterly inflation estimates

These are the **saved likelihood-best admissible estimates within each of
the Full BEGE-GJR and BEGE-EGARCH families** in `Inflation_Dynamics`.
Both use **230 quarters, 1969Q2–2026Q3**, from the **2026-10-20 vintage**.
Inflation is the quarter-end CPI percentage change, without annualization.
SPF is a GDP-deflator forecast used as a predictor of CPI inflation.
The source search's selection checks include convergence, parameter bounds,
mean stationarity, and finite positive shape and variance paths.

Here “best” refers to that recorded within-family likelihood selection.
It does not assert a global maximum or select the winner under every
information criterion. These are reference estimates from the research
search, rather than the short estimation run in the later tutorial.

"""
        + table(comparison)
        + rf"""

Among these two selected fits, BEGE-EGARCH improves log likelihood by
**{metadata["egarch"]["source_loglik"] - metadata["full"]["source_loglik"]:.4f}** while using two fewer parameters;
its AIC and BIC are both lower. The means differ, so this comparison concerns
complete mean-and-shape models, not an isolated test of the volatility update.
The source project's [broader selection table](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/model_selection/README.md)
includes additional restrictions and shows that AIC and BIC can select
different models.

### Full BEGE-GJR: estimates and interpretation

The selected mean is ARX(2,2):

$$\hat\pi_t={a["c"]:.4f}+{a["rho_1"]:.4f}\pi_{{t-1}}+{a["rho_2"]:.4f}\pi_{{t-2}}
+{a["phi_1"]:.4f}SPF_{{t-1}}+{a["phi_2"]:.4f}SPF_{{t-2}}.$$

"""
        + table(parameters["full"])
        + rf"""

The positive shape has substantial direct persistence, $\rho_p={a["rho_p"]:.4f}$.
The negative shape's direct persistence is lower, $\rho_n={a["rho_n"]:.4f}$,
but its response to a positive squared surprise is large:
$\phi_n^+={a["phi_n_plus"]:.4f}$ compared with $\phi_n^-={a["phi_n_minus"]:.4f}$.
A positive inflation surprise can therefore increase the next period's
negative-component variance. The positive shape responds more strongly to
negative surprises than to equally sized positive surprises. Both components
must be followed together to determine the resulting skewness.

The table reproduces the source's **sandwich standard errors** (reported
Hessian regularization $10^{{-8}}$). These are archived uncertainty estimates,
not standard errors newly computed by the package.

### BEGE-EGARCH: estimates and interpretation

The selected mean is ARX(1,1):

$$\hat\pi_t={e["c"]:.4f}+{e["rho_1"]:.4f}\pi_{{t-1}}+{e["phi_1"]:.4f}SPF_{{t-1}}.$$

"""
        + table(parameters["egarch"])
        + rf"""

Holding lagged inflation fixed, a one-percentage-point increase in the SPF
predictor is associated with a {e["phi_1"]:.4f}-percentage-point increase in the
fitted conditional mean. This is a fitted association, not a causal effect.

The positive log shape is more persistent than the negative log shape
($\beta_p={e["beta_p"]:.4f}$ versus $\beta_n={e["beta_n"]:.4f}$).
Its sign response, $\gamma_p={e["gamma_p"]:.4f}$, is much larger than its
magnitude response, $\alpha_p={e["alpha_p"]:.4f}$.
For the negative shape, $\alpha_n={e["alpha_n"]:.4f}>|\gamma_n|={abs(e["gamma_n"]):.4f}$:
larger standardized surprises in either direction raise its log shape
relative to a zero surprise at the same lagged state.

The source reports **OPG-inverse fallback standard errors** for this model
(OPG means outer product of gradients)
(with reported OPG regularization $10^{{-8}}$). The differing covariance
methods should be kept in mind when reading the two parameter tables.

### What the conditional paths show

```{{image}} _static/reference/inflation-reference-paths.svg
:alt: Conditional variance, skewness and kurtosis for the selected quarterly Full BEGE-GJR and BEGE-EGARCH research estimates.
:width: 100%
```

The two models allow uncertainty and tail asymmetry to change together.
The table below summarizes the plotted paths across dates; the 5% and 95%
columns are **time-series quantiles, not confidence intervals**.

"""
        + table(quantiles)
        + """

The GJR reference has median skewness **0.5824**, while the EGARCH reference
is closer to symmetry at its median (**0.0332**) and reaches more negative
skewness in its lower tail of dates. Both switch skewness sign within the
sample. Median kurtosis exceeds 6 in both fits, well above the normal
benchmark of 3. These are standardized skewness and kurtosis, computed from
the filtered shapes; the source's third- and fourth-cumulant tables are
unstandardized and should not be read as these moments.

### Reproducibility and sources

The package evaluates the saved coefficients without re-estimating them.
Both log likelihoods reproduce the source values to within $10^{-8}$.
Figures use full-precision coefficients; table entries are rounded to four
decimal places. The source rows identify GJR seed **10**, draw **27**, and
EGARCH seed **9**, draw **35**.

- [Source Full BEGE estimate](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Full_BEGE/results/best_model.md)
- [Source BEGE-EGARCH estimate](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results/best_model.md)
- [Download source rows, parameter tables, quarterly paths and provenance](_static/reference/inflation-reference-results.zip)
- [Download the path figure as SVG](_static/reference/inflation-reference-paths.svg)

Continue to the [inflation estimation tutorial](examples/inflation.md), which
starts with the data, demonstrates the fitting workflow, and returns to
these research benchmarks after the initial estimation exercise.
"""
    )
    include = ROOT / "docs/_includes/inflation-reference.md"
    include.parent.mkdir(parents=True, exist_ok=True)
    include.write_text(content)
    for name in ["comparison.csv", "moment_quantiles.csv", "manifest.json"]:
        shutil.copy2(OUTPUT / name, ASSETS / name)
    with ZipFile(
        ASSETS / "inflation-reference-results.zip", "w", ZIP_DEFLATED
    ) as archive:
        for path in sorted(OUTPUT.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(OUTPUT))
    print(
        "Verified and rendered both saved inflation references (no new optimization)."
    )


if __name__ == "__main__":
    build_reference_models()
