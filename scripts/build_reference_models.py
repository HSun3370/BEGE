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
    """Markdown table with numeric columns right-aligned and true minus signs."""
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return f"{v:.4f}".replace("-", "−")
        return str(v)

    align = ["---:" if pd.api.types.is_numeric_dtype(frame[c]) else "---" for c in frame.columns]
    lines = [
        "| " + " | ".join(map(str, frame.columns)) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(cell(v) for v in row) + " |")
    return "\n".join(lines)


def plot_references(results):
    import matplotlib.pyplot as plt

    from bege_current.graphics.tsaplots import COLORS, journal_style

    titles = [
        r"Panel A: Conditional variance $V_t$",
        r"Panel B: Conditional skewness $S_t$",
        r"Panel C: Conditional kurtosis $K_t$",
    ]
    references = [None, (0.0, "symmetric"), (3.0, "normal")]
    with journal_style():  # save inside the block: fonts are resolved when drawing
        fig, axes = plt.subplots(3, 1, figsize=(6.5, 6.0), sharex=True, layout="constrained")
        for key, color, style in [
            ("full", COLORS["blue"], "-"),
            ("egarch", COLORS["orange"], (0, (5, 2.5))),
        ]:
            paths = results[key].paths
            for ax, column in zip(axes, ["variance", "skewness", "kurtosis"]):
                ax.plot(
                    paths.index.to_timestamp(),
                    paths[column],
                    color=color,
                    linestyle=style,
                    lw=1.0,
                    label=MODELS[key][0],
                )
        for ax, title, reference in zip(axes, titles, references):
            ax.set_title(title)
            if reference:
                level, label = reference
                ax.axhline(level, color=COLORS["observed"], lw=0.7, linestyle=(0, (4, 3)))
                ax.annotate(
                    label,
                    xy=(1, level),
                    xycoords=("axes fraction", "data"),
                    xytext=(4, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=7.5,
                    fontstyle="italic",
                    color=COLORS["muted"],
                    annotation_clip=False,
                )
        axes[0].set_ylabel("(pp)²")
        axes[0].set_ylim(bottom=0)
        low, high = axes[2].get_ylim()
        axes[2].set_ylim(min(low, 3 - 0.06 * (high - 3)), high)  # room below the normal line
        axes[0].legend(loc="upper right", ncols=2)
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
    content = (
        """## Research reference estimates

The research project's own reference fits are the highest saved admissible
log likelihoods within the Full BEGE-GJR family, whose best mean is ARX(2,2),
and within the BEGE-EGARCH family, with the ARX(1,1) mean used above (230
quarters, 2026-10-20 vintage). The package evaluates the saved coefficients
without re-estimating them and reproduces the source log likelihoods to
within $10^{-8}$. The EGARCH reference is the archived estimate of section
6, at the 1986Q4 density spike.

"""
        + table(comparison)
        + """

The download holds both parameter tables with the source standard errors
(sandwich for Full BEGE-GJR, outer-product-of-gradients for BEGE-EGARCH),
the quarterly paths, a figure of their conditional moments and the
provenance of every number.

- [Source Full BEGE estimate](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Full_BEGE/results/best_model.md)
  · [source BEGE-EGARCH estimate](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results/best_model.md)
- [Parameter tables, quarterly paths and provenance (zip)](../_static/reference/inflation-reference-results.zip)
  · [figure of the paths (SVG)](../_static/reference/inflation-reference-paths.svg)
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
