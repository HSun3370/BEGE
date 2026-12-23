"""Refresh website result tables and downloadable files from saved example runs."""

from pathlib import Path
import zipfile
import pandas as pd
from render_inflation import render_inflation_page
from build_reference_models import build_reference_models
from render_density import render_density_page, render_recovery_page

ROOT = Path(__file__).resolve().parents[1]


def table(frame):
    rows = [[str(c) for c in frame.columns]]
    for values in frame.itertuples(index=False, name=None):
        rows.append([f"{v:.3f}" if isinstance(v, float) else str(v) for v in values])
    return "\n".join(
        [
            "| " + " | ".join(rows[0]) + " |",
            "| " + " | ".join(["---"] * len(rows[0])) + " |",
        ]
        + ["| " + " | ".join(row) + " |" for row in rows[1:]]
    )


if __name__ == "__main__":
    assets = ROOT / "docs/_static/examples"
    assets.mkdir(parents=True, exist_ok=True)
    for name in ["inflation", "synthetic"]:
        output = ROOT / "examples/results" / name
        with zipfile.ZipFile(
            assets / f"{name}-results.zip", "w", zipfile.ZIP_DEFLATED
        ) as archive:
            for path in sorted(output.iterdir()):
                if path.is_file():
                    archive.write(path, f"{name}/{path.name}")
    build_reference_models()
    render_inflation_page()
    runs = pd.read_csv(ROOT / "examples/results/synthetic/runs.csv")
    groups = (
        runs.groupby(["model", "nobs"], sort=False)
        .agg(Runs=("converged", "size"), Converged=("converged", "sum"))
        .reset_index()
    )
    groups.columns = ["Model", "Observations", "Replications", "Converged"]
    content = (
        """\n## Saved recovery run

The saved experiment uses **200 and 600 observations, two replications per
size and model, 500 burn-in draws, and at most 60 SLSQP iterations** from
one data-based start. The base seed is 20261221. There are 20 fits in total.

"""
        + table(groups)
        + """

[Download all estimates and recovery statistics](../_static/examples/synthetic-results.zip).
The archive includes the true coefficient vectors, each estimate, signed
errors, parameter-specific bias and RMSE, convergence status and run settings.

For example, the table below reports parameter-specific errors for the
constant-shape model. All candidates enter the recovery statistics; no
unsuccessful replication is silently dropped.

"""
    )
    recovery = pd.read_csv(ROOT / "examples/results/synthetic/recovery.csv")
    content += table(
        recovery.loc[
            recovery.model == "constant",
            ["nobs", "parameter", "true", "mean_estimate", "bias", "rmse"],
        ]
    )
    content += """

With only two replications, these numbers are a worked example rather than
evidence of asymptotic recovery. Increase the replication count, sample
sizes and search budget for a substantive Monte Carlo study. Report the
optimizer convergence rate alongside bias and RMSE.
"""
    p = ROOT / "docs/examples/dynamic-recovery.md"
    p.write_text(p.read_text().split("\n## Saved recovery run")[0] + content)

    render_density_page()
    render_recovery_page()
