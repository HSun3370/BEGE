"""Refresh the inflation website from the executed notebook."""

from pathlib import Path
import shutil
from notebook_site import render_notebook

ROOT = Path(__file__).resolve().parents[1]


def render_inflation_page():
    assets = ROOT / "docs/_static/examples"
    assets.mkdir(parents=True, exist_ok=True)
    for original, target in [
        ("quarterly_inflation.csv", "quarterly-inflation.csv"),
        ("data_summary.csv", "quarterly-inflation-summary.csv"),
    ]:
        shutil.copy2(ROOT / "examples/results/inflation" / original, assets / target)
    render_notebook(
        ROOT / "examples/notebooks/quarterly_inflation.ipynb",
        ROOT / "docs/examples/inflation.md",
        "quarterly-inflation",
        DOWNLOADS,
    )


DOWNLOADS = "```{include} ../_includes/inflation-reference.md\n```\n\n## Downloads\n\n- [Executed Jupyter notebook](../_static/examples/quarterly-inflation.ipynb)\n- [Quarterly inflation data](../_static/examples/quarterly-inflation.csv)\n- [Descriptive statistics](../_static/examples/quarterly-inflation-summary.csv)\n- [All estimation results and paths](../_static/examples/inflation-results.zip)\n- {download}`Command-line estimation script <../../examples/quarterly_inflation.py>`\n\nThe page follows the code-and-output presentation of the\n[statsmodels worked examples](https://www.statsmodels.org/stable/examples/notebooks/generated/markov_autoregression.html).\nAll data, estimates and figures shown here come from the BEGE notebook.\n"

if __name__ == "__main__":
    render_inflation_page()
