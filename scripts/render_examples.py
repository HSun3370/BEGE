"""Refresh the example pages and their downloads from saved notebooks and results.

Renders 1. Synthetic data (iid BEGE and Full BEGE-GJR, with their notebook
bundles), 2. Inflation dynamics (with its reference models and result
archive) and the thumbnails of the Examples gallery. Run it after ``build_synthetic_notebooks.py`` or
``build_inflation_notebook.py``; it does not estimate anything.
"""

import zipfile
from pathlib import Path

from build_gallery import build_gallery
from build_reference_models import build_reference_models
from build_synthetic_notebooks import render as render_synthetic_pages
from render_inflation import render_inflation_page

ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    assets = ROOT / "docs/_static/examples"
    assets.mkdir(parents=True, exist_ok=True)
    output = ROOT / "examples/results/inflation"
    with zipfile.ZipFile(
        assets / "inflation-results.zip", "w", zipfile.ZIP_DEFLATED
    ) as archive:
        for path in sorted(output.iterdir()):
            if path.is_file():
                archive.write(path, f"inflation/{path.name}")
    build_reference_models()
    render_inflation_page()
    render_synthetic_pages()
    build_gallery()
