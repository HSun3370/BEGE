"""Render executed density/recovery notebooks and package their reproducible outputs."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from notebook_site import render_notebook
from density_explorer import insert_explorer

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/_static/examples"


def render_density_page():
    ASSETS.mkdir(parents=True, exist_ok=True)
    render_notebook(
        ROOT / "examples/notebooks/bege_density.ipynb",
        ROOT / "docs/examples/density.md",
        "bege-density",
        """## Continue and download

- [Large-sample parameter recovery](synthetic.md)
- [Executed density notebook](../_static/examples/bege-density.ipynb)
- [Simulated observations and MLE estimates](../_static/examples/density-results.zip)
- [How the density is evaluated](../density.md)
""",
    )
    insert_explorer(ROOT / "docs/examples/density.md")
    with ZipFile(ASSETS / "density-results.zip", "w", ZIP_DEFLATED) as archive:
        for path in sorted((ROOT / "examples/results/density").iterdir()):
            if path.is_file():
                archive.write(path, "density-example/" + path.name)


def render_recovery_page():
    ASSETS.mkdir(parents=True, exist_ok=True)
    render_notebook(
        ROOT / "examples/notebooks/parameter_recovery.ipynb",
        ROOT / "docs/examples/synthetic.md",
        "parameter-recovery",
        """## Downloads and related examples

- [Reproducibility bundle: notebook, script, estimates and diagnostics](../_static/examples/parameter-recovery-bundle.zip)
- [Executed recovery notebook](../_static/examples/parameter-recovery.ipynb)
- {download}`Study script <../../examples/density_recovery.py>`
- [Plot the PDF, draw a sample and estimate the parameters](density.md)
- [Dynamic GARCH specifications: separate simulation exercise](dynamic-recovery.md)
""",
    )
    with ZipFile(
        ASSETS / "parameter-recovery-bundle.zip", "w", ZIP_DEFLATED
    ) as archive:
        archive.write(
            ROOT / "examples/notebooks/parameter_recovery.ipynb",
            "parameter_recovery.ipynb",
        )
        archive.write(ROOT / "examples/density_recovery.py", "density_recovery.py")
        for path in sorted((ROOT / "examples/results/density_recovery").iterdir()):
            if path.is_file():
                archive.write(path, "density-recovery/" + path.name)
        archive.writestr(
            "README.txt",
            "Install bege-current from this project with plots and performance extras.\nOpen parameter_recovery.ipynb in this directory. The default uses saved results.\nSet RUN_STUDY=True in the notebook to rerun all 25 fits.\n",
        )


if __name__ == "__main__":
    render_density_page()
    render_recovery_page()
