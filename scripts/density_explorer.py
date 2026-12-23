"""Generate the available PDF settings for the browser-based density explorer."""

from itertools import product
from pathlib import Path
import json
import numpy as np
from bege_current.distributions.bege import bege_pdf, bege_moments

ROOT = Path(__file__).resolve().parents[1]
CHOICES = {
    "p": [1.1, 1.5, 2.0, 5.0],
    "n": [1.1, 1.5, 2.0, 5.0],
    "sigma_p": [0.25, 0.5, 0.75, 1.0],
    "sigma_n": [0.25, 0.5, 0.75, 1.25],
}
PRESETS = [
    {
        "id": "baseline",
        "label": "Baseline",
        "values": [2, 1.5, 0.5, 0.75],
        "description": "The baseline from the notebook: a centered distribution with modest negative skewness.",
    },
    {
        "id": "symmetric",
        "label": "Symmetric",
        "values": [2, 2, 0.5, 0.5],
        "description": "Matching shapes and scales give equal upside and downside tails.",
    },
    {
        "id": "right",
        "label": "Right-skewed",
        "values": [2, 2, 0.75, 0.25],
        "description": "A larger positive-shock scale gives a longer right tail, while the mean remains zero.",
    },
    {
        "id": "left",
        "label": "Left-skewed",
        "values": [2, 2, 0.25, 0.75],
        "description": "A larger negative-shock scale gives a longer left tail, while the mean remains zero.",
    },
    {
        "id": "wide",
        "label": "Higher variance",
        "values": [5, 5, 1, 1.25],
        "description": "Larger shapes and scales spread probability over a wider range. Try the wider view to inspect the tails.",
    },
    {
        "id": "sharp",
        "label": "Sharper peak",
        "values": [1.1, 1.1, 0.25, 0.25],
        "description": "Small, equal scales concentrate this symmetric density close to zero.",
    },
]


def build_explorer_data():
    grid = np.linspace(-12, 12, 1201)
    curves = {}
    for values in product(*CHOICES.values()):
        pdf = bege_pdf(grid, *values)
        if not np.isfinite(pdf).all() or np.any(pdf < 0):
            raise ValueError(f"Invalid explorer density at {values}")
        moments = bege_moments(*values)
        curves[":".join(f"{v:g}" for v in values)] = {
            "pdf": [float(f"{v:.9g}") for v in pdf],
            "moments": {
                k: float(moments[k]) for k in ["variance", "skewness", "kurtosis"]
            },
        }
    data = {
        "parameters": list(CHOICES),
        "choices": CHOICES,
        "presets": PRESETS,
        "x": grid.round(6).tolist(),
        "curves": curves,
    }
    target = ROOT / "docs/_static/examples/density-explorer.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    home_include = ROOT / "docs/_includes/density-explorer.md"
    home_include.parent.mkdir(parents=True, exist_ok=True)
    home_include.write_text(EXPLORER.replace("../_static/", "_static/"))
    print(
        f"Prepared {len(curves)} evaluated PDF settings for the interactive explorer."
    )


def insert_explorer(page):
    build_explorer_data()
    page = Path(page)
    source = page.read_text()
    marker = "## The four parameters"
    assert source.count(marker) == 1
    source = source.replace(marker, EXPLORER + "\n" + marker, 1)
    page.write_text(source)


EXPLORER = """## Interactive PDF explorer

Click a preset, or choose the four parameter values below. The PDF and its
moments update together. All settings describe a mean-zero innovation.

```{raw} html
<section class="bege-explorer" data-density-explorer data-source="../_static/examples/density-explorer.json" aria-label="Interactive BEGE density explorer">
  <div class="bege-explorer-presets" role="group" aria-label="Density presets"></div>
  <div class="bege-explorer-parameters"></div>
  <p class="bege-explorer-description">Loading the available density settings…</p>
  <div class="bege-explorer-options">
    <label><input type="checkbox" data-compare checked disabled> Compare with baseline</label>
    <label><input type="checkbox" data-wide disabled> Wider view (−12 to 12)</label>
    <button type="button" data-reset disabled>Reset</button>
  </div>
  <svg class="bege-explorer-chart" viewBox="0 0 840 400" role="img" aria-labelledby="density-explorer-title density-explorer-description">
    <title id="density-explorer-title">BEGE probability density</title>
    <desc id="density-explorer-description">Select a parameter setting to draw its probability density.</desc>
  </svg>
  <div class="bege-explorer-legend"><span class="bege-legend-selected">Selected PDF</span><span class="bege-legend-baseline">Baseline PDF</span></div>
  <div class="bege-explorer-moments">
    <div><span>Variance</span><strong data-moment="variance">—</strong></div>
    <div><span>Skewness</span><strong data-moment="skewness">—</strong></div>
    <div><span>Kurtosis · normal = 3</span><strong data-moment="kurtosis">—</strong></div>
  </div>
  <p class="bege-explorer-note">The vertical axis rescales with your selection. Curves use the original units and show a finite part of the unbounded support.</p>
  <p class="bege-explorer-status" role="status" aria-live="polite"></p>
  <details class="bege-explorer-code"><summary>Use these parameters in Python</summary><pre><code></code></pre></details>
  <button type="button" data-download disabled>Download selected PDF (CSV)</button>
  <noscript><p>Enable JavaScript to use the buttons, or follow the worked examples and PDF plots below.</p></noscript>
</section>
```
"""
