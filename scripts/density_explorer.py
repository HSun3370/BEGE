"""Generate the data of the interactive density explorer on the BEGE density page.

Writes the precomputed densities the browser explorer draws and its include
(docs/_includes/density-explorer.md). The explorer is the only picture of
the density on the website.

Densities with both scales positive are evaluated by the package. A zero
scale switches one component off; the shock is then a centered, scaled
gamma variable, whose density SciPy evaluates (the package requires
positive scales).

    python scripts/density_explorer.py
"""

from itertools import product
from pathlib import Path
import json

import numpy as np
from scipy.stats import gamma

from bege_current.distributions.bege import bege_pdf, bege_moments

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/_static/examples"
CHOICES = {
    "p": [0.6, 1.1, 2.0, 3.0, 50.0],
    "n": [0.6, 1.1, 2.0, 3.0, 50.0],
    "sigma_p": [0.0, 0.15, 0.5, 0.75, 1.0],
    "sigma_n": [0.0, 0.15, 0.5, 0.75, 1.0],
}
# The first preset is the starting view and the target of Reset. The two
# building blocks switch one component off; the four cases have similar
# variances, so they differ in shape only.
PRESETS = [
    {
        "id": "good-shock",
        "group": "Building blocks",
        "label": "Good-environment shock",
        "values": [2, 2, 0.75, 0],
        "description": "σn = 0 switches the bad-environment component off, so u = σp(Gp − p): a centered gamma variable with a long right tail. Choose other values of p to see its skewness 2/√p fall as the shape grows.",
    },
    {
        "id": "bad-shock",
        "group": "Building blocks",
        "label": "Bad-environment shock",
        "values": [2, 2, 0, 0.75],
        "description": "σp = 0 switches the good-environment component off, so u = −σn(Gn − n): the mirror image, with a long left tail and skewness −2/√n.",
    },
    {
        "id": "gaussian",
        "group": "Four characteristic cases",
        "label": "1. Gaussian limit",
        "values": [50, 50, 0.15, 0.15],
        "description": "Large and equal shapes: the density is close to a normal density with the same variance, 2.25.",
    },
    {
        "id": "kurtosis",
        "group": "Four characteristic cases",
        "label": "2. Excess kurtosis",
        "values": [1.1, 1.1, 1, 1],
        "description": "Small but equal shapes: still symmetric, but a sharper peak and fatter tails than the normal density with the same variance.",
    },
    {
        "id": "bad",
        "group": "Four characteristic cases",
        "label": "3. Bad environment",
        "values": [0.6, 3, 0.75, 0.75],
        "description": "A relatively large bad-environment shape n: a long left tail and negative skewness.",
    },
    {
        "id": "good",
        "group": "Four characteristic cases",
        "label": "4. Good environment",
        "values": [3, 0.6, 0.75, 0.75],
        "description": "A relatively large good-environment shape p: a long right tail and positive skewness.",
    },
]


def _key(values):
    return ":".join(f"{v:g}" for v in values)


def _rounded(pdf):
    """Four significant digits; the unbounded point of a shape below one becomes null."""
    return [float(f"{v:.4g}") if np.isfinite(v) else None for v in pdf]


def build_explorer_data():
    grid = np.linspace(-12, 12, 1201)
    curves = {}
    for values in product(*CHOICES.values()):
        if min(values[2:]) == 0:
            continue
        pdf = bege_pdf(grid, *values)
        if not np.isfinite(pdf).all() or np.any(pdf < 0):
            raise ValueError(f"Invalid explorer density at {values}")
        moments = bege_moments(*values)
        curves[_key(values)] = {
            "pdf": _rounded(pdf),
            "moments": {
                k: float(moments[k]) for k in ["variance", "skewness", "kurtosis"]
            },
        }
    # One component alone, keyed by the side, its shape and its scale.
    components = {}
    for side, shapes, scales in [("good", CHOICES["p"], CHOICES["sigma_p"]),
                                 ("bad", CHOICES["n"], CHOICES["sigma_n"])]:
        sign = 1 if side == "good" else -1
        for k, scale in product(shapes, scales):
            if scale == 0:
                continue
            with np.errstate(divide="ignore"):
                pdf = gamma.pdf(sign * grid, a=k, loc=-k * scale, scale=scale)
            if np.any(pdf < 0) or np.isnan(pdf).any():
                raise ValueError(f"Invalid component density at {side}, {k}, {scale}")
            components[f"{side}:{_key([k, scale])}"] = {
                "pdf": _rounded(pdf),
                "moments": {
                    "variance": k * scale**2,
                    "skewness": sign * 2 / np.sqrt(k),
                    "kurtosis": 3 + 6 / k,
                },
            }
    for preset in PRESETS:
        p, n, sigma_p, sigma_n = preset["values"]
        found = (_key(preset["values"]) in curves if min(sigma_p, sigma_n) > 0
                 else f"good:{_key([p, sigma_p])}" in components if sigma_p > 0
                 else f"bad:{_key([n, sigma_n])}" in components)
        if not found:
            raise ValueError(f"Preset {preset['id']} is not on the explorer grid")
    data = {
        "parameters": list(CHOICES),
        "choices": CHOICES,
        "presets": PRESETS,
        "x": grid.round(6).tolist(),
        "curves": curves,
        "components": components,
    }
    target = ASSETS / "density-explorer.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    home_include = ROOT / "docs/_includes/density-explorer.md"
    home_include.parent.mkdir(parents=True, exist_ok=True)
    home_include.write_text(EXPLORER.replace("../_static/", "_static/"))
    print(
        f"Prepared {len(curves)} BEGE densities and {len(components)} single-component"
        " densities for the interactive explorer."
    )


EXPLORER = """Choose a preset or set the four parameter values below; the density and
its moments update together. Every setting describes a mean-zero shock $u$.

```{raw} html
<section class="bege-explorer" data-density-explorer data-source="../_static/examples/density-explorer.json" aria-label="Interactive BEGE density explorer">
  <div class="bege-explorer-presets" role="group" aria-label="Density presets"></div>
  <div class="bege-explorer-parameters"></div>
  <p class="bege-explorer-description">Loading the available density settings…</p>
  <div class="bege-explorer-options">
    <label><input type="checkbox" data-compare checked disabled> Compare with a normal density of the same variance</label>
    <label><input type="checkbox" data-wide disabled> Wider view (−12 to 12)</label>
    <button type="button" data-reset disabled>Reset</button>
  </div>
  <svg class="bege-explorer-chart" viewBox="0 0 840 400" role="img" aria-labelledby="density-explorer-title density-explorer-description">
    <title id="density-explorer-title">BEGE probability density</title>
    <desc id="density-explorer-description">Select a parameter setting to draw its probability density.</desc>
  </svg>
  <div class="bege-explorer-legend"><span class="bege-legend-selected">Selected density</span><span class="bege-legend-baseline">Normal, same variance</span></div>
  <div class="bege-explorer-moments">
    <div><span>Variance</span><strong data-moment="variance">—</strong></div>
    <div><span>Skewness</span><strong data-moment="skewness">—</strong></div>
    <div><span>Kurtosis · normal = 3</span><strong data-moment="kurtosis">—</strong></div>
  </div>
  <p class="bege-explorer-note">The vertical axis rescales with your selection. The curves show a finite part of the unbounded support.</p>
  <p class="bege-explorer-status" role="status" aria-live="polite"></p>
  <details class="bege-explorer-code"><summary>Use these parameters in Python</summary><pre><code></code></pre></details>
  <button type="button" data-download disabled>Download selected density (CSV)</button>
  <noscript><p>Enable JavaScript to draw the density.</p></noscript>
</section>
```
"""


if __name__ == "__main__":
    build_explorer_data()
