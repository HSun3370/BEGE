"""Generate the home page's density figures and the interactive explorer data.

Writes the precomputed densities the browser explorer draws, its include
(docs/_includes/density-explorer.md), and two static figures for the
explorer section: the centered gamma components and four example densities.

    python scripts/density_explorer.py
"""

from itertools import product
from pathlib import Path
import json

import numpy as np
from scipy.stats import gamma, norm

from bege_current.distributions.bege import bege_pdf, bege_moments

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/_static/examples"
CHOICES = {
    "p": [0.6, 1.1, 2.0, 3.0, 50.0],
    "n": [0.6, 1.1, 2.0, 3.0, 50.0],
    "sigma_p": [0.15, 0.5, 0.75, 1.0],
    "sigma_n": [0.15, 0.5, 0.75, 1.0],
}
# The first preset is the baseline every other density is compared with.
# The four cases have similar variances, so they differ in shape only.
PRESETS = [
    {
        "id": "gaussian",
        "label": "1. Gaussian limit",
        "values": [50, 50, 0.15, 0.15],
        "description": "Large and equal shapes: the density is close to a normal density with variance 2.25. It is the baseline for the comparison.",
    },
    {
        "id": "kurtosis",
        "label": "2. Excess kurtosis",
        "values": [1.1, 1.1, 1, 1],
        "description": "Small but equal shapes: still symmetric, with about the same variance, but a sharper peak and fatter tails than the normal density.",
    },
    {
        "id": "bad",
        "label": "3. Bad environment",
        "values": [0.6, 3, 0.75, 0.75],
        "description": "A relatively large bad-environment shape n: a long left tail and negative skewness.",
    },
    {
        "id": "good",
        "label": "4. Good environment",
        "values": [3, 0.6, 0.75, 0.75],
        "description": "A relatively large good-environment shape p: a long right tail and positive skewness.",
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
            "pdf": [float(f"{v:.4g}") for v in pdf],
            "moments": {
                k: float(moments[k]) for k in ["variance", "skewness", "kurtosis"]
            },
        }
    for preset in PRESETS:
        if ":".join(f"{v:g}" for v in preset["values"]) not in curves:
            raise ValueError(f"Preset {preset['id']} is not on the explorer grid")
    data = {
        "parameters": list(CHOICES),
        "choices": CHOICES,
        "presets": PRESETS,
        "x": grid.round(6).tolist(),
        "curves": curves,
    }
    target = ASSETS / "density-explorer.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    home_include = ROOT / "docs/_includes/density-explorer.md"
    home_include.parent.mkdir(parents=True, exist_ok=True)
    home_include.write_text(EXPLORER.replace("../_static/", "_static/"))
    print(
        f"Prepared {len(curves)} evaluated PDF settings for the interactive explorer."
    )


def build_figures():
    """The centered gamma components and the four example densities."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from bege_current.graphics.tsaplots import COLORS, _style

    blues = ["#bcd7f6", "#86b7ee", "#4f97e6", "#257de0", "#0d3f7a"]
    oranges = ["#fbd2bd", "#f8ab84", "#f47230", "#c2501a", "#7a300d"]
    shapes = [1, 2, 3, 5, 10]
    with plt.rc_context(_style()):
        x = np.linspace(-8, 8, 1601)
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3), layout="constrained", sharey=True)
        panels = [
            (axes[0], r"Bad-environment shock $-(G_n-n)$", "n", oranges, -1),
            (axes[1], r"Good-environment shock $G_p-p$", "p", blues, 1),
        ]
        for ax, title, name, colors, sign in panels:
            for k, color in zip(shapes, colors):
                y = gamma.pdf(sign * x + k, k)
                ax.plot(x, np.minimum(y, 1.05), color=color, lw=1.6, label=f"${name}={k}$")
            ax.set(xlim=(-8, 8), ylim=(0, 1.05), xlabel="Value of the centered shock")
            ax.set_title(title, loc="left")
            ax.legend(frameon=False, loc="upper left" if sign > 0 else "upper right")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color=COLORS["grid"])
        axes[0].set_ylabel("Density")
        fig.savefig(ASSETS / "bege-components.png", dpi=160)
        plt.close(fig)

        u = np.linspace(-6, 6, 1201)
        fig, axes = plt.subplots(2, 2, figsize=(9.5, 5.8), layout="constrained",
                                 sharex=True, sharey=True)
        for ax, preset in zip(axes.ravel(), PRESETS):
            p, n, sp, sn = preset["values"]
            m = bege_moments(p, n, sp, sn)
            ax.plot(u, norm.pdf(u, scale=np.sqrt(m["variance"])), color=COLORS["muted"],
                    lw=1.1, ls=(0, (6, 4)), label="Normal, same variance")
            ax.plot(u, bege_pdf(u, p, n, sp, sn), color=COLORS["blue"], lw=1.8, label="BEGE")
            ax.set_title(preset["label"], loc="left")
            ax.text(0.02, 0.97,
                    f"$p={p:g}$,  $n={n:g}$\n$\\sigma_p={sp:g}$,  $\\sigma_n={sn:g}$\n\n"
                    f"skewness {m['skewness']:+.2f}\nkurtosis {m['kurtosis']:.2f}".replace("-", "−"),
                    transform=ax.transAxes, va="top", fontsize=8, color=COLORS["muted"],
                    linespacing=1.4)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color=COLORS["grid"])
        for ax in axes[1]:
            ax.set_xlabel("Shock $u$")
        for ax in axes[:, 0]:
            ax.set_ylabel("Density")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles[::-1], labels[::-1], loc="outside lower center", ncols=2, frameon=False)
        fig.savefig(ASSETS / "bege-examples.png", dpi=160)
        plt.close(fig)
    print("Wrote the component and example figures.")


EXPLORER = """Click one of the four cases, or choose the four parameter values below. The
density and its moments update together, and the dashed curve is the
Gaussian limit for comparison. Every setting describes a mean-zero shock $u$.

```{raw} html
<section class="bege-explorer" data-density-explorer data-source="../_static/examples/density-explorer.json" aria-label="Interactive BEGE density explorer">
  <div class="bege-explorer-presets" role="group" aria-label="Density presets"></div>
  <div class="bege-explorer-parameters"></div>
  <p class="bege-explorer-description">Loading the available density settings…</p>
  <div class="bege-explorer-options">
    <label><input type="checkbox" data-compare checked disabled> Compare with the Gaussian limit</label>
    <label><input type="checkbox" data-wide disabled> Wider view (−12 to 12)</label>
    <button type="button" data-reset disabled>Reset</button>
  </div>
  <svg class="bege-explorer-chart" viewBox="0 0 840 400" role="img" aria-labelledby="density-explorer-title density-explorer-description">
    <title id="density-explorer-title">BEGE probability density</title>
    <desc id="density-explorer-description">Select a parameter setting to draw its probability density.</desc>
  </svg>
  <div class="bege-explorer-legend"><span class="bege-legend-selected">Selected density</span><span class="bege-legend-baseline">Gaussian limit</span></div>
  <div class="bege-explorer-moments">
    <div><span>Variance</span><strong data-moment="variance">—</strong></div>
    <div><span>Skewness</span><strong data-moment="skewness">—</strong></div>
    <div><span>Kurtosis · normal = 3</span><strong data-moment="kurtosis">—</strong></div>
  </div>
  <p class="bege-explorer-note">The vertical axis rescales with your selection. The curves show a finite part of the unbounded support.</p>
  <p class="bege-explorer-status" role="status" aria-live="polite"></p>
  <details class="bege-explorer-code"><summary>Use these parameters in Python</summary><pre><code></code></pre></details>
  <button type="button" data-download disabled>Download selected density (CSV)</button>
  <noscript><p>Enable JavaScript to use the buttons; the figures above show the four cases.</p></noscript>
</section>
```
"""


if __name__ == "__main__":
    build_explorer_data()
    build_figures()
