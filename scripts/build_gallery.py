"""Write the thumbnails of the Examples gallery (docs/examples/index.md).

Each thumbnail is the first figure of a named cell in an executed example
notebook, so re-executing a notebook refreshes its thumbnail. A missing cell
or figure stops the build rather than leaving a broken image.

    python scripts/build_gallery.py
"""

import base64
import io
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/_static/examples"

# thumbnail name: (executed notebook, text that identifies the figure cell)
GALLERY = {
    "synthetic-iid": ("synthetic_iid.ipynb", 'label="Estimated density"'),
    "synthetic-gjr": ("synthetic_gjr.ipynb", '["p", "n", "volatility"]'),
    "inflation": ("quarterly_inflation.ipynb", "full.plot_volatility("),
}


def figure(notebook, marker):
    cells = json.loads((ROOT / "examples/notebooks" / notebook).read_text())["cells"]
    for cell in cells:
        if cell["cell_type"] == "code" and marker in "".join(cell["source"]):
            for output in cell.get("outputs", []):
                if "image/png" in output.get("data", {}):
                    return base64.b64decode("".join(output["data"]["image/png"]))
    raise ValueError(f"No figure in the cell of {notebook} containing {marker!r}")


def build_gallery(width=720):
    ASSETS.mkdir(parents=True, exist_ok=True)
    for name, (notebook, marker) in GALLERY.items():
        image = Image.open(io.BytesIO(figure(notebook, marker))).convert("RGB")
        if image.width > width:
            image = image.resize((width, round(image.height * width / image.width)), Image.LANCZOS)
        image.save(ASSETS / f"gallery-{name}.png", optimize=True)
    print(f"Wrote {len(GALLERY)} gallery thumbnails.")


if __name__ == "__main__":
    build_gallery()
