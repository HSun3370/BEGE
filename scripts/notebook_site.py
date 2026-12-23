"""Render executed notebook cells and their actual outputs for Sphinx."""

from pathlib import Path
import base64
import html
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]


def raw_html(value):
    return "\n```{raw} html\n" + value + "\n```\n"


def clear_images(slug):
    """Delete a notebook's previously rendered figures, so none go stale."""
    for old in (ROOT / "docs/_static/examples").glob(f"{slug}-notebook-*.png"):
        old.unlink()


def render_notebook(source, target, slug, downloads="", page=None, prefix="../"):
    """Write the executed cells of a notebook as a MyST page.

    With ``page``, only cells whose metadata ``page`` matches are written,
    so one executed notebook can supply several pages. ``prefix`` is the
    relative path from the target page to the documentation root.
    """
    source = Path(source)
    notebook = json.loads(source.read_text())
    assets = ROOT / "docs/_static/examples"
    assets.mkdir(parents=True, exist_ok=True)
    if page is None:
        clear_images(slug)
    shutil.copy2(source, assets / f"{slug}.ipynb")
    chunks = []
    count = 0
    for cell in notebook["cells"]:
        if page is not None and cell.get("metadata", {}).get("page") != page:
            continue
        text = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            chunks.append(text + "\n")
            continue
        if cell["cell_type"] != "code":
            continue
        count += 1
        execution = cell["execution_count"]
        if execution is None:
            raise ValueError("The website requires an executed notebook")
        chunks.append(":::::{container} bege-nb-cell\n")
        chunks.append(raw_html(f'<div class="bege-nb-prompt">In [{execution}]:</div>'))
        chunks.append("```python\n" + text + "\n```\n")
        for i, output in enumerate(cell.get("outputs", [])):
            if output["output_type"] == "error":
                raise ValueError("Notebook contains a failed cell")
            data = output.get("data", {})
            if "image/png" in data:
                name = f"{slug}-notebook-{execution}-{i}.png"
                (assets / name).write_bytes(
                    base64.b64decode("".join(data["image/png"]))
                )
                chunks.append(
                    raw_html(
                        '<div class="bege-nb-output bege-nb-figure">'
                        + f'<img src="{prefix}_static/examples/{name}" alt="Plot from executed notebook cell {execution}: the example data, density, parameter recovery or conditional moments."></div>'
                    )
                )
            elif "text/html" in data:
                value = "".join(data["text/html"])
                chunks.append(
                    raw_html(
                        f'<div class="bege-nb-prompt bege-nb-out">Out [{execution}]:</div><div class="bege-nb-output">'
                        + value
                        + "</div>"
                    )
                )
            elif output["output_type"] == "stream":
                chunks.append(
                    raw_html(
                        '<div class="bege-nb-output"><pre>'
                        + html.escape("".join(output["text"]))
                        + "</pre></div>"
                    )
                )
            elif "text/plain" in data:
                chunks.append(
                    raw_html(
                        f'<div class="bege-nb-prompt bege-nb-out">Out [{execution}]:</div><div class="bege-nb-output"><pre>'
                        + html.escape("".join(data["text/plain"]))
                        + "</pre></div>"
                    )
                )
        chunks.append(":::::\n")
    chunks.append(downloads)
    Path(target).write_text("\n".join(chunks))
    print(f"Rendered {count} executed cells: {target}")
