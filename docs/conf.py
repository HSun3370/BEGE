"""Documentation for the local preview and the eventual GitHub Pages site."""
import os
from importlib.metadata import version as package_version

project = "BEGE"
author = "Geert Bekaert, Eric Engstrom, Andrey Ermolov, Haoyang Sun and Justin Hanzhao Yu"
copyright = f"2026, {author}"
release = package_version("bege-current")
version = release
extensions = [
    "myst_parser", "sphinx.ext.autodoc", "sphinx.ext.napoleon",
    "sphinx.ext.mathjax", "sphinx.ext.doctest", "sphinx_immaterial",
]
html_theme = "sphinx_immaterial"
html_title = "BEGE volatility model"
html_static_path = ["_static"]
templates_path = ["_templates"]
html_css_files = ["bege.css"]
html_js_files = ["density-explorer.js", "code-fold.js"]
html_favicon = "_static/logo.svg"
html_logo = "_static/logo.svg"
html_theme_options = {
    "font": False,
    "features": ["navigation.sections", "navigation.top", "navigation.footer",
                 "search.highlight", "search.suggest", "toc.follow", "content.code.copy"],
    "palette": [
        {"scheme": "default", "primary": "teal", "accent": "teal",
         "toggle": {"icon": "material/weather-night", "name": "Switch to dark mode"}},
        {"scheme": "slate", "primary": "teal", "accent": "teal",
         "toggle": {"icon": "material/weather-sunny", "name": "Switch to light mode"}},
    ],
}
html_baseurl = os.environ.get("BEGE_DOCS_URL", "")
if html_baseurl:
    html_theme_options["site_url"] = html_baseurl
if os.environ.get("BEGE_REPO_URL"):
    html_theme_options["repo_url"] = os.environ["BEGE_REPO_URL"]
    html_theme_options["repo_name"] = "BEGE"
exclude_patterns = ["_build", "_includes/**", "requirements.txt", "requirements-lock.txt"]
myst_enable_extensions = ["dollarmath", "colon_fence"]
myst_heading_anchors = 4
autodoc_typehints = "description"
autodoc_member_order = "bysource"
html_show_sourcelink = False

html_context = {"local_preview": os.environ.get("BEGE_DOCS_PUBLISHED") != "1"}


def readable_signature(app, what, name, obj, options, signature, return_annotation):
    # Dataclass reprs contain <function ...> and <factory>, which are not
    # Python expressions. Use ellipses for those defaults in the display.
    if name in ('bege_current.model.BEGEModel', 'bege_current.legacy.model.BEGEModel'):
        return ('(initial_state=None, state_floor=1e-10, density=..., '
                'density_with_partials=..., density_options=...)', return_annotation)
    if signature and "<factory>" in signature:
        return signature.replace("<factory>", "..."), return_annotation


def setup(app):
    app.connect('autodoc-process-signature', readable_signature)
