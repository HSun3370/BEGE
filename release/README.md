# Preview and release infrastructure

The site uses Sphinx and Sphinx-Immaterial, the framework used by the
[arch documentation](https://bashtage.github.io/arch/), with BEGE-specific
colors, content, tutorials and a density illustration.

## Preview now

The prepared environment is `.venv/docs-preview`.

```bash
.venv/docs-preview/bin/python scripts/docs.py build
.venv/docs-preview/bin/python scripts/docs.py serve
```

Open <http://127.0.0.1:8000>. Use `--port 8001` for another port.
The root README gives installation instructions for another machine.
The tested toolchain is pinned in `docs/requirements-lock.txt`.
Install Matplotlib and run `python scripts/plot_density.py` to update the figure.

## Included infrastructure

| Location | Purpose |
|---|---|
| `docs/` | Tutorials, examples, search, theme controls, generated API |
| `scripts/docs.py` | Strict HTML and doctest builds, localhost server |
| `scripts/package.py` | Validated wheel and source archive |
| `tests/test_public_api.py` | Mathematical identities and score checks |
| `.github/workflows/ci.yml` | Tests and downloadable build artifacts |
| `release/pages.yml.example` | Manual GitHub Pages deployment |
| `release/publish.yml.example` | Manual TestPyPI or PyPI publication |

Deployment templates are inactive until copied to `.github/workflows/`
with a `.yml` suffix. CI only builds artifacts.

## Decisions before publication

Confirm the package name, author list, software license, repository owner/name,
and release version. The preview preserves `bege-current`, `bege_current`
and 1.0.0. PyPI name availability is unverified. No license has been assigned.
Review the numerical limitations documented on the site.

There is no GitHub remote configured. Select or create the intended repository
when ready. The publishing template checks that author and license metadata
have been filled in. This is a template choice that can be edited.

## Deploy when ready

Copy `pages.yml.example` to `.github/workflows/pages.yml` and enable GitHub
Pages with Actions as the source. Run the workflow manually. It derives the
site URL and repository subpath from GitHub. Only documentation is uploaded.
Website deployment is independent of package publication.

For packages, add the agreed authors, license file, license expression and
project URLs in `code/pyproject.toml`. Verify license inclusion in both
archives. Update the version there and in `code/src/bege_current/__init__.py`.
Copy `publish.yml.example` to `.github/workflows/publish.yml`.
Configure Trusted Publishing on TestPyPI and PyPI with the repository and
workflow filename, using `testpypi` and `pypi` environments. Use a required
reviewer for production publication.

Tag the reviewed commit with `v<version>`. The workflow defaults to TestPyPI,
builds from the selected tag, verifies metadata, tests the installed wheel,
and publishes the same artifacts. Production requires selecting `pypi`.

The service workflows have not been run against a GitHub or PyPI account.
They follow the [GitHub Pages documentation](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages)
and [Python Packaging User Guide](https://packaging.python.org/en/latest/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/).

## Existing research files

The model interface adds five shape processes, simulation, estimation and
result reporting around the existing density algorithms. Public docstrings no longer claim
blanket certification because the research found finite errors at extreme
shapes. The package build excludes the paper and its full replication archive. It
includes the quarterly inflation snapshot, archived starting values and
provenance notes used by the examples.
`BEGE-draft.zip` remains the prior paper replication snapshot.
