# Release preparation

This site is a local preview. The repository has no configured GitHub remote,
and no website or distribution has been published by this setup.

## What is ready

- A Sphinx website with search, light and dark themes, and Python API documentation.
- Local commands to build, preview, test and package the project.
- A CI workflow that tests the package and stores documentation and distribution artifacts.
- Manual deployment templates for GitHub Pages, TestPyPI and PyPI.

## Before publication

Confirm the package name, author list, software license, repository owner
and repository name. The current name `bege-current` and version `1.0.0`
are inherited from the source. Name availability has not been checked.

The source does not currently declare a software license. Add the agreed
license and metadata before publishing. Review the [known numerical
limitations](numerics.md) and choose the release version accordingly.

## GitHub Pages

The deployment template is `release/pages.yml.example`.
After choosing a repository, enable Pages with GitHub Actions as the source
and copy the template to `.github/workflows/pages.yml`.
A manual workflow run then builds and deploys the site. It derives the
project URL from GitHub, including the repository subpath.

For a local build with final links,

```bash
BEGE_DOCS_URL=https://OWNER.github.io/REPOSITORY/ BEGE_REPO_URL=https://github.com/OWNER/REPOSITORY python scripts/docs.py build
```

## Package publishing

Build distributions with `python scripts/package.py`.
The results appear in `dist/`. Install the wheel in a fresh environment
and run the tests before uploading.

The template `release/publish.yml.example` uses Trusted Publishing.
Copy it to `.github/workflows/publish.yml` when ready, create matching
`testpypi` and `pypi` environments, and configure the repository as a
trusted publisher on each service. Use a required reviewer on the
`pypi` environment.

The workflow defaults to TestPyPI. It verifies a selected version tag against
the package metadata, builds and tests the wheel, then publishes the same
artifacts. Set the version in both `code/pyproject.toml` and
`code/src/bege_current/__init__.py` before creating a release tag.

See the [Python Packaging User Guide](https://packaging.python.org/en/latest/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/)
and [GitHub Pages workflow documentation](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages)
for the service configuration.
