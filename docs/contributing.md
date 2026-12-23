# Contributing

Work from the repository root. The package is under `code/`, documentation
under `docs/`, and numerical research replication under `paper/replication/`.

```bash
python -m pip install -e "./code[test,plots]" -r docs/requirements.txt
python -m pip install ruff
python -m ruff check code/src/bege_current
python -m ruff format --check code/src/bege_current
python -m pytest tests
python scripts/docs.py build
python scripts/docs.py serve
```

The preview is served on localhost port 8000. Build again after editing pages.
The build treats Sphinx warnings as errors and executes documentation doctests.

For changes to numerical routines, add a regression test using an independent
identity or high-precision reference. Describe the input range the test covers.

The distribution is built from `code/`. It excludes the unpublished paper,
replication inputs and local research archives.

## Module boundaries

See [package structure](package-structure.md) for the implementation map.
Put model behavior in `tsa`, density calculations in `distributions`,
optimization strategies in `base`, plotting in `graphics`, and summary
formatting in `iolib`. Add worked applications in `examples`, not in the
installed package.

Keep `api.py` limited to explicit public exports. Internal modules should
import directly from their implementation modules, never from `api.py`,
`estimation` or `evaluation`. The latter two are compatibility packages.
When relocating a public class, keep its old module path resolvable and
check saved-object loading as well as import identity.

The numerical kernel and original research code are excluded from automatic
style rewrites in `code/pyproject.toml`; changes there require numerical review.
Use descriptive names, NumPy-style public docstrings and optional plotting
imports inside plotting functions. Tests verify functional correctness,
legacy import identity, lightweight direct imports, and package installation.
