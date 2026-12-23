# BEGE: the Bad Environment–Good Environment volatility model

Python package and research workspace for the BEGE volatility model: the BEGE
density, time-varying volatility processes, maximum-likelihood estimation,
reporting and plots.

**Website:** <https://hsun3370.github.io/BEGE/>

**Authors** (alphabetical): Geert Bekaert (Columbia Business School and NBER),
Eric Engstrom (Federal Reserve Board), Andrey Ermolov (Columbia Business
School), Haoyang Sun (Fisher College of Business, The Ohio State University)
and Justin Hanzhao Yu (Gies College of Business, University of Illinois
Urbana-Champaign).

The BEGE model is due to Bekaert, Engstrom and Ermolov (2015),
*Bad environments, good environments: A non-Gaussian asymmetric volatility model*,
Journal of Econometrics 186, 258–275.

**Status:** see [PROGRESS.md](PROGRESS.md) for work in progress and the
simulation studies to run on a server.

- [Documentation](docs/index.md)
- [Getting started: load, specify, estimate, report, analyze](docs/getting-started.md)
- [Package structure and public API](docs/package-structure.md)
- [Preview and release instructions](release/README.md)
- [Package examples](code/README.md)
- [Simulation and empirical examples](docs/examples/index.md)
- [BEGE PDF, simulation and MLE](examples/notebooks/bege_density.ipynb)
- [Large-sample parameter recovery](docs/examples/synthetic.md)
- [Executed quarterly inflation notebook](examples/notebooks/quarterly_inflation.ipynb)

## Preview

```bash
python -m venv .venv-docs
source .venv-docs/bin/activate
python -m pip install -e "./code[test,plots]" -r docs/requirements-lock.txt
python scripts/docs.py build
python scripts/docs.py serve
```

Open <http://127.0.0.1:8000>. On Windows activate with
`.venv-docs\Scripts\Activate.ps1`. Rebuild after editing documentation.

## Test and build

```bash
python -m pytest tests
python -m pip install build twine
python scripts/package.py
```

Artifacts are written to `dist/`. Nothing is uploaded.
The existing name `bege-current`, import `bege_current`, and version 1.0.0
are preserved pending release decisions. Read the [numerical limitations](docs/numerics.md).
