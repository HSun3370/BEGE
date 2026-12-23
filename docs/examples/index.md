# Examples

These examples extend the [density introduction](../index.md) and the
[model illustration with selected inflation estimates](../models.md).
Start with a known data-generating process, then apply the same interface
to quarterly inflation. The density, large-sample recovery and inflation examples are executed notebooks: code cells are followed by
their actual tables and plots, and the notebook can be downloaded. The scripts
save coefficients, conditional paths and readable reports for inspection.

```{toctree}
:maxdepth: 1
density
synthetic
dynamic-recovery
inflation
stocks
```

Install the plotting and acceleration extras before running the examples,

```bash
python -m pip install -e "./code[plots,performance]"
```

Examples are intended for learning and reproducible experiments. Their
modest computation budgets do not replicate the original server searches.
