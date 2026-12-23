# Executed examples

`quarterly_inflation.ipynb` contains the complete data → estimation → results
workflow. The saved tables and plots are outputs from executing its cells.
Each of the five models has estimation code, a result summary with parameter
values, and plots of conditional variance, skewness and kurtosis.

Install the package and notebook tools from the repository root:

```bash
python -m pip install -e "./code[plots,performance]" -r examples/notebooks/requirements.txt
```

Open the notebook in Jupyter or VS Code and run its cells in order. The final
cell saves a local `inflation-results` directory. The short search budget
can return unconverged candidates; inspect each summary's convergence status.

To regenerate the checked-in notebook and example results programmatically:

```bash
python scripts/build_inflation_notebook.py
python scripts/render_examples.py
python scripts/docs.py build
```

The first command executes all fits and updates `examples/results/inflation`.
Use `--kernel NAME` if the desired environment has a named Jupyter kernel.
The renderer uses the saved notebook outputs. Ordinary website builds do
not rerun estimation or require Jupyter.

## Density and large-sample recovery

`bege_density.ipynb` plots the PDF as its four parameters change, draws an iid
sample, and estimates all four density parameters jointly.
`parameter_recovery.ipynb` displays a five-replication experiment with sample
sizes up to 100,000. Its reproducibility bundle includes the study script
and CSV results expected beside the notebook. Set `RUN_STUDY=True` there
to rerun the study instead of loading the saved estimates.

To regenerate from the repository root:

```bash
python examples/density_recovery.py
python scripts/build_density_notebooks.py
python scripts/render_examples.py
python scripts/docs.py build
```

The first command can take several minutes. Each fit is checkpointed to CSV.
The notebook builder accepts `--which density` or `--which recovery` and
`--kernel NAME`. The recovery notebook uses saved study results by default.
The earlier dynamic-model simulation remains a separate example.
