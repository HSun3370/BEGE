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

## Synthetic data

`synthetic_iid.ipynb` evaluates the BEGE density, draws an iid sample from
known parameters, estimates the four parameters and compares them with the
truth. `synthetic_gjr.ipynb` does the same for one long Full BEGE-GJR path
and also compares the filtered shapes with the true ones. Both end with the
saved simulation study (ten replications, growing sample sizes T) read from
`examples/results/recovery_iid` and `examples/results/recovery_gjr`.

To regenerate from the repository root:

```bash
python examples/recovery_study.py iid --jobs 10   # hours; resumes if interrupted
python examples/recovery_study.py gjr --jobs 10
python scripts/build_synthetic_notebooks.py
python scripts/docs.py build
```

The studies save every fit as it finishes, so rerunning a command resumes
it. The notebook builder accepts `--which iid` or `--which gjr`, `--render`
(render the saved notebooks only) and `--kernel NAME`.
