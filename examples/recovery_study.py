"""Simulation recovery studies for the Examples · Synthetic data pages.

Two designs, each simulating from known parameters and estimating with
``fit`` from screened random starting values, five local searches per sample
(``--n-starts``):

* ``iid``: an iid BEGE sample, estimated with a zero mean and constant shapes.
* ``gjr``: a Full BEGE-GJR path with a constant mean.

Each replication draws one long sample of ``max(sizes)`` observations, and
the model is estimated on its first T observations for every T in ``sizes``,
so the estimates can be followed toward the true values as T grows.

Every fit is saved as soon as it finishes, in ``<output>/parts``. Rerunning
the same command skips the fits already saved, so an interrupted run resumes.
Replications can be split across machines with ``--first`` and
``--replications`` and combined afterwards with ``--combine``.

    python examples/recovery_study.py iid
    python examples/recovery_study.py gjr --jobs 16
    python examples/recovery_study.py gjr --first 5 --replications 5   # replications 5-9
    python examples/recovery_study.py gjr --combine                    # merge the parts
    python examples/recovery_study.py gjr --sizes 300 600 --replications 2 --output /tmp/test
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import bege_current.api as bg
import numpy as np
import pandas as pd

DESIGNS = {
    "iid": {
        "description": "iid BEGE sample, zero mean, constant shapes",
        "truth": {"p_bar": 2.0, "n_bar": 1.5, "sigma_p": 0.5, "sigma_n": 0.75},
        "sizes": [250, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000],
        "replications": 100,
    },
    "gjr": {
        "description": "Full BEGE-GJR path with a constant mean",
        "truth": {
            "c": 0.10,
            "p0": 0.45,
            "n0": 0.30,
            "rho_p": 0.70,
            "rho_n": 0.60,
            "phi_p_plus": 0.10,
            "phi_p_minus": 0.20,
            "phi_n_plus": 0.20,
            "phi_n_minus": 0.10,
            "sigma_p": 0.45,
            "sigma_n": 0.30,
        },
        "sizes": [500, 1000, 2000, 4000, 8000, 16000, 32000],
        "replications": 100,
    },
}


def simulate(design, nobs, seed, burn):
    """Return the simulated observations and, for GJR, the true paths."""
    truth = DESIGNS[design]["truth"]
    if design == "iid":
        rng = np.random.default_rng(seed)
        y = bg.bege_rvs(
            truth["p_bar"],
            truth["n_bar"],
            truth["sigma_p"],
            truth["sigma_n"],
            size=nobs,
            random_state=rng,
        )
        return pd.Series(y, name="y"), None
    template = bg.BEGE(np.zeros(4), volatility="full")
    simulation = template.simulate(truth, nobs=nobs, burn=burn, seed=seed)
    return simulation.data, simulation.paths


def make_model(design, y):
    if design == "iid":
        return bg.BEGE(y, mean="zero", volatility="constant")
    return bg.BEGE(y, volatility="full")


def replicate(job):
    """Simulate one sample and fit every prefix not yet saved."""
    design, replication, sizes, seed, n_starts, burn, output = job
    truth = DESIGNS[design]["truth"]
    parts = Path(output) / "parts"
    estimates_file = parts / f"estimates_{replication}.csv"
    runs_file = parts / f"runs_{replication}.csv"
    estimates = (
        pd.read_csv(estimates_file).to_dict("records")
        if estimates_file.exists()
        else []
    )
    runs = pd.read_csv(runs_file).to_dict("records") if runs_file.exists() else []
    done = {int(r["nobs"]) for r in runs}
    todo = [size for size in sizes if size not in done]
    if not todo:
        return replication
    y, paths = simulate(design, max(sizes), seed + replication, burn)
    if paths is not None and replication == 0:
        paths.to_csv(Path(output) / "path_0.csv", index_label="t")
    for size in todo:
        model = make_model(design, y.iloc[:size])
        begin = time.perf_counter()
        fit = model.fit(seed=seed + 1000 * (replication + 1) + size, n_starts=n_starts)
        seconds = time.perf_counter() - begin
        table = fit.parameter_table
        se = table.get("Std. error", None)
        for name in model.parameter_names:
            estimates.append(
                {
                    "replication": replication,
                    "nobs": size,
                    "parameter": name,
                    "true": truth[name],
                    "estimate": float(fit.params[name]),
                    "std_error": float(se[name]) if se is not None else np.nan,
                }
            )
        runs.append(
            {
                "replication": replication,
                "nobs": size,
                "loglik": fit.loglikelihood,
                "loglik_at_truth": model.fix(truth).loglikelihood,
                "converged": bool(fit.converged),
                "standard_errors": bool(se is not None and np.isfinite(se).all()),
                "inference_note": fit.inference_error or "",
                "seconds": seconds,
                "seed": fit.seed,
                "n_starts": n_starts,
            }
        )
        pd.DataFrame(estimates).to_csv(estimates_file, index=False)
        pd.DataFrame(runs).to_csv(runs_file, index=False)
        print(
            f"{design} replication {replication}, T={size}: "
            f"loglik {fit.loglikelihood:.2f} (truth {runs[-1]['loglik_at_truth']:.2f}), "
            f"{seconds:.0f} s",
            flush=True,
        )
    return replication


def combine(design, output):
    """Merge the saved parts into estimates.csv, runs.csv and summary.csv."""
    output = Path(output)
    parts = output / "parts"
    estimates = pd.concat(
        [pd.read_csv(p) for p in sorted(parts.glob("estimates_*.csv"))],
        ignore_index=True,
    )
    runs = pd.concat(
        [pd.read_csv(p) for p in sorted(parts.glob("runs_*.csv"))], ignore_index=True
    )
    estimates = estimates.sort_values(["replication", "nobs", "parameter"])
    runs = runs.sort_values(["replication", "nobs"])
    estimates["error"] = estimates["estimate"] - estimates["true"]
    estimates["covered"] = (
        estimates["error"].abs() <= 1.959964 * estimates["std_error"]
    ).where(estimates["std_error"].notna())
    summary = (
        estimates.groupby(["parameter", "nobs"], sort=False)
        .agg(
            true=("true", "first"),
            replications=("estimate", "size"),
            mean_estimate=("estimate", "mean"),
            median_estimate=("estimate", "median"),
            bias=("error", "mean"),
            rmse=("error", lambda e: float(np.sqrt(np.mean(e**2)))),
            mean_std_error=("std_error", "mean"),
            coverage_95=("covered", "mean"),
        )
        .reset_index()
    )
    estimates.to_csv(output / "estimates.csv", index=False)
    runs.to_csv(output / "runs.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    print(
        f"Combined {len(runs)} fits from {runs.replication.nunique()} replications "
        f"into {output}"
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("design", choices=sorted(DESIGNS))
    parser.add_argument("--sizes", type=int, nargs="+")
    parser.add_argument("--replications", type=int)
    parser.add_argument("--first", type=int, default=0, help="first replication id")
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--n-starts", type=int, default=5)
    parser.add_argument("--burn", type=int, default=1000)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--output")
    parser.add_argument(
        "--combine", action="store_true", help="only merge the saved parts"
    )
    args = parser.parse_args()
    design = DESIGNS[args.design]
    sizes = sorted(args.sizes or design["sizes"])
    replications = args.replications or design["replications"]
    output = Path(args.output or f"examples/results/recovery_{args.design}")
    if not args.combine:
        (output / "parts").mkdir(parents=True, exist_ok=True)
        settings = {
            "design": args.design,
            "description": design["description"],
            "truth": design["truth"],
            "sizes": sizes,
            "replications": list(range(args.first, args.first + replications)),
            "seed": args.seed,
            "n_starts": args.n_starts,
            "burn": args.burn,
            "package_version": bg.__version__ if hasattr(bg, "__version__") else "",
        }
        (output / "run.json").write_text(json.dumps(settings, indent=2))
        jobs = [
            (
                args.design,
                r,
                sizes,
                args.seed,
                args.n_starts,
                args.burn,
                str(output),
            )
            for r in range(args.first, args.first + replications)
        ]
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(jobs))) as pool:
            for finished in pool.map(replicate, jobs):
                print(f"replication {finished} complete", flush=True)
    combine(args.design, output)


if __name__ == "__main__":
    main()
