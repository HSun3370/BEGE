"""Joint recovery of all four iid BEGE density parameters as sample size grows."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from bege_current.api import (
    BEGE,
    ConstantBEGE,
    ZeroMean,
    BEGEDistribution,
    MaximumLikelihood,
)

TRUTH = {"p_bar": 2.0, "n_bar": 1.5, "sigma_p": 0.5, "sigma_n": 0.75}
# Fixed before sampling. This demonstration stays in a smooth, nonsingular region.
BOUNDS = [(1.05, 8.0), (1.05, 8.0), (0.1, 1.5), (0.1, 1.5)]


def fit_sample(sample, previous=None, maxiter=400):
    """Multistart MLE. Starting values depend on data or the previous fit, never truth."""
    model = BEGE(sample, volatility=ConstantBEGE(), mean=ZeroMean())
    starts = []
    for p, n in [(2.0, 2.0), (1.2, 3.0), (3.0, 1.2)]:
        scale = float(np.clip(np.std(sample, ddof=1) / np.sqrt(p + n), 0.101, 1.499))
        starts.append(np.array([p, n, scale, scale]))
    if previous is not None:
        starts.append(np.asarray(previous, dtype=float))
    candidates = [
        model.fit(
            starting_values=start,
            bounds=BOUNDS,
            optimizer=MaximumLikelihood("L-BFGS-B", maxiter=maxiter, tolerance=1e-12),
        )
        for start in starts
    ]
    return max(candidates, key=lambda fit: fit.loglikelihood), candidates


def run(
    sizes=(250, 1000, 5000, 20000, 100000),
    replications=5,
    seed=20261222,
    maxiter=400,
    output="examples/results/density_recovery",
    replication_start=0,
    resume=False,
):
    sizes = sorted(set(map(int, sizes)))
    if not sizes or sizes[0] < 10 or replications < 1:
        raise ValueError("Use positive replications and sample sizes of at least 10")
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    records, runs, attempts = [], [], []
    if resume and (folder / "estimates.csv").exists():
        records = pd.read_csv(folder / "estimates.csv").to_dict("records")
        runs = pd.read_csv(folder / "runs.csv").to_dict("records")
        attempts = pd.read_csv(folder / "attempts.csv").to_dict("records")
    completed = {(r["N"], r["replication"]) for r in runs}
    distribution = BEGEDistribution()
    for replication in range(replication_start, replication_start + replications):
        rng = np.random.default_rng(np.random.SeedSequence([seed, replication]))
        draws = distribution.simulate(*TRUTH.values(), rng, size=max(sizes))
        previous = None
        for N in sizes:
            if (N, replication) in completed:
                existing = {
                    r["parameter"]: r["estimate"]
                    for r in records
                    if r["N"] == N and r["replication"] == replication
                }
                previous = np.array([existing[key] for key in TRUTH])
                continue
            start = perf_counter()
            fit, candidates = fit_sample(draws[:N], previous, maxiter)
            previous = fit.params.to_numpy()
            row = dict(
                N=N,
                replication=replication,
                converged=fit.converged,
                loglikelihood=fit.loglikelihood,
                seconds=perf_counter() - start,
                starts=len(candidates),
                at_bound=bool(
                    np.any(np.isclose(previous, np.array(BOUNDS)[:, 0], atol=1e-5))
                    or np.any(np.isclose(previous, np.array(BOUNDS)[:, 1], atol=1e-5))
                ),
            )
            runs.append(row)
            for key, value in fit.params.items():
                records.append(
                    dict(
                        N=N,
                        replication=replication,
                        parameter=key,
                        true=TRUTH[key],
                        estimate=float(value),
                        error=float(value) - TRUTH[key],
                        converged=fit.converged,
                    )
                )
            for i, candidate in enumerate(candidates):
                attempts.append(
                    dict(
                        N=N,
                        replication=replication,
                        start=i,
                        converged=candidate.converged,
                        loglikelihood=candidate.loglikelihood,
                        **candidate.params.to_dict(),
                    )
                )
            # Checkpoint every fit, including unconverged and boundary candidates.
            pd.DataFrame(records).to_csv(folder / "estimates.csv", index=False)
            pd.DataFrame(runs).to_csv(folder / "runs.csv", index=False)
            pd.DataFrame(attempts).to_csv(folder / "attempts.csv", index=False)
            print(row, flush=True)
    estimates = pd.DataFrame(records)
    statistics = estimates.groupby(["N", "parameter"]).agg(
        true=("true", "first"),
        mean_estimate=("estimate", "mean"),
        median=("estimate", "median"),
        p10=("estimate", lambda s: s.quantile(0.1)),
        p90=("estimate", lambda s: s.quantile(0.9)),
        bias=("error", "mean"),
        rmse=("error", lambda s: np.sqrt(np.mean(s * s))),
        mean_absolute_error=("error", lambda s: np.mean(abs(s))),
        convergence_rate=("converged", "mean"),
        replications=("error", "size"),
    )
    statistics.to_csv(folder / "summary.csv")
    (folder / "run.json").write_text(
        json.dumps(
            dict(
                sizes=sizes,
                replications=replications,
                replication_start=replication_start,
                seed=seed,
                maxiter=maxiter,
                truth=TRUTH,
                bounds=BOUNDS,
                optimizer="L-BFGS-B",
                tolerance=1e-12,
                mean="known zero",
                sampling="independent replications, nested prefixes within replication",
                starts="three data-scaled starts plus preceding sample-size estimate when available",
            ),
            indent=2,
        )
    )
    return estimates, pd.DataFrame(runs), statistics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes", nargs="+", type=int, default=[250, 1000, 5000, 20000, 100000]
    )
    parser.add_argument("--replications", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--maxiter", type=int, default=400)
    parser.add_argument("--output", default="examples/results/density_recovery")
    args = parser.parse_args()
    run(**vars(args))
