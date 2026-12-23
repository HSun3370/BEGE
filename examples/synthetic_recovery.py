"""Simulate each specification and measure finite-sample parameter recovery."""

import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from bege_current.api import BEGE, ConstantMean, DifferentialEvolution

TRUE_PARAMETERS = {
    "constant": [0.1, 3.0, 1.5, 0.45, 0.30],
    "badgood": [0.1, 0.45, 0.30, 0.7, 0.6, 0.10, 0.10, 0.45, 0.30],
    "inflationdeflation": [0.1, 0.45, 0.30, 0.7, 0.6, 0.20, 0.20, 0.45, 0.30],
    "full": [0.1, 0.45, 0.30, 0.7, 0.6, 0.10, 0.20, 0.20, 0.10, 0.45, 0.30],
    "egarch": [
        0.1,
        0.2 * np.log(3),
        0.3 * np.log(1.5),
        0.8,
        0.7,
        0.08,
        0.1,
        0.03,
        -0.04,
        0.45,
        0.30,
    ],
}


def run(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    estimates = []
    runs = []
    for specification in args.specifications:
        template = BEGE(np.zeros(4), volatility=specification, mean=ConstantMean())
        truth = np.asarray(TRUE_PARAMETERS[specification])
        for size in args.sizes:
            for rep in range(args.replications):
                seed = (
                    args.seed + 10000 * list(TRUE_PARAMETERS).index(specification) + rep
                )
                simulation = template.simulate(
                    truth, nobs=size, burn=args.burn, seed=seed
                )
                model = BEGE(simulation.data, volatility=specification)
                optimizer = (
                    DifferentialEvolution(
                        maxiter=args.maxiter,
                        popsize=5,
                        seed=seed,
                        local_maxiter=args.maxiter,
                    )
                    if args.optimizer == "de+mle"
                    else args.optimizer
                )
                fit = model.fit(
                    optimizer=optimizer,
                    maxiter=args.maxiter,
                    n_starts=args.starts,
                    seed=seed,
                )
                # Starting values are data-based; the true vector is not given to the fit.
                for name, true, estimate in zip(
                    model.parameter_names, truth, fit.params
                ):
                    estimates.append(
                        {
                            "model": specification,
                            "nobs": size,
                            "replication": rep,
                            "parameter": name,
                            "true": true,
                            "estimate": estimate,
                            "error": estimate - true,
                            "converged": fit.converged,
                        }
                    )
                runs.append(
                    {
                        "model": specification,
                        "nobs": size,
                        "replication": rep,
                        "converged": fit.converged,
                        "loglikelihood": fit.loglikelihood,
                        "seconds": fit.elapsed,
                    }
                )
                print(runs[-1], flush=True)
                if rep == 0:
                    simulation.paths.to_csv(
                        output / f"{specification}_{size}_simulation.csv", index=False
                    )
                    (output / f"{specification}_{size}_fit.html").write_text(
                        fit.summary().as_html()
                    )
    frame = pd.DataFrame(estimates)
    frame.to_csv(output / "estimates.csv", index=False)
    summary = frame.groupby(["model", "nobs", "parameter"]).agg(
        true=("true", "first"),
        mean_estimate=("estimate", "mean"),
        bias=("error", "mean"),
        rmse=("error", lambda s: float(np.sqrt(np.mean(s * s)))),
        convergence_rate=("converged", "mean"),
        replications=("error", "size"),
    )
    summary.to_csv(output / "recovery.csv")
    pd.DataFrame(runs).to_csv(output / "runs.csv", index=False)
    (output / "run.json").write_text(json.dumps(vars(args), indent=2))
    print(summary.to_string(), flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--specifications", nargs="+", default=list(TRUE_PARAMETERS))
    p.add_argument("--sizes", nargs="+", type=int, default=[250, 1000])
    p.add_argument("--replications", type=int, default=3)
    p.add_argument("--burn", type=int, default=500)
    p.add_argument("--maxiter", type=int, default=100)
    p.add_argument("--starts", type=int, default=1)
    p.add_argument("--seed", type=int, default=20261221)
    p.add_argument("--optimizer", choices=["mle", "de", "de+mle"], default="mle")
    p.add_argument("--output", default="examples/results/synthetic")
    run(p.parse_args())
