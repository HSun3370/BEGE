"""Estimate all five specifications on the same 230-quarter inflation sample."""

import argparse
from pathlib import Path
import json
from bege_current.api import compare_results, DifferentialEvolution
from bege_current.datasets import inflation_model, archived_parameters


def run(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in args.specifications:
        model = inflation_model(name, args.mean)
        start = (
            archived_parameters(name, args.mean) if args.start == "archived" else None
        )
        optimizer = (
            DifferentialEvolution(
                maxiter=args.maxiter,
                popsize=5,
                seed=args.seed,
                local_maxiter=args.maxiter,
            )
            if args.optimizer == "de+mle"
            else args.optimizer
        )
        result = model.fit(
            starting_values=start,
            optimizer=optimizer,
            maxiter=args.maxiter,
            n_starts=args.starts,
            seed=args.seed,
            cov_type=None,
        )
        if args.inference:
            try:
                result.inference()
            except (ValueError, FloatingPointError) as error:
                print(f"{name}: standard errors unavailable: {error}", flush=True)
        results[name] = result
        result.parameter_table.to_csv(output / f"{name}_parameters.csv")
        result.paths.to_csv(output / f"{name}_paths.csv")
        (output / f"{name}_summary.html").write_text(result.summary().as_html())
        (output / f"{name}_diagnostics.json").write_text(
            json.dumps(result.diagnostics, indent=2)
        )
        result.plot(units="pp").savefig(output / f"{name}_paths.png", dpi=160)
        print(result.summary(), flush=True)
    comparison = compare_results(results)
    comparison.to_csv(output / "comparison.csv")
    (output / "run.json").write_text(json.dumps(vars(args), indent=2))
    print(comparison.to_string(), flush=True)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--specifications",
        nargs="+",
        default=["constant", "badgood", "inflationdeflation", "full", "egarch"],
    )
    p.add_argument("--mean", default="ARX(1,1)")
    p.add_argument(
        "--optimizer",
        choices=["mle", "de", "de+mle", "SLSQP", "L-BFGS-B"],
        default="mle",
    )
    p.add_argument("--maxiter", type=int, default=500)
    p.add_argument("--starts", type=int, default=5)
    p.add_argument("--seed", type=int, default=20261221)
    p.add_argument("--start", choices=["ols", "archived"], default="ols")
    p.add_argument("--inference", action="store_true")
    p.add_argument("--output", default="examples/results/inflation")
    run(p.parse_args())
