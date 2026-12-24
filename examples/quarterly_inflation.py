"""Estimate the five BEGE specifications on quarterly US inflation, 1969Q2-2026Q3.

Each model is fitted once per seed (one optimization per ``fit`` call); the
best seed is refitted with robust standard errors. By default each model is
fitted once. Seeds are independent, so ``--jobs`` spreads them over
processes.

    python examples/quarterly_inflation.py                       # one fit per model
    python examples/quarterly_inflation.py --seeds 200 --jobs 8  # 200 seeds, 8 cores
    python examples/quarterly_inflation.py --specifications full egarch

Set OMP_NUM_THREADS=1 when using several jobs, so the processes do not
compete for threads.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

import bege_current.api as bg

SPEC = dict(endog="Inflation", exog="SPF", lags=1, start="1969Q2")
NAMES = {
    "full": "Full",
    "egarch": "EGARCH",
    "badgood": "BadGood",
    "inflationdeflation": "InflationDeflation",
    "constant": "Constant",
}


def make_model(volatility):
    data = bg.datasets.load_quarterly_inflation(presample=True)
    return bg.BEGE(data, volatility=volatility, **SPEC)


def loglik(job):
    """Log likelihood of one fit: the unit of work to distribute."""
    volatility, seed, method = job
    return make_model(volatility).fit(seed=seed, method=method, cov_type=None).llf


def run(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.first_seed, args.first_seed + args.seeds))
    jobs = [(v, s, args.method) for v in args.specifications for s in seeds]
    if args.jobs > 1:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            values = list(pool.map(loglik, jobs, chunksize=1))
    else:
        values = [loglik(job) for job in jobs]
    searches = pd.DataFrame(
        {
            NAMES[v]: pd.Series(values[i * len(seeds) : (i + 1) * len(seeds)], seeds)
            for i, v in enumerate(args.specifications)
        }
    ).rename_axis("Seed")
    results = {}
    for volatility in args.specifications:
        label = NAMES[volatility]
        best = int(searches[label].idxmax())
        result = make_model(volatility).fit(seed=best, method=args.method)
        results[label] = result
        result.parameter_table.to_csv(output / f"{volatility}_parameters.csv")
        result.paths.to_csv(output / f"{volatility}_paths.csv")
        (output / f"{volatility}_summary.txt").write_text(str(result.summary()))
        (output / f"{volatility}_summary.html").write_text(result.summary().as_html())
        print(result.summary(), flush=True)
    estimates = bg.compare_estimates(results)
    (output / "estimates.txt").write_text(str(estimates))
    (output / "estimates.tex").write_text(estimates.as_latex())
    bg.compare_moments(results).to_csv(output / "moments.csv")
    searches.to_csv(output / "seeds.csv")
    bg.plot_comparison(results, units="pp", shade=bg.datasets.nber_recessions()).savefig(
        output / "moments_comparison.pdf"
    )
    (output / "run.json").write_text(json.dumps(vars(args), indent=2))
    print(estimates, flush=True)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--specifications", nargs="+", choices=list(NAMES), default=list(NAMES))
    p.add_argument("--seeds", type=int, default=1, help="seeds per model")
    p.add_argument("--first-seed", type=int, default=20261222)
    p.add_argument("--jobs", type=int, default=1, help="processes; 1 runs serially")
    p.add_argument("--method", default="slsqp", help="optimizer, e.g. slsqp or de+slsqp")
    p.add_argument("--output", default="inflation-results")
    run(p.parse_args())
