"""Local maximum likelihood and differential evolution on the same objective.

Both optimizers minimize the negative log likelihood. Infeasible points,
where a restriction fails or the density cannot be evaluated, return a
large penalty, so every method respects the model's restrictions.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import Bounds, NonlinearConstraint, differential_evolution, minimize

_LOCAL = {
    "slsqp": "SLSQP",
    "l-bfgs-b": "L-BFGS-B",
    "lbfgsb": "L-BFGS-B",
    "lbfgs": "L-BFGS-B",
    "trust-constr": "trust-constr",
    "nelder-mead": "Nelder-Mead",
    "nm": "Nelder-Mead",
    "powell": "Powell",
    "tnc": "TNC",
}


def local_methods():
    """Accepted local method names, mapped to their scipy spelling."""
    return dict(_LOCAL)


@dataclass
class MaximumLikelihood:
    """Local minimization of the negative log likelihood.

    Parameters
    ----------
    method : str
        ``"SLSQP"`` (default, enforces the restrictions as constraints),
        ``"trust-constr"`` (also constrained), or ``"L-BFGS-B"``, ``"TNC"``,
        ``"Powell"`` and ``"Nelder-Mead"`` (which reject infeasible points
        through the penalty). Gradients are numerical.
    maxiter : int, optional
        Iteration limit. Default 500, or scipy's default for Powell and
        Nelder-Mead, which count iterations differently.
    tolerance : float, optional
        Convergence tolerance on the objective. Default 1e-8.
    options : dict, optional
        Further scipy ``minimize`` options.
    """

    method: str = "SLSQP"
    maxiter: int | None = 500
    tolerance: float | None = 1e-8
    options: dict | None = field(default=None)

    def solve(self, objective, start, bounds, constraint):
        method = _LOCAL.get(str(self.method).lower(), self.method)
        if method not in _LOCAL.values():
            raise ValueError(
                "Supported local solvers are SLSQP, L-BFGS-B, trust-constr, "
                "Nelder-Mead, Powell and TNC"
            )
        tol = 1e-8 if self.tolerance is None else self.tolerance
        derivative_free = method in ("Nelder-Mead", "Powell")
        options = {}
        if self.maxiter is not None or not derivative_free:
            key = "maxfun" if method == "TNC" else "maxiter"
            options[key] = 500 if self.maxiter is None else self.maxiter
        if method in ("SLSQP", "L-BFGS-B", "TNC"):
            options["ftol"] = tol
        elif method == "Nelder-Mead":
            options.update(fatol=tol, xatol=1e-6, adaptive=len(start) > 5)
        elif method == "Powell":
            options.update(ftol=tol, xtol=1e-6)
        elif method == "trust-constr":
            options.update(gtol=max(tol, 1e-10), xtol=1e-10)
        options.update(self.options or {})
        kw = {}
        if method == "SLSQP":
            kw["constraints"] = [{"type": "ineq", "fun": constraint}]
        elif method == "trust-constr":
            kw["constraints"] = [NonlinearConstraint(constraint, 0, np.inf)]
        b = np.asarray(bounds, dtype=float)
        return minimize(
            objective,
            np.asarray(start, dtype=float),
            method=method,
            bounds=Bounds(b[:, 0], b[:, 1]),
            options=options,
            **kw,
        )


@dataclass
class DifferentialEvolution:
    """Seeded global search over the bounds, with optional SLSQP refinement."""

    maxiter: int = 100
    popsize: int = 10
    seed: int | None = 0
    tolerance: float = 1e-6
    polish: bool = True
    local_maxiter: int = 500

    def solve(self, objective, start, bounds, constraint):
        result = differential_evolution(
            objective,
            bounds,
            maxiter=self.maxiter,
            popsize=self.popsize,
            seed=self.seed,
            tol=self.tolerance,
            x0=start,
            polish=False,
            constraints=(NonlinearConstraint(constraint, 0, np.inf),),
        )
        history = [type(result)(dict(result))]
        if self.polish and np.isfinite(result.fun):
            local = MaximumLikelihood(maxiter=self.local_maxiter).solve(
                objective, result.x, bounds, constraint
            )
            history.append(type(local)(dict(local)))
            if np.isfinite(local.fun) and local.fun <= result.fun:
                result = local
        # Count the work of the whole run, global search and refinement.
        result.nfev = sum(int(getattr(h, "nfev", 0) or 0) for h in history)
        result.nit = sum(int(getattr(h, "nit", 0) or 0) for h in history)
        result.search_history = history
        return result
