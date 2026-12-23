"""Result summaries, conditional paths, plots and inference."""

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..iolib.summary import ResultSummary
from ._symbols import symbol, variable

MOMENT_ROWS = {
    "variance": "Variance Vₜ",
    "volatility": "Volatility √Vₜ",
    "skewness": "Skewness Sₜ",
    "kurtosis": "Kurtosis Kₜ",
    "p": "Good shape pₜ",
    "n": "Bad shape nₜ",
}
_SHAPES = {"p": "good shape", "n": "bad shape"}
_ROLES = {
    "rho": "persistence",
    "beta": "persistence",
    "phi": "loading",
    "alpha": "size effect",
    "gamma": "sign effect",
    "omega": "intercept",
}


def parameter_role(name):
    """Short description of a shape-process parameter, from its name."""
    parts = str(name).split("_")
    if name in ("p0", "n0"):
        return f"{_SHAPES[name[0]].capitalize()}: intercept"
    if name in ("p_bar", "n_bar"):
        return f"{_SHAPES[name[0]].capitalize()}: level"
    if parts[0] == "sigma" and len(parts) == 2:
        return {"p": "Good-environment scale", "n": "Bad-environment scale"}.get(
            parts[1], "Scale"
        )
    if parts[0] in _ROLES and len(parts) >= 2 and parts[1] in _SHAPES:
        shape = _SHAPES[parts[1]]
        if parts[0] in ("omega", "beta", "alpha", "gamma"):
            shape = f"ln {shape}"
        role = f"{shape[0].upper()}{shape[1:]}: {_ROLES[parts[0]]}"
        if parts[-1] == "plus":
            role += ", u > 0"
        elif parts[-1] == "minus":
            role += ", u ≤ 0"
        elif parts[0] == "phi":
            role += " on u²"
        return role
    return ""


def _dated(label):
    """Write a regressor label such as ``x[t-1]`` as the dated variable xₜ₋₁."""
    match = re.fullmatch(r"(.+)\[t-(\d+)\]", str(label))
    if match:
        return variable(match.group(1), int(match.group(2)))
    return variable(label)


@dataclass
class SimulationResult:
    """Simulated observations with their true conditional moments."""

    paths: pd.DataFrame
    params: pd.Series
    seed: int | None
    burn: int

    @property
    def data(self):
        return self.paths.observed.copy()


class BEGEResult:
    """Estimated or fixed coefficients and their conditional paths.

    ``converged`` records the optimizer's status, not a global-optimum claim.
    ``fit`` computes robust standard errors after a converged search; call
    ``inference`` to compute them for another covariance type.
    """

    def __init__(
        self, model, parameters, paths, optimizer_result, elapsed, attempts, bounds
    ):
        self.model = model
        self.params = pd.Series(
            parameters, index=model.parameter_names, name="Estimate"
        )
        self.paths = paths.copy()
        self.optimizer_result = optimizer_result
        self.attempts = attempts
        self.elapsed = elapsed
        self.bounds = np.asarray(bounds)
        self.numerical_failures = 0
        self.covariance = None
        self.covariance_type = None
        self.inference_error = None
        self.seed = None
        self.method = None
        self.n_candidates = 0
        self.starts = None
        self.best_search = None
        self.inference_step = None
        self.best_evaluated = None

    # -- Fit statistics ---------------------------------------------------------

    @property
    def loglikelihood(self):
        return float(self.paths.log_density.sum())

    @property
    def llf(self):
        """Log likelihood, under its statsmodels name."""
        return self.loglikelihood

    @property
    def nobs(self):
        return len(self.paths)

    @property
    def df_model(self):
        """Number of estimated parameters."""
        return len(self.params)

    @property
    def aic(self):
        return 2 * self.df_model - 2 * self.loglikelihood

    @property
    def bic(self):
        return np.log(self.nobs) * self.df_model - 2 * self.loglikelihood

    @property
    def hqic(self):
        return 2 * np.log(np.log(self.nobs)) * self.df_model - 2 * self.loglikelihood

    @property
    def converged(self):
        return self.optimizer_result is not None and bool(self.optimizer_result.success)

    # -- Conditional paths ------------------------------------------------------

    @property
    def conditional_p(self):
        return self.paths.p.copy()

    @property
    def conditional_n(self):
        return self.paths.n.copy()

    @property
    def conditional_variance(self):
        return self.paths.variance.copy()

    @property
    def conditional_volatility(self):
        return self.paths.volatility.copy()

    @property
    def conditional_skewness(self):
        return self.paths.skewness.copy()

    @property
    def conditional_kurtosis(self):
        return self.paths["kurtosis"].copy()

    @property
    def conditional_excess_kurtosis(self):
        return self.paths.excess_kurtosis.copy()

    @property
    def residuals(self):
        return self.paths.residual.copy()

    @property
    def fittedvalues(self):
        """In-sample conditional mean, indexed by the original observation dates."""
        return self.paths["mean"].copy()

    @property
    def resid(self):
        """Alias for residuals, for a familiar time-series result interface."""
        return self.residuals

    @property
    def standardized_residuals(self):
        return self.paths.standardized_residual.copy()

    # -- Parameter tables -------------------------------------------------------

    @property
    def std_errors(self):
        if self.covariance is None:
            return pd.Series(np.nan, index=self.params.index, name="Std. error")
        return pd.Series(
            np.sqrt(np.diag(self.covariance)),
            index=self.params.index,
            name="Std. error",
        )

    @property
    def bse(self):
        """Standard errors, under their statsmodels name."""
        return self.std_errors

    @property
    def parameter_symbols(self):
        """The parameters' symbols, as in the printed specification."""
        return self.model.parameter_symbols

    @property
    def parameter_table(self):
        table = pd.concat([self.params, self.std_errors], axis=1)
        table["z"] = table.Estimate / table["Std. error"]
        table["p-value"] = 2 * norm.sf(abs(table.z))
        table["Lower 95%"] = table.Estimate - 1.96 * table["Std. error"]
        table["Upper 95%"] = table.Estimate + 1.96 * table["Std. error"]
        return table

    def parameter_groups(self):
        """Parameter tables for the mean, any extra terms and the shape process."""
        table = self.parameter_table
        names = list(self.params.index)
        k = len(getattr(self.model, "mean_names", []))
        extra = list(getattr(self.model, "extra_parameters", {}))
        groups = [("Mean model", table.loc[names[:k]])]
        if extra:
            groups.append(("Additional parameters", table.loc[extra]))
        groups.append(("Volatility model", table.loc[names[k + len(extra) :]]))
        return groups

    @property
    def diagnostics(self):
        p = self.paths
        return {
            "optimizer_success": self.converged,
            "numerical_rejections": self.numerical_failures,
            "minimum_total_shape": float((p.p + p.n).min()),
            "minimum_scaled_gap": float(
                (abs(p.uncentered_difference) / p.volatility).min()
            ),
            "shape_floor_dates": int(
                (
                    (p.p <= self.model.volatility.shape_floor)
                    | (p.n <= self.model.volatility.shape_floor)
                ).sum()
            ),
            "maximum_shape": float(max(p.p.max(), p.n.max())),
        }

    def moment_summary(self, quantiles=(0.05, 0.25, 0.5, 0.75, 0.95)):
        """Mean, extremes and quantiles of each conditional moment over time.

        Rows are the conditional variance, volatility, skewness, kurtosis
        (including 3) and the two shapes. They describe variation over the
        sample, not uncertainty about the parameters.
        """
        frame = self.paths[list(MOMENT_ROWS)]
        labels = {q: ("Median" if q == 0.5 else f"{100 * q:g}%") for q in quantiles}
        table = pd.concat(
            [
                frame.mean().rename("Mean"),
                frame.min().rename("Min"),
                *(frame.quantile(q).rename(labels[q]) for q in quantiles),
                frame.max().rename("Max"),
            ],
            axis=1,
        )
        table.index = [MOMENT_ROWS[i] for i in table.index]
        return table

    def path_quantiles(self, quantiles=(0.05, 0.5, 0.95)):
        names = [
            "p",
            "n",
            "variance",
            "skewness",
            "kurtosis",
            "excess_kurtosis",
            "kappa3",
            "kappa4",
        ]
        return self.paths[names].quantile(quantiles).T

    # -- Summary ----------------------------------------------------------------

    def _sample_label(self):
        index = self.paths.index
        if isinstance(index, pd.DatetimeIndex):
            return f"{index[0]:%Y-%m-%d} – {index[-1]:%Y-%m-%d}"
        return f"{index[0]} – {index[-1]}"

    def _statistics(self):
        model = self.model
        fixed = self.optimizer_result is None
        converged = "Not estimated" if fixed else ("Yes" if self.converged else "No")
        covariance = {
            "robust": "Robust (sandwich)",
            "observed": "Observed information",
        }.get(self.covariance_type, "Not computed")
        searches = (
            "—"
            if self.starts is None
            else f"{len(self.starts)} (best: #{self.best_search})"
        )
        left = {
            "Dep. variable": model.endog_name,
            "Mean model": model.mean_description,
            "Volatility model": model.volatility.name,
            "Distribution": getattr(model.distribution, "name", "BEGE"),
            "Method": "Fixed coefficients" if fixed else "Maximum likelihood",
            "Optimizer": "—" if fixed else (self.method or "—"),
            "Sample": self._sample_label(),
            "Frequency": model.freq,
            "No. observations": self.nobs,
            "Covariance": covariance,
        }
        right = {
            "Log likelihood": f"{self.loglikelihood:.3f}",
            "AIC": f"{self.aic:.3f}",
            "BIC": f"{self.bic:.3f}",
            "HQIC": f"{self.hqic:.3f}",
            "Df model": self.df_model,
            "Converged": converged,
            "Local searches": searches,
            "Screened starts": self.n_candidates if self.starts is not None else "—",
            "Random seed": "—" if self.seed is None else self.seed,
            "Time": f"{self.elapsed:.2f} s",
        }
        return {**left, **right}

    def _notes(self):
        notes = []
        if self.optimizer_result is None:
            notes.append("Fixed coefficients. No optimization was performed.")
        else:
            message = str(getattr(self.optimizer_result, "message", "")).strip()
            if message:
                notes.append(f"Optimizer message: {message}")
            if not self.converged:
                notes.append(
                    "Convergence is unconfirmed: the coefficients are the best "
                    "finite candidate found."
                )
        if self.best_evaluated is not None:
            notes.append(
                "A point evaluated during the search had a higher log likelihood "
                f"({float(self.best_evaluated.name):.3f}) but did not end any local "
                "search, as at a density spike. It is in result.best_evaluated."
            )
        if self.covariance_type == "robust":
            notes.append(
                "Standard errors use the robust sandwich covariance from "
                "numerical scores and Hessian."
            )
        elif self.covariance_type == "observed":
            notes.append("Standard errors use the inverse observed information.")
        elif self.inference_error:
            reason = str(self.inference_error).rstrip(".")
            reason = reason[:1].lower() + reason[1:]
            notes.append(f"Standard errors were not computed: {reason}.")
        else:
            notes.append("Standard errors have not been computed.")
        if self.diagnostics["minimum_total_shape"] <= 1:
            notes.append(
                "Some total shapes are at most one. A movable density spike can "
                "make the likelihood unbounded."
            )
        notes.append(
            "Kurtosis includes 3, the normal value. Moment quantiles describe "
            "variation over the sample, not parameter uncertainty."
        )
        return notes

    def summary(self):
        """Report the specification, estimates, fit statistics and moments.

        ``print(result.summary())`` gives a text report; in a notebook the
        summary displays as HTML with typeset equations.
        """
        model = self.model
        terms = {
            name: label if label == "Intercept" else _dated(label)
            for name, label in model.mean_terms.items()
        }
        described = getattr(model.volatility, "descriptions", {}) or {}
        for name in model.volatility.parameter_names:
            role = described.get(name, parameter_role(name))
            if role:
                terms[name] = role
        if hasattr(model, "_parameter_symbol_pairs"):
            symbols = model._parameter_symbol_pairs()
        else:
            symbols = {name: symbol(name) for name in self.params.index}
        return ResultSummary(
            f"BEGE model results: {model.endog_name}",
            self._statistics(),
            self.parameter_table,
            self._notes(),
            specification=model.specification,
            groups=self.parameter_groups(),
            moments=self.moment_summary(),
            terms=terms,
            symbols=symbols,
        )

    def _repr_html_(self):
        return self.summary().as_html()

    def __repr__(self):
        status = (
            "fixed"
            if self.optimizer_result is None
            else ("converged" if self.converged else "unconverged")
        )
        return (
            f"<BEGEResult {self.model.endog_name}: {self.model.volatility.name}, "
            f"loglik={self.loglikelihood:.3f}, {status}>"
        )

    # -- Plots ------------------------------------------------------------------

    def plot(
        self,
        columns=None,
        *,
        ncols=2,
        figsize=None,
        title=None,
        units=None,
        start=None,
        end=None,
        shade=None,
        panel_labels=None,
    ):
        """Plot fitted paths as a journal-style figure and return the Figure.

        By default, show the observed series and mean, variance, both shapes,
        skewness, kurtosis and standardized innovations. ``columns`` selects
        path names, with ``'mean'``, ``'shapes'`` and ``'volatility_fit'``
        as comparison panels. ``start`` and ``end`` select an inclusive range
        using the original index. ``units`` labels the observation units
        without rescaling the data. ``shade`` takes (start, end) pairs, such
        as ``bg.datasets.nber_recessions()``, and shades them in every panel.
        Panels are titled "Panel A: ..." when there are several; the figure
        has no title unless ``title`` is given. Normal benchmarks are
        reference lines, not confidence bands.

        The data of every panel are columns of ``paths``; ``bg.journal_rc()``
        gives the style for figures of your own.
        """
        from ..graphics.tsaplots import plot_paths

        return plot_paths(
            self,
            columns,
            ncols=ncols,
            figsize=figsize,
            title=title,
            units=units,
            start=start,
            end=end,
            shade=shade,
            panel_labels=panel_labels,
        )

    def plot_moments(self, *, ncols=1, **kwargs):
        """Plot conditional variance, skewness and kurtosis on a shared time axis.

        Accepts the figure size, title, units, start, end and shade options of
        ``plot``.
        """
        return self.plot(["variance", "skewness", "kurtosis"], ncols=ncols, **kwargs)

    def plot_volatility(self, kind="volatility", *, residuals=True, **kwargs):
        """Plot the conditional volatility (or variance) through time.

        With ``residuals=True``, the absolute innovations appear as points
        beside the volatility, which shows how the fitted risk tracks the
        size of realized surprises.
        """
        if kind not in ("volatility", "variance"):
            raise ValueError("kind must be 'volatility' or 'variance'")
        column = "volatility_fit" if (kind == "volatility" and residuals) else kind
        return self.plot([column], ncols=1, **kwargs)

    def plot_shapes(self, *, separate=False, **kwargs):
        """Plot the positive and negative gamma shapes p and n.

        ``separate=True`` draws each shape in its own panel.
        """
        return self.plot(["p", "n"] if separate else ["shapes"], ncols=1, **kwargs)

    def plot_fit(self, **kwargs):
        """Plot observations and fitted means, followed by standardized innovations."""
        return self.plot(["mean", "standardized_residual"], ncols=1, **kwargs)

    # -- Inference --------------------------------------------------------------

    def inference(self, cov_type="robust", step=None):
        """Numerical Hessian or sandwich covariance at a regular interior fit.

        ``cov_type="robust"`` gives the sandwich covariance built from the
        scores and the observed information; ``"observed"`` gives the inverse
        observed information. With ``step=None`` the relative
        finite-difference step is 1e-5, retried at 3e-6 and 3e-5 if the
        information matrix fails its checks. The step used is stored in
        ``inference_step``.

        Rejects failed optimizers, active bounds, branch proximity and indefinite
        information. Passing these local checks does not establish a global maximum.
        """
        if cov_type not in ("robust", "observed"):
            raise ValueError("Use robust or observed covariance")
        if not self.converged:
            raise ValueError("Inference requires a converged optimizer result")
        if step is None:
            error = None
            for trial in (1e-5, 3e-6, 3e-5):
                try:
                    return self.inference(cov_type, trial)
                except ValueError as exc:
                    error = exc
                    if "bound" in str(exc) or "branch" in str(exc):
                        break
            raise error
        if not np.isfinite(step) or step <= 0:
            raise ValueError("step must be positive")
        if self.diagnostics["minimum_scaled_gap"] < 1e-5:
            raise ValueError(
                "Too close to a branch point for this finite-difference inference"
            )
        a = self.params.to_numpy()
        k = len(a)
        h = step * np.maximum(abs(a), 1.0)
        if np.any(a - h <= self.bounds[:, 0]) or np.any(a + h >= self.bounds[:, 1]):
            raise ValueError(
                "a parameter is at or near a bound, so the finite-difference "
                "stencil reaches it"
            )
        fast = getattr(self.model, "_log_densities", None)

        def contributions(v):
            if fast is not None:
                try:
                    return np.asarray(fast(v))
                except (FloatingPointError, ArithmeticError) as error:
                    raise ValueError(
                        f"density evaluation failed near the estimate: {error}"
                    ) from error
            return self.model.evaluate(v).log_density.to_numpy()

        f0 = contributions(a)
        H = np.empty((k, k))
        scores = np.empty((self.nobs, k))
        for i in range(k):
            ei = np.eye(k)[i] * h[i]
            plus, minus = contributions(a + ei), contributions(a - ei)
            scores[:, i] = (plus - minus) / (2 * h[i])
            H[i, i] = -(plus.sum() - 2 * f0.sum() + minus.sum()) / h[i] ** 2
            for j in range(i):
                ej = np.eye(k)[j] * h[j]
                H[i, j] = H[j, i] = -(
                    contributions(a + ei + ej).sum()
                    - contributions(a + ei - ej).sum()
                    - contributions(a - ei + ej).sum()
                    + contributions(a - ei - ej).sum()
                ) / (4 * h[i] * h[j])
        if (
            not np.isfinite(H).all()
            or np.min(np.linalg.eigvalsh(H)) <= 0
            or np.linalg.cond(H) > 1e12
        ):
            raise ValueError(
                "Observed information is not well conditioned and positive definite"
            )
        inverse = np.linalg.inv(H)
        covariance = (
            inverse @ scores.T @ scores @ inverse if cov_type == "robust" else inverse
        )
        self.covariance = pd.DataFrame(
            covariance, index=self.params.index, columns=self.params.index
        )
        self.covariance_type = cov_type
        self.inference_error = None
        self.inference_step = step
        return self.parameter_table


def compare_results(results):
    """Compare models evaluated on exactly the same observations and dates."""
    values = list(results.items())
    if not values:
        raise ValueError("No results to compare")
    first = values[0][1]
    rows = []
    for name, r in values:
        if not r.paths.index.equals(first.paths.index) or not np.array_equal(
            r.paths.observed, first.paths.observed
        ):
            raise ValueError(
                "Model comparisons require identical observations and dates"
            )
        rows.append(
            {
                "Model": name,
                "N": r.nobs,
                "Parameters": len(r.params),
                "Log likelihood": r.loglikelihood,
                "AIC": r.aic,
                "BIC": r.bic,
                "HQIC": r.hqic,
                "Converged": r.converged,
                "Seconds": r.elapsed,
            }
        )
    return pd.DataFrame(rows).set_index("Model")
