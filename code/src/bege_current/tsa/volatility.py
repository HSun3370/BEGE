"""Shape processes using the Inflation_Dynamics parameterization.

Each process maps past innovations to the two conditional gamma shapes
``p_t`` and ``n_t``. The two gamma scales ``sigma_p`` and ``sigma_n`` are
always the last two parameters.

Built-in processes define ``coefficients``: the intercepts, persistence and
the loadings on positive and negative shocks, which a compiled recursion
filters quickly. A custom process may instead define ``step`` (one update)
and ``initial`` (the first state); see :class:`ShapeProcess`.
"""

import numpy as np

from ._symbols import symbol

try:
    from numba import njit
except ImportError:

    def njit(*args, **kwargs):
        return lambda func: func


@njit(cache=True)
def _filter(u, initial, coeff, scales, egarch, floor, cap):
    states = np.empty((len(u), 2))
    states[0] = initial
    for t in range(1, len(u)):
        if egarch:
            z = u[t - 1] / np.sqrt(np.sum(states[t - 1] * scales**2))
            h = (
                coeff[0]
                + coeff[1] * np.log(states[t - 1])
                + coeff[2] * (abs(z) - np.sqrt(2 / np.pi))
                + coeff[3] * z
            )
            states[t] = np.exp(np.minimum(np.maximum(h, np.log(floor)), cap))
        else:
            loading = coeff[2] if u[t - 1] > 0 else coeff[3]
            states[t] = np.maximum(
                coeff[0]
                + coeff[1] * states[t - 1]
                + loading * u[t - 1] ** 2 / (2 * scales**2),
                floor,
            )
    return states


# Ranges for random starting values, keyed by parameter-name prefix. A
# subclass may override any entry by exact name in ``start_ranges``.
_DEFAULT_RANGES = {
    "rho": (0.3, 0.95),
    "beta": (0.3, 0.95),
    "phi": (0.01, 0.3),
    "alpha": (0.01, 0.4),
    "gamma": (-0.3, 0.3),
    "omega": (-0.5, 0.5),
    "delta": (-0.3, 0.3),
}

INNOVATION = (
    "Innovation",
    "uₜ = σₚ(Gₚ,ₜ − pₜ) − σₙ(Gₙ,ₜ − nₜ),   Gₚ,ₜ ~ Γ(pₜ, 1),  Gₙ,ₜ ~ Γ(nₜ, 1)",
    r"u_t = \sigma_p\,(G_{p,t}-p_t) - \sigma_n\,(G_{n,t}-n_t),"
    r"\quad G_{p,t}\sim\Gamma(p_t,1),\ G_{n,t}\sim\Gamma(n_t,1)",
)
MOMENTS = [
    ("Moments", "Vₜ = pₜσₚ² + nₜσₙ²", r"V_t = p_t\sigma_p^2 + n_t\sigma_n^2"),
    (
        "",
        "Sₜ = 2(pₜσₚ³ − nₜσₙ³) / Vₜ^(3/2)",
        r"S_t = \frac{2\,(p_t\sigma_p^3 - n_t\sigma_n^3)}{V_t^{3/2}}",
    ),
    (
        "",
        "Kₜ = 3 + 6(pₜσₚ⁴ + nₜσₙ⁴) / Vₜ²",
        r"K_t = 3 + \frac{6\,(p_t\sigma_p^4 + n_t\sigma_n^4)}{V_t^{2}}",
    ),
]


class ShapeProcess:
    """Base class for the two conditional gamma shapes.

    Scales ``sigma_p`` and ``sigma_n`` are the last two parameters.

    To write a new process, subclass and set ``name`` and
    ``parameter_names``. Then either define ``coefficients`` for a
    GJR-type recursion, or define ``step(state, innovation, params)`` and
    ``initial(params)`` for any other recursion. Optionally override
    ``constraints`` (positive values are feasible), ``bounds``,
    ``start_ranges`` (ranges for random starting values) and ``equations``
    (how the process is written in summaries).
    """

    margin = 1e-6
    name = "Shape process"
    egarch = False
    parameter_names = ()
    start_ranges = {}

    def __init__(self, initial_state=None, shape_floor=1e-4, log_cap=50.0):
        if not np.isfinite(shape_floor) or shape_floor <= 0:
            raise ValueError("shape_floor must be positive and finite")
        if not np.isfinite(log_cap) or log_cap <= np.log(shape_floor):
            raise ValueError("log_cap must exceed log(shape_floor)")
        self.shape_floor = float(shape_floor)
        self.log_cap = float(log_cap)
        self.initial_state = (
            None
            if initial_state is None
            else np.asarray(initial_state, dtype=float).copy()
        )
        if self.initial_state is not None and (
            self.initial_state.shape != (2,)
            or not np.isfinite(self.initial_state).all()
            or np.any(self.initial_state <= 0)
        ):
            raise ValueError("initial_state must contain two positive finite shapes")

    @property
    def num_params(self):
        return len(self.parameter_names)

    @property
    def bounds(self):
        """Finite search bounds, chosen by parameter-name prefix."""
        pairs = []
        for name in self.parameter_names:
            if name.startswith("sigma"):
                pair = (1e-5, 2.0)
            elif name.startswith("omega"):
                pair = (-5.0, 5.0)
            elif name.startswith(("gamma", "delta")):
                pair = (-2.0, 2.0)
            elif name.startswith(("rho", "beta")):
                pair = (0.0, 1.0)
            elif name.startswith(("phi", "alpha")):
                pair = (0.0, 2.0)
            else:
                pair = (0.0, 10.0)
            pairs.append(pair)
        return pairs

    def scaled_bounds(self, scale):
        """Bounds with the scale upper limit widened to the data's units.

        ``scale`` is the standard deviation of the innovations. The source
        project's limit of 2 is kept unless 10 standard deviations exceed it.
        """
        pairs = list(self.bounds)
        for i, name in enumerate(self.parameter_names):
            if name.startswith("sigma") and np.isfinite(scale) and scale > 0:
                lo, hi = pairs[i]
                pairs[i] = (lo, max(hi, 10.0 * float(scale)))
        return pairs

    # -- Recursion ------------------------------------------------------------

    def coefficients(self, parameters):
        """Return intercepts, persistence and the two shock loadings.

        The result is a 4×2 array: rows are intercept, persistence, loading
        on positive shocks and loading on negative shocks; columns are the
        positive and negative shapes. Custom processes that define ``step``
        need not define this method.
        """
        raise NotImplementedError(
            f"{type(self).__name__} defines neither coefficients() nor step()"
        )

    def _compiled(self):
        return type(self).step is ShapeProcess.step

    def constraints(self, parameters):
        """Persistence restrictions; every value must be positive."""
        try:
            c = self.coefficients(parameters)
        except NotImplementedError:
            return np.ones(1)
        persistence = c[1] if self.egarch else c[1] + (c[2] + c[3]) / 2
        return 1 - self.margin - persistence

    def validate(self, parameters):
        a = np.asarray(parameters, dtype=float)
        if a.shape != (self.num_params,) or not np.isfinite(a).all():
            raise ValueError("Invalid volatility parameter vector")
        bounds = np.asarray(self.bounds)
        if np.any(a < bounds[:, 0]) or np.any(self.constraints(a) <= 0):
            raise ValueError(
                "Volatility parameters violate bounds or persistence constraints"
            )
        upper = bounds[:, 1].copy()
        # Scale bounds widen with the data; only their positivity is checked here.
        is_scale = np.array([n.startswith("sigma") for n in self.parameter_names])
        if np.any(a[~is_scale] > upper[~is_scale]):
            raise ValueError(
                "Volatility parameters violate bounds or persistence constraints"
            )
        return a

    def initial(self, parameters):
        """First shapes: a backcast from the recursion's long-run level."""
        if self.initial_state is not None:
            return self.initial_state.copy()
        c = self.coefficients(parameters)
        if self.egarch:
            return np.exp(
                np.clip(c[0] / (1 - c[1]), np.log(self.shape_floor), self.log_cap)
            )
        return np.maximum(c[0] / (1 - c[1] - (c[2] + c[3]) / 2), self.shape_floor)

    def filter(self, innovations, parameters):
        """Return the (T, 2) path of shapes ``p_t`` and ``n_t``."""
        a = self.validate(parameters)
        u = np.asarray(innovations, dtype=float)
        if u.ndim != 1 or len(u) == 0 or not np.isfinite(u).all():
            raise ValueError("innovations must be a finite nonempty vector")
        if self._compiled():
            states = _filter(
                u,
                self.initial(a),
                self.coefficients(a),
                a[-2:],
                self.egarch,
                self.shape_floor,
                self.log_cap,
            )
        else:
            states = np.empty((len(u), 2))
            states[0] = self.initial(a)
            for t in range(1, len(u)):
                states[t] = self.step(states[t - 1], u[t - 1], a)
        if not np.isfinite(states).all():
            raise ValueError("Nonfinite shape path")
        return states

    def step(self, state, innovation, parameters):
        """Update the shapes after observing one innovation."""
        c = self.coefficients(parameters)
        scales = np.asarray(parameters[-2:])
        if self.egarch:
            z = innovation / np.sqrt(np.sum(state * scales**2))
            h = (
                c[0]
                + c[1] * np.log(state)
                + c[2] * (abs(z) - np.sqrt(2 / np.pi))
                + c[3] * z
            )
            return np.exp(np.clip(h, np.log(self.shape_floor), self.log_cap))
        return np.maximum(
            c[0]
            + c[1] * state
            + (c[2] if innovation > 0 else c[3]) * innovation**2 / (2 * scales**2),
            self.shape_floor,
        )

    # -- Starting values ----------------------------------------------------

    def starting_values(self, innovations):
        """Deterministic starting values scaled to the innovations."""
        sd = float(np.std(innovations))
        scale = sd / np.sqrt(3) if np.isfinite(sd) and sd > 0 else 1.0
        values = {
            "p0": 0.15,
            "n0": 0.075,
            "rho_p": 0.8,
            "rho_n": 0.8,
            "phi_p": 0.1,
            "phi_n": 0.1,
            "phi_p_plus": 0.1,
            "phi_p_minus": 0.15,
            "phi_n_plus": 0.1,
            "phi_n_minus": 0.15,
            "p_bar": 2.0,
            "n_bar": 1.0,
            "omega_p": 0.1 * np.log(2),
            "omega_n": 0.0,
            "beta_p": 0.9,
            "beta_n": 0.9,
            "alpha_p": 0.1,
            "alpha_n": 0.1,
            "gamma_p": 0.03,
            "gamma_n": -0.03,
            "sigma_p": scale,
            "sigma_n": scale,
        }
        draws = self._generic_draw(np.random.default_rng(0), sd**2, midpoint=True)
        return np.array(
            [
                values.get(k, draws[i]) if k in values else draws[i]
                for i, k in enumerate(self.parameter_names)
            ]
        )

    def random_start(self, rng, variance):
        """Draw one feasible random starting vector.

        ``variance`` is the innovation variance implied by a least-squares
        fit of the mean. Shapes, scales and persistence are drawn from
        stable ranges, and the draw is repeated until it is feasible.
        """
        bounds = np.asarray(self.bounds, dtype=float)
        for _ in range(500):
            a = np.asarray(self._draw(rng, float(variance)), dtype=float)
            is_scale = np.array([n.startswith("sigma") for n in self.parameter_names])
            low = bounds[:, 0] + 1e-6
            high = np.where(is_scale, np.inf, bounds[:, 1] - 1e-6)
            a = np.clip(a, low, high)
            try:
                self.validate(a)
                state = self.initial(a)
            except (ValueError, NotImplementedError, FloatingPointError):
                continue
            if np.isfinite(state).all() and np.all(state > 0):
                return a
        raise RuntimeError(f"Could not draw feasible starting values for {self.name}")

    def _draw(self, rng, variance):
        """Draw raw starting values; built-in processes override this."""
        return self._generic_draw(rng, variance)

    def _generic_draw(self, rng, variance, midpoint=False):
        """Draw by parameter-name conventions, for custom processes."""
        sd = np.sqrt(variance) if np.isfinite(variance) and variance > 0 else 1.0
        bounds = np.asarray(self.bounds, dtype=float)
        values = []
        for (lo, hi), name in zip(bounds, self.parameter_names):
            if name in self.start_ranges:
                low, high = self.start_ranges[name]
            elif name.startswith("sigma"):
                low, high = 0.3 * sd, 0.9 * sd
            else:
                prefix = name.split("_")[0]
                low, high = _DEFAULT_RANGES.get(
                    prefix, (0.05 * max(hi, 1.0) / 10, 0.1 * max(hi, 1.0))
                )
            values.append((low + high) / 2 if midpoint else rng.uniform(low, high))
        return np.array(values)

    @staticmethod
    def _shape_components(rng, variance):
        """Long-run shapes, scales and persistence for a random start."""
        while True:
            shapes = np.exp(rng.uniform(np.log(0.3), np.log(6.0), 2))
            if shapes.sum() > 1.5:
                break
        share = rng.uniform(0.15, 0.85)
        sigma = np.sqrt(np.array([share, 1 - share]) * variance / shapes)
        persistence = rng.uniform(0.3, 0.99, 2)
        # Persistence may come from the AR term, the shock loadings or both.
        ar_share = rng.uniform(0.0, 1.0, 2)
        rho = ar_share * persistence
        loading = (1 - ar_share) * persistence  # Average of the two loadings.
        split = rng.uniform(0.0, 1.0, 2)
        plus, minus = 2 * loading * split, 2 * loading * (1 - split)
        return shapes, sigma, persistence, rho, loading, plus, minus

    # -- Presentation -------------------------------------------------------

    def equations(self):
        """Rows of (label, Unicode, LaTeX) describing the recursion."""
        return [
            (
                "Shapes",
                f"(pₜ, nₜ) follow the {self.name} recursion",
                r"(p_t, n_t)\ \text{follow the " + self.name + r" recursion}",
            )
        ]

    def parameter_symbol(self, name):
        return symbol(name)


def _gjr(j, plus, minus, same=False):
    """Unicode and LaTeX for one GJR-type shape recursion."""
    js = {"p": "ₚ", "n": "ₙ"}[j]
    head_u = f"{j}ₜ = {j}₀ + ρ{js} {j}ₜ₋₁"
    head_l = rf"{j}_t = {j}_0 + \rho_{j}\,{j}_{{t-1}}"
    terms_u, terms_l = [], []
    if same:
        terms_u.append(f"φ{js} uₜ₋₁²")
        terms_l.append(rf"\phi_{j}\,u_{{t-1}}^2")
    else:
        if plus:
            terms_u.append(f"φ{js}⁺ (uₜ₋₁⁺)²")
            terms_l.append(rf"\phi_{j}^{{+}}(u_{{t-1}}^{{+}})^2")
        if minus:
            terms_u.append(f"φ{js}⁻ (uₜ₋₁⁻)²")
            terms_l.append(rf"\phi_{j}^{{-}}(u_{{t-1}}^{{-}})^2")
    body_u = " + ".join(terms_u)
    body_u = f"[{body_u}]" if len(terms_u) > 1 else body_u
    return (
        f"{head_u} + {body_u} / (2σ{js}²)",
        rf"{head_l} + \frac{{{' + '.join(terms_l)}}}{{2\sigma_{j}^2}}",
    )


_SIGNS = (
    "",
    "uₜ⁺ = max(uₜ, 0),  uₜ⁻ = min(uₜ, 0)",
    r"u_t^{+}=\max(u_t,0),\quad u_t^{-}=\min(u_t,0)",
)


class ConstantBEGE(ShapeProcess):
    """Time-invariant positive and negative shapes."""

    name = "Constant BEGE"
    parameter_names = ("p_bar", "n_bar", "sigma_p", "sigma_n")

    def coefficients(self, parameters):
        return np.array([parameters[:2], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])

    def validate(self, parameters):
        a = super().validate(parameters)
        if np.any(a[:2] <= 0):
            raise ValueError("Constant shapes must be positive")
        return a

    def filter(self, innovations, parameters):
        a = self.validate(parameters)
        u = np.asarray(innovations, dtype=float)
        if u.ndim != 1 or len(u) == 0 or not np.isfinite(u).all():
            raise ValueError("Invalid innovations")
        return np.tile(a[:2], (len(u), 1))

    def initial(self, parameters):
        return np.asarray(parameters[:2], dtype=float).copy()

    def step(self, state, innovation, parameters):
        return self.initial(parameters)

    def _draw(self, rng, variance):
        shapes, sigma, *_ = self._shape_components(rng, variance)
        return np.r_[shapes, sigma]

    def equations(self):
        return [("Shapes", "pₜ = p̄,   nₜ = n̄", r"p_t = \bar{p},\quad n_t = \bar{n}")]


class FullBEGE(ShapeProcess):
    """Separate positive and negative shock responses for each shape."""

    name = "Full BEGE"
    parameter_names = (
        "p0",
        "n0",
        "rho_p",
        "rho_n",
        "phi_p_plus",
        "phi_p_minus",
        "phi_n_plus",
        "phi_n_minus",
        "sigma_p",
        "sigma_n",
    )

    def coefficients(self, a):
        return np.array([a[:2], a[2:4], [a[4], a[6]], [a[5], a[7]]])

    def _draw(self, rng, variance):
        shapes, sigma, persistence, rho, _, plus, minus = self._shape_components(
            rng, variance
        )
        intercept = shapes * (1 - persistence)
        return np.r_[intercept, rho, plus[0], minus[0], plus[1], minus[1], sigma]

    def equations(self):
        p, n = _gjr("p", True, True), _gjr("n", True, True)
        return [("Shapes", *p), ("", *n), _SIGNS]


class BadGoodBEGE(ShapeProcess):
    """Each shape responds to the squared innovation with its own loading."""

    name = "BadGood BEGE"
    parameter_names = (
        "p0",
        "n0",
        "rho_p",
        "rho_n",
        "phi_p",
        "phi_n",
        "sigma_p",
        "sigma_n",
    )

    def coefficients(self, a):
        return np.array([a[:2], a[2:4], a[4:6], a[4:6]])

    def _draw(self, rng, variance):
        shapes, sigma, persistence, rho, loading, *_ = self._shape_components(
            rng, variance
        )
        return np.r_[shapes * (1 - persistence), rho, loading, sigma]

    def equations(self):
        p, n = _gjr("p", 0, 0, same=True), _gjr("n", 0, 0, same=True)
        return [("Shapes", *p), ("", *n)]


class InflationDeflationBEGE(ShapeProcess):
    """Positive shocks update p and negative shocks update n."""

    name = "InflationDeflation BEGE"
    parameter_names = (
        "p0",
        "n0",
        "rho_p",
        "rho_n",
        "phi_p_plus",
        "phi_n_minus",
        "sigma_p",
        "sigma_n",
    )

    def coefficients(self, a):
        return np.array([a[:2], a[2:4], [a[4], 0.0], [0.0, a[5]]])

    def _draw(self, rng, variance):
        shapes, sigma, persistence, rho, loading, *_ = self._shape_components(
            rng, variance
        )
        return np.r_[shapes * (1 - persistence), rho, 2 * loading, sigma]

    def equations(self):
        p, n = _gjr("p", True, False), _gjr("n", False, True)
        return [("Shapes", *p), ("", *n), _SIGNS]


class BEGEEGARCH(ShapeProcess):
    """Coupled log-shape recursions with fixed sqrt(2/pi) centering."""

    name = "BEGE EGARCH"
    egarch = True
    parameter_names = (
        "omega_p",
        "omega_n",
        "beta_p",
        "beta_n",
        "alpha_p",
        "alpha_n",
        "gamma_p",
        "gamma_n",
        "sigma_p",
        "sigma_n",
    )

    def coefficients(self, a):
        return np.array(a[:8]).reshape(4, 2)

    def _draw(self, rng, variance):
        shapes, sigma, *_ = self._shape_components(rng, variance)
        beta = rng.uniform(0.3, 0.97, 2)
        alpha = rng.uniform(0.0, 0.8, 2)
        gamma = rng.uniform(-0.5, 0.5, 2)
        omega = np.log(shapes) * (1 - beta)
        return np.r_[omega, beta, alpha, gamma, sigma]

    def equations(self):
        rows = []
        for j, js in (("p", "ₚ"), ("n", "ₙ")):
            rows.append(
                (
                    "Shapes" if j == "p" else "",
                    f"ln {j}ₜ = ω{js} + β{js} ln {j}ₜ₋₁ + α{js}(|zₜ₋₁| − √(2/π)) + γ{js} zₜ₋₁",
                    rf"\ln {j}_t = \omega_{j} + \beta_{j}\ln {j}_{{t-1}}"
                    rf" + \alpha_{j}\big(|z_{{t-1}}|-\sqrt{{2/\pi}}\big) + \gamma_{j}\,z_{{t-1}}",
                )
            )
        rows.append(
            (
                "",
                "zₜ = uₜ / √(pₜσₚ² + nₜσₙ²)",
                r"z_t = u_t\big/\sqrt{p_t\sigma_p^2 + n_t\sigma_n^2}",
            )
        )
        return rows


SPECIFICATIONS = {
    "constant": ConstantBEGE,
    "badgood": BadGoodBEGE,
    "inflationdeflation": InflationDeflationBEGE,
    "full": FullBEGE,
    "egarch": BEGEEGARCH,
}
ALIASES = {
    "const": "constant",
    "bad-good": "badgood",
    "bad_good": "badgood",
    "inflation-deflation": "inflationdeflation",
    "inflation_deflation": "inflationdeflation",
    "gjr": "full",
    "fullbege": "full",
    "bege-gjr": "full",
    "bege-garch": "full",
    "begeegarch": "egarch",
    "bege-egarch": "egarch",
}


def volatility_from_name(name):
    """Return a shape process for a name such as ``"full"`` or ``"egarch"``."""
    key = str(name).strip().lower().replace(" ", "")
    key = ALIASES.get(key, key)
    if key not in SPECIFICATIONS:
        raise ValueError(
            f"Unknown specification {name}; choose constant, badgood, "
            "inflationdeflation, full (also 'gjr') or egarch"
        )
    return SPECIFICATIONS[key]()
