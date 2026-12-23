# Advanced: customize the model

The prepared specifications cover common cases. This page shows three ways
to go further while keeping the precise density: use the density alone,
write a new shape process, or subclass `bg.BEGE` to change the model and
keep estimation, the summary and the plots.

## Use the density alone

`bege_logpdf` evaluates the log density of
$u=\sigma_p(G_p-p)-\sigma_n(G_n-n)$ at any points, and
`bege_logpdf_with_partials` adds its derivatives with respect to
$(u, p, n, \sigma_p, \sigma_n)$. Any likelihood can be built from them. Here,
an iid sample is fitted by scipy with the analytical gradient:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [36]:</div>
```

```python
from scipy.optimize import minimize

u = bg.bege_rvs(2.0, 1.0, 0.5, 0.8, size=2000, random_state=1)


def negative_loglik(theta):
    p, n, sigma_p, sigma_n = np.exp(theta)  # positive parameters
    logpdf, partials = bg.bege_logpdf_with_partials(u, p, n, sigma_p, sigma_n)
    gradient = partials[:, 1:].sum(axis=0) * np.exp(theta)  # chain rule
    return -logpdf.sum(), -gradient


fit = minimize(negative_loglik, np.log([1.0, 1.0, 0.5, 0.5]), jac=True, method="BFGS")
pd.Series(np.exp(fit.x), index=["p", "n", "sigma_p", "sigma_n"]).round(3)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [36]:</div><div class="bege-nb-output"><pre>p          2.255
n          1.009
sigma_p    0.469
sigma_n    0.814
dtype: float64</pre></div>
```

:::::

The estimates are close to the values that generated the sample (2, 1, 0.5
and 0.8). `bege_moments` returns the variance, skewness and kurtosis of any
parameters.

## A new shape process

Subclass `bg.ShapeProcess`, name the parameters (the two scales last), and
write one update step and the first state. This process lets each shape
respond to the absolute innovation instead of its square:

$$p_t=p_0+\rho_p\,p_{t-1}+\phi_p\,|u_{t-1}|/\sigma_p,\qquad
n_t=n_0+\rho_n\,n_{t-1}+\phi_n\,|u_{t-1}|/\sigma_n.$$

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [37]:</div>
```

```python
class AbsoluteBEGE(bg.ShapeProcess):
    """Shapes respond to the absolute value of the last innovation."""

    name = "Absolute-value BEGE"
    parameter_names = ("p0", "n0", "rho_p", "rho_n", "phi_p", "phi_n", "sigma_p", "sigma_n")
    start_ranges = {"phi_p": (0.0, 0.5), "phi_n": (0.0, 0.5)}

    def step(self, state, u, params):
        p0, n0, rho_p, rho_n, phi_p, phi_n, sigma_p, sigma_n = params
        p = p0 + rho_p * state[0] + phi_p * abs(u) / sigma_p
        n = n0 + rho_n * state[1] + phi_n * abs(u) / sigma_n
        return np.maximum([p, n], self.shape_floor)

    def initial(self, params):
        p0, n0, rho_p, rho_n = params[:4]
        return np.array([p0 / (1 - rho_p), n0 / (1 - rho_n)])

    def constraints(self, params):
        return 1 - self.margin - np.asarray(params[2:4])  # persistence below one

    def equations(self):
        return [
            ("Shapes", "pₜ = p₀ + ρₚ pₜ₋₁ + φₚ |uₜ₋₁| / σₚ",
             r"p_t = p_0 + \rho_p\,p_{t-1} + \phi_p\,|u_{t-1}|/\sigma_p"),
            ("", "nₜ = n₀ + ρₙ nₜ₋₁ + φₙ |uₜ₋₁| / σₙ",
             r"n_t = n_0 + \rho_n\,n_{t-1} + \phi_n\,|u_{t-1}|/\sigma_n"),
        ]
```

:::::

The new process works wherever a prepared one does, including random
starting values (drawn from `start_ranges` and default ranges by parameter
name) and the summary:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [38]:</div>
```

```python
absolute = bg.BEGE(
    data, endog="Inflation", exog="SPF", lags=1, volatility=AbsoluteBEGE(), start="1969Q2"
).fit(seed=20261222)
print(absolute.summary())
```


```{raw} html
<div class="bege-nb-output"><pre>====================================================================================
                           BEGE model results: Inflation
====================================================================================
Model specification
------------------------------------------------------------------------------------
Mean         Inflationₜ = c + ρ₁ Inflationₜ₋₁ + φ₁ SPFₜ + uₜ
Innovation   uₜ = σₚ(Gₚ,ₜ − pₜ) − σₙ(Gₙ,ₜ − nₜ),   Gₚ,ₜ ~ Γ(pₜ, 1),  Gₙ,ₜ ~ Γ(nₜ, 1)
Shapes       pₜ = p₀ + ρₚ pₜ₋₁ + φₚ |uₜ₋₁| / σₚ
             nₜ = n₀ + ρₙ nₜ₋₁ + φₙ |uₜ₋₁| / σₙ
Moments      Vₜ = pₜσₚ² + nₜσₙ²
             Sₜ = 2(pₜσₚ³ − nₜσₙ³) / Vₜ^(3/2)
             Kₜ = 3 + 6(pₜσₚ⁴ + nₜσₙ⁴) / Vₜ²
====================================================================================
Mean model
------------------------------------------------------------------------------------
                           coef   std err       z  P&gt;|z|    [0.025    0.975]
c      Intercept         0.1521         —       —      —         —         —
rho_1  Inflation[t-1]    0.2330         —       —      —         —         —
phi_1  SPF               0.6890         —       —      —         —         —
====================================================================================
Volatility model
------------------------------------------------------------------------------------
                              coef   std err       z  P&gt;|z|    [0.025    0.975]
p0       p intercept        1.3098         —       —      —         —         —
n0       n intercept     1.042e-17         —       —      —         —         —
rho_p    p persistence      0.0603         —       —      —         —         —
rho_n    n persistence      0.1780         —       —      —         —         —
phi_p    p loading          0.6837         —       —      —         —         —
phi_n    n loading          0.7064         —       —      —         —         —
sigma_p  positive scale     0.2865         —       —      —         —         —
sigma_n  negative scale     0.5056         —       —      —         —         —
====================================================================================
Estimation
------------------------------------------------------------------------------------
Dep. variable:                 Inflation   Log likelihood:                 -177.801
Mean model:                       ARX(1)   AIC:                             377.603
Volatility model:    Absolute-value BEGE   BIC:                             415.422
Distribution:                       BEGE   HQIC:                            392.858
Method:               Maximum likelihood   Df model:                             11
Optimizer:                         SLSQP   Converged:                           Yes
Sample:                  1969Q2 – 2026Q3   Local searches:             5 (best: #2)
Frequency:                     Quarterly   Screened starts:                     220
No. observations:                    230   Random seed:                    20261222
Covariance:                 Not computed   Time:                            18.54 s
====================================================================================
Conditional moments over the sample
------------------------------------------------------------------------------------
                        Mean     Min      5%     25%  Median    75%    95%     Max
Variance               0.391   0.114   0.153   0.220   0.317  0.470  0.891   2.439
Volatility             0.599   0.338   0.391   0.469   0.563  0.685  0.944   1.562
Skewness              -0.059  -0.459  -0.386  -0.338  -0.204  0.086  0.684   1.694
Kurtosis               5.969   3.466   4.264   5.188   5.979  6.864  7.475   7.681
p (positive shape)     2.487   1.394   1.505   1.770   2.193  2.805  4.403  11.311
n (negative shape)     0.731   0.000   0.114   0.286   0.536  0.925  2.081   5.908
====================================================================================
Notes:
[1] Optimizer message: Optimization terminated successfully
[2] Standard errors were not computed: a parameter is at or near a bound, so the
    finite-difference stencil reaches it.
[3] Kurtosis includes 3, the normal value. Moment quantiles describe variation over
    the sample, not parameter uncertainty.
</pre></div>
```

:::::

For a GJR-type recursion, define `coefficients(params)` instead of `step`
and `initial`, as the prepared processes do. The package then filters it
with compiled code.

## A new model: subclass `BEGE`

Changes beyond the shape process, such as a mean that depends on risk,
belong in a subclass of `bg.BEGE`. Declare any new coefficients in
`extra_parameters` with their bounds, and override `conditional_inputs`,
which maps a parameter vector to the residuals, conditional means and
shapes. This BEGE-in-mean model adds $\lambda V_t$ to the mean, so inflation
can rise with inflation uncertainty:

$$\pi_t=c+\rho_1\pi_{t-1}+\phi_1\mathrm{SPF}_t+\lambda V_t+u_t.$$

The variance $V_t$ depends on past innovations, which depend on past means,
so the mean and shapes are computed together, one quarter at a time.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [39]:</div>
```

```python
class BEGEInMean(bg.BEGE):
    """BEGE model whose conditional mean includes lambda times the variance."""

    extra_parameters = {"lam": (-5.0, 5.0)}  # name: (lower, upper)

    def conditional_inputs(self, params):
        mean, extra, vol = self.split_params(params)
        base = self.offset + self.design @ mean  # the ARX part
        sigma_p, sigma_n = vol[-2:]
        state = self.volatility.initial(vol)
        u, mu, shapes = np.empty(self.nobs), np.empty(self.nobs), np.empty((self.nobs, 2))
        for t in range(self.nobs):
            shapes[t] = state
            variance = state[0] * sigma_p**2 + state[1] * sigma_n**2
            mu[t] = base[t] + extra["lam"] * variance
            u[t] = self.y[t] - mu[t]
            state = self.volatility.step(state, u[t], vol)
        return u, mu, shapes[:, 0], shapes[:, 1]

    def equations(self):
        rows = super().equations()
        label, text, latex = rows[0]
        rows[0] = (label, text.replace(" + uₜ", " + λ Vₜ + uₜ"),
                   latex.replace(" + u_t", r" + \lambda V_t + u_t"))
        return rows
```

:::::

With $\lambda=0$ the model is the Full BEGE model of step 3, so its estimates
make a natural starting point; two random starts are added for safety.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [40]:</div>
```

```python
in_mean_model = BEGEInMean(
    data, endog="Inflation", exog="SPF", lags=1, volatility="full", start="1969Q2"
)
start = dict(result.params, lam=0.0)  # step 3 estimates, with lambda = 0
in_mean = in_mean_model.fit(start_params=start, n_starts=3, seed=20261222)
print(in_mean.summary())
```


```{raw} html
<div class="bege-nb-output"><pre>=======================================================================================
                             BEGE model results: Inflation
=======================================================================================
Model specification
---------------------------------------------------------------------------------------
Mean         Inflationₜ = c + ρ₁ Inflationₜ₋₁ + φ₁ SPFₜ + λ Vₜ + uₜ
Innovation   uₜ = σₚ(Gₚ,ₜ − pₜ) − σₙ(Gₙ,ₜ − nₜ),   Gₚ,ₜ ~ Γ(pₜ, 1),  Gₙ,ₜ ~ Γ(nₜ, 1)
Shapes       pₜ = p₀ + ρₚ pₜ₋₁ + [φₚ⁺ (uₜ₋₁⁺)² + φₚ⁻ (uₜ₋₁⁻)²] / (2σₚ²)
             nₜ = n₀ + ρₙ nₜ₋₁ + [φₙ⁺ (uₜ₋₁⁺)² + φₙ⁻ (uₜ₋₁⁻)²] / (2σₙ²)
             uₜ⁺ = max(uₜ, 0),  uₜ⁻ = min(uₜ, 0)
Moments      Vₜ = pₜσₚ² + nₜσₙ²
             Sₜ = 2(pₜσₚ³ − nₜσₙ³) / Vₜ^(3/2)
             Kₜ = 3 + 6(pₜσₚ⁴ + nₜσₙ⁴) / Vₜ²
=======================================================================================
Mean model
---------------------------------------------------------------------------------------
                           coef   std err       z  P&gt;|z|    [0.025    0.975]
c      Intercept         0.1474         —       —      —         —         —
rho_1  Inflation[t-1]    0.0768         —       —      —         —         —
phi_1  SPF               0.7885         —       —      —         —         —
=======================================================================================
Additional parameters
---------------------------------------------------------------------------------------
          coef   std err       z  P&gt;|z|    [0.025    0.975]
lam     0.2388         —       —      —         —         —
=======================================================================================
Volatility model
---------------------------------------------------------------------------------------
                                   coef   std err       z  P&gt;|z|    [0.025    0.975]
p0           p intercept         0.0570         —       —      —         —         —
n0           n intercept         0.0484         —       —      —         —         —
rho_p        p persistence       0.9547         —       —      —         —         —
rho_n        n persistence       0.4936         —       —      —         —         —
phi_p_plus   p loading, u &gt; 0    0.0000         —       —      —         —         —
phi_p_minus  p loading, u ≤ 0    0.0248         —       —      —         —         —
phi_n_plus   n loading, u &gt; 0    0.9664         —       —      —         —         —
phi_n_minus  n loading, u ≤ 0    0.0112         —       —      —         —         —
sigma_p      positive scale      0.2880         —       —      —         —         —
sigma_n      negative scale      0.5184         —       —      —         —         —
=======================================================================================
Estimation
---------------------------------------------------------------------------------------
Dep. variable:                   Inflation   Log likelihood:                   -170.865
Mean model:                         ARX(1)   AIC:                               369.731
Volatility model:                Full BEGE   BIC:                               417.864
Distribution:                         BEGE   HQIC:                              389.147
Method:                 Maximum likelihood   Df model:                               14
Optimizer:                           SLSQP   Converged:                             Yes
Sample:                    1969Q2 – 2026Q3   Local searches:               3 (best: #1)
Frequency:                       Quarterly   Screened starts:                       280
No. observations:                      230   Random seed:                      20261222
Covariance:                   Not computed   Time:                               6.21 s
=======================================================================================
Conditional moments over the sample
---------------------------------------------------------------------------------------
                        Mean      Min       5%      25%  Median     75%     95%     Max
Variance               0.376    0.152    0.160    0.198   0.253   0.398   1.070   2.409
Volatility             0.577    0.390    0.399    0.445   0.503   0.631   1.034   1.552
Skewness              0.0199  -0.9126  -0.8525  -0.6369  0.1020  0.6261  0.7636  0.8099
Kurtosis               6.231    3.647    4.393    5.523   6.359   7.024   7.548   7.833
p (positive shape)     1.937    1.426    1.469    1.560   1.760   2.066   3.170   4.370
n (negative shape)     0.803    0.097    0.102    0.137   0.306   0.823   3.526   8.521
=======================================================================================
Notes:
[1] Optimizer message: Optimization terminated successfully
[2] Standard errors were not computed: a parameter is at or near a bound, so the
    finite-difference stencil reaches it.
[3] Kurtosis includes 3, the normal value. Moment quantiles describe variation over the
    sample, not parameter uncertainty.
</pre></div>
```

:::::

The subclass reuses the data handling, the random starts, every
optimization method, standard errors, the summary (with a table for the
additional parameters) and every plot. Two methods may need attention in a
subclass: `simulate` follows the prepared mean and shape recursions, so
override it for new dynamics; and `constraints` can be extended by calling
`super().constraints(params)` and appending new restrictions, each feasible
when positive.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [41]:</div>
```

```python
fig = in_mean.plot_moments(units="pp")
```


```{raw} html
<div class="bege-nb-output bege-nb-figure"><img src="../_static/examples/getting-started-notebook-41-0.png" alt="Plot from executed notebook cell 41: the example data, density, parameter recovery or conditional moments."></div>
```

:::::


```{raw} html
<div class="bege-actions"><a class="md-button" href="analyze.html">← 5. Analyze conditional paths</a><a class="md-button md-button--primary" href="../examples/inflation.html">Next · Inflation example →</a></div>
```

The outputs on this page come from the executed [guide notebook](../_static/examples/getting-started.ipynb).
