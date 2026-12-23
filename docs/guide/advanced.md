```{raw} html
<div class="bege-eyebrow">User manual · Advanced</div>
```

# Beyond the precanned models

The precanned specifications cover the common cases. Three levels of
customization keep the exact density and the estimation machinery: use the
density inside another model, write a new shape recursion, or change the
model itself.

## The density inside another model

When the BEGE distribution is one block of a larger model, such as a
regime-switching model, a panel, a term-structure model or a Bayesian
sampler, use the density directly. `bege_logpdf` evaluates the log density of
$u=\sigma_p(G_p-p)-\sigma_n(G_n-n)$ at any points, and
`bege_logpdf_with_partials` adds its derivatives with respect to
$(u,p,n,\sigma_p,\sigma_n)$, so any likelihood built from it can have an
analytical gradient. A minimal example fits an iid sample by maximum
likelihood:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [16]:</div>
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
pd.Series(np.exp(fit.x), index=["p", "n", "σₚ", "σₙ"]).rename("Estimate").to_frame().round(3)
```


```{raw} html
<div class="bege-nb-prompt bege-nb-out">Out [16]:</div><div class="bege-nb-output"><div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Estimate</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>p</th>
      <td>2.255</td>
    </tr>
    <tr>
      <th>n</th>
      <td>1.009</td>
    </tr>
    <tr>
      <th>σₚ</th>
      <td>0.469</td>
    </tr>
    <tr>
      <th>σₙ</th>
      <td>0.814</td>
    </tr>
  </tbody>
</table>
</div></div>
```

:::::

The estimates are close to the values that generated the sample, 2, 1, 0.5
and 0.8.

## A new shape recursion

A new process is a subclass of `bg.ShapeProcess` that names its parameters,
with the two scales last. For a recursion of the GJR type, in which each
shape responds linearly to its own lag and to the squared positive and
negative shocks, it is enough to say how the parameters map into the four
rows intercept, persistence, loading on $(u^+)^2$ and loading on $(u^-)^2$,
one column per shape. The package then filters it with compiled code and
imposes persistence below one. This process restricts BadGood BEGE to a
common persistence, so good and bad volatility decay at the same rate:

$$p_t=p_0+\rho\,p_{t-1}+\phi_p\,\frac{u_{t-1}^2}{2\sigma_p^2},\qquad
n_t=n_0+\rho\,n_{t-1}+\phi_n\,\frac{u_{t-1}^2}{2\sigma_n^2}.$$

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [17]:</div>
```

```python
class CommonPersistenceBEGE(bg.ShapeProcess):
    """BadGood BEGE with one persistence parameter for both shapes."""

    name = "Common-persistence BEGE"
    parameter_names = ("p0", "n0", "rho", "phi_p", "phi_n", "sigma_p", "sigma_n")
    descriptions = {"rho": "Persistence of both shapes"}

    def coefficients(self, a):
        p0, n0, rho, phi_p, phi_n = a[:5]
        # Rows: intercept, persistence, loading on (u⁺)², loading on (u⁻)²; columns: p, n
        return np.array([[p0, n0], [rho, rho], [phi_p, phi_n], [phi_p, phi_n]])

    def equations(self):  # how the summary writes the process
        return [("Shapes", "pₜ = p₀ + ρ pₜ₋₁ + φₚ uₜ₋₁² / (2σₚ²)",
                 r"p_t = p_0 + \rho\,p_{t-1} + \phi_p\,u_{t-1}^2/(2\sigma_p^2)"),
                ("", "nₜ = n₀ + ρ nₜ₋₁ + φₙ uₜ₋₁² / (2σₙ²)",
                 r"n_t = n_0 + \rho\,n_{t-1} + \phi_n\,u_{t-1}^2/(2\sigma_n^2)")]
```

:::::

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [18]:</div>
```

```python
common = bg.BEGE(data, endog="y", exog="x", exog_lags=[1], lags=1, volatility=CommonPersistenceBEGE()).fit(seed=20261222)
print(common.summary())
```


```{raw} html
<div class="bege-nb-output"><pre>========================================================================================
                                 BEGE model results: y
========================================================================================
Model specification
----------------------------------------------------------------------------------------
Mean         yₜ = c + ρ₁ yₜ₋₁ + φ₁ xₜ₋₁ + uₜ
Innovation   uₜ = σₚ(Gₚ,ₜ − pₜ) − σₙ(Gₙ,ₜ − nₜ),   Gₚ,ₜ ~ Γ(pₜ, 1),  Gₙ,ₜ ~ Γ(nₜ, 1)
Shapes       pₜ = p₀ + ρ pₜ₋₁ + φₚ uₜ₋₁² / (2σₚ²)
             nₜ = n₀ + ρ nₜ₋₁ + φₙ uₜ₋₁² / (2σₙ²)
Moments      Vₜ = pₜσₚ² + nₜσₙ²
             Sₜ = 2(pₜσₚ³ − nₜσₙ³) / Vₜ^(3/2)
             Kₜ = 3 + 6(pₜσₚ⁴ + nₜσₙ⁴) / Vₜ²
========================================================================================
Mean model
----------------------------------------------------------------------------------------
                     coef   std err       z  P&gt;|z|    [0.025    0.975]
c     Intercept    0.5292    0.0624   8.477  0.000    0.4069    0.6516
ρ₁    yₜ₋₁         0.1306    0.0294   4.436  0.000    0.0729    0.1882
φ₁    xₜ₋₁         0.5385    0.0492  10.949  0.000    0.4421    0.6349
========================================================================================
Volatility model
----------------------------------------------------------------------------------------
                                      coef   std err       z  P&gt;|z|    [0.025    0.975]
p₀    Good shape: intercept         0.8961    0.3359   2.667  0.008    0.2376    1.5545
n₀    Bad shape: intercept          0.2572    0.1118   2.300  0.021    0.0380    0.4764
ρ     Persistence of both shapes    0.5483    0.1036   5.291  0.000    0.3452    0.7515
φₚ    Good shape: loading on u²     0.2110    0.0620   3.402  0.001    0.0894    0.3325
φₙ    Bad shape: loading on u²      0.2457    0.0852   2.883  0.004    0.0786    0.4127
σₚ    Good-environment scale        0.8761    0.1156   7.576  0.000    0.6494    1.1027
σₙ    Bad-environment scale         1.5245    0.1982   7.692  0.000    1.1360    1.9130
========================================================================================
Estimation
----------------------------------------------------------------------------------------
Dep. variable:                           y   Log likelihood:                  -2629.095
Mean model:                         ARX(1)   AIC:                              5278.191
Volatility model:  Common-persistence BEGE   BIC:                              5329.083
Distribution:                         BEGE   HQIC:                             5297.362
Method:                 Maximum likelihood   Df model:                               10
Optimizer:                           SLSQP   Converged:                             Yes
Sample:                  1926-02 – 2025-12   Local searches:               5 (best: #1)
Frequency:                         Monthly   Screened starts:                       200
No. observations:                     1199   Random seed:                      20261222
Covariance:              Robust (sandwich)   Time:                              55.54 s
========================================================================================
Conditional moments over the sample
----------------------------------------------------------------------------------------
                     Mean      Min       5%      25%   Median      75%      95%      Max
Variance Vₜ         5.661    2.907    3.132    3.589    4.503    6.278   12.791   27.929
Volatility √Vₜ      2.305    1.705    1.770    1.894    2.122    2.506    3.576    5.285
Skewness Sₜ       -0.2742  -0.2938  -0.2919  -0.2910  -0.2870  -0.2682  -0.2105  -0.1505
Kurtosis Kₜ         4.970    3.342    3.741    4.485    5.043    5.533    5.877    6.083
Good shape pₜ       3.678    2.020    2.156    2.431    2.981    4.049    7.969   17.081
Bad shape nₜ        1.221    0.583    0.636    0.741    0.953    1.364    2.872    6.376
========================================================================================
Notes:
[1] Optimizer message: Optimization terminated successfully
[2] Standard errors use the robust sandwich covariance from numerical scores and
    Hessian.
[3] Kurtosis includes 3, the normal value. Moment quantiles describe variation over the
    sample, not parameter uncertainty.
</pre></div>
```

:::::

The new process works wherever a precanned one does: random starting values,
every optimizer, standard errors, the summary and the plots. Because it
imposes one restriction on BadGood BEGE, $\rho_p=\rho_n$, an interior
restriction, the likelihood-ratio test has the standard $\chi^2(1)$
distribution:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [19]:</div>
```

```python
lr = 2 * (fits["BadGood"].llf - common.llf)
print(f"LR = {lr:.3f}, p-value = {stats.chi2.sf(lr, 1):.3f}")
```


```{raw} html
<div class="bege-nb-output"><pre>LR = 0.734, p-value = 0.391
</pre></div>
```

:::::

The test does not reject a common persistence; the true values, 0.55 and
0.45, are close.

For any other recursion, define `step(state, u, params)`, one update of the
two shapes after a shock, and `initial(params)`, the first state, instead of
`coefficients`; `constraints` (feasible when positive) and `start_ranges`
(ranges for the random starts) add restrictions and starting regions, and
`equations` writes the process into the summary. Such processes are
filtered in Python and are slower to estimate than compiled GJR-type ones.

## A new model: risk in the mean

Changes beyond the shape process belong in a subclass of `bg.BEGE`. A
classic example is a risk–return trade-off, as in the ARCH-in-mean model of
Engle, Lilien and Robins (1987): the conditional mean rises with the
conditional variance,

$$y_t=c+\rho_1\,y_{t-1}+\phi_1\,x_{t-1}+\lambda\,V_{t-1}+u_t .$$

Declare the new coefficient in `extra_parameters` with its bounds and
override `conditional_inputs`, which maps a parameter vector to the shocks,
the conditional means and the shapes. Because $V_{t-1}$ depends on past
shocks, which depend on past means, the mean and the shapes are computed
together, one period at a time.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [20]:</div>
```

```python
class BEGEInMean(bg.BEGE):
    """BEGE model whose conditional mean includes lambda times the variance."""

    extra_parameters = {"lam": (-np.inf, np.inf)}  # name: (lower, upper)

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

With $\lambda=0$ the model is the Full model of step 3, so its estimates are
a natural start; three random starts are added for safety.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [21]:</div>
```

```python
in_mean = BEGEInMean(data, endog="y", exog="x", exog_lags=[1], lags=1, volatility="full")
in_mean_fit = in_mean.fit(start_params=dict(result.params, lam=0.0), n_starts=3, seed=20261222)
print(in_mean_fit.summary())
```


```{raw} html
<div class="bege-nb-output"><pre>=======================================================================================
                                 BEGE model results: y
=======================================================================================
Model specification
---------------------------------------------------------------------------------------
Mean         yₜ = c + ρ₁ yₜ₋₁ + φ₁ xₜ₋₁ + λ Vₜ + uₜ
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
c     Intercept    0.4509    0.1298   3.473  0.001    0.1964    0.7053
ρ₁    yₜ₋₁         0.1585    0.0309   5.131  0.000    0.0979    0.2190
φ₁    xₜ₋₁         0.5235    0.0490  10.683  0.000    0.4275    0.6196
=======================================================================================
Additional parameters
---------------------------------------------------------------------------------------
          coef   std err       z  P&gt;|z|    [0.025    0.975]
λ       0.0106    0.0233   0.454  0.650   -0.0351    0.0563
=======================================================================================
Volatility model
---------------------------------------------------------------------------------------
                                      coef   std err       z  P&gt;|z|    [0.025    0.975]
p₀    Good shape: intercept         0.5224    0.1980   2.638  0.008    0.1343    0.9105
n₀    Bad shape: intercept          0.3264    0.1262   2.586  0.010    0.0790    0.5739
ρₚ    Good shape: persistence       0.6731    0.0771   8.736  0.000    0.5221    0.8242
ρₙ    Bad shape: persistence        0.4542    0.1183   3.840  0.000    0.2224    0.6861
φₚ⁺   Good shape: loading, u &gt; 0    0.2802    0.0859   3.263  0.001    0.1119    0.4486
φₚ⁻   Good shape: loading, u ≤ 0    0.0626    0.0583   1.073  0.283   -0.0517    0.1769
φₙ⁺   Bad shape: loading, u &gt; 0     0.0426    0.1101   0.387  0.699   -0.1731    0.2583
φₙ⁻   Bad shape: loading, u ≤ 0     0.4920    0.1274   3.864  0.000    0.2424    0.7416
σₚ    Good-environment scale        0.9238    0.1154   8.005  0.000    0.6976    1.1500
σₙ    Bad-environment scale         1.5936    0.2186   7.289  0.000    1.1651    2.0222
=======================================================================================
Estimation
---------------------------------------------------------------------------------------
Dep. variable:                           y   Log likelihood:                  -2624.925
Mean model:                         ARX(1)   AIC:                              5277.851
Volatility model:                Full BEGE   BIC:                              5349.100
Distribution:                         BEGE   HQIC:                             5304.691
Method:                 Maximum likelihood   Df model:                               14
Optimizer:                           SLSQP   Converged:                             Yes
Sample:                  1926-02 – 2025-12   Local searches:               3 (best: #1)
Frequency:                         Monthly   Screened starts:                       280
No. observations:                     1199   Random seed:                      20261222
Covariance:              Robust (sandwich)   Time:                              47.74 s
=======================================================================================
Conditional moments over the sample
---------------------------------------------------------------------------------------
                     Mean      Min       5%      25%   Median      75%     95%     Max
Variance Vₜ         5.707    2.959    3.211    3.690    4.512    6.262  12.707  31.778
Volatility √Vₜ      2.317    1.720    1.792    1.921    2.124    2.502   3.565   5.637
Skewness Sₜ       -0.2845  -0.6818  -0.6072  -0.4450  -0.3091  -0.1476  0.1106  0.2482
Kurtosis Kₜ         5.136    3.327    3.798    4.562    5.209    5.754   6.193   6.515
Good shape pₜ       3.274    1.655    1.822    2.112    2.601    3.621   6.895  20.412
Bad shape nₜ        1.147    0.602    0.625    0.681    0.805    1.162   3.021   9.538
=======================================================================================
Notes:
[1] Optimizer message: Optimization terminated successfully
[2] Standard errors use the robust sandwich covariance from numerical scores and
    Hessian.
[3] Kurtosis includes 3, the normal value. Moment quantiles describe variation over the
    sample, not parameter uncertainty.
</pre></div>
```

:::::

The data were generated without a risk premium, and the estimate of
$\lambda$ is small and not significantly different from zero. The subclass reuses the data handling, the random starts, every
optimizer, the standard errors, the summary, with a table for the additional
parameter, and every plot. Two methods may need attention: `simulate`
follows the precanned recursions, so override it for new dynamics, and
`constraints` can be extended by appending new restrictions, feasible when
positive, to `super().constraints(params)`.


```{raw} html
<div class="bege-actions"><a class="md-button" href="analyze.html">← 5. Conditional distributions</a><a class="md-button md-button--primary" href="../examples/index.html">Next · Numerical examples →</a></div>
```

The outputs on this page come from the executed [guide notebook](../_static/examples/getting-started.ipynb).
