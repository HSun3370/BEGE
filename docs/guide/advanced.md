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
<div class="bege-nb-prompt">In [18]:</div>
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
<div class="bege-nb-prompt bege-nb-out">Out [18]:</div><div class="bege-nb-output"><div>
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
<div class="bege-nb-prompt">In [19]:</div>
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
<div class="bege-nb-prompt">In [20]:</div>
```

```python
common = bg.BEGE(data, endog="Inflation", exog="SPF", lags=1, start="1969Q2", volatility=CommonPersistenceBEGE()).fit(seed=20261222)
print(common.summary())
```


```{raw} html
<div class="bege-nb-output"><pre>=======================================================================================
                             BEGE model results: Inflation
=======================================================================================
Model specification
---------------------------------------------------------------------------------------
Mean         Inflationₜ = c + ρ₁ Inflationₜ₋₁ + φ₁ SPFₜ + uₜ
Innovation   uₜ = σₚ(Gₚ,ₜ − pₜ) − σₙ(Gₙ,ₜ − nₜ),   Gₚ,ₜ ~ Γ(pₜ, 1),  Gₙ,ₜ ~ Γ(nₜ, 1)
Shapes       pₜ = p₀ + ρ pₜ₋₁ + φₚ uₜ₋₁² / (2σₚ²)
             nₜ = n₀ + ρ nₜ₋₁ + φₙ uₜ₋₁² / (2σₙ²)
Moments      Vₜ = pₜσₚ² + nₜσₙ²
             Sₜ = 2(pₜσₚ³ − nₜσₙ³) / Vₜ^(3/2)
             Kₜ = 3 + 6(pₜσₚ⁴ + nₜσₙ⁴) / Vₜ²
=======================================================================================
Mean model
---------------------------------------------------------------------------------------
                        coef   std err       z  P&gt;|z|    [0.025    0.975]
c     Intercept       0.1542    0.0991   1.556  0.120   -0.0401    0.3485
ρ₁    Inflationₜ₋₁    0.1641    0.0896   1.831  0.067   -0.0115    0.3397
φ₁    SPFₜ            0.7478    0.1084   6.900  0.000    0.5354    0.9603
=======================================================================================
Volatility model
---------------------------------------------------------------------------------------
                                      coef   std err       z  P&gt;|z|    [0.025    0.975]
p₀    Good shape: intercept         1.1077    0.5431   2.039  0.041    0.0432    2.1722
n₀    Bad shape: intercept          0.1202    0.0948   1.268  0.205   -0.0657    0.3060
ρ     Persistence of both shapes    0.3077    0.1065   2.890  0.004    0.0990    0.5165
φₚ    Good shape: loading on u²     0.1783    0.1132   1.574  0.115   -0.0437    0.4002
φₙ    Bad shape: loading on u²      0.6573    0.0935   7.033  0.000    0.4741    0.8404
σₚ    Good-environment scale        0.2885    0.0890   3.243  0.001    0.1141    0.4628
σₙ    Bad-environment scale         0.4369    0.1547   2.825  0.005    0.1337    0.7401
=======================================================================================
Estimation
---------------------------------------------------------------------------------------
Dep. variable:                   Inflation   Log likelihood:                   -179.060
Mean model:                         ARX(1)   AIC:                               378.121
Volatility model:  Common-persistence BEGE   BIC:                               412.501
Distribution:                         BEGE   HQIC:                              391.989
Method:                 Maximum likelihood   Df model:                               10
Optimizer:                           SLSQP   Converged:                             Yes
Sample:                    1969Q2 – 2026Q3   Local searches:               5 (best: #5)
Frequency:                       Quarterly   Screened starts:                       200
No. observations:                      230   Random seed:                      20261222
Covariance:              Robust (sandwich)   Time:                             124.18 s
=======================================================================================
Conditional moments over the sample
---------------------------------------------------------------------------------------
                    Mean      Min       5%      25%   Median     75%     95%     Max
Variance Vₜ        0.411    0.168    0.174    0.198    0.256   0.395   1.095   7.330
Volatility √Vₜ     0.591    0.410    0.417    0.445    0.506   0.629   1.046   2.707
Skewness Sₜ       0.0196  -0.6153  -0.4327  -0.3232  -0.0231  0.3406  0.5971  0.6808
Kurtosis Kₜ        5.703    3.136    3.868    5.148    5.969   6.479   6.704   6.761
Good shape pₜ      2.220    1.604    1.620    1.681    1.831   2.160   3.980  19.966
Bad shape nₜ       1.184    0.181    0.206    0.304    0.545   1.123   4.000  29.694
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

The new process works wherever a precanned one does: random starting values,
every optimizer, standard errors, the summary and the plots. Because it
imposes one restriction on BadGood BEGE, $\rho_p=\rho_n$, an interior
restriction, the likelihood-ratio test has the standard $\chi^2(1)$
distribution:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [21]:</div>
```

```python
lr = 2 * (fits["BadGood"].llf - common.llf)
print(f"LR = {lr:.3f}, p-value = {stats.chi2.sf(lr, 1):.3f}")
```


```{raw} html
<div class="bege-nb-output"><pre>LR = 3.176, p-value = 0.075
</pre></div>
```

:::::

The test does not reject a common persistence at the 5% level ($p=0.075$),
although it would at 10%. BadGood estimates the two persistences at 0.56 and
0.27, and the common estimate is 0.31. With 230 quarters the data cannot tell
these apart sharply.

For any other recursion, define `step(state, u, params)`, one update of the
two shapes after a shock, and `initial(params)`, the first state, instead of
`coefficients`; `constraints` (feasible when positive) and `start_ranges`
(ranges for the random starts) add restrictions and starting regions, and
`equations` writes the process into the summary. Such processes are
filtered in Python and are slower to estimate than compiled GJR-type ones.

## A new model: risk in the mean

Changes beyond the shape process belong in a subclass of `bg.BEGE`. A
classic question for inflation is whether uncertainty raises inflation
itself, as in the theory of Cukierman and Meltzer (1986), in which a central
bank with discretion inflates more when the public is less certain about its
aims. The in-mean model of Engle, Lilien and Robins (1987) tests this by
letting the conditional mean depend on the conditional variance,

$$\pi_t=c+\rho_1\,\pi_{t-1}+\phi_1\,\mathrm{SPF}_t+\lambda\,V_{t-1}+u_t .$$

Declare the new coefficient in `extra_parameters` with its bounds and
override `conditional_inputs`, which maps a parameter vector to the shocks,
the conditional means and the shapes. Because $V_{t-1}$ depends on past
shocks, which depend on past means, the mean and the shapes are computed
together, one period at a time.

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [22]:</div>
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
<div class="bege-nb-prompt">In [23]:</div>
```

```python
in_mean = BEGEInMean(data, endog="Inflation", exog="SPF", lags=1, start="1969Q2", volatility="full")
in_mean_fit = in_mean.fit(start_params=dict(result.params, lam=0.0), n_starts=3, seed=20261222)
print(in_mean_fit.summary())
```


```{raw} html
<div class="bege-nb-output"><pre>========================================================================================
                             BEGE model results: Inflation
========================================================================================
Model specification
----------------------------------------------------------------------------------------
Mean         Inflationₜ = c + ρ₁ Inflationₜ₋₁ + φ₁ SPFₜ + λ Vₜ + uₜ
Innovation   uₜ = σₚ(Gₚ,ₜ − pₜ) − σₙ(Gₙ,ₜ − nₜ),   Gₚ,ₜ ~ Γ(pₜ, 1),  Gₙ,ₜ ~ Γ(nₜ, 1)
Shapes       pₜ = p₀ + ρₚ pₜ₋₁ + [φₚ⁺ (uₜ₋₁⁺)² + φₚ⁻ (uₜ₋₁⁻)²] / (2σₚ²)
             nₜ = n₀ + ρₙ nₜ₋₁ + [φₙ⁺ (uₜ₋₁⁺)² + φₙ⁻ (uₜ₋₁⁻)²] / (2σₙ²)
             uₜ⁺ = max(uₜ, 0),  uₜ⁻ = min(uₜ, 0)
Moments      Vₜ = pₜσₚ² + nₜσₙ²
             Sₜ = 2(pₜσₚ³ − nₜσₙ³) / Vₜ^(3/2)
             Kₜ = 3 + 6(pₜσₚ⁴ + nₜσₙ⁴) / Vₜ²
========================================================================================
Mean model
----------------------------------------------------------------------------------------
                        coef   std err       z  P&gt;|z|    [0.025    0.975]
c     Intercept       0.1577         —       —      —         —         —
ρ₁    Inflationₜ₋₁    0.0525         —       —      —         —         —
φ₁    SPFₜ            0.7943         —       —      —         —         —
========================================================================================
Additional parameters
----------------------------------------------------------------------------------------
          coef   std err       z  P&gt;|z|    [0.025    0.975]
λ       0.2582         —       —      —         —         —
========================================================================================
Volatility model
----------------------------------------------------------------------------------------
                                       coef   std err       z  P&gt;|z|    [0.025    0.975]
p₀    Good shape: intercept          0.0521         —       —      —         —         —
n₀    Bad shape: intercept           0.0467         —       —      —         —         —
ρₚ    Good shape: persistence        0.9569         —       —      —         —         —
ρₙ    Bad shape: persistence         0.4966         —       —      —         —         —
φₚ⁺   Good shape: loading, u &gt; 0  5.146e-19         —       —      —         —         —
φₚ⁻   Good shape: loading, u ≤ 0     0.0270         —       —      —         —         —
φₙ⁺   Bad shape: loading, u &gt; 0      0.9719         —       —      —         —         —
φₙ⁻   Bad shape: loading, u ≤ 0   3.510e-18         —       —      —         —         —
σₚ    Good-environment scale         0.2841         —       —      —         —         —
σₙ    Bad-environment scale          0.5334         —       —      —         —         —
========================================================================================
Estimation
----------------------------------------------------------------------------------------
Dep. variable:                   Inflation   Log likelihood:                   -170.827
Mean model:                         ARX(1)   AIC:                               369.653
Volatility model:                Full BEGE   BIC:                               417.787
Distribution:                         BEGE   HQIC:                              389.069
Method:                 Maximum likelihood   Df model:                               14
Optimizer:                           SLSQP   Converged:                             Yes
Sample:                    1969Q2 – 2026Q3   Local searches:               3 (best: #2)
Frequency:                       Quarterly   Screened starts:                       280
No. observations:                      230   Random seed:                      20261222
Covariance:                   Not computed   Time:                              45.30 s
========================================================================================
Conditional moments over the sample
----------------------------------------------------------------------------------------
                     Mean      Min       5%      25%  Median     75%     95%     Max
Variance Vₜ         0.380    0.149    0.157    0.199   0.254   0.403   1.100   2.491
Volatility √Vₜ      0.579    0.387    0.397    0.446   0.504   0.635   1.048   1.578
Skewness Sₜ       -0.0076  -0.9613  -0.8987  -0.6803  0.0877  0.6042  0.7482  0.7879
Kurtosis Kₜ         6.308    3.663    4.426    5.465   6.388   7.218   7.749   8.125
Good shape pₜ       2.003    1.406    1.461    1.563   1.801   2.165   3.425   4.721
Bad shape nₜ        0.769    0.093    0.096    0.125   0.284   0.730   3.365   8.354
========================================================================================
Notes:
[1] Optimizer message: Optimization terminated successfully
[2] Standard errors were not computed: a parameter is at or near a bound, so the finite-
    difference stencil reaches it.
[3] Kurtosis includes 3, the normal value. Moment quantiles describe variation over the
    sample, not parameter uncertainty.
</pre></div>
```

:::::

The estimate of $\lambda$ is positive: a quarter with a conditional variance
one (pp)² higher would have expected inflation 0.26 pp higher. The two
loadings that the Full model estimates near zero, $\phi_p^+$ and $\phi_n^-$,
are now on the boundary, so the summary withholds the standard errors and
says why (note 2). A likelihood-ratio test does not need them, and
$\lambda=0$ is an interior restriction, so $\chi^2(1)$ is a reasonable
reference distribution:

:::::{container} bege-nb-cell


```{raw} html
<div class="bege-nb-prompt">In [24]:</div>
```

```python
lr = 2 * (in_mean_fit.llf - result.llf)
print(f"LR = {lr:.3f}, p-value = {stats.chi2.sf(lr, 1):.3f}")
```


```{raw} html
<div class="bege-nb-output"><pre>LR = 1.586, p-value = 0.208
</pre></div>
```

:::::

The test does not reject $\lambda=0$: in these data, uncertainty does not
raise expected inflation beyond what lagged inflation and the SPF forecast
already predict. The forecasters may already account for it.

The subclass reuses the data handling, the random starts, every
optimizer, the standard errors, the summary, with a table for the additional
parameter, and every plot. Two methods may need attention: `simulate`
follows the precanned recursions, so override it for new dynamics, and
`constraints` can be extended by appending new restrictions, feasible when
positive, to `super().constraints(params)`.


```{raw} html
<div class="bege-actions"><a class="md-button" href="analyze.html">← 5. Conditional distributions</a><a class="md-button md-button--primary" href="../examples/index.html">Next · Numerical examples →</a></div>
```

The outputs on this page come from the executed [guide notebook](../_static/examples/getting-started.ipynb).
