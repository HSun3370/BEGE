```{raw} html
<div class="bege-eyebrow">Learn BEGE · Time-varying distributions</div>
```

# Volatility dynamics

The [BEGE density](density.md) describes a single shock. This page lets the
two shape parameters respond to past shocks, in the way the conditional
variance responds to news in a GARCH model, and writes out every volatility
specification in the package: the Full BEGE-GJR model, three restrictions of
it and BEGE-EGARCH.

## Model specification and notation

We observe a series $y_t$, $t=1,\dots,T$, such as an asset return or an
inflation rate. Let $\mathcal F_{t-1}$ denote the information available at
the end of period $t-1$. The BEGE model is

$$y_t=\mu_{t-1}+u_t,\qquad
u_t=\sigma_p\,(G_{p,t}-p_{t-1})-\sigma_n\,(G_{n,t}-n_{t-1}),$$

$$G_{p,t}\mid\mathcal F_{t-1}\sim\Gamma(p_{t-1},1),\qquad
G_{n,t}\mid\mathcal F_{t-1}\sim\Gamma(n_{t-1},1),$$

with $G_{p,t}$ and $G_{n,t}$ independent conditional on $\mathcal F_{t-1}$.
Here $\mu_{t-1}=E[y_t\mid\mathcal F_{t-1}]$ is the conditional mean of
$y_t$. It can be a constant, $\mu_{t-1}=c$, or a richer function of the
past, such as an autoregression in $y_t$ with predetermined regressors; it
does not enter the BEGE density, which is evaluated at the shock
$u_t=y_t-\mu_{t-1}$. The shock $u_t$ is the sum of a good-environment shock,
$\sigma_p(G_{p,t}-p_{t-1})$, and a bad-environment shock,
$-\sigma_n(G_{n,t}-n_{t-1})$. Each gamma variable is centered at its shape
parameter, which is its conditional mean, so $E[u_t\mid\mathcal F_{t-1}]=0$.

The shape parameters $p_{t-1}$ and $n_{t-1}$ carry the subscript $t-1$
because they are known at the end of period $t-1$: they are the conditional
shapes of the good- and bad-environment components of next period's shock.
The scale parameters $\sigma_p$ and $\sigma_n$ are constant and measured in
the units of $y_t$. Only the shapes vary over time. Because they govern the
form of each component rather than only its size, every conditional moment
varies with them:

$$h_{t-1}\equiv\operatorname{var}_{t-1}(y_t)=\sigma_p^2\,p_{t-1}+\sigma_n^2\,n_{t-1},$$

$$\operatorname{skew}_{t-1}(y_t)=\frac{2\,(\sigma_p^3\,p_{t-1}-\sigma_n^3\,n_{t-1})}{h_{t-1}^{3/2}},\qquad
\operatorname{kurt}_{t-1}(y_t)=3+\frac{6\,(\sigma_p^4\,p_{t-1}+\sigma_n^4\,n_{t-1})}{h_{t-1}^{2}} .$$

All conditional cumulants are linear in $p_{t-1}$ and $n_{t-1}$, so the
model generates time variation in all higher-order moments while imposing a
two-factor structure on them. The specifications below describe how the
shapes respond to the latest shock. The GJR-type models split it by sign,
$u_t^+=\max(u_t,0)$ and $u_t^-=\min(u_t,0)$, so $(u_t^+)^2$ equals the
squared shock when the shock is positive and zero otherwise. BEGE-EGARCH
uses the standardized shock $z_t=u_t/\sqrt{h_{t-1}}$.

The parameter vector $\theta=(\theta_\mu',\ \theta_v')'$ stacks the mean
parameters $\theta_\mu$, for example the constant $c$, and the volatility
parameters $\theta_v$: the coefficients of the shape recursions and the two
scales $\sigma_p$ and $\sigma_n$. As in a GARCH model, the shapes are
deterministic functions of past shocks. Given $\theta$ and starting values,
$p_t$ and $n_t$ are computed recursively from the residuals
$u_t=y_t-\mu_{t-1}$, without filtering the two gamma components separately.
This keeps the model in the GARCH class and its likelihood available in
closed form.

## Log likelihood

The log likelihood is the sum of the log BEGE densities of the shocks,

$$\mathcal L(\theta)=\sum_{t=1}^{T}\log f\bigl(y_t-\mu_{t-1};\ p_{t-1},\ n_{t-1},\ \sigma_p,\ \sigma_n\bigr),$$

where $f$ is the [BEGE density](density.md#probability-density). One
evaluation of $\mathcal L$ requires $T$ density evaluations, each at
different shape parameters. Maximizing it from several starting points and
computing standard errors from numerical derivatives requires many thousands
of likelihood evaluations, and therefore millions of density evaluations. The
density routine must be fast, but also accurate with a negligible failure
rate: even rare erroneous density values can mislead the optimizer.
[Numerical behavior](numerics.md) documents the known limits.

## Full BEGE-GJR

The benchmark asymmetric GARCH model of Glosten, Jagannathan and Runkle
(1993) assumes Gaussian shocks, $u_t\mid\mathcal F_{t-1}\sim N(0,h_{t-1})$,
with

$$h_t=h_0+\rho_h\,h_{t-1}+\phi^+(u_t^+)^2+\phi^-(u_t^-)^2 .$$

When $\phi^->\phi^+$, a negative shock raises next period's variance more
than a positive shock of the same size, the asymmetry typically found in
stock returns. The Full BEGE-GJR model replaces the single variance recursion
with one recursion for each shape:

$$\begin{aligned}
p_t&=p_0+\rho_p\,p_{t-1}+\frac{\phi_p^+(u_t^+)^2+\phi_p^-(u_t^-)^2}{2\sigma_p^2},\\[2pt]
n_t&=n_0+\rho_n\,n_{t-1}+\frac{\phi_n^+(u_t^+)^2+\phi_n^-(u_t^-)^2}{2\sigma_n^2}.
\end{aligned}$$

The intercepts $p_0$ and $n_0$ set the level of the shapes and $\rho_p$ and
$\rho_n$ their persistence. The loadings $\phi_p^+$ and $\phi_p^-$ measure
the response of the good-environment shape to positive and negative shocks,
and $\phi_n^+$ and $\phi_n^-$ those of the bad-environment shape. Either sign
of shock can move either shape, by different amounts. Dividing the squared
shock by $2\sigma_j^2$ expresses it in units of shape $j$. With this
normalization the effect of a squared shock on next period's conditional
variance does not depend on the scales:

$$\frac{\partial h_t}{\partial u_t^2}=
\begin{cases}
(\phi_p^++\phi_n^+)/2, & u_t>0,\\
(\phi_p^-+\phi_n^-)/2, & u_t\leq0 .
\end{cases}$$

The third and fourth conditional cumulants respond by
$\sigma_p\phi_p^\pm-\sigma_n\phi_n^\pm$ and
$3(\sigma_p^2\phi_p^\pm+\sigma_n^2\phi_n^\pm)$ per unit of squared shock.
Asymmetric volatility can therefore come from good volatility, bad
volatility or both, and a shock that loads mainly on $n_t$ raises the
variance and makes the next shock more negatively skewed.

The model nests the volatility dynamics of the Gaussian GJR model. If
$\rho_p=\rho_n=\rho_h$, $\phi_p^+=\phi_n^+=\phi^+$ and
$\phi_p^-=\phi_n^-=\phi^-$, the conditional variance follows the GJR
recursion above with $h_0=\sigma_p^2p_0+\sigma_n^2n_0$, and as the shapes
grow large, with the scales shrinking to keep the variance fixed, the shocks
become conditionally Gaussian.

The Full BEGE-GJR model has ten volatility parameters,
$\theta_v=(p_0,\ n_0,\ \rho_p,\ \rho_n,\ \phi_p^+,\ \phi_p^-,\ \phi_n^+,\ \phi_n^-,\ \sigma_p,\ \sigma_n)'$.
Estimation imposes only the sign restrictions that keep the shapes
positive, $p_0,n_0\geq0$, $\rho_j\in[0,1]$ and $\phi_j^\pm\geq0$, positive
scales, and the admissibility condition
$\rho_j+(\phi_j^++\phi_j^-)/2<1-10^{-6}$ for $j=p,n$, inherited from the
research code rather than derived as a stationarity condition for the
coupled process. The admissibility condition also bounds the loadings
above. The recursion starts from
$p_0/[1-\rho_p-(\phi_p^++\phi_p^-)/2]$ and the analogous value for $n$, a
backcast convention that need not equal the unconditional mean of the shape.
In the package this is `volatility="full"` or the `FullBEGE` class.

## Restricted GJR specifications

Three specifications restrict the Full BEGE-GJR model. Each can be compared
with it on the same sample, although several restrictions set loadings to
zero, the edge of their range, so likelihood-ratio statistics then have
nonstandard distributions.

### BadGood BEGE

Each shape responds to the size of the shock but not its sign,
$\phi_j^+=\phi_j^-=\phi_j$:

$$p_t=p_0+\rho_p\,p_{t-1}+\phi_p\,\frac{u_t^2}{2\sigma_p^2},\qquad
n_t=n_0+\rho_n\,n_{t-1}+\phi_n\,\frac{u_t^2}{2\sigma_n^2}.$$

A positive and a negative shock of the same size move each shape by the same
amount. The two shapes still differ, because each has its own intercept,
persistence, loading and scale, so the model separates good from bad
volatility without making the response depend on the sign of the news. It
has eight volatility parameters,
$\theta_v=(p_0,\ n_0,\ \rho_p,\ \rho_n,\ \phi_p,\ \phi_n,\ \sigma_p,\ \sigma_n)'$,
with the sign restrictions above, the restriction $\rho_j+\phi_j<1-10^{-6}$ and the
starting value $p_0/(1-\rho_p-\phi_p)$ for $p$, analogously for $n$. In the
package: `volatility="badgood"` or `BadGoodBEGE`.

### InflationDeflation BEGE

Each shape responds only to shocks of its own sign,
$\phi_p^-=\phi_n^+=0$:

$$p_t=p_0+\rho_p\,p_{t-1}+\phi_p^+\,\frac{(u_t^+)^2}{2\sigma_p^2},\qquad
n_t=n_0+\rho_n\,n_{t-1}+\phi_n^-\,\frac{(u_t^-)^2}{2\sigma_n^2}.$$

A positive shock thickens only the upper tail of next period's distribution
and a negative shock only the lower tail. The model has eight volatility
parameters,
$\theta_v=(p_0,\ n_0,\ \rho_p,\ \rho_n,\ \phi_p^+,\ \phi_n^-,\ \sigma_p,\ \sigma_n)'$,
with the restrictions $\rho_p+\phi_p^+/2<1-10^{-6}$ and
$\rho_n+\phi_n^-/2<1-10^{-6}$ and the starting values
$p_0/(1-\rho_p-\phi_p^+/2)$ and $n_0/(1-\rho_n-\phi_n^-/2)$. In the package:
`volatility="inflationdeflation"` or `InflationDeflationBEGE`.

### Constant BEGE

Both shapes are constant, $p_t=\bar p$ and $n_t=\bar n$ for all $t$. The
shocks are then independent and identically BEGE distributed, with constant
variance $\bar p\sigma_p^2+\bar n\sigma_n^2$, skewness and kurtosis, and only
the conditional mean of $y_t$ moves over time. The model has four volatility
parameters, $\theta_v=(\bar p,\ \bar n,\ \sigma_p,\ \sigma_n)'$, with
$\bar p,\bar n>0$. It is the baseline for testing whether the
distribution changes over time at all. In the package:
`volatility="constant"` or `ConstantBEGE`.

## BEGE-EGARCH

Following Nelson's (1991) EGARCH model, BEGE-EGARCH specifies the logarithms
of the shapes as functions of the standardized shock
$z_t=u_t/\sqrt{h_{t-1}}$:

$$\begin{aligned}
\ln p_t&=\omega_p+\beta_p\ln p_{t-1}+\alpha_p\bigl(|z_t|-\sqrt{2/\pi}\bigr)+\gamma_p\,z_t,\\[2pt]
\ln n_t&=\omega_n+\beta_n\ln n_{t-1}+\alpha_n\bigl(|z_t|-\sqrt{2/\pi}\bigr)+\gamma_n\,z_t .
\end{aligned}$$

The intercepts $\omega_p$ and $\omega_n$ set the level of the log shapes and
$\beta_p$ and $\beta_n$ their persistence. The coefficients $\alpha_j$
measure the response to the size of the shock and $\gamma_j$ the response to
its sign, so the slope of $\ln j_t$ in $z_t$ is $\alpha_j+\gamma_j$ after a
positive shock and $\gamma_j-\alpha_j$ after a negative one. Because the
recursion is in logs, the shapes are positive without restrictions on the
signs of the coefficients. Both recursions use the same standardized shock,
whose denominator depends on both lagged shapes. The constant
$\sqrt{2/\pi}$ is the mean of $|z_t|$ for a normal variable; under a BEGE
distribution the mean of $|z_t|$ differs, so the term is a centering
convention rather than an exact mean adjustment.

The model has ten volatility parameters,
$\theta_v=(\omega_p,\ \omega_n,\ \beta_p,\ \beta_n,\ \alpha_p,\ \alpha_n,\ \gamma_p,\ \gamma_n,\ \sigma_p,\ \sigma_n)'$.
Estimation imposes $\beta_j\in[0,1-10^{-6})$ and $\alpha_j\geq0$ and leaves
$\omega_j$ and $\gamma_j$ unrestricted, and the recursion starts from
$\ln j=\omega_j/(1-\beta_j)$. BEGE-EGARCH is not nested in the GJR family.
In the package: `volatility="egarch"` or `BEGEEGARCH`.

## The specifications at a glance

| Specification | $p_t$ responds to | $n_t$ responds to | Volatility parameters | Restriction of Full BEGE-GJR |
|---|---|---|---:|---|
| Full BEGE-GJR | $(u_t^+)^2$, $(u_t^-)^2$ | $(u_t^+)^2$, $(u_t^-)^2$ | 10 | — |
| BadGood | $u_t^2$ | $u_t^2$ | 8 | $\phi_j^+=\phi_j^-$ |
| InflationDeflation | $(u_t^+)^2$ | $(u_t^-)^2$ | 8 | $\phi_p^-=\phi_n^+=0$ |
| Constant | — | — | 4 | $\rho_j=\phi_j^\pm=0$, $j_0=\bar j$ |
| BEGE-EGARCH | $\lvert z_t\rvert$, $z_t$, in logs | $\lvert z_t\rvert$, $z_t$, in logs | 10 | not nested |

The total number of estimated parameters adds the mean parameters: one for
a constant mean. The `volatility` argument of `BEGE` selects the
specification:

```python
import bege_current.api as bg

model = bg.BEGE(data, endog="y", volatility="full")  # or "badgood", "inflationdeflation", "constant", "egarch"
result = model.fit()
```

Other restrictions, such as a constant good-environment shape with a
time-varying bad-environment shape, can be added as
[custom volatility processes](guide/advanced.md).

## Dates in the package output

The package stores each conditional moment on the date of the observation
it describes. The row for date $t$ of `result.paths` holds the shapes and
moments of the conditional distribution of $y_t$, which this page writes
$p_{t-1}$, $n_{t-1}$ and $h_{t-1}$. Printed summaries index the shapes the
same way, so they write the Full BEGE-GJR recursion as
`pₜ = p₀ + ρₚ pₜ₋₁ + [φₚ⁺ (uₜ₋₁⁺)² + φₚ⁻ (uₜ₋₁⁻)²] / (2σₚ²)`: the same
model, with every shape subscript one period later.

## Implementation details

### Bounds and numerical guards

`model.bounds` is the parameter space and nothing more. The scales are
positive; shape intercepts, levels and loadings are nonnegative; persistence
lies in $[0,1]$; AR coefficients lie in the range their stationarity
restriction allows; intercepts, regressor coefficients and the EGARCH
$\omega_j$ and $\gamma_j$ are unrestricted. No limit depends on a data set or
on the units of $y_t$. The restrictions that involve several parameters,
AR stationarity and shape persistence, are imposed as constraints.
`fit(bounds=...)` can narrow the search; differential evolution, which needs
a finite box, searches the range of the screened random draws where a limit
is infinite.

The shapes have a floor of $10^{-4}$: each GJR update is
$\max(\cdot,10^{-4})$, and EGARCH log shapes are clipped to
$[\ln10^{-4},\,50]$. `shape_floor`, `log_cap` and an explicit
`initial_state` are constructor options, for example
`bg.FullBEGE(shape_floor=1e-3)`.

### Random starting values

`fit` draws its starting values inside a stable region rather than over the
whole parameter space. Long-run shapes are log-uniform on $[0.3,6]$ with
$\bar p+\bar n>1.5$, which keeps the starts away from the density's branch
point. The least-squares residual variance is split at random between the
two components, which fixes the scales. Total persistence is uniform on
$[0.3,0.99]$ and split at random between $\rho_j$ and the shock loadings.
EGARCH draws $\beta_j\in[0.3,0.97]$, $\alpha_j\in[0,0.8]$ and
$\gamma_j\in[-0.5,0.5]$. Every draw satisfies the restrictions above. These
ranges define where the search begins, not where it may go, and they are
the same for every data set apart from the variance that sets the scales.
Every local search starts from a random draw unless you supply starting
values.
[Estimation](guide/estimate.md) explains how the draws are screened
and searched.

```{raw} html
<div class="bege-actions"><a class="md-button" href="density.html">← The BEGE density</a><a class="md-button md-button--primary" href="getting-started.html">Next · Overview and installation →</a></div>
```
