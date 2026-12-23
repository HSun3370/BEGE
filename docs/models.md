```{raw} html
<div class="bege-eyebrow">Next · Time-varying distributions</div>
```

# BEGE-GARCH and BEGE-EGARCH

The [BEGE density](index.md) describes one innovation. A time-series model
specifies how its two shapes change after new information arrives. We begin
with the full GJR and EGARCH recursions, then illustrate them using selected
quarterly inflation estimates from `Inflation_Dynamics`. Simpler restrictions
are introduced on the [following page](estimation/specifications.md).

## From a density to an inflation model

Write inflation as its conditional mean plus a surprise:

$$\pi_t=\hat\pi_t+u_t,\qquad
\hat\pi_t=E[\pi_t\mid\mathcal F_{t-1}],$$

where $\mathcal F_{t-1}$ is the information available before observing
quarter $t$. The innovation is

$$u_t=\sigma_p(G_{p,t}-p_t)-\sigma_n(G_{n,t}-n_t),$$

with conditionally independent $G_{p,t}\sim\Gamma(p_t,1)$ and
$G_{n,t}\sim\Gamma(n_t,1)$. The shapes $p_t,n_t$ are known at $t-1$;
the positive scales $\sigma_p,\sigma_n$ are fixed parameters.
The conditional variance and standardized surprise are

$$\sigma_t^2=p_t\sigma_p^2+n_t\sigma_n^2,\qquad z_t=u_t/\sigma_t.$$

In particular, $\sigma_t$ is the **total conditional standard deviation**;
it is different from the two gamma scales. Substituting $p_t,n_t$ into the
homepage moment formulas gives conditional skewness and kurtosis at each date.

For an ARX(1,1) mean, the inflation forecast is

$$\hat\pi_t=c+\rho_1\pi_{t-1}+\phi_1SPF_{t-1}.$$

Here $SPF_{t-1}$ is the preceding survey's GDP-deflator forecast assigned to
quarter $t$. The dataset already aligns it with that quarter. ARX(2,2)
adds $\rho_2\pi_{t-2}+\phi_2SPF_{t-2}$. Mean coefficients and shape-process
coefficients are estimated jointly.

## BEGE-GARCH with GJR asymmetry

Split the previous surprise by sign:

$$u_t^+=u_t\mathbf1(u_t>0),\qquad
u_t^-=u_t\mathbf1(u_t\leq0).$$

The **Full BEGE-GJR** specification uses two recursions:

$$\begin{aligned}
p_t&=p_0+\rho_p p_{t-1}
+\frac{\phi_p^+(u_{t-1}^+)^2+\phi_p^-(u_{t-1}^-)^2}{2\sigma_p^2},\\
n_t&=n_0+\rho_n n_{t-1}
+\frac{\phi_n^+(u_{t-1}^+)^2+\phi_n^-(u_{t-1}^-)^2}{2\sigma_n^2}.
\end{aligned}$$

Each update has three ingredients: an intercept, persistence from the previous
shape, and a response to the previous squared surprise. Separate positive-
and negative-surprise loadings allow asymmetric responses. Either sign of
surprise can affect both shapes. The denominator scales the squared surprise
relative to the corresponding gamma component.

| Parameters | Meaning |
|---|---|
| $p_0,n_0$ | Shape intercepts; these are not the initial filtered states |
| $\rho_p,\rho_n$ | Direct persistence in the two shapes |
| $\phi_p^+,\phi_p^-$ | Positive-shape responses to positive and negative surprises |
| $\phi_n^+,\phi_n^-$ | Negative-shape responses to positive and negative surprises |
| $\sigma_p,\sigma_n$ | Fixed gamma scales in both the density and the recursion |

This is implemented as `FullBEGE()` or `volatility="full"`. The source
project imposes nonnegative loadings and
$\rho_j+(\phi_j^++\phi_j^-)/2<1-10^{-6}$ for $j=p,n$.
These are the inherited admissibility restrictions; they should not be read
as a general stationarity theorem for every coupled BEGE process.

## BEGE-EGARCH

EGARCH updates the **logarithms of the shapes**, using the standardized
surprise rather than its unscaled square:

$$\begin{aligned}
\log p_t&=\omega_p+\beta_p\log p_{t-1}
+\alpha_p\bigl(|z_{t-1}|-\sqrt{2/\pi}\bigr)+\gamma_p z_{t-1},\\
\log n_t&=\omega_n+\beta_n\log n_{t-1}
+\alpha_n\bigl(|z_{t-1}|-\sqrt{2/\pi}\bigr)+\gamma_n z_{t-1}.
\end{aligned}$$

Exponentiating produces positive shapes. The coefficient $\beta_j$ controls
log-shape persistence, $\alpha_j$ measures the response to surprise magnitude,
and $\gamma_j$ distinguishes positive from negative surprises. Both updates
use the same $z_{t-1}$, whose denominator depends on both lagged shapes.

The constant $\sqrt{2/\pi}$ is the expected absolute value of a standard normal
draw. It is the fixed centering convention used in `Inflation_Dynamics`;
it need not equal $E[|z_t|\mid\mathcal F_{t-1}]$ under a BEGE density.
The log-shape intercepts are $\omega_p,\omega_n$, distinct from $p_0,n_0$
in the GJR model. This specification is `BEGEEGARCH()` or
`volatility="egarch"`, with the source restriction $\beta_j<1-10^{-6}$.

## How to read the model through time

For each quarter, use the past information to compute $p_t,n_t$ and the
conditional moments. After observing $\pi_t$, calculate
$u_t=\pi_t-\hat\pi_t$. That surprise determines the next quarter's shape
update. Consequently, a displayed conditional variance at date $t$ precedes
that date's surprise; it is not a rolling variance calculated after seeing it.

The reference calculations use the source initialization conventions:
$j_1=j_0/[1-\rho_j-(\phi_j^++\phi_j^-)/2]$ for GJR, and
$\log j_1=\omega_j/(1-\beta_j)$ for EGARCH. These are initialization
conventions, not asserted unconditional means. The numerical shape floor is
$10^{-4}$ and the EGARCH log-shape cap is 50. See
[implementation details](estimation/specifications.md#bounds-and-numerical-guards)
for the parameter bounds and guards.

```{include} _includes/inflation-reference.md
```

```{raw} html
<div class="bege-actions"><a class="md-button md-button--primary" href="estimation/specifications.html">Next · Other BEGE volatility models →</a><a class="md-button" href="examples/inflation.html">Work through inflation estimation →</a></div>
```
