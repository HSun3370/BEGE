# Other BEGE volatility models

The [preceding page](../models.md) introduced Full BEGE-GJR and BEGE-EGARCH
with selected inflation estimates. This page writes out all five volatility
processes in the package, from the simplest to the most general: the
equations, the parameters, the restrictions imposed during estimation and the
starting state of each recursion.

## What every model shares

An observed series is its conditional mean plus a BEGE innovation,

$$y_t=\mu_t+u_t,\qquad
u_t=\sigma_p\,(G_{p,t}-p_t)-\sigma_n\,(G_{n,t}-n_t),$$

where, conditional on the information $\mathcal F_{t-1}$ available before
period $t$,

$$G_{p,t}\sim\Gamma(p_t,1),\qquad G_{n,t}\sim\Gamma(n_t,1),
\qquad G_{p,t}\perp G_{n,t}.$$

The mean $\mu_t$ (zero, a constant or ARX) is specified separately and
estimated jointly. The scales $\sigma_p,\sigma_n>0$ are constant. The
shapes $p_t$ and $n_t$ are known at $t-1$; **the five models differ only in
how the shapes are updated.** Given the shapes, the conditional moments of
the innovation are

$$V_t=p_t\sigma_p^2+n_t\sigma_n^2,\qquad
S_t=\frac{2\,(p_t\sigma_p^3-n_t\sigma_n^3)}{V_t^{3/2}},\qquad
K_t=3+\frac{6\,(p_t\sigma_p^4+n_t\sigma_n^4)}{V_t^{2}}.$$

The GJR-type models split the previous innovation by sign,

$$u_{t-1}^+=\max(u_{t-1},0),\qquad u_{t-1}^-=\min(u_{t-1},0),$$

so $(u_{t-1}^+)^2$ is the squared surprise when it was positive and zero
otherwise, and $(u_{t-1}^-)^2$ is the squared surprise when it was zero or
negative. Dividing a squared surprise by $2\sigma_j^2$ expresses it in the
units of shape $j$.

| Model | `volatility=` | Class | Volatility parameters |
|---|---|---|---|
| [Constant BEGE](#constant-bege) | `"constant"` | `ConstantBEGE` | 4 |
| [BadGood BEGE](#badgood-bege) | `"badgood"` | `BadGoodBEGE` | 8 |
| [InflationDeflation BEGE](#inflationdeflation-bege) | `"inflationdeflation"` | `InflationDeflationBEGE` | 8 |
| [Full BEGE-GJR](#full-bege-gjr) | `"full"` | `FullBEGE` | 10 |
| [BEGE-EGARCH](#bege-egarch) | `"egarch"` | `BEGEEGARCH` | 10 |

## Constant BEGE

Both shapes are fixed:

$$p_t=\bar p,\qquad n_t=\bar n\qquad\text{for all }t.$$

**Parameters (4):** $\theta=(\bar p,\ \bar n,\ \sigma_p,\ \sigma_n)$.

**Restrictions:** $0<\bar p\le10$ and $0<\bar n\le10$.

**Implications:** the innovations are independent and identically BEGE
distributed, with constant variance
$V=\bar p\sigma_p^2+\bar n\sigma_n^2$, constant skewness and constant
kurtosis. Only the conditional mean of $y_t$ moves over time. The model is a
baseline for testing whether the distribution changes at all, and it is the
model to use for an iid sample.

```python
model = bg.BEGE(data, endog="Inflation", exog="SPF", lags=1, volatility="constant")
```

## BadGood BEGE

Each shape responds to the size of the previous surprise, whatever its sign:

$$\begin{aligned}
p_t&=p_0+\rho_p\,p_{t-1}+\phi_p\,\frac{u_{t-1}^2}{2\sigma_p^2},\\[2pt]
n_t&=n_0+\rho_n\,n_{t-1}+\phi_n\,\frac{u_{t-1}^2}{2\sigma_n^2}.
\end{aligned}$$

**Parameters (8):**
$\theta=(p_0,\ n_0,\ \rho_p,\ \rho_n,\ \phi_p,\ \phi_n,\ \sigma_p,\ \sigma_n)$.

| Parameter | Role | Range |
|---|---|---|
| $p_0,\ n_0$ | intercepts | $[0,10]$ |
| $\rho_p,\ \rho_n$ | persistence | $[0,1]$ |
| $\phi_p,\ \phi_n$ | loading on the squared surprise | $[0,2]$ |

**Restriction:** $\rho_j+\phi_j<1-10^{-6}$ for $j=p,n$.

**Starting state:** $j_1=j_0/(1-\rho_j-\phi_j)$.

**Implications:** a positive and a negative surprise of the same size move
each shape by the same amount, $\phi_j u_{t-1}^2/(2\sigma_j^2)$. The two
shapes still differ, because each has its own intercept, persistence,
loading and scale, so the model can separate a "good" environment
(positive shape) from a "bad" one (negative shape) without making the
response depend on the sign of the news. It is the Full model with
$\phi_j^+=\phi_j^-=\phi_j$.

## InflationDeflation BEGE

Each shape responds only to surprises of its own sign:

$$\begin{aligned}
p_t&=p_0+\rho_p\,p_{t-1}+\phi_p^+\,\frac{(u_{t-1}^+)^2}{2\sigma_p^2},\\[2pt]
n_t&=n_0+\rho_n\,n_{t-1}+\phi_n^-\,\frac{(u_{t-1}^-)^2}{2\sigma_n^2}.
\end{aligned}$$

Written case by case,

$$\text{if }u_{t-1}>0:\quad
\begin{cases}
p_t=p_0+\rho_p p_{t-1}+\phi_p^+u_{t-1}^2/(2\sigma_p^2)\\
n_t=n_0+\rho_n n_{t-1}
\end{cases}\qquad
\text{if }u_{t-1}\le0:\quad
\begin{cases}
p_t=p_0+\rho_p p_{t-1}\\
n_t=n_0+\rho_n n_{t-1}+\phi_n^-u_{t-1}^2/(2\sigma_n^2).
\end{cases}$$

**Parameters (8):**
$\theta=(p_0,\ n_0,\ \rho_p,\ \rho_n,\ \phi_p^+,\ \phi_n^-,\ \sigma_p,\ \sigma_n)$,
with the same ranges as BadGood.

**Restrictions:** $\rho_p+\phi_p^+/2<1-10^{-6}$ and
$\rho_n+\phi_n^-/2<1-10^{-6}$.

**Starting state:** $p_1=p_0/(1-\rho_p-\phi_p^+/2)$ and
$n_1=n_0/(1-\rho_n-\phi_n^-/2)$.

**Implications:** an upward surprise thickens only the right tail and a
downward surprise only the left tail. For inflation this separates upside
(inflation) risk from downside (deflation) risk. It is the Full model with
$\phi_p^-=\phi_n^+=0$.

## Full BEGE-GJR

Both shapes respond to both signs, each with its own loading:

$$\begin{aligned}
p_t&=p_0+\rho_p\,p_{t-1}
+\frac{\phi_p^+(u_{t-1}^+)^2+\phi_p^-(u_{t-1}^-)^2}{2\sigma_p^2},\\[2pt]
n_t&=n_0+\rho_n\,n_{t-1}
+\frac{\phi_n^+(u_{t-1}^+)^2+\phi_n^-(u_{t-1}^-)^2}{2\sigma_n^2}.
\end{aligned}$$

Written case by case, the loading that applies is chosen by the sign of the
previous surprise:

$$j_t=j_0+\rho_j\,j_{t-1}+
\begin{cases}
\phi_j^+\,u_{t-1}^2/(2\sigma_j^2) & \text{if }u_{t-1}>0,\\
\phi_j^-\,u_{t-1}^2/(2\sigma_j^2) & \text{if }u_{t-1}\le0,
\end{cases}\qquad j=p,n.$$

**Parameters (10):**
$\theta=(p_0,\ n_0,\ \rho_p,\ \rho_n,\ \phi_p^+,\ \phi_p^-,\ \phi_n^+,\ \phi_n^-,\ \sigma_p,\ \sigma_n)$.

| Parameter | Role | Range |
|---|---|---|
| $p_0,\ n_0$ | intercepts (not the starting shapes) | $[0,10]$ |
| $\rho_p,\ \rho_n$ | persistence | $[0,1]$ |
| $\phi_p^+,\ \phi_p^-$ | positive shape: loadings on positive and negative surprises | $[0,2]$ |
| $\phi_n^+,\ \phi_n^-$ | negative shape: loadings on positive and negative surprises | $[0,2]$ |

**Restriction:** $\rho_j+(\phi_j^++\phi_j^-)/2<1-10^{-6}$ for $j=p,n$, the
source project's admissibility condition.

**Starting state:** $j_1=j_0/[1-\rho_j-(\phi_j^++\phi_j^-)/2]$. This is a
backcast convention; with sign-dependent loadings it need not equal the
exact unconditional mean of the shape.

**Implications:** the most general GJR form. Either sign of surprise can
move either tail, and by different amounts, so the model can capture, for
example, a large negative surprise that raises downside risk more than
upside risk. Constant, BadGood and InflationDeflation are all restrictions
of it, so they can be compared with it on the same sample. Several of these
restrictions set loadings to zero, the edge of their range, so
likelihood-ratio statistics then have nonstandard distributions.

## BEGE-EGARCH

The logarithms of the shapes respond to the standardized surprise:

$$z_{t}=\frac{u_{t}}{\sqrt{p_{t}\sigma_p^2+n_{t}\sigma_n^2}},$$

$$\begin{aligned}
\ln p_t&=\omega_p+\beta_p\ln p_{t-1}
+\alpha_p\bigl(|z_{t-1}|-\sqrt{2/\pi}\bigr)+\gamma_p\,z_{t-1},\\[2pt]
\ln n_t&=\omega_n+\beta_n\ln n_{t-1}
+\alpha_n\bigl(|z_{t-1}|-\sqrt{2/\pi}\bigr)+\gamma_n\,z_{t-1}.
\end{aligned}$$

Case by case, the response of $\ln j_t$ to the previous surprise is linear
in $z_{t-1}$ with a kink at zero:

$$\ln j_t=\omega_j-\alpha_j\sqrt{2/\pi}+\beta_j\ln j_{t-1}+
\begin{cases}
(\alpha_j+\gamma_j)\,z_{t-1} & \text{if }z_{t-1}>0,\\
(\gamma_j-\alpha_j)\,z_{t-1} & \text{if }z_{t-1}\le0.
\end{cases}$$

**Parameters (10):**
$\theta=(\omega_p,\ \omega_n,\ \beta_p,\ \beta_n,\ \alpha_p,\ \alpha_n,\ \gamma_p,\ \gamma_n,\ \sigma_p,\ \sigma_n)$.

| Parameter | Role | Range |
|---|---|---|
| $\omega_p,\ \omega_n$ | log intercepts | $[-5,5]$ |
| $\beta_p,\ \beta_n$ | log persistence | $[0,1)$ |
| $\alpha_p,\ \alpha_n$ | response to the size of the surprise | $[0,2]$ |
| $\gamma_p,\ \gamma_n$ | response to the sign of the surprise | $[-2,2]$ |

**Restriction:** $\beta_j<1-10^{-6}$. No positivity restriction is needed,
because the recursion is in logs.

**Starting state:** $\ln j_1=\omega_j/(1-\beta_j)$.

**Implications:** both recursions use the same standardized surprise, so a
single shock moves both shapes; $\gamma_j$ makes the response asymmetric.
The constant $\sqrt{2/\pi}$ is the mean of $|z|$ for a normal variable. It is
retained from `Inflation_Dynamics`; under a BEGE distribution the mean of
$|z|$ differs, so this term is a centering convention rather than an exact
zero-mean adjustment.

## How the models nest

| Model | $p_t$ responds to | $n_t$ responds to | Restriction of Full BEGE-GJR |
|---|---|---|---|
| Constant | nothing | nothing | $\rho_j=\phi_j^\pm=0$, $j_0=\bar j$ |
| BadGood | $u_{t-1}^2$ | $u_{t-1}^2$ | $\phi_j^+=\phi_j^-$ |
| InflationDeflation | $(u_{t-1}^+)^2$ | $(u_{t-1}^-)^2$ | $\phi_p^-=\phi_n^+=0$ |
| Full BEGE-GJR | $(u_{t-1}^+)^2,\ (u_{t-1}^-)^2$ | $(u_{t-1}^+)^2,\ (u_{t-1}^-)^2$ | — |
| BEGE-EGARCH | $\lvert z_{t-1}\rvert,\ z_{t-1}$ (in logs) | $\lvert z_{t-1}\rvert,\ z_{t-1}$ (in logs) | not nested |

The number of estimated parameters is the number above plus the mean
parameters: for an ARX(1) mean with one regressor, three more.

## Bounds and numerical guards

The scales start from the source's bounds $[10^{-5},2]$, and a model widens
the upper limit to 10 standard deviations of the modeled series when that is
larger, so data in other units fit without rescaling. `model.bounds` shows
the bounds in use, and `fit(bounds=...)` can narrow them.

Dynamic shapes have a floor of $10^{-4}$: each GJR update is
$j_t=\max(\cdot,10^{-4})$, and EGARCH log shapes are clipped to
$[\ln 10^{-4},\,50]$. `shape_floor`, `log_cap` and an explicit
`initial_state` are constructor options, for example
`bg.FullBEGE(shape_floor=1e-3)`.

## Random starting values

`fit` draws its starting values inside a stable region rather than over the
whole box. Long-run shapes are log-uniform on $[0.3,6]$ with
$\bar p+\bar n>1.5$, which keeps the starts away from the density's branch
point. The least-squares residual variance is split at random between the two
components, and that fixes the scales. Total persistence is uniform on
$[0.3,0.99]$ and is split at random between $\rho_j$ and the shock loadings.
EGARCH draws $\beta_j\in[0.3,0.97]$, $\alpha_j\in[0,0.8]$ and
$\gamma_j\in[-0.5,0.5]$. Every draw satisfies the restrictions above.
[Step 3 of the guide](../guide/estimate.md) explains how the draws are
screened and searched.

These five classes implement the specifications requested for this package.
The additional restrictions in the research repository, such as Symmetric
and Constant-p, are not included in this release preview. To add one, see
[custom volatility processes](../guide/advanced.md).
