```{raw} html
<div class="bege-eyebrow">BEGE volatility model · Start with the distribution</div>
```

# The BEGE density

```{raw} html
<p class="bege-byline">Geert Bekaert · Eric Engstrom · Andrey Ermolov · Haoyang Sun · Justin Hanzhao Yu · <a href="research.html">authors and citation</a></p>
```

This project implements the **Bad Environment–Good Environment (BEGE)
volatility model** in Python: the BEGE density, time-varying volatility
processes for it, maximum-likelihood estimation, reporting and plots. The
density is the building block, so the site starts there.

The BEGE distribution represents a
surprise as the difference between two independent gamma shocks. Its four
parameters control dispersion, asymmetry and tail thickness. This page
defines the distribution and lets you explore it before adding time-series
dynamics on the [next page](models.md).

## Definition: two centered gamma shocks

Let the two gamma variables be independent:

$$G_p\sim\Gamma(p,1),\qquad G_n\sim\Gamma(n,1),\qquad p,n>0.$$

Here $\Gamma(a,1)$ uses **shape $a$ and unit scale**: its mean and variance
are both $a$. Subtracting the mean centers each shock. A BEGE innovation is

$$\boxed{u=\sigma_p(G_p-p)-\sigma_n(G_n-n)},
\qquad \sigma_p,\sigma_n>0.$$

The first centered gamma shock enters with a positive coefficient; the
second enters with a negative coefficient.
Although each gamma draw is nonnegative, their centered difference can take
any real value. In particular, **$E[u]=0$**, whatever the parameter values.
An observed series is written $y=\mu+u$, so $\mu$ controls its conditional
mean separately from the BEGE shape parameters.

For inflation, we use $y_t=\pi_t$, $\mu_t=\hat\pi_t$ and
$u_t=\pi_t-\hat\pi_t$: a positive innovation means inflation exceeds its
conditional forecast. “Good” and “bad” are the model's historical names;
positive and negative describe the direction of the surprise.

## Notation and interpretation

| Symbol | Meaning | Role |
|---|---|---|
| $u$ | Centered innovation | Observation minus its conditional mean |
| $p$ | Positive gamma shape | Controls the positive shock's shape and variance contribution |
| $n$ | Negative gamma shape | Controls the negative shock's shape and variance contribution |
| $\sigma_p$ | Positive gamma scale | Sets the positive component's size in observation units |
| $\sigma_n$ | Negative gamma scale | Sets the negative component's size in observation units |
| $V$ | Innovation variance | $p\sigma_p^2+n\sigma_n^2$ |
| $T$ | Number of observations | Distinct from the shape parameter $n$ |

Neither scale is the standard deviation of the entire innovation. If
inflation is measured in percentage points, both scales are in percentage
points and $V$ is in squared percentage points. The distribution is not
standardized to unit variance unless the parameters are chosen to make it so.

## Variance, skewness and kurtosis

Independence makes the two variance contributions add:

$$V=\operatorname{Var}(u)=p\sigma_p^2+n\sigma_n^2.$$

The third and fourth cumulants are
$\kappa_3=2(p\sigma_p^3-n\sigma_n^3)$ and
$\kappa_4=6(p\sigma_p^4+n\sigma_n^4)$. Standardizing gives

$$\operatorname{Skew}(u)=\frac{2(p\sigma_p^3-n\sigma_n^3)}{V^{3/2}},$$

$$\operatorname{Kurt}(u)=3+\frac{6(p\sigma_p^4+n\sigma_n^4)}{V^2}.$$

Skewness summarizes the balance of positive and negative cubed surprises.
It is positive when $p\sigma_p^3>n\sigma_n^3$, and negative when that
inequality reverses. Kurtosis here **includes 3**, the normal benchmark.
Matching both shapes and both scales gives a symmetric density. Changing any
parameter can affect more than one moment, which the explorer makes visible.

```{include} _includes/density-explorer.md
```

## The probability density, explicitly

For completeness, define the gamma density with shape $a$ and scale $s$:

$$g(v;a,s)=\frac{v^{a-1}e^{-v/s}}{\Gamma(a)s^a},\qquad v>0,$$

and set it to zero for $v\leq0$. Here
$\Gamma(a)=\int_0^\infty v^{a-1}e^{-v}\,dv$ is the gamma function.
The centering shift is $d=p\sigma_p-n\sigma_n$. Thus
$x=u+d$ is the difference between two **uncentered** gamma amounts,
$\sigma_pG_p$ and $\sigma_nG_n$. Their convolution gives the BEGE PDF:

$$\boxed{
f_u(u;p,n,\sigma_p,\sigma_n)
=\int_{\max(0,-x)}^\infty
 g(v+x;p,\sigma_p)\,g(v;n,\sigma_n)\,dv,
\qquad x=u+p\sigma_p-n\sigma_n.
}$$

The integration pairs every possible negative amount $v$ with the positive
amount $v+x$ that produces the observed difference. The lower limit ensures
both amounts are nonnegative. This formula defines the density on the entire
real line; it is unbounded at $u=n\sigma_n-p\sigma_p$ when $p+n\leq1$.
The package evaluates the density through equivalent numerical expressions,
as explained in [how the density is evaluated](examples/synthetic/iid.md#how-the-density-is-evaluated).

## Use the same distribution in Python

```python
import numpy as np
import bege_current.api as bg

parameters = dict(p=2.0, n=1.5, sigma_p=0.5, sigma_n=0.75)
u = np.linspace(-6, 6, 1000)
pdf = bg.bege_pdf(u, **parameters)
draws = bg.bege_rvs(**parameters, size=1000, random_state=42)
moments = bg.bege_moments(**parameters)
```

The [iid BEGE example](examples/synthetic/iid.md) extends this calculation:
draw observations, estimate all four parameters, and compare the estimates
with the generating values. [Installation instructions](getting-started.md)
and [numerical limits](numerics.md) are available when you are ready to run it.

## Next: let the distribution change through time

Replace fixed $p,n$ with shapes $p_t,n_t$ that respond to past surprises.
The [BEGE-GARCH and BEGE-EGARCH page](models.md) introduces those recursions
and illustrates them with selected quarterly inflation estimates, before
moving to the other volatility specifications and step-by-step estimation.
See [authors and citation](research.md) for the original BEGE paper.

```{raw} html
<div class="bege-actions"><a class="md-button md-button--primary" href="models.html">Next · BEGE-GARCH and BEGE-EGARCH →</a></div>
```

```{toctree}
:hidden:
:caption: Learn BEGE
The BEGE density <self>
models
estimation/specifications
```

```{toctree}
:hidden:
:caption: Getting started
Overview and installation <getting-started>
guide/data
guide/specify
guide/estimate
guide/report
guide/analyze
guide/advanced
```

```{toctree}
:hidden:
:caption: Numerical examples
examples/synthetic/index
examples/inflation
examples/stocks
```

```{toctree}
:hidden:
:caption: Reference
api
package-structure
numerics
research
changelog
```

```{toctree}
:hidden:
:caption: Development
contributing
release
```
