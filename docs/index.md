```{raw} html
<div class="bege-eyebrow">BEGE volatility model · Start with the distribution</div>
```

# The BEGE density

```{raw} html
<p class="bege-byline">Geert Bekaert · Eric Engstrom · Andrey Ermolov · Haoyang Sun · Justin Hanzhao Yu · <a href="research.html">authors and citation</a></p>
```

This project implements the **bad environment–good environment (BEGE)
volatility model** of
[Bekaert, Engstrom and Ermolov (2015)](research.md#the-bege-model) in Python:
the BEGE density, GARCH-type processes that let it change over time,
maximum-likelihood estimation, and the tables and plots that report the
results.

Asymmetric GARCH models let the conditional variance respond to news, but
with Gaussian or Student-$t$ shocks the conditional skewness and tail shape
stay fixed. In the BEGE model, the shock is the difference between two
independent gamma-distributed components with time-varying shape parameters.
One component is right-skewed and the other left-skewed, so the model can
attribute upside and downside uncertainty to separate sources and generate
time variation in conditional variance, skewness and kurtosis with
closed-form expressions for every conditional moment. The name comes from
the stock-market application of the original paper, in which one component
describes a "good environment", with positive skewness and good volatility,
and the other a "bad environment", with negative skewness and bad
volatility.

This page describes the distribution of a single shock. The
[volatility dynamics](models.md) page lets its shape parameters move with
past news.

```{raw} html
<div class="bege-grid bege-grid-2">
  <a class="bege-card" href="#notation">
    <svg class="bege-card-icon" viewBox="0 0 32 32" aria-hidden="true"><path d="M3 27h26M5 26c4 0 5-3 7-9s3-11 5-11 3 5 5 11 3 9 6 9" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>
    <strong>Learn BEGE</strong>
    <span>The distribution, its moments and its density on this page; then the volatility dynamics and the likelihood.</span>
    <small>Start with the notation →</small>
  </a>
  <a class="bege-card" href="getting-started.html">
    <svg class="bege-card-icon" viewBox="0 0 32 32" aria-hidden="true"><rect x="4" y="6" width="24" height="20" rx="2.5" fill="none" stroke="currentColor" stroke-width="2"/><path d="M9 13l4 3-4 3M15 20h7" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>
    <strong>User manual</strong>
    <span>Install the package and estimate a model in five steps: load the data, specify, estimate, report and analyze.</span>
    <small>Getting started →</small>
  </a>
  <a class="bege-card" href="examples/index.html">
    <svg class="bege-card-icon" viewBox="0 0 32 32" aria-hidden="true"><path d="M4 4v24h24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><path d="M8 22l6-8 5 5 8-11" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>
    <strong>Examples</strong>
    <span>Executed notebooks: simulation studies with known parameters, inflation dynamics and stock returns.</span>
    <small>Browse the examples →</small>
  </a>
  <a class="bege-card" href="api.html">
    <svg class="bege-card-icon" viewBox="0 0 32 32" aria-hidden="true"><path d="M6 5h15l5 5v17H6z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/><path d="M10 14h12M10 18h12M10 22h8" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>
    <strong>Reference</strong>
    <span>Every public function and class, the package layout, numerical limits and how to cite the work.</span>
    <small>API reference →</small>
  </a>
</div>
```

## Notation

Let $\Gamma(k,1)$ denote the gamma distribution with shape parameter $k>0$
and unit scale. Its density is $v^{k-1}e^{-v}/\Gamma(k)$ for $v>0$, where
$\Gamma(k)=\int_0^\infty v^{k-1}e^{-v}\,dv$ is the gamma function, and both
its mean and its variance equal the shape parameter $k$.

Let $G_p\sim\Gamma(p,1)$ and $G_n\sim\Gamma(n,1)$ be independent. Because
the mean of a unit-scale gamma variable is its shape parameter, $G_p-p$ and
$G_n-n$ are centered gamma shocks with mean zero. The BEGE shock is

$$u=\sigma_p\,(G_p-p)-\sigma_n\,(G_n-n),\qquad p,\ n,\ \sigma_p,\ \sigma_n>0 .$$

The first term is the **good-environment shock**, which is right-skewed and
contributes to the upper tail of $u$. The second term is the
**bad-environment shock**, which enters with a negative sign and contributes
a long lower tail. The shape parameters $p$ and $n$ are unit-free and govern
the form of each component: a small shape gives a strongly skewed,
fat-tailed component, a large shape a nearly Gaussian one. The scale
parameters $\sigma_p$ and $\sigma_n$ are measured in the units of $u$ (for
returns in percent, in percent); neither is the standard deviation of $u$.
The distribution therefore has four parameters,
$\theta=(p,\ n,\ \sigma_p,\ \sigma_n)'$, and $E[u]=0$ for every value of
$\theta$.

In applications, $u$ is the shock to an observed series $y_t$, written
$y_t=\mu_{t-1}+u_t$, where $\mu_{t-1}$ is the mean of $y_t$ conditional on
the information available at the end of period $t-1$. The conditional mean
can be a constant or a richer function of the past, such as an
autoregression with predetermined regressors. It does not enter the BEGE
density, which is evaluated at the shock $u_t=y_t-\mu_{t-1}$. On this page
the shape parameters are constant, so the shocks are independent and
identically distributed; the [volatility dynamics](models.md) page lets them
vary over time. $T$ denotes the number of observations, not to be confused
with the bad-environment shape $n$.

## Variance, skewness and kurtosis

The moment-generating function of a centered unit-scale gamma shock with
shape $k$ is $E\bigl[e^{s(G-k)}\bigr]=\exp\{-k[\ln(1-s)+s]\}$ for $s<1$, so
its $j$-th cumulant is $(j-1)!\,k$ for every $j\geq2$. The two components
are independent, so their cumulants add:

$$\kappa_j(u)=(j-1)!\,\bigl[p\,\sigma_p^{\,j}+(-1)^j\,n\,\sigma_n^{\,j}\bigr],\qquad j\geq2 .$$

In particular, the variance and the third and fourth cumulants are

$$V=\operatorname{Var}(u)=p\sigma_p^2+n\sigma_n^2,\qquad
\kappa_3=2\,(p\sigma_p^3-n\sigma_n^3),\qquad
\kappa_4=6\,(p\sigma_p^4+n\sigma_n^4),$$

and standardizing gives

$$\operatorname{Skew}(u)=\frac{2\,(p\sigma_p^3-n\sigma_n^3)}{V^{3/2}},\qquad
\operatorname{Kurt}(u)=3+\frac{6\,(p\sigma_p^4+n\sigma_n^4)}{V^{2}} .$$

Every cumulant is linear in the two shape parameters. A larger good-environment
shape $p$ raises the variance and pushes skewness up; a larger bad-environment
shape $n$ raises the variance and pushes skewness down, so the sign of
skewness depends on whether $p\sigma_p^3$ exceeds $n\sigma_n^3$. Excess
kurtosis is always positive. Kurtosis here includes the normal benchmark of 3.
Once the shapes vary over time, all conditional moments vary with them, but
only through two factors, the two shape parameters.

The normal distribution is a limiting case. If a shape grows while its scale
shrinks so that the component's variance stays fixed, that component's
skewness and excess kurtosis vanish. When both components behave this way,
$u$ approaches a normal variable, so Gaussian GARCH models are limits of
their BEGE counterparts.

## Probability density

A sum of independent gamma variables with a common scale is again gamma
distributed, but a difference of gamma variables is not, and the BEGE density
has no elementary closed form. It follows from the convolution of the two
gamma densities. Let

$$g(v;k,s)=\frac{v^{k-1}e^{-v/s}}{\Gamma(k)\,s^k},\qquad v>0,$$

be the gamma density with shape $k$ and scale $s$, and define the
uncentered difference

$$x=u+p\sigma_p-n\sigma_n=\sigma_pG_p-\sigma_nG_n .$$

The density of $u$ pairs each possible bad-environment amount $v$ with the
good-environment amount $v+x$ that produces the observed difference:

$$f(u;\theta)=\int_{\max(0,-x)}^{\infty} g(v+x;\,p,\sigma_p)\,g(v;\,n,\sigma_n)\,dv .$$

### Positive and negative branches

The lower limit of integration depends on the sign of $x$, and the density
has a different analytical form on each side of $x=0$. On the positive
branch, $x>0$, every nonnegative bad-environment amount is feasible. On the
negative branch, $x<0$, the bad-environment amount must exceed $-x$.
Substituting $v=|x|\,t$ and writing $\lambda=1/\sigma_p+1/\sigma_n$, each
branch reduces to Tricomi's confluent hypergeometric function of the second
kind,
$U(a,b,z)=\Gamma(a)^{-1}\int_0^\infty e^{-zt}\,t^{a-1}(1+t)^{b-a-1}\,dt$:

$$
f(u;\theta)=\frac{|x|^{p+n-1}}{\sigma_p^{\,p}\,\sigma_n^{\,n}}\times
\begin{cases}
\dfrac{e^{-x/\sigma_p}}{\Gamma(p)}\;U\bigl(n,\;p+n,\;\lambda x\bigr), & x>0,\\[2ex]
\dfrac{e^{-|x|/\sigma_n}}{\Gamma(n)}\;U\bigl(p,\;p+n,\;\lambda|x|\bigr), & x<0 .
\end{cases}
$$

The two branches mirror each other: exchanging the roles of the two
components maps one into the other. At the branch point $x=0$ the density is
finite when $p+n>1$ and infinite when $p+n\leq1$.

Bekaert, Engstrom and Ermolov (2015, Appendix A) express the same two
branches with the Whittaker function $W_{\kappa,m}$, which is related to
Tricomi's function by
$W_{\kappa,m}(z)=e^{-z/2}z^{m+1/2}\,U\bigl(\tfrac12+m-\kappa,\,1+2m,\,z\bigr)$,
so the two representations are equivalent. Writing the density with $U$
separates the exponential and power factors, which can be combined
analytically and evaluated on the log scale, from a single special function
for which established algorithms exist. The package evaluates $\log U$
directly with the methods of [Gil et al. (2023)](research.md#numerical-methods),
choosing a series, an expansion or a recurrence according to the parameters,
and falls back to a rescaled positive integral when none of them applies.
[How the density is evaluated](examples/synthetic/iid.md#how-the-density-is-evaluated)
checks the formula against a case with a closed-form answer.

Accuracy and reliability matter as much as speed. A log likelihood sums the
log density over all $T$ observations, and estimation evaluates it many
thousands of times, so a single estimation can require millions of density
evaluations. A routine that returns a wrong value even rarely can mislead the
optimizer; [numerical behavior](numerics.md) documents the known limits.

### Interactive PDF explorer

**The two building blocks.** Each component is a centered gamma variable
whose form depends only on its shape parameter $k$: its variance is $k$, its
excess kurtosis $6/k$, and its skewness $2/\sqrt k$ for the good-environment
shock and $-2/\sqrt k$ for the bad-environment shock, which enters with a
negative sign. A small shape gives a strongly skewed component with a long
tail on one side and a short one on the other; as $k$ grows, the component
approaches a normal variable.

```{image} _static/examples/bege-components.png
:alt: Densities of the centered bad-environment shock −(G_n − n) and good-environment shock G_p − p for shapes 1, 2, 3, 5 and 10. Small shapes are strongly skewed; large shapes are nearly normal.
:width: 100%
```

**Four characteristic cases.** Combining the two components with different
shapes, at roughly the same variance, gives four characteristic densities.
Large and equal shapes give the Gaussian limit. Small but equal shapes keep
the density symmetric but add excess kurtosis: a sharper peak and fatter
tails. A relatively large bad-environment shape $n$ gives negative skewness,
a bad environment; a relatively large good-environment shape $p$ gives
positive skewness, a good environment. The dashed curves are normal
densities with the same variance.

```{image} _static/examples/bege-examples.png
:alt: Four BEGE densities with similar variances against normal densities: the Gaussian limit, excess kurtosis, a bad environment with negative skewness and a good environment with positive skewness.
:width: 100%
```

```{include} _includes/density-explorer.md
```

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
it draws a sample, estimates all four parameters by maximum likelihood and
compares the estimates with the values that generated the data.
[Installation instructions](getting-started.md) are available when you are
ready to run it.

## Next: volatility dynamics

Replace the constant shapes with shapes that respond to past shocks, as the
conditional variance does in a GARCH model. The
[volatility dynamics](models.md) page writes out the full model, its
likelihood and each volatility specification in the package.

```{raw} html
<div class="bege-actions"><a class="md-button md-button--primary" href="models.html">Next · Volatility dynamics →</a></div>
```

## Authors and citation

This package is written by Geert Bekaert (Columbia Business School and
NBER), Eric Engstrom (Federal Reserve Board), Andrey Ermolov (Fordham
University), Haoyang Sun (Fisher College of Business, The Ohio State
University) and Justin Hanzhao Yu (Gies College of Business, University of
Illinois Urbana-Champaign). The BEGE model was introduced in

> Bekaert, G., E. Engstrom and A. Ermolov (2015).
> [Bad environments, good environments: A non-Gaussian asymmetric volatility model](https://doi.org/10.1016/j.jeconom.2014.06.021).
> *Journal of Econometrics* 186, 258–275.

Please cite this paper when you use the BEGE model. The density
implementation draws on [Gil et al. (2023)](https://doi.org/10.1007/s11075-023-01515-y)
and [Temme (1983)](https://ir.cwi.nl/pub/10717/10717D.pdf); see
[authors and citation](research.md) for how to cite the package.

```{raw} html
<p class="bege-disclaimer">We love the BEGE distribution, but we have no affiliation with the Bee Gees.</p>
```

```{toctree}
:hidden:
:caption: Learn BEGE
The BEGE density <self>
models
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
All examples <examples/index>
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
