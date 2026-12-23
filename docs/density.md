# Evaluating the density

For the definition, notation and interactive PDF explorer, begin with the
[BEGE density introduction](index.md). This page explains numerical evaluation.

Let $G_p$ and $G_n$ be independent unit-scale gamma variables with shapes
$p$ and $n$. The centered innovation is

$$u=\sigma_p(G_p-p)-\sigma_n(G_n-n).$$

Both shapes and scales must be positive. The conditional variance is
$p\sigma_p^2+n\sigma_n^2$.

## See how the parameters change the PDF

The [density notebook](examples/density.md) varies $p$, $n$, $\sigma_p$
and $\sigma_n$ one at a time, draws random observations and estimates all
four parameters jointly by maximum likelihood.

```{image} _static/examples/bege-density-notebook-3-0.png
:alt: Four panels showing BEGE PDFs as each shape or scale changes while the other three parameters stay fixed.
:width: 100%
```

All curves are centered at a mean of zero and use their original units.
Their variances are allowed to differ. For example,

```python
import numpy as np
import bege_current.api as bg

u = np.linspace(-6, 6, 1000)
pdf = bg.bege_pdf(u, p=2.0, n=1.5, sigma_p=0.5, sigma_n=0.75)
```

Continue to [large-sample recovery](examples/synthetic.md) to inspect how
all four estimates change as the number of observations increases to 100,000.
The shape parameter $n$ is distinct from the sample size $N$.

## Recover the uncentered difference

Define $x=u+p\sigma_p-n\sigma_n$. This is the difference between the
two nonnegative gamma amounts. Its sign determines the branch of the
analytical density.

For the example on the home page,
$x=-0.25+2(0.50)-1(0.25)=0.50$. If the negative gamma amount is $r$,
the positive amount must be $r+0.50$. Multiplying their densities and
integrating gives

$$f_u(-0.25)=\int_0^\infty 16e^{-1}(r+0.50)e^{-6r}\,dr
=\frac{16}{9e}.$$

## Evaluate arbitrary shapes

The implementation expresses the convolution with Tricomi's function.
It selects a small-argument series, an expansion, or a recurrence, then
falls back to a rescaled positive integral for unresolved observations.

```python
from bege_current.api import DensityRouteTracker, bege_logpdf

tracker = DensityRouteTracker()
values = bege_logpdf(
    [-0.25, 0.2], p=2.1, n=1.0,
    sigma_p=0.50, sigma_n=0.25,
    route_tracker=tracker,
)
print(tracker.counts)
```

Counts describe the accepted route for each observation. They are useful
diagnostics, and do not certify the accuracy of every finite answer.

## Obtain first derivatives

```python
from bege_current.api import bege_logpdf_with_partials

log_density, partials = bege_logpdf_with_partials(
    [-0.25, 0.2], 2.1, 1.0, 0.50, 0.25,
)
assert partials.shape == (2, 5)
```

The last axis contains derivatives with respect to
`(innovation, p, n, sigma_p, sigma_n)`. These are derivatives of the
**log density**. A model score also requires derivatives of its forecast
and shape recursions.

At $x=0$, the density is infinite when $p+n\le1$. The derivative
interface leaves derivatives at that branch point undefined.
See [numerical behavior](numerics.md) for further limitations.
