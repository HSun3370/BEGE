# Numerical behavior

The current implementation is research software with documented limitations.
The model interface adds validation around the existing density algorithms.

## A finite value can still be wrong

The research experiments found failures at extreme shapes, including cases
where Fast and the integral fallback agree on an incorrect finite result.
The shared formula contains large terms whose rounding errors can dominate
the final answer.

For a gamma variable of shape $p>1$ and scale $\sigma_p$, the maximum
log density supplies an independent bound,

$$\log f_u(u)\le(p-1)[\log(p-1)-1]-\log\Gamma(p)-\log\sigma_p.$$

The same bound applies using the negative component when its shape is
above one. Use high precision to calculate this expression at very large
shapes. Passing this bound alone does not establish accuracy.

The new `BEGEDistribution` enforces this bound by default, using a stable
Stirling expression for large shapes. It rejects a finite value that exceeds
the bound. The low-level `bege_logpdf` function preserves its earlier behavior
and does not enforce the bound. Passing the check is necessary, but is not
a complete accuracy certificate.

## The likelihood can be unbounded

At $u=n\sigma_n-p\sigma_p$, the two uncentered gamma amounts are equal.
If $p+n\le1$, the density is infinite at that point.
Changing model coefficients can move this spike onto an observation.
An optimizer's success flag cannot establish a finite maximum.

The quarterly inflation example shows this in practice. Under the archived
BEGE-EGARCH estimate, the 1969Q2–2026Q3 sample has one quarter, 1986Q4,
whose shapes sum to 0.84 and whose innovation lies within $5\times10^{-8}$
(scaled) of the spike. That quarter alone contributes a log density of 4.1,
against about −0.7 for a typical quarter. `fit` reports the best search
endpoint and notes any higher value it saw during the search.

## Very large shapes

As both shapes grow, the BEGE density approaches the normal density.
Near-Gaussian data therefore push the estimated shapes toward infinity. Once
both shapes reach the thousands, the density engine returns non-finite values
for most observations (about 90% at 3,000 in our checks), and `fit` rejects
those points. If the estimated shapes are in the hundreds or more, the data
show little skewness or excess kurtosis, and a Gaussian model may serve as
well.

## Derivatives and units

Derivatives are undefined at the branch point in this implementation.
Check finiteness before using them in an optimizer. Changing the units of
an observation and both scales changes the density by the corresponding
Jacobian. The function does not standardize observations automatically.

## Interpreting the tests

The tests include a closed-form example, the Laplace special case,
reflection symmetry, scaling, and finite differences for the derivatives.
These support correctness on the tested inputs. They do not give a global
accuracy guarantee or resolve the estimation issues above.
