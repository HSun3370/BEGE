## Selected quarterly inflation estimates

These are the **saved likelihood-best admissible estimates within each of
the Full BEGE-GJR and BEGE-EGARCH families** in `Inflation_Dynamics`.
Both use **230 quarters, 1969Q2–2026Q3**, from the **2026-10-20 vintage**.
Inflation is the quarter-end CPI percentage change, without annualization.
SPF is a GDP-deflator forecast used as a predictor of CPI inflation.
The source search's selection checks include convergence, parameter bounds,
mean stationarity, and finite positive shape and variance paths.

Here “best” refers to that recorded within-family likelihood selection.
It does not assert a global maximum or select the winner under every
information criterion. These are reference estimates from the research
search, rather than the short estimation run in the later tutorial.

| Model | Mean | Parameters | Log likelihood | AIC | BIC |
| --- | --- | --- | --- | --- | --- |
| Full BEGE-GJR | ARX(2,2) | 15 | -168.9699 | 367.9398 | 419.5110 |
| BEGE-EGARCH | ARX(1,1) | 13 | -167.3416 | 360.6832 | 405.3783 |

Among these two selected fits, BEGE-EGARCH improves log likelihood by
**1.6283** while using two fewer parameters;
its AIC and BIC are both lower. The means differ, so this comparison concerns
complete mean-and-shape models, not an isolated test of the volatility update.
The source project's [broader selection table](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/model_selection/README.md)
includes additional restrictions and shows that AIC and BIC can select
different models.

### Full BEGE-GJR: estimates and interpretation

The selected mean is ARX(2,2):

$$\hat\pi_t=0.1986+0.0611\pi_{t-1}+0.1222\pi_{t-2}
+0.3420SPF_{t-1}+0.3609SPF_{t-2}.$$

| Parameter | Estimate | Source std. error |
| --- | --- | --- |
| $c$ | 0.1986 | 0.0055 |
| $\rho_1$ | 0.0611 | 0.0245 |
| $\rho_2$ | 0.1222 | 0.0784 |
| $\phi_1$ | 0.3420 | 0.0474 |
| $\phi_2$ | 0.3609 | 0.1467 |
| $p_0$ | 0.0417 | 0.0135 |
| $n_0$ | 0.0101 | 0.0092 |
| $\rho_p$ | 0.9436 | 0.0122 |
| $\rho_n$ | 0.3603 | 0.0044 |
| $\phi_p^+$ | 0.0081 | 0.0490 |
| $\phi_p^-$ | 0.0402 | 0.0143 |
| $\phi_n^+$ | 1.0023 | 0.0014 |
| $\phi_n^-$ | 0.2684 | 0.0018 |
| $\sigma_p$ | 0.3644 | 0.0506 |
| $\sigma_n$ | 0.4527 | 0.0066 |

The positive shape has substantial direct persistence, $\rho_p=0.9436$.
The negative shape's direct persistence is lower, $\rho_n=0.3603$,
but its response to a positive squared surprise is large:
$\phi_n^+=1.0023$ compared with $\phi_n^-=0.2684$.
A positive inflation surprise can therefore increase the next period's
negative-component variance. The positive shape responds more strongly to
negative surprises than to equally sized positive surprises. Both components
must be followed together to determine the resulting skewness.

The table reproduces the source's **sandwich standard errors** (reported
Hessian regularization $10^{-8}$). These are archived uncertainty estimates,
not standard errors newly computed by the package.

### BEGE-EGARCH: estimates and interpretation

The selected mean is ARX(1,1):

$$\hat\pi_t=0.1057+0.2237\pi_{t-1}+0.7446SPF_{t-1}.$$

| Parameter | Estimate | Source std. error |
| --- | --- | --- |
| $c$ | 0.1057 | 0.0271 |
| $\rho_1$ | 0.2237 | 0.0349 |
| $\phi_1$ | 0.7446 | 0.0431 |
| $\omega_p$ | 0.0070 | 0.0532 |
| $\omega_n$ | -0.1198 | 0.0883 |
| $\beta_p$ | 0.7997 | 0.0250 |
| $\beta_n$ | 0.5281 | 0.0371 |
| $\alpha_p$ | 0.0203 | 0.0811 |
| $\alpha_n$ | 0.7112 | 0.0670 |
| $\gamma_p$ | 0.4531 | 0.0683 |
| $\gamma_n$ | 0.1336 | 0.0553 |
| $\sigma_p$ | 0.3703 | 0.0682 |
| $\sigma_n$ | 0.4624 | 0.0641 |

Holding lagged inflation fixed, a one-percentage-point increase in the SPF
predictor is associated with a 0.7446-percentage-point increase in the
fitted conditional mean. This is a fitted association, not a causal effect.

The positive log shape is more persistent than the negative log shape
($\beta_p=0.7997$ versus $\beta_n=0.5281$).
Its sign response, $\gamma_p=0.4531$, is much larger than its
magnitude response, $\alpha_p=0.0203$.
For the negative shape, $\alpha_n=0.7112>|\gamma_n|=0.1336$:
larger standardized surprises in either direction raise its log shape
relative to a zero surprise at the same lagged state.

The source reports **OPG-inverse fallback standard errors** for this model
(OPG means outer product of gradients)
(with reported OPG regularization $10^{-8}$). The differing covariance
methods should be kept in mind when reading the two parameter tables.

### What the conditional paths show

```{image} _static/reference/inflation-reference-paths.svg
:alt: Conditional variance, skewness and kurtosis for the selected quarterly Full BEGE-GJR and BEGE-EGARCH research estimates.
:width: 100%
```

The two models allow uncertainty and tail asymmetry to change together.
The table below summarizes the plotted paths across dates; the 5% and 95%
columns are **time-series quantiles, not confidence intervals**.

| Model | Moment | 5% | Median | 95% |
| --- | --- | --- | --- | --- |
| Full BEGE-GJR | Variance (pp²) | 0.1492 | 0.2606 | 1.2520 |
| Full BEGE-GJR | Skewness | -0.6209 | 0.5824 | 1.5047 |
| Full BEGE-GJR | Kurtosis (normal = 3) | 3.9344 | 6.4563 | 8.6947 |
| BEGE-EGARCH | Variance (pp²) | 0.1644 | 0.2939 | 1.1183 |
| BEGE-EGARCH | Skewness | -1.1949 | 0.0332 | 0.4545 |
| BEGE-EGARCH | Kurtosis (normal = 3) | 3.8860 | 6.6916 | 9.6137 |

The GJR reference has median skewness **0.5824**, while the EGARCH reference
is closer to symmetry at its median (**0.0332**) and reaches more negative
skewness in its lower tail of dates. Both switch skewness sign within the
sample. Median kurtosis exceeds 6 in both fits, well above the normal
benchmark of 3. These are standardized skewness and kurtosis, computed from
the filtered shapes; the source's third- and fourth-cumulant tables are
unstandardized and should not be read as these moments.

### Reproducibility and sources

The package evaluates the saved coefficients without re-estimating them.
Both log likelihoods reproduce the source values to within $10^{-8}$.
Figures use full-precision coefficients; table entries are rounded to four
decimal places. The source rows identify GJR seed **10**, draw **27**, and
EGARCH seed **9**, draw **35**.

- [Source Full BEGE estimate](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Full_BEGE/results/best_model.md)
- [Source BEGE-EGARCH estimate](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results/best_model.md)
- [Download source rows, parameter tables, quarterly paths and provenance](_static/reference/inflation-reference-results.zip)
- [Download the path figure as SVG](_static/reference/inflation-reference-paths.svg)

Continue to the [inflation estimation tutorial](examples/inflation.md), which
starts with the data, demonstrates the fitting workflow, and returns to
these research benchmarks after the initial estimation exercise.
