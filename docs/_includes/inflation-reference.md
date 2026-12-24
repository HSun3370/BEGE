## Research reference estimates

The research project's own reference fits are the highest saved admissible
log likelihoods within the Full BEGE-GJR family, whose best mean is ARX(2,2),
and within the BEGE-EGARCH family, with the ARX(1,1) mean used above (230
quarters, 2026-10-20 vintage). The package evaluates the saved coefficients
without re-estimating them and reproduces the source log likelihoods to
within $10^{-8}$. The EGARCH reference is the archived estimate of section
6, at the 1986Q4 density spike.

| Model | Mean | Parameters | Log likelihood | AIC | BIC |
| --- | --- | ---: | ---: | ---: | ---: |
| Full BEGE-GJR | ARX(2,2) | 15 | −168.9699 | 367.9398 | 419.5110 |
| BEGE-EGARCH | ARX(1,1) | 13 | −167.3416 | 360.6832 | 405.3783 |

The download holds both parameter tables with the source standard errors
(sandwich for Full BEGE-GJR, outer-product-of-gradients for BEGE-EGARCH),
the quarterly paths, a figure of their conditional moments and the
provenance of every number.

- [Source Full BEGE estimate](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/Full_BEGE/results/best_model.md)
  · [source BEGE-EGARCH estimate](https://github.com/HSun3370/Inflation_Dynamics/blob/main/BEGE_GARCH/BEGE_EGARCH/results/best_model.md)
- [Parameter tables, quarterly paths and provenance (zip)](../_static/reference/inflation-reference-results.zip)
  · [figure of the paths (SVG)](../_static/reference/inflation-reference-paths.svg)
