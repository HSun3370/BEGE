# Simulated monthly data

simulated_monthly.csv holds 1,200 months (1926-01 to 2025-12) of a series y and
a predictor x, simulated by scripts/build_example_data.py from a Full BEGE-GJR
model with an ARX mean, y_t = c + rho_1 y_{t-1} + phi_1 x_{t-1} + u_t. The
predictor is a Gaussian AR(1) with coefficient 0.9 and unit variance.
simulated_monthly.json records the parameters, the seed and the design. The
Getting started pages use these data because they describe no particular
application and the true parameters are known.

# Quarterly inflation data

Source project: Haoyang Sun, Inflation_Dynamics, data vintage 2026-10-20.
Effective sample: 1969Q2–2026Q3, 230 quarters. This CSV was exported from
DataSummary/Aggregate_CPI_inflation_Quarterly.pkl without dropping observations.
Inflation is the percentage change in seasonally adjusted CPIAUCSL between
quarter-end months. The underlying CPI series is from the US Bureau of Labor
Statistics via FRED. SPF uses the Philadelphia Fed median PGDP forecast levels.
SPF already aligns the preceding survey with the current quarter.

Inflation_lag_1, Inflation_lag_2 and SPF_lag_1 are precomputed from presample
observations. Do not shift SPF again or drop the first two quarters.

archived_parameters.json contains the source project's best recorded coefficients
by mean specification, exported from each results/by_mean/*.csv (successful, persistence-admissible rows ranked by archived log likelihood; source identifiers in archive_provenance.json).
They support reproducibility and warm starts, and are not guaranteed maxima.
The package applies a different density evaluator from the historical search.

Sources:
https://fred.stlouisfed.org/series/CPIAUCSL
https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/survey-of-professional-forecasters
https://github.com/HSun3370/Inflation_Dynamics
