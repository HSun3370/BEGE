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
