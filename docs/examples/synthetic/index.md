# 1. Synthetic data

Simulated data are the most direct check of an estimator: the parameters
that generated the data are known, so every estimate can be compared with
them. Both pages below simulate BEGE data, estimate the model with the
package's default `fit` and compare the estimates with the truth, first on
one sample and then in a simulation study in which the sample size T grows.

```{raw} html
<div class="bege-gallery">
  <a class="bege-gallery-card" href="iid.html">
    <img src="../../_static/examples/gallery-synthetic-iid.png" alt="Estimates of the four iid BEGE parameters in 100 replications as the sample grows: median, middle 50% and 90% bands, and the true values." loading="lazy">
    <strong>iid BEGE</strong>
    <span>Zero mean and constant shapes: 4 parameters, study sample sizes from 250 to 100,000.</span>
  </a>
  <a class="bege-gallery-card" href="gjr-garch.html">
    <img src="../../_static/examples/gallery-synthetic-gjr.png" alt="True and estimated shapes and conditional volatility of a simulated Full BEGE-GJR path." loading="lazy">
    <strong>Full BEGE-GJR</strong>
    <span>Constant mean and time-varying shapes: 11 parameters, study sample sizes from 500 to 32,000.</span>
  </a>
</div>
```

The iid page also shows how the density is evaluated. Start there if the
BEGE density is new to you; the Full BEGE-GJR page adds time-varying shapes.

```{toctree}
:hidden:
iid
gjr-garch
```

## How the simulation studies work

- **100 replications.** Each draws one long sample with its own seed and
  estimates the model on its first T observations for every T, so the
  samples within a replication are nested.
- **The default fit.** Screened random starting values, five local searches
  and robust standard errors, exactly as for real data. The true values are
  never used as starting values.
- **A check on every search.** The log likelihood at the true parameters is
  recorded beside each fit. A fit that ends below it stopped at a lower
  local maximum; its replication is rerun with ten local searches.
- **Recovery statistics.** Bias, RMSE and the coverage of 95% confidence
  intervals, by parameter and T, over the 100 replications, with bands
  that show the spread of the estimates around the truth.

## Rerun the studies

The studies are in `examples/recovery_study.py`. Run them from the
repository root, one replication per core:

```bash
python -m pip install -e "./code[plots,performance]"
python examples/recovery_study.py iid --jobs 10
python examples/recovery_study.py gjr --jobs 10
```

Every fit is saved as soon as it finishes, in
`examples/results/recovery_<design>/parts/`, and rerunning the same command
resumes. `--first` and `--replications` split the replications across
machines, and `--combine` merges the saved parts.

On one core of an AMD EPYC server, a replication takes about 75 minutes
for iid BEGE and 50 minutes for Full BEGE-GJR, about 125 and 85 core-hours
for the 100 replications. The largest fits take longest: about 40 minutes
for iid BEGE at T = 100,000 and 25 minutes for Full BEGE-GJR at T = 32,000.
With one core per replication the studies finish in about 95 and 70
minutes; with ten cores, in about 13 and 9 hours.

```{raw} html
<div class="bege-actions"><a class="md-button md-button--primary" href="iid.html">Next · iid BEGE →</a></div>
```
