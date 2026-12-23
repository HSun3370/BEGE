# Numerical examples

Each example is an executed Jupyter notebook: the code, the tables and the
figures on its page are the saved outputs of one run, and the notebook can
be downloaded and rerun. Click a figure to open the example.

## 1. Synthetic data

Data simulated from known parameters, so every estimate can be compared with
the truth: first on one sample, then in a simulation study in which the
sample size grows. [How the simulation studies work](synthetic/index.md).

```{raw} html
<div class="bege-gallery">
  <a class="bege-gallery-card" href="synthetic/iid.html">
    <img src="../_static/examples/gallery-synthetic-iid.png" alt="Estimates of the four iid BEGE parameters in 100 replications as the sample grows: median, middle 50% and 90% bands, and the true values." loading="lazy">
    <strong>iid BEGE</strong>
    <span>Evaluate the density, draw a sample, estimate its four parameters and track their recovery up to T = 100,000.</span>
  </a>
  <a class="bege-gallery-card" href="synthetic/gjr-garch.html">
    <img src="../_static/examples/gallery-synthetic-gjr.png" alt="True and estimated shapes and conditional volatility of a simulated Full BEGE-GJR path." loading="lazy">
    <strong>Full BEGE-GJR</strong>
    <span>Simulate a path with time-varying shapes, estimate all eleven parameters and compare the filtered paths with the truth.</span>
  </a>
</div>
```

## 2. Inflation dynamics

```{raw} html
<div class="bege-gallery">
  <a class="bege-gallery-card" href="inflation.html">
    <img src="../_static/examples/gallery-inflation.png" alt="Conditional volatility of quarterly US inflation under the Full BEGE model, with absolute shocks." loading="lazy">
    <strong>Quarterly US inflation</strong>
    <span>Fit all five volatility specifications with a survey-forecast mean, compare them and analyze the conditional moments.</span>
  </a>
</div>
```

## 3. Stock return dynamics

```{raw} html
<div class="bege-gallery">
  <a class="bege-gallery-card bege-gallery-pending" href="stocks.html">
    <div class="bege-gallery-placeholder">In preparation</div>
    <strong>Stock returns</strong>
    <span>The equity-return application of the original BEGE paper, with a longer sample.</span>
  </a>
</div>
```

```{raw} html
<div class="bege-actions"><a class="md-button md-button--primary" href="synthetic/index.html">Next · 1. Synthetic data →</a></div>
```
