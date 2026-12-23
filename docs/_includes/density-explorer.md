## Interactive PDF explorer

Click a preset, or choose the four parameter values below. The PDF and its
moments update together. All settings describe a mean-zero innovation.

```{raw} html
<section class="bege-explorer" data-density-explorer data-source="_static/examples/density-explorer.json" aria-label="Interactive BEGE density explorer">
  <div class="bege-explorer-presets" role="group" aria-label="Density presets"></div>
  <div class="bege-explorer-parameters"></div>
  <p class="bege-explorer-description">Loading the available density settings…</p>
  <div class="bege-explorer-options">
    <label><input type="checkbox" data-compare checked disabled> Compare with baseline</label>
    <label><input type="checkbox" data-wide disabled> Wider view (−12 to 12)</label>
    <button type="button" data-reset disabled>Reset</button>
  </div>
  <svg class="bege-explorer-chart" viewBox="0 0 840 400" role="img" aria-labelledby="density-explorer-title density-explorer-description">
    <title id="density-explorer-title">BEGE probability density</title>
    <desc id="density-explorer-description">Select a parameter setting to draw its probability density.</desc>
  </svg>
  <div class="bege-explorer-legend"><span class="bege-legend-selected">Selected PDF</span><span class="bege-legend-baseline">Baseline PDF</span></div>
  <div class="bege-explorer-moments">
    <div><span>Variance</span><strong data-moment="variance">—</strong></div>
    <div><span>Skewness</span><strong data-moment="skewness">—</strong></div>
    <div><span>Kurtosis · normal = 3</span><strong data-moment="kurtosis">—</strong></div>
  </div>
  <p class="bege-explorer-note">The vertical axis rescales with your selection. Curves use the original units and show a finite part of the unbounded support.</p>
  <p class="bege-explorer-status" role="status" aria-live="polite"></p>
  <details class="bege-explorer-code"><summary>Use these parameters in Python</summary><pre><code></code></pre></details>
  <button type="button" data-download disabled>Download selected PDF (CSV)</button>
  <noscript><p>Enable JavaScript to use the buttons, or follow the worked examples and PDF plots below.</p></noscript>
</section>
```
