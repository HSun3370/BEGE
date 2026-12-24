```{raw} html
<div class="bege-eyebrow">Python package · Documentation</div>
```

# BEGE volatility model

The **bad environment–good environment (BEGE)** model of
[Bekaert, Engstrom and Ermolov (2015)](research.md#the-bege-model) writes
each shock as the difference of two independent gamma-distributed
components: a right-skewed good-environment shock and a left-skewed
bad-environment shock. When the shapes of the two components respond to
past news, as the conditional variance does in a GARCH model, conditional
volatility, skewness and kurtosis all vary over time, and every conditional
moment has a closed form.

This site documents a Python package that evaluates the BEGE density,
estimates BEGE-GARCH and BEGE-EGARCH models by maximum likelihood, and
reports and plots the results.

```{raw} html
<div class="bege-grid bege-grid-2">
  <a class="bege-card" href="density.html">
    <svg class="bege-card-icon" viewBox="0 0 32 32" aria-hidden="true"><path d="M3 27h26M5 26c4 0 5-3 7-9s3-11 5-11 3 5 5 11 3 9 6 9" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>
    <strong>Learn BEGE</strong>
    <span>The BEGE distribution, its moments and an interactive density explorer; then the volatility dynamics and the likelihood.</span>
    <small>Start with the density →</small>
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

## Authors

```{raw} html
<div class="bege-authors">
  <div class="bege-author"><strong><a href="https://business.columbia.edu/faculty/people/geert-bekaert">Geert Bekaert</a></strong><span>Columbia Business School and NBER</span></div>
  <div class="bege-author"><strong><a href="https://www.federalreserve.gov/econres/eric-c-engstrom.htm">Eric Engstrom</a></strong><span>Federal Reserve Board</span></div>
  <div class="bege-author"><strong><a href="https://faculty.fordham.edu/aermolov1/">Andrey Ermolov</a></strong><span>Fordham University</span></div>
  <div class="bege-author"><strong><a href="https://fisher.osu.edu/people/sun.4323">Haoyang Sun</a></strong><span>Fisher College of Business, The Ohio State University</span></div>
  <div class="bege-author"><strong><a href="https://giesbusiness.illinois.edu/profile/hanzhao-yu">Justin Hanzhao Yu</a></strong><span>Gies College of Business, University of Illinois Urbana-Champaign</span></div>
</div>
```

## Citation

The BEGE model was introduced in

> Bekaert, G., E. Engstrom and A. Ermolov (2015).
> [Bad environments, good environments: A non-Gaussian asymmetric volatility model](https://doi.org/10.1016/j.jeconom.2014.06.021).
> *Journal of Econometrics* 186, 258–275.

Please cite this paper when you use the BEGE model;
[authors and citation](research.md) explains how to cite the package. The
density implementation draws on
[Gil et al. (2023)](https://doi.org/10.1007/s11075-023-01515-y) and
[Temme (1983)](https://ir.cwi.nl/pub/10717/10717D.pdf).

## Disclaimer

```{raw} html
<figure class="bege-disclaimer">
  <img src="_static/bee-gees.jpg" alt="The Bee Gees in matching gold satin jackets." width="471" height="358">
  <figcaption>We love the BEGE distribution, but we have no affiliation with the Bee Gees.</figcaption>
</figure>
```

```{toctree}
:hidden:
:caption: Learn BEGE
density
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
