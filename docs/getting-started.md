```{raw} html
<div class="bege-eyebrow">User manual · Overview</div>
```

# Getting started

The package estimates time-series models in which a series $y_t$ has a
predictable conditional mean and a BEGE-distributed shock whose two shapes
respond to past shocks. You make the modeling choices: which series, which
information enters the mean, how good and bad volatility respond to news.
The package does the rest: it builds the lags and the sample, evaluates the
exact likelihood, draws random starting values, optimizes, computes
standard errors and reports the results in the notation of the model.

The five steps of this manual explain each choice, the econometrics behind
it and how to read what comes back. They contain little code on purpose:
each step needs one or two calls, and the [API reference](api.md) gives every
option. An AI coding assistant can write the rest from these pages.

## Install the package

Use Python 3.10 or newer. From the root of this repository,

```bash
python -m venv .venv-dev
source .venv-dev/bin/activate
python -m pip install -e "./code[plots,performance]"
```

On Windows, activate with `.venv-dev\Scripts\Activate.ps1`. The
`performance` extra installs Numba, which compiles the shape recursions.
The distribution name is `bege-current` and the Python import is
`bege_current`, pending the release decision.

## The workflow

```python
import bege_current.api as bg

data = bg.load_timeseries("my_data.csv", date="date", freq="M")         # 1. data
model = bg.BEGE(data, endog="y", exog="x", exog_lags=[1], lags=1,       # 2. specification
                volatility="full")
result = model.fit(seed=1)                                               # 3. estimation
print(result.summary())                                                  # 4. results
result.plot()                                                            # 5. conditional distributions
```

| Step | The question it answers |
|---|---|
| [1. Data](guide/data.md) | What does the model assume about $y_t$, and does the series show the skewness, fat tails and volatility clustering that BEGE explains? |
| [2. Specification](guide/specify.md) | What belongs in the conditional mean, and how should good and bad volatility respond to news? What can the data tell apart? |
| [3. Estimation](guide/estimate.md) | What does one optimization do, how do you search over many seeds on one core or many, and when can the maximum and the standard errors be trusted? |
| [4. Reading the results](guide/report.md) | What do the estimates say about the response of risk to news, and which specification do the data prefer? |
| [5. Conditional distributions](guide/analyze.md) | How did the variance, skewness and kurtosis move over time, and are the standardized shocks free of remaining structure? |
| [Beyond the precanned models](guide/advanced.md) | How to use the density inside another model, write a new shape recursion or change the model itself |

## The example in these pages

The steps use one data set throughout: quarterly US CPI inflation from
1969Q2 to 2026Q3 with the forecast of the Survey of Professional
Forecasters, both bundled with the package. Inflation risk is asymmetric and
changes over time, so the example asks a question a BEGE model is built for:
does an inflation surprise thicken the upside or the downside tail of next
quarter's distribution? Nothing in the methods is specific to inflation;
they apply unchanged to returns, growth rates or spreads.
[Numerical examples](examples/index.md) has more applications and
simulation studies with known parameters.

## Working with an AI assistant

When you ask an assistant to write the code for your own data, state the
choices that each step asks for: the series and its frequency, the
information available for the mean at $t-1$, the volatility specification
and the estimation sample. Point it to the relevant page of this manual and
to the [API reference](api.md). Ask it to print `result.summary()`, to
compare several seeds before interpreting the estimates, and to read the
notes at the end of the summary on convergence and standard errors.

```{raw} html
<div class="bege-actions"><a class="md-button" href="models.html">← Volatility dynamics</a><a class="md-button md-button--primary" href="guide/data.html">Next · 1. Data →</a></div>
```
