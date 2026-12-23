# Stock returns

This application is reserved for the coauthor. The integration function is
ready in `examples/stock_returns.py`.

```python
from examples.stock_returns import fit_stock_returns

# returns is the coauthor's agreed pandas Series with a date index.
result = fit_stock_returns(returns, maxiter=500, n_starts=5, seed=42)
print(result.summary())
```

The coauthor will specify the return series, sample, treatment of dividends,
frequency and units before reporting results. This page contains no stock
estimates. Once the series is supplied, the result exposes the same
parameter tables, conditional moments and plots as the inflation example.
