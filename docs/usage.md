# Usage

Every example on this page runs as a test, so the outputs shown are real.

## Build a portfolio

A portfolio is a set of stocks, each with a series of past returns. All
series must have the same length.

```python
>>> import numpy as np
>>> import mvport as mv
>>> portfolio = mv.Portfolio()
>>> portfolio.add_stock("AAPL", [0.10, 0.20, 0.30])
>>> portfolio.add_stock("AMZN", [0.10, 0.50, 0.30])
>>> portfolio.get_means()
array([0.2, 0.3])
>>> portfolio.get_covariance()
array([[0.01, 0.01],
       [0.01, 0.04]])

```

Means are per stock, in the order the stocks were added. The covariance is
the sample covariance of the return series.

## Evaluate a set of weights

`evaluate` returns the expected return, the variance, the Sharpe ratio and the
weights. Weights follow the order the stocks were added and should add up
to 1. Negative weights are short positions.

```python
>>> mean, variance, sharpe_ratio, weights = portfolio.evaluate([0.5, 0.5], rf_rate=0.05)
>>> round(mean, 4), round(variance, 4), round(sharpe_ratio, 4)
(0.25, 0.0175, 1.5119)

```

The Sharpe ratio is the excess return over the risk free rate divided by the
standard deviation: `(mean - rf_rate) / sqrt(variance)`.

To sample random weights instead, use `mode="random"`. Pass a NumPy
`Generator` to make the draw reproducible:

```python
>>> rng = np.random.default_rng(42)
>>> _, _, _, weights = portfolio.evaluate(mode="random", rng=rng)
>>> round(float(weights.sum()), 10)
1.0

```

## Minimum variance portfolio

The portfolio with the lowest variance for a target expected return:

```python
>>> mean, variance, sharpe_ratio, weights = portfolio.get_minimum_variance_portfolio(
...     0.27, rf_rate=0.05
... )
>>> round(mean, 4), round(variance, 4)
(0.27, 0.0247)
>>> np.round(weights, 4)
array([0.3, 0.7])

```

## Efficient frontier

Points from the global minimum variance portfolio up to the highest stock
mean, or up to `max_mean` when given:

```python
>>> means, variances = portfolio.get_efficient_frontier(n_points=3)
>>> np.round(means, 4)
array([0.2 , 0.25, 0.3 ])
>>> np.round(variances, 4)
array([0.01  , 0.0175, 0.04  ])

```

## Tangency portfolio

The portfolio on the frontier with the highest Sharpe ratio for a given risk
free rate:

```python
>>> mean, variance, sharpe_ratio, weights = portfolio.get_tangency_portfolio(0.05)
>>> np.round(weights, 4)
array([0.7778, 0.2222])
>>> round(sharpe_ratio, 4)
1.6073

```

## Realized return

`get_return` applies the weights from the last evaluation to realized
returns of each stock:

```python
>>> round(portfolio.get_return({"AAPL": 0.02, "AMZN": -0.01}), 4)
0.0133

```

## Simulated data

`generate_return_series` draws normally distributed returns, which is handy
for experiments. The `examples/` folder in the repository plots random
allocations, the efficient frontier and the tangency portfolio with it.

```python
>>> returns = portfolio.generate_return_series(mean=0.1, variance=0.04, length=5, rng=rng)
>>> returns.shape
(5,)

```
