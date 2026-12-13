# Mean Variance Portfolio

[![PyPI](https://img.shields.io/pypi/v/mvport)](https://pypi.org/project/mvport/)
[![Python versions](https://img.shields.io/pypi/pyversions/mvport)](https://pypi.org/project/mvport/)
[![CI](https://github.com/condereis/mean-variance-portfolio/actions/workflows/python-app.yml/badge.svg)](https://github.com/condereis/mean-variance-portfolio/actions/workflows/python-app.yml)
[![Documentation](https://readthedocs.org/projects/mean-variance-portfolio/badge/?version=latest)](https://mean-variance-portfolio.readthedocs.io/en/latest/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/condereis/mean-variance-portfolio/blob/master/LICENSE)

mvport is a Python package for mean-variance portfolio analysis, the framework
Harry Markowitz introduced in 1952. Give it the past returns of a set of
assets and it computes portfolio risk and return, the efficient frontier, and
the optimal portfolios on it.

- Documentation: <https://mean-variance-portfolio.readthedocs.io>
- Source: <https://github.com/condereis/mean-variance-portfolio>

## Features

- Portfolio evaluation for given or random weights
- Minimum variance portfolio for a target return
- Efficient frontier
- Tangency portfolio for a given risk free rate
- Closed-form solutions, short selling allowed, NumPy as the only dependency

## Installation

```console
$ pip install mvport
```

mvport requires Python 3.10 or newer.

## Quick start

```python
>>> import mvport as mv
>>> portfolio = mv.Portfolio()
>>> portfolio.add_stock("AAPL", [0.10, 0.20, 0.30])
>>> portfolio.add_stock("AMZN", [0.10, 0.50, 0.30])
>>> mean, variance, sharpe_ratio, weights = portfolio.evaluate([0.5, 0.5])
>>> round(mean, 4), round(variance, 4)
(0.25, 0.0175)

```

See the [usage guide](https://mean-variance-portfolio.readthedocs.io/en/latest/usage.html)
for every method.

## Contributing

Bug reports and pull requests are welcome. See
[CONTRIBUTING.md](https://github.com/condereis/mean-variance-portfolio/blob/master/CONTRIBUTING.md)
to set up a development environment.

## License

MIT. See [LICENSE](https://github.com/condereis/mean-variance-portfolio/blob/master/LICENSE).
