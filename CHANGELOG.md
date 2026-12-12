# Changelog

All notable changes to this project are documented in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the
project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [2.0.0] - 2026-12-12

### Changed

- **Breaking:** `get_means`, `get_covariance` and the weights returned by
  `evaluate` and the optimizers are NumPy arrays instead of `np.matrix`.
  Means and weights are 1-D.
- **Breaking:** the Sharpe ratio divides the excess return by the standard
  deviation. It used to divide by the variance.
- **Breaking:** Python 3.10 or newer is required.
- SciPy is no longer a dependency.
- Random draws accept an optional NumPy `Generator` through `rng`. Without it
  they keep using NumPy's global generator.
- Packaging moved to `pyproject.toml`. The package ships type hints.
- Releases are published from GitHub Actions with Trusted Publishing and
  carry build attestations.

### Fixed

- Works with NumPy 2.4 and newer, which turned the 1x1-array-to-float
  conversion used internally into an error.
- `get_minimum_variance_portfolio` and `get_tangency_portfolio` use `rf_rate`
  for the Sharpe ratio. They used a rate of 0.
- `remove_stock` recalculates the covariance matrix and the means.
- `Stock` objects can be used in sets and as dictionary keys.
- `get_return` raises a clear error when called before `evaluate`.
- `evaluate` raises a clear error for an unknown `mode` or missing weights.
- `get_efficient_frontier` honors `max_mean=0`.
- The PyPI page renders the project description.

## [1.3.2] - 2024-07-02

### Changed

- Updated project requirements.
- Moved CI from Travis CI to GitHub Actions.

## [1.3.1] - 2019-03-31

### Fixed

- Documentation URL in the README.

## [1.3.0] - 2019-03-30

### Changed

- Use the pseudo-inverse when the covariance matrix is close to singular.

## [1.2.0] - 2019-03-27

### Changed

- Solve the optimization in closed form, removing the cvxopt dependency.

## [1.1.0] - 2018-08-05

### Added

- Portfolio return for realized stock returns.

## [1.0.2] - 2018-06-28

### Fixed

- Minor adjustments.

## [1.0.1] - 2018-06-28

### Fixed

- Minor adjustments.

## 1.0.0 - 2018-06-28

### Added

- First release on PyPI.
- Stock and Portfolio classes.
- Minimum variance portfolio, efficient frontier and tangency portfolio.

[Unreleased]: https://github.com/condereis/mean-variance-portfolio/compare/v2.0.0...HEAD
[2.0.0]: https://github.com/condereis/mean-variance-portfolio/compare/v1.3.2...v2.0.0
[1.3.2]: https://github.com/condereis/mean-variance-portfolio/compare/v1.3.1...v1.3.2
[1.3.1]: https://github.com/condereis/mean-variance-portfolio/compare/v1.3.0...v1.3.1
[1.3.0]: https://github.com/condereis/mean-variance-portfolio/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/condereis/mean-variance-portfolio/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/condereis/mean-variance-portfolio/compare/v1.0.2...v1.1.0
[1.0.2]: https://github.com/condereis/mean-variance-portfolio/compare/v1.0.1...v1.0.2
[1.0.1]: https://github.com/condereis/mean-variance-portfolio/releases/tag/v1.0.1
