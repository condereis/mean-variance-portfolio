"""Portfolio module."""

from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from ._types import FloatArray
from .stock import Stock
from .utils import get_random_weights

# Below this determinant the covariance matrix is treated as singular.
SINGULARITY_TOLERANCE = 1e-10


# Mean, variance, Sharpe ratio and weights of a portfolio.
Evaluation = tuple[float, float, float, FloatArray]


class _FrontierConstants(NamedTuple):
    """Closed-form constants of the mean-variance frontier."""

    a: float
    b: float
    c: float
    delta: float


class Portfolio:
    """Class for calculating mean-variance portfolios.

    Portfolio optimization is done using mean-variance analysis, the
    framework developed by Harry Markowitz in 1952 for assembling a
    portfolio of assets such that the expected return is maximized for a
    given level of risk. Short selling is allowed.

    >>> import mvport as mv
    >>> portfolio = mv.Portfolio()
    """

    def __init__(self) -> None:
        """Instantiate Portfolio class."""
        self.__stock_list: list[Stock] = []
        self.cov: FloatArray = np.empty((0, 0))
        self.R: FloatArray = np.empty(0)

    def __recalculate_parameters(self) -> None:
        if not self.__stock_list:
            self.cov = np.empty((0, 0))
            self.R = np.empty(0)
            return
        returns = np.array([s.get_returns() for s in self.__stock_list])
        self.cov = np.atleast_2d(np.cov(returns))
        self.R = np.array([s.get_mean() for s in self.__stock_list])

    def add_stock(self, ticker: str, returns: ArrayLike) -> None:
        """Add a stock to the portfolio.

        >>> portfolio.add_stock("AAPL", [0.1, 0.2, 0.3])

        :param ticker: Stock's ticker.
        :type ticker: str
        :param returns: Stock's returns.
        :type returns: array_like
        :raises ValueError: If the ticker is already in the portfolio.
        """
        if ticker in self.__stock_list:
            raise ValueError("Stock is already part of this portfolio.")
        self.__stock_list.append(Stock(ticker, returns))
        self.__recalculate_parameters()

    def get_stock(self, ticker: str) -> Stock:
        """Get a stock from the portfolio by ticker.

        >>> portfolio.get_stock("AAPL")
        <Stock AAPL>

        :raises ValueError: If the ticker is not in the portfolio.
        """
        for stock in self.__stock_list:
            if ticker == stock.get_ticker():
                return stock
        raise ValueError("Stock is not part of this portfolio.")

    def get_stock_list(self) -> list[Stock]:
        """Get the portfolio's stocks, in insertion order.

        >>> portfolio.get_stock_list()
        [<Stock AAPL>, <Stock AMZN>]
        """
        return self.__stock_list

    def remove_stock(self, ticker: str) -> None:
        """Remove a stock from the portfolio.

        >>> portfolio.remove_stock("AAPL")

        :raises ValueError: If the ticker is not in the portfolio.
        """
        self.__stock_list.remove(ticker)  # type: ignore[arg-type]  # Stock == str by ticker
        self.__recalculate_parameters()

    def get_means(self) -> FloatArray:
        """Get the mean return of each stock, in insertion order.

        >>> portfolio.get_means()
        array([0.2, 0.3])
        """
        return self.R

    def get_covariance(self) -> FloatArray:
        """Get the sample covariance matrix (ddof=1) of the stocks' returns.

        >>> portfolio.get_covariance()
        array([[0.01, 0.01],
               [0.01, 0.04]])
        """
        return self.cov

    def generate_return_series(
        self,
        mean: float = 0,
        variance: float = 1,
        length: int = 1000,
        rng: np.random.Generator | None = None,
    ) -> FloatArray:
        """Generate a normally distributed return series.

        >>> portfolio.generate_return_series(mean=0, variance=1, length=3)
        array([ 0.78030572, -0.45237186, -0.59878088])

        :param mean: Returns' mean.
        :param variance: Returns' variance.
        :param length: Number of samples.
        :param rng: Random generator. Defaults to NumPy's global generator.
        """
        normal = np.random.normal if rng is None else rng.normal
        return normal(mean, np.sqrt(variance), length)

    def evaluate(
        self,
        weights: ArrayLike | None = None,
        rf_rate: float = 0.0,
        mode: Literal["weights", "random"] = "weights",
        rng: np.random.Generator | None = None,
    ) -> Evaluation:
        """Evaluate the portfolio for given or random weights.

        The weights are also stored on each stock, which ``get_return`` uses.

        >>> mean, variance, sharpe_ratio, weights = portfolio.evaluate([0.5, 0.5])

        :param weights: One weight per stock, in insertion order.
        :param rf_rate: Risk free return rate.
        :param mode: ``"weights"`` to use ``weights``, ``"random"`` to draw them.
        :param rng: Random generator for ``mode="random"``.
        :returns: Mean, variance, Sharpe ratio and weights.
        :raises ValueError: If ``mode`` is unknown or no weights are given.
        """
        if mode == "random":
            weights = get_random_weights(len(self.__stock_list), rng)
        elif mode != "weights":
            raise ValueError(f"Unknown mode {mode!r}; use 'weights' or 'random'.")
        if weights is None:
            raise ValueError("Pass weights or use mode='random'.")

        w = np.asarray(weights, dtype=np.float64)
        mean = float(w @ self.R)
        variance = float(w @ self.cov @ w)
        sharpe_ratio = (mean - rf_rate) / np.sqrt(variance)

        for stock, weight in zip(self.__stock_list, w, strict=True):
            stock.set_portfolio_weight(float(weight))

        return mean, variance, float(sharpe_ratio), w

    def get_return(self, return_per_stock: dict[str, float]) -> float:
        """Get the portfolio return for realized returns of each stock.

        Uses the weights stored by the last ``evaluate`` call.

        >>> portfolio.get_return({"AAPL": 0.2544, "AMZN": -0.0245})
        0.11495

        :param return_per_stock: Realized return of each stock, by ticker.
        :raises ValueError: If the portfolio was never evaluated.
        :raises KeyError: If a stock's ticker is missing from the dictionary.
        """
        total_return = 0.0
        for stock in self.__stock_list:
            weight = stock.get_portfolio_weight()
            if weight is None:
                raise ValueError("Portfolio has no weights yet; call evaluate() first.")
            total_return += return_per_stock[stock.get_ticker()] * weight
        return total_return

    def get_minimum_variance_portfolio(self, mean: float, rf_rate: float = 0.0) -> Evaluation:
        """Get the portfolio with the lowest variance for a given expected return.

        >>> portfolio.get_minimum_variance_portfolio(0.25)

        :param mean: Portfolio's expected return.
        :param rf_rate: Risk free return rate, used for the Sharpe ratio.
        :returns: Mean, variance, Sharpe ratio and weights.
        """
        cov_inv = self.__inverse_covariance()
        a, b, c, delta = self.__frontier_constants(cov_inv)
        ones = np.ones(len(self.__stock_list))

        lambda_1 = (c - b * mean) / delta
        lambda_2 = (a * mean - b) / delta
        weights = lambda_1 * cov_inv @ ones + lambda_2 * cov_inv @ self.R
        return self.evaluate(weights / weights.sum(), rf_rate)

    def get_efficient_frontier(
        self, n_points: int = 100, max_mean: float | None = None
    ) -> tuple[FloatArray, FloatArray]:
        """Get points on the efficient frontier.

        The frontier starts at the global minimum variance portfolio.

        >>> means, variances = portfolio.get_efficient_frontier(5)

        :param n_points: Number of points.
        :param max_mean: Highest mean on the frontier. Defaults to the highest
            mean among the stocks.
        :returns: Means and variances of the frontier points.
        """
        a, b, c, delta = self.__frontier_constants(self.__inverse_covariance())
        if max_mean is None:
            max_mean = float(np.max(self.R))
        means = np.linspace(b / a, max_mean, n_points)
        variances = (a * means**2 - 2 * b * means + c) / delta
        return means, variances

    def get_tangency_portfolio(self, rf_rate: float = 0.0) -> Evaluation:
        """Get the tangency portfolio.

        The tangency portfolio maximizes the Sharpe ratio for a given risk
        free return rate. It is computed in closed form.

        >>> portfolio.get_tangency_portfolio(0.2)

        :param rf_rate: Risk free return rate.
        :returns: Mean, variance, Sharpe ratio and weights.
        """
        cov_inv = self.__inverse_covariance()
        a, b, _, _ = self.__frontier_constants(cov_inv)
        ones = np.ones(len(self.__stock_list))

        weights = cov_inv @ (self.R - rf_rate * ones) / (b - a * rf_rate)
        return self.evaluate(weights / weights.sum(), rf_rate)

    def __inverse_covariance(self) -> FloatArray:
        """Invert the covariance matrix, falling back to the pseudo-inverse."""
        if np.linalg.det(self.cov) > SINGULARITY_TOLERANCE:
            return np.linalg.inv(self.cov)
        return np.linalg.pinv(self.cov)

    def __frontier_constants(self, cov_inv: FloatArray) -> _FrontierConstants:
        ones = np.ones(len(self.__stock_list))
        a = float(ones @ cov_inv @ ones)
        b = float(ones @ cov_inv @ self.R)
        c = float(self.R @ cov_inv @ self.R)
        return _FrontierConstants(a, b, c, a * c - b**2)
