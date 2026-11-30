"""Stock module."""

import numpy as np
from numpy.typing import ArrayLike

from ._types import FloatArray


class Stock:
    """A single asset and its return series.

    >>> import mvport as mv
    >>> stock = mv.Stock("AAPL", [0.1, 0.2, 0.3])
    >>> stock
    <Stock AAPL>

    :param ticker: Stock ticker.
    :type ticker: str
    :param returns: Stock's returns.
    :type returns: array_like
    """

    def __init__(self, ticker: str, returns: ArrayLike) -> None:
        """Instantiate Stock class."""
        self.__ticker = ticker
        self.__weight: float | None = None
        self.set_returns(returns)

    def __repr__(self) -> str:
        """An unambiguous representation of a Stock's instance."""
        return f"<Stock {self.__ticker}>"

    def __hash__(self) -> int:
        """Hash consistent with equality: a Stock hashes like its ticker."""
        return hash(self.__ticker)

    def __eq__(self, other: object) -> bool:
        """A Stock equals another Stock or a string with the same ticker."""
        if isinstance(other, Stock):
            return self.__ticker == other.get_ticker()
        if isinstance(other, str):
            return self.__ticker == other
        return NotImplemented

    def get_ticker(self) -> str:
        """Get stock's ticker.

        >>> stock.get_ticker()
        'AAPL'
        """
        return self.__ticker

    def set_ticker(self, ticker: str) -> None:
        """Set stock's ticker.

        >>> stock.set_ticker("MSFT")
        >>> stock
        <Stock MSFT>
        """
        self.__ticker = ticker

    def get_returns(self) -> FloatArray:
        """Get stock's returns.

        >>> stock.get_returns()
        array([0.1, 0.2, 0.3])
        """
        return self.__returns

    def set_returns(self, returns: ArrayLike) -> None:
        """Set stock's returns and update its mean and variance.

        >>> stock.set_returns([-1, 0, 1])
        """
        self.__returns = np.asarray(returns, dtype=np.float64)
        self.__mean = float(np.mean(self.__returns))
        self.__variance = float(np.var(self.__returns))

    def get_mean(self) -> float:
        """Get the mean of the stock's returns.

        >>> stock.get_mean()
        0.2
        """
        return self.__mean

    def get_variance(self) -> float:
        """Get the population variance (ddof=0) of the stock's returns.

        >>> stock.get_variance()
        0.006666666666666667
        """
        return self.__variance

    def get_portfolio_weight(self) -> float | None:
        """Get stock's weight on the portfolio, or None before any evaluation.

        >>> stock.get_portfolio_weight()
        0.2
        """
        return self.__weight

    def set_portfolio_weight(self, weight: float) -> None:
        """Set stock's weight on the portfolio.

        >>> stock.set_portfolio_weight(0.2)
        """
        self.__weight = weight
