import numpy as np
import pytest

from mvport import Portfolio

RETURNS_AAPL = [0.1, 0.2, 0.3]
RETURNS_AMZN = [0.1, 0.5, 0.3]


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(20261130)


@pytest.fixture
def two_stocks() -> Portfolio:
    portfolio = Portfolio()
    portfolio.add_stock("AAPL", RETURNS_AAPL)
    portfolio.add_stock("AMZN", RETURNS_AMZN)
    return portfolio


@pytest.fixture
def four_stocks(rng: np.random.Generator) -> Portfolio:
    portfolio = Portfolio()
    for ticker, mean, variance in [
        ("S1", 0.15, 0.5),
        ("S2", 0.25, 1.0),
        ("S3", 0.40, 1.2),
        ("S4", 0.50, 1.6),
    ]:
        portfolio.add_stock(ticker, portfolio.generate_return_series(mean, variance, 500, rng))
    return portfolio
