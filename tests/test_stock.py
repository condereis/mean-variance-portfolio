import numpy as np
import pytest

from mvport import Stock

RETURNS = [-2, -1, 0, 1, 2]


@pytest.fixture
def stock() -> Stock:
    return Stock("AAPL", RETURNS)


def test_ticker_round_trip(stock: Stock) -> None:
    assert stock.get_ticker() == "AAPL"
    stock.set_ticker("MSFT")
    assert stock.get_ticker() == "MSFT"
    assert repr(stock) == "<Stock MSFT>"


def test_returns_are_stored_as_float_array(stock: Stock) -> None:
    returns = stock.get_returns()
    np.testing.assert_array_equal(returns, RETURNS)
    assert returns.dtype == np.float64


def test_set_returns_updates_mean_and_variance(stock: Stock) -> None:
    assert stock.get_mean() == 0
    assert stock.get_variance() == 2
    stock.set_returns([-3, -1, 0, 1, 3])
    np.testing.assert_array_equal(stock.get_returns(), [-3, -1, 0, 1, 3])
    assert stock.get_mean() == 0
    assert stock.get_variance() == 4
    stock.set_returns([0, 1, 2])
    assert stock.get_mean() == 1


def test_weight_is_none_until_set(stock: Stock) -> None:
    assert stock.get_portfolio_weight() is None
    stock.set_portfolio_weight(0.2)
    assert stock.get_portfolio_weight() == 0.2


def test_equality_by_ticker(stock: Stock) -> None:
    assert stock == Stock("AAPL", [1, 2])
    assert stock == "AAPL"
    assert stock != "MSFT"
    assert stock != Stock("MSFT", RETURNS)
    assert stock != 42


def test_hash_is_consistent_with_equality(stock: Stock) -> None:
    same = Stock("AAPL", [1, 2])
    assert hash(stock) == hash(same) == hash("AAPL")
    assert {stock, same} == {stock}
    assert {stock: 1}[same] == 1
