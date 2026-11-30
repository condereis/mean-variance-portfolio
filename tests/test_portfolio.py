import numpy as np
import pytest

from mvport import Portfolio

from .conftest import RETURNS_AAPL, RETURNS_AMZN


def sharpe(mean: float, variance: float, rf_rate: float) -> float:
    return float((mean - rf_rate) / np.sqrt(variance))


class TestStockManagement:
    def test_get_stock(self, two_stocks: Portfolio) -> None:
        stock = two_stocks.get_stock("AAPL")
        assert stock.get_ticker() == "AAPL"
        np.testing.assert_array_equal(stock.get_returns(), RETURNS_AAPL)

    def test_get_missing_stock_raises(self, two_stocks: Portfolio) -> None:
        with pytest.raises(ValueError, match="not part"):
            two_stocks.get_stock("MSFT")

    def test_stock_list_keeps_insertion_order(self, two_stocks: Portfolio) -> None:
        assert [s.get_ticker() for s in two_stocks.get_stock_list()] == ["AAPL", "AMZN"]

    def test_add_stock(self, two_stocks: Portfolio) -> None:
        two_stocks.add_stock("MSFT", [1, 2, 3])
        np.testing.assert_array_equal(two_stocks.get_stock("MSFT").get_returns(), [1, 2, 3])
        assert two_stocks.get_covariance().shape == (3, 3)

    def test_add_duplicate_raises(self, two_stocks: Portfolio) -> None:
        with pytest.raises(ValueError, match="already"):
            two_stocks.add_stock("AAPL", [1, 2, 3])

    def test_remove_stock_recalculates_parameters(self, two_stocks: Portfolio) -> None:
        two_stocks.remove_stock("AAPL")
        assert [s.get_ticker() for s in two_stocks.get_stock_list()] == ["AMZN"]
        np.testing.assert_allclose(two_stocks.get_means(), [np.mean(RETURNS_AMZN)])
        np.testing.assert_allclose(two_stocks.get_covariance(), [[np.var(RETURNS_AMZN, ddof=1)]])

    def test_remove_last_stock_empties_parameters(self, two_stocks: Portfolio) -> None:
        two_stocks.remove_stock("AAPL")
        two_stocks.remove_stock("AMZN")
        assert two_stocks.get_means().shape == (0,)
        assert two_stocks.get_covariance().shape == (0, 0)

    def test_remove_missing_stock_raises(self, two_stocks: Portfolio) -> None:
        with pytest.raises(ValueError):
            two_stocks.remove_stock("MSFT")


class TestParameters:
    def test_means(self, two_stocks: Portfolio) -> None:
        means = two_stocks.get_means()
        assert isinstance(means, np.ndarray)
        assert not isinstance(means, np.matrix)
        np.testing.assert_allclose(means, [np.mean(RETURNS_AAPL), np.mean(RETURNS_AMZN)])

    def test_covariance(self, two_stocks: Portfolio) -> None:
        cov = two_stocks.get_covariance()
        assert not isinstance(cov, np.matrix)
        np.testing.assert_allclose(cov, np.cov([RETURNS_AAPL, RETURNS_AMZN]))

    def test_generate_return_series_moments(self, rng: np.random.Generator) -> None:
        returns = Portfolio().generate_return_series(0.1, 4.0, 200_000, rng)
        assert returns.shape == (200_000,)
        np.testing.assert_allclose(returns.mean(), 0.1, atol=0.02)
        np.testing.assert_allclose(returns.var(), 4.0, rtol=0.02)

    def test_generate_return_series_is_reproducible(self) -> None:
        first = Portfolio().generate_return_series(length=5, rng=np.random.default_rng(3))
        second = Portfolio().generate_return_series(length=5, rng=np.random.default_rng(3))
        np.testing.assert_array_equal(first, second)


class TestEvaluate:
    def test_given_weights(self, two_stocks: Portfolio) -> None:
        mean, variance, sharpe_ratio, weights = two_stocks.evaluate([0.5, 0.5], 0.05)
        np.testing.assert_allclose(mean, 0.25)
        np.testing.assert_allclose(variance, 0.0175)
        np.testing.assert_allclose(sharpe_ratio, (0.25 - 0.05) / np.sqrt(0.0175))
        np.testing.assert_array_equal(weights, [0.5, 0.5])
        assert weights.ndim == 1

    def test_stores_weights_on_stocks(self, two_stocks: Portfolio) -> None:
        two_stocks.evaluate([0.3, 0.7])
        assert two_stocks.get_stock("AAPL").get_portfolio_weight() == pytest.approx(0.3)
        assert two_stocks.get_stock("AMZN").get_portfolio_weight() == pytest.approx(0.7)

    def test_random_weights(self, two_stocks: Portfolio, rng: np.random.Generator) -> None:
        mean, variance, _, weights = two_stocks.evaluate(mode="random", rng=rng)
        np.testing.assert_allclose(weights.sum(), 1)
        np.testing.assert_allclose(mean, weights @ two_stocks.get_means())
        np.testing.assert_allclose(variance, weights @ two_stocks.get_covariance() @ weights)

    def test_unknown_mode_raises(self, two_stocks: Portfolio) -> None:
        with pytest.raises(ValueError, match="Unknown mode"):
            two_stocks.evaluate([0.5, 0.5], mode="equal")  # type: ignore[arg-type]

    def test_missing_weights_raises(self, two_stocks: Portfolio) -> None:
        with pytest.raises(ValueError, match="Pass weights"):
            two_stocks.evaluate()

    def test_wrong_number_of_weights_raises(self, two_stocks: Portfolio) -> None:
        with pytest.raises(ValueError):
            two_stocks.evaluate([1.0])


class TestGetReturn:
    def test_uses_last_evaluated_weights(self, two_stocks: Portfolio) -> None:
        two_stocks.evaluate([0.5, 0.5])
        assert two_stocks.get_return({"AAPL": 0.0, "AMZN": 1.0}) == pytest.approx(0.5)

    def test_before_evaluate_raises(self, two_stocks: Portfolio) -> None:
        with pytest.raises(ValueError, match="evaluate"):
            two_stocks.get_return({"AAPL": 0.0, "AMZN": 1.0})

    def test_missing_ticker_raises(self, two_stocks: Portfolio) -> None:
        two_stocks.evaluate([0.5, 0.5])
        with pytest.raises(KeyError):
            two_stocks.get_return({"AAPL": 0.0})


class TestMinimumVariance:
    def test_matches_two_asset_closed_form(self, two_stocks: Portfolio) -> None:
        # With two assets the target return alone pins down the weights.
        target = 0.27
        m1, m2 = two_stocks.get_means()
        w1 = (target - m2) / (m1 - m2)
        expected = np.array([w1, 1 - w1])

        mean, variance, _, weights = two_stocks.get_minimum_variance_portfolio(target)

        np.testing.assert_allclose(weights, expected)
        np.testing.assert_allclose(mean, target)
        np.testing.assert_allclose(variance, expected @ two_stocks.get_covariance() @ expected)

    def test_reaches_target_with_lowest_variance(
        self, four_stocks: Portfolio, rng: np.random.Generator
    ) -> None:
        target = 0.3
        mean, variance, _, weights = four_stocks.get_minimum_variance_portfolio(target)
        np.testing.assert_allclose(mean, target)
        np.testing.assert_allclose(weights.sum(), 1)

        # Any other fully invested portfolio with the same mean has more variance.
        cov, means = four_stocks.get_covariance(), four_stocks.get_means()
        for _ in range(200):
            direction = rng.normal(size=4)
            # Project out the budget and target-return constraints.
            basis = np.vstack([np.ones(4), means])
            direction -= basis.T @ np.linalg.solve(basis @ basis.T, basis @ direction)
            other = weights + 0.1 * direction
            assert other @ cov @ other >= variance

    def test_sharpe_uses_risk_free_rate(self, two_stocks: Portfolio) -> None:
        mean, variance, sharpe_ratio, _ = two_stocks.get_minimum_variance_portfolio(0.25, 0.1)
        np.testing.assert_allclose(sharpe_ratio, sharpe(mean, variance, 0.1))


class TestEfficientFrontier:
    def test_starts_at_global_minimum_variance(self, four_stocks: Portfolio) -> None:
        means, variances = four_stocks.get_efficient_frontier(50)
        assert means.shape == variances.shape == (50,)
        assert variances[0] == pytest.approx(variances.min())
        np.testing.assert_allclose(means[-1], four_stocks.get_means().max())

    def test_max_mean(self, four_stocks: Portfolio) -> None:
        means, _ = four_stocks.get_efficient_frontier(10, max_mean=0.8)
        np.testing.assert_allclose(means[-1], 0.8)

    def test_points_match_minimum_variance_portfolios(self, four_stocks: Portfolio) -> None:
        means, variances = four_stocks.get_efficient_frontier(5)
        for mean, variance in zip(means, variances, strict=True):
            _, expected, _, _ = four_stocks.get_minimum_variance_portfolio(mean)
            np.testing.assert_allclose(variance, expected)

    def test_dominates_random_portfolios(
        self, four_stocks: Portfolio, rng: np.random.Generator
    ) -> None:
        means, variances = four_stocks.get_efficient_frontier(200)
        for _ in range(500):
            mean, variance, _, _ = four_stocks.evaluate(mode="random", rng=rng)
            if means[0] <= mean <= means[-1]:
                frontier_variance = np.interp(mean, means, variances)
                assert frontier_variance <= variance + 1e-9


class TestTangency:
    @pytest.mark.parametrize("rf_rate", [0.0, 0.05, 0.1])
    def test_has_highest_sharpe_on_frontier(self, four_stocks: Portfolio, rf_rate: float) -> None:
        mean, variance, sharpe_ratio, weights = four_stocks.get_tangency_portfolio(rf_rate)
        np.testing.assert_allclose(weights.sum(), 1)
        np.testing.assert_allclose(sharpe_ratio, sharpe(mean, variance, rf_rate))

        means, variances = four_stocks.get_efficient_frontier(500)
        frontier_sharpes = (means - rf_rate) / np.sqrt(variances)
        assert sharpe_ratio >= frontier_sharpes.max() - 1e-9


class TestSingularCovariance:
    def test_uses_pseudo_inverse(self, rng: np.random.Generator) -> None:
        r1 = rng.normal(0.1, 0.2, 50)
        r2 = rng.normal(0.2, 0.3, 50)
        portfolio = Portfolio()
        portfolio.add_stock("A", r1)
        portfolio.add_stock("B", r2)
        portfolio.add_stock("C", (r1 + r2) / 2)  # linear combination: singular covariance

        assert abs(np.linalg.det(portfolio.get_covariance())) < 1e-10
        means, variances = portfolio.get_efficient_frontier(10)
        assert np.all(np.isfinite(variances))
        mean, variance, _, weights = portfolio.get_minimum_variance_portfolio(0.15)
        np.testing.assert_allclose(mean, 0.15)
        np.testing.assert_allclose(weights.sum(), 1)
        assert np.isfinite(variance)
