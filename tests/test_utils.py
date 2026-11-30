import numpy as np

from mvport.utils import MAX_MEAN_ABSOLUTE_WEIGHT, get_random_weights


def test_weights_add_up_to_one(rng: np.random.Generator) -> None:
    for _ in range(100):
        weights = get_random_weights(5, rng)
        assert weights.shape == (5,)
        np.testing.assert_allclose(weights.sum(), 1)
        assert np.abs(weights).mean() < MAX_MEAN_ABSOLUTE_WEIGHT


def test_explicit_generator_is_reproducible() -> None:
    first = get_random_weights(4, np.random.default_rng(1))
    second = get_random_weights(4, np.random.default_rng(1))
    np.testing.assert_array_equal(first, second)


def test_default_generator_follows_numpy_seed() -> None:
    np.random.seed(7)
    first = get_random_weights(4)
    np.random.seed(7)
    second = get_random_weights(4)
    np.testing.assert_array_equal(first, second)
