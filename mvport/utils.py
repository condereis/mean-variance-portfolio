"""Utility functions."""

import numpy as np

from ._types import FloatArray

# Reject weight samples whose mean absolute weight reaches this value.
MAX_MEAN_ABSOLUTE_WEIGHT = 2


def get_random_weights(total: int, rng: np.random.Generator | None = None) -> FloatArray:
    """Draw random portfolio weights that add up to 1.

    Short positions are allowed. Samples whose mean absolute weight reaches
    ``MAX_MEAN_ABSOLUTE_WEIGHT`` are discarded to avoid extreme leverage.

    :param total: Number of weights.
    :param rng: Random generator. Defaults to NumPy's global generator, so
        ``np.random.seed`` keeps controlling the draws.
    """
    uniform = np.random.uniform if rng is None else rng.uniform
    while True:
        weights = uniform(-1, 1, total)
        weights /= np.sum(weights)
        if np.sum(np.abs(weights)) / total < MAX_MEAN_ABSOLUTE_WEIGHT:
            return weights
