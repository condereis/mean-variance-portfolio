"""
Utility functions.
"""

import numpy as np

# Reject weight samples whose mean absolute weight reaches this value.
MAX_MEAN_ABSOLUTE_WEIGHT = 2


def get_random_weights(total):
    """Create an array of weights adding to 1"""
    good_sample = False
    while not good_sample:
        w = np.random.uniform(-1, 1, total)
        w /= np.sum(w)
        if np.sum(np.abs(w)) / total < MAX_MEAN_ABSOLUTE_WEIGHT:
            good_sample = True
    return w
