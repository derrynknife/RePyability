"""``utils.roots.last_within``: the last number within a limit."""

import math

import numpy as np
import pytest

from repyability.utils.roots import last_within


@pytest.mark.parametrize(
    "limit, low, high",
    [
        (1.0 / 3.0, 0.0, 1.0),
        (1.0 / 3.0, 0.0, float(np.finfo(float).max)),
        (5e-324, 0.0, 1.0),  # the least number above 0
        (1e300, 1.0, math.inf),
        (2.5, 2.5, 3.0),
    ],
)
def test_the_last_number_within_a_limit(limit, low, high):
    calls = []

    def within(x):
        calls.append(x)
        return x <= limit

    assert last_within(within, low, high) == limit
    assert len(calls) <= 64
