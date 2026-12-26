"""What the accuracy problems follow a part on (``accuracy.tended`` and
``accuracy.forecasts``), where a step of its grid has a corner in it: each
against the same worked out on its own."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad

from repyability.tests.accuracy import load
from repyability.tests.accuracy.forecasts import Clock
from repyability.tests.accuracy.lives import Life
from repyability.tests.accuracy.tended import Service, Tended


def test_a_reading_got_to_as_a_quarter_ends_is_at_its_end():
    """Whichever side of it the running total rounds to."""
    added = {"hours": np.full(12, 0.1)}
    plant = SimpleNamespace(
        begin=100, end=112, working=SimpleNamespace(added=added)
    )
    added["hours"] = np.r_[np.zeros(100), added["hours"]]
    clock = Clock(plant, "hours", 0.0)
    whole = np.arange(1, 12) * 0.1
    for side in (1.0, 1.0 - 1e-13, 1.0 + 1e-13):
        np.testing.assert_array_equal(
            clock.first(whole * side), np.arange(101, 112)
        )
    assert clock.first(np.array([0.25]))[0] == pytest.approx(102.5)


def test_units_put_in_evenly_that_are_guaranteed_for_a_time():
    """Those put in through a step that have failed by each later edge, of a
    life guaranteed for 7.3 hours after which many fail at once, on steps of
    an hour: the mean over when each was put in, integrated on either side of
    the one whose time is up just at the edge."""
    life = Life(((1.0, "gamma", 0.4, 0.01),), 7.3)
    at = np.arange(21.0)
    unit = Tended(
        life, 0.0, at, serviced=[12], does=Service(ratio=5.0, late=4.0)
    )
    found = unit.gone_evenly(2, 20)
    for edge in (10, 11, 15):

        def failed(y):
            return unit.gone(y, 2, 20)[edge - 3]

        ends = np.clip([2.0, edge - 7.3, 3.0], 2.0, 3.0)
        # (By the fifth power of how long before each end.)
        right = math.fsum(
            quad(
                lambda s: 5 * s**4 * (b - a) * failed(b - (b - a) * s**5),
                0.0,
                1.0,
                epsabs=0.0,
                epsrel=1e-9,
            )[0]
            for a, b in zip(ends, ends[1:])
            if b > a
        )
        assert found[edge - 3] == pytest.approx(right, rel=2e-5)


@pytest.mark.parametrize("seed", [300019, 320013])
def test_an_answer_with_a_corner_in_a_step_settles(seed):
    """A month that ends just before a change, and a gamma life of a shape
    under 1 after a guaranteed time: neither came to an answer."""
    pytest.importorskip("mpmath")  # (accuracy.load() needs it)
    problem = load()["forecasts.how_far_a_month_may_go"]
    assert problem.answers(seed)
