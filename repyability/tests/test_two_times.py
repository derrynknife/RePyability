"""One time and then another, both varying (``rbd/_two_times.py``): against
closed forms, and what a tested unit makes of it."""

import numpy as np
import pytest
import surpyval as surv

from repyability import RepairableRBD
from repyability.rbd._two_times import TwoTimes, two_times

E = surv.Exponential.from_params
G = surv.Gamma.from_params
U = surv.Uniform.from_params
W = surv.Weibull.from_params


@pytest.mark.parametrize("ratio", [1e-5, 0.2, 30.0, 1e6])
def test_two_exponentials_are_a_hypoexponential(ratio):
    # Rates a and b: exp(-a x) and exp(-b x) weighted b / (b - a) and
    # -a / (b - a), and each chance keeps its digits in its own tail.
    a, b = 0.5, 0.5 * ratio
    total = TwoTimes(E([a]), E([b]))
    slow = 1.0 / min(a, b)
    x = slow * np.array([1e-4, 0.01, 0.3, 1.0, 5.0, 20.0])
    sf = (b * np.exp(-a * x) - a * np.exp(-b * x)) / (b - a)
    np.testing.assert_allclose(total.sf(x), sf, rtol=2e-5)
    cdf = (a * np.expm1(-b * x) - b * np.expm1(-a * x)) / (b - a)
    np.testing.assert_allclose(total.ff(x[2:]), cdf[2:], rtol=2e-5)
    # Nothing is over at once, and all is by the end of time.
    assert total.ff(np.array([0.0, 1e9 * slow])).tolist() == [0.0, 1.0]


def test_two_gammas_of_one_rate_are_a_gamma():
    # Of shapes far below and above 1, whose chances rise as those powers
    # of the time.
    for one, two in ((0.11, 0.3), (0.2, 40.0), (25.0, 60.0)):
        total, right = TwoTimes(G([one, 2.0]), G([two, 2.0])), G(
            [one + two, 2.0]
        )
        x = right.qf(np.array([1e-9, 1e-4, 0.1, 0.5, 0.9, 1 - 1e-6]))
        np.testing.assert_allclose(total.ff(x), right.ff(x), rtol=2e-5)
        np.testing.assert_allclose(total.sf(x), right.sf(x), rtol=2e-5)


@pytest.mark.parametrize("one, two", [(30.0, 1.0), (3.0, 0.11), (0.11, 3.0)])
def test_a_tiny_chance_of_being_over_keeps_its_digits(one, two):
    # Two gammas of one rate again, so early that hardly any are over: one
    # in a million million is, or a thousandth of that.
    total, right = TwoTimes(G([one, 2.0]), G([two, 2.0])), G([one + two, 2.0])
    x = right.qf(np.array([1e-15, 1e-12, 1e-10, 1e-7]))
    apart = np.abs(total.ff(x) - right.ff(x))
    assert (apart <= 1e-4 * np.maximum(right.ff(x), 1e-12)).all()


def test_two_uniforms_are_a_trapezium():
    # From 2 to 3 hours and then from 0 to 4: the density rises to 1/4 over
    # the first hour from 2, stays there to 6 and falls to 0 at 7.
    total = TwoTimes(U([2.0, 3.0]), U([0.0, 4.0]))
    x = np.array([1.0, 2.0, 2.2, 3.0, 4.5, 6.0, 6.9, 7.0, 8.0])
    right = [0.0, 0.0, 0.005, 0.125, 0.5, 0.875, 0.99875, 1.0, 1.0]
    np.testing.assert_allclose(total.ff(x), right, atol=1e-6)
    np.testing.assert_allclose(total.sf(x), 1.0 - total.ff(x), atol=1e-12)


def test_a_total_is_kept_while_its_models_live():
    one, two = W([3.0, 0.8]), W([0.01, 2.0])
    assert two_times(one, two) is two_times(one, two)
    assert two_times(two, one) is not two_times(one, two)


@pytest.mark.parametrize("shorter", [1.0, 0.01])
def test_a_tested_unit_back_within_a_step_of_the_grid(shorter):
    # Tested every 1,000 hours, first at 20; a test and a repair of
    # exponential times, minutes or less against the grid's step of half an
    # hour. From the first test on it is up if it was working then and is
    # past the test, or was not and is past the test and the repair, and
    # has not failed since: exponentials folded together.
    fail, test, repair = 1.0 / 500.0, 3.0 / shorter, 1.25 / shorter
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": E([fail]),
                "repairability": E([repair]),
                "inspection": {
                    "interval": 1000.0,
                    "offset": 20.0,
                    "duration": E([test]),
                },
            }
        },
    )
    found = -np.expm1(-20.0 * fail)
    s = shorter * np.array([0.02, 0.1, 0.4, 1.0, 5.0, 100.0])

    def folded(rate, value):
        """``value`` (of a rate) of a time of ``rate`` and then a life."""
        return (value(fail) - value(rate)) / (rate - fail)

    def up(value):
        tested = test * folded(test, value)
        both = folded(test, value) - folded(repair, value)
        both *= test * repair / (repair - test)
        return (1.0 - found) * tested + found * both

    at = up(lambda rate: np.exp(-rate * s))
    np.testing.assert_allclose(
        rbd.point_unavailability(20.0 + s), 1.0 - at, rtol=1e-5
    )
    # Hours up since the test: each exponential's integral.
    since = up(lambda rate: -np.expm1(-rate * s) / rate)
    before = 20.0 - found / fail
    downtime = rbd.expected_events(20.0 + s).system_downtime
    np.testing.assert_allclose(downtime, before + s - since, rtol=1e-5)
