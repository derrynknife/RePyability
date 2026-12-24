"""The chance of each number of failures and planned replacements in a window
(``maintenance._window_cycles``): each to a share of itself, down to 1e-12,
and what cannot happen at 0, against closed forms."""

import math

import numpy as np
import pytest
import surpyval as surv
from scipy.stats import gamma, poisson

from repyability import NonRepairable
from repyability.maintenance._window_cycles import Cycles
from repyability.tests.accuracy.lives import Life, counted

#: The share of itself (or of 1e-12) a chance may be off by.
NEAR = 2e-4


def close(given, right):
    given, right = np.asarray(given, float), np.asarray(right, float)
    size = tuple(np.maximum(given.shape, right.shape))
    both = np.zeros((2, *size))
    for out, table in zip(both, (given, right)):
        out[tuple(slice(0, n) for n in table.shape)] = table
    off = np.abs(both[0] - both[1])
    return bool(np.all(off <= NEAR * np.maximum(both[1], 1e-12)))


def table(window) -> np.ndarray:
    """A window's chances from no failure and no planned replacement."""
    before = ((window.failures[0], 0), (window.planned[0], 0))
    return np.pad(window.probabilities, before)


def in_a_row(stages: float, until: float, most: int = 400) -> np.ndarray:
    """The chance of each number of gamma lives of so many ``stages`` that
    end one after another by ``until``: ``n`` of them are a gamma life of
    ``n`` times the stages."""
    lives = stages * np.arange(1, most)
    by = np.r_[1.0, gamma.cdf(until, lives), 0.0]
    after = np.r_[0.0, gamma.sf(until, lives), 1.0]
    return np.where(by[:-1] < 0.5, by[:-1] - by[1:], after[1:] - after[:-1])


@pytest.mark.parametrize("stages", [0.111, 0.5, 4.0, 100.0])
@pytest.mark.parametrize("lives", [0.01, 1.0, 10.0])
def test_gamma_lives_run_to_failure(stages, lives):
    # The range of the accuracy standard: a spread of 3 down to 0.1.
    part = NonRepairable(surv.Gamma.from_params([stages, 1.0]))
    found = part.counts_by_window([lives * stages]).total
    right = in_a_row(stages, lives * stages)
    assert close(table(found)[:, 0], right)


@pytest.mark.parametrize("stages", [0.111, 0.5, 4.0])
def test_gamma_lives_replaced_on_dates(stages):
    part = NonRepairable(surv.Gamma.from_params([stages, 1.0]))
    found = part.counts_by_window(
        [0.9 * stages], every=0.3 * stages, resets=False
    ).total
    each = in_a_row(stages, 0.3 * stages, 200)
    right = np.convolve(np.convolve(each, each), each)
    assert found.planned.tolist() == [2]
    assert close(table(found)[:, 2], right)


def test_what_cannot_happen_has_no_chance():
    # A part that is replaced by 500 h cannot pass 500 h with nothing done,
    # nor 1,000 h with one thing, however many fail in their first moments.
    part = NonRepairable(
        surv.Weibull.from_params([1000.0, 0.5]), unplanned_cost=1.0
    )
    for ends in ([300.0, 800.0], [137.0, 637.0]):
        window = part.counts_by_window(ends, every=500.0, resets=True)
        P = table(window.windows[1])
        assert P[0, 0] == 0.0 and P[0, 1] > 0.1
    P = table(part.counts_by_window([1000.0], every=500.0, resets=True).total)
    assert P[0, 1] == pytest.approx(math.exp(-2 * 0.5**0.5), rel=1e-12)
    assert P[0, 0] == P[1, 0] == 0.0


def test_two_failures_before_two_guaranteed_lives_have_no_chance():
    part = NonRepairable(surv.Weibull.from_params([900.0, 0.5], gamma=100.0))
    found = part.counts_by_window([199.99]).total
    assert found.failures.tolist() == [0, 1]
    found = part.counts_by_window([200.0]).total
    assert found.failures.tolist() == [0, 1]


@pytest.mark.parametrize("every", [10.0, 10.0 / 3.0, 0.2])
def test_random_failures_between_planned_replacements(every):
    # At random, how often a part is replaced changes nothing of its failures:
    # with many more intervals in the window than failures too.
    part = NonRepairable(surv.Exponential.from_params([0.03]))
    out = part.counts_by_window([25.0, 100.0], every=every, resets=True)
    for window in [*out.windows, out.total]:
        right = poisson.pmf(np.arange(60), 0.03 * window.window)
        assert close(table(window).sum(axis=1), right)


@pytest.mark.parametrize("every", [math.inf, 100.0, 130.7])
@pytest.mark.parametrize(
    "age, start", [(0.0, 0.0), (0.0, 300.0), (0.0, 400.0), (150.0, 0.0)]
)
def test_the_chances_add_up(every, age, start):
    """Whatever a window's ends fall on: many of this life fail in the first
    moments after each is put in, on whichever side of an end that is."""
    life = surv.Gamma.from_params([0.111, 1 / 4000.0])
    for length in (100.0, 150.0, 212.3):
        cycles = Cycles(life, every)
        cycles.span = start + length
        for step in (2.0, 1.769, 0.995):
            h = cycles.step(step, (age, start, start + length))
            P = cycles.counts(age, start, start + length, h)
            assert P.sum() == pytest.approx(1.0, abs=1e-12)
            assert P.min() >= 0.0


def test_a_window_nearly_as_long_as_the_time_before_it():
    # (Their totals are followed on grids of nearly the same length.)
    cycles = Cycles(surv.Exponential.from_params([0.002]), math.inf)
    cycles.span = 1094.636
    P = cycles.counts(585.783, 535.268, 1094.636, 3.2324)
    right = poisson.pmf(np.arange(len(P)), 0.002 * (1094.636 - 535.268))
    assert P[:, 0] == pytest.approx(right, abs=1e-5)
    assert P.sum() == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("shape", [0.4, 0.5, 1.0, 3.0])
@pytest.mark.parametrize("age, start, end", [(0, 3, 8), (1, 7, 25)])
def test_replaced_at_an_age_against_steps_followed_apart(
    shape, age, start, end
):
    """Against the accuracy check's own count (renewals on small steps, the
    step halved until it settles), the windows' ends on the plan's times."""
    life = Life(((1.0, "weibull", 1000.0, shape),))
    right = counted(
        life, 100.0 * start, 100.0 * end, 100.0 * age, 500.0, 100.0
    )
    part = NonRepairable(surv.Weibull.from_params([1000.0, shape]))
    found = part.counts_by_window(
        [100.0 * start, 100.0 * end], every=500.0, resets=True, age=100.0 * age
    ).windows[1]
    assert close(table(found), right)


def test_the_grid_has_the_plans_times_and_the_windows_on_its_points():
    cycles = Cycles(surv.Weibull.from_params([900.0, 0.4], gamma=60.0), 300.0)
    cycles.span = 2400.0
    times = (150.0, 2300.0, 2400.0)
    h = cycles.step(7.0, times)
    assert 7.0 / 8 <= h <= 7.0
    points = np.array([300.0, 60.0, *times]) / h
    assert points == pytest.approx(np.round(points), abs=1e-9)
    # A time with no measure in common with the plan's is left where it is.
    assert cycles.step(7.0, (100.0 * math.pi,)) == pytest.approx(20 / 3)
