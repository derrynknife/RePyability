"""The chance of each number of failures and planned replacements in a window
(``maintenance._window_cycles``): each to a share of itself, down to 1e-12,
and what cannot happen at 0, against closed forms."""

import math

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad
from scipy.stats import gamma, poisson

from repyability import NonRepairable, NonRepairableRBD
from repyability.maintenance._window_cost import AGE, Due, _Plan
from repyability.maintenance._window_cycles import Cut, Cycles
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


#: What is asked for histories of which each is the same.
SIMULATED = {"method": "simulate", "mc_samples": 2, "seed": 1}

#: The hours in a unit of time.
HOURS = {
    "hours": 1.0,
    "days": 24.0,
    "weeks": 168.0,
    "months": 730.5,
    "years": 8766.0,
}


@pytest.mark.parametrize("hours", HOURS.values(), ids=HOURS)
@pytest.mark.parametrize(
    "life, every, resets, failures, planned",
    [
        (54.5, None, None, [2, 4], [0, 0]),
        (54.5, 54.5, True, [2, 4], [0, 0]),
        (54.5, 54.5, False, [2, 4], [2, 4]),
        (100.0, 250.0, True, [2, 4], [0, 0]),
        (100.0, 250.0, False, [2, 3], [1, 1]),
        (100.0, 80.0, True, [0, 0], [3, 5]),
        (100.0, 80.0, False, [0, 0], [3, 5]),
    ],
)
def test_what_falls_on_a_window_s_end_is_in_the_next(
    life, every, resets, failures, planned, hours
):
    """Parts that last the same time each, in windows that end as so many
    lives do, 3 and 7: whichever side of the ends the sums and multiples of
    the times round to. (At one instant a failure comes first: nothing is
    then left to replace at an age, and on fixed times the new part is
    replaced as well.) Once 2.5 and 4, or 3 and 4, in hours; and simulated,
    replaced and never failed."""
    part = NonRepairable(
        surv.ExactEventTime.from_params([life / hours]),
        planned_cost=1.0,
        unplanned_cost=10.0,
    )
    policy = {}
    if every is not None:
        policy = {"every": every / hours, "resets": resets}
    ends = np.array([3, 7]) * (life / hours)
    for route in ({}, SIMULATED):
        got = part.counts_by_window(ends, **policy, **route)
        assert got.expected_failures == pytest.approx(failures, abs=1e-9)
        assert got.expected_planned == pytest.approx(planned, abs=1e-9)


@pytest.mark.parametrize("hours", HOURS.values(), ids=HOURS)
@pytest.mark.parametrize("resets", [True, False])
@pytest.mark.parametrize("age, failures", [(30, [2, 2]), (99.9999, [3, 2])])
def test_a_part_that_fails_as_it_is_due_fails_first(
    age, failures, resets, hours
):
    """Parts that last 100 hours each, the one in now ``age`` old, replaced
    100 hours old, or every 100 hours since that one was put in: up to 250
    hours, and from there to 450."""
    part = NonRepairable(surv.ExactEventTime.from_params([100.0 / hours]))
    planned = [0, 0] if resets else failures
    for route in ({}, SIMULATED):
        got = part.counts_by_window(
            np.array([250.0, 450.0]) / hours,
            100.0 / hours,
            resets=resets,
            age=age / hours,
            **route,
        )
        assert got.expected_failures == pytest.approx(failures, abs=1e-9)
        assert got.expected_planned == pytest.approx(planned, abs=1e-9)


def or_at(time: float, life) -> NonRepairable:
    """A part that fails as ``life`` does, or at ``time`` if it gets there."""
    diagram = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {"a": surv.ExactEventTime.from_params([time]), "b": life},
    )
    return NonRepairable(diagram)


@pytest.mark.parametrize("stages", [0.2, 0.5, 2.0])
def test_lives_that_end_as_they_are_due_or_soon_after_they_begin(stages):
    """Parts of a gamma life that fail at 100 hours if they get there,
    replaced every 100 hours whatever fails. The lives that end between two
    replacements are so many in a row, and as the second falls due the part
    fails if none did, with its replacement: in the window that starts there.
    (A part put in a moment after the first does not get to 100 hours by the
    second, and many fail in such a moment.) Once up to 17% off, warned of as
    0.5%."""
    inside = in_a_row(stages, stages / 10.0)
    at_its_end = np.array([1.0 - inside[0], inside[0]])
    whole = np.append([0.0, inside[0] + inside[1]], inside[2:])
    part = or_at(100.0, surv.Gamma.from_params([stages, stages / 1000.0]))
    got = part.counts_by_window([200.0, 431.7], 100.0, resets=False)

    def one_and_all(*some):
        out = np.ones(1)
        for each in some:
            out = np.convolve(out, each)[: inside.size]
        return out

    first = one_and_all(whole, inside)
    cut_short = in_a_row(stages, 0.0317 * stages)
    second = one_and_all(at_its_end, whole, whole, cut_short)
    for window, right in zip(got.windows, (first, second)):
        assert close(table(window).sum(axis=1), right)
        assert window.expected_planned == pytest.approx(
            1.0 + (window.start > 0.0) * 2.0
        )


def test_a_part_of_some_age_keeps_its_first_moments():
    """A part put in some seconds ago, of a life of which many end in them,
    is known to have got through them."""
    life = surv.Gamma.from_params([0.2, 0.0002])
    got = or_at(100.0, life).counts_by_window(
        [50.0], 100.0, resets=True, age=0.001
    )
    none = float(life.sf(50.001)) / float(life.sf(0.001))
    chances = got.total.failure_probabilities
    assert chances[0] == pytest.approx(none, rel=1e-9)
    assert chances.sum() == pytest.approx(1.0, abs=1e-9)


def test_a_part_put_in_a_moment_after_a_replacement_simulated():
    """Half of the parts fail in some 1e-14 hours, and the others 100 hours
    old; they are replaced every 100 hours whatever fails. Only one put in at
    the replacement itself is 100 hours old at the next, and fails as it is
    due: half the time. So up to 200 hours one of each part's kind before each
    of the two that last, and half a one between them."""
    dead_soon = surv.Exponential.from_params([1e14], lfp_p=0.5)
    n = 4000
    got = or_at(100.0, dead_soon).counts_by_window(
        [200.0], 100.0, resets=False, method="simulate", mc_samples=n, seed=1
    )
    # (The failures before one that lasts have a variance of 2.)
    error = math.sqrt((2.0 + 2.0 + 0.25) / n)
    assert abs(got.expected_failures[0] - 2.5) < 5.0 * error


def test_some_that_last_the_same_time_and_some_that_do_not():
    """A part that fails at 100, or by chance before it: its first two windows
    end at 100 and at 200, a whole life on, and all that got to 100 fail
    there, in the second."""
    chance = surv.Exponential.from_params([0.001])
    life = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {"a": surv.ExactEventTime.from_params([100.0]), "b": chance},
    )
    got = NonRepairable(life).counts_by_window([100.0, 200.0])
    # By chance at 0.001 an hour throughout; and at an age of 100, as a part
    # gets to with none in the 100 hours before: the first, or one put in
    # after a chance failure in the first window.
    some = 0.1 + np.array([0.0, 1.1 * math.exp(-0.1)])
    assert got.expected_failures == pytest.approx(some, rel=1e-5)
    first, second = (table(window)[:, 0] for window in got.windows)
    assert close(first, poisson.pmf(np.arange(first.size), 0.1))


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
        due = Due.of(
            _Plan(AGE, every, age, None), [0.0, start, start + length]
        )
        so_far = due.cut(age, 0, 1) if start else None
        for step in (2.0, 1.769, 0.995):
            h = cycles.step(step, (age, start, start + length))
            P = cycles.counts(due.cut(age, 1, 2), h, so_far)
            assert P.sum() == pytest.approx(1.0, abs=1e-12)
            assert P.min() >= 0.0


def test_a_window_nearly_as_long_as_the_time_before_it():
    # (Their totals are followed on grids of nearly the same length.)
    cycles = Cycles(surv.Exponential.from_params([0.002]), math.inf)
    cycles.span = 1094.636
    before, after = 535.268, 1094.636
    P = cycles.counts(
        Cut(585.783, before, after), 3.2324, Cut(585.783, 0.0, before)
    )
    right = poisson.pmf(np.arange(len(P)), 0.002 * (1094.636 - 535.268))
    assert P[:, 0] == pytest.approx(right, abs=1e-5)
    assert P.sum() == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("stages", [0.12, 0.3, 0.5])
def test_a_window_from_between_two_replacements_to_the_second(stages):
    """New parts replaced 100 hours old, from 150 hours to 200. One planned
    replacement and no failure in them is of a part put in at a failure since
    50 hours, a hundred before the replacement. (One that fails a moment after
    it is put in, as many do, has the next's a moment after the window.) Once
    36% off, 3.1% and 0.17%."""
    scale = 1000.0 / stages
    part = NonRepairable(surv.Gamma.from_params([stages, 1.0 / scale]))

    def alike(put_in):
        failures = gamma.pdf(put_in, stages * np.arange(1, 400), scale=scale)
        lasts = gamma.sf([100.0, 100.0 - put_in], stages, scale=scale)
        return failures.sum() * lasts.prod()

    closing = 100.0 - 10.0 ** -np.arange(-1.0, 8.0)
    right, _ = quad(alike, 50.0, 100.0, points=closing, limit=500)
    window = part.counts_by_window([150.0, 200.0], 100.0, resets=True)
    assert table(window.windows[1])[0, 1] == pytest.approx(right, rel=1e-4)


@pytest.mark.parametrize("policy", [{}, {"every": 500.0, "resets": True}])
@pytest.mark.parametrize("stages", [0.12, 0.3])
def test_a_window_to_two_guaranteed_lives(stages, policy):
    """Lives of 100 hours and then a gamma's. No second failure is before 200
    hours, so that from 150 to 200 there is one if the first is then. Once 15%
    off, and 0.03%."""
    scale = 1000.0 / stages
    life = surv.Gamma.from_params([stages, 1.0 / scale], gamma=100.0)
    windows = NonRepairable(life).counts_by_window([150.0, 200.0], **policy)
    one = np.diff(gamma.cdf([50.0, 100.0], stages, scale=scale))
    given = windows.windows[1].failure_probabilities
    assert given == pytest.approx(np.append(1.0 - one, one), rel=1e-9)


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
