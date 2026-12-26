"""A hidden failure tested at given times over a window:
``failure_finding_window`` (UC-53 of ``repyability/maintenance/README.md``).

Checked against an exponential device's closed forms (a two-state chain
where demands reveal), ``failure_finding``'s long run, and a simulation
of the plan written out plainly here.
"""

import json
import math

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad
from scipy.linalg import expm

from repyability import (
    FailureFindingWindow,
    NonRepairable,
    failure_finding,
    failure_finding_window,
)
from repyability.maintenance import _finding_window
from repyability.maintenance._decisions import _survival_at
from repyability.maintenance._finding_window import _hidden


def exponential(rate):
    return NonRepairable(surv.Exponential.from_params([rate]))


def closed_form(rate, tests, window, reveal=0.0, discount=0.0):
    """An exponential device tested at ``tests``: what each test finds,
    the failed time, and the failed time discounted. From a test (or the
    start) the chance of being failed after ``s`` is ``rate / k (1 -
    exp(-k s))``, ``k = rate + reveal``."""
    k = rate + reveal
    edges = [0.0, *[t for t in tests if 0.0 < t < window], window]
    found, failed, discounted = [], 0.0, 0.0
    for start, end in zip(edges[:-1], edges[1:]):
        length = end - start
        found.append(rate / k * -math.expm1(-k * length))
        failed += rate / k * (length + math.expm1(-k * length) / k)
        if discount > 0.0:
            discounted += (
                rate
                / k
                * math.exp(-discount * start)
                * (
                    -math.expm1(-discount * length) / discount
                    + math.expm1(-(discount + k) * length) / (discount + k)
                )
            )
    if discount == 0.0:
        discounted = failed
    if not (tests and tests[-1] == window):
        found = found[:-1]
    return np.array(found), failed, discounted


def test_uc53_trip_tested_at_uneven_times():
    """The worked example: 0.1 a year, tests at 6 and 12 months and 2
    years, over 3 years; a demand every 2 years."""
    trip = exponential(0.1)
    prices = dict(
        demand_rate=0.5,
        test_cost=200.0,
        repair_cost=1500.0,
        consequence_cost=50_000.0,
    )
    tested = failure_finding_window(trip, [0.5, 1.0, 2.0], 3.0, **prices)
    assert isinstance(tested, FailureFindingWindow)
    np.testing.assert_allclose(
        tested.found_at_tests, [0.04320, 0.04320, 0.07520], atol=5e-6
    )
    assert tested.failures_found == pytest.approx(0.16159, abs=5e-6)
    assert tested.failed_time == pytest.approx(0.10535, abs=5e-6)
    assert tested.mean_unavailability == pytest.approx(0.03512, abs=5e-6)
    assert tested.demands_on_failed == pytest.approx(0.05267, abs=5e-6)
    assert tested.tests_cost == 600.0
    assert tested.repairs_cost == pytest.approx(321.40, abs=0.01)
    assert tested.consequence_cost == pytest.approx(2633.75, abs=0.01)
    assert tested.cost == pytest.approx(3555.15, abs=0.01)
    assert tested.present_value == tested.cost
    never = failure_finding_window(
        trip, [], 3.0, **{**prices, "test_cost": 0.0}
    )
    assert never.failed_time == pytest.approx(0.26814, abs=5e-6)
    assert never.cost == pytest.approx(6904.57, abs=0.01)
    assert never.failures_found == 0.0 and never.tests_cost == 0.0
    json.dumps(tested.to_dict())
    assert "FailureFindingWindow(3 tests over 3" in repr(tested)


@pytest.mark.parametrize("reveal", [True, False])
@pytest.mark.parametrize("discount", [0.0, 0.08])
def test_exponential_closed_form(reveal, discount):
    rate, demand = 0.3, 0.7
    tests, window = [0.4, 1.0, 1.1, 2.5], 4.0
    # (A test as the window ends is the next window's.)
    given = [*tests, window]
    found = failure_finding_window(
        exponential(rate),
        given,
        window,
        demand_rate=demand,
        test_cost=10.0,
        repair_cost=40.0,
        consequence_cost=900.0,
        discount_rate=discount,
        demands_reveal=reveal,
    )
    q, failed, discounted = closed_form(
        rate, tests, window, demand if reveal else 0.0, discount
    )
    np.testing.assert_allclose(found.found_at_tests, q, rtol=1e-9)
    assert found.failed_time == pytest.approx(failed, rel=1e-9)
    assert found.demands_on_failed == pytest.approx(demand * failed, rel=1e-9)
    each = 900.0 + (40.0 if reveal else 0.0)
    cost = 10.0 * 4 + 40.0 * q.sum() + each * demand * failed
    factors = np.exp(-discount * np.array(tests))
    present = (
        10.0 * factors.sum() + 40.0 * factors @ q + each * demand * discounted
    )
    assert abs(found.cost - cost) <= found.precision
    assert abs(found.present_value - present) <= found.precision
    assert found.precision <= 2e-6 * cost
    assert found.present_value == pytest.approx(present, rel=1e-9)
    if discount == 0.0:
        assert found.present_value == found.cost
    # The curve: just before a test at its time, 0 just after.
    at = np.array([0.0, 0.2, 0.4, 0.7, 4.0])
    k = rate + (demand if reveal else 0.0)
    since = np.array([0.0, 0.2, 0.4, 0.3, 1.5])
    curve = failure_finding_window(
        exponential(rate),
        given,
        window,
        demand_rate=demand,
        times=at,
        demands_reveal=reveal,
    )
    np.testing.assert_allclose(
        curve.unavailability, rate / k * -np.expm1(-k * since), atol=2e-4
    )


@pytest.mark.parametrize("coverage", [1.0, 0.7])
@pytest.mark.parametrize("reveal", [0.0, 0.5])
def test_units_dead_on_arrival_by_their_chain(reveal, coverage):
    """Two in ten of the devices put in are dead on arrival, and lie failed
    until the next test or demand: an exponential device is then working,
    failed in a way the tests see, or failed in one they do not, and moves
    between the three at constant rates."""
    rate, dead, tests, window = 0.1, 0.2, [0.5, 1.0, 2.0, 7.0], 9.0
    new = np.array([1.0 - dead, dead * coverage, dead * (1.0 - coverage), 0.0])
    # The last column adds up the time failed.
    moves = np.zeros((4, 4))
    moves[0] = rate * np.array([-1.0, coverage, 1.0 - coverage, 0.0])
    for failed in (1, 2):
        moves[failed] = reveal * new
        moves[failed, failed] -= reveal
        moves[failed, 3] = 1.0
    state, now, found = np.array([1.0, 0.0, 0.0, 0.0]), 0.0, []
    for time in tests:
        state = state @ expm((time - now) * moves)
        found.append(state[1])
        state = state + state[1] * (new - [0.0, 1.0, 0.0, 0.0])
        now = time
    state = state @ expm((window - now) * moves)
    solved = _hidden(
        surv.Exponential.from_params([rate], f0=dead),
        0.0,
        np.array(tests),
        window,
        reveal,
        coverage=coverage,
    )
    np.testing.assert_allclose(solved.found, found, rtol=1e-9)
    assert solved.failed_time(np.array([window]))[0] == pytest.approx(
        state[3], rel=1e-9
    )


def test_even_tests_reproduce_the_long_run():
    """Even tests with no discount, only tests finding a failure: a
    constant rate has ``failure_finding``'s numbers on any whole number
    of intervals, and a Weibull life tends to them over a long window."""
    prices = dict(
        test_cost=5.0,
        repair_cost=30.0,
        demand_rate=0.2,
        consequence_cost=700.0,
    )
    valve = exponential(0.05)
    long_run = failure_finding(valve, 2.0, **prices)
    # (To just after the last test: one on the end is the next window's.)
    window = failure_finding_window(
        valve,
        np.arange(1, 26) * 2.0,
        50.0 * (1.0 + 1e-11),
        demands_reveal=False,
        **prices,
    )
    assert window.mean_unavailability == pytest.approx(
        long_run.mean_unavailability, rel=1e-9
    )
    assert window.cost / 50.0 == pytest.approx(long_run.cost_rate, rel=1e-9)
    assert window.failures_found / 50.0 == pytest.approx(
        long_run.failures_found_rate, rel=1e-9
    )
    # A Weibull life (mean 8.86) from new, over 400 mean lives: the start
    # is worth about a cycle in 400, so within 1% of the long run.
    wearing = NonRepairable(surv.Weibull.from_params([10.0, 2.0]))
    long_run = failure_finding(wearing, 2.5, **prices)
    span = 3500.0
    window = failure_finding_window(
        wearing,
        np.arange(1, 1401) * 2.5,
        span,
        demands_reveal=False,
        **prices,
    )
    assert window.mean_unavailability == pytest.approx(
        long_run.mean_unavailability, rel=0.01
    )
    assert window.cost / span == pytest.approx(long_run.cost_rate, rel=0.01)
    assert window.failures_found / span == pytest.approx(
        long_run.failures_found_rate, rel=0.01
    )


@pytest.mark.parametrize("hours", [1.0, 24.0, 168.0, 8766.0])
@pytest.mark.parametrize("summed", [False, True])
@pytest.mark.parametrize(
    "life",
    [
        lambda hours: surv.Exponential.from_params([hours / 20_000]),
        lambda hours: surv.Weibull.from_params([20_000 / hours, 2.0]),
        lambda hours: surv.Weibull.from_params(
            [20_000 / hours, 1.5], gamma=700.0 / hours
        ),
        lambda hours: surv.LogNormal.from_params(
            [math.log(9_000 / hours), 1.0]
        ),
    ],
)
def test_a_test_as_the_window_ends_is_outside_it(life, summed, hours):
    """Tested every month over seven: six tests in the window, whatever the
    unit of time and however the dates are added up. (In hours, days, weeks
    and years seven were paid for, and a sum that rounded past the end was
    refused.)"""
    month = 730.5 / hours
    tests = np.arange(1, 8) * month
    if summed:
        tests = np.cumsum(np.full(7, month))
    device = NonRepairable(life(hours))
    found = failure_finding_window(
        device, tests, 7 * month, test_cost=10.0, times=tests
    )
    assert found.test_times.size == found.found_at_tests.size == 6
    assert found.tests_cost == 60.0
    left_out = failure_finding_window(
        device, tests[:6], 7 * month, test_cost=10.0
    )
    for name in ("failures_found", "failed_time"):
        assert getattr(found, name) == pytest.approx(
            getattr(left_out, name), rel=1e-9
        )


def _simulated(tests, window, age, demand, reveal, discount, rng, runs):
    """The plan itself, one device at a time: a Weibull(10, 2.2) life from
    ``age``; a failure stays until the next test or, where demands
    reveal, the next demand (an exponential wait: demands are a Poisson
    process), and is then repaired as new. Each run's tests that found a
    failure, demands that met the device failed, and both discounted."""
    scale, shape = 10.0, 2.2
    found = np.zeros(runs)
    met = np.zeros(runs)
    found_pv = np.zeros(runs)
    met_pv = np.zeros(runs)
    tests = np.asarray(tests, float)
    for run in range(runs):
        t, unit_age = 0.0, age
        while True:
            hazard = (unit_age / scale) ** shape + rng.exponential()
            fails = t + scale * hazard ** (1.0 / shape) - unit_age
            if fails >= window:
                break
            later = tests[tests >= fails]
            test = later[0] if later.size else math.inf
            if reveal:
                shown = fails + rng.exponential(1.0 / demand)
                if min(shown, test) > window:
                    break
                if shown < test:
                    met[run] += 1
                    met_pv[run] += math.exp(-discount * shown)
                    t = shown
                else:
                    found[run] += 1
                    found_pv[run] += math.exp(-discount * test)
                    t = test
            else:
                end = min(test, window)
                # Undiscounted only: the demands in the failed time.
                met[run] += rng.poisson(demand * (end - fails))
                if test > window:
                    break
                found[run] += 1
                found_pv[run] += math.exp(-discount * test)
                t = test
            unit_age = 0.0
    return found, met, found_pv, met_pv


@pytest.mark.parametrize("tests", [(3.0, 5.0, 6.0, 9.0, 11.0), ()])
@pytest.mark.parametrize("reveal", [True, False])
def test_weibull_against_a_simulation(tests, reveal):
    """A wearing device, 4 old, tested at uneven times (and never):
    within four standard errors of a seeded simulation of the plan."""
    device = NonRepairable(surv.Weibull.from_params([10.0, 2.2]))
    window, age, demand = 12.0, 4.0, 0.6
    discount = 0.05 if reveal else 0.0
    worked = failure_finding_window(
        device,
        tests,
        window,
        age=age,
        test_cost=0.0,
        repair_cost=1.0,
        demand_rate=demand,
        consequence_cost=1.0,
        discount_rate=discount,
        demands_reveal=reveal,
    )
    rng = np.random.default_rng(20261120)
    runs = 40_000
    found, met, found_pv, met_pv = _simulated(
        tests, window, age, demand, reveal, discount, rng, runs
    )
    repairs = found_pv + (met_pv if reveal else 0.0)
    for value, draws in (
        (worked.failures_found, found),
        (worked.demands_on_failed, met),
    ) + (
        ((worked.present_value, repairs + met_pv),)
        if reveal
        else ((worked.cost, found + met),)
    ):
        se = draws.std(ddof=1) / math.sqrt(runs)
        assert abs(draws.mean() - value) < 4.0 * se + worked.precision


def test_never_tested_without_reveal_is_the_life_itself():
    device = NonRepairable(surv.Weibull.from_params([10.0, 0.8]))
    at = np.linspace(0.0, 15.0, 7)
    found = failure_finding_window(
        device, [], 15.0, age=2.0, demands_reveal=False, times=at
    )
    life = device.reliability
    np.testing.assert_allclose(
        found.unavailability,
        1.0 - life.sf(2.0 + at) / life.sf(2.0),
        atol=1e-12,
    )
    assert found.demands_on_failed is None and found.cost == 0.0


@pytest.mark.parametrize("reveal", [0.7, 0.0])
def test_between_the_grid_s_points(reveal):
    """The chance of being failed and the time failed at any time,
    against the exponential device's closed form: Richardson's step is
    taken where both grids have values, and a parabola through the
    chances there read between them (#680: taken on the two grids' lines,
    it was up to 1.2e-7 and 7e-11 out here)."""
    rate, tests, window = 0.3, [0.4, 1.0, 1.1, 2.5], 4.0
    at = np.sort(np.random.default_rng(680).uniform(0.0, window, 200))
    solved = _hidden(
        surv.Exponential.from_params([rate]),
        0.0,
        np.array(tests),
        window,
        reveal,
    )
    k = rate + reveal
    since = at - np.array(
        [max([0.0, *(t for t in tests if t < x)]) for x in at]
    )
    np.testing.assert_allclose(
        solved.unavailability(at),
        rate / k * -np.expm1(-k * since),
        rtol=0.0,
        atol=1e-10,
    )
    failed = [
        closed_form(rate, [t for t in tests if t < x], x, reveal)[1]
        for x in at
    ]
    np.testing.assert_allclose(
        solved.failed_time(at), failed, rtol=0.0, atol=1e-12
    )


@pytest.mark.parametrize(
    "shape, within", [(0.8, 5e-9), (2.2, 2e-8), (4.0, 5e-7)]
)
def test_a_device_never_tested_reads_as_its_life_at_any_time(shape, within):
    # Further out where the time failed settles on fewer steps (256 for a
    # shape of 4, 1,024 for 0.8); read on the grids' lines (#680) these
    # were 5.6e-7, 2.3e-6 and 2e-5 out.
    device = NonRepairable(surv.Weibull.from_params([10.0, shape]))
    at = np.sort(np.random.default_rng(680).uniform(0.0, 15.0, 200))
    found = failure_finding_window(
        device, [], 15.0, age=2.0, demands_reveal=False, times=at
    )
    life = device.reliability
    np.testing.assert_allclose(
        found.unavailability,
        1.0 - life.sf(2.0 + at) / life.sf(2.0),
        rtol=0.0,
        atol=within,
    )


#: Lives that start to fail steeply, slowly or not until some time.
STARTS = {
    "steep": surv.Gamma.from_params([0.13, 0.0002]),
    "slow": surv.Weibull.from_params([1000.0, 3.0]),
    "bell": surv.LogNormal.from_params([6.5, 0.4]),
    "offset": surv.Exponential.from_params([0.001], gamma=500.0),
    "offset, slow": surv.Weibull.from_params([1000.0, 1.5], gamma=500.0),
    "offset, steep": surv.Weibull.from_params([1000.0, 0.5], gamma=500.0),
    "offset, some dead": surv.Weibull.from_params(
        [1000.0, 1.5], gamma=500.0, f0=0.05
    ),
}


@pytest.mark.parametrize("start", STARTS)
@pytest.mark.parametrize("age", [0.0, 130.0, 700.0])
def test_until_a_test_a_device_has_failed_as_its_life_says(start, age):
    """However few hours after it can first fail, and however coarse the
    grid: 5% off the exponential one here at 501.5 hours, when it was read
    between the points of a fine one."""
    life = STARTS[start]
    since = np.array([1e-3, 0.1, 1.5, 40.0])
    at = np.unique(np.append(since, max(500.0 - age, 0.0) + since))
    found = failure_finding_window(
        NonRepairable(life),
        [900.0, 1800.0, 2700.0],
        3600.0,
        age=age,
        times=at,
        tolerance=0.1,
    )
    before, reach = life.ff(age), life.sf(age)
    # (To the rounding of the two chances that it is the difference of.)
    np.testing.assert_allclose(
        found.unavailability,
        (life.ff(age + at) - before) / reach,
        rtol=1e-12,
        atol=5e-15 * before / reach,
    )


@pytest.mark.parametrize("start", STARTS)
def test_just_after_a_test_or_an_offset_s_end(start):
    """Only tests find a failure, so that a device is failed when the one in
    at the test before has failed since: written out for two tests."""
    life, first, second = STARTS[start], 900.0, 1650.0

    def old(t):
        """By ``t``, of the device in at the start, which works then."""
        return (life.ff(t) - life.ff(0.0)) / life.sf(0.0)

    def failed(t):
        """Of that one and of a new one put in at the first test."""
        return old(t) - old(first) + old(first) * life.ff(t - first)

    # (Units put in at the first test can fail from 1400 hours on.)
    since = np.array([1e-3, 0.1, 1.5, 40.0])
    at = np.concatenate([first + since, 1400.0 + since, second + since])
    found = failure_finding_window(
        NonRepairable(life), [first, second], 3000.0, times=at, tolerance=0.1
    )
    np.testing.assert_allclose(
        found.found_at_tests, [old(first), failed(second)], rtol=1e-12
    )
    right = [failed(t) for t in at[:-4]]
    right += [
        old(t)
        - old(second)
        + old(first) * (life.ff(t - first) - life.ff(second - first))
        + failed(second) * life.ff(t - second)
        for t in at[-4:]
    ]
    # (To the rounding of the chances that these are the differences of.)
    np.testing.assert_allclose(
        found.unavailability, right, rtol=1e-12, atol=1e-15
    )


@pytest.mark.parametrize("shape", [0.5, 1.0, 1.5, 3.0])
def test_just_after_an_offset_s_end_where_demands_show_failures(shape):
    """A device failed is one that has failed since, and that no demand has
    met yet; no new one can fail before twice the offset."""
    offset, scale, demands, test = 500.0, 1000.0, 0.004, 800.0

    def failed(t):
        """The integral of the life's density up to ``t``, each failure left
        until then with a chance: over the share of the hazard, which takes
        the steep start out."""
        since = offset if t <= test else test
        low = ((since - offset) / scale) ** shape
        high = ((t - offset) / scale) ** shape

        def left(hazard):
            waits = t - offset - scale * hazard ** (1.0 / shape)
            return math.exp(-hazard - demands * waits)

        return quad(left, low, high, epsabs=0.0, epsrel=1e-11, limit=200)[0]

    since = np.array([1e-3, 0.1, 1.5, 40.0])
    at = np.append(offset + since, test + since)
    found = failure_finding_window(
        NonRepairable(surv.Weibull.from_params([scale, shape], gamma=offset)),
        [test],
        980.0,
        demand_rate=demands,
        times=at,
    )
    np.testing.assert_allclose(
        found.unavailability, [failed(t) for t in at], rtol=1e-7, atol=1e-15
    )


@pytest.mark.parametrize(
    "life, tests",
    [
        # Failed all but surely by each test, and new after it.
        (surv.Weibull.from_params([1.263, 4.0]), [126.19, 137.4]),
        (surv.Weibull.from_params([5.484, 8.0]), [24.01, 124.68]),
        # A device that cannot fail before its offset.
        (surv.Exponential.from_params([0.1], gamma=20.0), [30.0, 90.0]),
        (surv.Weibull.from_params([10.0, 8.0], gamma=20.0), [30.0, 90.0]),
    ],
)
def test_the_time_failed_and_the_time_working_never_fall(life, tests):
    # The first case's time failed fell by 1.1e-6 between two times just
    # after the second test.
    solved = _hidden(life, 0.0, np.array(tests), 150.0, 0.0)
    at = np.linspace(0.0, 150.0, 20_001)
    down = solved.unavailability(at)
    assert np.all((0.0 <= down) & (down <= 1.0))
    failed = solved.failed_time(at)
    assert np.diff(failed).min() >= -1e-13
    assert np.diff(at - failed).min() >= -1e-13


class Rising:
    """A life that ends at the rate ``early`` until 5, and at 0.1 after."""

    def __init__(self, early):
        self.early = early

    def ff(self, t):
        after = np.maximum(t - 5.0, 0.0)
        return -np.expm1(-self.early * (t - after) - 0.1 * after)

    def sf(self, t):
        return 1.0 - self.ff(t)

    def failed_time(self, t):
        """How long one put in new has been failed by ``t``: the integral
        of ``ff``."""
        after = np.maximum(t - 5.0, 0.0)
        before = np.maximum(t, 0.0) - after
        total = before + after
        if self.early > 0.0:
            total += np.expm1(-self.early * before) / self.early
        else:
            total -= before
        reached = np.exp(-self.early * before)
        return total + reached * np.expm1(-0.1 * after) / 0.1


@pytest.mark.parametrize("early", [0.0, 0.01])
def test_the_error_of_a_period_covers_what_the_total_s_does_not(early):
    """A device whose failure rate rises at 5, which no point of the grid
    lies on: the time failed is further out inside the window than the
    two grids are at its end. Where none fails before 5, the grid has a
    point there, and the time failed is right at any time."""
    life, tests, window = Rising(early), [4.0, 9.0, 13.0], 15.0
    solved = _hidden(life, 0.0, np.array(tests), window, 0.0)

    # Put in new at 0, and at each test with the chance it was found
    # failed: exact, as a failure stays until the next test.
    starts, chances = [0.0], [1.0]
    for test in tests:
        failed = sum(c * life.ff(test - s) for s, c in zip(starts, chances))
        chances.append(1.0 - sum(chances) + failed)
        starts.append(test)
    at = np.linspace(0.0, window, 3001)
    working = sum(
        c * (np.maximum(at - s, 0.0) - life.failed_time(at - s))
        for s, c in zip(starts, chances)
    )
    off = np.ptp(solved.failed_time(at) - (at - working))
    if early == 0.0:
        assert off <= 1e-12
    else:
        assert solved.time_error < off <= solved.period_error


def test_a_test_at_the_start_finds_nothing():
    """The device is working at the start, so a test then only costs."""
    device = NonRepairable(surv.Weibull.from_params([10.0, 1.5]))
    prices = dict(test_cost=7.0, demand_rate=0.3, consequence_cost=50.0)
    with_first = failure_finding_window(device, [0.0, 4.0], 9.0, **prices)
    without = failure_finding_window(device, [4.0], 9.0, **prices)
    assert with_first.found_at_tests[0] == 0.0
    assert with_first.found_at_tests[1] == without.found_at_tests[0]
    assert with_first.cost == pytest.approx(without.cost + 7.0, rel=1e-12)


def test_the_unit_of_time_does_not_matter():
    """Times a thousand, rates a thousandth: the same chances and costs."""
    prices = dict(test_cost=3.0, repair_cost=20.0, consequence_cost=400.0)
    tests = np.array([2.0, 5.0, 6.0])
    one = failure_finding_window(
        NonRepairable(surv.Weibull.from_params([10.0, 1.7])),
        tests,
        9.0,
        age=1.0,
        demand_rate=0.4,
        discount_rate=0.06,
        **prices,
    )
    other = failure_finding_window(
        NonRepairable(surv.Weibull.from_params([10.0e3, 1.7])),
        tests * 1e3,
        9.0e3,
        age=1.0e3,
        demand_rate=0.4e-3,
        discount_rate=0.06e-3,
        **prices,
    )
    np.testing.assert_allclose(
        other.found_at_tests, one.found_at_tests, rtol=1e-9
    )
    assert other.present_value == pytest.approx(one.present_value, rel=1e-9)
    assert other.mean_unavailability == pytest.approx(
        one.mean_unavailability, rel=1e-9
    )


def test_refusals():
    valve = exponential(0.1)
    with pytest.raises(ValueError, match="increasing"):
        failure_finding_window(valve, [2.0, 1.0], 3.0)
    with pytest.raises(ValueError, match="leave out the tests after it"):
        failure_finding_window(valve, [1.0, 4.0], 3.0)
    with pytest.raises(ValueError, match="window must be a finite number"):
        failure_finding_window(valve, [1.0], 0.0)
    with pytest.raises(ValueError, match="needs the demand_rate"):
        failure_finding_window(valve, [1.0], 3.0, consequence_cost=5.0)
    with pytest.raises(ValueError, match="demands_reveal"):
        failure_finding_window(valve, [1.0], 3.0, demands_reveal="yes")
    with pytest.raises(ValueError, match="tolerance"):
        failure_finding_window(valve, [1.0], 3.0, tolerance=0.0)
    with pytest.raises(ValueError, match="times must be from 0"):
        failure_finding_window(valve, [1.0], 3.0, times=[4.0])
    with pytest.raises(NotImplementedError, match="use failure_finding"):
        failure_finding_window(valve, np.arange(1, 2002) * 1e-3, 3.0)
    bounded = NonRepairable(surv.Uniform.from_params([0.0, 5.0]))
    with pytest.raises(ValueError, match="age of a working device"):
        failure_finding_window(bounded, [1.0], 3.0, age=6.0)


@pytest.mark.parametrize("lasts", [1.0, 0.7])
def test_what_was_put_in_many_lives_ago_is_counted_together(
    lasts, monkeypatch
):
    # Over a hundred lives, a device put in long ago has failed, or never
    # will: how it lasts is asked only for ages at which that is not so.
    life = surv.Weibull.from_params([1.0, 2.0], lfp_p=lasts)
    tests = np.arange(3.0, 100.0, 3.0)
    asked = []
    monkeypatch.setattr(
        _finding_window,
        "_survival_at",
        lambda model, t: asked.append(np.size(t)) or _survival_at(model, t),
    )

    def hidden():
        asked.clear()
        found = _hidden(life, 0.0, tests, 100.0, 0.5, tolerance=1e-4)
        return found.found, found.failed_time(tests), sum(asked)

    *together, few = hidden()
    monkeypatch.setattr(_finding_window, "_NOTHING", -1.0)
    *each, every = hidden()
    assert few < every / 4
    for one, other in zip(together, each):
        np.testing.assert_allclose(one, other, rtol=1e-13, atol=1e-14)
