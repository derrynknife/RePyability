"""A hidden failure's test that misses some failures, and that takes the
device off line: over a window in model time (``failure_finding_window``,
UC-125 of ``repyability/maintenance/README.md``) and in the long run, with
demands that show a failure (``failure_finding`` and
``optimal_failure_finding_interval``, UC-126).

Checked against the device followed from state to state, with a life of
several exponential stages (so that it wears out): ``accuracy.chain``,
which has nothing of the package's in it.
"""

import math

import numpy as np
import pytest
import surpyval as surv

from repyability import (
    NonRepairable,
    failure_finding,
    failure_finding_window,
    optimal_failure_finding_interval,
)
from repyability.maintenance import _finding_cycle
from repyability.schedule import (
    Finds,
    Recurrence,
    Task,
    UsageForecast,
    task_value,
)
from repyability.tests.accuracy.chain import Chain

PRICES = dict(test_cost=200.0, repair_cost=1500.0, consequence_cost=50_000.0)


def states_of(stages, rate, demand, coverage, aged=0.0, dead=0.0):
    """A device whose life is ``stages`` exponential stages at ``rate``,
    ``aged`` and working at 0: up (in a stage), failed where a test sees
    it, or failed where none does. A demand shows either kind; a test
    starts and is over at set times, and nothing moves while it is on. One
    put in is ``dead`` on arrival with that chance, and lies failed until
    the next test or demand."""
    put_in = [
        (1 - dead, ("up", 0)),
        (dead * coverage, ("seen", 0)),
        (dead * (1 - coverage), ("unseen", 0)),
    ]

    def moves(state):
        kind, stage = state
        if kind == "up" and stage + 1 < stages:
            return [(rate, ("up", stage + 1), {})]
        if kind == "up":
            return [
                (rate * coverage, ("seen", 0), {}),
                (rate * (1 - coverage), ("unseen", 0), {}),
            ]
        if kind in ("seen", "unseen"):
            return [(demand * p, new, {"shown": 1.0}) for p, new in put_in]
        return []

    def gains(state):
        return {
            "up": {},
            "seen": {"failed": 1.0},
            "unseen": {"failed": 1.0},
        }.get(state[0], {"testing": 1.0})

    def start(state):
        if state[0] == "test":
            return [(1.0, state, {})]
        found = {"found": 1.0} if state[0] == "seen" else {}
        return [(1.0, ("test", state), found)]

    def over(state):
        if state[0] != "test":
            return [(1.0, state, {})]
        if state[1][0] == "seen":
            return [(p, new, {}) for p, new in put_in]
        return [(1.0, state[1], {})]

    # So many stages done by its age, given that it still works.
    done = np.array([(rate * aged) ** j / math.factorial(j) for j in range(9)])
    share = done[:stages] / done[:stages].sum()
    return Chain(
        {("up", j): p for j, p in enumerate(share) if p > 0.0},
        moves,
        gains,
        {"start": start, "over": over},
    )


def device(stages, rate, dead=0.0):
    given = {"f0": dead} if dead else {}
    life = surv.Gamma.from_params([float(stages), rate], **given)
    return NonRepairable(life)


def test_uc125_the_trip_s_real_test():
    """UC-53's trip, its tests seeing 9 failures in 10 and taking it off
    line for a day: worked by hand in the README, stretch by stretch."""
    trip = NonRepairable(surv.Exponential.from_params([0.1]))
    tested = failure_finding_window(
        trip,
        [0.5, 1.0, 2.0],
        3.0,
        demand_rate=0.5,
        coverage=0.9,
        test_duration=1 / 365.25,
        **PRICES,
    )
    np.testing.assert_allclose(
        tested.found_at_tests, [0.038877, 0.038547, 0.067146], atol=5e-7
    )
    assert tested.failed_time == pytest.approx(0.121507, abs=5e-7)
    assert tested.test_unavailability == pytest.approx(1 / 365.25, rel=1e-12)
    assert tested.mean_unavailability == pytest.approx(0.043240, abs=5e-7)
    assert tested.demands_on_failed == pytest.approx(0.064860, abs=5e-7)
    assert tested.cost == pytest.approx(4151.00, abs=0.01)
    assert (tested.coverage, tested.test_duration) == (0.9, 1 / 365.25)


@pytest.mark.parametrize("stages", [1, 3])
@pytest.mark.parametrize(
    "coverage, duration, dead",
    [
        (0.6, 0, 0.0),
        (1.0, 4, 0.0),
        (0.6, 4, 0.0),
        (1.0, 0, 0.3),
        (0.6, 4, 0.3),
    ],
)
@pytest.mark.parametrize("reveal", [True, False])
def test_against_the_device_followed_state_by_state(
    stages, coverage, duration, dead, reveal
):
    # In steps of a week over 4 years; tests at uneven times, one at the
    # start and one that runs past the window's end.
    step, end, tests = 1 / 52, 208, [0, 26, 30, 78, 206]
    rate, demand, aged = stages * 0.3, 0.8, 1.5
    shows = demand if reveal else 0.0
    chain = states_of(stages, rate, shows, coverage, aged, dead)
    schedule = [
        event
        for t in tests
        for event in ((t, "start"), (t + duration, "over"))
    ]
    at = [12, 26, 29, 32, 60, 78, 79, 150, 206, 207]
    told = chain.follow([end], step, schedule)
    found = failure_finding_window(
        device(stages, rate, dead),
        np.array(tests) * step,
        end * step,
        age=aged,
        demand_rate=demand,
        demands_reveal=reveal,
        coverage=coverage,
        test_duration=duration * step,
        times=np.array(at) * step,
        **PRICES,
    )
    finds, failed, testing, shown = (
        told.count(name)[-1]
        for name in ("found", "failed", "testing", "shown")
    )
    assert found.failures_found == pytest.approx(finds, rel=1e-6)
    assert found.failed_time == pytest.approx(failed, rel=1e-6)
    assert found.test_unavailability * end * step == pytest.approx(testing)
    down = failed + testing
    assert found.mean_unavailability * end * step == pytest.approx(
        down, rel=1e-6
    )
    assert found.demands_on_failed == pytest.approx(demand * down, rel=1e-6)
    cost = 200.0 * 5 + 1500.0 * (finds + shown) + 50_000.0 * demand * down
    assert found.cost == pytest.approx(cost, rel=1e-6)
    # The chance it cannot act, just before what happens at the time.
    before = states_of(stages, rate, shows, coverage, aged, dead)
    for t, given in zip(at, found.unavailability):
        so_far = [event for event in schedule if event[0] < t]
        (cannot,) = before.follow([t], step, so_far).probability(
            lambda state: state[0] != "up"
        )
        assert given == pytest.approx(cannot, abs=2e-6), t


def test_a_test_s_money_is_discounted_as_it_falls():
    """One test, seeing half of an exponential device's failures, off
    line for a quarter of the window: its present value by hand."""
    rate, demand, r = 0.4, 0.7, 0.3
    k = rate + demand
    found = failure_finding_window(
        NonRepairable(surv.Exponential.from_params([rate])),
        [1.0],
        2.0,
        demand_rate=demand,
        coverage=0.5,
        test_duration=0.5,
        discount_rate=r,
        **PRICES,
    )

    def discounted(level, gap, start, length):
        """The integral of ``level + gap e^(-k x)`` from ``start`` on."""
        return math.exp(-r * start) * (
            level * -math.expm1(-r * length) / r
            + gap * -math.expm1(-(r + k) * length) / (r + k)
        )

    settled = rate / k
    before = settled * -math.expm1(-k)  # failed as the test starts
    left = 0.5 * before
    failed = discounted(settled, -settled, 0.0, 1.0)
    failed += discounted(settled, left - settled, 1.5, 0.5)
    tested = math.exp(-r) * -math.expm1(-r * 0.5) / r
    worth = math.exp(-r) * (200.0 + 1500.0 * 0.5 * before)
    worth += demand * (51_500.0 * failed + 50_000.0 * tested)
    assert found.present_value == pytest.approx(worth, rel=1e-8)


@pytest.mark.parametrize("coverage, days", [(0.8, 0.0), (0.8, 3.0), (1, 3.0)])
def test_the_same_numbers_as_on_dates(coverage, days):
    """A test every 60 days over two years, on dates and at times."""
    life = NonRepairable(surv.Weibull.from_params([700.0, 2.2]))
    prices = dict(demand_rate=1 / 300, consequence_cost=50_000.0)
    dated = task_value(
        Task(
            "test",
            every=Recurrence.every(60, "days", "2027-01-31"),
            cost=200.0,
        ),
        Finds(
            life,
            repair_cost=1500.0,
            coverage=coverage,
            duration=days,
            **prices,
        ),
        UsageForecast.calendar("2027-01-01", "2028-12-31"),
        unit="days",
        age=250.0,
    )
    found = failure_finding_window(
        life,
        dated.model_times,
        730.0,
        age=250.0,
        test_cost=200.0,
        repair_cost=1500.0,
        coverage=coverage,
        test_duration=days,
        **prices,
    )
    total = dated.total
    assert total["cost_with"] == pytest.approx(found.cost, rel=1e-12)
    assert total["found"] == pytest.approx(found.failures_found, rel=1e-12)
    assert total["unavailability_with"] == pytest.approx(
        found.mean_unavailability, rel=1e-12
    )
    # On dates, the demands that meet it failed leave out those that come
    # while it is tested.
    assert total["failures_with"] == pytest.approx(
        found.demands_on_failed - found.test_unavailability * 730.0 / 300,
        rel=1e-9,
    )


def test_even_tests_that_take_time_tend_to_the_long_run():
    """Only tests finding a failure, each two weeks long: an exponential
    device's numbers over whole intervals are ``failure_finding``'s."""
    valve = NonRepairable(surv.Exponential.from_params([0.05]))
    prices = dict(PRICES, demand_rate=0.2, test_duration=0.04)
    long_run = failure_finding(valve, 2.0, **prices)
    window = failure_finding_window(
        valve,
        np.arange(25) * 2.0,
        50.0,
        demands_reveal=False,
        **prices,
    )
    assert window.mean_unavailability == pytest.approx(
        long_run.mean_unavailability, rel=1e-9
    )
    assert window.test_unavailability == pytest.approx(
        long_run.test_unavailability, rel=1e-12
    )
    assert window.demands_on_failed == pytest.approx(
        50.0 * long_run.multiple_failure_rate, rel=1e-9
    )


def test_a_failure_no_test_sees_and_no_demand_shows_stays():
    """With ``demands_reveal=False`` the unseen kind is there for good: a
    device tested so often that the seen kind hardly counts is failed as
    the unseen kind's life has it."""
    rate, coverage = 0.2, 0.7
    found = failure_finding_window(
        NonRepairable(surv.Exponential.from_params([rate])),
        np.arange(1, 1000) * 0.01,
        10.0,
        coverage=coverage,
        demands_reveal=False,
        times=[10.0],
    )
    assert found.unavailability[0] == pytest.approx(
        -math.expm1(-rate * (1 - coverage) * 10.0), rel=1e-2
    )


@pytest.mark.parametrize(
    "given, match",
    [
        ({"coverage": 0.0}, "coverage must be the share"),
        ({"coverage": 1.1}, "coverage must be the share"),
        ({"coverage": "most"}, "coverage must be the share"),
        ({"test_duration": -1.0}, "test_duration must be a number"),
        ({"test_duration": 0.6}, "closer than a test's duration"),
    ],
)
def test_refusals(given, match):
    trip = NonRepairable(surv.Exponential.from_params([0.1]))
    with pytest.raises(ValueError, match=match):
        failure_finding_window(trip, [0.5, 1.0], 3.0, **given)


def exponential_in_the_long_run(rate, demand, service, coverage):
    """``(unavailability, failures found a unit of time)`` of an
    exponential device in service ``service`` between tests: the failed
    share is ``U0`` just after a test and settles towards ``rate / k`` at
    ``k = rate + demand``. The unseen failures at a test's end are those
    of the interval and of the ones before, each less those shown."""
    k = rate + demand
    left = (1 - coverage) / (1 - coverage * math.exp(-demand * service))
    settled, faded = rate / k, -math.expm1(-k * service)
    end = settled * faded / (1 - left * math.exp(-k * service))
    mean = settled + (left * end - settled) * faded / (k * service)
    return mean, end * (1 - left) / service


def test_uc126_the_trip_in_the_long_run():
    """UC-126's trip by hand: tested once a year for a day, 9 failures in
    10 seen, and a demand once in 5 years."""
    rate, demand, day = 0.05, 0.2, 1 / 365.25
    found = failure_finding(
        NonRepairable(surv.Exponential.from_params([rate])),
        1.0,
        demand_rate=demand,
        test_cost=400.0,
        repair_cost=2000.0,
        consequence_cost=250_000.0,
        test_duration=day,
        coverage=0.9,
        demands_reveal=True,
    )
    failed, by_test = exponential_in_the_long_run(rate, demand, 1 - day, 0.9)
    down = day + (1 - day) * failed
    shown = demand * (1 - day) * failed
    assert found.mean_unavailability == pytest.approx(down, rel=1e-12)
    assert found.failures_found_rate == pytest.approx(
        (1 - day) * by_test, rel=1e-12
    )
    assert found.failures_shown_rate == pytest.approx(shown, rel=1e-12)
    assert found.multiple_failure_rate == pytest.approx(demand * down)
    assert found.cost_rate == pytest.approx(
        400.0
        + 2000.0 * ((1 - day) * by_test + shown)
        + 250_000.0 * demand * down,
        rel=1e-12,
    )
    # Every failure is found or shown, after this long on average.
    failures = found.failures_found_rate + found.failures_shown_rate
    assert found.mean_unavailability == pytest.approx(
        failures * found.mean_time_to_find + found.test_unavailability,
        rel=1e-12,
    )
    assert (found.coverage, found.demands_reveal) == (0.9, True)


@pytest.mark.parametrize("stages", [1, 3, 6])
@pytest.mark.parametrize("service", [0.15, 1.1, 4.0])
@pytest.mark.parametrize(
    "coverage, demand, off_line, dead",
    [
        (1.0, 0.5, 0, 0.0),
        (0.7, 0.5, 0, 0.0),
        (0.4, 9.0, 2, 0.0),
        (0.9, 0.05, 2, 0.0),
        (1.0, 0.5, 0, 0.1),
        (0.4, 9.0, 2, 0.5),
    ],
)
def test_the_long_run_against_the_device_followed(
    stages, service, coverage, demand, off_line, dead
):
    """A mean life of 1, tested every so often for ever: the chain's own
    interval that repeats."""
    steps = 32
    step = service / steps
    chain = states_of(stages, float(stages), demand, coverage, dead=dead)
    told = chain.long_run(
        step,
        period=steps + off_line,
        schedule=[(steps, "start"), (steps + off_line, "over")],
    )
    tau = service + off_line * step
    found = failure_finding(
        device(stages, float(stages), dead),
        tau,
        demand_rate=demand,
        coverage=coverage,
        test_duration=off_line * step,
        demands_reveal=True,
    )
    assert found.mean_unavailability == pytest.approx(
        told["failed"] + told.get("testing", 0.0), rel=1e-6
    )
    assert found.failures_found_rate == pytest.approx(told["found"], rel=1e-6)
    assert found.failures_shown_rate == pytest.approx(told["shown"], rel=1e-6)


def test_the_last_lives_end_by_the_slope_of_their_density():
    """Where between two tests lives of a long tail end: the last 1 in 1,000
    are not summed over the tests, and 9e-6 of all end in the last interval
    that is. Against the sum taken to where no life is left."""
    service, steps = 0.125, 8
    past = np.arange(steps) / steps
    starts = np.arange(20_000)[:, None]
    alive = np.exp(-np.sqrt(service * (starts + past)))
    right = np.sum(alive[:, :1] - alive, axis=0)
    life = surv.Weibull.from_params([1.0, 0.5])
    found = _finding_cycle._ends_within(life, service, steps)
    np.testing.assert_allclose(found, right, rtol=0.0, atol=1e-8)


@pytest.mark.parametrize("dead", [{}, {"f0": 0.2}])
def test_a_weibull_device_s_long_run_is_what_its_window_tends_to(dead):
    """The dated model's numbers between the 40th and the 80th test."""
    life = NonRepairable(surv.Weibull.from_params([1.0, 2.5], **dead))
    how = dict(demand_rate=0.8, coverage=0.7, test_duration=0.01)
    prices = dict(test_cost=1.0, repair_cost=10.0, consequence_cost=100.0)
    long_run = failure_finding(life, 0.6, demands_reveal=True, **how, **prices)
    first, both = (
        failure_finding_window(
            life, np.arange(1, n) * 0.6, n * 0.6, **how, **prices
        )
        for n in (40, 80)
    )
    assert (both.failed_time - first.failed_time) / 24.0 == pytest.approx(
        long_run.mean_unavailability - long_run.test_unavailability, rel=1e-6
    )
    assert (both.cost - first.cost) / 24.0 == pytest.approx(
        long_run.cost_rate, rel=1e-6
    )


def test_never_tested_a_failure_waits_for_a_demand():
    """Tests that cost more than they save: a mean life of 10, then 1 /
    0.5 failed until the next demand."""
    found = optimal_failure_finding_interval(
        NonRepairable(surv.Weibull.from_params([10.0, 1.0])),
        test_cost=1e6,
        repair_cost=30.0,
        demand_rate=0.5,
        consequence_cost=100.0,
        demands_reveal=True,
    )
    assert found.interval == math.inf
    assert found.mean_unavailability == pytest.approx(2.0 / 12.0)
    assert found.mean_time_to_find == pytest.approx(2.0)
    assert found.failures_found_rate == 0.0
    assert found.failures_shown_rate == pytest.approx(1.0 / 12.0)
    assert found.cost_rate == pytest.approx((30.0 + 50.0 * 2.0) / 12.0)


@pytest.mark.parametrize("coverage", [0.6, 1.0])
def test_the_cheapest_interval_against_a_plain_search(coverage):
    rate, demand = 0.05, 0.2
    found = optimal_failure_finding_interval(
        NonRepairable(surv.Exponential.from_params([rate])),
        test_cost=400.0,
        demand_rate=demand,
        consequence_cost=250_000.0,
        coverage=coverage,
        demands_reveal=True,
    )

    def cost(tau):
        failed, _ = exponential_in_the_long_run(rate, demand, tau, coverage)
        return 400.0 / tau + 250_000.0 * demand * failed

    tried = np.exp(np.arange(math.log(0.05), math.log(50.0), 1e-3))
    costs = [cost(tau) for tau in tried]
    assert found.cost_rate == pytest.approx(min(costs), rel=1e-6)
    assert found.interval == pytest.approx(tried[np.argmin(costs)], rel=2e-3)


@pytest.mark.parametrize(
    "shape, dead", [(0.8, {}), (2.0, {}), (12.0, {}), (12.0, {"f0": 0.1})]
)
def test_the_longest_interval_within_a_target(shape, dead):
    """Every longer interval looked at is past the target, for a life with
    many dips too, and one with devices dead on arrival."""
    life = NonRepairable(surv.Weibull.from_params([1.0, shape], **dead))
    how = dict(demand_rate=0.3, coverage=0.8, demands_reveal=True)
    target = 0.45
    found = optimal_failure_finding_interval(
        life, target_unavailability=target, **how
    )
    assert found.mean_unavailability == pytest.approx(target, rel=1e-9)
    assert found.mean_unavailability <= target
    for longer in found.interval * np.exp(np.linspace(0.002, 2.5, 60)):
        beyond = failure_finding(life, longer, **how)
        assert beyond.mean_unavailability > target


def test_the_time_worked_between_tests_never_falls_as_they_move_apart():
    """What lets the search for the longest interval skip."""
    rng = np.random.default_rng(12)
    for _ in range(40):
        life = NonRepairable(
            surv.Weibull.from_params([1.0, rng.choice([0.7, 1.5, 6.0, 15.0])])
        )
        how = dict(
            demand_rate=10 ** rng.uniform(-2, 1),
            coverage=rng.uniform(0.1, 1.0),
            demands_reveal=True,
        )
        apart = np.sort(10 ** rng.uniform(-1, 1, 2))
        near, far = (
            tau * (1 - failure_finding(life, tau, **how).mean_unavailability)
            for tau in apart
        )
        assert near <= far * (1 + 1e-6)


def test_no_interval_finds_what_no_test_sees():
    trip = NonRepairable(surv.Exponential.from_params([0.05]))
    how = dict(demand_rate=0.2, coverage=0.9, demands_reveal=True)
    # 1 failure in 10 waits 5 years: 0.5 in every 20.5 years.
    least = 0.5 / 20.5
    with pytest.raises(ValueError, match=f"device failed {least:g} of"):
        optimal_failure_finding_interval(
            trip, target_unavailability=0.99 * least, **how
        )
    found = optimal_failure_finding_interval(
        trip, target_unavailability=1.01 * least, **how
    )
    assert found.mean_unavailability == pytest.approx(1.01 * least)
    # And testing it at all is of no use for a target above 5 in 25.
    with pytest.raises(ValueError, match="failed 0.2 of the time, within"):
        optimal_failure_finding_interval(
            trip, target_unavailability=0.2, **how
        )


def test_the_spread_of_the_best_interval_with_tests_that_miss():
    trip = NonRepairable(surv.Exponential.from_params([0.05]))
    best = optimal_failure_finding_interval(
        trip,
        test_cost=400.0,
        demand_rate=0.2,
        consequence_cost=250_000.0,
        coverage=0.9,
        demands_reveal=True,
        uncertainty=[
            surv.Exponential.from_params([rate]) for rate in (0.04, 0.06)
        ],
        n_draws=40,
        seed=1,
    )
    drawn = best.uncertainty["interval"].samples
    each = {
        optimal_failure_finding_interval(
            NonRepairable(surv.Exponential.from_params([rate])),
            test_cost=400.0,
            demand_rate=0.2,
            consequence_cost=250_000.0,
            coverage=0.9,
            demands_reveal=True,
        ).interval
        for rate in (0.04, 0.06)
    }
    assert set(np.unique(drawn)) == each
    assert np.all(best.uncertainty["failures_shown_rate"].samples > 0.0)


@pytest.mark.parametrize(
    "life, given, error, match",
    [
        ([0.1], {"coverage": 0.9}, ValueError, "demands_reveal=True"),
        ([0.1], {"demands_reveal": True}, ValueError, "needs the demand_rate"),
        (
            [0.1],
            {"demands_reveal": True, "demand_rate": 0.0},
            ValueError,
            "needs the demand_rate, more than 0",
        ),
        ([0.1], {"demands_reveal": 1}, ValueError, "must be True or False"),
        (
            [0.1],
            {
                "demands_reveal": True,
                "demand_rate": 1.0,
                "renewed_at_test": True,
            },
            NotImplementedError,
            "failure_finding_window",
        ),
    ],
)
def test_refusals_in_the_long_run(life, given, error, match):
    trip = NonRepairable(surv.Exponential.from_params(life))
    with pytest.raises(error, match=match):
        failure_finding(trip, 1.0, **given)
    with pytest.raises(error, match=match):
        optimal_failure_finding_interval(
            trip, target_unavailability=0.01, **given
        )
