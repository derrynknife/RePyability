"""Hidden failures with any life (#144): a component tested every
``interval``, in no time, and renewed, in no time, at the test that finds
it failed, with a life that is not exponential. The exact (numerical)
long-run and from-new values against references written from the
definition: the renewal-reward ratio of a cycle, and the units in service
followed test by test; and the simulation against them."""

import math

import numpy as np
import pytest
import surpyval as surv
from scipy import integrate, stats
from surpyval import (
    ExactEventTime,
    Exponential,
    Gamma,
    LogNormal,
    Uniform,
    Weibull,
)

from repyability import (
    BetaFactor,
    CCFGroup,
    NodeState,
    NonRepairableRBD,
    RepairableRBD,
    StandbyModel,
)
from repyability.rbd import _hidden_life, _intervals, routes
from repyability.rbd._point_availability import InspectionCurve

E = Exponential.from_params
W = Weibull.from_params
SINGLE = [("s", "a"), ("a", "t")]
PAIR = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]

LIVES = {
    "wearing out": (W([200.0, 2.5]), 50.0),
    "infant mortality": (W([30.0, 0.7]), 50.0),
    "lognormal": (LogNormal.from_params([4.0, 0.5]), 20.0),
    "gamma": (Gamma.from_params([3.0, 0.05]), 10.0),
    # Its survival bends at 75, inside the second interval: that term is
    # summed directly rather than interpolated.
    "with a threshold": (W([200.0, 2.5], gamma=75.0), 50.0),
}


def hidden(model, interval, **spec):
    costs = {
        key: spec.pop(key)
        for key in ("repair_cost", "downtime_cost")
        if key in spec
    }
    return {
        "reliability": model,
        "repairability": "instant",
        "inspection": {"interval": interval, **spec},
        **costs,
    }


def sf(model, x):
    return np.asarray(model.sf(np.asarray(x, dtype=float)), dtype=float)


def cycle(model, interval):
    """The mean number of intervals in a cycle: a unit that fails in ``((k
    - 1) T, k T]`` (or at once) is found and renewed at the k-th test, so
    the cycle lasts ``k`` or more tests with chance ``R((k - 1) T)`` (and
    surely one): ``1 + sum_{k >= 1} R(k T)``, summed until ``R`` is
    nothing."""
    total, start = 1.0, 1
    while start <= 200_000:
        survive = sf(model, interval * np.arange(start, start + 4096))
        total += float(survive.sum())
        if survive[-1] < 1e-300:
            break
        start += 4096
    return total


def renewal_reward(model, interval):
    """Up for the life ``X`` of each cycle, of mean length ``T S``: the
    long-run availability and the failures per unit time."""
    length = interval * cycle(model, interval)
    return model.mean() / length, 1.0 / length


def profile(model, interval, u):
    """The long-run chance of being up ``u`` after a test, by its
    definition: renewed ``m`` intervals before with chance ``R(m T) / S``
    (``1 / S`` at the test), and up since."""
    m = np.arange(0, 20_000)
    weights = np.concatenate([[1.0], sf(model, interval * m[1:])])
    u = np.atleast_1d(np.asarray(u, dtype=float))
    up = sf(model, interval * m[:, None] + u[None, :])
    return up.sum(axis=0) / weights.sum()


class Units:
    """The units in service, followed test by test from the definition:
    each test finds the unit in service failed with the chance that it
    failed since it was last known up, and the renewal puts a new one in
    service. The unit in service at 0 is ``age`` old and was last known up
    at age ``known``; the tests are at ``first`` and every ``interval``
    after."""

    def __init__(self, model, interval, first, horizon, age=0.0, known=0.0):
        self.model, self.age, self.known = model, age, known
        prob, birth, last = [1.0], [-age], [known]
        self.tests, self.renewals = [], []
        self.snapshots = []
        t = first
        while t <= horizon:
            p, b, k = np.array(prob), np.array(birth), np.array(last)
            survive = sf(model, t - b) / sf(model, k)
            renewed = float(p @ (1.0 - survive))
            prob = list(p * survive) + [renewed]
            birth = list(b) + [t]
            last = list(t - b) + [0.0]
            self.tests.append(t)
            self.renewals.append(renewed)
            self.snapshots.append(
                (np.array(prob), np.array(birth), np.array(last))
            )
            t += interval

    def up(self, x):
        """The chance of being up at each ``x`` (a renewal at ``x``
        counted)."""
        out = []
        for value in np.atleast_1d(x):
            n = sum(t <= value for t in self.tests)
            if n == 0:
                up = sf(self.model, self.age + value) / sf(
                    self.model, self.known
                )
                out.append(float(up))
                continue
            p, b, k = self.snapshots[n - 1]
            out.append(
                float(p @ (sf(self.model, value - b) / sf(self.model, k)))
            )
        return np.array(out)

    def events(self, x):
        """Failures in ``[0, x)``, tests before ``x`` and the failures they
        found, for each ``x``."""
        failures, found, tests = [], [], []
        start = sf(self.model, self.age) / sf(self.model, self.known)
        for value in np.atleast_1d(x):
            before = [
                (t, r) for t, r in zip(self.tests, self.renewals) if t < value
            ]
            first = start - (
                sf(self.model, self.age + value) / sf(self.model, self.known)
            )
            later = sum(
                r * float(self.model.ff(np.array([value - t]))[0])
                for t, r in before
            )
            failures.append(float(first) + later)
            found.append(sum(r for _, r in before))
            tests.append(len(before))
        return np.array(failures), np.array(found), np.array(tests)


# -- the long run -------------------------------------------------------------


@pytest.mark.parametrize("name", list(LIVES))
def test_one_unit_by_renewal_reward(name):
    model, interval = LIVES[name]
    rbd = RepairableRBD(SINGLE, {"a": hidden(model, interval)})
    availability, failures = renewal_reward(model, interval)
    assert rbd.node_availability()["a"] == pytest.approx(
        availability, rel=1e-12
    )
    assert rbd.mean_availability() == pytest.approx(availability, rel=1e-12)
    assert rbd.mean_unavailability() == pytest.approx(
        1.0 - availability, rel=1e-11
    )
    assert rbd.system_failure_frequency() == pytest.approx(failures, rel=1e-12)


@pytest.mark.parametrize("name", list(LIVES))
def test_the_long_run_profile_by_its_definition(name):
    model, interval = LIVES[name]
    rbd = RepairableRBD(SINGLE, {"a": hidden(model, interval)})
    # At a test (the last time), the unit it finds failed is renewed.
    u = np.array([0.0, 1e-9, 0.3, 0.5, 0.77, 0.999, 1.0]) * interval
    stationary = {"a": NodeState(stationary=True)}
    np.testing.assert_allclose(
        rbd.point_availability(u, state=stationary),
        profile(model, interval, np.mod(u, interval)),
        rtol=1e-13,
        atol=1e-15,
    )
    # Its last test 0.3 intervals before 0.
    later = {"a": NodeState(stationary=True, since_scheduled=0.3 * interval)}
    np.testing.assert_allclose(
        rbd.point_availability(u, state=later),
        profile(model, interval, np.mod(u + 0.3 * interval, interval)),
        rtol=1e-13,
        atol=1e-15,
    )


def test_a_threshold_is_summed_directly():
    model, interval = LIVES["with a threshold"]
    life = _hidden_life.TestedLife(model, interval)
    table, rough = life.smooth()
    assert list(rough) == [1]
    assert not table[0].any()
    assert not list(_hidden_life.TestedLife(W([200.0, 2.5]), 50.0).smooth()[1])


@pytest.mark.parametrize(
    "model, interval, mean, tests",
    [
        # Half the lives end between 20 and the test at 25, half between it
        # and 30, found at 50: 1.5 tests to a cycle.
        (Uniform.from_params([20.0, 30.0]), 25.0, 25.0, 1.5),
        (Uniform.from_params([20.0, 30.0]), 100.0, 25.0, 1.0),
        # A life that nearly always ends in the last tenth of the interval.
        (
            W([5.0, 2.0], gamma=90.0),
            100.0,
            90.0 + 5.0 * math.gamma(1.5),
            1.0 + math.exp(-4.0) + math.exp(-(22.0**2)),
        ),
        (E([0.5], gamma=33.0), 100.0, 35.0, 1.0 + math.exp(-33.5)),
    ],
)
def test_lives_within_hard_limits_by_hand(model, interval, mean, tests):
    """A cycle is so many tests, in which the unit fails once and is up for
    its mean life: the times its life starts and ends at fall between the
    tests, and every long-run value is averaged from them."""
    rbd = RepairableRBD(SINGLE, {"a": hidden(model, interval)})
    cycle = tests * interval
    assert rbd.system_failure_frequency() == pytest.approx(
        1.0 / cycle, rel=1e-12
    )
    assert rbd.mean_unavailability() == pytest.approx(
        1.0 - mean / cycle, rel=1e-12
    )


def test_the_exponential_case_is_the_closed_form():
    # The module with a constant rate: exp(-lambda u) after a test; a mean
    # unavailability of 1 - (1 - exp(-lambda T)) / (lambda T), about
    # lambda T / 2 for a small lambda T (the PFDavg).
    rate, interval = 2e-3, 50.0
    life = _hidden_life.TestedLife(E([rate]), interval)
    u = np.linspace(0.0, interval, 11)
    up, down = life.profile(u)
    np.testing.assert_allclose(up, np.exp(-rate * u), rtol=1e-14)
    np.testing.assert_allclose(down, -np.expm1(-rate * u), rtol=1e-12)
    x = rate * interval
    assert life.unavailability == pytest.approx(
        1.0 + math.expm1(-x) / x, rel=1e-12
    )
    assert life.unavailability == pytest.approx(x / 2, rel=0.04)
    assert life.failures == pytest.approx(-math.expm1(-x) / interval)
    np.testing.assert_allclose(
        life.intensity(u), rate * np.exp(-rate * u), rtol=1e-12
    )
    # From new, and in the long run, as the closed form's curve.
    times = np.array([0.0, 10.0, 50.0, 75.0, 333.0, 2e4 + 7.0])
    new = _hidden_life.TestedLifeCurve(life, interval)
    closed = InspectionCurve(rate, interval)
    np.testing.assert_allclose(new.at(times), closed.at(times), rtol=1e-13)
    for key in ("failures", "corrective", "inspections"):
        np.testing.assert_allclose(
            new.events(times)[key],
            closed.events(times)[key],
            rtol=1e-12,
            atol=1e-15,
        )
    steady = _hidden_life.TestedLifeSteady(life, 20.0)
    np.testing.assert_allclose(
        steady.at(times), InspectionCurve(rate, interval, 20.0).at(times)
    )


def test_a_pair_by_integration():
    # A 1oo2 pair of different wearing lives, tested together or staggered:
    # the system is down when both are, and fails when one fails while the
    # other is down.
    a, b, interval = W([200.0, 2.5]), W([150.0, 1.7]), 50.0

    def down(model, u):
        return 1.0 - profile(model, interval, u)[0]

    def rate(model, u):
        m = np.arange(0, 2000)
        weights = np.concatenate([[1.0], sf(model, interval * m[1:])])
        return float(model.df(interval * m + u).sum() / weights.sum())

    for offset in (0.0, 25.0):
        rbd = RepairableRBD(
            PAIR,
            {
                "a": hidden(a, interval),
                "b": hidden(b, interval, offset=offset),
            },
        )

        def both(u):
            return down(a, u) * down(b, (u - offset) % interval)

        def fails(u):
            other = (u - offset) % interval
            return rate(a, u) * down(b, other) + rate(b, other) * down(a, u)

        breaks = sorted({0.0, offset, interval})
        pieces = list(zip(breaks[:-1], breaks[1:]))
        unavailable = sum(
            integrate.quad(both, lo, hi, epsabs=0, epsrel=1e-12)[0]
            for lo, hi in pieces
        )
        frequency = sum(
            integrate.quad(fails, lo, hi, epsabs=0, epsrel=1e-10)[0]
            for lo, hi in pieces
        )
        assert rbd.mean_unavailability() == pytest.approx(
            unavailable / interval, rel=1e-11
        )
        assert rbd.system_failure_frequency() == pytest.approx(
            frequency / interval, rel=1e-9
        )
        # In a 1oo2 pair a unit is critical while the other is down.
        assert rbd.birnbaum_importance()["a"] == pytest.approx(
            1.0 - rbd.node_availability()["b"], rel=1e-11
        )


def test_the_cost_rate():
    model, interval = W([200.0, 2.5]), 50.0
    rbd = RepairableRBD(
        SINGLE,
        {
            "a": hidden(
                model,
                interval,
                cost=30.0,
                repair_cost=500.0,
                downtime_cost=4.0,
            )
        },
        downtime_cost_rate=10.0,
    )
    availability, failures = renewal_reward(model, interval)
    want = 30.0 / interval + 500.0 * failures + 14.0 * (1.0 - availability)
    assert rbd.expected_cost_rate() == pytest.approx(want, rel=1e-11)


def test_the_best_test_interval_for_a_wearing_life():
    # The cost rate c / T + d (1 - E[X] / (T S(T))), by brute force.
    model = W([400.0, 2.0])
    c, d = 20.0, 5.0
    rbd = RepairableRBD(
        SINGLE,
        {"a": hidden(model, 100.0, cost=c, downtime_cost=d)},
    )
    plan = rbd.optimal_inspection_intervals()

    def cost_rate(interval):
        availability, _ = renewal_reward(model, interval)
        return c / interval + d * (1.0 - availability)

    grid = np.linspace(20.0, 200.0, 1801)
    best = grid[np.argmin([cost_rate(t) for t in grid])]
    assert plan.intervals["a"] == pytest.approx(best, rel=2e-3)
    assert plan.cost_rate == pytest.approx(cost_rate(best), rel=1e-6)
    assert plan.cost_rate == pytest.approx(
        _intervals._with_intervals(
            rbd, inspection={"a": plan.intervals["a"]}
        ).expected_cost_rate(),
        rel=1e-12,
    )


# -- from new, and from a state ----------------------------------------------


@pytest.mark.parametrize("name", ["wearing out", "infant mortality"])
@pytest.mark.parametrize("offset", [0.0, 20.0])
def test_from_new_by_the_units_in_service(name, offset):
    model, interval = LIVES[name]
    rbd = RepairableRBD(SINGLE, {"a": hidden(model, interval, offset=offset)})
    first = offset or interval
    reference = Units(model, interval, first, horizon=40 * interval)
    x = np.array(
        [3.0, first, first + 0.4 * interval, 3 * interval + offset]
        + list(np.linspace(0.0, 35 * interval, 23)[1:])
    )
    np.testing.assert_allclose(
        rbd.point_availability(x), reference.up(x), rtol=1e-12, atol=1e-15
    )
    failures, found, tests = reference.events(x)
    events = rbd.expected_events(x)
    np.testing.assert_allclose(
        events.node_failures["a"], failures, rtol=1e-11, atol=1e-14
    )
    np.testing.assert_allclose(
        events.node_corrective["a"], found, rtol=1e-11, atol=1e-14
    )
    np.testing.assert_array_equal(events.node_inspections["a"], tests)
    # One unit alone: the system fails when it does.
    np.testing.assert_allclose(
        events.system_failures, failures, rtol=1e-9, atol=1e-12
    )
    # Long after, the long-run profile.
    late = 1e5 * interval + offset + np.array([0.0, 0.25, 0.6]) * interval
    np.testing.assert_allclose(
        rbd.point_availability(late),
        profile(model, interval, np.array([0.0, 0.25, 0.6]) * interval),
        rtol=1e-12,
    )


def test_the_mission_availability_from_new():
    model, interval = W([200.0, 2.5]), 50.0
    rbd = RepairableRBD(SINGLE, {"a": hidden(model, interval)})
    reference = Units(model, interval, interval, horizon=12 * interval)
    window = 10.5 * interval
    edges = np.linspace(0.0, window, 22)
    uptime = sum(
        integrate.quad(
            lambda t: reference.up(t)[0], lo, hi, epsabs=0, epsrel=1e-12
        )[0]
        for lo, hi in zip(edges[:-1], edges[1:])
    )
    assert rbd.mission_availability(window) == pytest.approx(
        uptime / window, rel=1e-9
    )


@pytest.mark.parametrize(
    "age, phase",
    [(130.0, 20.0), (8.0, 20.0), (0.0, 35.0), (400.0, 0.0)],
)
def test_from_a_state(age, phase):
    # Found working at its last test, ``phase`` ago, at age ``age - phase``;
    # or, younger than that, put into service since, and not yet tested.
    model, interval = W([200.0, 2.5]), 50.0
    rbd = RepairableRBD(SINGLE, {"a": hidden(model, interval)})
    state = {"a": NodeState(age=age, since_scheduled=phase)}
    known = max(age - phase, 0.0)
    first = interval - phase if phase else interval
    reference = Units(
        model, interval, first, horizon=30 * interval, age=age, known=known
    )
    x = np.array([0.0, 5.0, first, first + 1.0, 4 * interval + 3.0, 1111.0])
    np.testing.assert_allclose(
        rbd.point_availability(x, state=state),
        reference.up(x),
        rtol=1e-12,
        atol=1e-15,
    )
    failures, found, tests = reference.events(x)
    events = rbd.expected_events(x, state=state)
    np.testing.assert_allclose(
        events.node_failures["a"], failures, rtol=1e-11, atol=1e-14
    )
    np.testing.assert_allclose(
        events.node_corrective["a"], found, rtol=1e-11, atol=1e-14
    )
    np.testing.assert_array_equal(events.node_inspections["a"], tests)


@pytest.mark.parametrize(
    "state, first",
    [
        (None, 100.0),
        # Put into service at 0: at a test, or 70 after the last; and 20
        # before 0, and not tested since.
        (NodeState(age=0.0, since_scheduled=0.0), 100.0),
        (NodeState(age=0.0, since_scheduled=70.0), 30.0),
        (NodeState(age=20.0, since_scheduled=70.0), 30.0),
    ],
)
def test_units_that_may_be_dead_on_arrival(state, first):
    # Four in ten units are dead on arrival, and the others exponential. A
    # test puts a new one in where it finds the unit down, and one that is
    # dead then waits for the next test.
    rate, interval, share, end = 1.0 / 200.0, 100.0, 0.4, 950.0
    rbd = RepairableRBD(
        SINGLE,
        {"a": hidden(E([rate], f0=share), interval)},
    )
    at = {"state": {"a": state}} if state else {}
    age = state.age if state else 0.0
    dead = 1.0 - (1.0 - share) * math.exp(-rate * age)
    # (One that failed before 0 is not a failure from 0 on.)
    failures = 0.0 if age else dead
    down, found, now, due = 0.0, 0.0, 0.0, first
    while now < end:
        length = min(due, end) - now
        fails = -math.expm1(-rate * length)
        down += length - (1.0 - dead) * fails / rate
        failures += (1.0 - dead) * fails
        if due < end:
            before = dead + (1.0 - dead) * fails
            dead = share * before
            found, failures = found + before, failures + dead
        now, due = due, due + interval
    events = rbd.expected_events(end, **at)
    assert events.node_failures["a"] == pytest.approx(failures, rel=1e-9)
    assert events.system_failures == pytest.approx(failures, rel=1e-9)
    assert events.node_corrective["a"] == pytest.approx(found, rel=1e-9)
    assert rbd.mission_unavailability(end, **at) == pytest.approx(
        down / end, rel=1e-9
    )
    n = 4000
    run = rbd.availability(
        end, mc_samples=n, seed=7, control_variate=False, **at
    )
    # (Ten intervals at most, each with a failure or none; and a share of
    # the window, both within five standard errors.)
    assert run.system_failures / n == pytest.approx(
        failures, abs=5 * math.sqrt(10 * 0.25 / n)
    )
    assert 1.0 - run.mean_availability == pytest.approx(
        down / end, abs=5 * math.sqrt(0.25 / 9 / n)
    )


def test_units_that_may_be_dead_on_arrival_in_the_long_run():
    rate, interval, share = 1.0 / 200.0, 100.0, 0.4
    rbd = RepairableRBD(SINGLE, {"a": hidden(E([rate], f0=share), interval)})
    fails = -math.expm1(-rate * interval)
    # Found down at a test with probability b, and dead after it with
    # probability share * b: b = share * b + (1 - share * b) * fails.
    found = fails / (1.0 - share * (1.0 - fails))
    dead = share * found
    down = 1.0 - (1.0 - dead) * fails / (rate * interval)
    assert rbd.mean_unavailability() == pytest.approx(down, rel=1e-9)
    # Each unit put in fails once, those dead on arrival as they are.
    assert rbd.system_failure_frequency() == pytest.approx(
        found / interval, rel=1e-9
    )
    assert rbd.mean_time_between_failures() == pytest.approx(
        interval / found, rel=1e-9
    )


def test_a_long_life_against_its_interval():
    # A weekly test of a life of some 20 years: thousands of intervals to
    # follow, quickly, and the values still exact.
    model, interval = W([1000.0, 1.5]), 1.0
    rbd = RepairableRBD(SINGLE, {"a": hidden(model, interval)})
    availability, failures = renewal_reward(model, interval)
    assert rbd.mean_availability() == pytest.approx(availability, rel=1e-12)
    reference = Units(model, interval, interval, horizon=60.0)
    x = np.array([0.5, 7.25, 31.0, 59.9])
    np.testing.assert_allclose(
        rbd.point_availability(x), reference.up(x), rtol=1e-12
    )
    late = np.array([1e7 + 0.5])
    np.testing.assert_allclose(
        rbd.point_availability(late),
        profile(model, interval, np.array([0.5])),
        rtol=1e-12,
    )
    assert rbd.expected_failures(20_000.0) == pytest.approx(
        rbd.expected_events(20_000.0).node_failures["a"], rel=1e-9
    )


def test_a_life_that_nearly_always_ends_within_a_test_settles():
    # A Gamma life of shape 6 tested at 1.6 of its mean: a chance of a few
    # 1e-15 lasts to the last test its life is summed over. Left unrenewed
    # there, the renewals fell a little at every test, and the values over
    # time were refused as settling too slowly.
    model, interval = Gamma.from_params([6.0, 6.0 / 737.7]), 1201.5
    rbd = RepairableRBD(SINGLE, {"a": hidden(model, interval)})
    reference = Units(model, interval, interval, horizon=8 * interval)
    x = np.array([100.0, 1300.0, 7.5 * interval])
    np.testing.assert_allclose(
        rbd.point_availability(x), reference.up(x), rtol=1e-12
    )
    late = np.array([5000.0 * interval + 200.0])
    np.testing.assert_allclose(
        rbd.point_availability(late),
        profile(model, interval, np.array([200.0])),
        rtol=1e-12,
    )


def test_a_life_with_no_density_of_its_own():
    # A unit and its cold spare, tested as one: their two exponential lives
    # end to end, a gamma life of two stages.
    spare = StandbyModel([E([1 / 200.0])] * 2, k=1)
    same = Gamma.from_params([2.0, 1 / 200.0])
    given, right = (
        RepairableRBD(SINGLE, {"a": hidden(life, 50.0)})
        for life in (spare, same)
    )
    for method in ("mean_unavailability", "system_failure_frequency"):
        assert getattr(given, method)() == pytest.approx(
            getattr(right, method)(), rel=1e-9
        )


# -- what stays simulated -----------------------------------------------------


def test_what_stays_simulated():
    # Tests that miss failures, and tests and repairs that take time, are
    # numerical (#159, see test_hidden_failures_timed.py); a test that can
    # last a whole interval is not.
    model = W([200.0, 2.5])
    for rbd in (
        RepairableRBD(
            SINGLE,
            {"a": hidden(model, 50.0, coverage=0.8, full_test=200.0)},
        ),
        RepairableRBD(SINGLE, {"a": hidden(model, 50.0, duration=E([1.0]))}),
        RepairableRBD(
            SINGLE,
            {"a": {**hidden(model, 50.0), "repairability": E([1.0])}},
        ),
    ):
        assert 0.0 < rbd.mean_availability() < 1.0
        assert 0.0 < float(np.ravel(rbd.point_availability(10.0))[0]) <= 1.0
    slow = RepairableRBD(
        SINGLE, {"a": hidden(model, 50.0, duration=E([0.01]))}
    )
    with pytest.raises(NotImplementedError, match="within its test interval"):
        slow.mean_availability()
    with pytest.raises(NotImplementedError, match="within its test interval"):
        slow.point_availability(10.0)
    # One in ten never fails, and is in for good in the end (see
    # test_tested_shares.py).
    for_ever = W([200.0, 2.5], lfp_p=0.9)
    lasting = RepairableRBD(SINGLE, {"a": hidden(for_ever, 50.0)})
    assert lasting.mean_availability() == pytest.approx(1.0, abs=1e-14)
    assert lasting.mean_unavailability() == 0.0
    route = lasting.analysis_routes()["mean_availability"]
    assert route.route == routes.NUMERICAL
    # But not one upgraded to such a life.
    later = {
        **hidden(model, 50.0),
        "upgrade": {"at": 75, "reliability": for_ever},
    }
    upgraded = RepairableRBD(SINGLE, {"a": later})
    with pytest.raises(
        NotImplementedError, match=r"units \(0.1\) never fails"
    ):
        upgraded.point_availability(100.0)
    route = upgraded.analysis_routes()["point_availability"]
    assert route.route == routes.REFUSED
    # A life that is a fixed time never settles against its tests.
    fixed = RepairableRBD(
        SINGLE, {"a": hidden(ExactEventTime.from_params([20.0]), 50.0)}
    )
    for method in ("mean_unavailability", "system_failure_frequency"):
        with pytest.raises(NotImplementedError, match="is a fixed time"):
            getattr(fixed, method)()
        assert fixed.analysis_routes()[method].route == routes.REFUSED
    with pytest.raises(NotImplementedError, match="is a fixed time"):
        fixed.point_availability(10.0)


def test_the_routes():
    rbd = RepairableRBD(SINGLE, {"a": hidden(W([200.0, 2.5]), 50.0)})
    report = rbd.analysis_routes()
    for name in (
        "mean_availability",
        "node_availability",
        "system_failure_frequency",
        "birnbaum_importance",
    ):
        assert report[name].route == routes.NUMERICAL
        assert report[name].nodes == ("a",)
        assert "renewed at the tests" in report[name].reason
    for name in ("point_availability", "expected_events"):
        assert report[name].route == routes.NUMERICAL
    # Tests that miss failures: the cycle followed test by test (#159).
    missing = RepairableRBD(
        SINGLE,
        {"a": hidden(W([200.0, 2.5]), 50.0, coverage=0.8, full_test=200.0)},
    )
    route = missing.analysis_routes()["mean_availability"]
    assert route.route == routes.NUMERICAL
    assert "followed test by test" in route.reason
    # Tests that can last a whole interval stay simulated.
    slow = RepairableRBD(
        SINGLE, {"a": hidden(W([200.0, 2.5]), 50.0, duration=E([0.01]))}
    )
    route = slow.analysis_routes()["mean_availability"]
    assert route.route == routes.REFUSED
    with pytest.raises(NotImplementedError) as error:
        slow.mean_availability()
    assert str(error.value) == route.reason


# -- the simulation -----------------------------------------------------------


def test_the_simulation_agrees():
    a, b, interval = W([80.0, 1.8]), W([120.0, 1.3]), 50.0
    rbd = RepairableRBD(
        PAIR,
        {
            "a": hidden(a, interval, repair_cost=10.0),
            "b": hidden(b, interval, offset=20.0, repair_cost=10.0),
        },
        downtime_cost_rate=100.0,
    )
    window = 500.0
    result = rbd.availability(window, mc_samples=4000, seed=11)
    n = result.n_simulations
    events = rbd.expected_events(window)
    assert result.system_failures / n == pytest.approx(
        events.system_failures, rel=0.04
    )
    assert result.system_downtime / n == pytest.approx(
        events.system_downtime, rel=0.04
    )
    for node in "ab":
        assert result.node_downtime[node] / n == pytest.approx(
            events.node_downtime[node], rel=0.03
        )
    assert result.cost.mean == pytest.approx(
        rbd.expected_cost(window).mean, rel=0.03
    )


@pytest.mark.parametrize("shape", [0.4, 0.7, 1.0, 2.0])
@pytest.mark.parametrize(
    "threshold, interval, offset, repair",
    [
        (1000.0, 5000.0, 0.0, None),
        (1000.0, 700.0, 0.0, None),
        # At a test, where one of the grid's times rounded onto it and the
        # rate of failing there was without bound.
        (1000.0, 500.0, 0.0, None),
        (1000.0, 200.0, 0.0, None),
        (0.0, 700.0, 300.0, None),
        (1000.0, 5000.0, 300.0, None),
        (1000.0, 5000.0, 0.0, 10.0),
        (1000.0, 1500.0, 0.0, 100.0),
    ],
)
def test_how_often_a_unit_with_a_threshold_fails(
    shape, threshold, interval, offset, repair
):
    # A Weibull life of shape below 1 fails without bound just after it
    # starts, at the threshold or at a test. A unit repaired in ``r`` is
    # ``k T - r`` old at the k-th test after the one that found the last
    # failed: once in every ``T (1 + sum_k R(k T - r))``.
    model = Weibull.from_params([1661.32, shape], gamma=threshold)
    spec = {
        "reliability": model,
        "repairability": (
            "instant" if repair is None else ExactEventTime.from_params(repair)
        ),
        "inspection": {"interval": interval, "offset": offset},
    }
    rbd = RepairableRBD([("s", "a"), ("a", "t")], {"a": spec})
    ages = interval * np.arange(1, 100_000) - (repair or 0.0)
    each = 1 / (interval * (1 + model.sf(ages).sum()))
    assert rbd.system_failure_frequency() == pytest.approx(each, rel=2e-5)
    # Beside a unit replaced on dates, which are on a grid of their own.
    if repair is None:
        steady = {
            "reliability": Exponential.from_params([1 / 500]),
            "repairability": Exponential.from_params([1 / 50]),
            "preventive": {
                "policy": "block",
                "interval": 2 * interval,
                "duration": "instant",
            },
        }
        both = RepairableRBD(
            [("s", "a"), ("a", "b"), ("b", "t")], {"a": spec, "b": steady}
        )
        up = model.mean() * each
        right = each * 500 / 550 + up / 550
        assert both.system_failure_frequency() == pytest.approx(
            right, rel=2e-5
        )


@pytest.mark.parametrize("shape", [0.4, 0.6, 0.8])
@pytest.mark.parametrize("threshold", [30.0, 250.0, 336.0])
def test_how_often_it_fails_with_tests_and_repairs_that_take_seconds(
    shape, threshold
):
    # Next to no time: how often it fails is what it is with none. (Its
    # rate of failing at the grid's points gave 0.13% less, at 0.4.)
    model = W([1000.0, shape], gamma=threshold)
    spec = {
        "reliability": model,
        "repairability": E([1 / 8e-6]),
        "inspection": {"interval": 168.0, "duration": E([1 / 2e-6])},
    }
    once = 1 / (168.0 * (1 + model.sf(168.0 * np.arange(1, 200_000)).sum()))
    rbd = RepairableRBD(SINGLE, {"a": spec})
    assert rbd.system_failure_frequency() == pytest.approx(once, rel=1e-5)


def test_two_units_tested_together_fail_as_often_as_both_are_found_failed():
    # Side by side and renewed in no time, both are down from the later of
    # their failures between two tests to the next, which finds each failed
    # once in every ``S`` tests.
    lives = {
        "a": W([1000.0, 0.5], gamma=500.0),
        "b": W([700.0, 0.7], gamma=100.0),
    }
    both = 1 / 250.0
    for model in lives.values():
        both /= 1 + model.sf(250.0 * np.arange(1, 400_000)).sum()
    parts = {name: hidden(model, 250.0) for name, model in lives.items()}
    rbd = RepairableRBD(PAIR, parts)
    assert rbd.system_failure_frequency() == pytest.approx(both, rel=1e-6)


def test_how_often_one_fails_before_a_group_with_a_common_cause():
    # In series with two units that only their shared cause fails, at
    # ``rate``, each repaired by itself at ``back``: with ``n`` of the two
    # down, ``rate p0 = back p1`` and ``2 back p2 = rate (p0 + p1)``.
    model = W([1000.0, 0.5], gamma=500.0)
    rate, back = 1e-3, 1e-1
    each = {"reliability": E([rate]), "repairability": E([back])}
    rbd = RepairableRBD(
        [("s", "a"), ("a", "c"), ("a", "d"), ("c", "t"), ("d", "t")],
        {"a": hidden(model, 250.0), "c": each, "d": dict(each)},
        ccf_groups=[CCFGroup(["c", "d"], BetaFactor(1.0, basis="rate"))],
    )
    p = np.array([1.0, rate / back, 0.0])
    p[2] = rate * (p[0] + p[1]) / (2 * back)
    p /= p.sum()
    tests = 1 + model.sf(250.0 * np.arange(1, 400_000)).sum()
    often, up = 1 / (tests * 250.0), model.mean() / (tests * 250.0)
    assert rbd.system_failure_frequency() == pytest.approx(
        often * (1 - p[2]) + up * 2 * back * p[2], rel=1e-6
    )


@pytest.mark.parametrize("shape", [1 / 9, 0.2, 1.0])
def test_a_units_failures_however_soon_after_a_test(shape):
    """Renewed at the test that finds it failed: one failure a cycle, of so
    many tests on average, though the life's rate of failing has no bound."""
    life = surv.Gamma.from_params([shape, shape / 1000.0])
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": life,
                "repairability": "instant",
                "inspection": {"interval": 500.0},
            }
        },
    )
    tests = 1.0 + life.sf(500.0 * np.arange(1, 5000)).sum()
    right = 1.0 / (500.0 * tests)
    assert rbd.system_failure_frequency() == pytest.approx(right, rel=1e-9)


class _FollowedByTests:
    """A unit of life ``model`` from new, tested at ``tests`` and renewed in
    no time by the test that finds it failed: the chance that each test puts
    in a new one, and so its chance of being down."""

    def __init__(self, model, tests):
        self.model, self.times = model, np.r_[0.0, tests]
        self.put = np.r_[1.0, np.zeros(len(tests))]
        for j in range(1, len(self.times)):
            self.put[j] = self._down(j, self.times[j])

    def _down(self, j, t):
        """At ``t``, from the ``j``-th time to the next (its end counted)."""
        since = t - self.times[:j]
        last = self.times[j - 1] - self.times[:j]
        failed = self.model.ff(since)
        failed[:-1] -= self.model.ff(last[:-1])
        return self.put[:j] @ failed

    def down(self, t, before=False):
        side = "left" if before else "right"
        return self._down(max(np.searchsorted(self.times, t, side), 1), t)


WIDE = {
    "gammas": (
        Gamma.from_params([0.12, 1.2e-4]),
        Gamma.from_params([0.15, 2e-4]),
    ),
    "a gamma and a Weibull": (
        Gamma.from_params([0.13167276, 1.9867e-4]),
        W([665.8, 0.789]),
    ),
    "with thresholds": (
        Gamma.from_params([0.13, 2e-4], gamma=65.0),
        W([400.0, 0.465], gamma=300.0),
    ),
}


@pytest.mark.parametrize("edges", [PAIR, [("s", "a"), ("a", "b"), ("b", "t")]])
@pytest.mark.parametrize("lives", list(WIDE))
@pytest.mark.parametrize("offset", [0.0, 211.87])
def test_a_system_of_units_that_fail_without_bound_as_they_start(
    edges, lives, offset
):
    # A gamma life of shape 0.12 has failed with a chance of some 2% within
    # 1e-12 of its scale: more than any rule on its density finds, and
    # enough to show if a test's time is a rounding out. Between tests the
    # system only fails, so its failures are the rise in its chance of
    # being down.
    interval = 635.6081345224399
    both = dict(zip("ab", WIDE[lives]))
    spec = {
        n: {
            "reliability": model,
            "repairability": "instant",
            "inspection": {"interval": interval},
        }
        for n, model in both.items()
    }
    if offset:
        spec["b"]["inspection"]["offset"] = offset
    rbd = RepairableRBD(edges, spec)
    tests = {n: interval * np.arange(1, 301) for n in both}
    if offset:
        tests["b"] = offset + interval * np.arange(300)
    units = {n: _FollowedByTests(both[n], tests[n]) for n in both}

    def down(t, before=False):
        a, b = (units[n].down(t, before) for n in "ab")
        return a * b if edges is PAIR else a + b - a * b

    stops = np.unique(np.concatenate([[0.0], *tests.values()]))
    each = [down(b, True) - down(a) for a, b in zip(stops, stops[1:])]
    by = np.r_[0.0, np.cumsum(each)]
    ends = np.array([7.3, 299.4]) * interval
    last = np.searchsorted(stops, ends, side="right") - 1
    right = [by[i] + down(t) - down(stops[i]) for i, t in zip(last, ends)]
    given = rbd.expected_events(ends).system_failures
    np.testing.assert_allclose(given, right, rtol=1e-5)

    # In the long run, those of the last whole interval (two pieces of it
    # where the units are tested in turn), with the renewals settled.
    count = 2 if offset else 1
    assert rbd.system_failure_frequency() == pytest.approx(
        sum(each[-1 - count : -1]) / interval, rel=2e-5
    )


@pytest.mark.parametrize("interval", [300.0, 2000.0])
def test_a_window_does_not_wait_for_the_long_run(interval):
    # The renewals of a lognormal life that spreads to three times its mean
    # take more than 200,000 tests to settle, and with the shorter interval
    # its life takes more than that to end: a window needs only the tests
    # in it.
    model = LogNormal.from_params([5.75, 1.517])
    rbd = RepairableRBD(SINGLE, {"a": hidden(model, interval)})
    tests = interval * np.arange(1, 301)
    unit = _FollowedByTests(model, tests)
    ends = np.array([0.4, 3.5, 299.5]) * interval
    np.testing.assert_allclose(
        rbd.point_unavailability(ends), [unit.down(t) for t in ends], 1e-9
    )
    # One failure for each unit put in, and that of the last, if it has.
    last = np.searchsorted(unit.times, ends, side="right")
    right = [unit.put[1:k].sum() + unit.down(t) for k, t in zip(last, ends)]
    events = rbd.expected_events(ends)
    np.testing.assert_allclose(events.system_failures, right, 1e-9)


@pytest.mark.parametrize("sure", [0.3, 0.5])
def test_failures_from_the_end_of_a_guaranteed_time(sure):
    # Two in series tested every hour, half an hour apart, the second safe
    # for a while and then failing so fast that a few in a thousand have by
    # the next number after it: 0.5 + 0.3 h is rounded, and at 0.5 + 0.5 h
    # the first is tested.
    lives = [
        surv.Gamma.from_params([0.8, 0.75]),
        surv.Gamma.from_params([0.15, 0.35], gamma=sure),
    ]

    def failed(i, t):
        shape, rate, start = ((0.8, 0.75, 0.0), (0.15, 0.35, sure))[i]
        return stats.gamma.cdf(np.maximum(t - start, 0), shape, scale=1 / rate)

    def down(i, since):
        """Its chance of being down so long after its test: one test in so
        many puts in a new unit."""
        tests = np.arange(1000.0)
        by = failed(i, tests)
        rise = failed(i, tests + since) - by
        return rise.sum() / (1 - by).sum()

    # From a test of the first to that of the second, and on to the next,
    # it goes from one chance of being up to another.
    half, whole = [[down(i, t) for i in (0, 1)] for t in (0.5, 1.0)]
    right = (1 - half[1]) - (1 - half[0]) * (1 - whole[1])
    right += (1 - half[0]) - (1 - whole[0]) * (1 - half[1])
    rbd = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {
            "a": hidden(lives[0], 1.0),
            "b": {
                "reliability": lives[1],
                "repairability": "instant",
                "inspection": {"interval": 1.0, "offset": 0.5},
            },
        },
    )
    assert rbd.system_failure_frequency() == pytest.approx(right, rel=1e-4)


@pytest.mark.parametrize("dead", [0.0, 0.1])
def test_a_diagram_some_of_whose_units_never_fail_tested_over_a_window(dead):
    # A diagram of one part is that part's own life. Three in ten never
    # fail, so the long run (one of those in service, for good) is never
    # reached: a window needs none.
    life = W([500.0, 1.5], lfp_p=0.7, f0=dead)
    whole = NonRepairableRBD(SINGLE, {"a": life})
    beside = {"reliability": E([0.002]), "repairability": E([0.05])}
    part, diagram = (
        RepairableRBD(PAIR, {"a": hidden(model, 100.0), "b": beside})
        for model in (life, whole)
    )
    ends = np.array([30.0, 250.0, 700.0, 30_000.0])
    for state in (None, {"a": NodeState(age=300.0, since_scheduled=40.0)}):
        np.testing.assert_allclose(
            diagram.point_unavailability(ends, state=state),
            part.point_unavailability(ends, state=state),
            rtol=1e-6,
        )
        ours, right = (
            rbd.expected_events(ends, state=state) for rbd in (diagram, part)
        )
        for field in ("system_failures", "system_downtime"):
            np.testing.assert_allclose(
                getattr(ours, field), getattr(right, field), rtol=1e-6
            )
    with pytest.raises(NotImplementedError, match="never fails"):
        diagram.mean_unavailability()
    # Nor does the mean of the first failure's bound look so far ahead.
    route = diagram.analysis_routes()["mean_time_to_first_failure_bound"]
    assert route.route == routes.REFUSED
    with pytest.raises(NotImplementedError) as refused:
        diagram.mean_time_to_first_failure_bound()
    assert str(refused.value) == route.reason
