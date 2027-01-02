"""Bounds on the first system failure of a repairable diagram
(``first_failure_bounds``, ``mean_time_to_first_failure_bound``), from its
unavailability and its expected failures.

Checked against the exact first failure on every catalogue diagram that
has one, the renewal function's closed form for one component, and seeded
simulations where the exact values refuse (Weibull lives, tests,
common-cause groups)."""

import json
import math
import warnings

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import trapezoid
from scipy.optimize import brentq

from repyability import (
    BetaFactor,
    CCFGroup,
    FirstFailureBounds,
    NodeState,
    RepairableRBD,
)
from repyability.rbd import _curves, _first_failure, routes
from repyability.rbd._phase_type import NotSettled
from repyability.tests.catalogue import repairable_kinds

E = surv.Exponential.from_params
W = surv.Weibull.from_params

PAIR = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
ONE = [("s", "a"), ("a", "t")]
TIMES = np.array([0.0, 1.0, 10.0, 50.0, 200.0, 1000.0, 5000.0])
#: The accuracy the two methods state: the expected failures to about 1e-7
#: (of a count of about 1 or less; relative past it), the unavailability to
#: about 4e-7, up to 4e-6 soon after the start.
W_RTOL, Q_ATOL = 1e-7, 4e-6


def unit(life=None, repair=None, **more):
    return {
        "reliability": life or E([0.01]),
        "repairability": repair or E([0.1]),
        **more,
    }


def exact_kinds():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kinds = repairable_kinds()
        return sorted(
            name
            for name, rbd in kinds.items()
            if all(
                rbd.analysis_routes()[method].route != routes.REFUSED
                for method in ("first_failure_sf", "first_failure_bounds")
            )
        )


@pytest.mark.parametrize("name", exact_kinds())
def test_the_exact_first_failure_lies_in_the_bracket(name):
    rbd = repairable_kinds()[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bounds = rbd.first_failure_bounds(TIMES)
        try:
            exact = rbd.first_failure_sf(TIMES)
            mean = rbd.mean_time_to_first_failure()
        except NotSettled:
            # Lives followed as phases that do not settle over these
            # times: test_first_failure_phases.py has those that do.
            pytest.skip("its phases do not settle to rtol over these times")
        mean_bound = rbd.mean_time_to_first_failure_bound()
    # Where lives are followed as phases, the value is within rtol.
    phased = _first_failure._require_exact(rbd) == _first_failure.AS_PHASES
    failing = 1.0 - exact
    accuracy = (
        1e-3 * np.maximum(failing, 1e-3 * failing.max()) if phased else 0.0
    )
    slack = W_RTOL * np.maximum(bounds.expected_failures, 1.0)
    assert np.all(bounds.lower <= exact + slack + accuracy)
    assert np.all(exact <= bounds.upper + Q_ATOL + accuracy)
    assert mean_bound <= mean * (1.0 + (1e-3 if phased else 1e-6))


def test_one_component_is_bounded_by_its_renewal_function():
    # An exponential life (rate lam) and repair (rate mu): M(t) =
    # lam mu t / s + lam^2 / s^2 (1 - exp(-s t)), s = lam + mu; Q(t) =
    # lam / s (1 - exp(-s t)); the exact reliability exp(-lam t).
    lam, mu = 0.01, 0.1
    s = lam + mu
    rbd = RepairableRBD(ONE, {"a": unit(E([lam]), E([mu]))})
    bounds = rbd.first_failure_bounds(TIMES)
    renewals = lam * mu * TIMES / s + lam**2 / s**2 * -np.expm1(-s * TIMES)
    down = lam / s * -np.expm1(-s * TIMES)
    # (An exponential unit's curve is its closed form: exact, where the
    # renewal grid's count was up to 6.3e-8 off, 9.4e-7 of it at t = 1.)
    np.testing.assert_allclose(
        bounds.expected_failures, renewals, rtol=1e-12, atol=0.0
    )
    np.testing.assert_allclose(
        bounds.lower, np.clip(1.0 - renewals, 0.0, 1.0), atol=1e-12
    )
    np.testing.assert_allclose(bounds.upper, 1.0 - down, atol=1e-12)
    exact = np.exp(-lam * TIMES)
    assert np.all(bounds.lower <= exact + W_RTOL)
    assert np.all(exact <= bounds.upper)
    # The mean's bound: the integral of 1 - M(t) to where M reaches 1.
    end = _root(
        lambda t: lam * mu * t / s + lam**2 / s**2 * -math.expm1(-s * t) - 1.0
    )
    integral = (
        end
        - lam * mu * end**2 / (2 * s)
        - lam**2 / s**2 * (end + math.expm1(-s * end) / s)
    )
    assert rbd.mean_time_to_first_failure_bound() == pytest.approx(
        integral, rel=1e-6
    )


def _root(f, low=0.0, high=1e6):
    for _ in range(200):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if f(middle) < 0.0 else (low, middle)
    return 0.5 * (low + high)


def within(bounds, simulated, samples):
    """The simulated reliability in the bracket, within four standard
    errors."""
    p = np.clip(simulated, 1.0 / samples, 1.0 - 1.0 / samples)
    error = 4.0 * np.sqrt(p * (1.0 - p) / samples)
    return bool(
        np.all(bounds.lower <= simulated + error)
        and np.all(simulated <= bounds.upper + error)
    )


def test_a_weibull_pair_brackets_its_simulated_first_failure():
    rbd = RepairableRBD(PAIR, {n: unit(W([1000.0, 2.0])) for n in "ab"})
    x = np.array([200.0, 1000.0, 3000.0])
    bounds = rbd.first_failure_bounds(x)
    numerical = rbd.first_failure_sf(x)
    assert np.all(bounds.lower <= numerical + 1e-3 * (1.0 - numerical))
    assert np.all(numerical <= bounds.upper)
    simulated = rbd.first_failure_sf(
        x, method="simulate", mc_samples=20_000, seed=11
    )
    assert within(bounds, simulated, 20_000)
    # Tight while the expected failures are small.
    assert bounds.upper[0] - bounds.lower[0] < 1e-3
    assert rbd.mean_time_to_first_failure_bound() > 0.0


def test_from_a_state():
    rbd = RepairableRBD(PAIR, {n: unit() for n in "ab"})
    state = {"a": NodeState(alive=False)}
    bounds = rbd.first_failure_bounds(TIMES, state=state)
    exact = rbd.first_failure_sf(TIMES, state=state)
    assert np.all(bounds.lower <= exact + W_RTOL)
    assert np.all(exact <= bounds.upper + Q_ATOL)
    assert rbd.mean_time_to_first_failure_bound(
        state=state
    ) <= rbd.mean_time_to_first_failure(state=state)
    # Worse than from new.
    assert (
        rbd.mean_time_to_first_failure_bound(state=state)
        < rbd.mean_time_to_first_failure_bound()
    )
    # Down at the start: failed already.
    both = {"a": NodeState(alive=False), "b": NodeState(alive=False)}
    down = rbd.first_failure_bounds(TIMES, state=both)
    assert down.lower.tolist() == [0.0] * TIMES.size
    assert down.upper.tolist() == [0.0] * TIMES.size
    assert rbd.mean_time_to_first_failure_bound(state=both) == 0.0


def dead_on_arrival(lam, mu, dead):
    """A unit that fails at lam and is mended at mu, a share ``dead`` of
    those put in dead on arrival: Q' = lam (1 - Q) - mu (1 - dead) Q from
    Q(0) = dead, and its failures W' = lam (1 - Q) + mu dead Q from W = dead
    just after 0. W, and the area under it to a time."""
    s = lam + mu * (1 - dead)
    rate = lam + (mu * dead - lam) * lam / s
    first = (mu * dead - lam) * (dead - lam / s) / s

    def failures(t):
        return dead + rate * t - first * np.expm1(-s * t)

    def area(t):
        return dead * t + rate * t**2 / 2 + first * (t + np.expm1(-s * t) / s)

    return failures, area


@pytest.mark.parametrize("dead", [0.05, 0.3, 0.6])
def test_a_unit_dead_on_arrival_fails_once_at_0(dead):
    failures, _ = dead_on_arrival(0.001, 0.05, dead)
    rbd = RepairableRBD(ONE, {"a": unit(E([0.001], f0=dead), E([0.05]))})
    bounds = rbd.first_failure_bounds(TIMES)
    right = np.maximum(1.0 - failures(TIMES), 0.0)
    np.testing.assert_allclose(bounds.lower, right, atol=1e-7)
    assert np.all(bounds.lower <= (1 - dead) * np.exp(-TIMES / 1000) + 1e-12)
    # In line with another, both start with that chance.
    two = [("s", "a"), ("a", "b"), ("b", "t")]
    line = RepairableRBD(two, {n: unit(E([0.001], f0=dead)) for n in "ab"})
    assert line.first_failure_bounds(0.0).lower == pytest.approx(
        (1 - dead) ** 2, rel=1e-12
    )


def test_the_mean_s_bound_of_a_unit_dead_on_arrival():
    # (More than half the time, where counting them twice left nothing.)
    failures, area = dead_on_arrival(0.001, 0.05, 0.6)
    rbd = RepairableRBD(ONE, {"a": unit(E([0.001], f0=0.6), E([0.05]))})
    end = brentq(lambda t: failures(t) - 1.0, 0.0, 1e6)
    bound = rbd.mean_time_to_first_failure_bound()
    assert bound == pytest.approx(end - area(end), rel=1e-6)
    # (The exact one: those not dead on arrival, for a mean life.)
    mean = rbd.mean_time_to_first_failure()
    assert mean == pytest.approx(0.4 * 1000, rel=1e-12)
    assert bound < mean


def test_a_unit_mended_at_once_may_fail_at_0():
    # Dead with chance f, and each that takes its place: f / (1 - f) failures
    # at 0, where it is up again. The first failure has happened with chance
    # f; and half of them dead, one failure is expected there.
    rbd = RepairableRBD(ONE, {"a": unit(E([0.01], f0=0.2), "instant")})
    bounds = rbd.first_failure_bounds([0.0, 10.0])
    assert bounds.lower[0] == pytest.approx(0.75, rel=1e-12)
    assert bounds.lower[1] < bounds.lower[0] < 0.8 < bounds.upper[0]
    half = RepairableRBD(ONE, {"a": unit(E([0.01], f0=0.5), "instant")})
    assert half.first_failure_bounds(0.0).lower == 0.0
    assert half.mean_time_to_first_failure_bound() == 0.0


def test_a_stop_due_at_the_start_is_no_failure():
    # Taken down at 0 for a replacement that takes as long as a repair:
    # Q(0) = 1, and its failures only once it is back.
    lam, mu = 0.01, 0.1
    s = lam + mu
    task = {"policy": "block", "interval": 100.0, "duration": E([mu])}
    rbd = RepairableRBD(ONE, {"a": unit(E([lam]), E([mu]), preventive=task)})
    now = {"a": NodeState(age=100.0, since_scheduled=100.0)}
    t = np.array([0.0, 1.0, 10.0, 90.0])
    bounds = rbd.first_failure_bounds(t, state=now)
    assert bounds.unavailability[0] == 1.0
    failures = lam * mu / s * (t + np.expm1(-s * t) / s)
    np.testing.assert_allclose(bounds.lower, 1.0 - failures, atol=1e-7)
    # One that is down for it already has not started.
    begun = {"a": NodeState(alive=False)}
    assert rbd.first_failure_bounds(t, state=begun).lower.tolist() == [0.0] * 4


def test_started_stationary():
    rbd = RepairableRBD(PAIR, {n: unit() for n in "ab"})
    bounds = rbd.first_failure_bounds(TIMES, state="stationary")
    exact = rbd.first_failure_sf(TIMES, state="stationary")
    assert np.all(bounds.lower <= exact + W_RTOL)
    assert np.all(exact <= bounds.upper + Q_ATOL)


def test_tested_units_bracket_their_simulated_first_failure():
    # Hidden failures found by tests every 100 hours, repaired at once.
    tested = unit(W([1000.0, 1.5]), "instant", inspection={"interval": 100.0})
    rbd = RepairableRBD(PAIR, {n: tested for n in "ab"})
    x = np.array([150.0, 500.0, 1500.0])
    bounds = rbd.first_failure_bounds(x)
    assert not bounds.planned_outages
    simulated = rbd.first_failure_sf(
        x, method="simulate", mc_samples=10_000, seed=12
    )
    assert within(bounds, simulated, 10_000)


def test_a_common_cause_group_brackets_its_simulated_first_failure():
    rbd = RepairableRBD(
        PAIR,
        {n: unit(E([0.002]), E([0.5])) for n in "ab"},
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1))],
    )
    x = np.array([100.0, 1000.0, 3000.0])
    bounds = rbd.first_failure_bounds(x)
    exact = rbd.first_failure_sf(x)
    assert np.all(bounds.lower <= exact + W_RTOL)
    assert np.all(exact <= bounds.upper + Q_ATOL)
    simulated = rbd.first_failure_sf(
        x, method="simulate", mc_samples=10_000, seed=13
    )
    assert within(bounds, simulated, 10_000)


def test_planned_outages_leave_no_upper_bound():
    # A test that takes time takes the system down without a failure.
    timed = unit(
        W([1000.0, 1.5]),
        "instant",
        inspection={"interval": 100.0, "duration": E([2.0])},
    )
    rbd = RepairableRBD(ONE, {"a": timed})
    bounds = rbd.first_failure_bounds([50.0, 500.0])
    assert bounds.planned_outages
    assert bounds.upper.tolist() == [1.0, 1.0]
    assert np.all(bounds.unavailability > 0.0)
    assert np.all(bounds.lower < 1.0)


def test_the_upper_bound_never_rises():
    # The unavailability of an exponential pair overshoots nothing, but a
    # Weibull unit's rises and falls: the bound keeps the highest so far.
    rbd = RepairableRBD(ONE, {"a": unit(W([100.0, 5.0]), E([0.05]))})
    x = np.linspace(0.0, 400.0, 81)
    bounds = rbd.first_failure_bounds(x[::-1])
    upper = bounds.upper[::-1]
    assert np.all(np.diff(upper) <= 0.0)
    assert np.all(upper <= 1.0 - bounds.unavailability[::-1] + 1e-15)


def test_where_the_expected_events_refuse_so_do_the_bounds():
    for name, rbd in repairable_kinds().items():
        report = rbd.analysis_routes()
        if report["expected_events"].route == routes.REFUSED:
            break
    else:
        pytest.skip("no catalogue diagram refuses the expected events")
    with pytest.raises((NotImplementedError, ValueError)) as error:
        rbd.expected_events(10.0)
    with pytest.raises(type(error.value)) as again:
        rbd.first_failure_bounds(10.0)
    assert str(again.value) == str(error.value), name


def test_a_scalar_time_and_json():
    rbd = RepairableRBD(PAIR, {n: unit() for n in "ab"})
    bounds = rbd.first_failure_bounds(100.0)
    assert isinstance(bounds, FirstFailureBounds)
    assert isinstance(bounds.lower, float) and isinstance(bounds.upper, float)
    out = json.loads(json.dumps(bounds.to_dict()))
    assert set(out) == {
        "time",
        "lower",
        "upper",
        "expected_failures",
        "unavailability",
        "planned_outages",
    }
    assert rbd.first_failure_bounds([[10.0, 20.0]]).lower.shape == (1, 2)
    with pytest.raises(ValueError, match="non-negative"):
        rbd.first_failure_bounds(-1.0)


def test_a_system_that_never_fails_has_an_infinite_mean_bound():
    rbd = RepairableRBD(
        PAIR,
        {n: unit(repair=surv.ExactEventTime.from_params([0.0])) for n in "ab"},
    )
    # Instant repairs of a pair: the system never goes down.
    assert rbd.mean_time_to_first_failure_bound() == math.inf


@pytest.mark.parametrize("tested", [False, True])
def test_the_mean_of_the_bound_where_some_units_never_fail(tested):
    # Three in ten never fail, so a component fails 0.7 / 0.3 times in all:
    # alone, the first of them ends the bound; beside another, the pair has
    # had all its failures long before one is expected.
    life = surv.Weibull.from_params([500.0, 1.5], lfp_p=0.7)
    fast = surv.Exponential.from_params([0.05])
    unit = {"reliability": life, "repairability": fast}
    if tested:
        unit = {
            "reliability": life,
            "repairability": "instant",
            "inspection": {"interval": 100.0},
        }
    other = {
        "reliability": surv.Exponential.from_params([0.002]),
        "repairability": fast,
    }
    pair = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": unit, "b": other},
    )
    assert pair.expected_events(1e6).system_failures < 0.4
    aged = NodeState(age=300.0, since_scheduled=0.0 if tested else None)
    for state in (None, {"a": aged}):
        assert pair.mean_time_to_first_failure_bound(state=state) == math.inf

    alone = RepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
    # Nothing has failed yet at first, which is not the end of it.
    times = np.linspace(0.0, 1500.0, 1501)
    left = 1.0 - alone.expected_events(times).system_failures
    assert left[-1] < 0.0
    assert alone.mean_time_to_first_failure_bound() == pytest.approx(
        trapezoid(np.maximum(left, 0.0), times), rel=1e-4
    )


def test_a_standby_pair_s_mean_bound_where_some_units_never_fail():
    # Its group's failures level off at a chance under 1, and how many more
    # are to come is not known: it says so, and what to ask.
    pair = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": W([500.0, 1.5], lfp_p=0.7),
                "repairability": E([0.05]),
                "standby": {"units": 2, "k": 1},
            }
        },
    )
    route = pair.analysis_routes()["mean_time_to_first_failure_bound"]
    assert "first_failure_bounds(t)" in route.may_refuse
    with pytest.raises(NotImplementedError, match="levelled off at 0.017"):
        pair.mean_time_to_first_failure_bound()
    assert pair.first_failure_bounds(1e5).lower > 0.98


def test_the_mean_s_bound_works_each_curve_out_once(monkeypatch):
    # The time at which the bound reaches 0 and the area under it are both
    # read from the curves to the last time that it was looked for at.
    built, node_curve = [], _curves._node_curve

    def counted(rbd, node, component, horizon, *args):
        built.append((node, horizon))
        return node_curve(rbd, node, component, horizon, *args)

    monkeypatch.setattr(_curves, "_node_curve", counted)
    a, b = (unit(W([m, 1.7]), W([5.0, 1.5])) for m in (1000.0, 1300.0))
    rbd = RepairableRBD(PAIR, {"a": a, "b": b})
    mean = rbd.mean_time_to_first_failure_bound()
    assert len(built) == len(set(built)) < 40
    times = np.linspace(0.0, 2.0 * mean, 4001)
    left = np.maximum(rbd.first_failure_bounds(times).lower, 0.0)
    assert mean == pytest.approx(trapezoid(left, times), rel=1e-3)
