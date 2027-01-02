"""Hidden failures whose tests or repairs take time, or whose tests miss
them, for any life (#159): the cycle from one test that finds a failure to
the next, followed test by test on a grid (``_hidden_tests``), or the chain
of an exponential life's states from test to test. Checked against the sums
of #144 and the closed forms where tests and repairs take no time, the walk
against the chain for an exponential life, the long run against the values
from new once they settle, and everything against the simulation."""

import math
import warnings

import numpy as np
import pytest
import surpyval as surv
from scipy import stats
from scipy.integrate import quad
from scipy.linalg import expm

from repyability import (
    BetaFactor,
    CCFGroup,
    NodeState,
    RepairableRBD,
)
from repyability.rbd import _hidden_life
from repyability.rbd import _hidden_tests as ht
from repyability.rbd import _long_run, _requirements, routes
from repyability.rbd._point_availability import (
    InspectionCurve,
    PartialTestCurve,
)

W, E, LN, X = (
    surv.Weibull.from_params,
    surv.Exponential.from_params,
    surv.LogNormal.from_params,
    surv.ExactEventTime.from_params,
)
INSTANT = X([0.0])
SINGLE = [("s", "c"), ("c", "t")]


def hidden(life, repair, duration=None, interval=1.0, **inspection):
    spec = {"interval": interval, "cost": 1.0, **inspection}
    if duration is not None:
        spec["duration"] = duration
    return {
        "reliability": life,
        "repairability": repair,
        "inspection": spec,
        "replace_cost": 1.0,
    }


def single(spec) -> RepairableRBD:
    return RepairableRBD(SINGLE, {"c": spec})


# -- where tests and repairs take no time ------------------------------------


def test_the_cycle_walk_is_the_sums_over_the_test_intervals():
    life = W([6.0, 2.5])
    unit = ht.TestedUnit(life, INSTANT, None, 1.0)
    sums = _hidden_life.TestedLife(life, 1.0)
    long_run = unit.long_run
    assert long_run.availability == pytest.approx(sums.availability, abs=1e-12)
    assert long_run.unavailability == pytest.approx(
        sums.unavailability, rel=1e-10
    )
    assert long_run.failures == pytest.approx(sums.failures, rel=1e-12)
    phase = np.linspace(0.0, 1.0, 11)
    np.testing.assert_allclose(
        long_run.profile(phase)[0], sums.profile(phase)[0], atol=1e-10
    )
    # Away from the tests themselves (where the sums place a time a
    # rounding before its test, as the simulation does not).
    x = np.linspace(0.0, 40.0, 4001) + 1e-7
    for curve, reference in (
        (unit.curve(40.0, 0.4, 0), _hidden_life.TestedLifeCurve(sums, 0.4)),
        (unit.curve(np.inf, 0.4, 0), _hidden_life.TestedLifeCurve(sums, 0.4)),
        (
            unit.curve(40.0, -0.3, 1, ("stationary",)),
            _hidden_life.TestedLifeSteady(sums, 0.3),
        ),
    ):
        np.testing.assert_allclose(curve.at(x), reference.at(x), atol=1e-10)
        ours, theirs = curve.events(x), reference.events(x)
        for key in ("failures", "corrective", "inspections"):
            np.testing.assert_allclose(ours[key], theirs[key], atol=1e-10)
    # Up at age 3, known up at its last test 0.3 before 0.
    known = 3.0 - 0.3

    def initial(t):
        return life.sf(3.0 + np.asarray(t)) / life.sf(known)

    def initial_down(t):
        failed = life.ff(3.0 + np.asarray(t)) - life.ff(known)
        return np.clip(failed / life.sf(known), 0.0, 1.0)

    curve = unit.curve(40.0, -0.3, 1, ("alive", 3.0, 0.3))
    reference = _hidden_life.TestedLifeCurve(sums, 0.7, initial, initial_down)
    np.testing.assert_allclose(curve.at(x), reference.at(x), atol=1e-10)
    ours, theirs = curve.events(x), reference.events(x)
    for key in ("failures", "corrective", "inspections"):
        np.testing.assert_allclose(ours[key], theirs[key], atol=1e-10)


@pytest.mark.parametrize("walk", [False, True], ids=["chain", "walk"])
def test_an_exponential_life_takes_the_closed_forms(walk):
    rate, T = 0.3, 1.0
    life = E([rate])
    kw = {} if walk else {"rate": rate}
    full = ht.TestedUnit(life, INSTANT, None, T, **kw)
    exact = -math.expm1(-rate * T) / (rate * T)
    assert full.long_run.availability == pytest.approx(exact, rel=1e-8)
    x = np.linspace(0.0, 20.0, 2001) + 1e-7
    curve = full.curve(20.0, 0.4, 0)
    reference = InspectionCurve(rate, T, T - 0.4, 0.0)
    np.testing.assert_allclose(curve.at(x), reference.at(x), atol=1e-10)
    # Tests that miss: rho ** k exp(-rate u), k tests since a full one.
    c, per = 0.6, 3
    partial = ht.TestedUnit(life, INSTANT, None, T, c, per, **kw)
    kept = math.log1p(-(1 - c) * -math.expm1(-rate * T))
    exact = -math.expm1(per * kept) / ((1 - c) * rate * per * T)
    assert partial.long_run.availability == pytest.approx(exact, rel=1e-8)
    for base, k0, offset in ((0.4, 0, 0.4), (0.0, 1, 0.0)):
        curve = partial.curve(20.0, base, k0)
        reference = PartialTestCurve(rate, T, offset, c, per)
        np.testing.assert_allclose(curve.at(x), reference.at(x), atol=1e-10)
        ours, theirs = curve.events(x), reference.events(x)
        for key in ("failures", "corrective", "inspections"):
            np.testing.assert_allclose(ours[key], theirs[key], atol=1e-10)


def test_a_fixed_test_and_an_instant_repair_in_closed_form():
    # Every unit is new when its test is over: up exp(-rate (s - D)).
    rate, T, D = 0.05, 1.0, 0.1
    unit = ht.TestedUnit(E([rate]), INSTANT, X([D]), T, rate=rate)
    kept = math.exp(-rate * (T - D))
    long_run = unit.long_run
    assert long_run.availability == pytest.approx(
        (1 - kept) / (rate * T), rel=1e-8
    )
    assert long_run.failures == pytest.approx((1 - kept) / T, rel=1e-12)
    assert long_run.planned == pytest.approx(kept / T, rel=1e-12)
    s = np.array([0.05, 0.1, 0.5, 0.99])
    up = np.where(s >= D, np.exp(-rate * (s - D)), 0.0)
    np.testing.assert_allclose(long_run.profile(s)[0], up, atol=1e-12)


# -- the walk, the chain and the long run -------------------------------------


@pytest.mark.parametrize(
    "repair, duration",
    [
        (E([20.0]), X([0.02])),
        (X([0.3]), None),
        (LN([np.log(0.1), 0.5]), E([50.0])),
        (X([1.65]), X([0.05])),
    ],
    ids=["fixed test", "fixed repair", "both spread", "repair over a test"],
)
@pytest.mark.parametrize("coverage, per", [(1.0, 1), (0.7, 3)])
def test_the_walk_is_the_chain(repair, duration, coverage, per):
    rate = 0.05
    args = (E([rate]), repair, duration, 1.0, coverage, per)
    chain = ht.TestedUnit(*args, rate=rate).long_run
    walk = ht.TestedUnit(*args).long_run
    for name in (
        "availability",
        "unavailability",
        "failures",
        "inspections",
        "planned",
        "corrective",
    ):
        assert getattr(walk, name) == pytest.approx(
            getattr(chain, name), rel=1e-11, abs=1e-14
        )
    phase = np.linspace(0.0, per * 1.0, 61)[:-1] + 0.0123
    for ours, theirs in zip(walk.profile(phase), chain.profile(phase)):
        np.testing.assert_allclose(ours, theirs, atol=1e-12)
    # Up and down add up, each worked out in its own right.
    up, down = chain.profile(phase)
    np.testing.assert_allclose(up + down, 1.0, atol=1e-12)


@pytest.mark.parametrize(
    "spec",
    [
        dict(
            life=W([3.0, 1.5]),
            repair=X([0.4]),
            test=E([30.0]),
            coverage=0.5,
            per=3,
        ),
        dict(
            life=W([4.0, 2.0]), repair=LN([np.log(0.2), 0.6]), test=X([0.05])
        ),
        dict(life=W([20.0, 4.0]), repair=X([0.1]), test=X([0.02])),
        dict(
            life=E([0.3]),
            repair=LN([np.log(0.3), 0.5]),
            test=LN([np.log(0.05), 0.3]),
            coverage=0.6,
            per=2,
            rate=0.3,
        ),
    ],
    ids=["missing", "timed", "wearing out", "exponential, missing"],
)
def test_from_new_it_settles_into_its_long_run(spec):
    unit = ht.TestedUnit(interval=1.0, **spec)
    long_run = unit.long_run
    for base, k0 in ((0.3, 0), (0.0, 1)):
        curve = unit.curve(np.inf, base, k0)
        assert curve.settled and curve.period == long_run.period
        ends = np.array([curve.settle, curve.settle + curve.period])
        events = curve.events(ends)
        for key, rate in (
            ("failures", long_run.failures),
            ("inspections", long_run.inspections),
            ("planned", long_run.planned),
            ("corrective", long_run.corrective),
        ):
            assert np.diff(events[key])[0] / curve.period == pytest.approx(
                rate, rel=1e-10, abs=1e-14
            )


@pytest.mark.parametrize("nudge", [0.0, 2e-15, 1e-14])
def test_it_settles_with_its_long_run_a_few_roundings_off(monkeypatch, nudge):
    # The state iterated from new comes within a few roundings of the
    # stationary one, how few depending on the platform's arithmetic: a bound
    # at the rounding was never met on Python 3.12's, and the curve refused.
    def unit():
        return ht.TestedUnit(
            interval=1.0,
            life=E([0.3]),
            repair=LN([np.log(0.3), 0.5]),
            test=LN([np.log(0.05), 0.3]),
            coverage=0.6,
            per=2,
            rate=0.3,
        )

    exact = unit().curve(np.inf, 0.0, 1)
    stationary = ht._Chain.stationary
    monkeypatch.setattr(
        ht._Chain, "stationary", lambda chain: stationary(chain) + nudge
    )
    curve = unit().curve(np.inf, 0.0, 1)
    assert curve.settled and curve.settle == exact.settle
    x = np.linspace(0.0, 2 * curve.settle, 201)
    assert np.allclose(curve.at(x), exact.at(x), rtol=0.0, atol=1e-11)


CASES = {
    "timed, offset": (
        hidden(W([4.0, 2.0]), LN([np.log(0.2), 0.6]), X([0.05]), offset=0.3),
        None,
    ),
    "missing": (
        hidden(
            W([3.0, 1.5]), X([0.4]), E([30.0]), coverage=0.5, full_test=3.0
        ),
        None,
    ),
    "in a repair": (
        hidden(W([4.0, 2.0]), E([5.0]), X([0.05])),
        NodeState(alive=False, down_for=0.1, since_scheduled=0.6),
    ),
    "up at an age": (
        hidden(W([4.0, 2.0]), E([5.0]), X([0.05])),
        NodeState(age=2.0, since_scheduled=0.4),
    ),
    "exponential, missing": (
        hidden(
            E([0.3]),
            LN([np.log(0.3), 0.5]),
            LN([np.log(0.05), 0.3]),
            offset=0.5,
            coverage=0.6,
            full_test=2.0,
        ),
        None,
    ),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_against_the_simulation(name):
    spec, state = CASES[name]
    rbd = single(spec)
    kw = {} if state is None else {"state": {"c": state}}
    horizon, n = 10.0, 8_000
    mission = float(np.ravel(rbd.mission_availability(horizon, **kw))[0])
    events = rbd.expected_events(horizon, **kw)
    simulated = rbd.availability(
        horizon, mc_samples=n, seed=7, control_variate=False, **kw
    )
    up = np.asarray(simulated.uptimes, dtype=float).ravel() / horizon
    assert mission == pytest.approx(up.mean(), abs=4 * up.std() / np.sqrt(n))
    failures = float(np.ravel(events.system_failures)[0])
    counted = simulated.system_failures / n
    assert failures == pytest.approx(counted, abs=4 * np.sqrt(failures / n))
    planned = float(np.ravel(events.system_planned_outages)[0])
    counted = simulated.system_planned_outages / n
    assert planned == pytest.approx(counted, abs=4 * np.sqrt(planned / n))
    cost = simulated.cost.by_category
    tests = float(np.ravel(events.node_inspections["c"])[0])
    assert tests == pytest.approx(np.mean(cost["inspection"]), abs=0.02)
    found = float(np.ravel(events.node_corrective["c"])[0])
    assert found == pytest.approx(
        np.mean(cost["replace"]), abs=4 * np.sqrt(found / n)
    )


def test_spares_with_tests_that_take_time():
    rbd = single(hidden(W([4.0, 2.0]), LN([np.log(0.2), 0.6]), X([0.05])))
    exact = rbd.spares_demand(10.0)["c"]
    simulated = rbd.spares_demand(
        10.0, method="simulate", mc_samples=8_000, seed=3
    )["c"]
    assert exact.mean == pytest.approx(simulated.mean, abs=0.05)
    np.testing.assert_allclose(
        exact.probabilities[:5], simulated.probabilities[:5], atol=0.02
    )
    rbd.spares_stock(2.0, stockout_probability=0.05)
    # Tests that miss: where a cycle ends depends on where it began, between
    # the full tests (a Markov renewal process over those places).
    missing = single(
        hidden(W([3.0, 1.5]), X([0.4]), coverage=0.5, full_test=3.0)
    )
    exact = missing.spares_demand(10.0)["c"]
    simulated = missing.spares_demand(
        10.0, method="simulate", mc_samples=8_000, seed=3
    )["c"]
    assert exact.mean == pytest.approx(simulated.mean, abs=0.05)
    np.testing.assert_allclose(
        exact.probabilities[:5], simulated.probabilities[:5], atol=0.02
    )
    missing.spares_stock(2.0, stockout_probability=0.05)


# -- systems ----------------------------------------------------------------


def valve(offset=0.0):
    return hidden(
        E([2e-6]),
        LN([np.log(24), 0.5]),
        W([4, 3]),
        interval=8760.0,
        offset=offset,
    )


def test_tests_at_once_take_the_function_off_line():
    pair = [("s", "v1"), ("s", "v2"), ("v1", "t"), ("v2", "t")]
    both = RepairableRBD(pair, {"v1": valve(), "v2": valve()})
    apart = RepairableRBD(pair, {"v1": valve(), "v2": valve(4380.0)})
    # A valve is up s after a test with probability u(s), the sum over its
    # test (or its test and repair) being over by v of exp(-rate (s - v)):
    # the mean of (1 - u)^2, and of one u against the other half an
    # interval on, summed by quadrature on their own.
    assert both.mean_unavailability() == pytest.approx(4.2805287e-4, rel=1e-7)
    assert apart.mean_unavailability() == pytest.approx(7.1193477e-5, rel=1e-7)
    # Each test of both takes the function down, unless one is failed.
    planned = _long_run._outage_frequencies(both)[1] * 8760.0
    assert planned == pytest.approx(0.9997, abs=1e-4)
    assert _long_run._outage_frequencies(apart)[1] * 8760.0 < 0.02


@pytest.mark.parametrize("scale", [1.0, 0.7, 24.0])
def test_a_unit_is_not_up_at_all_as_its_test_starts(scale):
    # However the date comes to be written: at it, whatever worked is off line.
    wears = surv.Gamma.from_params([3.0, 1 / (300.0 * scale)])
    spec = {
        "reliability": wears,
        "repairability": E([1 / (30.0 * scale)]),
        "inspection": {
            "interval": 500.0 * scale,
            "duration": E([1 / (6.0 * scale)]),
        },
    }
    rbd = RepairableRBD([("s", "a"), ("a", "t")], {"a": spec})
    dates = 500.0 * scale * np.arange(1, 9)
    np.testing.assert_array_equal(rbd.point_availability(dates[:1]), 0.0)
    # Later, but for units in a repair that has gone on past the next test.
    before = rbd.point_availability(dates[1:] * (1 - 1e-9))
    assert np.all(rbd.point_availability(dates[1:]) < 1e-6 * before)


def test_a_system_s_long_run_is_its_settled_values():
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")],
        {
            "a": hidden(W([4.0, 2.0]), LN([np.log(0.2), 0.6]), X([0.05])),
            "b": hidden(
                W([4.0, 2.0]), LN([np.log(0.2), 0.6]), X([0.05]), offset=0.5
            ),
            "c": hidden(
                E([0.05]), X([0.1]), E([40.0]), coverage=0.6, full_test=2.0
            ),
        },
    )
    availability = rbd.mean_availability()
    assert availability + rbd.mean_unavailability() == pytest.approx(
        1.0, abs=1e-12
    )
    failures, planned = _long_run._outage_frequencies(rbd)
    ends = np.array([60.0, 80.0])
    mission = np.ravel(rbd.mission_availability(ends))
    late = (mission[1] * ends[1] - mission[0] * ends[0]) / 20.0
    assert late == pytest.approx(availability, abs=1e-10)
    events = rbd.expected_events(ends)
    assert np.diff(np.ravel(events.system_failures))[0] / 20.0 == (
        pytest.approx(failures, rel=1e-9)
    )
    assert np.diff(np.ravel(events.system_planned_outages))[0] / 20.0 == (
        pytest.approx(planned, rel=1e-9)
    )
    cost = np.ravel(rbd.expected_cost(ends).total)
    assert (cost[1] - cost[0]) / 20.0 == pytest.approx(
        rbd.expected_cost_rate(), rel=1e-8
    )


def test_the_interval_is_chosen():
    spec = hidden(W([50.0, 1.8]), X([0.02]), X([0.01]), cost=20.0)
    spec.update(replace_cost=300.0, downtime_cost=2000.0)
    rbd = single(spec)
    plan = rbd.optimal_inspection_intervals()
    best = plan.intervals["c"]
    for interval in (0.8 * best, 1.25 * best):
        worse = rbd.with_intervals({"c": interval}).expected_cost_rate()
        assert worse > plan.cost_rate
    chosen = rbd.optimal_inspection_intervals(allowed=[0.5, 1.0, 2.0])
    assert chosen.intervals == {"c": 1.0}


# -- what stays simulated ----------------------------------------------------


def test_what_stays_simulated():
    # A test that can last as long as its interval.
    slow = single(hidden(W([4.0, 2.0]), INSTANT, E([0.5])))
    route = slow.analysis_routes()["mean_availability"]
    assert route.route == routes.REFUSED
    with pytest.raises(NotImplementedError) as error:
        slow.mean_availability()
    assert str(error.value) == route.reason
    assert "within its test interval" in route.reason
    # A common-cause group's chain takes its members' tests of a fixed
    # length too (#220): with no shared cause, as the members' own models.
    pair = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
    member = hidden(E([0.01]), INSTANT, X([0.1]), interval=10.0)
    grouped = RepairableRBD(
        pair,
        {"a": member, "b": member},
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.0))],
    )
    plain = RepairableRBD(pair, {"a": member, "b": member})
    assert grouped.mean_availability() == pytest.approx(
        plain.mean_availability(), rel=1e-6
    )


def test_the_routes():
    rbd = single(hidden(W([4.0, 2.0]), E([5.0]), X([0.05])))
    report = rbd.analysis_routes()
    for name in ("mean_availability", "node_availability"):
        assert report[name].route == routes.NUMERICAL
        assert "followed test by test" in report[name].reason
    for name in ("point_availability", "expected_events", "expected_cost"):
        assert report[name].route == routes.NUMERICAL
    assert report["spares_demand"].route == routes.NUMERICAL


# -- an exponential life's failures within a cell of the grid ---------------


@pytest.mark.parametrize("test_time", [None, 6.0])
def test_an_exponential_unit_fails_at_its_rate_while_it_is_up(test_time):
    # A repair of a few cells of the grid: the unit's availability bends
    # within them, and so do its failures. In the long run, with W working
    # at each test and K back from a repair by s after it (were the repair
    # to start at once), it is up with W e^(-rate u) + K mu (e^(-rate u) -
    # e^(-mu u)) / (mu - rate), u the time since the test was over.
    rate, mu, interval = 2e-5, 1.0 / 24.0, 8760.0
    test = None if test_time is None else X([test_time])
    unit = ht.TestedUnit(E([rate]), E([mu]), test, interval, rate=rate)
    long_run = unit.long_run
    rows, h = long_run.rows, unit.setup.h
    assert 2.0 * h < 1.0 / mu < 10.0 * h
    lags = np.arange(rows.coef.shape[1])
    back = float(rows.coef[0] @ np.exp(-mu * lags * interval))
    s = np.concatenate(
        [
            np.linspace(0.0, 40.0 * h, 1601),
            np.linspace(40.0 * h, interval, 3001),
        ]
    )
    u = np.maximum(s - (test_time or 0.0), 0.0)
    over = s >= (test_time or 0.0)
    exact = over * (
        rows.tested[0] * np.exp(-rate * u)
        + back * mu * (np.exp(-rate * u) - np.exp(-mu * u)) / (mu - rate)
    )
    # (Failures linear across each cell were 2.9e-7 off, and 1.7e-5 in
    # the cell the test ends in.)
    np.testing.assert_allclose(long_run.profile(s)[0], exact, atol=5e-9)
    np.testing.assert_allclose(
        long_run.intensity(s), rate * long_run.profile(s)[0], rtol=1e-13
    )


def test_units_down_in_the_same_repairs_fail_the_system_as_over_time():
    # Two units tested together, each in its repair just after a test
    # with the same chance: the system fails where one fails in the
    # other's repair, which bends within the grid's cells.
    spec = hidden(E([2e-5]), E([1.0 / 24.0]), interval=8760.0)
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": spec, "b": dict(spec)},
    )
    frequency = rbd.system_failure_frequency()
    ends = 8760.0 * np.array([40.0, 44.0])
    counted = np.diff(np.ravel(rbd.expected_failures(ends)))[0]
    # (5.7e-8 apart with the entries in a cell taken midway; 6.4e-10.)
    assert counted / (4.0 * 8760.0) == pytest.approx(frequency, rel=1e-8)


# -- any other life's failures within a cell of the grid ---------------------


def _weibull_series(eta, beta, interval, mean_repair, s):
    """A Weibull unit tested at once every ``interval`` and repaired in an
    exponential time, in the long run, written out: a unit found failed
    is back ``V`` after its test, is working at the ``k``-th test after
    with ``E R(k T - V)`` and has run for its mean life when it fails, so
    a cycle is ``N = 1 + sum_k E R(k T - V)`` tests long. ``s`` after a
    test it is up with ``sum_k E R(k T + s - V) / N`` (the units back by
    then) and failing at the rate ``sum_k E f(k T + s - V) / N``. The
    expectations are by Gauss-Laguerre quadrature, but the units back
    since the last test, whose ages start at 0: by adaptive quadrature,
    with the density's power of the age as a weight."""
    from scipy import integrate

    def survival(age):
        return np.exp(-((np.maximum(age, 0.0) / eta) ** beta))

    def density(age):
        return beta / eta * (age / eta) ** (beta - 1.0) * survival(age)

    nodes, weights = np.polynomial.laguerre.laggauss(80)
    back = mean_repair * nodes
    k = np.arange(1, int(40.0 ** (1.0 / beta) * eta / interval) + 4)

    def later(function, since):
        ages = k[:, None] * interval + since - back[None, :]
        return float((function(ages) @ weights).sum())

    tests = 1.0 + later(survival, 0.0)
    up, failing = [], []
    for since in s:

        def entered(age):
            return math.exp(-(since - age) / mean_repair) / mean_repair

        closing = [since * 2.0**-j for j in range(20, 0, -1)]
        first = integrate.quad(
            lambda age: float(survival(age)) * entered(age),
            0.0,
            since,
            points=closing,
            limit=400,
            epsabs=0.0,
            epsrel=1e-13,
        )[0]
        new = integrate.quad(
            lambda age: beta / eta**beta * float(survival(age)) * entered(age),
            0.0,
            since,
            weight="alg",
            wvar=(beta - 1.0, 0.0),
            limit=400,
            epsabs=0.0,
            epsrel=1e-13,
        )[0]
        up.append((first + later(survival, since)) / tests)
        failing.append((new + later(density, since)) / tests)
    mean_life = eta * math.gamma(1.0 + 1.0 / beta)
    return (
        mean_life / (tests * interval),
        1.0 / (tests * interval),
        np.array(up),
        np.array(failing),
    )


#: A Weibull life's scale and shape, and how near its rate of failing
#: comes within the first cells after a test (the rest is asked the same
#: of every shape).
WEIBULL = {
    "shape 3": (50000.0, 3.0, 1e-9),
    "shape 1.5": (50000.0, 1.5, 1e-7),
    "shape 0.8": (50000.0, 0.8, 2e-5),
    "shape 0.6": (20000.0, 0.6, 5e-4),
}


@pytest.mark.parametrize("name", sorted(WEIBULL))
def test_a_weibull_unit_in_its_repair_against_its_series(name):
    # A repair of a few cells of the grid, after which a new unit's
    # failures rise as its age to the life's shape: not a line across a
    # cell, for a shape below 1 least of all. (As lines across the cells,
    # with the new units at the grid's points: the profile 1.0e-6 off for
    # a shape of 0.8 and 3.2e-5 for 0.6, the unavailability 5.8e-8 and
    # 9.2e-7, the rate of failing 8% and 56%.)
    eta, beta, near = WEIBULL[name]
    interval, mean_repair = 8760.0, 24.0
    unit = ht.TestedUnit(
        W([eta, beta]), E([1.0 / mean_repair]), None, interval
    )
    long_run, h = unit.long_run, unit.setup.h
    assert 2.0 * h < mean_repair < 10.0 * h
    s = np.array(
        [0.3, 1.0, 3.3, h, 1.5 * h, 7.77, 2.0 * h, 25.0, 60.0]
        + [16.0 * h, 16.4 * h, 32.0 * h, 33.3 * h, 200.0, 4000.0, 8000.0]
    )
    availability, failures, up, failing = _weibull_series(
        eta, beta, interval, mean_repair, s
    )
    assert long_run.availability == pytest.approx(availability, rel=1e-10)
    assert long_run.unavailability == pytest.approx(
        1.0 - availability, rel=1e-9
    )
    assert long_run.failures == pytest.approx(failures, rel=1e-11)
    np.testing.assert_allclose(long_run.profile(s)[0], up, atol=5e-9)
    np.testing.assert_allclose(long_run.intensity(s), failing, rtol=near)


@pytest.mark.parametrize("name", ["shape 1.5", "shape 0.8", "shape 0.6"])
def test_a_pair_of_weibull_units_fails_as_their_series(name):
    # Two units tested together: the system fails where one fails with
    # the other down, hidden or in its repair, so its failures weigh one's
    # rate of failing by the other's downtime, both of which bend within
    # the first cells after a test. (As lines across the cells: 6.9e-8
    # off for a shape of 1.5, 1.1e-6 for 0.8 and 1.1e-4 for 0.6.)
    eta, beta, _ = WEIBULL[name]
    interval, mean_repair = 8760.0, 24.0
    points, shares = np.polynomial.legendre.leggauss(12)
    edges = np.concatenate(
        [
            [0.0],
            mean_repair * 2.0 ** np.arange(-30.0, 1.0),
            mean_repair * np.arange(2, 41),
            np.linspace(40.0 * mean_repair, interval, 41)[1:],
        ]
    )
    middle, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * np.diff(edges)
    s = (middle[:, None] + half[:, None] * points[None, :]).ravel()
    weights = (half[:, None] * shares[None, :]).ravel()
    _, _, up, failing = _weibull_series(eta, beta, interval, mean_repair, s)
    frequency = 2.0 * float(weights @ (failing * (1.0 - up))) / interval
    unavailability = float(weights @ (1.0 - up) ** 2) / interval
    spec = hidden(W([eta, beta]), E([1.0 / mean_repair]), interval=interval)
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": spec, "b": dict(spec)},
    )
    bound = 2e-8 if beta < 0.7 else 1e-9
    assert rbd.system_failure_frequency() == pytest.approx(
        frequency, rel=bound
    )
    assert rbd.mean_unavailability() == pytest.approx(
        unavailability, rel=1e-10
    )


@pytest.mark.parametrize("beta", [0.6, 0.8, 1.5, 3.0])
def test_a_weibull_unit_back_at_a_fixed_time_in_closed_form(beta):
    # Back in service a fixed time after the test that finds it failed,
    # a unit is of an exact age at every test after: working at the k-th
    # with R(k T - r), and so a cycle of N = 1 + sum_k R(k T - r) tests,
    # in which it runs for its mean life. The time is not on the grid.
    eta, interval, repair = 50000.0, 8760.0, 24.0
    unit = ht.TestedUnit(W([eta, beta]), X([repair]), None, interval)
    assert abs(repair / unit.setup.h - round(repair / unit.setup.h)) > 0.1
    k = np.arange(1, int(40.0 ** (1.0 / beta) * eta / interval) + 4)
    tests = 1.0 + float(
        np.exp(-(((k * interval - repair) / eta) ** beta)).sum()
    )
    mean_life = eta * math.gamma(1.0 + 1.0 / beta)
    long_run = unit.long_run
    assert long_run.availability == pytest.approx(
        mean_life / (tests * interval), rel=1e-12
    )
    assert long_run.failures == pytest.approx(
        1.0 / (tests * interval), rel=1e-12
    )
    # s after the test, the unit back at r has failed with F(s - r).
    s = repair + np.array([0.01, 0.5, 1.0, 3.3, 10.0, 100.0, 5000.0])
    ages = (k[:, None] - 1) * interval + s[None, :] - repair
    up = np.exp(-((ages / eta) ** beta)).sum(axis=0) / tests
    np.testing.assert_allclose(long_run.profile(s)[0], up, atol=1e-13)
    density = (
        beta
        / eta
        * (ages / eta) ** (beta - 1.0)
        * np.exp(-((ages / eta) ** beta))
    )
    np.testing.assert_allclose(
        long_run.intensity(s), density.sum(axis=0) / tests, rtol=1e-10
    )


@pytest.mark.parametrize("offset", [5.0, 20.0, 100.0])
def test_an_early_first_test_of_random_length(offset):
    # A unit of a steep life first tested early, for an exponential time
    # of mean 0.3 h, and repaired at once: s after that test it is down
    # while the test lasts, and once it has failed since the test ended.
    # (Units renewed at the test fail again a million times less often.)
    life, mean = W([1000, 4]), 0.3
    spec = {
        "reliability": life,
        "repairability": "instant",
        "inspection": {
            "interval": 1000.0,
            "offset": offset,
            "duration": E([1 / mean]),
        },
    }
    rbd = RepairableRBD(SINGLE, {"c": spec})
    since = np.array([1.0, 3.0, 5.0, 10.0, 50.0])
    down = []
    for s in since:
        failed, _ = quad(
            lambda u: float(life.df(offset + u)) * -np.expm1(-(s - u) / mean),
            0.0,
            s,
            points=[max(s - 10 * mean, 0.0)],
            epsabs=0.0,
            epsrel=1e-10,
        )
        down.append(np.exp(-s / mean) + failed)
    np.testing.assert_allclose(
        rbd.point_unavailability(offset + since), down, rtol=1e-5
    )


@pytest.mark.parametrize(
    "spec",
    [
        dict(
            life=W([4.0, 2.0]), repair=LN([np.log(0.2), 0.6]), test=X([0.05])
        ),
        dict(life=W([3.0, 0.8]), repair=X([0.3]), test=E([50.0])),
        dict(
            life=W([3.0, 1.5]),
            repair=X([0.4]),
            test=E([30.0]),
            coverage=0.5,
            per=3,
        ),
    ],
    ids=["fixed test", "spread test", "fixed repair, missing"],
)
def test_the_long_run_is_its_profile_s_mean(spec):
    # The mean availability, the failures and the rate of failing are
    # one curve's: its mean over the period, its rise over it and its
    # rate of change, between the grid's points as on them.
    unit = ht.TestedUnit(interval=1.0, **spec)
    long_run = unit.long_run
    edges = np.append(long_run.edges(), long_run.period)
    points, shares = np.polynomial.legendre.leggauss(8)
    middle, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * np.diff(edges)
    phase = (middle[:, None] + half[:, None] * points[None, :]).ravel()
    weights = (half[:, None] * shares[None, :]).ravel() / long_run.period
    up, down = long_run.profile(phase)
    assert float(weights @ up) == pytest.approx(
        long_run.availability, rel=1e-10
    )
    assert float(weights @ down) == pytest.approx(
        long_run.unavailability, rel=1e-9
    )
    assert float(weights @ long_run.intensity(phase)) == pytest.approx(
        long_run.failures, rel=1e-9
    )


def test_units_working_at_a_test_are_those_not_failed_before_it():
    # New units' failures are worked out from when each goes into
    # service, and their survival at the tests after from masses on the
    # age grid: the two must agree on who is left.
    unit = ht.TestedUnit(W([50000.0, 0.8]), E([1.0 / 24.0]), None, 8760.0)
    cycle = ht._walk(unit.setup, unit.setup.restart)
    assert cycle.p[1] == pytest.approx(1.0 - cycle.fail[0], rel=1e-12)
    assert cycle.fail.sum() == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("test", [None, LN([-1.5, 0.4])])
@pytest.mark.parametrize("repair", [W([25.0, 1.5]), X([23.7])])
def test_the_walk_is_every_unit_s_age_carried_from_test_to_test(repair, test):
    # Repairs that last several test intervals. Here the units in service
    # are masses on one grid of ages, those put in lately and long ago, and
    # all of them are moved on from each test to the next together.
    setup = ht.TestedUnit(W([30.0, 1.8]), repair, test, 10.0).setup
    restart, steps, g = setup.restart, setup.steps, setup.g
    lags = 25
    cycle = ht._walk(setup, restart, keep=lags)
    at_once = restart.fixed_at is not None  # one age, or spread over many
    first = setup.interval - (restart.fixed_at if at_once else 0.0)
    place = int(first / setup.h) if at_once else steps
    origin = first - place * setup.h
    size = (lags + 2) * steps
    # (By age, from a step before 0.)
    lasts = ht._Survival(setup, origin).window(-1, size + steps - 1)[0]
    ages, new = np.zeros(size), np.zeros(steps + 3)
    for lag in range(lags):
        works = np.correlate(lasts, ages, "valid")
        if not at_once and 0 < lag <= restart.lags:
            # First tested now: as they went in, and from now on by age.
            works = works + restart.lasting(lag - 1)
            # (From a step before an interval to one after it.)
            ages[: steps + 3] += new[::-1]
        failures = setup.failed_after(works[0] - works) + restart.failed(lag)
        assert cycle.p[lag] == pytest.approx(works[0], rel=1e-10, abs=1e-14)
        np.testing.assert_allclose(
            cycle.failures[lag], failures, rtol=1e-10, atol=1e-13
        )
        on = steps - (len(g) - 1)
        ages = np.append(np.zeros(on), np.convolve(ages, g[::-1]))[:size]
        new = restart.spread[lag] if lag < restart.lags else 0.0 * new
        if at_once:
            ages[place + 1] += new.sum()
    assert cycle.p[1:].max() > 0.1 and cycle.p[lags - 1] < 1e-3


def test_one_unit_is_followed_however_many_intervals_repairs_last(monkeypatch):
    # The ages held at a test are one unit's, not those of all the units put
    # in at the tests before.
    held, correlate = [], ht._correlate

    def counted(window, ages):
        held.append(len(ages))
        return correlate(window, ages)

    monkeypatch.setattr(ht, "_correlate", counted)
    unit = ht.TestedUnit(W([1000.0, 1.8]), E([1 / 632]), None, 22.0)
    cycle = ht._walk(unit.setup, unit.setup.restart)
    assert unit.setup.restart.lags > 500
    assert set(held) == {1} and len(held) < len(cycle.p) / 2
    assert cycle.fail.sum() == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("per", [1, 3])
def test_a_curve_follows_cycles_only_as_far_as_it_reads_them(per, monkeypatch):
    # Repeated tests of a unit that lasts some hundreds of them: over ten
    # tests its values need ten lags of each cycle, and are those of a curve
    # that goes on until the long run.
    def unit():
        return ht.TestedUnit(
            W([100.0, 1.6]), E([2.0]), LN([-3.0, 0.4]), 1.0, 0.7, per
        )

    walked, walk = [], ht._walk

    def counted(*args, **options):
        walked.append(len(walk(*args, **options).p))
        return walk(*args, **options)

    x = np.linspace(0.0, 10.4, 500)
    monkeypatch.setattr(ht, "_walk", counted)
    short = unit().curve(10.4, 0.5, 0)
    assert len(walked) == 2 and max(walked) <= 12
    walked.clear()
    whole = unit().curve(np.inf, 0.5, 0)
    assert len(walked) == 2 and min(walked) > 200
    assert whole.settled and not short.settled
    np.testing.assert_allclose(short.down_at(x), whole.down_at(x), rtol=1e-11)
    then = whole.events(x)
    for name, count in short.events(x).items():
        np.testing.assert_allclose(count, then[name], rtol=1e-11)


def test_a_window_follows_its_own_tests_alone():
    # A life and a repair of two stages each, tested every 50 h: its states
    # (working in the first stage or the second, failed unseen, in the
    # repair's first stage or second) followed by a chain. The unit is far
    # from sure to have failed by 1,000 h, so what a cycle or the long run
    # comes to after is not worked out.
    ageing, mending, every = 0.002, 0.005, 50.0
    rates = np.zeros((5, 5))
    rates[0, 1] = rates[1, 2] = ageing
    rates[3, 4] = rates[4, 0] = mending
    rates -= np.diag(rates.sum(axis=1))
    test = np.eye(5)
    test[2] = np.eye(5)[3]
    t, right = [30.0, 130.0, 480.0, 1010.0], []
    for time in t:
        state = np.eye(5)[0]
        for _ in range(int(time // every)):
            state = state @ expm(rates * every) @ test
        right.append((state @ expm(rates * (time % every)))[2:].sum())
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": surv.Gamma.from_params([2.0, ageing]),
                "repairability": surv.Gamma.from_params([2.0, mending]),
                "inspection": {"interval": every},
            }
        },
    )
    np.testing.assert_allclose(rbd.point_unavailability(t), right, rtol=1e-5)
    unit = _requirements._tested_unit(rbd, "a")
    assert unit._cycle is None and unit._long_run is None


def test_few_units_still_working_at_a_test_far_off():
    # Units put in after a test have nearly all failed by the next, a mean
    # life or more of ages later: those that work then are no difference of
    # two chances near 1, nor are they as they are read just before it.
    every, fails, mends = 6000.0, 0.034, 0.0055
    life = surv.Gamma.from_params([34.0, fails])
    unit = ht.TestedUnit(life, E([mends]), None, every)
    right = quad(
        lambda t: mends * np.exp(-mends * t) * float(life.sf(every - t)),
        *(0.0, every),
        points=every - np.array([3000.0, 2000.0, 1000.0, 500.0]),
        epsabs=1e-20,
    )[0]
    assert 1e-12 < right < 1e-9
    assert ht._walk(unit.setup, unit.setup.restart).p[1] == pytest.approx(
        right, rel=1e-4
    )
    curve = unit.curve(3.0 * every, 0.0, 1)
    just = np.nextafter(2.0 * every, 0.0)
    assert 1.0 - curve.down_at(np.array([just]))[0] == pytest.approx(
        right, rel=1e-4
    )
    # And where there are none to speak of (a chance of 9.2e-18).
    life, repair = (surv.Gamma.from_params(p) for p in ([20, 0.02], [2, 10.3]))
    unit = ht.TestedUnit(life, repair, None, 4209.0)
    assert ht._walk(unit.setup, unit.setup.restart).p[1] < 1e-15


def test_few_units_failed_after_many_tests():
    # A life of sixty stages, tested at every hundredth of it: of the first
    # units next to none fail for half their life, test after test.
    life = surv.Gamma.from_params([60.0, 0.06])
    unit = hidden(life, INSTANT, LN([-1.0, 0.3]), interval=10.0)
    x = np.array([105.0, 205.0, 305.0, 405.0])
    count = single(unit).expected_events(x).system_failures
    # (Tests take the unit off line for some of the time.)
    off = np.floor(x / 10.0) * float(LN([-1.0, 0.3]).mean())
    most, least = life.ff(x), life.ff(0.98 * (x - off))
    assert (count <= most * (1 + 1e-9)).all() and (count >= least).all()


def test_the_few_units_that_last_an_interval_keep_their_digits():
    # Of the units put in after a test, 8 in 1e15 still work at the next:
    # against the rounding of all of them, they were 0.3% out.
    life = surv.Gamma.from_params([26.0, 0.026])
    test = surv.Gamma.from_params([2.0, 1.0 / 63.0])
    setup = ht.TestedUnit(life, X([1.0]), test, 3780.0).setup
    lasting = quad(
        lambda y: float(test.df(y)) * float(life.sf(3779.0 - y)),
        0.0,
        3000.0,
        epsabs=0.0,
        epsrel=1e-10,
        limit=400,
    )[0]
    assert lasting == pytest.approx(8.0e-15, rel=1e-3)
    assert setup.restart.lasting(0)[0] == pytest.approx(
        lasting, rel=1e-4, abs=0.0
    )


@pytest.mark.parametrize("test", [None, X([0.7]), LN([-1.5, 0.4])])
@pytest.mark.parametrize(
    "repair", [E([500.0]), W([25.0, 1.5]), LN([1.0, 0.3])]
)
@pytest.mark.parametrize("left", [0.0, 3.2123])
def test_no_unit_is_lost_or_gained_at_a_test(left, repair, test):
    # Working at a test are those at the last and those put in since, less
    # those failed since, whichever way each is worked out; also where the
    # units start going in within a cell. Out by 1e-9, a curve had steps at
    # its tests for an integral over them to chase.
    setup = ht.TestedUnit(W([30.0, 1.8]), repair, test, 10.0).setup
    restart = setup.restart
    if left:
        restart = ht._Restart.after(setup, left, setup.fix)
    cycle = ht._walk(setup, restart)
    put_in = np.zeros(len(cycle.p))
    count = min(restart.lags, len(put_in))
    put_in[:count] = restart.masses.sum(axis=1)[:count]
    ahead = cycle.p + put_in - cycle.fail
    np.testing.assert_allclose(cycle.p[1:], ahead[:-1], rtol=0, atol=1e-12)


@pytest.mark.parametrize("takes", [None, 1.7])
@pytest.mark.parametrize("starts", ["new", "of an age", "in a repair"])
@pytest.mark.parametrize("shape", [0.7, 2.0])
def test_soon_after_a_guaranteed_life_can_first_end(shape, starts, takes):
    # Each unit is sure to last its first 100 h of running, several tests: from
    # then on it fails as its Weibull life does from 0. (On the grid, whose
    # steps are of a quarter of an hour, half as many again were down soon
    # after, or none; and none for any time to the end of a window that ends
    # within half an hour of it.)
    life = W([790.0, shape], gamma=100.0)
    rbd = RepairableRBD(
        SINGLE, {"c": hidden(life, X([7.0]), takes and X([takes]), 33.0)}
    )
    age, back, state = 0.0, 0.0, None
    if starts == "of an age":
        age = 40.0
        state = {"c": NodeState(age=age, since_scheduled=0.0)}
    elif starts == "in a repair":
        back, state = 5.0, {"c": NodeState(alive=False, down_for=2.0)}
    # The tests it goes through before then keep it off line, not ageing.
    tests = 1 if starts == "of an age" else 3
    since = np.array([0.005, 0.04, 0.4, 3.0])
    times = back + (100.0 - age) + tests * (takes or 0.0) + since
    terms = np.arange(1.0, 9.0)
    signs = -((-1.0) ** terms) / [math.factorial(int(k)) for k in terms]
    powers = np.power.outer(since / 790.0, shape * terms)
    failed = powers @ signs
    lost = since * (powers @ (signs / (shape * terms + 1.0)))
    rate = shape * (powers @ (signs * terms)) / since

    given = {} if state is None else {"state": state}
    down = rbd.point_unavailability(times, **given)
    np.testing.assert_allclose(down, failed, rtol=1e-6)
    often = rbd.failure_frequency(times, **given)
    np.testing.assert_allclose(often, rate, rtol=1e-6)
    for i, time in enumerate(times):
        events = rbd.expected_events(time, **given)
        assert events.node_failures["c"] == pytest.approx(failed[i], rel=1e-6)
        unplanned = events.node_downtime["c"] - back
        unplanned -= events.node_planned_downtime["c"]
        assert unplanned == pytest.approx(lost[i], rel=1e-5, abs=1e-12)


@pytest.mark.parametrize("first", [1500.0, 2000.0, 2197.0])
def test_the_few_that_last_to_a_late_first_test(first):
    # Of units that hardly vary, one in 1e4 to 1e14 lasts to its first test.
    # It is off line for it, and 5 h on, when the test is long over, it may
    # have failed: as one does in the 5 h less what the test took.
    life = surv.Gamma.from_params([66.0, 0.066])
    unit = {
        "reliability": life,
        "repairability": "instant",
        "inspection": {
            "interval": 8875.0,
            "offset": first,
            "duration": surv.ExactEventTime.from_params(0.25),
        },
    }
    rbd = RepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
    lasts = float(life.sf(first))
    outages = rbd.expected_events(first + 5.0).system_planned_outages
    assert outages == pytest.approx(lasts, rel=1e-3, abs=1e-17)
    down = lasts - float(life.sf(first + 4.75))
    found = float(rbd.point_unavailability(first + 5.0))
    assert found == pytest.approx(down, rel=1e-3)


def _guaranteed(shape, sure, interval, tests, takes, age=0.0):
    """A unit guaranteed for ``sure`` hours more, tested for a gamma time of
    shape ``tests`` and mean ``takes``."""
    unit = {
        "reliability": W([1000.0, shape], gamma=sure + age),
        "repairability": E([0.05]),
        "inspection": {
            "interval": interval,
            "duration": surv.Gamma.from_params([tests, tests / takes]),
        },
    }
    return RepairableRBD([("s", "a"), ("a", "t")], {"a": unit})


@pytest.mark.parametrize(
    "shape, sure, interval, tests, takes, age",
    [
        (0.7, 1100.0, 500.0, 4.0, 2.0, 0.0),
        (0.7, 1100.0, 500.0, 1.0, 5.0, 0.0),
        (0.7, 300.0, 200.0, 4.0, 2.0, 0.0),
        (0.7, 1100.0, 500.0, 4.0, 2.0, 700.0),
        (1.5, 105.0, 33.0, 4.0, 0.5, 0.0),
        # Half an hour before a test, and some 40 tests on.
        (0.7, 499.5, 250.0, 4.0, 0.05, 0.0),
        (0.7, 4030.0, 100.0, 4.0, 0.5, 0.0),
    ],
)
def test_a_guaranteed_life_that_ends_after_tests_of_varying_times(
    shape, sure, interval, tests, takes, age
):
    # It has failed, a time after the first moment it could, if its life past
    # what is guaranteed and all the tests gone through, in which it does not
    # age, are over: an integral over how long those took.
    gone = int(sure // interval)
    took = stats.gamma(tests * gone, scale=takes / tests)
    under_way = stats.gamma(tests, scale=takes / tests)
    until = interval * (gone + 1) - sure
    after = until * np.array([0.02, 0.1, 0.3, 0.9])

    def over(y, rate=False):
        # (By a power of the life's part, whose density has no bound at 0.)
        def at(w):
            v = w ** (1 / shape)
            chance = np.exp(-((v / 1000.0) ** shape)) / 1000.0**shape
            if not rate:
                chance = -math.expm1(-((v / 1000.0) ** shape))
                chance *= v / w / shape
            return chance * took.pdf(y - v)

        ends = [(y - q) ** shape for q in took.ppf([0.01, 0.5, 0.99]) if q < y]
        return quad(
            at, 0, y**shape, points=ends or None, epsabs=0, limit=500
        )[0]

    rbd = _guaranteed(shape, sure, interval, tests, takes, age)
    now = NodeState(age=age, since_scheduled=0.0)
    state = {"a": now} if age else None
    x, within = sure + after, {"rtol": 1e-4, "atol": 1e-16}
    failed = np.array([over(y) for y in after])
    down = failed + under_way.sf(x - gone * interval)
    given = rbd.point_unavailability(x, state=state)
    np.testing.assert_allclose(given, down, **within)
    events = rbd.expected_events(x, state=state)
    np.testing.assert_allclose(events.node_failures["a"], failed, **within)
    rates = [over(y, rate=True) for y in after]
    given = rbd.failure_frequency(x, state=state)
    np.testing.assert_allclose(given, rates, **within)
    # Down for the tests, and since it failed.
    points, weights = np.polynomial.legendre.leggauss(40)
    y = after[-1] * (1 + points) / 2
    lost = after[-1] / 2 * float(weights @ [over(at) for at in y])
    lost += gone * takes - under_way.expect(
        lambda s: max(s - (x[-1] - gone * interval), 0.0)
    )
    given = rbd.mission_unavailability(x[-1], state=state) * x[-1]
    np.testing.assert_allclose(given, lost, rtol=1e-4)


def _put_in_later(shape, sure, **options):
    """A unit tested every 500 h, for some 0.2 h, of ``sure`` intervals'
    guaranteed life."""
    test = surv.Gamma.from_params([4.0, 20.0])
    life = surv.Weibull.from_params([1000.0, shape], gamma=sure * 500.0)
    return {
        "reliability": life,
        "repairability": "instant",
        "inspection": {"interval": 500.0, "duration": test},
        **options,
    }


def _one_of(place, spec):
    """The unit ``spec`` in a system that is down exactly when it is: by
    itself, in a nested diagram, or in series with a pair that all but never
    fails, of a common-cause group or under a repair crew."""
    alone = [("s", "a"), ("a", "t")]
    if place == "alone":
        return RepairableRBD(alone, {"a": spec})
    each = {
        "reliability": surv.Exponential.from_params([1e-13]),
        "repairability": surv.Exponential.from_params([1.0]),
    }
    edges = [("s", "a"), ("a", "b"), ("a", "c"), ("b", "t"), ("c", "t")]
    nodes = {"a": spec, "b": each, "c": each}
    if place == "beside a common cause":
        shared = [CCFGroup(["b", "c"], BetaFactor(0.1))]
        return RepairableRBD(edges, nodes, ccf_groups=shared)
    nested = RepairableRBD(alone, {"a": spec})
    if place == "nested":
        return RepairableRBD(alone, {"a": nested})
    return RepairableRBD(edges, {**nodes, "a": nested}, repair_crews=1)


def test_soon_after_a_later_units_guaranteed_life_may_end_it_warns():
    # Found failed at the first test, and replaced: the next may fail from
    # 650 h on. Of the first, as many as fail in an interval are found then.
    life = stats.weibull_min(0.7, scale=1000.0)
    test = stats.gamma(4.0, scale=0.05)

    def right(y):
        again = quad(
            lambda w: life.pdf(w ** (1 / 0.7))
            * test.pdf(y - w ** (1 / 0.7))
            * w ** (1 / 0.7 - 1)
            / 0.7,
            0.0,
            y**0.7,
            epsabs=0.0,
            epsrel=1e-10,
            limit=400,
        )[0]
        first = quad(
            lambda d: life.pdf(500.0 + y - d) * test.pdf(d), 0.0, 5.0
        )[0]
        return life.cdf(350.0) * again + first

    system = single(_put_in_later(0.7, 0.3))
    with pytest.warns(UserWarning, match="failure frequency at 650.3 .*'c'"):
        soon = system.failure_frequency(650.3)
    assert abs(soon / right(0.3) - 1.0) > 1e-3
    with pytest.warns(UserWarning, match="probability of being down at 650.1"):
        system.point_unavailability([100.0, 650.1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # Some hours later it is right, and it says nothing.
        later = system.failure_frequency(658.0)
        system.point_unavailability(658.0)
        # Nor of a life whose failures start slowly, however soon.
        slowly = single(_put_in_later(2.0, 0.3))
        slowly.failure_frequency([650.1, 650.3])
    np.testing.assert_allclose(later, right(8.0), rtol=1e-4)


@pytest.mark.parametrize(
    "place", ["alone", "nested", "beside a common cause", "beside a crew"]
)
def test_the_rate_of_change_warns_there_too_wherever_the_unit_is(place):
    system = _one_of(place, _put_in_later(0.7, 0.3))
    with pytest.warns(UserWarning, match="rate of change of the availability"):
        system.availability_rate([100.0, 650.3])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        system.availability_rate([100.0, 658.0])


def test_it_warns_of_units_put_in_after_an_upgrade():
    # The unit in service is replaced at 600 h: found failed at the test at
    # 1000 h, the next may fail from 1150 h on.
    life = _put_in_later(0.7, 0.3)["reliability"]
    upgrade = {"at": 600.0, "reliability": life, "replace_in_service": True}
    system = single(_put_in_later(1.5, 0.0, upgrade=upgrade))
    with pytest.warns(UserWarning, match="failure frequency at 1150.3"):
        system.failure_frequency([700.0, 1150.3])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        system.failure_frequency([700.0, 1158.0])


class _ByAge:
    """A tested unit whose tests and repairs take times that are known, and so
    is each unit's age: how many have failed since the ``n``-th test, how fast
    they fail and how many are up, ``s`` after it (``at``), from the chance
    that each test before it found a failure (``found``)."""

    def __init__(self, life, sure, interval, test, repair, coverage, per):
        self.life, self.sure, self.interval = life, sure, interval
        self.test, self.back = test, test + repair
        n = 400
        first = [self.unit(None, k, interval)[0] for k in range(n)]
        later = np.array([self.unit(k, k, interval)[0] for k in range(n)])
        self.found, waiting = np.zeros(n + 1), 0.0
        for k in range(1, n + 1):
            failed = first[k - 1] + self.found[1:k] @ later[: k - 1][::-1]
            finds = coverage if k % per else 1.0
            self.found[k] = finds * failed + (0.0 if k % per else waiting)
            waiting = (1.0 - finds) * failed + (waiting if k % per else 0.0)

    def unit(self, since, n, s):
        """One put in after the test ``since`` intervals before the ``n``-th
        found a failure, or at 0 (None), new."""
        if since is None:
            age, off = n * self.interval, n - 1
        else:
            age = since * self.interval - self.back
            off = math.ceil(age / self.interval) - 1
        tested = age > 0.0
        on = s - self.test if tested else s + age
        if on < 0.0:
            return np.zeros(3)
        start = max(age, 0.0) - max(off, 0) * self.test - self.sure
        life, now = self.life, start + on
        failed = life.cdf(now) - life.cdf(start)
        if life.cdf(start) > 0.5:
            failed = life.sf(start) - life.sf(now)
        return np.array([failed, life.pdf(now), life.sf(now)])

    def at(self, n, s):
        out = self.unit(None, n, s)
        for m in np.flatnonzero(self.found[: n + 1] > 0.0):
            out = out + self.found[m] * self.unit(n - m, n, s)
        return out


def _of_known_times(
    shape, scale, sure, interval, test, repair, coverage, per, **options
):
    """Such a unit, its values by its units' ages, and how long after the
    test that found the last one failed one may first fail: off line for each
    test it goes through before."""
    inspection = {"interval": interval, **options}
    if test:
        inspection["duration"] = surv.ExactEventTime.from_params([test])
    if per > 1:
        inspection.update(coverage=coverage, full_test=per * interval)
    mends = surv.ExactEventTime.from_params([repair]) if repair else "instant"
    unit = {
        "reliability": surv.Weibull.from_params([scale, shape], gamma=sure),
        "repairability": mends,
        "inspection": inspection,
    }
    life = stats.weibull_min(shape, scale=scale)
    right = _ByAge(life, sure, interval, test, repair, coverage, per)
    ends = test + repair + sure
    n = math.ceil((test + repair) / interval)
    while n * interval < ends:
        n, ends = n + 1, ends + test
    return single(unit), right, ends


@pytest.mark.parametrize(
    "given",
    [
        # Found at 1500, back at 1503, and through two tests of 3 h more.
        (0.7, 1000.0, 1100.0, 500.0, 3.0, 0.0, 1.0, 1),
        (0.7, 790.0, 900.0, 500.0, 0.0, 20.0, 0.6, 3),
        (1.0, 790.0, 900.3, 500.1, 4.3, 20.7, 1.0, 1),
        # A repair that goes on through the next test.
        (1.0, 300.0, 900.3, 500.1, 10.0, 700.9, 0.6, 3),
        (3.0, 60.0, 1234.5, 168.0, 3.21, 12.0, 1.0, 1),
    ],
)
def test_later_units_whose_age_is_known_as_their_guaranteed_life_ends(given):
    # They start to fail at one instant: the rate jumps there, and not in the
    # course of a cell of the grid.
    system, right, ends = _of_known_times(*given)
    shape, interval = given[0], given[3]
    first = math.ceil((given[2] + 1e-9) / interval)
    after = np.array([-1.0, -0.01, 1e-6, 0.01, 0.3, 10.0])
    edges = interval * np.array([first, first + 1, first + 4]) + ends
    t = np.add.outer(edges, after).ravel()
    n = np.floor(t / interval).astype(int)
    failed, fails, up = np.array(
        [right.at(*each) for each in zip(n, t - n * interval)]
    ).T
    within = {"rtol": 1e-4, "atol": 1e-15}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rate = system.failure_frequency(t)
        np.testing.assert_allclose(rate, fails, **within)
        np.testing.assert_allclose(
            system.availability_rate(t).rate, -fails, **within
        )
        down = system.point_unavailability(t)
        at_once = system.failure_frequency(edges)
    np.testing.assert_allclose(down, 1.0 - up, **within)
    # And at that instant, once it has come.
    soon = fails.reshape(len(edges), -1)[:, 2]
    if shape < 1.0:
        assert np.all(np.isinf(at_once))
    else:
        np.testing.assert_allclose(at_once, soon, rtol=1e-4, atol=1e-12)


@pytest.mark.parametrize(
    "given, first",
    [
        ((1.0, 790.0, 900.3, 500.1, 4.3, 20.7, 1.0, 1), 130.0),
        ((0.7, 790.0, 900.0, 500.0, 0.0, 20.0, 0.6, 3), None),
    ],
)
def test_units_whose_age_is_known_in_the_long_run(given, first):
    options = {} if first is None else {"offset": first}
    system, right, ends = _of_known_times(*given, **options)
    interval, per = given[3], given[7]
    ago = 0.0 if first is None else interval - first
    after = np.array([-1.0, 1e-6, 0.01, 0.3, 10.0])
    at = ends % interval + after
    t = np.concatenate([at - ago, at - ago + interval])
    t = t[t > 0.0]
    n = np.floor((t + ago) / interval).astype(int)
    values = [
        right.at(399 - 399 % per + k, x + ago - k * interval)
        for k, x in zip(n, t)
    ]
    _, fails, up = np.array(values).T
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rate = system.failure_frequency(t, state="stationary")
        down = system.point_unavailability(t, state="stationary")
    np.testing.assert_allclose(rate, fails, rtol=1e-4)
    np.testing.assert_allclose(down, 1.0 - up, rtol=1e-4)
