"""Expected failures, outages, downtime and cost over a window from new
(#123): ``RepairableRBD.expected_failures``, ``expected_events`` and
``expected_cost``.

They are checked against closed forms (exponential components, the
time-dependent Birnbaum/Vesely formula integrated by quadrature, tests of
hidden failures), against timelines that can be worked out by hand (units
that never fail before their replacement, replaced together), against the
long-run rates they settle at, and against the simulation's means.
"""

import warnings

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad

from repyability import ExpectedCost, ExpectedEvents, RepairableRBD
from repyability.rbd import _long_run, _spares, routes

E = surv.Exponential.from_params
W = surv.Weibull.from_params
L = surv.LogNormal.from_params
X = surv.ExactEventTime.from_params

SERIES = [("s", "a"), ("a", "b"), ("b", "t")]
PARALLEL = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]


def unit(failure_rate, repair_rate, **more):
    return {
        "reliability": E([failure_rate]),
        "repairability": E([repair_rate]),
        **more,
    }


def available(failure_rate, repair_rate, t):
    """An exponential unit's point availability from new."""
    total = failure_rate + repair_rate
    return repair_rate / total + failure_rate / total * np.exp(-total * t)


def test_one_component_counts_its_alternating_renewals():
    lam, mu = 0.1, 1.0
    rbd = RepairableRBD([("s", "c"), ("c", "t")], {"c": unit(lam, mu)})
    t = np.array([0.0, 1.0, 10.0, 100.0, 1e4])
    total = lam + mu
    up = mu / total * t + lam / total**2 * -np.expm1(-total * t)
    failures = lam * up
    np.testing.assert_allclose(rbd.expected_failures(t), failures, rtol=8e-7)
    events = rbd.expected_events(t)
    assert isinstance(events, ExpectedEvents)
    np.testing.assert_allclose(events.window, t)
    np.testing.assert_allclose(events.system_failures, failures, rtol=8e-7)
    np.testing.assert_allclose(events.node_failures["c"], failures, rtol=8e-7)
    np.testing.assert_allclose(
        events.node_corrective["c"], failures, rtol=8e-7
    )
    # The point availability is exact to about 4e-7, so the downtime is to
    # about 4e-7 of the window.
    for downtime in (events.node_downtime["c"], events.system_downtime):
        assert np.all(np.abs(downtime - (t - up)) <= 4e-7 * t)
    assert not np.any(events.node_preventive["c"])
    assert not np.any(events.system_planned_outages)
    # A scalar window gives floats; nothing happens in a window of 0.
    assert isinstance(rbd.expected_failures(10.0), float)
    assert rbd.expected_failures(0.0) == 0.0
    window = rbd.expected_events(10.0)
    assert isinstance(window.system_failures, float)
    assert isinstance(window.node_downtime["c"], float)


@pytest.mark.parametrize("edges", [SERIES, PARALLEL])
def test_the_system_fails_by_the_time_dependent_vesely_formula(edges):
    rates = {"a": (0.1, 1.0), "b": (0.05, 0.5)}
    rbd = RepairableRBD(edges, {n: unit(*r) for n, r in rates.items()})

    def intensity(t):
        a, b = (available(*rates[n], t) for n in "ab")
        if edges is SERIES:
            return 0.1 * a * b + 0.05 * b * a
        return 0.1 * a * (1.0 - b) + 0.05 * b * (1.0 - a)

    for t in (1.0, 10.0, 50.0, 500.0):
        exact = quad(intensity, 0.0, t, limit=200)[0]
        assert rbd.expected_failures(t) == pytest.approx(exact, rel=8e-7)


def test_hidden_failures_are_counted_as_they_happen_and_as_tests_find_them():
    rate, interval = 0.002, 100.0
    tested = {
        "reliability": E([rate]),
        "repairability": "instant",
        "inspection": {"interval": interval},
    }
    rbd = RepairableRBD([("s", "c"), ("c", "t")], {"c": tested})
    per_test = -np.expm1(-rate * interval)
    for t, tests in ((1000.0, 9), (1050.0, 10), (1000.5, 10), (99.0, 0)):
        events = rbd.expected_events(t)
        whole, since = divmod(t, interval)
        failures = whole * per_test - np.expm1(-rate * since)
        assert events.node_failures["c"] == pytest.approx(failures, rel=1e-12)
        assert events.system_failures == pytest.approx(failures, rel=1e-9)
        assert events.node_inspections["c"] == tests
        assert events.node_corrective["c"] == pytest.approx(tests * per_test)
        down = whole * (interval - per_test / rate) + (
            since + np.expm1(-rate * since) / rate
        )
        assert events.node_downtime["c"] == pytest.approx(down, rel=1e-9)


def test_replacements_due_together_take_the_system_down_once():
    # Units that never fail before their replacement at 100 hours, which
    # takes 5: replaced at 100, 205, 310, ..., nine times before 1,000
    # hours. Two of them are always replaced together: in series or in
    # parallel, each time is one planned outage of the system, and one stop
    # of their maintenance group.
    def never_failing():
        return {
            "reliability": X([1e6]),
            "repairability": E([1.0]),
            "preventive": {
                "interval": 100.0,
                "duration": X([5.0]),
                "cost": 10.0,
            },
            "group": "g",
        }

    for edges in (SERIES, PARALLEL):
        rbd = RepairableRBD(
            edges,
            {"a": never_failing(), "b": never_failing()},
            maintenance_groups={"g": {"setup_cost": 100.0}},
        )
        events = rbd.expected_events(1000.0)
        assert events.system_planned_outages == pytest.approx(9.0)
        assert events.system_failures == 0.0
        assert events.node_preventive == {"a": 9.0, "b": 9.0}
        assert events.system_downtime == pytest.approx(45.0)
        cost = rbd.expected_cost(1000.0)
        assert cost.by_category["setup"] == pytest.approx(900.0)
        assert cost.by_category["preventive"] == pytest.approx(180.0)
        simulated = rbd.availability(1000.0, mc_samples=20, seed=1)
        assert simulated.system_planned_outages == 9 * 20
        assert simulated.cost.by_category["setup"] == pytest.approx(900.0)


def test_block_replacements_due_together_take_the_system_down_once():
    def block():
        return {
            "reliability": W([1e7, 2.0]),
            "repairability": E([1.0]),
            "preventive": {
                "interval": 100.0,
                "policy": "block",
                "duration": X([5.0]),
            },
            "group": "g",
        }

    rbd = RepairableRBD(
        SERIES,
        {"a": block(), "b": block()},
        maintenance_groups={"g": {"setup_cost": 100.0}},
    )
    events = rbd.expected_events(1000.0)
    assert events.system_planned_outages == pytest.approx(9.0, rel=1e-9)
    assert events.node_preventive["a"] == pytest.approx(9.0, rel=1e-9)
    assert events.system_downtime == pytest.approx(45.0, rel=1e-9)
    assert rbd.expected_cost(1000.0).by_category["setup"] == pytest.approx(
        900.0, rel=1e-9
    )


def test_units_dead_on_arrival_together_fail_the_system_once():
    doa = {
        "reliability": surv.Weibull.from_params([100.0, 1.5], f0=0.1),
        "repairability": E([1.0]),
    }
    rbd = RepairableRBD(SERIES, {"a": doa, "b": doa})
    # At 0 either may be dead: the system fails then with 1 - 0.9 ** 2.
    assert rbd.expected_failures(1e-9) == pytest.approx(0.19, rel=1e-7)
    events = rbd.expected_events(1e-9)
    assert events.node_failures["a"] == pytest.approx(0.1, rel=1e-7)
    assert rbd.expected_failures(0.0) == 0.0


def test_a_replacement_due_at_the_window_s_end_falls_after_it():
    life = W([1000.0, 2.5])
    rbd = RepairableRBD(
        [("s", "c"), ("c", "t")],
        {
            "c": {
                "reliability": life,
                "repairability": E([0.1]),
                "preventive": {"interval": 500.0},
            }
        },
    )
    # The unit new at 0 is replaced at 500 if it survives, and the next at
    # exactly 1000 if it survives too: that one falls after a window of
    # 1000.
    events = rbd.expected_events(np.array([1000.0, 1000.0 + 1e-6]))
    jump = np.diff(events.node_preventive["c"])[0]
    survive = float(np.ravel(life.sf(500.0))[0])
    assert jump == pytest.approx(survive**2, rel=1e-6)
    simulated = _spares._simulated_replacements(rbd, 1000.0, ["c"], 2000, 3)[
        "c"
    ]
    exact = events.node_failures["c"][0] + events.node_preventive["c"][0]
    assert simulated.mean() == pytest.approx(exact, abs=0.04)
    assert rbd.spares_demand(1000.0)["c"].mean == pytest.approx(
        exact, rel=1e-5
    )


def pump(interval, policy="age", **more):
    return {
        "reliability": W([1000.0, 2.5]),
        "repairability": L([3.0, 0.5]),
        "replace_cost": 5000.0,
        "preventive": {
            "interval": interval,
            "policy": policy,
            "duration": W([8.0, 3.0]),
            "cost": 1000.0,
        },
        **more,
    }


def nested_line():
    inner = RepairableRBD(
        PARALLEL,
        {
            "a": {
                "reliability": W([300.0, 2.0]),
                "repairability": E([0.2]),
                "preventive": {"interval": 200.0, "duration": E([1.0])},
            },
            "b": unit(0.004, 0.5),
        },
    )
    return RepairableRBD(
        [("s", "n"), ("n", "z"), ("z", "t")],
        {
            "n": inner,
            "z": {
                "reliability": W([400.0, 1.2]),
                "repairability": E([1.0]),
                "preventive": {
                    "interval": 200.0,
                    "duration": E([1.0]),
                    "cost": 7.0,
                },
                "replace_cost": 30.0,
            },
        },
        downtime_cost_rate=10.0,
    )


def systems():
    return {
        "age replacement": RepairableRBD(
            PARALLEL,
            {"a": pump(500.0), "b": pump(500.0, downtime_cost=3.0)},
            downtime_cost_rate=500.0,
        ),
        "block replacement": RepairableRBD(
            PARALLEL,
            {"a": pump(500.0, "block"), "b": pump(500.0, "block")},
            downtime_cost_rate=500.0,
        ),
        "tested": RepairableRBD(
            PARALLEL,
            {
                "a": {
                    "reliability": E([0.002]),
                    "repairability": "instant",
                    "inspection": {"interval": 100.0, "cost": 20.0},
                    "repair_cost": 50.0,
                },
                "b": {
                    "reliability": W([500.0, 1.5]),
                    "repairability": E([0.5]),
                    "repair_cost": 10.0,
                },
            },
            downtime_cost_rate=100.0,
        ),
        "nested": nested_line(),
    }


def test_a_test_a_rounding_short_of_the_period_s_end_is_counted_once():
    # A staggered pair's tests of 2 hours every 731.3: the period the
    # counts are extended by ends at 248.642 + 5 * 731.3 + 731.3, and the
    # test there, worked out as 248.642 + 6 * 731.3, falls a rounding
    # short of it, in the period, and was counted again in the extension
    # (a quarter more planned outages). The planned outages are the
    # system's falls at the tests' instants, no failure falling there.
    interval, offset = 731.3, 0.34 * 731.3

    def tested(**more):
        return {
            "reliability": E([3e-4]),
            "repairability": X([8.0]),
            "inspection": {"interval": interval, "duration": X([2.0]), **more},
        }

    rbd = RepairableRBD(PARALLEL, {"a": tested(), "b": tested(offset=offset)})
    T = 20.5 * interval
    tests = np.concatenate(
        [interval * np.arange(1.0, 21.0), offset + interval * np.arange(21.0)]
    )
    tests = np.sort(tests[tests < T])
    before = rbd.point_availability(tests * (1.0 - 1e-11))
    falls = np.sum(before - rbd.point_availability(tests))
    events = rbd.expected_events(T)
    assert events.system_planned_outages == pytest.approx(falls, rel=1e-6)
    assert events.system_planned_outages < 3.4


@pytest.mark.parametrize("name", ["block replacement", "tested", "nested"])
def test_the_counts_settle_at_the_long_run_rates(name):
    rbd = systems()[name]
    t = np.array([1e6, 2e6])
    cost = rbd.expected_cost(t)
    events = rbd.expected_events(t)
    failures, planned = _long_run._outage_frequencies(rbd)

    def slope(values):
        return np.diff(values)[0] / 1e6

    assert slope(events.system_failures) == pytest.approx(failures, rel=1e-7)
    assert slope(events.system_planned_outages) == pytest.approx(
        planned, rel=1e-7, abs=1e-15
    )
    # The block replacements' availability from new settles within about
    # 1e-6 of their long-run profile's (see point_availability).
    tolerance = 1e-4 if name == "block replacement" else 1e-9
    assert slope(cost.mean) == pytest.approx(
        rbd.expected_cost_rate(), rel=tolerance
    )
    assert slope(events.system_downtime) == pytest.approx(
        rbd.mean_unavailability(), rel=tolerance
    )
    if name != "nested":  # (a few seconds more for the same check)
        # The downtime is the mission availability's complement.
        np.testing.assert_allclose(
            events.system_downtime,
            t * (1.0 - rbd.mission_availability(t)),
            rtol=1e-9,
        )


@pytest.mark.parametrize("name", sorted(systems()))
def test_the_expected_cost_is_what_the_simulation_estimates(name):
    rbd = systems()[name]
    t = 3000.0
    exact = rbd.expected_cost(t)
    simulated = rbd.cost(t, mc_samples=3000, seed=11, control_variate=False)
    interval = simulated.mean_interval(0.999)
    assert interval.lower <= exact.mean <= interval.upper
    assert sum(exact.by_category.values()) == pytest.approx(exact.mean)
    assert list(exact.by_category) == list(simulated.by_category)
    assert list(exact.by_component) == list(simulated.by_component)
    events = rbd.expected_events(t)
    result = rbd.availability(t, mc_samples=3000, seed=11)
    n = result.n_simulations
    for exact_count, total in (
        (events.system_failures, result.system_failures),
        (events.system_planned_outages, result.system_planned_outages),
    ):
        # Counts of events are near Poisson: within 4 standard errors.
        spread = 4.0 * np.sqrt(max(exact_count, 1e-3) / n) + 1e-9
        assert abs(total / n - exact_count) <= spread
    assert events.system_downtime == pytest.approx(
        result.system_downtime / n, rel=0.05
    )


def test_a_nested_rbd_counts_as_the_flat_one_does():
    # The nested line's inner RBD in series with z is a flat diagram of
    # three components: the counts agree.
    nested = nested_line()
    inner = nested.components["n"]
    flat = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "z"), ("b", "z"), ("z", "t")],
        {
            "a": inner._init_args["components"]["a"],
            "b": inner._init_args["components"]["b"],
            "z": nested._init_args["components"]["z"],
        },
    )
    t = np.array([150.0, 1000.0, 5000.0])
    left, right = nested.expected_events(t), flat.expected_events(t)
    for field in ("system_failures", "system_planned_outages"):
        np.testing.assert_allclose(
            getattr(left, field), getattr(right, field), rtol=1e-6
        )
    np.testing.assert_allclose(
        left.system_downtime, right.system_downtime, rtol=1e-7
    )
    # The nested RBD's failures are its own system's, and its preventive
    # actions its own system's planned outages, as the simulation counts
    # them for the node (its components' replacements are its own
    # expected_events' to count).
    own = inner.expected_events(t)
    np.testing.assert_allclose(
        left.node_failures["n"], own.system_failures, rtol=1e-6
    )
    np.testing.assert_allclose(
        left.node_corrective["n"], own.system_failures, rtol=1e-6
    )
    np.testing.assert_allclose(
        left.node_preventive["n"], own.system_planned_outages, rtol=1e-6
    )
    # None before the first task at 200 (zero to rounding), some after.
    np.testing.assert_allclose(left.node_preventive["n"][0], 0.0, atol=1e-12)
    assert np.all(left.node_preventive["n"][1:] > 0.0)
    assert not np.any(left.node_inspections["n"])


def test_forced_nodes_do_nothing():
    rbd = systems()["age replacement"]
    held = rbd.expected_events(2000.0, working_nodes=["a"])
    assert held.node_failures["a"] == 0.0
    assert held.node_preventive["a"] == 0.0
    assert held.node_downtime["a"] == 0.0
    # With a held working, the parallel pair never fails.
    assert held.system_failures == 0.0
    broken = rbd.expected_events(2000.0, broken_nodes=["a"])
    assert broken.node_downtime["a"] == 2000.0
    alone = RepairableRBD(
        [("s", "b"), ("b", "t")], {"b": pump(500.0, downtime_cost=3.0)}
    )
    assert broken.system_failures == pytest.approx(
        alone.expected_failures(2000.0), rel=1e-9
    )
    # Held broken, a component pays its own downtime cost throughout, but
    # nothing else.
    cost = rbd.expected_cost(2000.0, broken_nodes=["b"])
    assert cost.by_component["b"] == pytest.approx(3.0 * 2000.0)
    with pytest.raises(ValueError, match="both working and broken"):
        rbd.expected_events(10.0, working_nodes=["a"], broken_nodes=["a"])


def test_the_cost_result_adds_up():
    rbd = systems()["age replacement"]
    cost = rbd.expected_cost([1000.0, 2000.0])
    assert isinstance(cost, ExpectedCost)
    assert cost.mean.shape == (2,)
    np.testing.assert_allclose(cost.total, cost.mean + cost.acquisition_cost)
    np.testing.assert_allclose(cost.cost_rate, cost.mean / [1000.0, 2000.0])
    by_component = sum(cost.by_component.values())
    np.testing.assert_allclose(
        by_component,
        cost.mean
        - cost.by_category["system_downtime"]
        - cost.by_category["setup"],
    )
    events = rbd.expected_events([1000.0, 2000.0])
    np.testing.assert_allclose(
        cost.by_category["replace"],
        5000.0 * (events.node_corrective["a"] + events.node_corrective["b"]),
    )
    np.testing.assert_allclose(
        cost.by_category["preventive"],
        1000.0 * (events.node_preventive["a"] + events.node_preventive["b"]),
    )
    np.testing.assert_allclose(
        cost.by_category["system_downtime"], 500.0 * events.system_downtime
    )
    assert dict(cost)["mean"] is cost.mean


def test_an_acquisition_cost_alone_costs_nothing_without_any_checks():
    rbd = RepairableRBD(
        PARALLEL,
        {
            "a": {**unit(0.01, 0.5), "acquisition_cost": 100.0},
            "b": unit(0.01, 0.5),
        },
        repair_crews=1,
    )
    assert not rbd.has_costs
    cost = rbd.expected_cost([10.0, 20.0])
    np.testing.assert_array_equal(cost.mean, [0.0, 0.0])
    assert cost.acquisition_cost == 100.0
    np.testing.assert_array_equal(cost.total, [100.0, 100.0])
    assert rbd.analysis_routes()["expected_cost"].route == routes.EXACT
    # With nothing priced at all, there is no cost model: it refuses.
    unpriced = RepairableRBD(
        PARALLEL, {n: unit(0.01, 0.5) for n in "ab"}, repair_crews=1
    )
    with pytest.raises(ValueError, match="Nothing is priced"):
        unpriced.expected_cost([10.0, 20.0])
    assert unpriced.analysis_routes()["expected_cost"].route == (
        routes.REFUSED
    )
    # The counts themselves come from the crews' chain (#146; see
    # test_chains_over_time.py).
    route = rbd.analysis_routes()["expected_events"]
    assert route.route == routes.NUMERICAL
    events = rbd.expected_events(10.0)
    assert 0.0 < events.system_failures < events.node_failures["a"]


def test_the_window_and_method_are_checked():
    rbd = RepairableRBD([("s", "c"), ("c", "t")], {"c": unit(0.1, 1.0)})
    with pytest.raises(ValueError):
        rbd.expected_failures(-1.0)
    with pytest.raises(ValueError, match=r"'p' \(or 'paths'\) or 'c'"):
        rbd.expected_failures(1.0, method="x")
    assert rbd.expected_failures(10.0, method="c") == pytest.approx(
        rbd.expected_failures(10.0), rel=1e-12
    )
    events = rbd.expected_events([[1.0, 2.0], [3.0, 4.0]])
    assert events.system_failures.shape == (2, 2)
    assert events.node_downtime["c"].shape == (2, 2)


def test_the_routes_report_the_counts():
    plain = RepairableRBD(PARALLEL, {n: unit(0.01, 0.5) for n in "ab"})
    report = plain.analysis_routes()
    for name in ("expected_failures", "expected_events"):
        assert report[name].route == routes.NUMERICAL
        assert "Birnbaum/Vesely" in report[name].reason
    assert report["expected_cost"].route == routes.REFUSED  # unpriced
    priced = RepairableRBD(
        PARALLEL,
        {n: unit(0.01, 0.5, repair_cost=1.0) for n in "ab"},
    )
    assert priced.analysis_routes()["expected_cost"].route == (
        routes.NUMERICAL
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tested = RepairableRBD(
            [("s", "c"), ("c", "t")],
            {
                "c": {
                    "reliability": W([500.0, 1.5]),
                    "repairability": "instant",
                    "inspection": {"interval": 100.0},
                }
            },
        )
        # Tests that can last as long as their interval are simulated.
        slow = RepairableRBD(
            [("s", "c"), ("c", "t")],
            {
                "c": {
                    "reliability": W([500.0, 1.5]),
                    "repairability": "instant",
                    "inspection": {"interval": 100.0, "duration": E([0.01])},
                }
            },
        )
    assert tested.analysis_routes()["expected_failures"].route == (
        routes.NUMERICAL
    )
    route = slow.analysis_routes()["expected_failures"]
    assert route.route == routes.REFUSED
    with pytest.raises(NotImplementedError) as error:
        slow.expected_failures(100.0)
    assert str(error.value) == route.reason


def test_a_nested_node_counts_as_the_simulation_counts_it():
    # A nested RBD maintained inside: the outer expected_events counts
    # the node's failures and preventive actions as the simulation's
    # node counts do (its system's failures and planned outages), where
    # its preventive count was 0.
    sub = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": W([10.0, 2.0]),
                "repairability": L([1.5, 0.5]),
                "preventive": {
                    "interval": 8.0,
                    "duration": E([2.0]),
                    "cost": 10.0,
                },
                "repair_cost": 100.0,
            }
        },
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # its costs are not counted
        top = RepairableRBD(
            [("s", "sub"), ("sub", "C"), ("C", "t")],
            {
                "sub": sub,
                "C": {
                    "reliability": W([50.0, 2.0]),
                    "repairability": L([1.5, 0.5]),
                },
            },
        )
    T = 40.0
    events = top.expected_events(T)
    assert (
        events.node_preventive["C"] == 0.0
        and events.node_preventive["sub"] > 1.0
    )
    timelines = top.simulate_timelines(T, mc_samples=3000, seed=3)
    for name, counts in (
        ("node_failures", timelines.components["sub"].failures),
        ("node_preventive", timelines.components["sub"].planned_outages),
    ):
        exact = getattr(events, name)["sub"]
        error = np.std(counts) / np.sqrt(len(counts))
        assert abs(exact - np.mean(counts)) < 4 * error, (name, exact)
    own = sub.expected_events(T)
    assert events.node_preventive["sub"] == pytest.approx(
        own.system_planned_outages, rel=1e-6
    )
    assert events.node_corrective["sub"] == pytest.approx(
        own.system_failures, rel=1e-6
    )


def maintained(scale, shape, **more):
    return {
        "reliability": W([scale, shape]),
        "repairability": L([1.0, 0.5]),
        **more,
    }


def maintained_pair():
    """A parallel pair maintained in time: one on its age, one on a block
    schedule every 12 (its curve repeats with that period once settled;
    the other's settles later)."""
    return RepairableRBD(
        PARALLEL,
        {
            "a": maintained(
                40, 2.5, preventive={"interval": 15.0, "duration": E([1.0])}
            ),
            "b": maintained(
                45,
                2.0,
                preventive={
                    "interval": 12.0,
                    "policy": "block",
                    "duration": E([2.0]),
                },
            ),
        },
    )


def three_levels():
    """Timed maintenance at every level, three deep: the pair inside a
    line with a tested unit, that line beside a maintained unit."""
    middle = RepairableRBD(
        [("s", "x"), ("x", "y"), ("y", "t")],
        {
            "x": maintained_pair(),
            "y": maintained(
                60, 1.5, inspection={"interval": 9.0, "duration": E([4.0])}
            ),
        },
    )
    return RepairableRBD(
        PARALLEL,
        {
            "a": middle,
            "b": maintained(
                30, 2.0, preventive={"interval": 10.0, "duration": E([1.5])}
            ),
        },
        downtime_cost_rate=1.0,
    )


def test_a_nested_rbd_counted_a_rounding_past_a_block_replacement():
    # The pair's curves settle (the block replaced one repeating every 12)
    # after the window of the RBD it is in, so the pair's counts are
    # worked out to the window's end, at which the block replacement at
    # 96 is a rounding short: that end was taken for the end of the
    # period the counts repeat with, moved down to the replacement, and
    # the end, then past it, extended a negative number of periods (an
    # IndexError). It is counted as any other end: the replacement at 96
    # falls after a window of 96 or a rounding longer, and before one longer
    # than that.
    line = RepairableRBD(
        SERIES,
        {"a": maintained_pair(), "b": maintained(60, 1.5)},
    )
    T = np.array(
        [96.0, np.nextafter(96.0, np.inf), 96.0 * (1.0 + 1e-11), 96.0 + 1e-7]
    )
    events = line.expected_events(T)
    for field in ("system_failures", "system_planned_outages"):
        values = getattr(events, field)
        assert np.all(np.isfinite(values))
        assert values[0] == pytest.approx(values[1], rel=1e-12)
        assert values[2] == pytest.approx(values[3], rel=1e-6)
    for counts in (events.node_preventive["a"], events.system_planned_outages):
        assert counts[1] < counts[2]
    # One end at a time, the end a rounding past the replacement the
    # last: as all together.
    for k, end in enumerate(T):
        alone = line.expected_events(end)
        assert alone.node_preventive["a"] == pytest.approx(
            events.node_preventive["a"][k], rel=1e-9
        )


def test_three_levels_deep_counted_at_and_a_rounding_past_their_tasks():
    # The pair, two levels down, is counted to the middle line's window
    # ends: at 96, a block replacement's time, it raised the IndexError
    # too. Counted at 96 and a rounding past it (where the replacement falls
    # after the window), and a little further (where it falls in it), every
    # level's counts are as near each other's as the windows' lengths are.
    rbd = three_levels()
    ends = np.array(
        [96.0, np.nextafter(96.0, np.inf), 96.0 * (1.0 + 1e-11), 96.0 + 1e-7]
    )
    events = rbd.expected_events(ends)
    for values in (
        events.system_failures,
        events.system_planned_outages,
        events.node_failures["a"],
        events.node_preventive["a"],
    ):
        assert np.all(np.isfinite(values))
        assert values[0] == pytest.approx(values[1], rel=1e-12)
        assert values[2] == pytest.approx(values[3], rel=1e-6)
    assert events.node_preventive["a"][1] < events.node_preventive["a"][2]
