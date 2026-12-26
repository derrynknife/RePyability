"""Choosing maintenance intervals for a system target.

``RepairableRBD.optimal_replacement_intervals`` chooses each component's
age-replacement interval for the lowest long-run cost rate, the lowest that
keeps the system's availability to a target, or the highest availability
within a cost rate. The references: the single-component optimum
(``NonRepairable.find_optimal_replacement``) and brute force over a grid of
intervals.
"""

import itertools
import math
import warnings

import numpy as np
import pytest
import surpyval as surv
from scipy import special

from repyability import NonRepairable, RepairableRBD
from repyability.rbd import _hidden_life, _intervals

W = surv.Weibull.from_params
E = surv.Exponential.from_params
LN = surv.LogNormal.from_params


def pump(interval=1000.0, **extra):
    return {
        "reliability": W([1000, 2.5]),
        "repairability": LN([3.0, 0.5]),
        "replace_cost": 5000.0,
        "preventive": {
            "interval": interval,
            "duration": W([8, 3]),
            "cost": 1000.0,
        },
        **extra,
    }


@pytest.fixture(scope="module")
def plant():
    # A pump in series with a pair of pumps in parallel.
    return RepairableRBD(
        [("s", "a"), ("a", "b1"), ("a", "b2"), ("b1", "t"), ("b2", "t")],
        {"a": pump(), "b1": pump(), "b2": pump()},
        downtime_cost_rate=500.0,
    )


def grid_best(plant, feasible=lambda rbd: True):
    """The cheapest intervals on a grid (the pair given the same), and the
    cost rate."""
    best = (math.inf, None)
    for a, b in itertools.product(
        np.arange(500.0, 700.0, 10.0), np.arange(420.0, 700.0, 10.0)
    ):
        rbd = _intervals._with_intervals(
            plant, preventive={"a": a, "b1": b, "b2": b}
        )
        if feasible(rbd):
            best = min(best, (rbd.expected_cost_rate(), (a, b)))
    return best


def test_one_component_is_find_optimal_replacement():
    # Instant repair and replacement, no downtime cost: the component's own
    # cost rate, (c_p R(T) + c_u F(T)) / integral_0^T R.
    life = W([1000, 2.5])
    unit = NonRepairable(life)
    unit.set_costs_planned_and_unplanned(cp=1000.0, cu=5000.0)
    rbd = RepairableRBD(
        [("s", "c"), ("c", "t")],
        {
            "c": {
                "reliability": life,
                "repairability": "instant",
                "replace_cost": 5000.0,
                "preventive": {"interval": 800.0, "cost": 1000.0},
            }
        },
    )
    plan = rbd.optimal_replacement_intervals()
    assert plan.intervals["c"] == pytest.approx(
        unit.find_optimal_replacement(), rel=1e-3
    )
    assert plan.cost_rate == pytest.approx(
        unit.cost_rate(unit.find_optimal_replacement()), rel=1e-8
    )
    assert plan.availability == 1.0


def test_the_cheapest_intervals(plant):
    plan = plant.optimal_replacement_intervals()
    grid_cost, (a, b) = grid_best(plant)
    assert plan.cost_rate <= grid_cost + 1e-9
    assert plan.intervals["a"] == pytest.approx(a, abs=15.0)
    assert plan.intervals["b1"] == pytest.approx(b, abs=15.0)
    # The pump alone in the line is replaced later than a pump with a
    # standby: its replacements stop the plant too.
    assert plan.intervals["a"] > plan.intervals["b1"] + 50.0
    assert plan.intervals["b1"] == pytest.approx(plan.intervals["b2"])
    again = _intervals._with_intervals(plant, preventive=plan.intervals)
    assert again.expected_cost_rate() == pytest.approx(plan.cost_rate)
    assert again.mean_availability() == pytest.approx(plan.availability)


def test_an_availability_target(plant):
    free = plant.optimal_replacement_intervals()
    target = 0.98035
    plan = plant.optimal_replacement_intervals(min_availability=target)
    assert plan.availability >= target
    assert plan.cost_rate > free.cost_rate
    grid_cost, _ = grid_best(
        plant, lambda rbd: rbd.mean_availability() >= target
    )
    assert plan.cost_rate <= grid_cost + 1e-9


def test_a_target_out_of_reach(plant):
    with pytest.raises(
        ValueError, match=r"the most any intervals give is 0\.98"
    ):
        plant.optimal_replacement_intervals(min_availability=0.99)
    with pytest.raises(ValueError, match="the least any intervals cost is 20"):
        plant.optimal_replacement_intervals(max_cost_rate=10.0)


def test_a_cost_cap(plant):
    free = plant.optimal_replacement_intervals()
    cap = free.cost_rate * 1.001
    plan = plant.optimal_replacement_intervals(max_cost_rate=cap)
    assert plan.cost_rate <= cap
    assert plan.availability >= free.availability
    best = max(
        rbd.mean_availability()
        for rbd in (
            _intervals._with_intervals(
                plant, preventive={"a": a, "b1": b, "b2": b}
            )
            for a, b in itertools.product(
                np.arange(560.0, 660.0, 10.0), np.arange(460.0, 660.0, 10.0)
            )
        )
        if rbd.expected_cost_rate() <= cap
    )
    assert plan.availability >= best - 1e-9


def test_a_memoryless_unit_is_never_replaced():
    rbd = RepairableRBD(
        [("s", "c"), ("c", "t")],
        {
            "c": {
                "reliability": E([1e-3]),
                "repairability": E([0.1]),
                "replace_cost": 500.0,
                "preventive": {"interval": 500.0, "cost": 100.0},
            }
        },
        downtime_cost_rate=10.0,
    )
    plan = rbd.optimal_replacement_intervals()
    assert plan.intervals["c"] == math.inf


# A life whose units mostly end early, or in two modes, has a cost rate with
# a dip at a young age and another (or a floor) far beyond it. The up time to
# an age, the integral of its survival function, is worked out from its
# partial mean.


def weibull_up(age, scale, shape):
    """Integral of a Weibull's survival function to ``age``."""
    a = 1.0 / shape
    whole = scale * special.gamma(1.0 + a)
    return whole * special.gammainc(a, (age / scale) ** shape)


def early_and_late(age):
    """30% of units wear out at some 2,000 h, the others at 20,000 h: the
    share failed by ``age``, and the mean time up to it."""
    failed = 0.3 * -np.expm1(-((age / 2000.0) ** 2))
    failed += 0.7 * -np.expm1(-((age / 20000.0) ** 4))
    up = 0.3 * weibull_up(age, 2000.0, 2.0)
    return failed, up + 0.7 * weibull_up(age, 20000.0, 4.0)


def skewed(age, mu=7.0, sigma=1.3):
    """The same of a lognormal life."""
    z = (np.log(age) - mu) / sigma
    early = np.exp(mu + 0.5 * sigma**2) * special.ndtr(z - sigma)
    return special.ndtr(z), early + age * special.ndtr(-z)


MODES = surv.MixtureModel.from_params(
    surv.Weibull, [[2000.0, 2.0], [20000.0, 4.0]], [0.3, 0.7]
)
TWO_DIPS = [(MODES, early_and_late), (LN([7.0, 1.3]), skewed)]
AGES = np.geomspace(0.1, 1e7, 20001)


def cheapest(life, cp, cu):
    """The least of ``(cp R + cu F) / up`` over the ages, and its age."""
    failed, up = life(AGES)
    rates = (cp * (1.0 - failed) + cu * failed) / up
    i = int(np.argmin(rates))
    return rates[i], AGES[i]


def replaced(life, cp, cu, interval=5000.0):
    return {
        "reliability": life,
        "repairability": "instant",
        "replace_cost": cu,
        "preventive": {
            "interval": interval,
            "duration": "instant",
            "cost": cp,
        },
    }


@pytest.mark.parametrize("life, curve", TWO_DIPS)
@pytest.mark.parametrize("interval", [50.0, 5000.0, 5e5])
def test_the_best_of_the_dips_is_found(life, curve, interval):
    # Whichever interval the search is given to start from. (From 5,000 h
    # it ran down into the far dip of the first life, and to no
    # replacement of the second: 2.6 and 4 times the least cost.)
    rbd = RepairableRBD(
        [("s", "u"), ("u", "t")],
        {"u": replaced(life, 1.0, 1000.0, interval)},
    )
    plan = rbd.optimal_replacement_intervals()
    least, age = cheapest(curve, 1.0, 1000.0)
    assert plan.cost_rate == pytest.approx(least, rel=1e-6)
    assert plan.intervals["u"] == pytest.approx(age, rel=0.01)


def test_the_best_of_the_dips_of_several_components():
    # With nothing priced but the parts themselves, a line's cost rate is
    # their sum, so each is best replaced as it would be alone.
    parts = {
        "early": (MODES, early_and_late, 1.0, 1000.0),
        "skewed": (LN([7.0, 1.3]), skewed, 1.0, 1000.0),
        "plain": (
            W([1000.0, 2.5]),
            lambda age: (
                -np.expm1(-((age / 1000.0) ** 2.5)),
                weibull_up(age, 1000.0, 2.5),
            ),
            20.0,
            100.0,
        ),
    }
    line = ["s", *parts, "t"]
    rbd = RepairableRBD(
        list(zip(line, line[1:])),
        {n: replaced(life, *costs) for n, (life, _, *costs) in parts.items()},
    )
    plan = rbd.optimal_replacement_intervals()
    best = {
        n: cheapest(curve, *costs) for n, (_, curve, *costs) in parts.items()
    }
    assert plan.cost_rate == pytest.approx(
        sum(least for least, _ in best.values()), rel=1e-6
    )
    for node, (_, age) in best.items():
        assert plan.intervals[node] == pytest.approx(age, rel=0.01)


@pytest.mark.parametrize("dead", [0.0, 0.2])
def test_a_part_not_worth_replacing_is_never_replaced(dead):
    # A replacement costs nearly what a failure does, and may be dead on
    # arrival as any new unit. (It was given an interval of 886,227 h, a
    # thousand lives; and with a share dead, of 9,140 h.)
    life = surv.Weibull.from_params([1000.0, 2.0], f0=dead)
    rbd = RepairableRBD(
        [("s", "u"), ("u", "t")], {"u": replaced(life, 90.0, 100.0)}
    )
    plan = rbd.optimal_replacement_intervals()
    assert plan.intervals == {"u": math.inf}
    mean = (1.0 - dead) * 1000.0 * math.gamma(1.5)
    assert plan.cost_rate == pytest.approx(100.0 / mean, rel=1e-9)


def test_replacing_without_end_warns():
    # Its downtime is not priced, and a replacement costs less an hour than
    # a failure: the cheapest is to be replacing the unit all the time.
    spec = replaced(E([1e-3]), 1.0, 1000.0)
    spec["preventive"]["duration"] = E([0.1])
    rbd = RepairableRBD([("s", "u"), ("u", "t")], {"u": spec})
    with pytest.warns(UserWarning, match="component 'u'.* is the shortest"):
        plan = rbd.optimal_replacement_intervals()
    assert plan.cost_rate == pytest.approx(0.1, rel=1e-3)
    with pytest.warns(UserWarning, match="price"):
        rbd.optimal_replacement_intervals()


def test_only_the_named_components_change(plant):
    plan = plant.optimal_replacement_intervals(nodes=["a"])
    assert set(plan.intervals) == {"a"}
    fixed = _intervals._with_intervals(
        plant, preventive={"a": plan.intervals["a"]}
    )
    assert fixed.expected_cost_rate() == pytest.approx(plan.cost_rate)


def test_what_it_refuses(plant):
    with pytest.raises(ValueError, match="at most one"):
        plant.optimal_replacement_intervals(
            min_availability=0.9, max_cost_rate=30.0
        )
    with pytest.raises(ValueError, match="not a component under age"):
        plant.optimal_replacement_intervals(nodes=["s"])
    with pytest.raises(ValueError, match=r"min_availability must be"):
        plant.optimal_replacement_intervals(min_availability=1.5)
    block = RepairableRBD(
        [("s", "c"), ("c", "t")],
        {"c": pump(preventive={"interval": 500.0, "policy": "block"})},
        downtime_cost_rate=500.0,
    )
    with pytest.raises(ValueError, match="No component is under age"):
        block.optimal_replacement_intervals()
    unpriced = RepairableRBD(
        [("s", "c"), ("c", "t")],
        {
            "c": {
                "reliability": W([1000, 2.5]),
                "repairability": LN([3.0, 0.5]),
                "preventive": {"interval": 500.0},
            }
        },
    )
    with pytest.raises(ValueError, match="Nothing is priced"):
        unpriced.optimal_replacement_intervals()


# -- replacement on a calendar (#230) -----------------------------------------

CALENDAR = [250.0, 500.0, 750.0, math.inf]


def calendar_best(plant, allowed, feasible=lambda rbd: True):
    """The cheapest combination of ``allowed`` intervals, by brute force."""
    best = (math.inf, None)
    for combination in itertools.product(allowed, repeat=3):
        intervals = dict(zip(["a", "b1", "b2"], combination))
        rbd = _intervals._with_intervals(plant, preventive=intervals)
        if feasible(rbd):
            best = min(best, (rbd.expected_cost_rate(), combination))
    return best


def test_replacement_intervals_from_a_calendar(plant):
    plan = plant.optimal_replacement_intervals(allowed=CALENDAR)
    cost, combination = calendar_best(plant, CALENDAR)
    assert tuple(plan.intervals.values()) == combination
    assert plan.cost_rate == pytest.approx(cost, rel=1e-12)
    # The calendar's best costs no less than the continuous search's.
    assert plan.cost_rate >= plant.optimal_replacement_intervals().cost_rate


def test_replacement_intervals_from_a_calendar_per_node(plant):
    allowed = {"a": [750.0], "b1": CALENDAR, "b2": [500.0, math.inf]}
    plan = plant.optimal_replacement_intervals(allowed=allowed)
    assert plan.intervals["a"] == 750.0
    assert plan.intervals["b2"] in (500.0, math.inf)
    target = plant.optimal_replacement_intervals(
        allowed=CALENDAR, min_availability=0.98
    )
    _, combination = calendar_best(
        plant, CALENDAR, lambda rbd: rbd.mean_availability() >= 0.98
    )
    assert target.availability >= 0.98
    assert tuple(target.intervals.values()) == combination


@pytest.mark.parametrize(
    "allowed, match",
    [
        ([0.0, 500.0], "positive numbers \\(inf for never\\)"),
        ([-1.0], "positive numbers"),
        ({"a": [500.0]}, "no intervals for node 'b1'"),
        ({"a": [500.0], "b1": [], "b2": [500.0]}, "no intervals"),
    ],
)
def test_what_a_calendar_refuses(plant, allowed, match):
    with pytest.raises(ValueError, match=match):
        plant.optimal_replacement_intervals(allowed=allowed)


def test_integer_node_names():
    rbd = RepairableRBD(
        [("s", 1), (1, "t")], {1: pump()}, downtime_cost_rate=500.0
    )
    plan = rbd.optimal_replacement_intervals()
    assert set(plan.intervals) == {1}


# -- Proof-test intervals -----------------------------------------------------

CALENDAR = [730.0, 2190.0, 4380.0, 8760.0, 17520.0]  # 1, 3, 6, 12, 24 months


def valve(interval=8760.0, rate=2e-6, cost=500.0, **extra):
    return {
        "reliability": E([rate]),
        "repairability": "instant",
        "inspection": {"interval": interval, "cost": cost},
        **extra,
    }


def one_valve(**kwargs):
    return RepairableRBD([("s", "v"), ("v", "t")], {"v": valve(**kwargs)})


def two_valves(**kwargs):
    return RepairableRBD(
        [("s", "v1"), ("s", "v2"), ("v1", "t"), ("v2", "t")],
        {"v1": valve(**kwargs), "v2": valve(**kwargs)},
    )


def test_one_inspected_component_by_formula():
    # Testing costs c_i per test; each hour the unit lies failed costs c_d:
    # the cost rate c_i / tau + c_d U(tau) is least near
    # sqrt(2 c_i / (lambda c_d)).
    lam, c_i, c_d = 1e-4, 2000.0, 500.0
    rbd = RepairableRBD(
        [("s", "p"), ("p", "t")],
        {"p": valve(interval=100.0, rate=lam, cost=c_i, downtime_cost=c_d)},
    )
    plan = rbd.optimal_inspection_intervals()

    def rate(tau):
        down = 1.0 + math.expm1(-lam * tau) / (lam * tau)
        return c_i / tau + c_d * down

    taus = np.linspace(200.0, 400.0, 20001)
    brute = taus[np.argmin([rate(tau) for tau in taus])]
    assert plan.intervals["p"] == pytest.approx(brute, rel=1e-3)
    assert plan.cost_rate == pytest.approx(rate(brute), rel=1e-9)
    assert plan.intervals["p"] == pytest.approx(
        math.sqrt(2 * c_i / (lam * c_d)), rel=0.05
    )


def rate_tested(tau, lam, test, found, down):
    """The cost rate of a unit of failure rate ``lam`` tested every
    ``tau``, its failure costing ``found`` and each hour of it ``down``."""
    failed = -np.expm1(-lam * tau)
    return (test + found * failed) / tau + down * (1.0 - failed / (lam * tau))


# A failure costs 1,000 to put right and 2 an hour until it is found: a life
# of 1,000 h on average. Never finding one costs 2 an hour, so a test pays
# while it costs less than the 1,000 h * 2 a failure costs hidden for good,
# less the repair.
@pytest.mark.parametrize("test, pays", [(950.0, True), (1050.0, False)])
@pytest.mark.parametrize("interval", [10.0, 1000.0, 1e5])
def test_tests_that_cost_more_than_they_save_are_never_made(
    test, pays, interval
):
    rbd = RepairableRBD(
        [("s", "v"), ("v", "t")],
        {
            "v": valve(
                interval=interval,
                rate=1e-3,
                cost=test,
                replace_cost=1000.0,
                downtime_cost=2.0,
            )
        },
    )
    plan = rbd.optimal_inspection_intervals()
    taus = np.geomspace(10.0, 1e6, 200001)
    rates = rate_tested(taus, 1e-3, test, 1000.0, 2.0)
    assert plan.cost_rate == pytest.approx(min(rates.min(), 2.0), rel=1e-8)
    if pays:
        best = taus[np.argmin(rates)]
        assert plan.intervals["v"] == pytest.approx(best, rel=0.01)
        assert plan.cost_rate < 2.0
        return
    # (Its interval was the longest looked at, 10,000 h, and its cost rate
    # above that of leaving it alone.)
    assert plan.intervals == {"v": math.inf}
    assert plan.offsets == {"v": math.inf}
    assert plan.availability == 0.0
    # What takes an interval back says what to do instead.
    with pytest.raises(ValueError, match="among the broken_nodes"):
        rbd.with_intervals(plan)
    assert rbd.expected_cost_rate(broken_nodes=["v"]) == plan.cost_rate


def test_never_testing_costs_the_downtime_from_the_failure_on():
    # At a discount rate, the equivalent annual cost of a unit left failed
    # is the downtime's from its failure on, 2 lam / (lam + r).
    rbd = RepairableRBD(
        [("s", "v"), ("v", "t")],
        {"v": valve(1000.0, rate=1e-3, cost=3000.0, downtime_cost=2.0)},
    )
    plan = rbd.optimal_inspection_intervals(
        objective="eac", discount_rate=1e-4
    )
    assert plan.intervals == {"v": math.inf}
    assert plan.objective_value == pytest.approx(2.0 / 1.1, rel=1e-9)


def test_an_interval_at_the_end_of_the_search_warns():
    # Tests that cost nothing and take no time are best made without end.
    rbd = RepairableRBD(
        [("s", "v"), ("v", "t")],
        {"v": valve(1000.0, rate=1e-3, cost=0.0, downtime_cost=2.0)},
    )
    with pytest.warns(UserWarning, match="component 'v'.* is the shortest"):
        rbd.optimal_inspection_intervals()


def test_the_least_a_cost_target_needs_is_given():
    rbd = RepairableRBD(
        [("s", "v"), ("v", "t")],
        {"v": valve(1000.0, rate=1e-3, cost=5.0, downtime_cost=2.0)},
    )
    rates = rate_tested(np.geomspace(1.0, 1e5, 20001), 1e-3, 5.0, 0.0, 2.0)
    with pytest.raises(ValueError, match=f"cost is {rates.min():.5g}"):
        rbd.optimal_inspection_intervals(max_cost_rate=0.1)


def test_redundancy_lets_the_tests_be_rarer():
    # PFDavg at most 1e-3: about lambda tau / 2 for one valve, (lambda tau)^2
    # / 3 for two tested together.
    target = 1.0 - 1e-3
    one = one_valve().optimal_inspection_intervals(
        allowed=CALENDAR, min_availability=target
    )
    two = two_valves().optimal_inspection_intervals(
        allowed=CALENDAR, min_availability=target
    )
    assert one.intervals == {"v": 730.0}
    assert two.intervals == {"v1": 17520.0, "v2": 17520.0}
    assert one.availability >= target and two.availability >= target
    assert 1.0 - two.availability == pytest.approx(
        (2e-6 * 17520.0) ** 2 / 3, rel=0.03
    )


def test_every_combination_is_tried():
    # Two valves with different costs: the method against enumeration.
    rbd = RepairableRBD(
        [("s", "v1"), ("s", "v2"), ("v1", "t"), ("v2", "t")],
        {"v1": valve(cost=500.0), "v2": valve(cost=2000.0, rate=5e-6)},
        downtime_cost_rate=5000.0,
    )
    target = 1.0 - 2e-4
    plan = rbd.optimal_inspection_intervals(
        allowed=CALENDAR, min_availability=target
    )
    best = (math.inf, None)
    for a, b in itertools.product(CALENDAR, CALENDAR):
        design = _intervals._with_intervals(rbd, inspection={"v1": a, "v2": b})
        if design.mean_availability() >= target:
            best = min(best, (design.expected_cost_rate(), (a, b)))
    assert (plan.intervals["v1"], plan.intervals["v2"]) == best[1]
    assert plan.cost_rate == pytest.approx(best[0])


def test_the_local_search_on_many_combinations(monkeypatch):
    # Force the local search on a problem small enough to enumerate.
    import repyability.rbd._intervals as module

    rbd = two_valves()
    exhaustive = rbd.optimal_inspection_intervals(
        allowed=CALENDAR, min_availability=1.0 - 1e-4
    )
    monkeypatch.setattr(module, "_MAX_COMBINATIONS", 1)
    local = rbd.optimal_inspection_intervals(
        allowed=CALENDAR, min_availability=1.0 - 1e-4
    )
    # The valves are alike, so the intervals may come out swapped.
    assert sorted(local.intervals.values()) == sorted(
        exhaustive.intervals.values()
    )
    assert local.cost_rate == pytest.approx(exhaustive.cost_rate)
    assert local.availability >= 1.0 - 1e-4


def test_a_cost_cap_on_the_tests():
    # Within 0.1 per hour of tests, the most available two-valve schedule.
    plan = two_valves().optimal_inspection_intervals(
        allowed=CALENDAR, max_cost_rate=0.1
    )
    assert plan.cost_rate <= 0.1
    for a, b in itertools.product(CALENDAR, CALENDAR):
        design = _intervals._with_intervals(
            two_valves(), inspection={"v1": a, "v2": b}
        )
        if design.expected_cost_rate() <= 0.1:
            assert design.mean_availability() <= plan.availability + 1e-15


@pytest.mark.parametrize(
    "guaranteed, downtime, price",
    [
        (500.0, 50.0, 10.0),
        (500.0, 1.0, 10.0),
        (2493.0, 119.0, 1.6),
        # (A search that strays to tests too often for so long a life to be
        # followed through them has no need to.)
        (2711.4, 0.128, 25.938),
    ],
)
def test_the_best_of_many_dips_is_found(guaranteed, downtime, price):
    # A unit is sure to work for its first hours, and then fails at a steady
    # rate, so its failure waits for more or less of an interval by how many
    # intervals fill those hours, and the cost dips once for each number.
    # Replaced at the test that finds it, a unit has a test at each multiple
    # of the interval up to that one.
    mean = 1000.0

    def rate(interval):
        sure = np.floor(guaranteed / interval) + 1.0  # up to then
        late = np.exp((guaranteed - sure * interval) / mean)
        tests = sure + late / -np.expm1(-interval / mean)
        cycle = tests * interval
        off = cycle - guaranteed - mean
        return (price * tests + 1000.0 + downtime * off) / cycle

    life = surv.Exponential.from_params([1.0 / mean], gamma=guaranteed)
    spec = {
        "reliability": life,
        "repairability": "instant",
        "inspection": {"interval": 100.0, "cost": price},
        "repair_cost": 1000.0,
        "downtime_cost": downtime,
    }
    rbd = RepairableRBD([("s", "v"), ("v", "t")], {"v": spec})
    plan = rbd.optimal_inspection_intervals()
    # (Never tested, it is failed for good.)
    least = min(rate(np.geomspace(5.0, 20000.0, 200_001)).min(), downtime)
    np.testing.assert_allclose(plan.cost_rate, least, rtol=1e-6)


@pytest.mark.parametrize("most, unsure", [(100, True), (200_000, False)])
def test_a_search_cut_short_says_so(monkeypatch, most, unsure):
    # The best interval is well above the shortest looked at, but where the
    # values at one shorter still cannot be worked out, a unit that is
    # guaranteed for a time may have a deeper dip among those.
    monkeypatch.setattr(_hidden_life, "MAX_INTERVALS", most)
    spec = {
        "reliability": W([1000.0, 2.0], gamma=700.0),
        "repairability": "instant",
        "inspection": {"interval": 100.0, "cost": 1.0},
    }
    rbd = RepairableRBD(
        [("s", "v"), ("v", "t")], {"v": spec}, downtime_cost_rate=1.0
    )
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        plan = rbd.optimal_inspection_intervals()
    assert plan.intervals["v"] == pytest.approx(57.345, rel=1e-3)
    unsaid = [str(w.message) for w in said]
    assert any("A shorter one may be better" in w for w in unsaid) == unsure


def test_what_the_inspection_choice_refuses():
    with pytest.raises(ValueError, match="More than one component"):
        two_valves().optimal_inspection_intervals()
    with pytest.raises(ValueError, match="not a component of the RBD"):
        two_valves().optimal_inspection_intervals(
            nodes=["s"], allowed=CALENDAR
        )
    with pytest.raises(ValueError, match="positive, finite"):
        two_valves().optimal_inspection_intervals(allowed=[730.0, -1.0])
    with pytest.raises(ValueError, match="no intervals for node 'v2'"):
        two_valves().optimal_inspection_intervals(allowed={"v1": CALENDAR})
    with pytest.raises(
        ValueError, match="the most the allowed intervals give"
    ):
        one_valve().optimal_inspection_intervals(
            allowed=CALENDAR, min_availability=1.0 - 1e-5
        )
    with pytest.raises(ValueError, match="No component has hidden failures"):
        RepairableRBD(
            [("s", "c"), ("c", "t")], {"c": pump()}
        ).optimal_inspection_intervals()
