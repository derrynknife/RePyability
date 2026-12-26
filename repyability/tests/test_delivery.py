"""What a repairable system delivers against a demand that varies over time
(``RepairableRBD.delivery``, ``DemandSchedule``): against closed forms,
systems walked by hand an hour at a time, and the simulations themselves."""

import json
import math

import numpy as np
import pytest
import surpyval as surv

from repyability import (
    CapacityDistribution,
    CCFGroup,
    DegradingNode,
    DemandSchedule,
    MarkovComponent,
    NodeState,
    NonRepairableRBD,
    PerfectReliability,
    RepairableRBD,
    Shocks,
)
from repyability.rbd import _delivery


def E(rate):
    return surv.Exponential.from_params([rate])


def W(parameters):
    return surv.Weibull.from_params(parameters)


def fixed(time):
    return surv.ExactEventTime.from_params([time])


def parallel(units, **options):
    """Units side by side, each ``(life, repair, capacity)``, by name."""
    return RepairableRBD(
        [edge for name in units for edge in (("s", name), (name, "t"))],
        {
            name: {"reliability": life, "repairability": repair}
            for name, (life, repair, _) in units.items()
        },
        capacity={name: size for name, (_, _, size) in units.items()},
        **options,
    )


def pumps(count=3, **options):
    """Pumps of 50, each failing every 500 hours and repaired in 20."""
    unit = (E(1 / 500), E(1 / 20), 50.0)
    return parallel({f"p{i}": unit for i in range(count)}, **options)


DAY = DemandSchedule([0.0, 6.0, 22.0], [60.0, 140.0, 60.0], 24.0)


# --- The schedule ------------------------------------------------------------


def test_each_step_lasts_until_the_next():
    once = DemandSchedule([0, 10, 30], [5, 0, 7])
    times = [0, 9.999, 10, 29.999, 30, 1e9]
    assert once.demand_at(times).tolist() == [5, 5, 0, 0, 7, 7]
    assert once.demand_at(12).tolist() == [0]
    assert once.mean == 7.0
    assert DAY.demand_at([0, 6, 21.9, 22, 24, 30]).tolist() == [
        60,
        140,
        140,
        60,
        60,
        140,
    ]
    assert DAY.mean == pytest.approx((8 * 60 + 16 * 140) / 24)


@pytest.mark.parametrize("period", [0.1, 0.7, 24.0, 1 / 3, 1e-6, 8766.0])
def test_a_time_is_in_the_step_that_holds_it(period):
    # The steps and demand_at agree at every step's start and at the
    # numbers either side of it, wherever rounding leaves the periods.
    demand = DemandSchedule(
        [0.0, 0.3 * period, 0.6 * period], [1.0, 2.0, 3.0], period
    )
    starts, ends, demands = demand.steps(200.4 * period)
    assert starts[0] == 0.0 and ends[-1] == 200.4 * period
    assert np.array_equal(starts[1:], ends[:-1]) and np.all(ends > starts)
    assert demands.tolist() == ([1.0, 2.0, 3.0] * 201)[: len(starts)]
    assert np.array_equal(demand.demand_at(starts), demands)
    before = np.nextafter(starts[1:], 0.0)
    assert np.array_equal(demand.demand_at(before), demands[:-1])


@pytest.mark.parametrize(
    "arguments, message",
    [
        (([1.0], [5.0]), "increasing, the first 0"),
        (([0.0, 5.0, 5.0], [1.0, 2.0, 3.0]), "increasing, the first 0"),
        (([0.0, math.inf], [1.0, 2.0]), "increasing, the first 0"),
        (([], []), "increasing, the first 0"),
        (([0.0, 5.0], [1.0]), "each of its 2 times"),
        (([0.0], [-1.0]), "at least 0"),
        (([0.0], [math.nan]), "a finite number"),
        (([0.0, 5.0], [0.0, 0.0]), "one of them above 0"),
        (([0.0, 5.0], [1.0, 2.0], 5.0), "past the start of the last one"),
        (([0.0], [1.0], math.inf), "a finite number"),
        (([0.0], [1.0], "24"), "a finite number"),
    ],
)
def test_what_is_no_schedule_is_refused(arguments, message):
    with pytest.raises(ValueError, match=message):
        DemandSchedule(*arguments)


def test_text_and_functions_are_no_steps():
    with pytest.raises(TypeError, match="times must be numbers"):
        DemandSchedule(["0"], [1.0])
    with pytest.raises(TypeError, match="steps of plain numbers"):
        DemandSchedule(lambda t: 1.0, [1.0])


def test_a_schedule_is_plain_data():
    data = json.loads(json.dumps(DAY.to_dict()))
    again = DemandSchedule.from_dict(data)
    assert again == DAY and hash(again) == hash(DAY)
    assert eval(repr(DAY)) == DAY
    assert again != DemandSchedule([0.0, 6.0, 22.0], [60.0, 140.0, 60.0])
    assert DAY != "day"


# --- Several demands of one distribution -------------------------------------


def test_a_demand_for_each_time():
    plant, x = pumps(), np.array([0.0, 3.0, 12.0, 30.0, 47.0])
    capacity, demands = plant.point_capacity(x), DAY.demand_at(x)
    each = [plant.point_capacity(t) for t in x]
    assert capacity.meets(demands).tolist() == pytest.approx(
        [one.meets(d) for one, d in zip(each, demands)], rel=1e-14
    )
    assert capacity.delivered_fraction(demands).tolist() == pytest.approx(
        [one.delivered_fraction(d) for one, d in zip(each, demands)], rel=1e-14
    )
    unit = {f"p{i}": E(1 / 500) for i in range(2)}
    new = NonRepairableRBD(
        [("s", "p0"), ("s", "p1"), ("p0", "t"), ("p1", "t")],
        unit,
        capacity={"p0": 100, "p1": 100},
    )
    up = np.exp(-x / 500)
    night = 1 - (1 - up) ** 2
    assert new.capacity_distribution(x).meets(demands) == pytest.approx(
        np.where(demands == 60, night, up**2)
    )


def test_any_number_of_demands_at_one_time():
    capacity = CapacityDistribution(
        np.array([0.0, 50.0, 100.0]), np.array([0.1, 0.3, 0.6])
    )
    assert capacity.meets([0, 50, 51, 100, 101]).tolist() == pytest.approx(
        [1.0, 0.9, 0.6, 0.6, 0.0]
    )
    assert capacity.delivered_fraction([50, 100]).tolist() == pytest.approx(
        [0.9, 0.75]
    )
    assert capacity.meets([]).size == 0


def test_demands_that_are_not_one_for_each_time_are_refused():
    capacity = pumps().point_capacity([1.0, 2.0])
    with pytest.raises(ValueError, match="each of the 2 times .*; got 3"):
        capacity.meets([1.0, 2.0, 3.0])
    with pytest.raises(TypeError, match="demand must be numbers"):
        capacity.meets(["1", "2"])
    with pytest.raises(ValueError, match="positive, finite"):
        capacity.delivered_fraction([1.0, 0.0])


# --- What is delivered, worked out -------------------------------------------


def down_until(t, fails, mended):
    """How long a unit new at 0 is down by ``t``, on average."""
    both = fails + mended
    return fails / both * (t + np.expm1(-both * t) / both)


@pytest.mark.parametrize("fails", [1 / 500, 1e-9])
@pytest.mark.parametrize("t", [3.0, 24.0, 100.0, 8760.0])
def test_one_unit_against_its_closed_form(fails, t):
    # Down, the unit delivers nothing; up, all but what it cannot carry.
    # (A failure rate of 1e-9 leaves a shortfall that one less the
    # delivered fraction would lose.)
    mended, demand = 1 / 20, DemandSchedule([0, 6, 22], [60, 100, 0], 24.0)
    plant = parallel({"p": (E(fails), E(mended), 100.0)})
    starts, ends, asked = demand.steps(t)
    down = down_until(ends, fails, mended) - down_until(starts, fails, mended)
    got = plant.delivery(demand, t)
    assert got.method == "exact" and got.window == t
    assert got.mc_samples is None and got.standard_errors is None
    assert got.demanded == pytest.approx(asked @ (ends - starts), rel=1e-14)
    assert got.shortfall == pytest.approx(asked @ down, rel=1e-8)
    assert got.time_short == pytest.approx((asked > 0) @ down, rel=1e-8)
    assert got.met == pytest.approx(1 - got.time_short / t, rel=1e-12)
    assert got.delivered == pytest.approx(got.demanded - got.shortfall)
    assert got.delivered_fraction == got.delivered / got.demanded


def test_the_long_run_weighs_each_demand_by_its_time():
    # Three pumps of 50: short by day (140) of two or fewer, by night (60)
    # of one or none.
    up = 25 / 26
    chance = [math.comb(3, k) * up**k * (1 - up) ** (3 - k) for k in range(4)]
    short = {
        d: sum(p * max(d - 50 * k, 0) for k, p in enumerate(chance))
        for d in (60, 140)
    }
    got = pumps().delivery(DAY)
    assert got.window is None and got.method == "exact"
    assert got.demanded == pytest.approx(DAY.mean)
    assert got.shortfall == pytest.approx((short[60] + 2 * short[140]) / 3)
    assert got.time_short == pytest.approx(
        (sum(chance[:2]) + 2 * sum(chance[:3])) / 3
    )
    # A window long enough comes to it, and a demand that stops changing
    # leaves its last.
    years = pumps().delivery(DAY, 2.4e6)
    assert years.shortfall / 2.4e6 == pytest.approx(got.shortfall, rel=1e-4)
    last = pumps().delivery(DemandSchedule([0, 5], [60, 140]))
    assert last.shortfall == pytest.approx(short[140])


def test_a_demand_that_never_changes_is_mission_capacity_s():
    plant, t = pumps(), 720.0
    exact = plant.mission_capacity(t)
    got = plant.delivery(120, t)
    assert got.delivered_fraction == pytest.approx(
        exact.delivered_fraction(120), rel=1e-13
    )
    assert got.met == pytest.approx(exact.meets(120), rel=1e-13)
    # However often it is said again.
    again = plant.delivery(DemandSchedule([0, 3], [120, 120], 7.0), t)
    assert again.shortfall == pytest.approx(got.shortfall, rel=1e-11)
    ever = plant.capacity_distribution()
    assert plant.delivery(120).delivered_fraction == pytest.approx(
        ever.delivered_fraction(120), rel=1e-14
    )


@pytest.mark.parametrize("how", [{}, {"method": "simulate", "mc_samples": 2}])
def test_a_demand_within_rounding_of_the_capacity_is_met(how):
    # 0.1 + 0.2 is asked for by day of a unit of 0.3, a rounding less.
    one = parallel({"a": (fixed(1e9), fixed(1.0), 0.3)})
    got = one.delivery(
        DemandSchedule([0, 12], [0.1 + 0.2, 0.1], 24), 96, **how
    )
    assert got.time_short == 0.0 and got.shortfall == 0.0
    assert got.met == pytest.approx(1.0, rel=1e-15)


def test_from_a_state_and_with_nodes_held():
    plant = pumps()
    # Two pumps down at 0: at first the day's demand is not met.
    state = {n: NodeState(alive=False) for n in ("p0", "p1")}
    day = DemandSchedule([0.0], [140.0])
    fresh, hurt = plant.delivery(day, 1.0), plant.delivery(
        day, 1.0, state=state
    )
    assert fresh.met > 0.99 and hurt.met < 0.05
    assert hurt.shortfall == pytest.approx(
        140
        - 140
        * plant.mission_capacity(1.0, state=state).delivered_fraction(140)
    )
    # With one held down the other two are never enough by day.
    held = plant.delivery(DAY, 240.0, broken_nodes=["p0"])
    assert held.time_short >= 160.0
    all_up = plant.delivery(DAY, 240.0, working_nodes=list(plant.nodes))
    assert (all_up.shortfall, all_up.met) == (0.0, 1.0)


def test_nothing_asked_for_in_the_window():
    late = DemandSchedule([0.0, 100.0], [0.0, 50.0])
    got = pumps().delivery(late, 50.0)
    assert (got.demanded, got.delivered, got.shortfall) == (0.0, 0.0, 0.0)
    assert math.isnan(got.delivered_fraction) and got.met == 1.0


# --- Simulated ---------------------------------------------------------------


def test_fixed_lives_walked_an_hour_at_a_time():
    # Every change falls on the hour, so that an hour's middle says what
    # each hour is like. b starts four hours old.
    demand = DemandSchedule([0, 5], [100.0, 40.0], 8.0)
    plant = parallel(
        {
            "a": (fixed(10.0), fixed(3.0), 60.0),
            "b": (fixed(7.0), fixed(2.0), 50.0),
        }
    )
    hours = np.arange(500)
    carried = 60.0 * (hours % 13 < 10) + 50.0 * ((hours + 4) % 9 < 7)
    asked = np.where(hours % 8 < 5, 100.0, 40.0)
    got = plant.delivery(
        demand,
        500.0,
        state={"b": NodeState(age=4.0)},
        method="simulate",
        mc_samples=3,
        seed=1,
    )
    assert got.method == "simulated" and got.mc_samples == 3
    assert got.demanded == asked.sum()
    assert got.delivered == pytest.approx(np.minimum(carried, asked).sum())
    assert got.shortfall == pytest.approx(np.maximum(asked - carried, 0).sum())
    assert got.time_short == pytest.approx((carried < asked).sum())
    assert got.met == pytest.approx((carried >= asked).mean())
    assert max(got.standard_errors.values()) < 1e-9


def test_simulated_beside_worked_out():
    exact = pumps().delivery(DAY, 2000.0)
    got = pumps().delivery(
        DAY, 2000.0, method="simulate", mc_samples=4000, seed=5
    )
    assert set(got.standard_errors) == {
        "delivered",
        "shortfall",
        "delivered_fraction",
        "time_short",
        "met",
    }
    for name, error in got.standard_errors.items():
        assert abs(got[name] - exact[name]) < 4 * error, name
    assert got.standard_errors["shortfall"] < 0.03 * exact.shortfall


def kinds():
    """Systems that carry something, of each kind the histories follow."""
    unit = {"reliability": W([200, 1.5]), "repairability": E(1 / 30)}
    units = {name: dict(unit) for name in "abc"}
    edges = [
        (end, n) if end == "s" else (n, end) for n in "abc" for end in "st"
    ]
    three = {"a": 60.0, "b": 50.0, "c": 40.0}
    yield "side by side", edges, units, {"capacity": three}
    levels = {**three, "a": {60.0: 0.7, 20.0: 0.3}}
    yield "one at several levels", edges, units, {"capacity": levels}
    chain = [("s", "a"), ("a", "b"), ("b", "t"), ("s", "c"), ("c", "t")]
    yield "in series", chain, units, {"capacity": three}
    vote = [("s", n) for n in "abc"] + [(n, "v") for n in "abc"] + [("v", "t")]
    yield "a vote", vote, {**units, "v": PerfectReliability()}, {
        "capacity": three,
        "k": {"v": 2},
    }
    yield "one crew", edges, units, {
        "capacity": three,
        "repair_crews": 1,
        "crew_hours": {"period": 24.0, "on": [(8, 16)]},
    }
    yield "a shared cause", edges, units, {
        "capacity": three,
        "ccf_groups": [CCFGroup(["a", "b"], Shocks(1e-3, 0.5, 2e-4))],
    }
    served = {**unit, "preventive": {"interval": 100.0, "duration": 6.0}}
    yield "maintained", edges, {**units, "b": served}, {"capacity": three}
    spare = {**unit, "standby": {"units": 2, "switching_probability": 0.9}}
    yield "a standby pair", edges, {**units, "c": spare}, {"capacity": three}


@pytest.mark.parametrize("name", [name for name, *_ in kinds()])
def test_it_simulates_what_availability_does(name):
    # Against a demand that never changes, the same simulations as
    # availability's, whose event loop adds up what is delivered itself,
    # deliver the same.
    edges, nodes, options = next(
        rest for kind, *rest in kinds() if kind == name
    )
    plant = RepairableRBD(edges, nodes, **options)
    run = {"mc_samples": 40, "seed": 3, "engine": "python"}
    for demand in (45.0, 100.0):
        got = plant.delivery(demand, 900.0, method="simulate", **run)
        loop = plant.availability(900.0, demand=demand, **run)
        assert 0.1 < got.delivered_fraction < 1.0
        assert got.delivered_fraction == pytest.approx(
            loop.sample_delivered_fraction, rel=1e-12
        )


def test_a_diagram_that_is_not_worked_out_is_simulated():
    plant = pumps(repair_crews=1, crew_hours={"period": 24.0, "on": [(8, 16)]})
    with pytest.raises(NotImplementedError):
        plant.delivery(DAY, 240.0, method="exact")
    got = plant.delivery(DAY, 240.0, mc_samples=50, seed=2)
    assert got.method == "simulated" and got.shortfall > 0.0


def test_a_run_in_pieces_is_the_run(monkeypatch):
    options = {"method": "simulate", "mc_samples": 50, "seed": 3}
    whole = pumps().delivery(DAY, 2000.0, **options)
    monkeypatch.setattr(_delivery, "_CHUNK", 7)
    assert pumps().delivery(DAY, 2000.0, **options) == whole


# --- What it does not take ---------------------------------------------------


def test_the_long_run_with_tests_on_a_calendar():
    # The tests fall at the same hour of the demand's day each time.
    tested = {
        "reliability": E(1 / 500),
        "repairability": E(1 / 20),
        "inspection": {"interval": 168.0},
    }
    plant = RepairableRBD(
        [("s", "p"), ("p", "t")], {"p": tested}, capacity={"p": 100.0}
    )
    with pytest.raises(NotImplementedError, match="Give a window t"):
        plant.delivery(DAY)
    assert plant.delivery(DAY, 8760.0).method == "exact"
    # A demand that never changes does not mind the hour.
    assert plant.delivery(80.0).met == pytest.approx(
        plant.capacity_distribution().meets(80.0)
    )


def test_the_long_run_of_fixed_lives_and_repairs():
    # Down for the last two of every twelve hours, when nothing is asked
    # for: the chance of being down is 1/6 at no hour of the demand's.
    plant = parallel({"p": (fixed(10.0), fixed(2.0), 100.0)})
    demand = DemandSchedule([0.0, 10.0], [100.0, 0.0], 12.0)
    with pytest.raises(NotImplementedError, match="after fixed times"):
        plant.delivery(demand)
    assert plant.delivery(demand, 1200.0).met == pytest.approx(1.0, abs=1e-3)
    nested = RepairableRBD(
        [("s", "n"), ("n", "t")], {"n": plant}, capacity={"n": 100.0}
    )
    with pytest.raises(NotImplementedError, match="after fixed times"):
        nested.delivery(demand)
    # Nor with a life of 10 or 22 hours, down at the same hours.
    lives = surv.MixtureModel.from_params(
        surv.ExactEventTime, [[10.0], [22.0]], [0.5, 0.5]
    )
    plant = parallel({"p": (lives, fixed(2.0), 100.0)})
    with pytest.raises(NotImplementedError, match="after fixed times"):
        plant.delivery(demand)
    # With a repair of no fixed length the hours spread out.
    plant = parallel({"p": (fixed(10.0), E(1 / 2), 100.0)})
    assert plant.delivery(demand).met == pytest.approx(1 - 10 / 12 / 6)


def test_more_steps_than_are_followed():
    with pytest.raises(NotImplementedError, match="3000000 steps .* shorter"):
        pumps().delivery(DAY, 24e6)


def test_capacities_that_histories_do_not_say():
    worn = DegradingNode([(50, E(1 / 100)), (25, E(1 / 100))])
    plant = RepairableRBD(
        [("s", "p"), ("p", "t")],
        {"p": {"reliability": worn, "repairability": E(1 / 20)}},
    )
    assert plant.delivery(DAY, 100.0).method == "exact"
    with pytest.raises(NotImplementedError, match="DegradingNode"):
        plant.delivery(DAY, 100.0, method="simulate")
    rates = {
        ("full", "half"): 0.01,
        ("half", "down"): 0.01,
        ("down", "full"): 0.1,
    }
    levels = {"full": 140.0, "half": 70.0, "down": 0.0}
    unit = MarkovComponent(list(levels), rates, capacity=levels)
    plant = RepairableRBD([("s", "p"), ("p", "t")], {"p": unit})
    assert plant.delivery(DAY, 100.0).method == "exact"
    with pytest.raises(NotImplementedError, match="only whether a node is up"):
        plant.delivery(DAY, 100.0, method="simulate")


@pytest.mark.parametrize(
    "arguments, options, error, message",
    [
        ((0.0, 10.0), {}, ValueError, "demand must be a positive"),
        (("60", 10.0), {}, ValueError, "or a DemandSchedule"),
        ((DAY, 0.0), {}, ValueError, "t must be a positive"),
        ((DAY, "10"), {}, ValueError, "t must be a positive"),
        ((DAY, 10.0), {"method": "guess"}, ValueError, "method must be"),
        ((DAY,), {"method": "simulate"}, ValueError, "give a window t"),
        ((DAY,), {"state": "stationary"}, ValueError, "give a window t"),
        ((DAY, 10.0), {"broken_nodes": ["x"]}, ValueError, "x"),
        (
            (DAY, 10.0),
            {"method": "simulate", "mc_samples": 0},
            ValueError,
            "mc_samples",
        ),
    ],
)
def test_arguments_are_checked(arguments, options, error, message):
    with pytest.raises(error, match=message):
        pumps().delivery(*arguments, **options)


def test_a_diagram_that_carries_nothing():
    plain = RepairableRBD(
        [("s", "p"), ("p", "t")],
        {"p": {"reliability": E(0.01), "repairability": E(1.0)}},
    )
    for t, options in ((None, {}), (10.0, {}), (10.0, {"method": "simulate"})):
        with pytest.raises(ValueError, match="No node has a capacity"):
            plain.delivery(DAY, t, **options)


def test_availability_names_delivery():
    with pytest.raises(ValueError, match="delivery"):
        pumps().availability(100.0, mc_samples=5, demand=DAY)


def test_the_result_is_plain_data():
    for got in (
        pumps().delivery(DAY),
        pumps().delivery(DAY, 50.0, method="simulate", mc_samples=5, seed=1),
    ):
        data = json.loads(json.dumps(got.to_dict()))
        assert data["shortfall"] == got.shortfall
        assert data["window"] == got.window
