"""A tank between two stages (``RepairableRBD.delivery``'s ``storage``,
UC-173).

Units of fixed lives and repairs are followed by hand, the published line of
two machines and one supply of exponential ups and downs against their closed
forms, and a tank that holds nothing against the plain delivery. Lines of
several units, drawn, are checked against two separate calculations in
``accuracy/crews_buffers.py``."""

import json
import math

import numpy as np
import pytest
import surpyval as surv

from repyability import (
    BetaFactor,
    CCFGroup,
    DegradingNode,
    DemandSchedule,
    FunctionalDependency,
    MarkovComponent,
    NodeState,
    PerfectReliability,
    RepairableRBD,
)
from repyability.rbd import _delivery
from repyability.tests.accuracy import crews_buffers

E = surv.Exponential.from_params


def after(time):
    return surv.ExactEventTime.from_params([time])


def fixed(life, repair, **more):
    """A unit that runs for ``life`` and is mended in ``repair``, always."""
    return {"reliability": after(life), "repairability": after(repair), **more}


ALWAYS = fixed(1e9, 1.0)


def line(first, second, capacity, **options):
    """One unit, a tank and another."""
    return RepairableRBD(
        [("s", "a"), ("a", "tank"), ("tank", "b"), ("b", "t")],
        {"a": first, "tank": PerfectReliability, "b": second},
        capacity=capacity,
        **options,
    )


def held(rbd, demand, t, more=None, n=2, **spec):
    """What is delivered through a tank of ``spec``."""
    return rbd.delivery(
        demand,
        t,
        storage={"tank": spec},
        mc_samples=n,
        seed=1,
        **(more or {}),
    )


def of(result, *names):
    return [result[name] for name in names]


# --- By hand -----------------------------------------------------------------


def test_a_supply_that_stops_for_five_hours_in_fifteen():
    # The supply makes 100 an hour for 10 hours and stops for 5, and 60 are
    # asked for. From empty the tank of 200 fills at 40 an hour, in 5 hours,
    # stays full for 5, and gives 60 an hour for 200/60 of the 5 hours of
    # the stop: the last 5/3 hours of it lack 60 an hour. In 30 hours, two
    # such cycles.
    works = line(fixed(10.0, 5.0), ALWAYS, {"a": 100.0})
    got = held(works, 60.0, 30.0, size=200.0, level=0.0)
    assert got.method == "simulated" and got.window == 30.0
    assert of(got, "demanded", "shortfall", "delivered") == pytest.approx(
        [1800.0, 200.0, 1600.0], rel=1e-12
    )
    assert of(got, "time_short", "empty", "full", "met") == pytest.approx(
        [10 / 3, 1 / 9, 1 / 3, 8 / 9], rel=1e-12
    )
    # Its mean: rising for 5 hours, full for 5, falling for 10/3.
    mean = (200 * 5 / 2 + 200 * 5 + 200 * (10 / 3) / 2) / 15
    assert got.mean_level == pytest.approx(mean, rel=1e-12)
    # And in between it is on those lines, at any of its times.
    knots = [0, 5, 10, 40 / 3, 15, 20, 25, 85 / 3, 30]
    path = np.interp(
        got.level_times, knots, [0, 200, 200, 0, 0, 200, 200, 0, 0]
    )
    np.testing.assert_allclose(got.level, path, rtol=1e-12, atol=1e-9)
    assert got.level_times[0] == 0.0 and got.level_times[-1] == 30.0
    assert not np.any(got.level_standard_errors)
    # Starting full, the first cycle is no different after the stop.
    full = held(works, 60.0, 30.0, size=200.0)
    assert full.shortfall == pytest.approx(200.0, rel=1e-12)
    assert full.level[0] == 200.0
    assert full.full == pytest.approx(0.5, rel=1e-12)


@pytest.mark.parametrize(
    "idle_ageing, full, empty, mean_level",
    [
        # The first machine is blocked from 8 to 11. If it ages all the
        # same it fails at 10, is back at 12 and never again before 16; the
        # tank then holds 10 (it gave 10 in the hour from 11).
        (True, 3 / 16, 0.0, (70 + 15 + 60 + 15 + 40) / 16),
        # If not, it has two hours to go at 11 and fails at 13; the tank
        # gives 20 in the two hours to 15 and is empty from then on.
        (False, 5 / 16, 1 / 16, (70 + 15 + 100 + 20) / 16),
    ],
)
def test_a_stage_that_waits_ages_or_not(idle_ageing, full, empty, mean_level):
    # Two machines of 10 an hour with a tank of 20 that holds 10. The first
    # runs 10 hours and is mended in 2, the second 7 and 4. The second fails
    # at 7, and by 8 the tank is full: the first is blocked until 11.
    two = line(fixed(10.0, 2.0), fixed(7.0, 4.0), {"a": 10.0, "b": 10.0})
    got = held(two, 10.0, 16.0, size=20.0, level=10.0, idle_ageing=idle_ageing)
    # Either way only the second's four hours are lost in the first 16.
    assert got.delivered == pytest.approx(120.0, rel=1e-12)
    assert got.time_short == pytest.approx(4.0, rel=1e-12)
    assert of(got, "full", "empty", "mean_level") == pytest.approx(
        [full, empty, mean_level], rel=1e-12, abs=1e-15
    )


@pytest.mark.parametrize("idle_ageing, short", [(True, 17.0), (False, 19.0)])
def test_a_stage_that_runs_slowed_ages_at_its_share(idle_ageing, short):
    # The first makes 10 an hour and never fails; the second could take 20,
    # runs 5 hours at that and is mended in 1. With the tank empty it runs
    # at half, and so for 10 hours if it ages by what it does: it fails at
    # 10 (back at 11, the tank holding 10), runs flat out until 12, and at
    # half for the 8 hours of the 4 it has left: short of 20 an hour for all
    # but the hour from 11. If it ages all the same it fails at 5, 11 and
    # 17, and the hours from 6, 12 and 18 are flat out.
    two = line(ALWAYS, fixed(5.0, 1.0), {"a": 10.0, "b": 20.0})
    got = held(two, 20.0, 20.0, size=50.0, level=0.0, idle_ageing=idle_ageing)
    assert got.time_short == pytest.approx(short, rel=1e-12)
    # All that the first makes gets through (the last of it by 20).
    assert got.delivered == pytest.approx(200.0, rel=1e-12)
    assert got.full == 0.0


def test_a_tower_carries_the_day_on_what_the_night_leaves():
    # 100 an hour, asked for 60 from ten at night until six and 140 by day.
    # In the first day the tower of 240 is full at 6 and empty at 12, and
    # the ten hours to 22 lack 40 an hour; by midnight it holds 80 again, so
    # it is full at 4 in the days after, for 2 hours.
    plant = RepairableRBD(
        [("s", "a"), ("a", "tank"), ("tank", "t")],
        {"a": ALWAYS, "tank": PerfectReliability},
        capacity={"a": 100.0},
    )
    day = DemandSchedule([0.0, 6.0, 22.0], [60.0, 140.0, 60.0], 24.0)
    got = held(plant, day, 72.0, size=240.0, level=0.0)
    assert got.shortfall == pytest.approx(3 * 400.0, rel=1e-12)
    assert got.time_short == pytest.approx(30.0, rel=1e-12)
    assert got.empty * 72.0 == pytest.approx(30.0, rel=1e-12)
    assert got.full * 72.0 == pytest.approx(4.0, rel=1e-12)
    # One of 640 is enough for a day it starts full, and one of 600 is not.
    # (None is for long: the plant makes 2400 a day of the 2720 asked for.)
    assert held(plant, day, 24.0, size=641.0).shortfall == 0.0
    assert held(plant, day, 24.0, size=600.0).shortfall == pytest.approx(40.0)
    assert plant.delivery(day, 24.0).shortfall == pytest.approx(640.0)


def test_what_is_made_up_later():
    # A tank at the end that starts full is a backlog: its size is the most
    # that may be owed, and what it lacks is what is. A supply of 100 that
    # is down from 10 to 15 owes 5 hours of 80 by then, and makes up 20 an
    # hour in the next ten: at 25 it owes 200.
    plant = RepairableRBD(
        [("s", "a"), ("a", "owed"), ("owed", "t")],
        {"a": fixed(10.0, 5.0), "owed": PerfectReliability},
        capacity={"a": 100.0},
    )
    got = plant.delivery(
        80.0, 25.0, storage={"owed": {"size": 1000.0}}, mc_samples=1
    )
    assert got.shortfall == 0.0
    assert 1000.0 - got.level[-1] == pytest.approx(200.0)
    assert (1000.0 - got.level).max() == pytest.approx(400.0)
    # One that may owe 250 loses the other 150 of the stop for good.
    lost = plant.delivery(
        80.0, 25.0, storage={"owed": {"size": 250.0}}, mc_samples=1
    )
    assert lost.shortfall == pytest.approx(150.0)


def test_a_tank_that_runs_empty_just_as_the_supply_is_back():
    # What the tank holds lasts exactly the repair, and the supply then makes
    # what is asked for and no more, so the tank stays empty: whatever the
    # rounding of 0.7 + 0.1 leaves in it.
    works = line(fixed(0.7, 0.1), ALWAYS, {"a": 10.0})
    got = held(works, 10.0, 1.5, size=1.0)
    assert got.empty == pytest.approx(0.7 / 1.5, rel=1e-9)
    assert got.full == pytest.approx(0.7 / 1.5, rel=1e-9)
    assert got.shortfall == pytest.approx(0.0, abs=1e-12)


def test_an_unlimited_first_stage_fills_the_tank_at_once():
    # With no capacity of its own the first unit fills the tank the moment
    # it is back: 3 of each 5 hours it is down are covered.
    works = line(fixed(10.0, 5.0), ALWAYS, {"b": 50.0})
    got = held(works, 40.0, 60.0, size=120.0, level=0.0)
    assert got.shortfall == pytest.approx(4 * 2.0 * 40.0, rel=1e-12)
    assert got.full * 60.0 == pytest.approx(40.0, rel=1e-12)
    assert np.all(np.isfinite(got.level))


def test_a_supply_within_rounding_of_the_demand_meets_it():
    # A third is not a third once it is rounded, here a little under what is
    # asked for: that empties no tank, and leaves nothing short.
    thirds = line(ALWAYS, ALWAYS, {"a": 1 / 3, "b": 1 / 3})
    got = held(thirds, 1 / 3, 1e6, size=1e-9)
    assert of(got, "time_short", "shortfall", "empty", "met") == [0, 0, 0, 1]
    assert held(thirds, 1 / 3, 1e6, size=1e-9, level=0.0).met == 1.0


def test_a_supply_that_both_stages_need():
    # The power is on for 10 hours and off for 5. Without it the first unit
    # makes nothing, and a second one goes on, making 30.
    def works(*need_power):
        return RepairableRBD(
            [("s", "a"), ("s", "b"), ("a", "tank"), ("b", "tank")]
            + [("tank", "c"), ("c", "t")],
            {
                **dict.fromkeys("abc", ALWAYS),
                "power": fixed(10.0, 5.0),
                "tank": PerfectReliability,
            },
            capacity={"a": 100.0, "b": 30.0, "c": 60.0},
            dependencies=[FunctionalDependency("power", need_power)],
        )

    # The second stage runs on from the tank, which holds 700 by then,
    fed = held(works("a"), 60.0, 15.0, size=800.0, level=0.0)
    assert fed.shortfall == 0.0
    assert fed.level[-1] == pytest.approx(550.0, rel=1e-12)
    # but not if it needs the power too: the tank then fills with what the
    # unit that goes on makes, by an hour and forty minutes from the end.
    stopped = held(works("a", "c"), 60.0, 15.0, size=800.0, level=0.0)
    assert stopped.shortfall == pytest.approx(300.0, rel=1e-12)
    assert stopped.full == pytest.approx(5 / 3 / 15, rel=1e-12)
    assert stopped.mean_level == pytest.approx(
        (3500 + 2500 + 4000 / 3) / 15, rel=1e-12
    )
    with pytest.raises(NotImplementedError, match="not with dependencies"):
        held(works("a"), 60.0, 15.0, size=800.0, idle_ageing=False)


# --- Closed forms ------------------------------------------------------------


@pytest.mark.parametrize("idle_ageing", [False, True])
def test_the_published_line_of_two_machines(idle_ageing):
    # Fu and Xie (1998), table 1: failures and repairs at 1 a minute, both
    # machines at 1 a minute. The first formula is theirs, for machines that
    # do not fail while they wait; the second is worked by hand (UC-173).
    machine = {"reliability": E([1.0]), "repairability": E([1.0])}
    two = line(machine, machine, {"a": 1.0, "b": 1.0})
    for c in (0.5, 2.0):
        right = (
            (1 + 2 * c) / (4 + 4 * c) if idle_ageing else 1 / (2 + 1 / (1 + c))
        )
        got = held(
            two,
            1.0,
            400.0,
            n=200,
            size=c,
            level=0.5 * c,
            idle_ageing=idle_ageing,
        )
        errors = got.standard_errors
        assert abs(got.delivered_fraction - right) <= (
            4.0 * errors["delivered_fraction"]
        )
        # By symmetry it is as often full as empty, and half full.
        assert abs(got.mean_level - c / 2) <= 4.0 * errors["mean_level"]
        assert abs(got.empty - got.full) <= 4.0 * math.hypot(
            errors["empty"], errors["full"]
        )


@pytest.mark.parametrize("c", [0.5, 1.0, 2.0])
def test_the_accuracy_check_works_out_the_published_line(c):
    # Its own long run, which the lines it draws are held to.
    two = crews_buffers.Line({"a": (0, 1), "b": (1, 1)}, (False, False))
    for ageing, right in (
        (False, (1 + c) / (3 + 2 * c)),
        (True, (1 + 2 * c) / (4 + 4 * c)),
    ):
        found, _ = crews_buffers.in_balance(
            two, dict.fromkeys("ab", (1.0, 1.0)), 1, c, ageing
        )
        assert found["delivered_fraction"] == pytest.approx(right, rel=1e-12)
        assert found["mean_level"] == pytest.approx(c / 2, rel=1e-12)


def test_one_supply_of_ups_and_downs_has_a_closed_form():
    # A supply of R fails at a and is mended at b, and d < R is asked for.
    # With z = a/(R - d) - b/d, the tank's level has a density that goes as
    # exp(-z x), and the balance at its two ends gives the time it is empty.
    a, b, rate, d, size = 0.02, 0.1, 100.0, 60.0, 400.0
    z = a / (rate - d) - b / d
    k = 1.0 / (
        rate / d * (1.0 - math.exp(-z * size)) / z
        + (rate - d) / b
        + (rate - d) * math.exp(-z * size) / a
    )
    empty = (rate - d) * k / b
    full = (rate - d) * k * math.exp(-z * size) / a
    supply = {"reliability": E([a]), "repairability": E([b])}
    got = held(
        line(supply, ALWAYS, {"a": rate}), d, 20_000.0, n=100, size=size
    )
    for name, right in (
        ("empty", empty),
        ("full", full),
        ("delivered_fraction", 1.0 - empty),
    ):
        assert abs(got[name] - right) <= 4.0 * got.standard_errors[name]


def several():
    """Three pumps on one crew, a tank, two filters (one replaced on
    condition of its age) and a standby pair."""
    pump = {"reliability": E([0.02]), "repairability": E([0.1])}
    return RepairableRBD(
        [
            *[("s", p) for p in "abc"],
            *[(p, "tank") for p in "abc"],
            ("tank", "d"),
            ("tank", "e"),
            ("d", "f"),
            ("e", "f"),
            ("f", "t"),
        ],
        {
            **{p: dict(pump) for p in "abc"},
            "tank": PerfectReliability,
            "d": {
                "reliability": surv.Weibull.from_params([150.0, 3.0]),
                "repairability": E([0.2]),
                "preventive": {"interval": 100.0, "duration": 4.0},
            },
            "e": dict(pump),
            "f": {
                "reliability": E([0.01]),
                "repairability": E([0.05]),
                "standby": {"units": 2, "k": 1},
            },
        },
        capacity={"a": 50.0, "b": 50.0, "c": 60.0, "d": 90.0, "e": 70.0},
        repair_crews=1,
    )


def voted():
    """Three pumps of which two must run, a tank, and two filters that both
    must; a pump and a filter stop without the power."""
    unit = {"reliability": E([0.02]), "repairability": E([0.1])}
    return RepairableRBD(
        [
            *[("s", p) for p in "abc"],
            *[(p, "tank") for p in "abc"],
            *[("tank", f) for f in "de"],
            *[(f, "t") for f in "de"],
        ],
        {
            **dict.fromkeys(["power", *"abcde"], unit),
            "tank": PerfectReliability,
        },
        k={"tank": 2, "t": 2},
        capacity={"a": 50.0, "b": 50.0, "c": 60.0, "d": 90.0, "e": 70.0},
        dependencies=[FunctionalDependency("power", ["a", "d"])],
    )


@pytest.mark.parametrize("diagram", [several, voted])
def test_a_tank_that_holds_nothing_is_no_tank(diagram):
    # The very same histories, against a demand that varies.
    day = DemandSchedule([0.0, 6.0, 22.0], [60.0, 140.0, 60.0], 24.0)
    rbd = diagram()
    plain = rbd.delivery(day, 500.0, method="simulate", mc_samples=60, seed=1)
    none = held(rbd, day, 500.0, n=60, size=0.0)
    names = ["demanded", "delivered", "shortfall", "time_short", "met"]
    assert of(none, *names) == pytest.approx(of(plain, *names), rel=1e-11)
    for name, error in plain.standard_errors.items():
        assert none.standard_errors[name] == pytest.approx(error, rel=1e-9)
    assert of(none, "empty", "full", "mean_level") == [1.0, 1.0, 0.0]


def test_a_bigger_tank_never_delivers_less():
    # Asked with one seed, each size meets the same failures.
    day = DemandSchedule([0.0, 12.0], [60.0, 130.0], 24.0)
    rbd = several()
    got = [
        held(rbd, day, 400.0, n=40, size=size, level=0.0).delivered
        for size in (0.0, 100.0, 400.0, 1600.0)
    ]
    assert np.all(np.diff(got) > 0.0)


def test_a_unit_dead_on_arrival_does_not_wait_to_be_used():
    # The first stage is down for 5 hours, and the second has nothing to do.
    # Half its units are dead as they are put in, each 2 hours to replace:
    # one is found so at once and not when the flow is back, just as if the
    # components aged all the while. (Those that live never fail here.)
    works = line(
        fixed(1e6, 5.0),
        {
            "reliability": surv.Weibull.from_params([1e6, 3.0], f0=0.5),
            "repairability": after(2.0),
        },
        {"a": 1.0, "b": 1.0},
    )
    down = {"state": {"a": NodeState(alive=False, down_for=0.0)}}
    waits, ages = (
        held(works, 1.0, 10.0, down, n=200, size=0.0, idle_ageing=ageing)
        for ageing in (False, True)
    )
    assert 0.0 < waits.shortfall < 10.0
    assert waits.to_dict() == ages.to_dict()


# --- As the rest -------------------------------------------------------------


def test_from_the_components_states():
    # The first unit has been down for two of its five hours: of the three
    # left the tank covers two.
    works = line(fixed(1e6, 5.0), ALWAYS, {"a": 100.0})
    got = held(
        works,
        50.0,
        10.0,
        {"state": {"a": NodeState(alive=False, down_for=2.0)}},
        size=100.0,
    )
    assert got.shortfall == pytest.approx(50.0, rel=1e-12)
    # And held down for good, it is the tank alone.
    alone = held(works, 50.0, 10.0, {"broken_nodes": ["a"]}, size=100.0)
    assert alone.delivered == pytest.approx(100.0, rel=1e-12)


def test_the_histories_taken_a_few_at_a_time_are_the_same(monkeypatch):
    day = DemandSchedule([0.0, 12.0], [60.0, 130.0], 24.0)
    whole = held(several(), day, 300.0, n=23, size=300.0, level=50.0)
    monkeypatch.setattr(_delivery, "_CHUNK", 5)
    parts = held(several(), day, 300.0, n=23, size=300.0, level=50.0)
    assert whole.to_dict() == parts.to_dict()


@pytest.mark.parametrize("storage", [None, {"tank": {"size": 300.0}}])
def test_the_compiled_loop_delivers_the_same(storage):
    pytest.importorskip("numba")
    unit = {"reliability": E([1 / 100]), "repairability": E([1 / 10])}
    works = line(unit, unit, {"a": 100.0, "b": 80.0})
    python, compiled = (
        works.delivery(
            DemandSchedule([0.0, 12.0], [90.0, 50.0], 24.0),
            2000.0,
            storage=storage,
            method="simulate",
            mc_samples=50,
            seed=4,
            engine=engine,
        )
        for engine in ("python", "numba")
    )
    assert python.shortfall > 0.0
    assert python.to_dict() == compiled.to_dict()


def test_the_result_is_plain_data_and_short_to_read():
    works = line(fixed(10.0, 5.0), ALWAYS, {"a": 100.0})
    got = held(works, 60.0, 30.0, size=200.0)
    data = json.loads(json.dumps(got.to_dict()))
    assert data["level_times"] == got.level_times.tolist()
    assert data["level"][0] == 200.0
    assert data["standard_errors"]["empty"] == 0.0
    assert "mean_level" in repr(got) and "level_times" not in repr(got)
    # With no storage, there is none of it.
    assert of(works.delivery(60.0, 30.0), "level", "mean_level") == [None] * 2


# --- What it does not take ---------------------------------------------------


@pytest.mark.parametrize(
    "storage, message",
    [
        (500.0, "storage must be a dict"),
        ({}, "storage must be a dict"),
        ({"tank": 500.0}, "must be given as a dict"),
        ({"tank": {"size": 5.0, "volume": 3.0}}, r"unknown key\(s\)"),
        ({"tank": {"level": 5.0}}, "size must be a finite number"),
        ({"tank": {"size": math.inf}}, "size must be a finite number"),
        ({"tank": {"size": -1.0}}, "size must be a finite number"),
        ({"tank": {"size": "5"}}, "size must be a finite number"),
        ({"tank": {"size": 5.0, "level": 6.0}}, "from 0 to its size, 5.0"),
        ({"tank": {"size": 5.0, "level": None}}, "from 0 to its size"),
        ({"tank": {"size": 5.0, "idle_ageing": 0}}, "True or False"),
        ({"a": {"size": 5.0}}, "must be a junction"),
        ({"vat": {"size": 5.0}}, "must be a junction"),
        ({"side": {"size": 5.0}}, "a way round it, by"),
        ({"pipe": {"size": 5.0}}, "has a capacity in the diagram"),
    ],
)
def test_a_storage_is_checked_by_name(storage, message):
    rbd = RepairableRBD(
        [
            ("s", "a"),
            ("a", "pipe"),
            ("pipe", "tank"),
            ("tank", "side"),
            ("side", "b"),
            ("tank", "c"),
            ("b", "t"),
            ("c", "t"),
        ],
        {
            "a": ALWAYS,
            "b": ALWAYS,
            "c": ALWAYS,
            **{j: PerfectReliability for j in ("pipe", "tank", "side")},
        },
        capacity={"a": 10.0, "pipe": 9.0},
    )
    with pytest.raises(ValueError, match=message):
        rbd.delivery(5.0, 10.0, storage=storage)


def test_an_edge_past_the_tank_is_a_way_round_it():
    rbd = RepairableRBD(
        [("s", "a"), ("a", "tank"), ("a", "b"), ("tank", "b"), ("b", "t")],
        {"a": ALWAYS, "tank": PerfectReliability, "b": ALWAYS},
        capacity={"a": 10.0},
    )
    with pytest.raises(ValueError, match=r"round it, by \['a', 'b'\]"):
        rbd.delivery(5.0, 10.0, storage={"tank": {"size": 5.0}})


def test_what_a_storage_is_not_followed_with_is_refused_by_name():
    plain = {"reliability": E([0.01]), "repairability": E([0.1])}
    both = {"a": 10.0, "b": 10.0}
    tank = {"tank": {"size": 5.0}}
    waits = {"tank": {"size": 5.0, "idle_ageing": False}}

    def refused(rbd, storage, message, t=10.0, **more):
        with pytest.raises(NotImplementedError, match=message):
            rbd.delivery(5.0, t, storage=storage, **more)

    two = line(plain, plain, both)
    refused(two, tank, "give a window t", t=None)
    refused(two, tank, "leave out method='exact'", method="exact")
    refused(two, {**tank, "other": {"size": 1.0}}, "One storage")
    refused(
        line(plain, plain, {"a": {10.0: 0.5, 5.0: 0.5}, "b": 10.0}),
        tank,
        r"Node\(s\) \['a'\] have several capacities",
    )
    serviced = {**plain, "preventive": {"interval": 50.0}, "group": "g"}
    refused(
        line(
            serviced,
            plain,
            both,
            maintenance_groups={"g": {"system_down": True}},
        ),
        tank,
        r"Maintenance group\(s\) \['g'\]",
    )
    levels = {"new": 10.0, "worn": 5.0, "out": 0.0}
    worn = MarkovComponent(
        list(levels),
        {("new", "worn"): 0.1, ("worn", "out"): 0.1, ("out", "new"): 0.5},
        capacity=levels,
    )
    refused(line(worn, plain, {"b": 10.0}), tank, "capacity in each of their")
    stages = DegradingNode([(10.0, E([0.01])), (5.0, E([0.02]))])
    refused(
        line({**plain, "reliability": stages}, plain, {"b": 10.0}),
        tank,
        "take their capacity from their models",
    )

    # Where waiting puts a component's failures off, those of its own.
    refused(line(serviced, plain, both), waits, r"with node\(s\) \['a'\]")
    refused(line(plain, plain, both, repair_crews=1), waits, "repair crews")
    refused(
        line(
            plain,
            plain,
            both,
            ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1))],
        ),
        waits,
        "common-cause groups",
    )
    refused(line(plain, plain, {"a": 10.0}), waits, r"one of \['b'\] can")
    # (All of which are followed if they age whatever their stage does.)
    for rbd in (
        line(serviced, plain, both),
        line(plain, plain, both, repair_crews=1),
        line(plain, plain, {"a": 10.0}),
    ):
        assert held(rbd, 5.0, 10.0, size=5.0).method == "simulated"
