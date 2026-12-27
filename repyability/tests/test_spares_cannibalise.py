"""Parts taken from systems already down (UC-142): a base's holes gathered
into as few of its systems as can be, against every joint number of holes
counted, closed forms and every stock searched."""

import itertools
import math

import numpy as np
import pytest
import surpyval as surv

from repyability import PerfectReliability, RepairableRBD
from repyability.rbd import _echelons
from repyability.tests.accuracy.spares_sites import (
    holes,
    in_pipeline,
    made_up,
    pipelines,
)

E = surv.Exponential.from_params
BASES = {"north": 12, "south": 8}
PARTS = {
    "pump": {
        "price": 12_000.0,
        "base_repair_fraction": 0.3,
        "base_repair_time": 48.0,
        "depot_repair_time": 600.0,
        "ship_time": 72.0,
    },
    "valve": {
        "price": 3000.0,
        "base_repair_fraction": 0.5,
        "base_repair_time": 24.0,
        "depot_repair_time": 400.0,
        "ship_time": 72.0,
    },
    "controller": {
        "price": 25_000.0,
        "nodes": ["c1", "c2"],
        "base_repair_fraction": 0.1,
        "base_repair_time": 72.0,
        "depot_repair_time": 900.0,
        "ship_time": 120.0,
    },
}
RATES = {"pump": 1 / 2000, "valve": 1 / 5000, "controller": 2 / 8000}
#: Each part's depot stock and each base's: UC-74's for 95%.
HELD = {"pump": (4, (2, 1)), "valve": (2, (1, 1)), "controller": (4, (1, 1))}


def swapped(mttf):
    return {"reliability": E([1 / mttf]), "repairability": "instant"}


def fleet():
    names = ["pump", "valve", "c1", "c2"]
    lives = [2000.0, 5000.0, 8000.0, 8000.0]
    return RepairableRBD(
        list(zip(["s"] + names, names + ["t"])),
        {name: swapped(mttf) for name, mttf in zip(names, lives)},
    )


def stocks(held, bases=BASES):
    """A stock written as ``HELD`` is, as the arguments take it."""
    return {
        "depot_stock": {part: depot for part, (depot, _) in held.items()},
        "base_stock": {
            base: {part: each[j] for part, (_, each) in held.items()}
            for j, base in enumerate(bases)
        },
    }


def counted(systems, specs, held, needs):
    """Each base's availability, every joint number of holes counted."""
    laws = [[] for _ in systems]
    for name, (rate, spec) in specs.items():
        each = pipelines(systems, rate, spec, {None: held[name]})
        places = needs[name][0]
        for j, pipe in enumerate(each):
            laws[j].append(holes(pipe, held[name][1][j], systems[j] * places))
    each = [needs[name] for name in specs]
    return [made_up(n, each, law) / n for n, law in zip(systems, laws)]


def test_the_hand_worked_fleet():
    # UC-142, worked out before it was built: every number of missing
    # pumps, valves and controllers taken with every other.
    found = fleet().spares_allocation(
        BASES, PARTS, **stocks(HELD), cannibalise=True
    )
    assert found.base_availability == pytest.approx(
        {"north": 0.968687, "south": 0.960835}, abs=5e-7
    )
    assert found.availability == pytest.approx(0.965546, abs=5e-7)
    # And beside it, what UC-74 gives the same stock.
    left = fleet().spares_allocation(BASES, PARTS, **stocks(HELD))
    assert left.availability == pytest.approx(0.957783, abs=5e-7)
    assert found.availability_in_place == left.availability
    assert left.availability_in_place is None
    # Nothing else of the result is the gathering's.
    changed = {"availability", "base_availability", "availability_in_place"}
    for key in set(found) - changed:
        assert found[key] == left[key]


def test_against_every_joint_number_of_holes():
    found = fleet().spares_allocation(
        BASES, PARTS, **stocks(HELD), cannibalise=True
    )
    right = counted(
        list(BASES.values()),
        {name: (RATES[name], spec) for name, spec in PARTS.items()},
        HELD,
        {"pump": (1, 1), "valve": (1, 1), "controller": (2, 2)},
    )
    assert list(found.base_availability.values()) == pytest.approx(
        right, rel=1e-12
    )


def test_one_part_with_one_in_a_system_has_nothing_to_gather():
    # Each hole is a system down, wherever it is.
    pump = {"pump": PARTS["pump"]}
    rbd = RepairableRBD(
        [("s", "pump"), ("pump", "t")], {"pump": swapped(2000.0)}
    )
    held = {"pump": (3, (1, 1))}
    found = rbd.spares_allocation(
        BASES, pump, **stocks(held), cannibalise=True
    )
    # But for the pumps waited for past the last system's, which count as
    # systems down in place and cannot be gathered.
    assert 0.0 < found.availability - found.availability_in_place < 1e-6


def test_a_part_that_is_never_waited_for_changes_nothing():
    known = {
        **PARTS,
        "seal": {"price": 1.0, "demand_rate": 1e-3, "base_repair_time": 0.0},
    }
    ours, theirs = (
        fleet().spares_allocation(
            BASES, parts, **stocks(HELD), cannibalise=True
        )
        for parts in (known, PARTS)
    )
    assert ours.base_availability == theirs.base_availability


def test_places_by_the_component_and_a_component_never_needed():
    # Two pumps in each of two like skids, either skid enough: a system
    # needs two of its four places. The gauge beside the way through it
    # is never needed, however many are missing.
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "v"), ("b", "v"), ("v", "t")]
        + [("v", "gauge"), ("gauge", "t")],
        {name: swapped(1000.0) for name in ("a", "b", "v", "gauge")},
    )
    parts = {
        "pump": {
            "price": 1.0,
            "nodes": ["a", "b"],
            "quantity": 4,
            "demand_rate": 2e-3,
            "base_repair_time": 800.0,
        },
        "v": {"price": 1.0, "base_repair_time": 90.0},
        "gauge": {"price": 1.0, "base_repair_time": 90_000.0},
    }
    found = rbd.spares_allocation(
        {"site": 3}, parts, base_stock={}, cannibalise=True
    )
    laws = [holes((4.8, 4.8), 0, 12), holes((0.27, 0.27), 0, 3)]
    right = made_up(3, [(4, 2), (1, 1)], laws) / 3
    assert found.availability == pytest.approx(right, rel=1e-12)


@pytest.mark.parametrize("needed", [1, 2, 3])
def test_one_system_of_three_pumps_that_needs_some_of_them(needed):
    # At a base of one system there is nothing to take from: it is up with
    # no more than 3 - needed missing, a Poisson chance.
    names = ["p1", "p2", "p3"]
    rbd = RepairableRBD(
        [("s", n) for n in names] + [(n, "v") for n in names] + [("v", "t")],
        {**{n: swapped(1000.0) for n in names}, "v": PerfectReliability},
        k={"v": needed},
    )
    pumps = {"price": 1.0, "nodes": names, "base_repair_time": 400.0}
    found = rbd.spares_allocation(
        {"site": 1},
        {"pumps": pumps},
        base_stock={"site": {"pumps": 1}},
        cannibalise=True,
    )
    load, room = 1.2, 1 + 3 - needed
    right = sum(
        math.exp(-load) * load**k / math.factorial(k) for k in range(room + 1)
    )
    assert found.availability == pytest.approx(right, rel=1e-12)


def test_two_of_three_at_a_base_of_several():
    # Two in each of four systems from what twelve places hold.
    names = ["p1", "p2", "p3"]
    rbd = RepairableRBD(
        [("s", n) for n in names] + [(n, "v") for n in names] + [("v", "t")],
        {**{n: swapped(1000.0) for n in names}, "v": PerfectReliability},
        k={"v": 2},
    )
    pumps = {"price": 1.0, "nodes": names, "base_repair_time": 500.0}
    found = rbd.spares_allocation(
        {"site": 4}, {"pumps": pumps}, base_stock={}, cannibalise=True
    )
    right = sum(
        chance * min(4, max(12 - k, 0) // 2)
        for k, chance in enumerate(in_pipeline(6.0, 6.0))
    )
    assert found.availability == pytest.approx(right / 4, rel=1e-12)


def test_emergency_orders_with_holes_gathered():
    # What is waited for with emergency orders is Poisson of its mean.
    parts = {
        name: {**spec, "emergency_time": 24.0} for name, spec in PARTS.items()
    }
    found = fleet().spares_allocation(
        BASES, parts, **stocks(HELD), cannibalise=True
    )
    needs = {"pump": (1, 1), "valve": (1, 1), "controller": (2, 2)}
    for base, systems in BASES.items():
        laws = [
            holes(
                (found.base_backorders[base][name],) * 2,
                0,
                systems * needs[name][0],
            )
            for name in PARTS
        ]
        right = made_up(systems, [needs[name] for name in PARTS], laws)
        assert found.base_availability[base] == pytest.approx(
            right / systems, rel=1e-12
        )


def test_modules_with_holes_gathered():
    # A pump that waits for a module is not a hole; the pumps waited for
    # are its pipeline's past its stock, whatever that is made of.
    seal = {
        "price": 500.0,
        "share": 0.7,
        "base_repair_fraction": 0.0,
        "depot_repair_time": 300.0,
        "ship_time": 48.0,
    }
    pump = {**PARTS["pump"], "modules": {"seal": seal}}
    held = {**HELD, "pump": (1, (1, 1))}
    sealed = {**held, ("pump", "seal"): (2, (1, 0))}
    found = fleet().spares_allocation(
        BASES, {**PARTS, "pump": pump}, **stocks(sealed), cannibalise=True
    )
    systems = list(BASES.values())
    needs = {"pump": (1, 1), "valve": (1, 1), "controller": (2, 2)}
    pipes = {
        name: pipelines(systems, RATES[name], spec, {None: held[name]})
        for name, spec in PARTS.items()
    }
    pipes["pump"] = pipelines(
        systems, RATES["pump"], pump, {None: held["pump"], "seal": (2, (1, 0))}
    )
    for j, base in enumerate(BASES):
        laws = [
            holes(
                pipes[name][j], held[name][1][j], systems[j] * needs[name][0]
            )
            for name in PARTS
        ]
        right = made_up(systems[j], [needs[name] for name in PARTS], laws)
        assert found.base_availability[base] == pytest.approx(
            right / systems[j], rel=1e-12
        )


# -- the front ---------------------------------------------------------------


def test_the_target_is_for_the_availability_with_parts_taken():
    rbd = fleet()
    ours = rbd.spares_allocation(
        BASES, PARTS, target_availability=0.95, cannibalise=True
    )
    theirs = rbd.spares_allocation(BASES, PARTS, target_availability=0.95)
    assert ours.objective == "availability"
    assert theirs.objective == "backorders"
    # The hand-worked stock for 95% each way.
    assert (ours.spend, theirs.spend) == (218_000.0, 246_000.0)
    assert ours.availability >= 0.95 > ours.availability_in_place
    front = rbd.spares_front(BASES, PARTS, budget=218_000.0, cannibalise=True)
    assert front[-1] == ours
    assert [p.availability for p in front] == sorted(
        p.availability for p in front
    )
    # Chosen by the backorders, another stock of the same spend has fewer
    # systems up, though fewer parts are waited for.
    other = rbd.spares_allocation(
        BASES,
        PARTS,
        budget=218_000.0,
        cannibalise=True,
        objective="backorders",
    )
    assert other.spend == ours.spend
    assert other.backorders < ours.backorders
    assert other.availability < ours.availability
    # And its points are the same as without.
    by_backorders = rbd.spares_front(
        BASES,
        PARTS,
        budget=60_000.0,
        cannibalise=True,
        objective="backorders",
    )
    plain = rbd.spares_front(BASES, PARTS, budget=60_000.0)
    assert [p.base_stock for p in by_backorders] == [
        p.base_stock for p in plain
    ]
    assert [p.availability_in_place for p in by_backorders] == [
        p.availability for p in plain
    ]


@pytest.mark.parametrize(
    "systems, rates, prices",
    [
        ((6, 3), (6e-4, 3e-4), (2000.0, 3000.0)),
        ((4, 9), (2e-4, 5e-4), (900.0, 700.0)),
        ((2, 2), (1e-3, 1e-3), (500.0, 1700.0)),
    ],
)
def test_each_point_is_the_best_of_every_stock_at_its_spend(
    systems, rates, prices
):
    # A pump in each system and two valves, both needed.
    specs = {
        "pump": {
            "price": prices[0],
            "demand_rate": rates[0],
            "base_repair_fraction": 0.4,
            "base_repair_time": 30.0,
            "depot_repair_time": 400.0,
            "ship_time": 100.0,
        },
        "valve": {
            "price": prices[1],
            "demand_rate": rates[1],
            "quantity": 2,
            "base_repair_time": 300.0,
        },
    }
    each = {name: [] for name in specs}
    for name, places in (("pump", 1), ("valve", 2)):
        for depot in range(4 if name == "pump" else 1):
            for shelves in itertools.product(range(4), repeat=2):
                held = (depot, shelves)
                pipes = pipelines(
                    systems, rates[places - 1], specs[name], {None: held}
                )
                each[name].append(
                    (
                        specs[name]["price"] * (depot + sum(shelves)),
                        [
                            np.array(holes(pipe, s, n * places))
                            for pipe, s, n in zip(pipes, shelves, systems)
                        ],
                    )
                )
    up = [
        np.array(
            [
                [min(n - a, (2 * n - b) // 2) for b in range(2 * n + 1)]
                for a in range(n + 1)
            ]
        )
        for n in systems
    ]
    every = [
        (one + two, sum(a @ m @ b for a, m, b in zip(ones, up, twos)))
        for (one, ones), (two, twos) in itertools.product(*each.values())
    ]
    names = ["pump", "v1", "v2"]
    unit = swapped(1000.0)
    rbd = RepairableRBD(
        list(zip(["s"] + names, names + ["t"])), dict.fromkeys(names, unit)
    )
    specs["valve"]["nodes"] = ["v1", "v2"]
    front = rbd.spares_front(
        dict(enumerate(systems)),
        specs,
        budget=3 * min(prices) + 1.0,
        cannibalise=True,
    )
    assert len(front) >= 3
    for point in front:
        best = max(u for spend, u in every if spend <= point.spend + 1e-6)
        assert point.availability * sum(systems) == pytest.approx(
            best, rel=1e-12
        )


@pytest.mark.parametrize(
    "more",
    [
        {},
        {"emergency_time": 40.0},
        {
            "modules": {
                "seal": {"price": 1e3, "share": 0.5, "base_repair_time": 90.0}
            }
        },
    ],
)
@pytest.mark.parametrize("needed", [None, [1]])
def test_a_step_s_loss_is_the_availability_lost(more, needed):
    rbd = RepairableRBD(
        [("s", "pump"), ("pump", "t")], {"pump": swapped(300.0)}
    )
    sites, fleets = ["north", "south"], np.array([5.0, 2.0])
    pump = {"pump": {**PARTS["pump"], **more, "base_repair_fraction": 1.0}}
    curve = _echelons._curve(
        _echelons._parts(rbd, fleets, pump, sites)[0], "vari-metric"
    )
    curve.fleet = _echelons._Fleet(fleets, None, [curve], needed)
    curve._hull()
    for _ in range(4):
        point = _echelons._allocation(
            sites, fleets, [curve], "vari-metric", needed=needed
        )
        assert (
            0.0
            < curve.held().loss
            == pytest.approx(1.0 - point.availability, rel=1e-9)
        )
        curve.take(curve.step()[1])


def test_the_front_of_a_part_with_emergency_orders():
    # Each count's best split of all, valued one by one.
    pump = {"pump": {**PARTS["pump"], "emergency_time": 40.0}}
    rbd = RepairableRBD(
        [("s", "pump"), ("pump", "t")], {"pump": swapped(300.0)}
    )
    bases = {"north": 5, "south": 2}
    front = rbd.spares_front(bases, pump, budget=48_000.0, cannibalise=True)
    assert len(front) >= 4
    for point in front:
        count = round(point.spend / 12_000.0)
        best = max(
            rbd.spares_allocation(
                bases,
                pump,
                **stocks({"pump": (count - a - b, (a, b))}, bases),
                cannibalise=True,
            ).availability
            for a in range(count + 1)
            for b in range(count + 1 - a)
        )
        assert point.availability == pytest.approx(best, rel=1e-12)


@pytest.mark.parametrize("load", [38.0, 200.0])
def test_a_base_never_up_is_sent_several_parts_at_once(load):
    # Two parts each owed more than the base has systems, by far: no one
    # part's spares bring a system back.
    names = ["pump", "valve"]
    rbd = RepairableRBD(
        [("s", "pump"), ("pump", "valve"), ("valve", "t")],
        dict.fromkeys(names, swapped(100.0)),
    )
    parts = {
        name: {"price": 1.0, "base_repair_time": 50.0 * load} for name in names
    }
    front = rbd.spares_front(
        {"site": 2}, parts, target_availability=0.9, cannibalise=True
    )
    assert front[0].availability < 1e-12
    assert front[-1].availability >= 0.9
    # Both parts alike, so the cheapest stock of at least 0.9 has as many of
    # each, or one more of either.
    pump, valve = front[-1].base_stock["site"].values()
    assert abs(pump - valve) <= 1
    from scipy import stats

    def up(*held):
        """One system or two up: no more than one of a part owed, or none."""
        return np.mean(
            [
                np.prod(stats.poisson.cdf(np.array(held) + room, load))
                for room in (1, 0)
            ]
        )

    assert front[-1].availability == pytest.approx(up(pump, valve), rel=1e-9)
    assert up(pump, valve - 1) < 0.9


# -- what it takes -----------------------------------------------------------


def test_a_system_with_two_ways_to_run_is_refused():
    # One pump and two valves, or two pumps and one valve.
    names = ["p1", "p2", "p3", "v1", "v2", "v3"]
    rbd = RepairableRBD(
        [("s", "p1"), ("p1", "v1"), ("v1", "v2"), ("v2", "t")]
        + [("s", "p2"), ("p2", "p3"), ("p3", "v3"), ("v3", "t")],
        {name: swapped(1000.0) for name in names},
    )
    parts = {
        "pump": {
            "price": 1.0,
            "nodes": ["p1", "p2", "p3"],
            "base_repair_time": 10.0,
        },
        "valve": {
            "price": 1.0,
            "nodes": ["v1", "v2", "v3"],
            "base_repair_time": 10.0,
        },
    }
    with pytest.raises(
        NotImplementedError,
        match="works with 1 of 'pump', 2 of 'valve' or 2 of 'pump', 1 of",
    ):
        rbd.spares_front({"a": 3}, parts, budget=5.0, cannibalise=True)
    # Two like trains are one way, whichever each system runs on.
    twin = RepairableRBD(
        [("s", "p1"), ("p1", "v1"), ("v1", "t")]
        + [("s", "p2"), ("p2", "v2"), ("v2", "t")],
        {name: swapped(1000.0) for name in ("p1", "p2", "v1", "v2")},
    )
    trains = {
        "pump": {**parts["pump"], "nodes": ["p1", "p2"]},
        "valve": {**parts["valve"], "nodes": ["v1", "v2"]},
    }
    found = twin.spares_allocation(
        {"a": 3}, trains, base_stock={}, cannibalise=True
    )
    law = holes((0.06, 0.06), 0, 6)
    right = made_up(3, [(2, 1), (2, 1)], [law, law]) / 3
    assert found.availability == pytest.approx(right, rel=1e-12)


def test_the_inputs_are_checked():
    rbd = fleet()
    with pytest.raises(ValueError, match="cannibalise must be True or False"):
        rbd.spares_front(BASES, PARTS, budget=1.0, cannibalise=1)
    with pytest.raises(ValueError, match="cannibalise must be True or False"):
        rbd.spares_allocation(BASES, PARTS, base_stock={}, cannibalise="yes")
    paired = RepairableRBD(
        [("s", "p1"), ("s", "p2"), ("p1", "t"), ("p2", "t")],
        {"p1": swapped(1000.0), "p2": swapped(1000.0)},
    )
    odd = {
        "price": 1.0,
        "nodes": ["p1", "p2"],
        "quantity": 3,
        "base_repair_time": 1.0,
    }
    with pytest.raises(ValueError, match=r"its quantity \(3\) must be a"):
        paired.spares_front({"a": 2}, {"p": odd}, budget=1, cannibalise=True)
