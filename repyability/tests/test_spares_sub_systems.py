"""Spares over bases for systems with sub-systems, whose parts are named
``(node, component)``, and the front by the logarithm of the availability,
which is sure to be the best at one base (the maintenance README's UC-233 and
UC-234)."""

import math

import numpy as np
import pytest

from repyability import PerfectReliability, RepairableRBD
from repyability.rbd import _echelons
from repyability.tests.test_spares_echelons import (
    BASES,
    PARTS,
    E,
    every_availability,
    fleet,
    pair,
    series,
)


def swapped(mttf):
    return {"reliability": E([1 / mttf]), "repairability": "instant"}


def skid(**options):
    """Two pumps, either enough, and the seal that both need."""
    return RepairableRBD(
        [("s", "p1"), ("s", "p2"), ("p1", "seal"), ("p2", "seal")]
        + [("seal", "t")],
        {"p1": swapped(2e3), "p2": swapped(2e3), "seal": swapped(4e3)},
        **options,
    )


def nested():
    """A valve and two skids, one of which is enough, each a sub-system."""
    return RepairableRBD(
        [("s", "valve"), ("valve", "a"), ("valve", "b"), ("a", "t")]
        + [("b", "t")],
        {"valve": swapped(5e3), "a": skid(), "b": skid()},
    )


def flat():
    """The same drawn as one diagram."""
    edges = [("s", "valve")]
    lives = {"valve": swapped(5e3)}
    for name in "ab":
        p1, p2, seal = f"{name} p1", f"{name} p2", f"{name} seal"
        edges += [("valve", p1), ("valve", p2), (p1, seal), (p2, seal)]
        edges += [(seal, "t")]
        lives |= {p1: swapped(2e3), p2: swapped(2e3), seal: swapped(4e3)}
    return RepairableRBD(edges, lives)


def parts(name):
    """The pumps, the seals and the valve, a component of a skid named by
    ``name(skid, component)``."""
    repairs = {
        "base_repair_fraction": 0.3,
        "base_repair_time": 48.0,
        "depot_repair_time": 600.0,
        "ship_time": 72.0,
    }
    return {
        "pump": {
            "price": 12000.0,
            "nodes": [name(s, p) for s in "ab" for p in ("p1", "p2")],
            **repairs,
        },
        "seal": {
            "price": 900.0,
            "nodes": [name(s, "seal") for s in "ab"],
            **repairs,
        },
        "valve": {"price": 3000.0, **repairs},
    }


INSIDE = parts(lambda skid, component: (skid, component))
ACROSS = parts(lambda skid, component: f"{skid} {component}")


def like(a, b):
    """Two fronts with the same stocks and values."""
    assert len(a) == len(b) > 3
    for x, y in zip(a, b):
        assert (x.depot_stock, x.base_stock) == (y.depot_stock, y.base_stock)
        assert x.availability == pytest.approx(y.availability, rel=1e-12)
        assert x.backorders == pytest.approx(y.backorders, rel=1e-12)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"objective": "backorders", "method": "metric"},
        {"cannibalise": True},
        {"waiting_demand": "part"},
    ],
)
def test_a_system_with_sub_systems_is_the_one_drawn_flat(options):
    # (Gathered, a system needs one skid of the two, whole: one way to run.)
    budget = 24000.0 if "waiting_demand" in options else 90000.0
    options = {**options, "budget": budget}
    like(
        nested().spares_front(BASES, INSIDE, **options),
        flat().spares_front(BASES, ACROSS, **options),
    )


def test_two_levels_down_and_every_part_needed():
    # The use case's fleet, the controllers in a cabinet in a room.
    cabinet = series({"c1": E([1 / 8000.0]), "c2": E([1 / 8000.0])})
    room = RepairableRBD(
        [("s", "valve"), ("valve", "cabinet"), ("cabinet", "t")],
        {"valve": swapped(5e3), "cabinet": cabinet},
    )
    rbd = RepairableRBD(
        [("s", "pump"), ("pump", "room"), ("room", "t")],
        {"pump": swapped(2e3), "room": room},
    )
    inside = {
        "pump": PARTS["pump"],
        ("room", "valve"): PARTS["valve"],
        "controller": {
            **PARTS["controller"],
            "nodes": [
                ("room", ("cabinet", "c1")),
                ("room", ("cabinet", "c2")),
            ],
        },
    }
    for waiting_demand in ("full", "system"):
        held = rbd.spares_allocation(
            BASES,
            inside,
            target_availability=0.95,
            waiting_demand=waiting_demand,
        )
        plain = fleet().spares_allocation(
            BASES,
            PARTS,
            target_availability=0.95,
            waiting_demand=waiting_demand,
        )
        # By default the backorders, as every part is needed.
        assert held.objective == "backorders"
        assert held.spend == plain.spend
        assert held.availability == pytest.approx(
            plain.availability, rel=1e-12
        )
        assert (
            held.depot_stock[("room", "valve")] == plain.depot_stock["valve"]
        )


def test_one_part_at_the_top_and_in_a_sub_system():
    # Two pumps in a skid and a third beside it, two of the three needed.
    skid = RepairableRBD(
        [("s", "p1"), ("s", "p2"), ("p1", "t"), ("p2", "t")],
        {"p1": swapped(2e3), "p2": swapped(2e3)},
    )
    rbd = RepairableRBD(
        [("s", "skid"), ("s", "p3"), ("skid", "both"), ("p3", "both")]
        + [("both", "t")],
        {"skid": skid, "p3": swapped(2e3), "both": PerfectReliability},
        k={"both": 2},
    )
    part = {
        "price": 1.0,
        "nodes": ["p3", ("skid", "p1"), ("skid", "p2")],
        "base_repair_time": 900.0,
    }
    found = rbd.spares_front({"x": 1}, {"pump": part}, budget=1.0)[0]
    # One system's three places, of which a Poisson number of mean 3 x 0.45
    # wait. p3 is needed, empty with chance E[min(X, 3)] / 3 on its own as a
    # needed place is taken; both the others with chance E[h (h - 1)] / 6.
    chance = [math.exp(-1.35) * 1.35**k / math.factorial(k) for k in range(40)]
    holes = [*chance[:3], 1 - sum(chance[:3])]
    alone = sum(k * p for k, p in enumerate(chance)) / 3
    both = sum(h * (h - 1) * p for h, p in enumerate(holes)) / 6
    assert found.availability == pytest.approx(
        (1 - alone) * (1 - both), rel=1e-12
    )


def test_what_a_sub_system_does_not_take():
    rbd = nested()
    with pytest.raises(ValueError, match="'a' is a sub-system, which is not"):
        rbd.spares_front(
            BASES, {"a": {"price": 1.0, "base_repair_time": 1.0}}, budget=1.0
        )
    with pytest.raises(ValueError, match="is not a component of the diagram"):
        rbd.spares_front(
            BASES,
            {
                "x": {
                    "price": 1.0,
                    "nodes": [("a", "p9")],
                    "base_repair_time": 1.0,
                }
            },
            budget=1.0,
        )
    crewed = RepairableRBD(
        [("s", "valve"), ("valve", "a"), ("a", "t")],
        {"valve": swapped(5e3), "a": skid(repair_crews=1)},
    )
    part = {"price": 1.0, "nodes": [("a", "seal")], "base_repair_time": 9.0}
    with pytest.raises(NotImplementedError, match="spares' demand assumes"):
        crewed.spares_front(BASES, {"seal": part}, budget=1.0)
    # Its rate given, no crew is waited for.
    crewed.spares_front(
        BASES, {"seal": {**part, "demand_rate": 1e-3}}, budget=1.0
    )
    with pytest.raises(NotImplementedError, match="levels are not weighed"):
        rbd.repair_levels(BASES, {"valve": {"price": 1.0}}, 1000.0)


# -- a front that is sure to be the best -------------------------------------


def one_base(seed, count):
    """Drawn bases on their own, each with two parts."""
    rng = np.random.default_rng(seed)
    for _ in range(count):
        yield {"x": int(rng.integers(1, 9))}, {
            name: {
                "price": float(rng.integers(1, 5)),
                "demand_rate": 0.01,
                "base_repair_fraction": float(rng.choice([1.0, 0.4, 0.0])),
                "base_repair_time": float(rng.uniform(5, 180)),
                "ship_time": float(rng.uniform(5, 60)),
                "depot_repair_time": float(rng.uniform(20, 150)),
            }
            for name in "ab"
        }


def test_at_one_base_every_point_is_the_best_of_every_stock():
    rbd = series({"a": E([1e-3]), "b": E([1e-3])})
    points, never, greedy = 0, 0, []
    for bases, parts in one_base(20270101, 25):
        everything = every_availability(
            parts, bases, 14.0, "vari-metric", lambda a, b: a * b
        )

        def best(spend):
            return max(row[1] for row in everything if row[0] <= spend)

        front = rbd.spares_front(
            bases, parts, budget=14.0, objective="log-availability"
        )
        spends = [point.spend for point in front]
        assert spends == sorted(set(spends))
        for point in front:
            assert point.availability == pytest.approx(
                best(point.spend), abs=1e-13
            )
            points += 1
        never += front[0].availability == 0.0
        if len(front) > 1:
            # No less than the second point costs buys as much.
            assert best(spends[1] - 0.5) < front[1].availability
        greedy += [
            best(point.spend) - point.availability
            for point in rbd.spares_front(
                bases, parts, budget=14.0, objective="availability"
            )
        ]
    assert points > 80
    assert never > 3
    # Which the steps by the availability itself are not.
    assert max(greedy) > 0.01


def test_a_base_never_up_starts_at_the_first_stock_that_brings_it_up():
    # Mean 3 of each in repair for 2 systems: up with two of each, 0.3755
    # squared, and with no fewer (UC-231).
    slow = {"price": 1.0, "demand_rate": 0.01, "base_repair_time": 150.0}
    rbd = series({"a": E([1e-3]), "b": E([1e-3])})
    front = rbd.spares_front(
        {"x": 2},
        {"a": slow, "b": slow},
        budget=6.0,
        objective="log-availability",
    )
    assert [point.spend for point in front] == [0.0, 4.0, 5.0, 6.0]
    assert front[1].availability == pytest.approx(0.3755**2, abs=1e-4)
    # With too little for that, nothing held is as good as any.
    front = rbd.spares_front(
        {"x": 2},
        {"a": slow, "b": slow},
        budget=3.0,
        objective="log-availability",
    )
    assert [point.spend for point in front] == [0.0]


def test_with_two_bases_it_is_their_product_that_is_the_best():
    # Each to the power of its systems; the fleet's availability need not be.
    rng = np.random.default_rng(20270102)
    rbd = series({"a": E([1e-3]), "b": E([1e-3])})
    for _ in range(6):
        bases = {"x": int(rng.integers(1, 6)), "y": int(rng.integers(1, 6))}
        parts = {
            name: {
                "price": float(rng.integers(1, 4)),
                "demand_rate": 0.01,
                "base_repair_time": float(rng.uniform(5, 90)),
            }
            for name in "ab"
        }
        front = rbd.spares_front(
            bases, parts, budget=9.0, objective="log-availability"
        )
        ups = {}
        for base, n in bases.items():
            # Every stock at each base alone (nothing goes to the depot).
            ups[base] = {
                row[2][0][1:] + row[2][1][1:]: (row[0], row[1])
                for row in every_availability(
                    parts, {base: n}, 9.0, "vari-metric", lambda a, b: a * b
                )
                if row[2][0][0] == row[2][1][0] == 0
            }

        def product(ups_of):
            return math.prod(up ** bases[base] for base, up in ups_of.items())

        for point in front:
            best = max(
                product({"x": x, "y": y})
                for spent_x, x in ups["x"].values()
                for spent_y, y in ups["y"].values()
                if spent_x + spent_y <= point.spend
            )
            assert product(point.base_availability) == pytest.approx(
                best, rel=1e-9
            )


def test_a_target_and_the_use_case_s_fleet_at_one_base():
    one = {"north": 12}
    sure = fleet().spares_allocation(
        one, PARTS, target_availability=0.95, objective="log-availability"
    )
    usual = fleet().spares_allocation(one, PARTS, target_availability=0.95)
    assert sure.objective == "log-availability"
    assert sure.availability >= 0.95
    assert sure.spend <= usual.spend


def test_where_it_is_not_sure_it_is_refused():
    log = {"objective": "log-availability", "budget": 1.0}
    with pytest.raises(NotImplementedError, match="needs every part"):
        pair().spares_front(
            {"x": 2},
            {
                "a": {
                    "price": 1.0,
                    "nodes": ["a1", "a2"],
                    "base_repair_time": 9.0,
                }
            },
            **log,
        )
    with pytest.raises(NotImplementedError, match="cannibalise=True"):
        fleet().spares_front(BASES, PARTS, cannibalise=True, **log)
    with pytest.raises(NotImplementedError, match="sure to give the best"):
        fleet().spares_front(BASES, PARTS, waiting_demand="part", **log)
    flown = {**PARTS["pump"], "emergency_time": 24.0}
    with pytest.raises(NotImplementedError, match="Part 'pump'"):
        fleet().spares_front(BASES, {**PARTS, "pump": flown}, **log)
    assert "log-availability" in _echelons.OBJECTIVES
