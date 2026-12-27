"""``spares_allocation(budget=...)`` spends what the front leaves of a budget
between two of its points (the maintenance README's UC-238)."""

import numpy as np
import pytest

from repyability.tests.test_spares_echelons import (
    E,
    every_availability,
    pair,
    series,
)

OBJECTIVES = ("backorders", "availability", "log-availability")


def two(demands, prices, **kwargs):
    """Two parts repaired at their bases in 100, with those demands in it."""
    return {
        name: {
            "price": float(price),
            "demand_rate": demand / 100.0,
            "base_repair_time": 100.0,
            **kwargs,
        }
        for name, demand, price in zip("ab", demands, prices)
    }


def both():
    return series({"a": E([1e-3]), "b": E([1e-3])})


def test_what_is_left_of_a_budget_by_hand():
    # One system, one part at 10, a load of 1: METRIC's backorders with s
    # held, 1, 0.3679, 0.1036, ... It is up with the chance 1 - EBO, and the
    # hull goes through every count, so a budget of 25 buys two.
    part = {"a": two([1.0], [10])["a"]}
    rbd = series({"a": E([1e-3])})
    held = rbd.spares_allocation({"x": 1}, part, budget=25.0, method="metric")
    assert held.spend == 20.0
    left = 1.0 - np.exp(-1.0) - np.exp(-1.0)  # E[X] - P(X > 0) - P(X > 1)
    assert held.backorders == pytest.approx(1.0 - 1.0 + np.exp(-1.0) - left)


def test_a_first_step_dearer_than_the_budget_is_not_all_there_is():
    # The front's first step is for the dear part: a budget short of it
    # bought nothing, where the other part's spares gain something.
    bases, parts = {"x": 5, "y": 3}, two([0.146, 2.161], [33, 8])
    rbd = both()
    ways = {"budget": 80.1, "method": "metric", "objective": "availability"}
    front = rbd.spares_front(bases, parts, **ways)
    held = rbd.spares_allocation(bases, parts, **ways)
    best = max(
        row[1]
        for row in every_availability(
            parts, bases, 80.1, "metric", lambda a, b: a * b
        )
    )
    assert front[-1].availability < 0.01
    assert held.spend <= 80.1
    assert held.availability == pytest.approx(best, abs=1e-12)
    assert held.availability > 0.3


def drawn(seed, fleets):
    """Two bases and two parts, whose prices and demands are far apart."""
    rng = np.random.default_rng(seed)
    for _ in range(fleets):
        bases = {base: int(rng.integers(1, 6)) for base in "xy"}
        prices = rng.integers(1, 40, 2)
        parts = two(
            10 ** rng.uniform(-2.0, 0.7, 2),
            prices,
            base_repair_fraction=float(rng.choice([1.0, 0.5])),
            ship_time=100.0,
            depot_repair_time=float(rng.uniform(20.0, 200.0)),
        )
        yield bases, parts, [f * float(prices.sum()) for f in (0.6, 1.7, 2.9)]


def test_drawn_budgets_against_every_stock():
    rbd, short, front_short = both(), [], []
    for bases, parts, budgets in drawn(20280108, 24):
        everything = [
            row[:2]
            for row in every_availability(
                parts, bases, budgets[-1], "metric", lambda a, b: a * b
            )
        ]
        for budget in budgets:
            ways = dict(
                budget=budget, method="metric", objective="availability"
            )
            held = rbd.spares_allocation(bases, parts, **ways)
            last = rbd.spares_front(bases, parts, **ways)[-1]
            best = max(up for spend, up in everything if spend <= budget)
            assert held.spend <= budget
            assert last.availability - 1e-12 <= held.availability
            assert held.availability <= best + 1e-12
            short.append(best - held.availability)
            front_short.append(best - last.availability)
    assert np.mean(short) < 0.1 * np.mean(front_short)
    assert np.mean(np.array(short) < 1e-9) > 0.9


def test_the_front_does_not_depend_on_its_budget():
    rbd = both()
    for bases, parts, budgets in drawn(20280110, 10):

        def front(budget, bases=bases, parts=parts):
            return [
                point.to_dict()
                for point in rbd.spares_front(
                    bases, parts, budget=budget, objective="availability"
                )
            ]

        whole = front(budgets[-1])
        for share in np.arange(1, 10) / 10:
            budget = share * budgets[-1]
            assert front(budget) == [p for p in whole if p["spend"] <= budget]


@pytest.mark.parametrize(
    ("bases", "a", "b"),
    [
        # The front's own last point is better than what the best steps within
        # the budget come to, from where the front's best step is past it.
        ((2, 4), (1.0, 190.0, 80.0), (2.0, 120.0, 190.0)),
        # What is left is spent from there, not from the front's end.
        ((5, 3), (1.0, 140.0, 130.0), (3.0, 100.0, 70.0)),
        ((2, 1), (2.0, 150.0, 190.0), (7.0, 130.0, 10.0)),
        # Of the steps that fit, the best for its money.
        ((4, 4), (4.0, 10.0, 160.0), (1.0, 170.0, 40.0)),
        ((2, 2), (7.0, 150.0, 10.0), (3.0, 10.0, 180.0)),
    ],
)
def test_where_what_is_left_is_spent_from(bases, a, b):
    bases = dict(zip("xy", bases))
    parts = {
        name: {
            "price": price,
            "demand_rate": 0.01,
            "base_repair_time": {"x": x, "y": y},
        }
        for name, (price, x, y) in {"a": a, "b": b}.items()
    }
    ways = dict(budget=29.0, method="metric", objective="availability")
    held = both().spares_allocation(bases, parts, **ways)
    front = both().spares_front(bases, parts, **ways)
    more = both().spares_front(bases, parts, **{**ways, "budget": 60.0})
    assert [p.to_dict() for p in front] == [
        p.to_dict() for p in more if p.spend <= 29.0
    ]
    last = front[-1]
    best = max(
        row[1]
        for row in every_availability(
            parts, bases, 29.0, "metric", lambda a, b: a * b
        )
    )
    assert held.availability >= last.availability - 1e-12
    assert held.availability == pytest.approx(best, abs=0.05)


PUMP = {
    "price": 30.0,
    "demand_rate": 0.02,
    "base_repair_fraction": 0.5,
    "base_repair_time": 40.0,
    "ship_time": 30.0,
    "depot_repair_time": 90.0,
}
VALVE = {**PUMP, "price": 11.0, "demand_rate": 0.012}
KIT = {
    **PUMP,
    "modules": {
        "seal": {
            "price": 4.0,
            "share": 0.6,
            "base_repair_time": 50.0,
            "depot_repair_time": 90.0,
            "ship_time": 30.0,
            "base_repair_fraction": 0.5,
        }
    },
}
KINDS = {
    "plain": (PUMP, {}),
    "kit": (KIT, {}),
    "emergency": (
        {**PUMP, "emergency_time": 10.0},
        {},
    ),
    "pool": ({**PUMP, "transfer_time": 5.0}, {"pools": [["x", "y"]]}),
    "cannibalise": (PUMP, {"cannibalise": True}),
    "waiting": (PUMP, {"waiting_demand": "part"}),
    "system": (PUMP, {"waiting_demand": "system"}),
}


#: What each is asked by: a sum over the parts alone goes by its logarithm,
#: and cannibalising is by availability.
ASKED = [
    (kind, objective)
    for kind in KINDS
    for objective in OBJECTIVES
    if kind == "plain"
    or objective == "availability"
    or (objective == "backorders" and kind != "cannibalise")
]


def worth(held, objective, bases):
    """What the objective makes the most of."""
    if objective == "backorders":
        return -held.backorders
    if objective == "availability":
        return held.availability
    ups = [held.base_availability[base] for base in bases]
    return sum(n * np.log(max(u, 1e-300)) for n, u in zip(bases.values(), ups))


def one_more(held, parts):
    """Each stock with one spare more, and what that costs."""
    for name in held.depot_stock:
        price = (
            parts[name[0]]["modules"][name[1]]["price"]
            if isinstance(name, tuple)
            else parts[name]["price"]
        )
        depot = {**held.depot_stock, name: held.depot_stock[name] + 1}
        yield held.spend + price, depot, held.base_stock
        for base, stock in held.base_stock.items():
            more = {**stock, name: stock[name] + 1}
            yield (
                held.spend + price,
                held.depot_stock,
                {**held.base_stock, base: more},
            )


@pytest.mark.parametrize(("kind", "objective"), ASKED)
def test_every_kind_spends_what_is_left(kind, objective):
    # Never worse than the front's last point, and no one spare more that the
    # budget has room for, at any site, would gain anything.
    pump, ways = KINDS[kind]
    bases, parts, more = {"x": 3, "y": 2}, {"a": pump, "b": VALVE}, 0
    rbd = both()
    budgets = [9.0, 29.0, 45.0, 62.0, 78.0, 101.0, 123.0]
    if objective == "log-availability":  # from when both bases can be up
        budgets = [140.0, 180.0, 220.0, 260.0, 300.0]
    for budget in budgets:
        asked = {**ways, "budget": budget, "objective": objective}
        last = rbd.spares_front(bases, parts, **asked)[-1]
        held = rbd.spares_allocation(bases, parts, **asked)
        found = worth(held, objective, bases)
        assert held.spend <= budget
        assert found >= worth(last, objective, bases) - 1e-12
        more += held.spend > last.spend
        for spend, depot, stock in one_more(held, parts):
            if spend <= budget:
                then = rbd.spares_allocation(
                    bases, parts, depot_stock=depot, base_stock=stock, **ways
                )
                assert worth(then, objective, bases) <= found + 1e-9
    assert more > 0


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_one_part_is_the_best_at_every_budget(objective):
    rbd = series({"a": E([1e-3])})
    for bases, parts, _ in drawn(20280109, 6):
        part = {"a": {**parts["a"], "price": 7.0}}
        # Every stock of six spares or fewer, valued as given.
        every = [
            (
                7.0 * (depot + x + y),
                worth(
                    rbd.spares_allocation(
                        bases,
                        part,
                        depot_stock={"a": depot},
                        base_stock={"x": {"a": x}, "y": {"a": y}},
                        method="metric",
                    ),
                    objective,
                    bases,
                ),
            )
            for depot in range(
                7 if part["a"]["base_repair_fraction"] < 1 else 1
            )
            for x in range(7 - depot)
            for y in range(7 - depot - x)
        ]
        for budget in (6.9, 7.0, 13.0, 21.0, 30.0, 47.0):
            held = rbd.spares_allocation(
                bases,
                part,
                budget=budget,
                method="metric",
                objective=objective,
            )
            assert held.spend <= budget
            best = max(value for spend, value in every if spend <= budget)
            if best < -500.0:
                continue  # a base is down whatever is bought: see below
            assert worth(held, objective, bases) == pytest.approx(
                best, rel=1e-9, abs=1e-12
            )


def test_a_base_that_the_budget_brings_up_is_brought_up():
    # Too little for both bases: their product is 0 whatever is bought, and
    # the base that can be up is.
    bases, parts = {"x": 1, "y": 3}, {"a": two([2.0], [10])["a"]}
    rbd = series({"a": E([1e-3])})
    ways = {"method": "metric", "objective": "log-availability"}
    whole = rbd.spares_front(bases, parts, budget=200.0, **ways)
    least = whole[1].spend
    assert min(whole[0].base_availability.values()) == 0.0
    held = rbd.spares_allocation(bases, parts, budget=least - 1.0, **ways)
    assert 0.0 < held.availability and held.spend < least
    assert min(held.base_availability.values()) == 0.0


def test_a_target_is_reached_within_what_is_left():
    # The dear part's step alone would do it past the budget; two of the
    # other are enough.
    bases, parts = {"x": 5, "y": 3}, two([0.146, 2.161], [33, 8])
    ways = {"method": "metric", "objective": "availability"}
    held = both().spares_allocation(
        bases, parts, budget=80.1, target_availability=0.3, **ways
    )
    assert 0.3 <= held.availability and held.spend <= 80.1
    with pytest.raises(ValueError, match="Raise the budget"):
        both().spares_allocation(
            bases, parts, budget=80.1, target_availability=0.5, **ways
        )


def test_a_pair_spends_what_is_left():
    parts = {"a": {**PUMP, "nodes": ["a1", "a2"]}, "b": VALVE}
    held = pair().spares_allocation({"x": 3, "y": 2}, parts, budget=100.0)
    last = pair().spares_front({"x": 3, "y": 2}, parts, budget=100.0)[-1]
    assert held.spend <= 100.0
    assert held.availability >= last.availability
    assert 100.0 - held.spend < 11.0
