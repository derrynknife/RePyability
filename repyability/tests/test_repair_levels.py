"""Whether each part is repaired at the base, at the depot or thrown away
(UC-144): fleets worked by hand, every choice of levels and every stock
tried, and the search for the equipment to buy against every choice and an
integer program. The published totals are in ``accuracy/spares_sites.py``."""

import json
import math

import numpy as np
import pytest
import surpyval as surv
from scipy import optimize, sparse

from repyability import RepairableRBD, RepairLevels
from repyability.rbd import _repair_levels, routes
from repyability.tests.accuracy import load
from repyability.tests.accuracy.spares_sites import (
    cheapest_stock,
    handled,
    two_levels,
)

E = surv.Exponential.from_params
BASES = {"north": 12, "south": 8}
YEARS = 87_600.0  # ten of them, in hours: 876 pumps fail
BENCH = {"bench": {"price": 150_000.0}}
PUMP = {
    "price": 12_000.0,
    "ship_time": 72.0,
    "ship_cost": 150.0,
    "base_repair_time": 48.0,
    "base_repair_cost": 900.0,
    "base_needs": ["bench"],
    "depot_repair_time": 600.0,
    "depot_repair_cost": 700.0,
    "depot_needs": ["bench"],
    "lead_time": 1000.0,
}


def swap(rate):
    return {"reliability": E([rate]), "repairability": "instant"}


def pumps(rate=1 / 2000, **options):
    return RepairableRBD(
        [("s", "pump"), ("pump", "t")], {"pump": swap(rate)}, **options
    )


def levels(rbd, parts, horizon=YEARS, bases=BASES, equipment=BENCH, **options):
    return rbd.repair_levels(
        bases, parts, horizon, equipment=equipment, **options
    )


# -- by hand -----------------------------------------------------------------


def test_the_pumps_by_hand():
    """No price on waiting: 876 failures at each level's price, and the
    benches."""
    found = levels(pumps(), {"pump": PUMP})
    assert found.levels == {"pump": "depot"}
    base, depot = 876 * 900 + 2 * 150_000, 876 * (700 + 2 * 150) + 150_000
    assert found.alternatives["pump"] == pytest.approx(
        {"base": base, "depot": depot, "discard": 876 * (12_000 + 150)},
        rel=1e-12,
    )
    assert found.total_cost == found.alternatives["pump"]["depot"]
    assert found.part_costs["pump"] == pytest.approx(
        {
            "work": 876 * 700.0,
            "transport": 876 * 300.0,
            "new": 0.0,
            "spares": 0.0,
            "waiting": 0.0,
        }
    )
    assert found.equipment_costs == {"bench": 150_000.0}
    assert found.base_equipment == {"north": [], "south": []}
    assert found.depot_equipment == ["bench"]
    assert found.stock.spend == 0.0
    assert found.stock.objective == "cost"


def test_the_spares_change_the_level():
    """At 200 an hour for a system down, a pump away for longer takes
    more spares: the base's bench pays. Each base's repairs are Poisson,
    and a spare more is held while the chance of needing it is worth its
    price."""
    found = levels(pumps(downtime_cost_rate=200.0), {"pump": PUMP})
    assert found.levels == {"pump": "base"}
    waiting = 0.0
    for base, failures in ("north", 12 * 48 / 2000), ("south", 8 * 48 / 2000):
        more = [  # the chance that more than k are in repair
            1.0
            - math.exp(-failures)
            * sum(failures**j / math.factorial(j) for j in range(k + 1))
            for k in range(12)
        ]
        held = sum(200.0 * YEARS * chance > 12_000.0 for chance in more)
        assert found.stock.base_stock[base] == {"pump": held}
        assert held == 3
        waiting += 200.0 * YEARS * sum(more[held:])
    assert found.stock.depot_stock == {"pump": 0}
    costs = found.part_costs["pump"]
    assert costs["spares"] == 6 * 12_000.0
    assert costs["waiting"] == pytest.approx(waiting, rel=1e-9)
    assert found.total_cost == pytest.approx(
        876 * 900 + 2 * 150_000 + 72_000 + waiting, rel=1e-12
    )
    # Away for a depot's repair, or for a new one to come.
    for level, fixed in ("depot", 876 * 1000 + 150_000), (
        "discard",
        876 * 12_150,
    ):
        stock = cheapest_stock([12, 8], 1 / 2000, PUMP, level, 200.0 * YEARS)
        assert found.alternatives["pump"][level] == pytest.approx(
            fixed + stock, rel=1e-9
        )


def test_a_bench_there_for_one_part_is_free_for_another():
    """Alone, neither part is worth a bench at the base: together they
    are."""
    one = {
        "price": 1000.0,
        "ship_time": 10.0,
        "demand_rate": 1e-3,
        "base_repair_time": 10.0,
        "base_repair_cost": 0.0,
        "base_needs": ["bench"],
        "lead_time": 10.0,
    }
    bases = {"only": 1}  # one failure in the horizon
    price = {"bench": {"price": 1500.0}}
    for parts, level, total in (
        ({"a": one}, "discard", 1000.0),
        ({"b": one}, "discard", 1000.0),
        ({"a": one, "b": one}, "base", 1500.0),
    ):
        found = levels(pumps(), parts, 1000.0, bases, price)
        assert set(found.levels.values()) == {level}
        assert found.total_cost == pytest.approx(total)
    # With one thrown away the other's cheapest is to go with it, or to
    # have the bench alone: 2,000 either way it is thrown away.
    assert found.alternatives["a"] == pytest.approx(
        {"base": 1500.0, "discard": 2000.0}
    )


def test_each_base_has_its_own_costs_and_what_it_cannot_do_goes_on():
    """North repairs three quarters of its pumps, south none (so it buys
    no bench); the rest go to the depot, which then needs its own."""
    part = {
        **PUMP,
        "base_repair_fraction": {"north": 0.75, "south": 0.0},
        "base_repair_cost": {"north": 500.0, "south": 9e9},
        "ship_cost": {"north": 100.0, "south": 10.0},
    }
    found = levels(pumps(), {"pump": part})
    north, south = 876 * 0.6, 876 * 0.4
    base = (
        north * (0.75 * 500 + 0.25 * (700 + 200)) + south * (700 + 20)
    ) + 2 * 150_000
    assert found.alternatives["pump"] == pytest.approx(
        {
            "base": base,
            "depot": 876 * 700 + north * 200 + south * 20 + 150_000,
            "discard": 876 * 12_000 + north * 100 + south * 10,
        }
    )
    del part["lead_time"]
    alone = {**part, "depot_repair_cost": 5000.0}
    found = levels(pumps(), {"pump": alone})
    assert found.levels == {"pump": "base"}
    assert found.base_equipment == {"north": ["bench"], "south": []}
    assert found.depot_equipment == ["bench"]
    assert found.equipment_costs == {"bench": 300_000.0}


def test_pumps_repaired_at_the_base_with_modules_from_the_depot():
    """The levels of a module by hand: found where the pump is repaired,
    in six repairs of ten."""
    seal = {
        "price": 2000.0,
        "share": 0.6,
        "ship_time": 48.0,
        "ship_cost": 20.0,
        "base_repair_time": 24.0,
        "base_repair_cost": 300.0,
        "base_needs": ["rig"],
        "depot_repair_time": 400.0,
        "depot_repair_cost": 200.0,
        "depot_needs": ["rig"],
        "lead_time": 900.0,
        "discard_cost": 5.0,
        "discard_needs": ["bin"],
    }
    part = {
        **PUMP,
        "base_repair_cost": 400.0,
        "base_needs": [],
        "modules": {"seal": seal},
    }
    rig = {"rig": {"price": 90_000.0}, "bin": {"cost_rate": 0.1}}
    found = levels(pumps(), {"pump": part}, equipment={**BENCH, **rig})
    seals = 876 * 0.6
    at_base = {
        "base": seals * 300 + 2 * 90_000,
        "depot": seals * (200 + 2 * 20) + 90_000,
        "discard": seals * (2000 + 5 + 20) + 2 * 8760,
    }
    # In the depot's shop a seal is there already, and one bin does.
    at_depot = {
        "depot": seals * 200 + 90_000,
        "discard": seals * (2000 + 5) + 8760,
    }
    pump = {"base": 876 * 400, "depot": 876 * 1000 + 150_000}
    whole = 876 * 12_150
    assert found.levels == {"pump": "base", ("pump", "seal"): "depot"}
    assert found.alternatives == {
        "pump": pytest.approx(
            {
                "base": pump["base"] + min(at_base.values()),
                "depot": pump["depot"] + min(at_depot.values()),
                "discard": whole,
            }
        ),
        ("pump", "seal"): pytest.approx(
            {
                "base": pump["base"] + at_base["base"],
                "depot": pump["base"] + at_base["depot"],
                "discard": pump["base"] + at_base["discard"],
            }
        ),
    }
    assert found.part_costs["pump", "seal"]["work"] == pytest.approx(
        seals * 200
    )
    assert found.part_costs["pump", "seal"]["transport"] == pytest.approx(
        seals * 40
    )


def test_modules_go_with_a_part_thrown_away():
    part = {
        "price": 1.0,
        "ship_time": 1.0,
        "lead_time": 5.0,
        "depot_repair_time": 5.0,
        "depot_repair_cost": 900.0,
        "modules": {
            "seal": {
                "price": 9e9,
                "share": 0.5,
                "depot_repair_time": 1.0,
                "depot_repair_cost": 0.0,
            }
        },
    }
    found = levels(pumps(downtime_cost_rate=1.0), {"pump": part})
    assert found.levels == {"pump": "discard", ("pump", "seal"): "discard"}
    assert set(found.part_costs["pump", "seal"].values()) == {0.0}
    # It is not a part of its own then, with a level or a stock.
    assert ("pump", "seal") not in found.stock.depot_stock
    assert found.alternatives["pump", "seal"].keys() == {"depot", "discard"}


# -- every choice ------------------------------------------------------------


@pytest.mark.parametrize("seed", range(100, 125))
def test_against_every_choice_and_every_stock(seed):
    """Drawn fleets (``levels_of_repair``): the total and each part's
    alternatives are the least of every choice, each failure followed."""
    problem = load()["spares_sites.levels_of_repair"]
    for answer in problem.answers(seed):
        np.testing.assert_allclose(answer.given(), answer.right, rtol=1e-9)


def options_drawn(rng, parts, pieces, sites, dearest):
    """Ways to handle parts, as the search takes them, and what one of
    each piece costs."""
    prices = {i: dearest * rng.random() ** 3 for i in range(pieces)}
    options = []
    for _ in range(parts):
        ways = []
        for _ in range(int(rng.integers(1, 5))):
            wanted = rng.choice(pieces, int(rng.integers(0, 3)))
            at = (
                range(sites)
                if rng.random() < 0.5
                else [int(rng.integers(sites))]
            )
            needs = [(int(piece), site) for piece in wanted for site in at]
            ways.append((50.0 * rng.random(), needs))
        options.append(ways)
    return options, prices


def bought(options, picks):
    return {
        need for ways, pick in zip(options, picks) for need in ways[pick][1]
    }


def test_the_search_against_every_choice():
    import itertools

    rng = np.random.default_rng(3)
    for _ in range(200):
        options, prices = options_drawn(
            rng, int(rng.integers(1, 6)), 4, int(rng.integers(1, 4)), 80.0
        )
        total, picks = _repair_levels._cheapest(options, prices)

        def cost(picks):
            return sum(w[p][0] for w, p in zip(options, picks)) + sum(
                prices[piece] for piece, _ in bought(options, picks)
            )

        every = itertools.product(*(range(len(ways)) for ways in options))
        assert total == pytest.approx(min(map(cost, every)), rel=1e-12)
        assert total == pytest.approx(cost(picks), rel=1e-12)


@pytest.mark.parametrize("seed", range(6))
def test_the_search_against_an_integer_program(seed):
    """Forty parts and a dozen pieces, too many to try every choice:
    ``x`` picks a way of each part, ``y`` buys a piece at a site, and no
    way is picked without what it needs."""
    rng = np.random.default_rng(seed)
    options, prices = options_drawn(rng, 40, 12, 3, 300.0)
    total, _ = _repair_levels._cheapest(options, prices)
    ways = [(i, way) for i, each in enumerate(options) for way in each]
    pieces = sorted({need for _, (_, needs) in ways for need in needs})
    count = len(ways) + len(pieces)
    rows, low = [], []
    for part in range(len(options)):
        rows.append({x: 1.0 for x, (i, _) in enumerate(ways) if i == part})
        low.append(1.0)
    for x, (_, (_, needs)) in enumerate(ways):
        for need in set(needs):
            rows.append({x: -1.0, len(ways) + pieces.index(need): 1.0})
            low.append(0.0)
    table = sparse.lil_array((len(rows), count))
    for r, row in enumerate(rows):
        for column, value in row.items():
            table[r, column] = value
    found = optimize.milp(
        [cost for _, (cost, _) in ways] + [prices[p] for p, _ in pieces],
        integrality=np.ones(count),
        bounds=optimize.Bounds(0, 1),
        constraints=optimize.LinearConstraint(table.tocsr(), low, np.inf),
        options={"mip_rel_gap": 0.0},
    )
    assert found.success
    assert total == pytest.approx(found.fun, rel=1e-6)


def test_a_search_too_large_says_what_to_do(monkeypatch):
    monkeypatch.setattr(_repair_levels, "MOST_BRANCHES", 1)
    options, prices = options_drawn(np.random.default_rng(1), 8, 5, 2, 90.0)
    with pytest.raises(NotImplementedError, match="leave out the levels"):
        _repair_levels._cheapest(options, prices)


# -- the spares of a part and its modules ------------------------------------


MOTOR = {
    "price": 60_000.0,
    "ship_time": 72.0,
    "ship_cost": 150.0,
    "base_repair_fraction": 0.8,
    "base_repair_time": 24.0,
    "base_repair_cost": 900.0,
    "depot_repair_time": 240.0,
    "depot_repair_cost": 700.0,
    "modules": {
        "winding": {
            "price": 8000.0,
            "share": 0.7,
            "ship_time": 72.0,
            "ship_cost": 50.0,
            "base_repair_time": 48.0,
            "base_repair_cost": 300.0,
            "base_needs": ["bench"],
            "depot_repair_time": 500.0,
            "depot_repair_cost": 250.0,
            "depot_needs": ["bench"],
        }
    },
}


@pytest.mark.parametrize("method", ["vari-metric", "metric"])
def test_what_a_part_with_modules_costs(method):
    """At each level the costs are those of the stock held: the
    backorders the published equations give it, every one waited for
    priced, and no spare more or less costing less."""
    rate, worth = 1 / 2000, 200.0 * YEARS
    closed = ["base_repair_time", "depot_repair_time"]
    for module in closed:
        spec = {**MOTOR["modules"]["winding"]}
        if module == "base_repair_time":
            del spec[module]
        part = {**MOTOR, "modules": {"winding": spec}}
        found = levels(
            pumps(rate, downtime_cost_rate=200.0),
            {"pump": part},
            bases={"north": 5, "south": 3},
            method=method,
        )
        winding = found.levels["pump", "winding"]
        assert found.levels["pump"] == "base"
        inside = {**spec}
        if winding == "depot":
            inside["base_repair_fraction"] = 0.0
        unit = {**part, "modules": {"winding": inside}}
        names = {None: "pump", "winding": ("pump", "winding")}

        def cost(stock):
            """Of a stock, ``{name: [depot, north, south]}``."""
            short = two_levels(
                [5, 3],
                rate,
                unit,
                {name: (held[0], held[1:]) for name, held in stock.items()},
                method,
            )
            spend = 60_000.0 * sum(stock[None]) + 8000.0 * sum(
                stock["winding"]
            )
            return spend, worth * sum(short)

        held = {
            name: [found.stock.depot_stock[key]]
            + [
                found.stock.base_stock[base][key]
                for base in ("north", "south")
            ]
            for name, key in names.items()
        }
        spend, waiting = cost(held)
        costs = found.part_costs
        assert costs["pump"]["waiting"] == pytest.approx(waiting, rel=1e-9)
        assert costs["pump"]["spares"] == 60_000.0 * sum(held[None])
        assert sum(kinds["spares"] for kinds in costs.values()) == spend
        assert found.stock.spend == spend
        for name in held:
            for site in range(3):
                for change in -1, 1:
                    other = {k: list(v) for k, v in held.items()}
                    other[name][site] += change
                    if other[name][site] >= 0:
                        assert sum(cost(other)) >= spend + waiting
        flow, needs = handled(
            [5, 3], rate, unit, {None: "base", "winding": winding}
        )
        assert found.total_cost == pytest.approx(
            YEARS * flow + 150_000.0 * len(needs) + spend + waiting, rel=1e-9
        )


# -- what the result says ----------------------------------------------------


def two_parts():
    valve = {
        "price": 500.0,
        "demand_rate": 1 / 5000,
        "ship_time": 72.0,
        "ship_cost": 30.0,
        "base_repair_time": 24.0,
        "base_repair_cost": 250.0,
        "base_needs": ["bench"],
        "lead_time": 500.0,
    }
    return {"pump": PUMP, "valve": valve}


def test_the_costs_add_up():
    found = levels(pumps(downtime_cost_rate=200.0), two_parts())
    assert isinstance(found, RepairLevels)
    parts = [sum(kinds.values()) for kinds in found.part_costs.values()]
    assert found.total_cost == pytest.approx(
        sum(parts) + sum(found.equipment_costs.values()), rel=1e-12
    )
    assert found.stock.spend == sum(
        kinds["spares"] for kinds in found.part_costs.values()
    )
    for item, costs in found.alternatives.items():
        assert costs[found.levels[item]] == found.total_cost
        assert min(costs.values()) == found.total_cost


def test_the_order_of_the_parts_and_the_bases_does_not_matter():
    parts, rbd = two_parts(), pumps(downtime_cost_rate=200.0)
    here = levels(rbd, parts)
    there = levels(
        rbd,
        dict(reversed(parts.items())),
        bases=dict(reversed(BASES.items())),
    )
    assert there.levels == here.levels
    assert there.total_cost == pytest.approx(here.total_cost, rel=1e-12)
    assert there.stock.base_stock == here.stock.base_stock


def test_the_rates_are_discounted_and_what_is_bought_at_the_start_is_not():
    """The same as a horizon of ``(1 - exp(-r h)) / r``."""
    rbd, parts = pumps(downtime_cost_rate=200.0), two_parts()
    equipment = {"bench": {"price": 150_000.0, "cost_rate": 0.5}}
    discounted = levels(rbd, parts, equipment=equipment, discount_rate=1e-5)
    present = (1 - math.exp(-1e-5 * YEARS)) / 1e-5
    plain = levels(rbd, parts, present, equipment=equipment)
    assert discounted.levels == plain.levels
    assert discounted.total_cost == pytest.approx(plain.total_cost, rel=1e-12)
    assert discounted.equipment_costs["bench"] == pytest.approx(
        2 * (150_000 + 0.5 * present)
    )


def test_the_unit_of_time_does_not_matter():
    """The same fleet in days, by the hour's rates over 24."""

    def in_days(spec):
        return {
            key: (
                value / 24
                if key.endswith("_time")
                else value * 24 if key == "demand_rate" else value
            )
            for key, value in spec.items()
        }

    hours = levels(pumps(downtime_cost_rate=200.0), two_parts())
    days = levels(
        pumps(24 / 2000, downtime_cost_rate=200.0 * 24),
        {name: in_days(spec) for name, spec in two_parts().items()},
        YEARS / 24,
    )
    assert days.levels == hours.levels
    assert days.total_cost == pytest.approx(hours.total_cost, rel=1e-9)
    assert days.stock.base_stock == hours.stock.base_stock


def pair(**options):
    """Two pumps in each system, either enough."""
    units = {
        "p1": {**swap(1 / 2000), "downtime_cost": 30.0},
        "p2": {**swap(1 / 2000), "downtime_cost": 50.0},
    }
    edges = [("s", "p1"), ("s", "p2"), ("p1", "t"), ("p2", "t")]
    return RepairableRBD(edges, units, **options)


def test_a_wait_costs_what_the_components_say_theirs_does():
    """Of a pair, one missing costs 30 an hour and the other 50: 40 for a
    pump waited for, on average."""
    found = levels(pair(), {"pump": {**PUMP, "nodes": ["p1", "p2"]}})
    single = levels(pumps(1 / 1000, downtime_cost_rate=40.0), {"pump": PUMP})
    assert found.levels == single.levels
    assert found.total_cost == pytest.approx(single.total_cost, rel=1e-12)


def test_the_stock_is_valued_as_spares_allocation_values_it():
    """On a series system, and on a pair of pumps of which either does."""
    for rbd, extra in (
        (pumps(downtime_cost_rate=200.0), {}),
        (pair(), {"nodes": ["p1", "p2"]}),
    ):
        found = levels(rbd, {"pump": {**PUMP, **extra}}).stock
        spec = {
            key: PUMP[key]
            for key in ("price", "ship_time", "base_repair_time")
        }
        given = rbd.spares_allocation(
            BASES,
            {"pump": {**spec, **extra}},
            depot_stock=found.depot_stock,
            base_stock=found.base_stock,
        )
        assert found.spend > 0.0
        assert found.objective == "cost"
        for name in (
            "spend",
            "availability",
            "backorders",
            "base_availability",
        ):
            assert found[name] == pytest.approx(given[name], rel=1e-12)


def test_with_no_price_on_waiting_no_spares_are_held():
    """Every pump and valve in its base's repair is one waited for."""
    found = levels(pumps(), two_parts())
    assert set(found.levels.values()) == {"base"}
    assert found.stock.spend == 0.0
    assert found.stock.backorders == pytest.approx(
        20 * (48 / 2000 + 24 / 5000)
    )


def test_through_json():
    parts = {"pump": MOTOR}
    found = levels(pumps(), parts)
    sent = json.loads(json.dumps(found.to_dict()))
    assert sent["total_cost"] == found.total_cost
    assert sent["stock"]["spend"] == found.stock.spend
    assert list(sent["levels"].values()) == list(found.levels.values())
    assert dict(found)["levels"] == found["levels"] == found.levels


# -- what is refused ---------------------------------------------------------


@pytest.mark.parametrize(
    "change, message",
    [
        ({"base_repair_cost": None}, "give its 'base_repair_cost'"),
        ({"depot_repair_cost": None}, "give its 'depot_repair_cost'"),
        ({"base_repair_cost": -1.0}, "base_repair_cost must be a number"),
        ({"ship_cost": "free"}, "ship_cost must be a number"),
        ({"ship_cost": {"north": 1.0}}, "ship_cost by base must name every"),
        ({"discard_cost": True}, "discard_cost must be a number"),
        ({"lead_time": -5.0}, "depot_repair_time must be a number"),
        ({"base_needs": "bench"}, "base_needs must be a list"),
        ({"base_needs": ["rig"]}, r"names \['rig'\], not in equipment"),
        ({"price": None}, "price must be a number"),
        ({"lead_times": 3.0}, r"unknown keys \['lead_times'\]"),
        (
            dict.fromkeys(
                ["base_repair_time", "depot_repair_time", "lead_time"]
            ),
            "give the time of each level it can be at",
        ),
    ],
)
def test_a_part_s_spec_is_checked(change, message):
    with pytest.raises(ValueError, match=message):
        levels(pumps(), {"pump": {**PUMP, **change}})


@pytest.mark.parametrize(
    "options, message",
    [
        ({"horizon": -1.0}, "horizon"),
        ({"horizon": [1.0, 2.0]}, "horizon must be one number"),
        ({"horizon": math.inf}, "horizon"),
        ({"discount_rate": -0.1}, "discount_rate"),
        ({"method": "exact"}, "method must be"),
        ({"bases": {}}, "bases must be a dict"),
        ({"equipment": ["bench"]}, "equipment must be a dict"),
        ({"equipment": {"bench": 5.0}}, "give a dict of its 'price'"),
        ({"equipment": {"bench": {}}}, "give a dict of its 'price'"),
        ({"equipment": {"bench": {"cost": 5.0}}}, "give a dict of its"),
        ({"equipment": {"bench": {"price": -5.0}}}, "price must be a number"),
    ],
)
def test_the_arguments_are_checked(options, message):
    with pytest.raises(ValueError, match=message):
        levels(pumps(), **{"parts": {"pump": PUMP}, **options})


def test_a_component_is_one_part_s():
    parts = {"pump": PUMP, "other": {**PUMP, "nodes": ["pump"]}}
    with pytest.raises(ValueError, match="is in parts 'pump' and 'other'"):
        levels(pumps(), parts)


def test_a_module_that_can_go_nowhere_its_part_does():
    """The part at the depot alone, its module at the base alone."""
    seal = {
        "price": 1.0,
        "share": 0.5,
        "base_repair_time": 1.0,
        "base_repair_cost": 1.0,
    }
    part = {
        "price": 9.0,
        "ship_time": 1.0,
        "depot_repair_time": 5.0,
        "depot_repair_cost": 1.0,
        "modules": {"seal": seal},
    }
    with pytest.raises(ValueError, match="at none of the part's levels"):
        levels(pumps(), {"pump": part})
    # A base that sends some on needs the depot's time for them.
    with pytest.raises(ValueError, match="give its 'depot_repair_time'"):
        levels(
            pumps(),
            {
                "pump": {
                    **part,
                    "base_repair_time": 1.0,
                    "base_repair_cost": 1.0,
                    "base_repair_fraction": 0.5,
                }
            },
        )


@pytest.mark.parametrize(
    "key, said",
    [("emergency_time", "emergency orders"), ("transfer_time", "sent from")],
)
def test_other_ways_to_have_a_part_are_refused_with_the_way_round(key, said):
    with pytest.raises(NotImplementedError, match=said) as raised:
        levels(pumps(), {"pump": {**PUMP, key: 1.0}})
    assert "spares_front" in str(raised.value)


def test_a_system_that_can_do_without_a_part_has_no_price_of_its_own():
    """What a part waited for then costs would depend on the others."""
    rbd = pair(downtime_cost_rate=200.0)
    with pytest.raises(NotImplementedError, match="'downtime_cost'"):
        levels(rbd, {"pump": {**PUMP, "nodes": ["p1", "p2"]}})
    route = rbd.analysis_routes()["repair_levels"]
    assert route.route == routes.REFUSED
    assert "'downtime_cost'" in route.reason
    route = pumps(downtime_cost_rate=1.0).analysis_routes()["repair_levels"]
    assert route.route == routes.NUMERICAL
