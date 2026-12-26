"""Whether each part is repaired at the base, at the depot or thrown away
(UC-144): fleets worked by hand, every choice of levels and every stock
tried, and the search for the equipment to buy against every choice and an
integer program. The published totals are in ``accuracy/spares_sites.py``."""

import itertools
import json
import math

import numpy as np
import pytest
import surpyval as surv
from scipy import optimize, sparse

from repyability import RepairableRBD, RepairLevels
from repyability.rbd import (
    _cheapest_stock,
    _echelons,
    _repair_levels,
    routes,
)
from repyability.tests.accuracy import load
from repyability.tests.accuracy.spares_sites import (
    cheapest_stock,
    handled,
    only_stock,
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
        stock = cheapest_stock(
            [12, 8], 1 / 2000, PUMP, {None: level}, 200.0 * YEARS
        )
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
    pytest.importorskip("mpmath")  # (accuracy.load() needs it)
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
@pytest.mark.parametrize("nearest", ["base", "depot"])
def test_what_a_part_with_modules_costs(nearest, method):
    """The costs are those of the stock held: the backorders the published
    equations give it, every one waited for priced, and no spare more or
    less costing less. The windings are best repaired at the ``nearest``
    level that can: the bases cannot, or the depot is dear."""
    rate, worth = 1 / 2000, 200.0 * YEARS
    winding = dict(MOTOR["modules"]["winding"])
    if nearest == "depot":
        del winding["base_repair_time"]
    else:
        winding["depot_repair_cost"] = 3000.0
    part = {**MOTOR, "modules": {"winding": winding}}
    found = levels(
        pumps(rate, downtime_cost_rate=200.0),
        {"pump": part},
        bases={"north": 5, "south": 3},
        method=method,
    )
    assert found.levels == {"pump": "base", ("pump", "winding"): nearest}
    names = {None: "pump", "winding": ("pump", "winding")}
    held = {
        name: [found.stock.depot_stock[key]]
        + [found.stock.base_stock[base][key] for base in ("north", "south")]
        for name, key in names.items()
    }
    inside = {**winding, "base_repair_fraction": float(nearest == "base")}

    def cost(stock):
        """What a stock costs to buy, ``{name: [depot, north, south]}``,
        and what the waiting it leaves does."""
        short = two_levels(
            [5, 3],
            rate,
            {**part, "modules": {"winding": inside}},
            {name: (kept[0], kept[1:]) for name, kept in stock.items()},
            method,
        )
        spend = 60_000.0 * sum(stock[None]) + 8000.0 * sum(stock["winding"])
        return spend, worth * sum(short)

    spend, waiting = cost(held)
    costs = found.part_costs
    assert costs["pump"]["waiting"] == pytest.approx(waiting, rel=1e-9)
    assert costs["pump"]["spares"] == 60_000.0 * sum(held[None])
    assert sum(kinds["spares"] for kinds in costs.values()) == spend
    assert found.stock.spend == spend
    for name, site, change in itertools.product(held, range(3), (-1, 1)):
        other = {key: list(kept) for key, kept in held.items()}
        other[name][site] += change
        if other[name][site] >= 0:
            assert sum(cost(other)) >= spend + waiting
    flow, needs = handled(
        [5, 3], rate, part, {None: "base", "winding": nearest}
    )
    assert found.total_cost == pytest.approx(
        YEARS * flow + 150_000.0 * len(needs) + spend + waiting, rel=1e-9
    )


@pytest.mark.parametrize("seed", range(20))
def test_the_search_of_a_stock_against_every_count(seed):
    """Costs drawn for every count of one to three things, whatever they
    are, and bounds of each box of counts that are no more than the least
    in it."""
    rng = np.random.default_rng(seed)
    for _ in range(20):
        most = [int(n) for n in rng.integers(0, 5, int(rng.integers(1, 4)))]
        prices = rng.uniform(0.0, 3.0, len(most))
        costs = rng.uniform(0.0, 10.0, [n + 1 for n in most])
        each = [price * np.arange(n + 1) for price, n in zip(prices, most)]
        spend = sum(np.meshgrid(*each, indexing="ij"))
        slack = float(rng.choice([0.0, 1.0, 5.0]))
        asked = []

        def beside(low, high):
            asked.append((low, high))
            box = tuple(slice(a, b + 1) for a, b in zip(low, high))
            short = 0.0 if low == high else rng.uniform(0.0, slack)
            alone, above = costs[box].min(), (costs + spend)[box].min()
            return alone - short, above - spend[low] - short

        found, counts = _cheapest_stock._least(prices, most, beside)
        assert found == pytest.approx((costs + spend).min(), rel=1e-12)
        assert (costs + spend)[counts] == pytest.approx(found, rel=1e-12)
        assert len(asked) == len(set(asked))


def search_of(unit, fleets, worth, method="vari-metric"):
    """The curves of a pump with modules, and the search of its stock."""
    fleets = np.array(fleets, float)
    (part,) = _echelons._parts(
        pumps(1e-3), fleets, {"pump": unit}, list(range(len(fleets)))
    )
    family = _echelons._curve(part, method)
    return family, _cheapest_stock._Search(family, worth)


def drawn_search(rng, method="vari-metric"):
    """The search for a drawn pump with one or two modules at one or two
    bases. A repair may take no time but the wait for a module, and a unit
    always waited for may cost next to nothing or so much that the far
    tails decide."""
    bases, inside = int(rng.integers(1, 3)), int(rng.integers(1, 3))
    unit = {
        "price": float(rng.uniform(5.0, 40.0)),
        "base_repair_fraction": float(rng.choice([0.0, 0.5, 1.0])),
        "base_repair_time": float(rng.choice([0.0, 20.0])),
        "depot_repair_time": float(rng.choice([0.0, 0.1, 80.0])),
        "ship_time": float(rng.choice([0.0, 60.0])),
        "demand_rate": 10 ** rng.uniform(-3.3, -2.0),
        "modules": {
            name: {
                "price": float(rng.uniform(3.0, 15.0)),
                "share": float(rng.uniform(0.3, 1.0)) / inside,
                "base_repair_fraction": float(rng.choice([0.0, 0.5])),
                "base_repair_time": 100.0,
                "depot_repair_time": float(rng.uniform(50.0, 900.0)),
                "ship_time": 100.0,
            }
            for name in range(inside)
        },
    }
    worth = 10 ** rng.uniform(1.0, 9.0)
    return search_of(unit, rng.integers(1, 9, bases), worth, method)


def drawn_box(most, rng):
    """The corners of a box of stocks, up to ``most`` of each thing: often
    from none, where one more changes the most."""
    low = tuple(int(rng.integers(0, n + 1) * rng.integers(0, 2)) for n in most)
    return low, tuple(
        int(rng.integers(a, min(a + 3, n) + 1)) for a, n in zip(low, most)
    )


def every_stock(low, high):
    """Every stock in a box, from its corners."""
    return itertools.product(*(range(a, b + 1) for a, b in zip(low, high)))


@pytest.mark.parametrize("method", ["vari-metric", "metric"])
@pytest.mark.parametrize("seed", range(12))
def test_no_stock_costs_less_than_a_box_it_is_in(seed, method):
    """What the bases' spares and waiting cost beside any stock in a box is
    no less than the box's bound."""
    rng = np.random.default_rng(seed)
    _, search = drawn_search(rng, method)
    for _ in range(5):
        box = drawn_box(search.most, rng)
        bound, _ = search.beside(*box)
        least = min(search.beside(each, each)[0] for each in every_stock(*box))
        assert bound <= least * (1.0 + 1e-12)


@pytest.mark.parametrize("seed", range(20))
def test_what_the_depot_owes_over_a_box_of_its_stocks(seed):
    """No stock in the box has fewer units owed, a variance less over that,
    or more of them, than the box is given (to 1e-17 of a unit, a pipeline
    going no further than chances of 1e-18); and the search goes on to
    where none is owed, and no further."""
    rng = np.random.default_rng(seed)
    _, search = drawn_search(rng)
    for _ in range(20):
        box = drawn_box(search.most, rng)
        given = search.owed(*box)
        for stock in every_stock(*box):
            owed = search.owed(stock, stock)
            assert given.least <= owed.least * (1.0 + 1e-12) + 1e-17
            assert owed.least <= given.most * (1.0 + 1e-12) + 1e-17
            over = owed.variance - owed.least + 1e-12 * owed.variance
            assert given.variance - given.least <= over + 1e-17
    enough = (search.most[0], *(0 for _ in search.most[1:]))
    assert search.owed(enough, enough).least == 0.0
    if search.most[0]:
        fewer = (search.most[0] - 1, *enough[1:])
        assert search.owed(fewer, fewer).least > 0.0


def check_a_base(family, search, base, there, here):
    """However many units a base holds, no stock of the modules in the box
    ``here``, with one of the depot's in the box ``there``, leaves it fewer
    owed than the two boxes are given (to 1e-17 of a unit); and two boxes
    of one stock are given its own."""
    shelf = _cheapest_stock._Shelf(search, base, *there, search.owed(*there))
    given = _echelons._backorders(shelf.pipeline(*here))[0]
    alone = there[0] == there[1] and here[0] == here[1]
    for units, *depot in every_stock(*there):
        for held in every_stock(*here):
            kit = family._kit(
                [
                    _echelons._Held(0.0, count, (each,) * len(search.own))
                    for count, each in zip(depot, held)
                ]
            )
            owed = kit.units.owed(units)[base]
            size = max(len(owed), len(given))
            more, less = (
                np.pad(each, (0, size - len(each))) for each in (owed, given)
            )
            assert np.all(less <= more * (1.0 + 1e-9) + 1e-17)
            if alone:
                assert less == pytest.approx(more, rel=1e-9, abs=1e-17)


@pytest.mark.parametrize("seed", range(20))
def test_what_a_base_owes_over_a_box_of_stocks(seed):
    rng = np.random.default_rng(seed)
    family, search = drawn_search(rng)
    base = int(rng.integers(len(search.own)))
    most = [table[base].shape[2] - 1 for table in search.waits]
    for _ in range(3):
        there, here = drawn_box(search.most, rng), drawn_box(most, rng)
        check_a_base(family, search, base, there, here)
    check_a_base(family, search, base, there[:1] * 2, here[:1] * 2)


@pytest.mark.parametrize("changes", ["units", "at the depot", "at the base"])
def test_a_base_that_waits_unevenly_over_a_box_of_stocks(changes):
    """The wait for one module varies far more than a Poisson number does,
    and with it how many units are owed, while the box goes from many of
    something else owed to few: units at the depot, or another module at
    either. How far that wait's variance goes towards a pipeline's is then
    less, the more is owed: over its mean at the least, the box would be
    given a tail millions of times too long."""
    module = {
        "price": 5.0,
        "share": 0.5,
        "base_repair_fraction": 0.0,
        "base_repair_time": 0.0,
        "ship_time": 0.0,
    }
    unit = {
        "price": 20.0,
        "base_repair_fraction": 0.5,
        "base_repair_time": 0.0,
        "depot_repair_time": 40.0,
        "ship_time": 0.0,
        "demand_rate": 0.0125,
        "modules": {
            "uneven": {**module, "depot_repair_time": 480, "ship_time": 480.0},
            "other": {**module, "depot_repair_time": 120.0},
        },
    }
    family, search = search_of(unit, [4], 100.0)
    units, uneven, other = search.most
    there, here = {
        "units": (((0, uneven, other), (3, uneven, other)), ((8, 0), (8, 0))),
        "at the depot": (
            ((units, uneven, 0), (units, uneven, 8)),
            ((8, 0), (8, 0)),
        ),
        "at the base": (
            ((units, uneven, 0), (units, uneven, 0)),
            ((8, 0), (8, 8)),
        ),
    }[changes]
    check_a_base(family, search, 0, there, here)


def test_the_spares_of_a_part_with_modules_are_the_cheapest():
    """Parts whose cheapest stock marginal analysis stops short of, against
    every stock tried (``stock_of_a_part_with_modules``)."""
    pytest.importorskip("mpmath")  # (accuracy.load() needs it)
    problem = load()["spares_sites.stock_of_a_part_with_modules"]
    for answer in problem.answers():
        assert answer.given() == pytest.approx(answer.right, rel=1e-9)


def test_a_module_is_held_in_place_of_a_part():
    """Where a spare module at the depot saves holding a part there, the
    two are changed together: 0.5% dearer otherwise."""
    systems, rate, worth = [11, 8], 0.00105, 95.0
    board = {
        "price": 6.0,
        "share": 0.87,
        "base_repair_time": 210.0,
        "depot_repair_time": 710.0,
        "ship_time": 35.0,
    }
    part = {
        "price": 6.4,
        "base_repair_fraction": 0.5,
        "base_repair_time": 16.0,
        "depot_repair_time": 150.0,
        "ship_time": 35.0,
        "modules": {"board": board},
    }

    def cost(parts, boards):
        stock = {None: (parts[0], parts[1:]), "board": (boards[0], boards[1:])}
        short = two_levels(systems, rate, part, stock)
        return 6.4 * sum(parts) + 6.0 * sum(boards) + worth * sum(short)

    here, there = cost([4, 4, 3], [5, 0, 0]), cost([3, 4, 3], [6, 0, 0])
    assert there < 0.996 * here
    found = only_stock(systems, rate, worth, part)
    assert found.alternatives["part", "board"]["base"] <= there * (1 + 1e-9)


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
