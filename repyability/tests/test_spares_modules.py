"""Parts repaired by changing a module in them (UC-141): the units and their
modules stocked at the bases and the depot, against the published equations
worked out term by term, closed forms, an exact chain, a published example
and every stock searched."""

import itertools
import math

import numpy as np
import pytest
import surpyval as surv

from repyability import RepairableRBD
from repyability.rbd import _echelons
from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.spares_sites import two_levels

E = surv.Exponential.from_params
BASES = {"north": 12, "south": 8}
CARTRIDGE = {
    "price": 2000.0,
    "share": 0.6,
    "base_repair_fraction": 0.0,
    "depot_repair_time": 500.0,
    "ship_time": 72.0,
}
MOTOR = {
    "price": 4500.0,
    "share": 0.3,
    "base_repair_fraction": 0.0,
    "depot_repair_time": 700.0,
    "ship_time": 72.0,
}
PUMP = {
    "price": 12_000.0,
    "base_repair_fraction": 0.3,
    "base_repair_time": 12.0,
    "depot_repair_time": 120.0,
    "ship_time": 72.0,
    "modules": {"cartridge": CARTRIDGE, "motor": MOTOR},
}


def pumps(rate=1 / 2000):
    unit = {"reliability": E([rate]), "repairability": "instant"}
    return RepairableRBD([("s", "pump"), ("pump", "t")], {"pump": unit})


def valued(unit, stock, bases=BASES, rate=1 / 2000, method="vari-metric"):
    """What the package gives for a stock held, written as for
    ``two_levels``."""

    def key(name):
        return "pump" if name is None else ("pump", name)

    return pumps(rate).spares_allocation(
        bases,
        {"pump": unit},
        depot_stock={key(name): held for name, (held, _) in stock.items()},
        base_stock={
            base: {key(name): each[j] for name, (_, each) in stock.items()}
            for j, base in enumerate(bases)
        },
        method=method,
    )


HELD = {None: (1, (2, 1)), "cartridge": (3, (0, 0)), "motor": (2, (0, 0))}


def test_the_hand_worked_fleet():
    # UC-141, worked out before it was built.
    found = valued(PUMP, HELD)
    assert found.spend == 63_000.0
    assert found.base_backorders["north"]["pump"] == pytest.approx(
        0.224665, abs=5e-7
    )
    assert found.base_backorders["south"]["pump"] == pytest.approx(
        0.289692, abs=5e-7
    )
    assert found.availability == pytest.approx(0.974282, abs=5e-7)
    # Sixty thousand of pumps alone, every repair waiting for its module.
    bare = {None: (2, (2, 1)), "cartridge": (0, (0, 0)), "motor": (0, (0, 0))}
    alone = valued(PUMP, bare)
    assert alone.spend == 60_000.0
    assert alone.availability == pytest.approx(0.88801, abs=5e-6)
    assert valued(PUMP, HELD, method="metric").availability == pytest.approx(
        0.978799, abs=5e-7
    )


def drawn_family(rng, bases):
    """A unit of one to three modules, some of its times and fractions
    differing by base."""

    def each(low, high):
        if rng.random() < 0.5:
            return float(rng.uniform(low, high))
        return [float(x) for x in rng.uniform(low, high, bases)]

    count = int(rng.integers(1, 4))
    shares = rng.dirichlet(np.ones(count + 1))[:count]
    modules = {
        f"m{i}": {
            "price": 1.0,
            "share": float(share),
            "base_repair_fraction": each(0.0, 1.0),
            "base_repair_time": each(10.0, 300.0),
            "depot_repair_time": float(rng.uniform(50.0, 900.0)),
            "ship_time": each(10.0, 200.0),
        }
        for i, share in enumerate(shares)
    }
    return {
        "price": 10.0,
        "base_repair_fraction": [
            float(x) for x in rng.choice([0.0, 0.3, 0.8, 1.0], bases)
        ],
        "base_repair_time": each(1.0, 50.0),
        "depot_repair_time": float(rng.uniform(5.0, 200.0)),
        "ship_time": each(10.0, 200.0),
        "modules": modules,
    }


def spelled(spec, bases):
    """A spec with its lists by base written as the package takes them."""
    out = {}
    for key, value in spec.items():
        if key == "modules":
            out[key] = {k: spelled(v, bases) for k, v in value.items()}
        else:
            out[key] = (
                dict(zip(bases, value)) if isinstance(value, list) else value
            )
    return out


@pytest.mark.parametrize("method", _echelons.METHODS)
@pytest.mark.parametrize("seed", range(12))
def test_a_stock_s_values_are_the_published_equations(seed, method):
    rng = np.random.default_rng([141, seed])
    bases = dict(zip("abc"[: rng.integers(1, 4)], rng.integers(1, 20, 3)))
    bases = {base: int(count) for base, count in bases.items()}
    unit = drawn_family(rng, len(bases))
    rate = 10 ** rng.uniform(-4.5, -3)
    stock = {
        None: (
            int(rng.integers(0, 3)),
            tuple(map(int, rng.integers(0, 3, len(bases)))),
        )
    }
    for name in unit["modules"]:
        stock[name] = (
            int(rng.integers(0, 4)),
            tuple(map(int, rng.integers(0, 3, len(bases)))),
        )
    if all(r == 1.0 for r in unit["base_repair_fraction"]):
        stock[None] = (0, stock[None][1])
    right = two_levels(list(bases.values()), rate, unit, stock, method)
    found = valued(spelled(unit, bases), stock, bases, rate, method)
    got = [found.base_backorders[base]["pump"] for base in bases]
    assert got == pytest.approx(right, rel=1e-9, abs=1e-15)
    assert found.backorders == pytest.approx(sum(right), rel=1e-9, abs=1e-15)
    assert found.spend == sum(
        (10.0 if name is None else 1.0) * (held + sum(each))
        for name, (held, each) in stock.items()
    )


# -- where it is exact, and how far off it is elsewhere ----------------------


def test_exact_with_no_unit_held():
    # With no pump held, those missing at a base are all it has in repair
    # or on order: by Little's law the failures' rate times the mean time
    # each takes, the waits for modules in it. With the modules held at
    # the depot alone, an order for one waits what the depot owes, which
    # is Poisson's (Palm's theorem) whatever the repair times' law.
    stock = {
        None: (0, (0, 0)),
        "cartridge": (3, (0, 0)),
        "motor": (1, (0, 0)),
    }
    demand, sent = np.array([12, 8]) / 2000, 0.7 * 20 / 2000
    right = demand * (0.3 * 12.0 + 0.7 * 72.0) + demand / demand.sum() * (
        sent * 120.0
    )
    for name, spec in PUMP["modules"].items():
        rate = spec["share"] * demand.sum()
        load, held = rate * spec["depot_repair_time"], stock[name][0]
        short = (
            load
            - held
            + sum(
                (held - k) * math.exp(-load) * load**k / math.factorial(k)
                for k in range(held)
            )
        )
        # A base's own changes wait for the module's order; the depot's
        # for what it owes.
        right = right + 0.3 * spec["share"] * demand * 72.0
        right = right + short * demand / demand.sum()
    for method in _echelons.METHODS:
        found = valued(PUMP, stock, method=method)
        got = [found.base_backorders[base]["pump"] for base in BASES]
        assert got == pytest.approx(list(right), rel=1e-12)


def one_base(modules_held, most=(16, 14)):
    """The long run of one base that repairs all its units, 0.8 of them by
    changing a module: the chance of each number of units missing from
    its shelf's stock, from the chain of (modules in repair, units being
    put together). Exponential times: 0.4 of a unit's change, 1.5 of a
    module's repair on average in a unit's time between failures."""
    change, repair, share = 0.4, 1.5 / 0.8, 0.8

    def moves(state):
        modules, units = state
        waiting = modules > modules_held
        if units + 1 < most[1]:
            yield 1 - share, (modules, units + 1), {}
        if modules + 1 < most[0] and units + 1 < most[1]:
            begun = modules < modules_held
            yield share, (modules + 1, units + begun), {}
        if modules and units + waiting < most[1]:
            yield modules / repair, (modules - 1, units + waiting), {}
        if units:
            yield units / change, (modules, units - 1), {}

    chain = Chain({(0, 0): 1.0}, moves)
    found = chain.long_run()
    law = np.zeros(sum(most))
    for modules, units in chain.states:
        law[units + max(modules - modules_held, 0)] += found[modules, units]
    return law


def test_vari_metric_is_near_the_exact_chain_and_nearer_than_metric():
    unit = {
        "price": 1.0,
        "base_repair_time": 0.4,
        "modules": {
            "m": {"price": 1.0, "share": 0.8, "base_repair_time": 1.5 / 0.8}
        },
    }
    off = {method: [] for method in _echelons.METHODS}
    for modules_held, units in itertools.product(range(4), repeat=2):
        law = one_base(modules_held)
        right = sum((k - units) * p for k, p in enumerate(law) if k > units)
        stock = {None: (0, (units,)), "m": (0, (modules_held,))}
        for method, each in off.items():
            found = valued(unit, stock, {"base": 1}, 1.0, method)
            each.append(found.backorders - right)
            if modules_held == 0 or units == 0:
                # A Poisson pipeline, or its mean alone: exact.
                assert each[-1] == pytest.approx(0.0, abs=1e-7)
        if modules_held and units:
            # METRIC takes no account of the units that wait together.
            assert off["metric"][-1] < -abs(off["vari-metric"][-1])
    # What the guide says of them, of 0.5 units missing at most here.
    assert max(map(abs, off["vari-metric"])) == pytest.approx(0.0103, abs=5e-5)
    assert max(map(abs, off["metric"])) == pytest.approx(0.0520, abs=5e-5)


def test_the_pipeline_statement_on_a_published_example():
    """Rustenburg, van Houtum and Zijm, "Exact and approximate analysis of
    multi-echelon, multi-indenture spare parts systems with commonality"
    (2003), Example 1: a fire extinguishing system at each of five bases
    of the Royal Netherlands Navy, two pump units in it, parts at three
    levels, the depot replacing what it cannot repair. Their exact
    recursion gives an availability of 89.71%; the pipelines' statement
    (``_delayed``), taken down their tree, is within 0.05% of it. (Three
    levels, and a pump in both units, are not what a part's spec takes.)
    """
    # Demand a year at each base; chance of repair at a base and at the
    # depot; years of repair at each, of an order, and to buy a new one.
    table = {
        1: (20.4, 0.8, 0.95, 0.01, 0.1, 0.2, 0.75),
        2: (13.6, 0.8, 0.95, 0.01, 0.1, 0.2, 0.75),
        3: (0.0, 0.2, 0.7, 0.03, 0.2, 0.2, 0.5),
        4: (0.0, 0.2, 0.75, 0.03, 0.2, 0.2, 0.5),
        5: (0.0, 0.2, 0.75, 0.03, 0.2, 0.2, 0.5),
        **{i: (0.0, 0.2, 0.0, 0.1, 0.0, 0.2, 0.3) for i in range(6, 13)},
    }
    inside = {
        1: {3: 0.55, 4: 0.45},
        2: {3: 0.38, 5: 0.62},
        3: {6: 0.32, 7: 0.47, 8: 0.21},
        4: {9: 0.29, 10: 0.71},
        5: {11: 0.37, 12: 0.63},
    }
    at_depot = (3, 3, 23, 12, 13, 9, 11, 6, 7, 12, 6, 9)
    at_base = (3, 2, 5, 2, 3, 1, 1, 1, 1, 1, 1, 1)
    price = (11000, 10000, 1980, 5080, 3300, 330, 450, 440, 150, 480, 450, 440)
    assert (
        sum(p * (d + 5 * b) for p, d, b in zip(price, at_depot, at_base))
        == 664_930
    )  # the investment they print
    base, total = {}, {}
    for i, (own, here, there, *_) in table.items():
        used = [(j, q[i]) for j, q in inside.items() if i in q]
        base[i] = own + sum(base[j] * table[j][1] * q for j, q in used)
        total[i] = 5 * base[i] * (1 - here) + sum(
            total[j] * table[j][2] * q for j, q in used
        )

    def backorders(own, sources, stock):
        more = _echelons._pipeline(
            *_echelons._delayed(own, sources, "vari-metric")
        )
        short = tuple(
            _echelons._at(v, stock) for v in _echelons._backorders(more)
        )
        return short, _echelons._at(more, stock)

    depot, bases, empty = {}, {}, {}
    for i in reversed(table):
        _, here, there, fast, slow, ship, buy = table[i]
        parts = inside.get(i, {})
        depot[i], _ = backorders(
            total[i] * (there * slow + (1 - there) * buy),
            [
                (total[i] * there * q / total[j], *depot[j])
                for j, q in parts.items()
            ],
            at_depot[i - 1],
        )
        bases[i], empty[i] = backorders(
            base[i] * (here * fast + (1 - here) * ship),
            [(base[i] * (1 - here) / total[i], *depot[i])]
            + [
                (base[i] * here * q / base[j], *bases[j])
                for j, q in parts.items()
            ],
            at_base[i - 1],
        )
    up = (1 - empty[1]) * (1 - empty[2])
    assert up == pytest.approx(0.8971, abs=5e-4)


# -- the special cases it must fall back to ----------------------------------


def test_modules_always_in_hand_are_no_modules():
    plain = {key: value for key, value in PUMP.items() if key != "modules"}
    never = {**CARTRIDGE, "share": 0.0}
    instant = {"price": 1.0, "share": 0.7}  # each base's own, in no time
    instant = {**instant, "base_repair_time": 0.0, "depot_repair_time": 0.0}
    right = pumps().spares_front(BASES, {"pump": plain}, budget=80_000.0)
    for module in (never, instant):
        found = pumps().spares_front(
            BASES,
            {"pump": {**plain, "modules": {"m": module}}},
            budget=80_000.0,
        )
        assert len(found) == len(right) > 5
        for ours, theirs in zip(found, right):
            assert ours.spend == theirs.spend
            assert ours.backorders == pytest.approx(
                theirs.backorders, rel=1e-12
            )
            assert ours.depot_stock[("pump", "m")] == 0
            assert ours.depot_stock["pump"] == theirs.depot_stock["pump"]


def test_a_unit_that_waits_for_every_module_repaired_is_a_plain_part():
    # No module held: each repair waits a module's own repair, which can
    # as well be written into the unit's repair times.
    module = {"price": 1.0, "share": 0.5, "base_repair_time": 40.0}
    unit = {"price": 1.0, "base_repair_time": 10.0}
    stock = {None: (0, (2, 1)), "m": (0, (0, 0))}
    found = valued({**unit, "modules": {"m": module}}, stock)
    whole = pumps().spares_allocation(
        BASES,
        {"pump": {**unit, "base_repair_time": 10.0 + 0.5 * 40.0}},
        base_stock={"north": {"pump": 2}, "south": {"pump": 1}},
    )
    for base in BASES:
        assert found.base_backorders[base]["pump"] == pytest.approx(
            whole.base_backorders[base]["pump"], rel=1e-12
        )


# -- the front ---------------------------------------------------------------


def least_of_all(systems, rate, unit, most, method):
    """The fewest backorders of every stock up to ``most`` of the units
    and of each module (at the depot, at a base): ``(spend, least at that
    spend or less)``, in the order of spend."""
    names = [None, *unit["modules"]]
    shelves = [
        [
            (depot, each)
            for depot in range(most[name][0] + 1)
            for each in itertools.product(
                range(most[name][1] + 1), repeat=len(systems)
            )
        ]
        for name in names
    ]
    prices = [unit["price"]] + [m["price"] for m in unit["modules"].values()]
    rows = []
    for held in itertools.product(*shelves):
        spend = sum(p * (d + sum(b)) for p, (d, b) in zip(prices, held))
        stock = dict(zip(names, held))
        rows.append(
            (spend, sum(two_levels(systems, rate, unit, stock, method)))
        )
    rows.sort()
    return rows


@pytest.mark.parametrize("method", _echelons.METHODS)
@pytest.mark.parametrize(
    "systems, rate, fraction, prices",
    [
        # One module, and two; cheap modules, and modules nearly as dear as
        # the unit; units repaired at the depot, at the bases and at both.
        ((15, 4), 1.5e-4, 1.0, (435.0,)),
        ((14, 6), 1.4e-4, 1.0, (718.0, 745.0)),
        ((12, 10), 1.0e-4, 1.0, (51.0, 547.0)),
        ((9, 4), 4.0e-4, 0.3, (300.0, 90.0)),
        ((5, 5), 3.0e-4, 0.0, (277.0, 497.0)),
    ],
)
def test_each_point_is_the_best_of_every_stock_at_its_spend(
    systems, rate, fraction, prices, method
):
    modules = {
        "a": {
            "share": 0.6,
            "base_repair_fraction": 0.0,
            "base_repair_time": 100.0,
            "depot_repair_time": 600.0,
            "ship_time": 150.0,
        },
        "b": {
            "share": 0.1,
            "base_repair_fraction": 0.5,
            "base_repair_time": 240.0,
            "depot_repair_time": 680.0,
            "ship_time": 146.0,
        },
    }
    unit = {
        "price": 1000.0,
        "base_repair_fraction": fraction,
        "base_repair_time": 68.0,
        "depot_repair_time": 120.0,
        "ship_time": 88.0,
        "modules": {
            name: {**modules[name], "price": price}
            for name, price in zip(modules, prices)
        },
    }
    most = {None: (2, 2), "a": (3, 1), "b": (2, 1)}
    every = least_of_all(systems, rate, unit, most, method)
    front = pumps(rate).spares_front(
        dict(enumerate(systems)), {"pump": unit}, budget=3500.0, method=method
    )
    assert len(front) >= 5
    for point in front:
        least = min(e for spend, e in every if spend <= point.spend + 1e-6)
        assert point.backorders <= least * (1 + 1e-9)
    # And its stock, valued, is its value.
    last = front[-1]
    again = pumps(rate).spares_allocation(
        dict(enumerate(systems)),
        {"pump": unit},
        depot_stock=last.depot_stock,
        base_stock=last.base_stock,
        method=method,
    )
    assert {**again, "objective": ""} == {**last, "objective": ""}


def test_the_front_goes_down_and_its_steps_get_dearer():
    front = pumps().spares_front(
        BASES, {"pump": PUMP}, target_availability=0.999
    )
    spend = [point.spend for point in front]
    short = [point.backorders for point in front]
    gains = -np.diff(short) / np.diff(spend)
    assert np.all(np.diff(spend) > 0) and np.all(gains > 0)
    assert np.all(np.diff(gains) <= 1e-9 * gains[:-1])
    assert front[-1].availability >= 0.999 > front[-2].availability
    for point in front:
        stocks = [point.depot_stock, *point.base_stock.values()]
        prices = {
            "pump": 12_000.0,
            ("pump", "cartridge"): 2000.0,
            ("pump", "motor"): 4500.0,
        }
        assert point.spend == sum(
            prices[name] * count
            for held in stocks
            for name, count in held.items()
        )
        # A pump that waits for a module is no hole in a system.
        assert point.backorders == pytest.approx(
            sum(each["pump"] for each in point.base_backorders.values())
        )


def test_beside_another_part_the_dearer_steps_wait():
    # Each step is the best of the two parts': the backorders removed per
    # dollar go down along the front, whichever part's step it is.
    unit = {"reliability": E([1 / 2000]), "repairability": "instant"}
    rbd = RepairableRBD(
        [("s", "pump"), ("pump", "valve"), ("valve", "t")],
        {"pump": unit, "valve": unit},
    )
    parts = {
        "pump": PUMP,
        "valve": {"price": 3000.0, "base_repair_time": 200.0},
    }
    front = rbd.spares_front(BASES, parts, budget=70_000.0)
    spend = [point.spend for point in front]
    short = [point.backorders for point in front]
    gains = -np.diff(short) / np.diff(spend)
    assert np.all(np.diff(gains) <= 1e-9 * gains[:-1])
    held = [point.base_stock["north"]["valve"] for point in front]
    valves = [i for i, n in enumerate(np.diff(held)) if n]
    assert valves and 0 < valves[0] < valves[-1] < len(front) - 2


def test_one_part_s_fronts_by_backorders_and_by_availability_agree():
    # A part every system has one of: the availability lost is its
    # backorders over the systems.
    parts = {"pump": PUMP}
    ours, theirs = (
        pumps().spares_front(
            BASES, parts, budget=60_000.0, objective=objective
        )
        for objective in ("backorders", "availability")
    )
    assert len(ours) > 8
    assert [p.depot_stock for p in ours] == [p.depot_stock for p in theirs]
    assert [p.base_stock for p in ours] == [p.base_stock for p in theirs]
    for point in ours:
        assert point.availability == pytest.approx(
            1 - point.backorders / 20, rel=1e-12
        )


def test_a_pair_of_units_beside_other_parts():
    # Two pumps, either enough, and a valve: the front by availability
    # raises it at every step, and its values are the diagram's.
    unit = {"reliability": E([1 / 2000]), "repairability": "instant"}
    rbd = RepairableRBD(
        [("s", "p1"), ("s", "p2"), ("p1", "v"), ("p2", "v"), ("v", "t")],
        {"p1": unit, "p2": unit, "v": unit},
    )
    parts = {
        "pump": {**PUMP, "nodes": ["p1", "p2"]},
        "v": {"price": 3000.0, "base_repair_time": 60.0},
    }
    front = rbd.spares_front(BASES, parts, budget=50_000.0)
    assert front[-1].objective == "availability"
    up = [point.availability for point in front]
    assert len(front) > 8 and np.all(np.diff(up) > 0)
    # Both pumps missing with chance E[B (B - 1)] / (P (P - 1)), of the
    # B backorders in P places (test_spares_echelons has it by simulation).
    point = front[-1]
    stock = {
        name: (
            point.depot_stock[key],
            tuple(point.base_stock[base][key] for base in BASES),
        )
        for name, key in [(None, "pump")]
        + [(m, ("pump", m)) for m in PUMP["modules"]]
    }
    doubled = {base: 2 * count for base, count in BASES.items()}
    alone = valued(PUMP, stock, doubled)
    for base, count in BASES.items():
        assert point.base_backorders[base]["pump"] == pytest.approx(
            alone.base_backorders[base]["pump"], rel=1e-12
        )
        places = 2 * count
        short = point.base_backorders[base]["pump"]
        spread = _spread(PUMP, stock, base)
        both = (spread + short**2 - short) / (places * (places - 1))
        valve = 1 - point.base_backorders[base]["v"] / count
        assert point.base_availability[base] == pytest.approx(
            (1 - both) * valve, rel=1e-6
        )


def _spread(unit, stock, base):
    """The variance of a base's backorders of the unit of ``pair``."""
    part = _echelons._parts(
        pumps(), np.array([24.0, 16.0]), {"pump": unit}, list(BASES)
    )[0]
    family = _echelons._curve(part, "vari-metric")
    family.hold(
        {
            "pump" if name is None else ("pump", name): _echelons._Held(
                0.0, *held
            )
            for name, held in stock.items()
        }
    )
    units, j = family.stocked()[0], list(BASES).index(base)
    more = units.more(stock[None][0])[j]
    return _echelons._at(_echelons._backorders(more)[1], stock[None][1][j])


# -- what it takes -----------------------------------------------------------


@pytest.mark.parametrize(
    "change, message",
    [
        ({"modules": []}, "must be a dict of each module's spec"),
        ({"modules": {}}, "must be a dict of each module's spec"),
        ({"modules": {"m": 3}}, "module 'm': its spec must be a dict"),
        (
            {"modules": {"m": {**MOTOR, "quantity": 2}}},
            r"module 'm': its spec has unknown keys \['quantity'\]",
        ),
        (
            {"modules": {"m": {"price": 1.0, "base_repair_time": 1.0}}},
            "module 'm': give its 'share'",
        ),
        ({"modules": {"m": {**MOTOR, "share": 1.2}}}, "share must be a"),
        (
            {"modules": {"m": {**MOTOR, "share": 0.7}, "n": CARTRIDGE}},
            "come to 1.3, more than 1",
        ),
        (
            {"modules": {"m": {**MOTOR, "price": 0.0}}},
            "module 'm': price must be above 0",
        ),
        (
            {"modules": {"m": {**MOTOR, "ship_time": None}}},
            "module 'm': give its 'ship_time'",
        ),
        (
            # The bases repair the modules, but the depot's shop fails some.
            {
                "modules": {
                    "m": {"price": 1, "share": 0.5, "base_repair_time": 1}
                }
            },
            "module 'm': give its 'depot_repair_time'",
        ),
    ],
)
def test_a_module_s_spec_is_checked(change, message):
    with pytest.raises(ValueError, match=message):
        pumps().spares_front(BASES, {"pump": {**PUMP, **change}}, budget=1.0)


def test_emergency_orders_with_modules_are_refused_with_the_way_round():
    with pytest.raises(NotImplementedError, match="without its 'modules'"):
        pumps().spares_front(
            BASES,
            {"pump": {**PUMP, "emergency_time": 10.0}},
            budget=1.0,
        )


def test_a_module_the_depot_never_sees_is_not_held_there():
    unit = {
        "price": 1.0,
        "base_repair_time": 5.0,
        "modules": {
            "m": {"price": 1.0, "share": 0.5, "base_repair_time": 9.0}
        },
    }
    with pytest.raises(ValueError, match="the depot sends them none"):
        valued(unit, {None: (0, (0, 0)), "m": (1, (0, 0))})


def test_the_unit_of_time_does_not_matter():
    slow = pumps().spares_front(BASES, {"pump": PUMP}, budget=40_000.0)
    for scale in (1e-6, 1e6):

        def times(spec):
            return {
                key: (
                    value * scale
                    if key.endswith("_time")
                    else (
                        {name: times(each) for name, each in value.items()}
                        if key == "modules"
                        else value
                    )
                )
                for key, value in spec.items()
            }

        fast = pumps(1 / 2000 / scale).spares_front(
            BASES, {"pump": times(PUMP)}, budget=40_000.0
        )
        assert [p.depot_stock for p in fast] == [p.depot_stock for p in slow]
        assert [p.base_stock for p in fast] == [p.base_stock for p in slow]
        assert [p.backorders for p in fast] == pytest.approx(
            [p.backorders for p in slow], rel=1e-9
        )
