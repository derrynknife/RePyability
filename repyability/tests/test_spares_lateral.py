"""Spares sent from base to base (UC-143): a pool of bases as one shelf and
each base's own share of it, against a published method's tables, chains of
every state, the pool played demand by demand and every stock searched."""

import collections
import heapq
import itertools
import json
import math

import numpy as np
import pytest
import surpyval as surv

from repyability import RepairableRBD
from repyability.rbd import _echelons, _supply
from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.spares_sites import (
    holes,
    in_pipeline,
    made_up,
    one_part,
    owed,
    own_back,
    pipelines,
    pooled,
    queue_followed,
    split,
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
#: UC-74's stock for 95%: each part's at the depot and at each base.
HELD = {"pump": (4, (2, 1)), "valve": (2, (1, 1)), "controller": (4, (1, 1))}


def swapped(mttf):
    return {"reliability": E([1 / mttf]), "repairability": "instant"}


def series(lives):
    names = list(lives)
    return RepairableRBD(
        list(zip(["s"] + names, names + ["t"])),
        {name: swapped(mttf) for name, mttf in lives.items()},
    )


def fleet():
    return series({"pump": 2000.0, "valve": 5000.0, "c1": 8e3, "c2": 8e3})


def sent(parts, time=8.0, cost=300.0):
    """The parts with a transfer time and cost."""
    more = {"transfer_time": time, "transfer_cost": cost}
    return {name: {**spec, **more} for name, spec in parts.items()}


def stocks(held, bases=BASES):
    return {
        "depot_stock": {part: depot for part, (depot, _) in held.items()},
        "base_stock": {
            base: {part: each[j] for part, (_, each) in held.items()}
            for j, base in enumerate(bases)
        },
    }


# -- one shelf ---------------------------------------------------------------


def a_pool_followed(demand, stock, time=1.0, most=40):
    """Every state of a pool whose parts are back after an exponential time
    of one mean: how many each shelf is owed, and how many systems wait.
    A base with none asks the others in turn, from the one after it."""
    count, total = len(demand), sum(stock)

    def moves(state):
        out, waiting = state
        for j, rate in enumerate(demand):
            for i in range(count):
                k = (j + i) % count
                if out[k] < stock[k]:
                    after = out[:k] + (out[k] + 1,) + out[k + 1 :]
                    yield rate, (after, 0), {("met", j, i > 0): 1.0}
                    break
            else:
                if waiting < most:
                    yield rate, (out, waiting + 1), {("wait", j): 1.0}
        if waiting:
            yield (total + waiting) / time, (out, waiting - 1), {}
        else:
            for k, there in enumerate(out):
                if there:
                    after = out[:k] + (there - 1,) + out[k + 1 :]
                    yield there / time, (after, 0), {}

    start = ((0,) * count, 0)
    chain = Chain({start: 1.0}, moves, lambda s: {"waiting": float(s[1])})
    return chain.long_run()


@pytest.mark.parametrize(
    "demand, stock",
    [
        ((1.0, 1.0), (2, 2)),
        ((2.0, 0.4), (1, 3)),
        ((0.3, 3.0), (1, 2)),
        ((1.5, 0.5, 0.8), (1, 2, 0)),
        ((0.6, 0.6, 0.6), (1, 1, 1)),
    ],
)
def test_a_pool_is_one_shelf_and_each_base_s_share_is_close(demand, stock):
    right = a_pool_followed(demand, stock)
    found = pooled(
        [1000 * m for m in demand],
        {
            "demand_rate": 1e-3,
            "base_repair_time": 1.0,
            "transfer_time": 1e-9,
        },
        stock,
    )
    # How often the pool has none and how many wait: exact.
    names = range(len(demand))
    for j in names:
        share = right[("wait", j)] / demand[j]
        assert found.met_from[j]["part"]["wait"] == pytest.approx(
            share, rel=1e-9
        )
    assert found.backorders == pytest.approx(right["waiting"], rel=1e-6)
    # From whose shelf the others are met is Axsäter's approximation.
    for j in names:
        share = right.get(("met", j, True), 0.0) / demand[j]
        assert found.met_from[j]["part"]["pool"] == pytest.approx(
            share, abs=0.01
        )


#: The thesis's Table 6.1 (Kranenburg 2006, page 138): a base's demands a
#: year, its stock, and by the approximate evaluation the share of them
#: each other base sends for (the first asked first) and that none can.
SENT = [
    (2, 0.5, 1, 0.980, [0.019], 0.001),
    (2, 1.0, 1, 0.960, [0.037], 0.003),
    (2, 5.0, 1, 0.811, [0.135], 0.054),
    (2, 10.0, 1, 0.660, [0.189], 0.151),
    (2, 50.0, 1, 0.231, [0.154], 0.615),
    (2, 5.0, 2, 0.983, [0.016], 0.001),
    (2, 10.0, 2, 0.941, [0.051], 0.008),
    (2, 50.0, 2, 0.492, [0.197], 0.311),
    (4, 0.5, 1, 0.980, [0.020, 0.000, 0.000], 0.000),
    (4, 1.0, 1, 0.960, [0.038, 0.002, 0.000], 0.000),
    (4, 5.0, 1, 0.802, [0.154, 0.031, 0.006], 0.008),
    (4, 10.0, 1, 0.623, [0.211, 0.080, 0.030], 0.056),
    (4, 50.0, 1, 0.149, [0.107, 0.091, 0.078], 0.575),
    (4, 5.0, 2, 0.983, [0.017, 0.000, 0.000], 0.000),
    (4, 10.0, 2, 0.940, [0.056, 0.003, 0.000], 0.000),
    (4, 50.0, 2, 0.391, [0.189, 0.115, 0.070], 0.236),
]


@pytest.mark.parametrize("count, demand, stock, own, others, none", SENT)
def test_the_published_shares(count, demand, stock, own, others, none):
    loads, held = [0.04 * demand] * count, [stock] * count
    empty = _supply.lost(count * stock, sum(loads))
    assert empty == pytest.approx(none, abs=5.1e-4)
    away = (1 - empty) * _supply.lent(loads, held)
    # The others' shares are printed one by one, to three places each.
    assert away == pytest.approx([sum(others)] * count, abs=5e-4 * count)
    assert 1 - empty - away == pytest.approx([own] * count, abs=5.1e-4)


#: Table 6.3 (page 140), the pools asked in a cycle: each base's demands and
#: stock, and the approximate share met from its own shelf.
CYCLED = [
    ((1, 5), (1, 1), (0.934, 0.832)),
    ((1, 5), (1, 2), (0.959, 0.983)),
    ((5, 10), (1, 1), (0.765, 0.695)),
    ((5, 10), (1, 2), (0.819, 0.938)),
    ((1, 5, 5, 10), (1, 1, 1, 1), (0.852, 0.816, 0.807, 0.692)),
    ((1, 5, 5, 10), (1, 1, 1, 2), (0.936, 0.830, 0.810, 0.936)),
    ((1, 5, 5, 10), (1, 1, 2, 2), (0.941, 0.831, 0.978, 0.945)),
    ((1, 5, 5, 10), (1, 2, 2, 2), (0.942, 0.983, 0.983, 0.945)),
    ((5, 5, 5, 5), (1, 1, 1, 2), (0.829, 0.810, 0.804, 0.976)),
    ((5, 5, 5, 5), (1, 2, 2, 2), (0.831, 0.978, 0.983, 0.983)),
]


@pytest.mark.parametrize("demand, stock, own", CYCLED)
def test_the_published_shares_of_bases_unlike(demand, stock, own):
    loads = [0.04 * m for m in demand]
    there = 1 - _supply.lost(sum(stock), sum(loads))
    shelf = there * (1 - _supply.lent(loads, stock))
    assert shelf == pytest.approx(own, abs=5.1e-4)


@pytest.mark.parametrize("seed", range(12))
def test_a_pool_s_split_is_plain_substitution_s(seed):
    # In pools far from a base's usual: next to no stock for the demand,
    # and one busy base among quiet ones.
    rng = np.random.default_rng(seed)
    count = int(rng.integers(2, 7))
    loads = 10 ** rng.uniform(-3, 1.2, count)
    held = [int(s) for s in rng.integers(0, 8, count)]
    found = _supply.lent(loads, held)
    assert found == pytest.approx(split(list(loads), held), abs=1e-9)
    assert np.all((0 <= found) & (found <= 1))


def test_a_shelf_is_empty_whenever_its_pool_is():
    # A quiet base with a deep shelf beside one that is always short: its
    # own shelf's loss formula would say it is hardly ever empty.
    loads, held = [0.01, 60.0], [6, 1]
    none = _supply.lost(7, 60.01)
    assert _supply.lost(6, 0.01) < none
    assert np.all(_supply.lent(loads, held) >= 0.0)


def test_nothing_is_lent_where_there_is_nothing_to_lend():
    assert _supply.lent([1.0, 2.0], [0, 0]) == pytest.approx([0.0, 0.0])
    assert _supply.lent([0.0, 0.0], [1, 2]) == pytest.approx([0.0, 0.0])
    # All on one shelf: every other base is sent what the shelf has.
    assert _supply.lent([1.0, 2.0, 0.5], [0, 3, 0]) == pytest.approx([1, 0, 1])


# -- the next to come back ---------------------------------------------------


@pytest.mark.parametrize("stock", [0, 1, 2, 5, 11])
@pytest.mark.parametrize("load", [1e-3, 0.02, 0.7, 4.0, 13.0])
def test_whose_part_comes_back_by_first_steps(stock, load):
    # Bases of one mean time: each waits, and is sent the others' parts, by
    # its share of the demand.
    share = np.array([0.5, 0.2, 0.3])
    waits, late = _supply.queued(stock, tuple(load * share), tuple(7 * share))
    again = own_back(stock, load) / math.fsum(in_pipeline(load, load)[stock:])
    assert waits == pytest.approx(share, rel=1e-12)
    assert late == pytest.approx((1 - again) * (1 - share), rel=1e-9)


@pytest.mark.parametrize(
    "demand, times, stock, most",
    [
        ((0.2, 0.3), (0.3, 1.0), 0, 6),
        ((0.1, 0.15), (0.3, 2.0), 1, 5),
        ((0.5, 0.05), (0.2, 4.0), 1, 5),
        ((0.3, 0.3), (0.5, 0.6), 2, 5),
        ((0.1, 0.1, 0.05), (0.5, 0.7, 0.9), 1, 3),
    ],
)
def test_a_pool_of_unlike_bases_followed(demand, times, stock, most):
    # A base whose parts are back sooner has fewer waiting: exact, where by
    # the demand alone it would be up to three times off.
    waits, late = _supply.queued(
        stock, tuple(m * t for m, t in zip(demand, times)), demand
    )
    load = sum(m * t for m, t in zip(demand, times))
    short, moved = queue_followed(demand, times, stock, most)
    assert waits == pytest.approx(short / short.sum(), rel=2e-4)
    # Between bases of times up to 20 times apart, those sent another's
    # part are within a tenth.
    none = math.fsum(in_pipeline(load, load)[stock:])
    assert np.array(demand) * none * late == pytest.approx(moved, rel=0.1)


def test_nobody_waits():
    # For a part never asked for, or so far past the load that no chance
    # is left of it: as the demand is, and all sent another base's.
    waits, late = _supply.queued(3, (0.0, 0.0), (0.0, 0.0))
    assert list(waits) == [0.0, 0.0]
    waits, late = _supply.queued(400, (0.2, 0.8), (1.0, 4.0))
    assert waits == pytest.approx([0.2, 0.8])
    assert late == pytest.approx([0.8, 0.2])
    # A base with no demand of its own waits for nothing.
    waits, late = _supply.queued(1, (0.3, 0.0, 0.5), (1.0, 0.0, 2.0))
    assert waits[1] == 0.0
    assert waits.sum() == pytest.approx(1.0, rel=1e-12)
    # On its own, a base is sent no other's.
    waits, late = _supply.queued(2, (1.3,), (1.0,))
    assert (waits[0], late[0]) == (1.0, 0.0)


def test_the_spares_sent_with_whose_part_is_on_order():
    # Every state of two bases with one spare at the first: the second is
    # sent it while it is there, and either the other's part after waiting.
    demand = np.array([0.15, 0.1])
    _, late = queue_followed(demand, (1.0, 1.0), 1, 5)
    there = math.exp(-0.25)
    found = pooled(
        [3, 2],
        {
            "demand_rate": 0.05,
            "base_repair_time": 1.0,
            "transfer_time": 0.2,
            "transfer_cost": 10.0,
        },
        [1, 0],
    )
    rates = [found.transfer_rate[j]["part"] for j in (0, 1)]
    right = late + [0.0, 0.1 * there]
    assert rates == pytest.approx(right, rel=1e-5)
    assert found.supply_cost_rate == pytest.approx(10 * sum(rates), rel=1e-12)


# -- what each base waits for ------------------------------------------------


def test_each_base_s_own_of_those_waited_for():
    # The pool's number, each a base's with its share, and those on the way,
    # every combination counted.
    more = _echelons._pipeline(3.0, 4.5)[2:]
    share, moving = 0.35, 0.4
    found = _echelons._shared(more, share, moving)
    law = np.append(more, 0.0)
    pool = [1 - more[0], *(law[:-1] - law[1:])]
    way = [
        math.exp(-moving) * moving**k / math.factorial(k) for k in range(60)
    ]
    right = np.zeros(6)
    for b, chance in enumerate(pool):
        for own in range(b + 1):
            each = math.comb(b, own) * share**own * (1 - share) ** (b - own)
            for k, there in enumerate(way):
                right[: min(own + k, 6)] += chance * each * there
    assert found[:6] == pytest.approx(right, rel=1e-9)
    # In no pool: all of them, to the last bit.
    assert np.array_equal(_echelons._shared(more, 1.0, 0.0), more)


@pytest.mark.parametrize("method", _echelons.METHODS)
def test_the_hand_worked_fleet(method):
    # UC-74's stock with the two bases sending each other spares.
    found = fleet().spares_allocation(
        BASES,
        sent(PARTS),
        **stocks(HELD),
        pools=[["north", "south"]],
        method=method,
    )
    rates = {"pump": 1 / 2000, "valve": 1 / 5000, "controller": 2 / 8000}
    systems = np.array([12, 8])
    share = systems / 20
    waited = np.zeros(2)
    up = np.ones(2)
    for name, (depot, each) in HELD.items():
        spec, demand = PARTS[name], systems * rates[name]
        # Both bases' pipelines together: their variance, the depot's.
        ((mean, variance),) = pipelines(
            [20], rates[name], spec, {None: (depot, (0,))}, method
        )
        singles = pipelines(
            [12, 8], rates[name], spec, {None: (depot, (0, 0))}, "metric"
        )
        loads = [single for single, _ in singles]
        law = in_pipeline(mean, variance)
        none = math.fsum(law[sum(each) :])
        lent = (1 - none) * split(loads, list(each))
        waits = math.fsum(in_pipeline(mean, mean)[sum(each) :])
        back = own_back(sum(each), mean) / waits
        moved = lent + none * (1 - back) * (1 - share)
        short = (
            share * owed((mean, variance), sum(each))[0] + demand * moved * 8.0
        )
        for j, base in enumerate(BASES):
            shares = found.met_from[base][name]
            assert shares["wait"] == pytest.approx(none, rel=1e-9)
            assert shares["pool"] == pytest.approx(lent[j], rel=1e-8)
            assert shares["shelf"] == pytest.approx(
                1 - none - lent[j], rel=1e-8
            )
            assert shares["depot"] == shares["outside"] == 0.0
            assert found.transfer_rate[base][name] == pytest.approx(
                demand[j] * moved[j], rel=1e-8
            )
            assert found.base_backorders[base][name] == pytest.approx(
                short[j], rel=1e-8
            )
        waited += short
        places = systems * (2 if name == "controller" else 1)
        up *= (1 - short / places) ** (2 if name == "controller" else 1)
    assert found.models == dict.fromkeys(PARTS, "lateral supply")
    assert found.emergency_rate == {"north": {}, "south": {}}
    assert found.backorders == pytest.approx(waited.sum(), rel=1e-8)
    assert list(found.base_availability.values()) == pytest.approx(
        up, rel=1e-8
    )
    assert found.supply_cost_rate == pytest.approx(
        300.0
        * sum(
            rate
            for each in found.transfer_rate.values()
            for rate in each.values()
        ),
        rel=1e-12,
    )


def test_the_same_stock_goes_further_in_a_pool():
    apart = fleet().spares_allocation(BASES, PARTS, **stocks(HELD))
    together = fleet().spares_allocation(
        BASES, sent(PARTS), **stocks(HELD), pools=[["north", "south"]]
    )
    assert together.backorders < apart.backorders
    assert together.availability > apart.availability
    # What the depot owes is the same: the bases send it what they did.
    assert together.depot_backorders == apart.depot_backorders
    assert together.depot_delay == apart.depot_delay
    # And a slower way between them is worth less.
    slow = fleet().spares_allocation(
        BASES, sent(PARTS, 40.0), **stocks(HELD), pools=[["north", "south"]]
    )
    assert together.backorders < slow.backorders


THREE = {"north": 12, "south": 8, "east": 9}


@pytest.mark.parametrize("cannibalise", [False, True])
@pytest.mark.parametrize("method", _echelons.METHODS)
def test_a_base_in_no_pool_is_as_it_was(method, cannibalise):
    # To the last bit, its availability from the same holes: the pair of
    # pumps' are taken together.
    rbd = RepairableRBD(
        [("s", "p1"), ("s", "p2"), ("p1", "valve"), ("p2", "valve")]
        + [("valve", "t")],
        {"p1": swapped(2e3), "p2": swapped(2e3), "valve": swapped(5e3)},
    )
    parts = {
        "pump": {**PARTS["pump"], "nodes": ["p1", "p2"]},
        "valve": PARTS["valve"],
    }
    held = {"pump": (3, (1, 0, 1)), "valve": (1, (0, 1, 1))}
    options = {
        **stocks(held, THREE),
        "method": method,
        "cannibalise": cannibalise,
    }
    apart = rbd.spares_allocation(THREE, parts, **options)
    found = rbd.spares_allocation(
        THREE, sent(parts), pools=[["south", "north"]], **options
    )
    assert found.base_availability["east"] == apart.base_availability["east"]
    assert found.base_backorders["east"] == apart.base_backorders["east"]
    assert found.transfer_rate["east"] == {"pump": 0.0, "valve": 0.0}
    for name in parts:
        assert found.met_from["east"][name]["pool"] == 0.0
    # The base that held the pair's one valve shares it: worse off than on
    # its own where parts are taken from systems down, the fleet better.
    assert found.availability > apart.availability


def test_two_pools_are_two_shelves():
    bases = {"a": 5, "b": 9, "c": 7, "d": 4}
    pump = sent({"pump": PARTS["pump"]})
    pools = [["a", "b"], ["d", "c"]]
    rbd = series({"pump": 2000.0})

    def valued(c, d):
        held = {"pump": (3, (1, 0, c, d))}
        return rbd.spares_allocation(
            bases, pump, pools=pools, **stocks(held, bases)
        )

    one, other = valued(1, 1), valued(0, 3)
    for base in ("a", "b"):  # whatever the other pool holds
        assert one.met_from[base] == other.met_from[base]
        assert one.base_backorders[base] == other.base_backorders[base]
    none = {base: one.met_from[base]["pump"]["wait"] for base in bases}
    assert none["a"] == none["b"] != none["c"] == none["d"]


def test_the_base_asked_first_is_the_next_in_the_pool():
    bases = {"a": 10, "b": 10, "c": 10}
    pump = {
        "price": 1.0,
        "demand_rate": 1e-3,
        "base_repair_time": 100.0,
        "transfer_time": 5.0,
    }

    def shares(pool):
        found = one_part().spares_allocation(
            bases,
            {"part": pump},
            base_stock={"a": {"part": 0}, "b": {"part": 1}, "c": {"part": 2}},
            pools=[pool],
        )
        return {base: found.met_from[base]["part"] for base in bases}

    ours, theirs = shares(["a", "b", "c"]), shares(["a", "c", "b"])
    # a asks b first, or c: the one it asks has less for its own.
    assert ours["b"]["shelf"] < theirs["b"]["shelf"]
    assert ours["c"]["shelf"] > theirs["c"]["shelf"]
    # The pool as a whole is the same.
    assert ours["a"]["wait"] == theirs["a"]["wait"]


def test_holes_gathered_at_the_bases_of_a_pool():
    parts = {"pump": PARTS["pump"], "valve": PARTS["valve"]}
    rbd = series({"pump": 2000.0, "valve": 5000.0})
    held = {name: HELD[name] for name in parts}
    found = rbd.spares_allocation(
        BASES,
        sent(parts),
        **stocks(held),
        pools=[["north", "south"]],
        cannibalise=True,
    )
    for j, (base, systems) in enumerate(BASES.items()):
        laws = []
        for name, (depot, each) in held.items():
            rate = {"pump": 1 / 2000, "valve": 1 / 5000}[name]
            (pipe,) = pipelines([20], rate, parts[name], {None: (depot, (0,))})
            pool = holes(pipe, sum(each), 80)
            moving = 8.0 * found.transfer_rate[base][name]
            law = np.zeros(systems + 1)
            for b, chance in enumerate(pool):
                own = [
                    math.comb(b, k)
                    * (systems / 20) ** k
                    * (1 - systems / 20) ** (b - k)
                    for k in range(b + 1)
                ]
                for k, there in enumerate(own):
                    for n in range(12):
                        way = math.exp(-moving) * moving**n / math.factorial(n)
                        law[min(k + n, systems)] += chance * there * way
            laws.append(list(law))
        right = made_up(systems, [(1, 1), (1, 1)], laws) / systems
        assert found.base_availability[base] == pytest.approx(right, rel=1e-9)
    assert found.availability > found.availability_in_place


# -- with emergency orders ---------------------------------------------------


def test_a_pool_that_sends_outside_when_it_has_none():
    # Exact: the pool is a loss system of its stock (Erlang), all of it on
    # the first shelf; sending outside costs 50, from the first base 3.
    demand, load = np.array([12, 8]) / 2000, 20 * 100.0 / 2000
    found = pooled(
        [12, 8],
        {
            "demand_rate": 1 / 2000,
            "base_repair_time": 100.0,
            "transfer_time": 6.0,
            "transfer_cost": 3.0,
            "emergency_time": 30.0,
            "emergency_cost": 50.0,
        },
        [2, 0],
    )
    none = load**2 / 2 / (1 + load + load**2 / 2)
    shares = [found.met_from[j]["part"] for j in (0, 1)]
    assert [each["outside"] for each in shares] == pytest.approx([none] * 2)
    assert [each["shelf"] for each in shares] == pytest.approx([1 - none, 0])
    assert [each["pool"] for each in shares] == pytest.approx([0, 1 - none])
    assert [each["wait"] for each in shares] == [0.0, 0.0]
    assert found.models == {"part": "lateral supply and emergency orders"}
    waited = demand * (30.0 * none + 6.0 * np.array([0, 1 - none]))
    assert [found.base_backorders[j]["part"] for j in (0, 1)] == pytest.approx(
        waited
    )
    assert found.supply_cost_rate == pytest.approx(
        50.0 * demand.sum() * none + 3.0 * demand[1] * (1 - none)
    )


def test_every_way_a_demand_is_met_adds_up():
    parts = {
        name: {
            **spec,
            "emergency_time": 24.0,
            "emergency_cost": 900.0,
            "depot_emergency_time": 16.0,
            "depot_emergency_cost": 500.0,
        }
        for name, spec in sent(PARTS).items()
    }
    found = fleet().spares_allocation(
        BASES, parts, **stocks(HELD), pools=[["north", "south"]]
    )
    rates = {"pump": 1 / 2000, "valve": 1 / 5000, "controller": 2 / 8000}
    cost = 0.0
    for base, systems in BASES.items():
        for name, shares in found.met_from[base].items():
            assert sum(shares.values()) == pytest.approx(1.0, abs=1e-12)
            assert min(shares.values()) >= 0.0
            demand = systems * rates[name]
            waited = (
                8.0 * shares["pool"]
                + 16.0 * shares["depot"]
                + 24.0 * shares["outside"]
            )
            assert found.base_backorders[base][name] == pytest.approx(
                demand * waited, rel=1e-12
            )
            assert found.transfer_rate[base][name] == pytest.approx(
                demand * shares["pool"], rel=1e-12
            )
            assert found.emergency_rate[base][name] == pytest.approx(
                demand * (shares["depot"] + shares["outside"]), rel=1e-12
            )
            cost += demand * (
                300.0 * shares["pool"]
                + 500.0 * shares["depot"]
                + 900.0 * shares["outside"]
            )
    assert found.supply_cost_rate == pytest.approx(cost, rel=1e-12)


def test_emergency_orders_of_bases_in_no_pool_are_as_they_were():
    flown = {
        name: {**spec, "emergency_time": 24.0} for name, spec in PARTS.items()
    }
    held = {name: (depot, (*each, 1)) for name, (depot, each) in HELD.items()}
    apart = fleet().spares_allocation(THREE, flown, **stocks(held, THREE))
    # One part is sent between two of the bases: the other two parts, and
    # what that one's third base is sent from outside, are as they were
    # but for the depot, which the pool draws on more often.
    one = {**flown, "valve": {**flown["valve"], "transfer_time": 8.0}}
    found = fleet().spares_allocation(
        THREE, one, **stocks(held, THREE), pools=[["north", "south"]]
    )
    for base in THREE:
        for name in ("pump", "controller"):
            assert found.met_from[base][name] == apart.met_from[base][name]
    assert set(found.transfer_rate["north"]) == {"valve"}
    assert found.met_from["east"]["valve"]["pool"] == 0.0
    assert found.models["pump"] == "emergency orders"


# -- against the pool played -------------------------------------------------


def played(demand, part, depot_stock, stock, transfer, demands, rng):
    """A pool behind a depot, demand by demand: how many of each base's
    systems wait for a part on average, how many a unit of time are sent to
    it, and the share of its demands that finds no spare in the pool.

    A failed part is repaired as its own base's (at the base or the depot,
    each time exponential, an order's fixed) and is owed to the shelf that
    served its system, if one did; a part that comes back goes to the
    system that has waited longest, if one has."""
    count = len(demand)
    total = math.fsum(demand)
    times = np.cumsum(rng.exponential(1 / total, demands))
    who = rng.choice(count, demands, p=np.array(demand) / total)
    here = rng.random(demands) < part["base_repair_fraction"]
    base = rng.exponential(part["base_repair_time"], demands)
    fix = rng.exponential(part["depot_repair_time"], demands)
    shelf, depot = list(stock), depot_stock
    owed_to, unowed = {}, collections.deque()
    waiting, orders = collections.deque(), collections.deque()
    coming = []  # when, whether at its base, and whose
    waited, moved, none, count_of = np.zeros((4, count))

    def back(now, which):
        if not waiting:
            shelf[owed_to.pop(which)] += 1
            return
        first = waiting.popleft()
        away = who[first] != who[which]
        waited[who[first]] += now - times[first] + transfer * away
        moved[who[first]] += away
        # What comes back takes the place of one that no shelf is owed.
        if which in unowed:
            unowed.remove(which)
        else:
            owed_to[unowed.popleft()] = owed_to.pop(which)

    for each, now in enumerate(times):
        while coming and coming[0][0] <= now:
            when, at_base, which = heapq.heappop(coming)
            if at_base:
                back(when, which)
            elif orders:
                order = when + part["ship_time"]
                heapq.heappush(coming, (order, True, orders.popleft()))
            else:
                depot += 1
        j = who[each]
        count_of[j] += 1
        for i in range(count):
            k = (j + i) % count
            if shelf[k]:
                shelf[k] -= 1
                owed_to[each] = k
                waited[j] += transfer * (i > 0)
                moved[j] += i > 0
                break
        else:
            waiting.append(each)
            unowed.append(each)
            none[j] += 1
        if here[each]:
            heapq.heappush(coming, (now + base[each], True, each))
            continue
        heapq.heappush(coming, (now + fix[each], False, each))
        if depot:
            depot -= 1
            heapq.heappush(coming, (now + part["ship_time"], True, each))
        else:
            orders.append(each)
    return waited / times[-1], moved / times[-1], none / count_of


def test_the_fleet_s_pumps_played():
    # The guide's fleet and stock, its pumps alone.
    depot, each = HELD["pump"]
    pump = sent({"pump": PARTS["pump"]}, 8.0)
    found = series({"pump": 2000.0}).spares_allocation(
        BASES, pump, **stocks({"pump": HELD["pump"]}), pools=[list(BASES)]
    )
    rng = np.random.default_rng(143)
    runs = [
        played([0.006, 0.004], pump["pump"], depot, each, 8.0, 20_000, rng)
        for _ in range(16)
    ]
    short, moved, none = (np.array(values) for values in zip(*runs))
    waited = [found.base_backorders[base]["pump"] for base in BASES]
    rates = [found.transfer_rate[base]["pump"] for base in BASES]
    wait = [found.met_from[base]["pump"]["wait"] for base in BASES]
    # An approximation: over 80 pools drawn, the spares sent to a base are
    # 0.015 of its demands off on average, and what waits for one 3%. Here
    # the bases run out together, as the depot does, which the split of the
    # shelves leaves out: too many are sent, by a tenth.
    for values, right, low, high in (
        (short, waited, -0.05, 0.0),
        (none, wait, -0.05, 0.0),
        (moved, rates, 0.05, 0.12),
    ):
        error = values.std(axis=0, ddof=1) / math.sqrt(len(runs))
        mean = values.mean(axis=0)
        assert np.all(error < 0.02 * mean)
        assert np.all(right > (1 + low) * mean - 4 * error)
        assert np.all(right < (1 + high) * mean + 4 * error)


# -- the front ---------------------------------------------------------------


@pytest.mark.parametrize("case", range(6))
def test_every_count_s_split_is_the_best_there_is(case):
    rng = np.random.default_rng(case)
    count = 2 + case % 2
    base, ship = rng.uniform(1, 10, (2, count))
    fraction = rng.choice([0.0, 0.3, 0.6, 1.0], count)
    least = float(np.min(fraction * base + (1 - fraction) * ship))
    pools = ([0, 1], [2]) if case == 1 else (list(range(count)),)
    part = _echelons._Part(
        "p",
        1.0,
        1,
        10 ** rng.uniform(-3, -0.5, count),
        fraction,
        base,
        rng.uniform(5, 60),
        ship,
        emergency=(0.5 * least, 0.0) if case > 3 else None,
        transfer=(rng.uniform(0.01, 0.9) * least, 0.0),
        pools=pools,
    )
    curve = _echelons._curve(part, "vari-metric")
    assert isinstance(curve, _echelons._Joint)

    def loss(depot, each):
        return math.fsum(
            math.fsum(curve.met(depot, j, tuple(each[i] for i in group)).short)
            for j, group in enumerate(curve.groups)
        )

    for held in range(5):
        best = min(
            loss(held - sum(each), each)
            for each in itertools.product(range(held + 1), repeat=count)
            if sum(each) <= held
        )
        found = curve.counts[held]
        assert found.depot + sum(found.bases) == held
        assert found.loss == pytest.approx(best, rel=1e-9)
        assert found.loss == pytest.approx(loss(*found[1:]), rel=1e-12)


@pytest.mark.parametrize("objective", ["backorders", "availability"])
def test_the_front_of_a_pool(objective):
    front = fleet().spares_front(
        BASES,
        sent(PARTS),
        target_availability=0.9,
        pools=[["north", "south"]],
        objective=objective,
    )
    apart = fleet().spares_front(
        BASES, PARTS, target_availability=0.9, objective=objective
    )
    assert front[-1].availability >= 0.9
    assert front[-1].spend < apart[-1].spend
    for before, after in zip(front, front[1:]):
        assert after.spend > before.spend
        assert after.backorders < before.backorders
        assert after.availability > before.availability
    # Each point is what its own stock gives.
    point = front[len(front) // 2]
    held = fleet().spares_allocation(
        BASES,
        sent(PARTS),
        depot_stock=point.depot_stock,
        base_stock=point.base_stock,
        pools=[["north", "south"]],
    )
    for key in ("availability", "backorders", "transfer_rate", "met_from"):
        assert held[key] == point[key]


def test_the_front_by_availability_of_a_pool_with_pumps_to_spare():
    # Either of a system's two pumps is enough, so what counts is the
    # chance that both are missing: every split of each count tried.
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": swapped(600.0), "b": swapped(600.0)},
    )
    parts = {
        "pump": {
            **{"price": 1.0, "nodes": ["a", "b"], "transfer_time": 4.0},
            "base_repair_fraction": {"north": 0.3, "south": 0.0},
            "base_repair_time": 60.0,
            "ship_time": {"north": 200.0, "south": 30.0},
            "depot_repair_time": 400.0,
        }
    }
    bases, pools = {"north": 5, "south": 3}, [["north", "south"]]

    def valued(depot, north, south):
        held = {"pump": (depot, (north, south))}
        return rbd.spares_allocation(
            bases, parts, **stocks(held, bases), pools=pools
        ).availability

    front, owed = (
        rbd.spares_front(
            bases, parts, budget=4.0, pools=pools, objective=objective
        )
        for objective in ("availability", "backorders")
    )
    assert [point.spend for point in front] == [0.0, 1.0, 2.0, 3.0, 4.0]
    for held, (point, other) in enumerate(zip(front, owed)):
        best = max(
            valued(held - north - south, north, south)
            for north in range(held + 1)
            for south in range(held + 1 - north)
        )
        assert point.availability == pytest.approx(best, rel=1e-12)
        assert point.availability > other.availability + 1e-4 or not held


@pytest.mark.parametrize("unit", [1e-6, 24.0, 1e6])
def test_a_pool_does_not_depend_on_the_unit_of_time(unit):
    def valued(scale):
        times = ("base_repair_time", "depot_repair_time", "ship_time")
        pump = {
            **PARTS["pump"],
            **{key: PARTS["pump"][key] * scale for key in times},
        }
        return series({"pump": 2000.0 * scale}).spares_front(
            BASES,
            sent({"pump": pump}, 8.0 * scale),
            budget=60_000.0,
            pools=[["north", "south"]],
        )[-1]

    hours, other = valued(1.0), valued(unit)
    assert other.base_stock == hours.base_stock
    assert other.availability == pytest.approx(hours.availability, rel=1e-9)
    for base in BASES:
        assert other.transfer_rate[base]["pump"] * unit == pytest.approx(
            hours.transfer_rate[base]["pump"], rel=1e-9
        )


def test_a_result_goes_through_json():
    found = fleet().spares_allocation(
        BASES, sent(PARTS), **stocks(HELD), pools=[["north", "south"]]
    )
    saved = json.loads(json.dumps(found.to_dict()))
    assert saved["transfer_rate"] == found.transfer_rate
    assert saved["met_from"] == found.met_from


# -- the input ---------------------------------------------------------------


@pytest.mark.parametrize(
    "more, pools, message",
    [
        (
            {"transfer_time": 8.0},
            None,
            r"Part 'pump': transfer_time is how long a spare takes .* give "
            r"pools",
        ),
        ({}, [["north", "south"]], "pools are for parts with a 'transfer_"),
        (
            {"transfer_cost": 5.0},
            [["north", "south"]],
            "pools are for parts with a 'transfer_time'",
        ),
        (
            {"transfer_cost": 5.0},
            None,
            "transfer_cost is what each transfer costs: give its transfer_t",
        ),
        (
            {"transfer_time": 0.0},
            [["north", "south"]],
            "transfer_time must be above 0, got 0",
        ),
        ({"transfer_time": -1.0}, [["north", "south"]], "at least 0, got -1"),
        ({"transfer_time": True}, [["north", "south"]], "must be a number"),
        (
            {"transfer_time": 8.0, "transfer_cost": -1.0},
            [["north", "south"]],
            "transfer_cost must be a number, at least 0",
        ),
        (
            {"transfer_time": 80.0},
            [["north", "south"]],
            "transfer_time must be less than the 64.8 that",
        ),
        ({"transfer_time": 8.0}, "north", "pools must be a list of the group"),
        ({"transfer_time": 8.0}, [], "pools must be a list of the groups"),
        (
            {"transfer_time": 8.0},
            ["north", "south"],
            "pools must be a list of the groups",
        ),
        (
            {"transfer_time": 8.0},
            [["north"]],
            r"A pool is two bases or more, got \['north'\]",
        ),
        (
            {"transfer_time": 8.0},
            [["north", "west"]],
            "pools names 'west', not among the bases",
        ),
        (
            {"transfer_time": 8.0},
            [["north", "south"], ["south", "east"]],
            "Base 'south' is in pools twice",
        ),
        (
            {"transfer_time": 8.0},
            [["north", "north"]],
            "Base 'north' is in pools twice",
        ),
    ],
)
def test_the_pools_are_checked(more, pools, message):
    with pytest.raises(ValueError, match=message):
        series({"pump": 2000.0}).spares_front(
            THREE,
            {"pump": {**PARTS["pump"], **more}},
            budget=1e4,
            pools=pools,
        )


def test_only_the_bases_of_a_pool_need_a_transfer_time_that_is_sooner():
    # The base on its own has a part back in 20 hours, before one could be
    # sent: no other base does send it one.
    pump = {
        **PARTS["pump"],
        "ship_time": {"north": 72.0, "south": 72.0, "east": 20.0},
        "transfer_time": 50.0,
    }
    rbd = series({"pump": 2000.0})
    rbd.spares_front(
        THREE, {"pump": pump}, budget=1e4, pools=[["north", "south"]]
    )
    with pytest.raises(ValueError, match="less than the 28.4 that base 'ea"):
        rbd.spares_front(
            THREE, {"pump": pump}, budget=1e4, pools=[["north", "east"]]
        )


def test_a_part_with_modules_is_not_sent_between_bases():
    seal = {"price": 1.0, "share": 0.5, "base_repair_time": 5.0}
    pump = {**PARTS["pump"], "transfer_time": 8.0, "modules": {"seal": seal}}
    with pytest.raises(
        NotImplementedError, match="spares sent from base to base are not wor"
    ):
        series({"pump": 2000.0}).spares_front(
            BASES, {"pump": pump}, budget=1e4, pools=[["north", "south"]]
        )


def test_a_part_without_a_transfer_time_is_each_base_s_own():
    parts = {**PARTS, "pump": sent(PARTS)["pump"]}
    found = fleet().spares_allocation(
        BASES, parts, **stocks(HELD), pools=[["north", "south"]]
    )
    apart = fleet().spares_allocation(BASES, PARTS, **stocks(HELD))
    for base in BASES:
        assert set(found.met_from[base]) == {"pump"}
        for name in ("valve", "controller"):
            assert (
                found.base_backorders[base][name]
                == apart.base_backorders[base][name]
            )
    assert found.models == {
        "pump": "lateral supply",
        "valve": "vari-metric",
        "controller": "vari-metric",
    }
