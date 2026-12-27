"""Spares over bases that ask for them at rates of their own, and at a base
that is never up until it is sent several parts at once (the maintenance
README's UC-230 and UC-231)."""

import math

import numpy as np
import pytest

from repyability.rbd import _echelons, _supply
from repyability.tests.test_spares_echelons import (
    BASES,
    PARTS,
    RATES,
    E,
    by_hand,
    every_availability,
    every_stock,
    fleet,
    moments,
    pair,
    series,
)

HARD = {"north": 1.0, "south": 2.5}


def as_fast(name, factor):
    """A part whose demand is the use cases' at each base times its own
    factor, by its rate."""
    spec = {k: v for k, v in PARTS[name].items() if k != "nodes"}
    rate = {base: RATES[name] * f for base, f in factor.items()}
    return {
        **spec,
        "demand_rate": rate,
        "quantity": 2 if name == "controller" else 1,
    }


# -- a demand of its own -----------------------------------------------------


def test_a_base_that_works_its_systems_harder_by_hand():
    # The south's 8 systems fail pumps 2.5 times as often: 8 / 2000 x 2.5 =
    # 0.01 an hour beside the north's 0.006, 0.7 of them sent to the depot.
    pump = {**PARTS["pump"], "demand_factor": HARD}
    point = fleet().spares_front(BASES, {**PARTS, "pump": pump}, budget=0.0)[0]
    assert point.depot_backorders["pump"] == pytest.approx(
        0.016 * 0.7 * 600.0, rel=1e-12
    )
    each = 0.3 * 48.0 + 0.7 * (72.0 + 600.0)
    assert point.base_backorders["north"]["pump"] == pytest.approx(
        0.006 * each, rel=1e-12
    )
    assert point.base_backorders["south"]["pump"] == pytest.approx(
        0.01 * each, rel=1e-12
    )


@pytest.mark.parametrize("method", _echelons.METHODS)
def test_every_value_with_a_demand_of_each_base_s_own(method):
    # Each value again from the model written out term by term, a base's
    # systems counted by how hard they are worked.
    rbd = fleet()
    parts = {n: {**PARTS[n], "demand_factor": HARD} for n in PARTS}
    worked = {base: n * HARD[base] for base, n in BASES.items()}
    front = rbd.spares_front(BASES, parts, budget=150000.0, method=method)
    assert len(front) > 8
    for point in front[::3]:
        up = dict.fromkeys(BASES, 1.0)
        for name, part in PARTS.items():
            out, owed, delay = by_hand(
                RATES[name], worked, part, point.depot_stock[name], method
            )
            assert point.depot_backorders[name] == pytest.approx(owed)
            assert point.depot_delay[name] == pytest.approx(delay)
            count = 2 if name == "controller" else 1
            for base, n in BASES.items():
                held = point.base_stock[base][name]
                short = moments(out[base][2], held)[0]
                assert point.base_backorders[base][name] == pytest.approx(
                    short, rel=1e-9
                )
                up[base] *= (1 - short / (n * count)) ** count
        assert point.base_availability == pytest.approx(up, rel=1e-9)


def test_a_rate_for_each_base_is_its_factor_on_the_diagram_s():
    rbd = fleet()
    a = rbd.spares_front(
        BASES,
        {n: {**PARTS[n], "demand_factor": HARD} for n in PARTS},
        budget=100000.0,
    )
    b = rbd.spares_front(
        BASES, {n: as_fast(n, HARD) for n in PARTS}, budget=100000.0
    )
    assert len(a) == len(b) > 5
    for x, y in zip(a, b):
        assert (x.depot_stock, x.base_stock) == (y.depot_stock, y.base_stock)
        assert x.availability == pytest.approx(y.availability, rel=1e-12)


def test_the_same_for_every_base_is_one_number():
    rbd = fleet()
    alike = {base: 1.0 for base in BASES}
    plain = rbd.spares_front(BASES, PARTS, budget=100000.0)
    for parts in (
        {n: {**PARTS[n], "demand_factor": 1.0} for n in PARTS},
        {n: {**PARTS[n], "demand_factor": alike} for n in PARTS},
        {n: as_fast(n, alike) for n in PARTS},
    ):
        again = rbd.spares_front(BASES, parts, budget=100000.0)
        assert [p.to_dict() for p in again] == [p.to_dict() for p in plain]


def test_a_front_with_rates_of_their_own_against_every_stock():
    # Two bases of 1 system each, asking for 3 and 2 times what the search
    # takes one to.
    parts = {
        "a": {"price": 3.0, "demand_rate": 0.02, "base_repair_time": 9.0},
        "b": {
            "price": 2.0,
            "demand_rate": 0.01,
            "base_repair_fraction": 0.4,
            "base_repair_time": 10.0,
            "depot_repair_time": 90.0,
            "ship_time": 1.0,
        },
    }
    given = {
        name: {
            **part,
            "demand_rate": {
                "x": 3 * part["demand_rate"],
                "y": 2 * part["demand_rate"],
            },
        }
        for name, part in parts.items()
    }
    front = series({"n": E([1e-3])}).spares_front(
        {"x": 1, "y": 1}, given, budget=17.0
    )
    everything = every_stock(parts, {"x": 3, "y": 2}, 17.0, "vari-metric")
    assert len(front) >= 5
    for point in front:
        least = min(row[1] for row in everything if row[0] <= point.spend)
        assert point.backorders == pytest.approx(least, rel=1e-9)


def test_a_base_that_asks_for_none():
    # The north alone asks: the south waits for nothing and holds nothing,
    # whatever way the part is supplied.
    rbd = series({"pump": E([1 / 2000.0])})
    alone = {**PARTS["pump"], "demand_factor": {"north": 1.0, "south": 0.0}}
    north = rbd.spares_front(
        {"north": 12}, {"pump": PARTS["pump"]}, budget=60000.0
    )
    for more, options in (
        ({}, {}),
        ({"transfer_time": 8.0}, {"pools": [["north", "south"]]}),
        ({"emergency_time": 24.0, "depot_emergency_time": 9.0}, {}),
        (
            {"transfer_time": 8.0, "emergency_time": 24.0},
            {"pools": [["north", "south"]]},
        ),
    ):
        front = rbd.spares_front(
            BASES, {"pump": {**alone, **more}}, budget=60000.0, **options
        )
        for point in front:
            assert point.base_availability["south"] == 1.0
            assert point.base_backorders["south"]["pump"] == 0.0
            assert point.base_stock["south"]["pump"] == 0
        if not more:
            assert [p.base_stock["north"]["pump"] for p in front] == [
                p.base_stock["north"]["pump"] for p in north
            ]
            assert [p.backorders for p in front] == pytest.approx(
                [p.backorders for p in north], rel=1e-12
            )


def test_a_quiet_base_in_a_pool():
    # A base with one spare and no demand of its own beside one with one:
    # its shelf serves only the other. Of the other's demands, its own shelf
    # (one spare, a load of 1) is empty for half, and both for 1/5.
    lent = _supply.lent([1.0, 0.0], [1, 1])
    assert lent[0] == pytest.approx((1 / 2 - 1 / 5) / (1 - 1 / 5), rel=1e-12)
    # A demand next to nothing is none.
    np.testing.assert_allclose(
        _supply.lent([1.0, 1e-9, 0.5], [1, 0, 1]),
        _supply.lent([1.0, 0.0, 0.5], [1, 0, 1]),
        atol=1e-8,
    )


@pytest.mark.parametrize("unit", [1 / 24.0, 1e6])
def test_a_factor_has_no_unit(unit):
    def front(unit):
        pump = {
            key: value * unit if key.endswith("_time") else value
            for key, value in PARTS["pump"].items()
        }
        rbd = series({"pump": E([1 / (2000.0 * unit)])})
        return rbd.spares_front(
            BASES, {"pump": {**pump, "demand_factor": HARD}}, budget=90000.0
        )

    for a, b in zip(front(1.0), front(unit), strict=True):
        assert (a.depot_stock, a.base_stock) == (b.depot_stock, b.base_stock)
        assert a.availability == pytest.approx(b.availability, rel=1e-12)


@pytest.mark.parametrize(
    "key, value, message",
    [
        ("demand_rate", {"north": 1.0}, "must name every base once"),
        ("demand_rate", {"north": 1.0, "south": -1.0}, "at base 'south'"),
        ("demand_factor", {"north": 1.0}, "must name every base once"),
        ("demand_factor", -2.0, "demand_factor must be a number, at least 0"),
        ("demand_factor", math.inf, "demand_factor must be finite"),
    ],
)
def test_what_is_given_is_checked(key, value, message):
    pump = {**PARTS["pump"], key: value}
    with pytest.raises(ValueError, match=message):
        fleet().spares_front(BASES, {**PARTS, "pump": pump}, budget=1.0)


# -- a base never up ---------------------------------------------------------


def slow(**more):
    """A part a base waits for in every place it has, 1.5 for each."""
    return {
        "price": 1.0,
        "demand_rate": 0.01,
        "base_repair_time": 150.0,
        **more,
    }


def test_two_parts_at_once_by_hand():
    # Two systems, each part Poisson with mean 3 in repair. With s of each
    # held a place holds one with chance 1 - EBO(s) / 2: 0 with one held (2.05
    # owed), 0.3755 with two, 0.6639 with three, 0.8403 with four. The square
    # of it over the 2 s that they cost is the most at four, 0.0883 each.
    works = [
        1
        - sum(
            (k - s) * math.exp(-3.0) * 3.0**k / math.factorial(k)
            for k in range(s, 60)
        )
        / 2
        for s in range(7)
    ]
    assert works[1] < 0.0 < works[2]
    gains = [w * w / (2 * s) for s, w in enumerate(works) if s > 1]
    assert np.argmax(gains) == 2
    rbd = series({"a": E([1e-3]), "b": E([1e-3])})
    front = rbd.spares_front(
        {"x": 2},
        {"a": slow(), "b": slow()},
        budget=9.0,
        objective="availability",
    )
    # (One base alone has every point on the way, from the first stock that
    # brings it up.)
    assert [p.spend for p in front] == [0.0, *map(float, range(4, 10))]
    assert front[0].availability == 0.0
    eight = front[-2]
    assert eight.base_stock == {"x": {"a": 4, "b": 4}}
    assert eight.availability == pytest.approx(works[4] ** 2, rel=1e-12)
    # Beside a base that wants nothing the step goes straight there.
    beside = rbd.spares_front(
        {"x": 2, "y": 2},
        {n: slow(demand_factor={"x": 1.0, "y": 0.0}) for n in "ab"},
        budget=9.0,
        objective="availability",
    )
    assert [p.spend for p in beside] == [0.0, 8.0, 9.0]
    assert beside[1].base_stock["x"] == {"a": 4, "b": 4}
    # With less to spend, the best that it buys; with too little, nothing.
    for budget, held in ((7.0, None), (6.0, (3, 3)), (3.0, None)):
        front = rbd.spares_front(
            {"x": 2},
            {"a": slow(), "b": slow()},
            budget=budget,
            objective="availability",
        )
        if budget == 3.0:
            assert len(front) == 1
        else:
            stock = tuple(front[-1].base_stock["x"].values())
            assert sum(stock) == budget
            assert held is None or stock == held


def test_a_target_is_not_passed_by_more_than_it_must():
    rbd = series({"a": E([1e-3]), "b": E([1e-3])})
    held = rbd.spares_allocation(
        {"x": 2},
        {"a": slow(), "b": slow()},
        target_availability=0.4,
        objective="availability",
    )
    # Three of each, 0.6639 ** 2 = 0.4408; no five are enough.
    assert held.base_stock == {"x": {"a": 3, "b": 3}}
    assert held.availability == pytest.approx(0.4408, abs=5e-5)


def fleets():
    """Twenty drawn fleets of one or two bases and two parts, most of them
    waiting for both in every place."""
    rng = np.random.default_rng(20261227)
    for _ in range(20):
        bases = {
            f"b{j}": int(rng.integers(1, 4))
            for j in range(int(rng.integers(1, 3)))
        }
        yield bases, {
            name: {
                "price": float(rng.integers(1, 3)),
                "demand_rate": 0.01,
                "base_repair_time": {
                    base: float(rng.uniform(105, 220)) for base in bases
                },
                "base_repair_fraction": float(rng.choice([1.0, 0.8])),
                "ship_time": float(rng.uniform(90, 160)),
                "depot_repair_time": float(rng.uniform(20, 200)),
            }
            for name in "ab"
        }


def test_drawn_fronts_from_bases_never_up_against_every_stock():
    rbd = series({"a": E([1e-3]), "b": E([1e-3])})
    points, short = 0, []
    for bases, parts in fleets():
        front = rbd.spares_front(
            bases, parts, budget=15.0, objective="availability"
        )
        everything = [
            row[:2]
            for row in every_availability(
                parts, bases, 15.0, "vari-metric", lambda a, b: a * b
            )
        ]
        assert front[0].availability == 0.0
        ups = [point.availability for point in front]
        assert ups == sorted(ups)
        for point in front[1:]:
            best = max(up for spend, up in everything if spend <= point.spend)
            assert point.availability <= best + 1e-12
            points += 1
            short.append(best - point.availability)
            if len(bases) == 1:  # by the logarithm, which is sure
                assert short[-1] < 1e-12
        # (Where the first step costs more than the budget, the front has its
        # start alone, and spares_allocation what the budget buys.)
        if max(up for _, up in everything) > 0.0 and len(front) == 1:
            held = rbd.spares_allocation(
                bases, parts, budget=15.0, objective="availability"
            )
            assert held.availability > 0.0
    # With several parts and bases the steps are the best from where the
    # front is, and no proof of the best of all.
    short = np.array(short)
    assert points > 40
    assert np.mean(short < 1e-9) > 0.9


def test_a_step_of_several_leaves_the_spends_it_passes(monkeypatch):
    # One base waits for every part in each of its systems, the other may be
    # up. The step of several parts is a long one, and what one part's steps
    # reach for less must be on the front too. Against the front of those
    # steps alone it is then never worse at the spends it passes, seldom and
    # by little further on (each step is the best from where the front is), and
    # often much better.
    rng = np.random.default_rng(20280105)
    cases = []
    for i in range(16):
        bases = {"x": int(rng.integers(1, 5)), "y": int(rng.integers(1, 4))}
        cases.append(
            (
                bases,
                {
                    name: slow(
                        price=float(rng.integers(1, 4)),
                        base_repair_time={
                            "x": float(rng.uniform(10, 90)),
                            "y": float(rng.uniform(105, 200)),
                        },
                    )
                    for name in "abc"[: 2 + i % 2]
                },
            )
        )

    def reached():
        """The most available stock at each spend, for each fleet."""
        out = []
        for bases, parts in cases:
            front = series({n: E([1e-3]) for n in parts}).spares_front(
                bases, parts, budget=20.0, objective="availability"
            )
            assert [p.spend for p in front] == sorted({p.spend for p in front})
            ups = [p.availability for p in front]
            assert ups == sorted(ups)
            out.append(
                [
                    max(p.availability for p in front if p.spend <= spend)
                    for spend in range(21)
                ]
            )
        return np.array(out)

    # And one whose steps of one part pass the step of several on the way.
    cases.append(
        (
            {"x": 1, "y": 5, "z": 3},
            {
                "a": slow(
                    price=5.0,
                    base_repair_time={"x": 95.9, "y": 107.7, "z": 102.9},
                    ship_time=145.0,
                    depot_repair_time=31.3,
                ),
                "b": slow(
                    price=4.0,
                    base_repair_time={"x": 14.3, "y": 152.3, "z": 17.1},
                    base_repair_fraction=0.7,
                    ship_time=130.1,
                    depot_repair_time=86.2,
                ),
            },
        )
    )
    now = reached()
    monkeypatch.setattr(_echelons._Fleet, "stuck", lambda self: False)
    alone = reached()
    more = now - alone
    assert np.sum(more < -1e-9) <= 1  # of 357
    assert more.min() > -0.02
    assert np.sum(more > 0.05) >= 25


def test_a_base_never_up_is_weighed_beside_one_that_is():
    # x is up from the start, and y waits for both parts in its one system:
    # 0.85 of the best and more at every spend, where y had nothing until x
    # was all but always up.
    parts = {
        "a": slow(base_repair_time={"x": 20.0, "y": 150.0}),
        "b": slow(base_repair_time={"x": 30.0, "y": 150.0}),
    }
    bases = {"x": 2, "y": 1}
    front = series({"a": E([1e-3]), "b": E([1e-3])}).spares_front(
        bases, parts, budget=11.0, objective="availability"
    )
    everything = every_availability(
        parts, bases, 11.0, "vari-metric", lambda a, b: a * b
    )
    best = max(row[1] for row in everything)
    assert front[-1].base_availability["y"] > 0.5
    assert front[-1].availability == pytest.approx(best, abs=0.02)


def test_fronts_with_no_base_so_short_are_as_they_were(monkeypatch):
    # The guide's fleet, and drawn ones in which every base is up, or would
    # be with enough of one part: without the step of several, the same.
    rng = np.random.default_rng(20280103)
    cases = [(BASES, PARTS, 200000.0)]
    for _ in range(12):
        bases = {f"b{j}": int(rng.integers(1, 6)) for j in range(3)}
        times = {
            "a": {b: float(rng.uniform(20, 220)) for b in bases},
            "b": {b: float(rng.uniform(5, 90)) for b in bases},
        }
        cases.append(
            (
                bases,
                {n: slow(base_repair_time=t) for n, t in times.items()},
                15.0,
            )
        )

    def fronts():
        return [
            [
                point.to_dict()
                for point in (
                    fleet()
                    if parts is PARTS
                    else series({"a": E([1e-3]), "b": E([1e-3])})
                ).spares_front(
                    bases, parts, budget=budget, objective="availability"
                )
            ]
            for bases, parts, budget in cases
        ]

    now = fronts()
    monkeypatch.setattr(_echelons._Fleet, "stuck", lambda self: False)
    assert fronts() == now
    short = sum(
        min(front[0]["base_availability"].values()) == 0.0 for front in now
    )
    assert short > 3


def test_a_base_never_up_with_a_pair_and_with_modules():
    # A pair, either of which is enough, and a part every system needs.
    parts = {"a": slow(nodes=["a1", "a2"], demand_rate=0.03), "b": slow()}
    front = pair().spares_front({"x": 2}, parts, target_availability=0.9)
    assert front[0].availability < 0.01
    assert front[-1].availability >= 0.9
    # A part repaired by changing a module, both waited for.
    rbd = series({"a": E([1e-3]), "b": E([1e-3])})
    seal = {"price": 0.3, "share": 0.5, "base_repair_time": 100.0}
    for more, options in (
        ({"modules": {"seal": seal}}, {}),
        ({"emergency_time": 120.0}, {}),
        ({"transfer_time": 9.0}, {"pools": [["x", "y"]]}),
        ({}, {"cannibalise": True}),
    ):
        front = rbd.spares_front(
            {"x": 2, "y": 1},
            {"a": slow(**more), "b": slow(base_repair_time=200.0)},
            target_availability=0.8,
            objective="availability",
            **options,
        )
        ups = [point.availability for point in front]
        assert ups == sorted(ups)
        assert ups[-1] >= 0.8


# -- one part's split, where a base's first spares gain it nothing -----------


def test_a_split_with_a_base_that_needs_several_at_once():
    # Base x (2 systems) has 8.03 of the part in its pipeline before any is
    # held and y (1 system) 4.01, so x is never up until it has several. Six
    # spares do best with none at the depot and four and two at the bases.
    part = {
        "price": 1.0,
        "demand_rate": 0.01,
        "base_repair_time": 237.46984511535413,
        "base_repair_fraction": 0.4,
        "ship_time": 25.373920227967755,
        "depot_repair_time": 54.627535081404496,
    }
    bases = {"x": 2, "y": 1}
    front = series({"a": E([1e-3])}).spares_front(
        bases, {"a": part}, budget=8.0, objective="availability"
    )
    everything = every_availability(
        {"a": part}, bases, 8.0, "vari-metric", lambda a: a
    )
    for point in front:
        best = max(row[1] for row in everything if row[0] <= point.spend)
        assert point.availability == pytest.approx(best, abs=1e-12)
    six = next(point for point in front if point.spend == 6.0)
    assert six.depot_stock == {"a": 0}
    assert six.base_stock == {"x": {"a": 4}, "y": {"a": 2}}
    assert six.availability == pytest.approx(0.82571, abs=5e-6)


def test_every_split_against_every_other():
    # Losses of any shape, falling with the stock.
    rng = np.random.default_rng(1)
    for _ in range(40):
        owed = [
            np.sort(rng.random(int(rng.integers(1, 7))))[::-1]
            for _ in range(3)
        ]
        room = 6
        splits = _echelons._spread(owed, room)
        assert len(splits) == room + 1
        for count, held in enumerate(splits):
            assert sum(held) == count
            least = min(
                sum(map(_echelons._at, owed, (i, j, count - i - j)))
                for i in range(count + 1)
                for j in range(count + 1 - i)
            )
            assert sum(map(_echelons._at, owed, held)) == pytest.approx(least)
