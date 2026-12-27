"""Spares over bases whose systems ask for less while they wait for a part
(``waiting_demand``, the maintenance README's UC-232)."""

import collections
import math

import numpy as np
import pytest

from repyability.rbd import _echelons
from repyability.tests.test_spares_echelons import (
    BASES,
    PARTS,
    RATES,
    E,
    fleet,
    pair,
    series,
)

SLOWED = ("part", "system")


def at(held, waiting_demand, rbd=None, bases=BASES, parts=PARTS, **options):
    """What a stock gives."""
    rbd = rbd or series({name: E([1e-3]) for name in parts})
    return rbd.spares_allocation(
        bases,
        parts,
        depot_stock={name: stocks[0] for name, stocks in held.items()},
        base_stock={
            base: {name: stocks[1 + j] for name, stocks in held.items()}
            for j, base in enumerate(bases)
        },
        waiting_demand=waiting_demand,
        **options,
    )


def repairmen(places, load, stock):
    """The machine repairman's closed form: the chance of each number in
    repair of ``places`` that each ask at a rate while they do not wait, with
    ``stock`` spares, and as many repairers as there are parts. ``load`` is
    how many one place asks for in a repair time."""
    weight = [1.0]
    for k in range(stock + places):
        asking = places - max(k - stock, 0)
        weight.append(weight[-1] * asking * load / (k + 1))
    return np.array(weight) / sum(weight)


# -- exact, where parts come back independently ------------------------------


@pytest.mark.parametrize("stock", [0, 1, 3])
@pytest.mark.parametrize("systems, load", [(1, 0.7), (3, 0.1), (12, 0.4)])
def test_one_base_is_the_machine_repairman(systems, load, stock):
    part = {"price": 1.0, "demand_rate": 0.01, "base_repair_time": 100 * load}
    chance = repairmen(systems, load, stock)
    waiting = np.maximum(np.arange(len(chance)) - stock, 0)
    for waiting_demand in SLOWED:
        found = at(
            {"a": (0, stock)},
            waiting_demand,
            bases={"x": systems},
            parts={"a": part},
        )
        assert found.backorders == pytest.approx(chance @ waiting, rel=1e-12)
        assert found.availability == pytest.approx(
            1 - chance @ waiting / systems, rel=1e-12
        )
        asked = chance * (systems - waiting)
        assert found.met_from["x"]["a"]["shelf"] == pytest.approx(
            asked[:stock].sum() / asked.sum(), rel=1e-12
        )


def test_one_site_is_spares_stock_with_its_waiting_units():
    # Which slows the demand of a constant rate exactly.
    rbd = series({"pump": E([0.01])})
    stock = rbd.spares_stock(60.0, fill_rate=0.5, fleet=4)["pump"]
    part = {"price": 1.0, "base_repair_time": 60.0}
    for held in range(4):
        found = at(
            {"pump": (0, held)},
            "part",
            rbd,
            {"site": 4},
            {"pump": part},
        )
        assert found.met_from["site"]["pump"]["shelf"] == pytest.approx(
            stock.fill_rate_for(held), rel=1e-9
        )


@pytest.mark.parametrize("method", _echelons.METHODS)
def test_nothing_at_the_depot_is_exact_at_every_base(method):
    # Each base's parts are back after a mean time of its own.
    times = {}
    for name, part in PARTS.items():
        r = part["base_repair_fraction"]
        away = part["ship_time"] + part["depot_repair_time"]
        times[name] = r * part["base_repair_time"] + (1 - r) * away
    held = {"pump": (0, 2, 1), "valve": (0, 0, 1), "controller": (0, 3, 0)}
    found = at(held, "part", fleet(), method=method)
    for j, (base, systems) in enumerate(BASES.items()):
        up = 1.0
        for name, stocks in held.items():
            count = 2 if name == "controller" else 1
            chance = repairmen(
                systems * count,
                RATES[name] / count * times[name],
                stocks[j + 1],
            )
            short = chance @ np.maximum(
                np.arange(len(chance)) - stocks[j + 1], 0
            )
            assert found.base_backorders[base][name] == pytest.approx(
                short, rel=1e-11
            )
            up *= (1 - short / (systems * count)) ** count
        assert found.base_availability[base] == pytest.approx(up, rel=1e-11)


def test_the_depot_is_asked_for_what_the_bases_ask():
    # With none held there each order waits the whole repair, 600 h, and the
    # depot owes what the bases ask it for in that time.
    r, ship, home = 0.3, 72.0, 48.0
    time = r * home + (1 - r) * (ship + 600.0)
    found = at(
        {"pump": (0, 1, 0)}, "part", fleet(), parts={"pump": PARTS["pump"]}
    )
    asked = 0.0
    for (base, systems), stock in zip(BASES.items(), (1, 0)):
        chance = repairmen(systems, time / 2000.0, stock)
        waits = np.maximum(np.arange(len(chance)) - stock, 0)
        asked += chance @ (systems - waits) / 2000.0
    assert found.depot_delay["pump"] == pytest.approx(600.0, rel=1e-12)
    assert found.depot_backorders["pump"] == pytest.approx(
        asked * (1 - r) * 600.0, rel=1e-11
    )


def test_a_pair_whose_places_stop_asking_by_hand():
    # Two systems of a pair, either pump enough: four places. With h of them
    # empty, drawn evenly, a system's two are both so with chance h (h - 1) /
    # 12.
    part = {
        "price": 1.0,
        "demand_rate": 0.02,
        "base_repair_time": 80.0,
        "nodes": ["a1", "a2"],
    }
    found = at({"a": (0, 1)}, "part", pair(), {"x": 2}, {"a": part})
    chance = repairmen(4, 0.8, 1)
    empty = np.maximum(np.arange(len(chance)) - 1, 0)
    assert found.availability == pytest.approx(
        1 - chance @ (empty * (empty - 1)) / 12, rel=1e-12
    )


# -- against chains solved in full -------------------------------------------


def settled(start, moves):
    """The long-run chances of a chain's states, found from ``start``;
    ``moves(state)`` gives the rate and the state of each move."""
    states, todo = {start: 0}, [start]
    rows = []
    while todo:
        state = todo.pop()
        for rate, to in moves(state):
            if to not in states:
                states[to] = len(states)
                todo.append(to)
            rows.append((states[state], states[to], rate))
    balance = np.zeros((len(states), len(states)))
    for a, b, rate in rows:
        balance[b, a] += rate
        balance[a, a] -= rate
    balance[0] = 1.0
    right = np.zeros(len(states))
    right[0] = 1.0
    return dict(zip(states, np.linalg.solve(balance, right)))


def one_base(systems, rate, depot, depot_time, own, ship):
    """The mean number waiting at one base behind a depot that repairs every
    part, each time exponential: the parts in repair there, and on their
    way."""

    def waiting(state):
        repair, coming = state
        return max(coming + max(repair - depot, 0) - own, 0)

    def moves(state):
        repair, coming = state
        asked = rate * (systems - waiting(state))
        if asked:
            yield asked, (repair + 1, coming + (repair < depot))
        if repair:
            yield repair / depot_time, (repair - 1, coming + (repair > depot))
        if coming:
            yield coming / ship, (repair, coming - 1)

    chances = settled((0, 0), moves)
    return sum(p * waiting(state) for state, p in chances.items())


def cases():
    """Twelve drawn bases behind a depot with a stock."""
    rng = np.random.default_rng(20261228)
    for _ in range(12):
        yield (
            int(rng.integers(2, 9)),
            float(0.01 * 10 ** rng.uniform(-0.7, 0.2)),
            int(rng.integers(1, 4)),
            float(rng.uniform(20, 90)),
            int(rng.integers(0, 3)),
            float(rng.uniform(5, 30)),
        )


def test_a_base_behind_a_depot_against_its_chain():
    # An approximation there, as the parts wait for one another at the
    # depot, as far off as the guide says; with the demand going on the
    # availability is up to 0.19 too low.
    slowed, full = [], []
    for systems, rate, depot, time, own, ship in cases():
        part = {
            "price": 1.0,
            "demand_rate": rate,
            "base_repair_fraction": 0.0,
            "depot_repair_time": time,
            "ship_time": ship,
        }
        right = 1 - one_base(systems, rate, depot, time, own, ship) / systems
        given = {"bases": {"x": systems}, "parts": {"a": part}}
        for found, waiting_demand in ((slowed, "part"), (full, "full")):
            up = at({"a": (depot, own)}, waiting_demand, **given)
            found.append(up.availability - right)
    assert np.abs(slowed).max() < 0.012
    assert np.abs(slowed).mean() < 0.0025
    assert min(full) < -0.15


def test_a_grounded_system_against_its_chain():
    # Two parts, both needed, each repaired at the base: a system that waits
    # asks for neither, so it waits for one alone.
    rng = np.random.default_rng(20261229)
    apart = []
    for _ in range(12):
        systems = int(rng.integers(1, 7))
        rates = 0.01 * 10 ** rng.uniform(-0.7, 0.2, 2)
        times, own = rng.uniform(10, 70, 2), rng.integers(0, 3, 2)

        def waiting(state):
            return sum(max(k - s, 0) for k, s in zip(state, own))

        def moves(state):
            for i in range(2):
                on = [int(i == j) for j in range(2)]
                asked = rates[i] * (systems - waiting(state))
                if asked:
                    yield asked, (state[0] + on[0], state[1] + on[1])
                if state[i]:
                    yield (
                        state[i] / times[i],
                        (state[0] - on[0], state[1] - on[1]),
                    )

        chances = settled((0, 0), moves)
        right = 1 - sum(p * waiting(s) for s, p in chances.items()) / systems
        parts = {
            name: {"price": 1.0, "demand_rate": rate, "base_repair_time": time}
            for name, rate, time in zip("ab", rates, times)
        }
        found = at(
            {"a": (0, int(own[0])), "b": (0, int(own[1]))},
            "system",
            bases={"x": systems},
            parts=parts,
        )
        apart.append(found.availability - right)
    assert np.abs(apart).max() < 0.0015


# -- against a simulated fleet -----------------------------------------------


def simulated(bases, parts, held, waiting_demand, seed, events=60000):
    """The mean number that wait at each base for each part, and its standard
    error, from one long run of a finite fleet in 20 pieces: every time
    exponential, the depot's orders sent first come first served."""
    rng = np.random.default_rng(seed)
    systems = np.array(list(bases.values()), float)
    names = list(parts)

    def of(key):
        return np.array([parts[name][key] for name in names], float)[:, None]

    asked, here = of("demand_rate"), of("base_repair_fraction")
    speeds = [
        np.broadcast_to(1 / of(key), (len(names), len(bases)))
        for key in ("base_repair_time", "ship_time")
    ]
    depot = [held[name][0] for name in names]
    own = np.array([held[name][1:] for name in names], float)
    shop = np.zeros(len(names))
    repair, coming = np.zeros_like(own), np.zeros_like(own)
    queues = [collections.deque() for _ in names]
    owed_by_depot = np.zeros_like(own)
    pieces = []
    spent, total = 0.0, np.zeros_like(own)
    for event in range(events + events // 10):
        if (
            event >= events // 10
            and (event - events // 10) % (events // 20) == 0
        ):
            if event > events // 10:
                pieces.append(total / spent)
            spent, total = 0.0, np.zeros_like(own)
        waits = np.maximum(repair + coming + owed_by_depot - own, 0)
        still = systems - (
            waits if waiting_demand == "part" else waits.sum(axis=0)
        )
        rates = np.concatenate(
            [
                (asked * still).ravel(),
                (repair * speeds[0]).ravel(),
                (coming * speeds[1]).ravel(),
                shop / of("depot_repair_time")[:, 0],
            ]
        )
        ends = np.cumsum(rates)
        stay = rng.exponential(1 / ends[-1])
        spent += stay
        total += stay * waits
        kind, which = divmod(
            int(np.searchsorted(ends, rng.random() * ends[-1], "right")),
            own.size,
        )
        i, base = (which, 0) if kind == 3 else divmod(which, len(bases))
        if kind == 1:
            repair[i, base] -= 1
        elif kind == 2:
            coming[i, base] -= 1
        elif kind == 3:
            shop[i] -= 1
            if queues[i]:
                first = queues[i].popleft()
                owed_by_depot[i, first] -= 1
                coming[i, first] += 1
            else:
                depot[i] += 1
        elif rng.random() < here[i, 0]:
            repair[i, base] += 1
        else:
            shop[i] += 1
            if depot[i]:
                depot[i] -= 1
                coming[i, base] += 1
            else:
                queues[i].append(base)
                owed_by_depot[i, base] += 1
    pieces.append(total / spent)
    pieces = np.array(pieces)
    return pieces.mean(axis=0), pieces.std(axis=0, ddof=1) / math.sqrt(
        len(pieces)
    )


def drawn_fleets(waiting_demand):
    """Ten fleets of two bases, with one part or two."""
    rng = np.random.default_rng(20261230)
    for seed in range(10):
        bases = {"x": int(rng.integers(2, 9)), "y": int(rng.integers(2, 9))}
        parts, held = {}, {}
        for name in "ab"[: 1 if waiting_demand == "part" else 2]:
            parts[name] = {
                "price": 1.0,
                "demand_rate": float(0.01 * 10 ** rng.uniform(-0.6, 0.1)),
                "base_repair_fraction": float(rng.choice([0.0, 0.3])),
                "base_repair_time": float(rng.uniform(5, 40)),
                "depot_repair_time": float(rng.uniform(20, 80)),
                "ship_time": float(rng.uniform(5, 30)),
            }
            held[name] = tuple(int(n) for n in rng.integers(0, 3, 3))
        yield seed, bases, parts, held


@pytest.mark.parametrize("waiting_demand", SLOWED)
def test_a_simulated_fleet(waiting_demand):
    # Each base's availability within 5 standard errors of the simulated
    # one and what the approximation is off by behind a depot (above).
    apart, going_on = [], []
    for seed, bases, parts, held in drawn_fleets(waiting_demand):
        means, errors = simulated(bases, parts, held, waiting_demand, seed)
        found = at(held, waiting_demand, bases=bases, parts=parts)
        full = at(held, "full", bases=bases, parts=parts)
        for j, (base, systems) in enumerate(bases.items()):
            share = means[:, j] / systems
            right = (
                1 - share.sum()
                if waiting_demand == "system"
                else math.prod(1 - share)
            )
            error = errors[:, j].sum() / systems
            up = found.base_availability[base]
            apart.append(up - right)
            going_on.append(full.base_availability[base] - right)
            assert abs(up - right) < 5 * error + 0.012
    assert np.abs(apart).mean() < 0.004
    assert min(going_on) < -0.2


# -- the use case, and what it takes -----------------------------------------


def test_the_use_case_s_stock():
    held = {"pump": (4, 2, 1), "valve": (2, 1, 1), "controller": (4, 1, 1)}
    ups = {
        said: at(held, said, fleet()).availability
        for said in _echelons.WAITING_DEMANDS
    }
    assert ups["full"] == pytest.approx(0.95778, abs=5e-6)
    assert ups["part"] == pytest.approx(0.96175, abs=5e-6)
    assert ups["system"] == pytest.approx(0.96483, abs=5e-6)
    spends = [
        fleet()
        .spares_allocation(
            BASES, PARTS, target_availability=0.95, waiting_demand=said
        )
        .spend
        for said in _echelons.WAITING_DEMANDS
    ]
    assert spends == [246000.0, 246000.0, 218000.0]


def test_the_demand_goes_on_unless_it_is_asked_for():
    plain = fleet().spares_front(BASES, PARTS, budget=100000.0)
    again = fleet().spares_front(
        BASES, PARTS, budget=100000.0, waiting_demand="full"
    )
    assert [p.to_dict() for p in plain] == [p.to_dict() for p in again]
    assert set(plain[0].models.values()) == {"vari-metric"}


@pytest.mark.parametrize("waiting_demand", SLOWED)
def test_with_enough_held_nothing_waits(waiting_demand):
    held = {name: (12, 9, 9) for name in PARTS}
    full = at(held, "full", fleet())
    slowed = at(held, waiting_demand, fleet())
    assert slowed.backorders == pytest.approx(full.backorders, rel=1e-3)
    assert slowed.backorders < full.backorders
    for base in BASES:
        for name in PARTS:
            assert slowed.depot_delay[name] == pytest.approx(
                full.depot_delay[name], rel=1e-3
            )
    assert slowed.models["pump"] == "vari-metric, waiting demand slowed"


@pytest.mark.parametrize("waiting_demand", SLOWED)
def test_a_front_is_its_stocks_valued(waiting_demand):
    front = fleet().spares_front(
        BASES, PARTS, budget=120000.0, waiting_demand=waiting_demand
    )
    ups = [point.availability for point in front]
    assert len(front) > 8
    assert ups == sorted(ups)
    for point in front[::4]:
        again = fleet().spares_allocation(
            BASES,
            PARTS,
            depot_stock=point.depot_stock,
            base_stock=point.base_stock,
            waiting_demand=waiting_demand,
        )
        assert again.availability == pytest.approx(
            point.availability, rel=1e-10
        )


def test_a_base_that_waits_for_nearly_everything():
    # Far more owed than there are systems, a base that asks for nothing,
    # and one never sent a part to speak of: no base has more waiting than
    # it has systems.
    slow = {"price": 1.0, "demand_rate": 1.0, "base_repair_time": 5000.0}
    parts = {"a": slow, "b": {**slow, "demand_factor": {"x": 0.5, "y": 0.0}}}
    for waiting_demand in SLOWED:
        found = at(
            {"a": (0, 1, 0), "b": (0, 0, 2)},
            waiting_demand,
            bases={"x": 3, "y": 1},
            parts=parts,
        )
        assert 0.0 < found.base_availability["x"] < 0.001
        assert found.base_backorders["y"]["b"] == 0.0
        assert found.base_availability["y"] == pytest.approx(1 / 5001)
        assert sum(found.base_backorders["x"].values()) < (
            3 if waiting_demand == "system" else 6
        )


@pytest.mark.parametrize("unit", [1 / 24.0, 1e6])
@pytest.mark.parametrize("waiting_demand", SLOWED)
def test_another_unit_of_time(waiting_demand, unit):
    def value(unit):
        parts = {
            name: {
                **{
                    key: value * unit if key.endswith("_time") else value
                    for key, value in part.items()
                    if key != "nodes"
                },
                "demand_rate": RATES[name] / unit,
            }
            for name, part in PARTS.items()
        }
        held = {"pump": (2, 1, 0), "valve": (1, 0, 0), "controller": (1, 1, 1)}
        return at(held, waiting_demand, parts=parts).availability

    assert value(unit) == pytest.approx(value(1.0), rel=1e-10)


def test_what_it_does_not_take():
    rbd = fleet()
    with pytest.raises(ValueError, match="waiting_demand must be"):
        rbd.spares_front(BASES, PARTS, budget=1.0, waiting_demand="none")
    seal = {"price": 1.0, "share": 0.5, "base_repair_time": 1.0}
    seal |= {"depot_repair_time": 1.0, "ship_time": 1.0}
    for more, options in (
        ({"modules": {"seal": seal}}, {}),
        ({"emergency_time": 24.0}, {}),
        ({"transfer_time": 8.0}, {"pools": [["north", "south"]]}),
        ({}, {"cannibalise": True}),
    ):
        for waiting_demand in SLOWED:
            with pytest.raises(NotImplementedError, match="waiting_demand"):
                rbd.spares_front(
                    BASES,
                    {**PARTS, "pump": {**PARTS["pump"], **more}},
                    budget=1.0,
                    waiting_demand=waiting_demand,
                    **options,
                )
    part = {"price": 1.0, "nodes": ["a1", "a2"], "base_repair_time": 9.0}
    with pytest.raises(NotImplementedError, match="needs every part"):
        pair().spares_front(
            {"x": 2}, {"a": part}, budget=1.0, waiting_demand="system"
        )


def test_one_part_s_front_against_every_stock():
    # A spare at a time to the base where it leaves the fewest waiting, for
    # each stock at the depot: here the best of every stock.
    rng = np.random.default_rng(20261231)
    for _ in range(4):
        bases = {"x": int(rng.integers(1, 6)), "y": int(rng.integers(1, 6))}
        part = {
            "price": 1.0,
            "demand_rate": 0.01,
            "base_repair_fraction": 0.2,
            "base_repair_time": float(rng.uniform(5, 40)),
            "depot_repair_time": float(rng.uniform(20, 80)),
            "ship_time": float(rng.uniform(5, 30)),
        }
        rbd = series({"a": E([1e-3])})
        front = rbd.spares_front(
            bases, {"a": part}, budget=5.0, waiting_demand="part"
        )
        least = {}
        for depot in range(6):
            for x in range(6 - depot):
                for y in range(6 - depot - x):
                    held = {"a": (depot, x, y)}
                    waits = at(
                        held, "part", rbd, bases, {"a": part}
                    ).backorders
                    spend = depot + x + y
                    least[spend] = min(waits, least.get(spend, math.inf))
        assert len(front) >= 4
        for point in front:
            assert point.backorders == pytest.approx(
                least[point.spend], rel=1e-10
            )
