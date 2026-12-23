"""Emergency orders: one shelf's (``spares_stock``) against a Markov chain
that keeps every order's own stage and against the shelf played out demand
by demand, and those of bases behind a depot (``spares_front``) against
the published method's own numbers and its equations written out."""

import itertools
import math
from collections import deque

import numpy as np
import pytest
import surpyval as surv

from repyability import MarkovComponent, RepairableRBD
from repyability.rbd import _echelons, _shelves, _supply

E = surv.Exponential.from_params


def pump(rate=1 / 8000, repair="instant", life=None):
    return RepairableRBD(
        [("s", "pump"), ("pump", "t")],
        {
            "pump": {
                "reliability": E([rate]) if life is None else life,
                "repairability": repair,
            }
        },
    )


# -- one shelf ---------------------------------------------------------------


def staged(units, rate, stock, lead, urgent, stages):
    """The fill rate, the chance an order is an emergency, the time out of
    stock and the emergency orders per unit time, from the chain of every
    order's stage: an ordinary order takes ``stages[0]`` exponential
    stages of mean ``(lead - urgent) / stages[0]`` and then ``stages[1]``
    of mean ``urgent / stages[1]``, an emergency only the second kind."""
    first, second = stages
    speed = [first / (lead - urgent)] * first + [second / urgent] * second

    def demand(on_order):
        return rate * (units - max(on_order - stock, 0))

    start = (0,) * len(speed)
    index, moves, todo = {start: 0}, [], deque([start])
    while todo:
        state = todo.popleft()
        after = []
        if demand(sum(state)) > 0:
            placed = 0 if sum(state[:first]) < stock else first
            grown = list(state)
            grown[placed] += 1
            after.append((tuple(grown), demand(sum(state))))
        for stage, orders in enumerate(state):
            if orders:
                moved = list(state)
                moved[stage] -= 1
                if stage + 1 < len(speed):
                    moved[stage + 1] += 1
                after.append((tuple(moved), orders * speed[stage]))
        for found, flow in after:
            if found not in index:
                index[found] = len(index)
                todo.append(found)
            moves.append((index[state], index[found], flow))
    rates = np.zeros((len(index), len(index)))
    for i, j, flow in moves:
        rates[i, j] += flow
        rates[i, i] -= flow
    rates[:, 0] = 1.0
    chance = np.linalg.solve(rates.T, np.eye(len(index))[0])
    states = np.array(list(index))
    on_order, late = states.sum(axis=1), states[:, :first].sum(axis=1)
    placed = chance * np.array([demand(k) for k in on_order])
    return (
        placed[on_order < stock].sum() / placed.sum(),
        placed[late == stock].sum() / placed.sum(),
        chance[on_order >= stock].sum(),
        placed[late == stock].sum(),
    )


@pytest.mark.parametrize(
    "units, stock, lead, urgent, stages",
    [
        (4, 0, 2160.0, 72.0, (2, 2)),
        (4, 1, 2160.0, 72.0, (3, 2)),
        (4, 2, 2160.0, 72.0, (2, 3)),
        (4, 3, 2160.0, 720.0, (2, 1)),
        (2, 2, 30_000.0, 9_000.0, (1, 4)),
        (1, 1, 20_000.0, 15_000.0, (3, 3)),
    ],
)
def test_one_shelf_against_every_order_s_own_stage(
    units, stock, lead, urgent, stages
):
    # The chance of each state does not depend on how the times are
    # distributed, so the chain's stages stand for the fixed times.
    found = pump().spares_stock(
        lead, fill_rate=0.01, fleet=units, emergency_time=urgent
    )["pump"]
    fill, share, out, rate = staged(
        units, 1 / 8000, stock, lead, urgent, stages
    )
    assert found.fill_rate_for(stock) == pytest.approx(fill, rel=1e-9)
    assert found.emergency_probability_for(stock) == pytest.approx(
        share, rel=1e-9
    )
    assert found.stockout_probability_for(stock) == pytest.approx(
        out, rel=1e-9
    )
    assert found.emergency_rate_for(stock) == pytest.approx(rate, rel=1e-9)


def test_a_part_had_at_once_is_a_loss_system():
    # An emergency order that takes no time leaves every unit up, so the
    # demand never slows: Erlang's loss formula, however few the units
    # (0.1101 for 5 spares and 3 on order on average, were none refused).
    units, rate, lead = 6, 1 / 8000, 2160.0
    found = pump().spares_stock(
        lead, fill_rate=0.5, fleet=units, emergency_time=0.0
    )["pump"]
    for stock in range(4):
        load = units * rate * lead
        weight = [load**k / math.factorial(k) for k in range(stock + 1)]
        lost = weight[-1] / sum(weight)
        assert found.emergency_probability_for(stock) == pytest.approx(
            lost, rel=1e-12
        )
        assert found.fill_rate_for(stock) == pytest.approx(
            1.0 - lost, abs=1e-12
        )
    many = pump(3e-6).spares_stock(
        1000.0, fill_rate=0.5, fleet=1000, emergency_time=0.0
    )["pump"]
    assert many.emergency_probability_for(5) == pytest.approx(
        2.025 / 18.4, rel=1e-9
    )


def test_with_nothing_held_every_order_is_an_emergency():
    found = pump().spares_stock(
        2160.0,
        stockout_probability=0.999999,
        fleet=4,
        emergency_time=72.0,
        emergency_cost=6500.0,
    )["pump"]
    assert found.emergency_probability_for(0) == 1.0
    # Each unit up for its life and then waiting for the emergency time.
    assert found.emergency_rate_for(0) == pytest.approx(
        4 / (8000 + 72), rel=1e-12
    )
    assert found.on_order_for(0).sum() == pytest.approx(1.0, rel=1e-12)


def test_the_result_says_what_the_emergencies_cost():
    # The numbers worked out by hand for UC-140.
    found = pump().spares_stock(
        2160.0,
        fill_rate=0.7,
        fleet=4,
        emergency_time=72.0,
        emergency_cost=6500.0,
    )["pump"]
    assert found.stock == 2
    assert found.exact and found.method == "exact"
    assert found.fill_rate == pytest.approx(0.7765357032, rel=1e-9)
    assert found.stockout_probability == pytest.approx(0.2249725043, rel=1e-9)
    assert found.emergency_probability == pytest.approx(0.2089982231, rel=1e-9)
    assert 8760 * found.emergency_rate == pytest.approx(0.9136, abs=5e-5)
    assert found.emergency_cost_rate == 6500.0 * found.emergency_rate
    # A unit waits less than for the next ordinary order, so the shelf is
    # asked more often than without emergencies, and is out less.
    plain = pump().spares_stock(2160.0, fill_rate=0.7, fleet=4)["pump"]
    assert plain.stockout_probability > found.stockout_probability
    assert plain.emergency_probability is None
    assert plain.emergency_rate_for(2) == 0.0
    assert plain.emergency_probability_for(2) == 0.0


def test_a_small_stock_against_a_long_lead_time_keeps_its_digits():
    # 5,000 on order on average were the demand to go on: exp(-5000) is
    # below what a float holds.
    found = pump(1e-3).spares_stock(
        5000.0,
        stockout_probability=0.999999,
        fleet=1000,
        emergency_time=10.0,
    )["pump"]
    stock, load = 3, 1000 * 1e-3 * 4990.0
    fill = found.fill_rate_for(stock)
    assert 0.0 < fill < 1e-2
    # All but the few met from the shelf are emergencies or wait for the
    # last hours of an ordinary order.
    assert found.emergency_probability_for(stock) == pytest.approx(
        1.0 - stock / load, abs=2e-5
    )


def test_a_sub_system_s_components_send_for_emergencies_too():
    inner = pump()
    rbd = RepairableRBD([("s", "skid"), ("skid", "t")], {"skid": inner})
    given = dict(fill_rate=0.7, emergency_time=72.0, emergency_cost=10.0)
    nested = rbd.spares_stock(2160.0, **given)["skid", "pump"]
    alone = inner.spares_stock(2160.0, **given)["pump"]
    assert nested.emergency_rate == alone.emergency_rate
    assert nested.emergency_cost_rate == alone.emergency_cost_rate


# -- the shelf played out ----------------------------------------------------


@pytest.mark.parametrize("stock", [0, 1, 3])
def test_the_shelf_takes_the_first_spare_free_or_sends_for_one(stock):
    # Against a list of every spare free: when it is, taken or not.
    rng = np.random.default_rng(stock)
    lead, urgent = 10.0, 2.5
    shelf = _shelves._Stock(_shelves.shelf(stock, lead, emergency_time=urgent))
    free = [0.0] * stock
    outstanding, waits, emergencies = [], [], 0
    times = np.cumsum(rng.exponential(2.0, 300))
    for t in times:
        first = min(free, default=math.inf)
        if max(first, t) > t + urgent:
            ready = t + urgent
            outstanding.append((t, ready))
            emergencies += 1
        else:
            free.remove(first)
            ready = max(first, t)
            free.append(t + lead)
            outstanding.append((t, t + lead))
        waits.append(ready - t)
        assert shelf.take(t) == ready
    assert shelf.waits == waits
    assert shelf.emergencies == emergencies
    if stock:
        assert 0 < emergencies < len(times)
    end = float(times[-1]) + 1.0
    # The shelf is empty while the stock or more are on order.
    grid = np.linspace(0.0, end, 200_001)[:-1]
    on_order = sum((a <= grid) & (grid < b) for a, b in outstanding)
    record = _shelves._out_of_stock(shelf, end)
    assert record == pytest.approx((on_order >= stock).mean() * end, abs=0.1)


def test_the_simulated_shelf_against_the_long_run():
    given = dict(
        fill_rate=0.7, fleet=4, emergency_time=72.0, emergency_cost=6500.0
    )
    exact = pump().spares_stock(2160.0, **given)["pump"]
    years = 40
    runs = pump().spares_stock(
        2160.0,
        method="simulate",
        horizon=8760.0 * years,
        mc_samples=600,
        seed=1,
        **given,
    )["pump"]
    assert runs.stock == exact.stock == 2
    apart = runs.emergency_probability - exact.emergency_probability
    assert abs(apart) < 4 * runs.emergency_probability_se
    # From new, with a full shelf: a little under the long run's.
    expected = 8760 * years * exact.emergency_rate
    assert abs(runs.mean_emergencies - expected) < (
        4 * runs.mean_emergencies_se + 0.5
    )
    assert runs.mean_emergency_cost == 6500.0 * runs.mean_emergencies
    assert set(runs.by_stock) == {0, 1, 2}
    assert runs.by_stock[0]["emergency_probability"] == 1.0
    assert runs.by_stock[0]["emergency_probability_se"] == 0.0


def test_an_emergency_never_sent_for_changes_no_run():
    given = dict(
        stockout_probability=1e-9,
        method="simulate",
        horizon=40_000.0,
        mc_samples=50,
        seed=3,
    )
    rbd = pump(
        life=surv.Weibull.from_params([8000.0, 3.0]), repair=E([1 / 24])
    )
    plain = rbd.spares_stock(2160.0, **given)["pump"]
    urgent = rbd.spares_stock(2160.0, emergency_time=100.0, **given)["pump"]
    assert plain.mean_emergencies is None
    assert "mean_emergencies" not in plain.by_stock[0]
    none_sent = [
        stock
        for stock, values in urgent.by_stock.items()
        if values["mean_emergencies"] == 0.0
    ]
    assert none_sent and urgent.by_stock[1]["mean_emergencies"] > 0.0
    for stock in none_sent:
        for key, value in plain.by_stock[stock].items():
            assert urgent.by_stock[stock][key] == value


# -- what one shelf refuses --------------------------------------------------


def test_one_shelf_refuses_what_it_cannot_work_out():
    given = dict(fill_rate=0.7, emergency_time=72.0)
    for rbd in (
        pump(repair=E([0.1])),
        pump(life=surv.Weibull.from_params([8000.0, 2.0])),
    ):
        with pytest.raises(NotImplementedError, match="method='simulate'"):
            rbd.spares_stock(2160.0, **given)
    two = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {
            name: {"reliability": E([rate]), "repairability": "instant"}
            for name, rate in (("a", 1e-3), ("b", 2e-3))
        },
    )
    with pytest.raises(NotImplementedError, match="share a shelf"):
        two.spares_stock(
            100.0, parts={"p": ["a", "b"]}, **{**given, "emergency_time": 9.0}
        )


def test_one_shelf_that_no_simulation_runs_says_what_to_do_instead():
    """A Markov component draws on no simulated shelf, so the refusal does
    not send the reader to one."""
    states = MarkovComponent(
        ["up", "down"], {("up", "down"): 1e-3, ("down", "up"): 0.1}, up=["up"]
    )
    rbd = RepairableRBD([("s", "a"), ("a", "t")], {"a": states})
    assert rbd.spares_stock(100.0, fill_rate=0.7)["a"].stock == 1
    with pytest.raises(NotImplementedError, match="as a state") as refusal:
        rbd.spares_stock(100.0, fill_rate=0.7, emergency_time=9.0)
    assert "simulate'" not in str(refusal.value)


@pytest.mark.parametrize(
    "given, message",
    [
        ({"emergency_cost": 5.0}, "give the emergency_time"),
        ({"emergency_time": 2160.0}, "less than the lead time"),
        ({"emergency_time": -1.0}, "at least 0"),
        ({"emergency_time": "soon"}, "must be a number"),
        ({"emergency_time": True}, "must be a number"),
        ({"emergency_time": 9.0, "emergency_cost": -1.0}, "emergency_cost"),
        (
            {"emergency_time": 9.0, "emergency_cost": math.inf},
            "emergency_cost",
        ),
    ],
)
@pytest.mark.parametrize("method", ["exact", "simulate"])
def test_one_shelf_s_inputs_are_checked(given, message, method):
    more = {} if method == "exact" else {"horizon": 1e4, "mc_samples": 2}
    with pytest.raises(ValueError, match=message):
        pump().spares_stock(
            2160.0, fill_rate=0.7, method=method, **more, **given
        )


# -- bases and a depot -------------------------------------------------------

#: Rows of Table 3 of Özkan, van Houtum and Serin (2015), pp. 161-162:
#: the bases, each one's failures a day, the days of a depot repair and
#: of an order, the depot's and each base's stock, and their method's
#: (M2's) shares of the demands met from the shelf, by the depot's
#: emergency orders and by those from outside.
PUBLISHED = [
    (2, 0.01, 5, 3, 1, 1, 0.9686, 0.0264, 0.0050),
    (2, 0.04, 20, 3, 3, 1, 0.8595, 0.0855, 0.0550),
    (2, 0.1, 5, 3, 2, 1, 0.7445, 0.1744, 0.0812),
    (2, 0.1, 20, 3, 1, 1, 0.4741, 0.0206, 0.5053),
    (4, 0.04, 20, 3, 3, 1, 0.7853, 0.0477, 0.1670),
    (4, 0.1, 5, 3, 2, 1, 0.7094, 0.1082, 0.1825),
    (4, 0.1, 20, 3, 6, 3, 0.9557, 0.0007, 0.0436),
    (10, 0.04, 20, 3, 10, 1, 0.8671, 0.0807, 0.0521),
    (10, 0.1, 20, 3, 25, 2, 0.9608, 0.0286, 0.0106),
    (20, 0.1, 5, 3, 10, 1, 0.7480, 0.1350, 0.1170),
    (20, 0.1, 20, 3, 40, 1, 0.7457, 0.1613, 0.0930),
    (20, 0.1, 20, 3, 40, 2, 0.9464, 0.0181, 0.0355),
]


def a_part(demand, fraction, base, depot, ship, urgent, nearer=None):
    bases = len(demand)
    return _echelons._Part(
        "p",
        1.0,
        1,
        np.asarray(demand, float),
        np.full(bases, fraction),
        np.full(bases, base),
        depot,
        np.full(bases, ship),
        (),
        (urgent, 0.0),
        None if nearer is None else (nearer, 0.0),
    )


@pytest.mark.parametrize("row", PUBLISHED)
def test_the_published_shares(row):
    bases, rate, depot, ship, held, each, *shares = row
    part = a_part([rate] * bases, 0.0, 0.0, depot, ship, 1.0, 0.5)
    met = _supply.met(part, held, (each,) * bases)
    for way, right in zip(("shelf", "depot", "outside"), shares):
        found = met.shares[way]
        assert found == pytest.approx(np.full(bases, right), abs=5.1e-5)
    waiting = rate * (0.5 * met.shares["depot"] + 1.0 * met.shares["outside"])
    assert met.short == pytest.approx(waiting, rel=1e-12)


def by_hand(demand, fraction, base, depot, ship, urgent, nearer, held, each):
    """The method's equations by substitution, from no wait at the depot:
    each base's fill rate, its shares met by the depot's and by outside
    emergency orders, and the wait."""

    def lost(stock, load):
        weight = [load**k / math.factorial(k) for k in range(stock + 1)]
        return weight[-1] / sum(weight)

    def empty(wait):
        mean = fraction * base + (1 - fraction) * (ship + wait)
        return [lost(s, m * mean) for s, m in zip(each, demand)]

    wait = 0.0
    for _ in range(10_000):
        out = empty(wait)
        low = sum(
            m * (1 - fraction) * (1 - gone) for m, gone in zip(demand, out)
        )
        high = low
        if nearer is not None:
            high += sum(m * gone for m, gone in zip(demand, out))
        weight = [1.0]
        for k in range(1, held + sum(each) + 1):
            flow = high if k <= held else low
            weight.append(weight[-1] * flow * depot / k)
        owed = sum((k - held) * w for k, w in enumerate(weight) if k > held)
        then = owed / sum(weight) / low if low else 0.0
        if abs(then - wait) < 1e-14 * depot:
            break
        wait = then
    ready = sum(weight[:held]) / sum(weight)
    near = [ready * gone if nearer is not None else 0.0 for gone in empty(0)]
    far = [gone - some for gone, some in zip(out, near)]
    return [1 - gone for gone in out], near, far, wait


@pytest.mark.parametrize("nearer", [None, 10.0])
@pytest.mark.parametrize(
    "fraction, held, each",
    [
        (0.3, 2, (2, 1)),
        (0.3, 0, (1, 0)),
        (0.6, 4, (3, 3)),
        (0.0, 3, (0, 0)),
        (0.0, 1, (2, 5)),
    ],
)
def test_bases_that_repair_some_against_the_equations_by_hand(
    nearer, fraction, held, each
):
    demand = [12 / 2000, 8 / 2000]
    given = (demand, fraction, 48.0, 600.0, 72.0, 24.0, nearer)
    met = _supply.met(a_part(*given), held, each)
    fill, near, far, wait = by_hand(*given, held, each)
    assert met.shares["shelf"] == pytest.approx(fill, rel=1e-10, abs=1e-14)
    assert met.shares["depot"] == pytest.approx(near, rel=1e-9, abs=1e-14)
    assert met.shares["outside"] == pytest.approx(far, rel=1e-9, abs=1e-14)
    assert met.delay == pytest.approx(wait, rel=1e-9, abs=1e-12)


PUMP = {
    "price": 12_000.0,
    "demand_rate": 5e-4,
    "base_repair_fraction": 0.3,
    "base_repair_time": 48.0,
    "depot_repair_time": 600.0,
    "ship_time": 72.0,
    "emergency_time": 24.0,
    "emergency_cost": 5000.0,
}
BASES = {"north": 12, "south": 8}


def test_the_front_with_emergency_orders():
    front = pump().spares_front(BASES, {"pump": PUMP}, budget=60_000.0)
    first, last = front[0], front[-1]
    # Nothing held: every failure is an emergency.
    assert first.supply_cost_rate == pytest.approx(5000 * 20 * 5e-4)
    assert first.backorders == pytest.approx(20 * 5e-4 * 24.0)
    # UC-140's stock, worked out by hand.
    assert last.depot_stock == {"pump": 2}
    assert last.base_stock == {"north": {"pump": 2}, "south": {"pump": 1}}
    assert last.base_backorders["north"]["pump"] == pytest.approx(
        0.034316996793928974, rel=1e-9
    )
    assert last.base_backorders["south"]["pump"] == pytest.approx(
        0.04193669359241817, rel=1e-9
    )
    assert last.depot_delay["pump"] == pytest.approx(184.46287739, rel=1e-9)
    assert last.depot_backorders["pump"] == pytest.approx(
        0.8809825334823471, rel=1e-9
    )
    assert last.models == {"pump": "emergency orders"}
    for base, systems in BASES.items():
        met = last.met_from[base]["pump"]
        assert sum(met.values()) == pytest.approx(1.0, rel=1e-12)
        rate = systems * 5e-4 * (met["depot"] + met["outside"])
        assert last.emergency_rate[base]["pump"] == pytest.approx(rate)
        waiting = last.base_backorders[base]["pump"]
        assert last.base_availability[base] == pytest.approx(
            1 - waiting / systems, rel=1e-12
        )
    total = sum(r["pump"] for r in last.emergency_rate.values())
    assert last.supply_cost_rate == pytest.approx(5000 * total)
    for before, after in zip(front, front[1:]):
        assert after.backorders < before.backorders
        assert after.supply_cost_rate < before.supply_cost_rate


def test_depot_emergencies_cost_their_own_price():
    part = {
        **PUMP,
        "depot_emergency_time": 10.0,
        "depot_emergency_cost": 800.0,
    }
    point = pump().spares_front(BASES, {"pump": part}, budget=84_000.0)[-1]
    cost = 0.0
    for base, systems in BASES.items():
        met = point.met_from[base]["pump"]
        assert met["depot"] > 0.0
        cost += systems * 5e-4 * (800 * met["depot"] + 5000 * met["outside"])
        assert point.emergency_rate[base]["pump"] == pytest.approx(
            systems * 5e-4 * (1.0 - met["shelf"]), rel=1e-12
        )
        assert point.base_backorders[base]["pump"] == pytest.approx(
            systems * 5e-4 * (10 * met["depot"] + 24 * met["outside"])
        )
    assert point.supply_cost_rate == pytest.approx(cost, rel=1e-12)


def test_with_no_depot_each_base_is_on_its_own():
    # Every failure repaired at its base: Erlang's loss formula at each.
    part = {
        "price": 100.0,
        "demand_rate": 0.01,
        "base_repair_time": 50.0,
        "emergency_time": 5.0,
    }
    front = pump().spares_front(BASES, {"pump": part}, budget=700.0)
    for point in front:
        assert point.depot_stock == {"pump": 0}
        for base, systems in BASES.items():
            load = systems * 0.01 * 50.0
            held = point.base_stock[base]["pump"]
            weight = [load**k / math.factorial(k) for k in range(held + 1)]
            assert point.base_backorders[base]["pump"] == pytest.approx(
                systems * 0.01 * 5.0 * weight[-1] / sum(weight), rel=1e-12
            )


@pytest.mark.parametrize("case", range(8))
def test_every_count_s_split_is_the_best_there_is(case):
    rng = np.random.default_rng(100 + case)
    bases = int(rng.integers(2, 4))
    part = a_part(
        10 ** rng.uniform(-3, -0.5, bases),
        float(rng.choice([0.0, 0.5])),
        *(float(t) for t in rng.uniform([2, 5, 2], [10, 60, 10])),
        float(rng.uniform(0.2, 1.9)),
        float(rng.uniform(0.1, 1.0)) if case % 2 else None,
    )
    curve = _echelons._curve(part, "vari-metric")
    assert isinstance(curve, _echelons._Joint)
    for count in range(5):
        least = min(
            math.fsum(_supply.met(part, count - sum(each), each).short)
            for each in itertools.product(range(count + 1), repeat=bases)
            if sum(each) <= count
        )
        assert curve.counts[count].loss == pytest.approx(least, rel=1e-9)


def test_a_pair_s_holes_are_drawn_from_those_waiting():
    # Two pumps, either enough: a system is down with both missing. The
    # number waiting is taken as Poisson, and drawn evenly over the
    # base's places.
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {
            name: {"reliability": E([5e-3]), "repairability": "instant"}
            for name in "ab"
        },
    )
    part = {
        "price": 1.0,
        "nodes": ["a", "b"],
        "base_repair_time": 400.0,
        "emergency_time": 100.0,
    }
    front = rbd.spares_front({"x": 3}, {"p": part}, budget=3.0)
    assert front[0].objective == "availability"
    for point in front:
        mean = point.base_backorders["x"]["p"]
        up = 0.0
        for waiting in range(60):
            chance = math.exp(-mean) * mean**waiting / math.factorial(waiting)
            holes = min(waiting, 6)
            both = holes * (holes - 1) / (6 * 5)
            up += chance * (1.0 - both)
        assert point.availability == pytest.approx(up, rel=1e-9)
    assert front[-1].availability > front[0].availability


@pytest.mark.parametrize(
    "more, message",
    [
        ({"emergency_time": None}, "give its emergency_time"),
        (
            {
                "emergency_time": None,
                "emergency_cost": None,
                "depot_emergency_time": 9.0,
            },
            "beside its 'depot_emergency_time'",
        ),
        ({"depot_emergency_cost": 9.0}, "give its depot_emergency_time"),
        ({"emergency_time": 100.0}, "less than the 64.8 that base 'north'"),
        ({"emergency_time": -1.0}, "at least 0"),
        ({"emergency_cost": "free"}, "emergency_cost must be a number"),
        (
            {"depot_emergency_time": 70.0},
            "depot_emergency_time must be less than",
        ),
        (
            {"base_repair_fraction": 1.0, "depot_emergency_time": 9.0},
            "for a part the depot repairs",
        ),
    ],
)
def test_the_spec_s_emergency_orders_are_checked(more, message):
    part = {k: v for k, v in {**PUMP, **more}.items() if v is not None}
    with pytest.raises(ValueError, match=message):
        pump().spares_front(BASES, {"pump": part}, budget=1.0)
