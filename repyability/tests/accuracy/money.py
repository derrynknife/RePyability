"""Money: what a system costs over time and in the long run, what it is
worth now, what the runs of a simulation say of it, and what one unit earns
on a schedule.

A system's right answers are its chain's counts (``chain.Chain``), each
failure, task and hour down at its price where the guide says it is
charged. To discount them, every state also loses its probability at the
discount rate, which weighs whatever is counted at a time ``t`` by
``exp(-rate * t)``. A single unit's come from its renewals (``lives``).
"""

import copy
import functools
import itertools
import math
from dataclasses import dataclass, replace
from typing import Dict

import numpy as np
import surpyval as surv
from scipy import linalg, stats

from repyability import (
    PerfectReliability,
    RepairableRBD,
    ValueSchedule,
    best_switch_time,
    operating_schedule_value,
)
from repyability.maintenance import AgePolicy, Inspection, Prices, UnitPlan
from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.lives import (
    Life,
    a_life,
    drawn_again,
    few_digits,
    halved,
    least,
    replacements,
)
from repyability.tests.accuracy.repairable import SHAPES, a_time
from repyability.tests.accuracy.single_parts import (
    a_rate,
    ahead,
    eac,
    hidden,
    prices,
)
from repyability.tests.accuracy.standard import Answer, drawn, problem
from repyability.tests.accuracy.systems import System, Unit
from repyability.tests.accuracy.unrepaired import slopes_beside

HOW = (
    "every state followed (chain.Chain), each cost charged where the guide "
    "charges it"
)

#: How many runs a simulated value is given.
RUNS = 1000
#: What each category of a unit's costs is counted by, and the name of its
#: price.
CHARGED = {
    "repair": ("corrective", "repair_cost"),
    "replace": ("corrective", "replace_cost"),
    "preventive": ("preventive", "preventive"),
    "inspection": ("inspections", "inspection"),
    "component_downtime": ("downtime", "downtime_cost"),
}


def worth(chain: Chain, rate: float) -> Chain:
    """``chain`` with whatever it counts at a time ``t`` weighed by
    ``exp(-rate * t)``."""
    found = copy.copy(chain)
    states = range(len(chain.states))
    found.rates = chain.rates.copy()
    found.rates[states, states] -= rate
    found._powers = []
    return found


@dataclass
class Priced:
    """A system, each of its units' prices by name, and what an hour of the
    system down loses."""

    system: System
    prices: Dict[str, Dict[str, float]]
    lost: float

    def rbd(self) -> RepairableRBD:
        nodes: dict = {vote: PerfectReliability for vote in self.system.votes}
        for name, unit in self.system.units.items():
            spec = unit.spec(self.system.step)
            for price, amount in self.prices[name].items():
                if price in ("preventive", "inspection"):
                    if price in spec:
                        spec[price]["cost"] = amount
                else:
                    spec[price] = amount
            nodes[name] = spec
        return RepairableRBD(
            self.system.edges,
            nodes,
            k=self.system.votes,
            downtime_cost_rate=self.lost,
        )

    @property
    def bought(self) -> float:
        return sum(own["acquisition_cost"] for own in self.prices.values())

    def bill(self, count) -> dict:
        """What each unit has cost in each category: its price, by
        ``count(category, unit)`` of the name of what is counted."""
        found = {
            (category, unit): own[price] * count(category, unit)((unit, name))
            for unit, own in self.prices.items()
            for category, (name, price) in CHARGED.items()
        }
        key = "system_downtime", None
        found[key] = self.lost * count(*key)("downtime")
        return found


def by_category(bill: dict) -> dict:
    found: dict = {}
    for (category, _), amount in bill.items():
        found[category] = found.get(category, 0.0) + amount
    return found


def an_amount(rng) -> float:
    return float(10 ** rng.uniform(0, 5))


def a_priced_system(rng, most: int = 3, tested: bool = True) -> Priced:
    """A system of up to ``most`` units, mended, replaced on a calendar or
    (unless not to be) ``tested``, and its prices."""
    fits = [name for name, shape in SHAPES.items() if len(shape[0]) <= most]
    names, edges, votes = SHAPES[str(rng.choice(fits))]
    mean = float(1000 * 10 ** rng.uniform(-1, 2))
    step, units, prices = few_digits(mean / 32), {}, {}
    many = len(names)
    every = int(rng.integers(4, 65))
    for name in names:
        own = mean * float(10 ** rng.uniform(-0.3, 0.3))
        kinds = ["mended", "on dates", "tested"]
        kind = str(rng.choice(kinds if tested else kinds[:2]))
        # (Replaced on dates, one of two modes is refused.)
        one = many > 2 or kind == "on dates"
        life = a_time(rng, own, most=4 if many < 3 else 2, one=one)
        short = own * float(10 ** rng.uniform(-5, 0))
        repair = a_time(rng, short, most=2, one=True)
        if kind == "mended":
            units[name] = Unit(life, repair if rng.random() < 0.8 else None)
        elif kind == "on dates":
            off = a_time(rng, short / 2, most=1) if many < 3 else None
            units[name] = Unit(life, repair, replaced=(every, off))
        else:
            units[name] = Unit(life, None, tested=(every, every, None, 1.0, 1))
        prices[name] = {
            price: an_amount(rng)
            for price in (
                "repair_cost",
                "replace_cost",
                "preventive",
                "inspection",
                "acquisition_cost",
            )
        }
        prices[name]["downtime_cost"] = an_amount(rng) / mean
    lost = 100 * an_amount(rng) / mean
    return Priced(System(units, edges, votes, step), prices, lost)


def a_cycle(rbd: RepairableRBD, name: str) -> list:
    """The share of the time a component replaced on dates is up, its
    failures a unit of time, and the chance that it is up at a date."""
    cycle = rbd.replacement_cycle(name)
    length = cycle.length
    return [cycle.up / length, cycle.failures / length, cycle.before]


@drawn(HOW)
def what_a_system_costs(rng):
    """What a system costs a unit of time in the long run and over a time
    from new, by category and by component, and what that is worth now."""
    priced = a_priced_system(rng)
    system, rbd = priced.system, priced.rbd()
    chain, step = system.chain(), system.step
    period = system.period
    ever = chain.long_run(step, period, system.schedule(period or 0))
    bill = priced.bill(lambda *_: lambda name: ever.get(name, 0.0))
    right = math.fsum(bill.values())
    yield Answer(
        "RepairableRBD.expected_cost_rate", rbd.expected_cost_rate, right
    )
    actions = functools.cache(rbd.node_action_rates)
    for name, unit in system.units.items():
        for kind in ("corrective", "preventive"):
            yield Answer(
                f"RepairableRBD.node_action_rates {kind}",
                functools.partial(
                    lambda name, kind: getattr(actions()[name], kind),
                    name,
                    kind,
                ),
                ever.get((name, kind), 0.0),
            )
        if unit.replaced:
            # Replaced at each date at which it is up.
            up = 1 - ever.get((name, "downtime"), 0.0)
            due = ever[name, "preventive"] * unit.replaced[0] * step
            yield Answer(
                "RepairableRBD.replacement_cycle",
                functools.partial(a_cycle, rbd, name),
                [up, ever[name, "failures"], due],
            )
    rate = a_rate(rng)
    steps = np.unique((32 * 10 ** rng.uniform(-1, 1.2, 2)).astype(int) + 1)
    times, plan = steps * step, system.schedule(int(steps[-1]))
    yield Answer(
        "RepairableRBD.total_cost",
        lambda: rbd.total_cost(times, discount_rate=rate),
        priced.bought
        + right * (-np.expm1(-rate * times) / rate if rate else times),
    )
    discount = rate if rng.random() < 0.5 else 0.0
    seen = worth(chain, discount).follow(steps, step, plan)
    bill = priced.bill(lambda *_: seen.count)
    ask = functools.cache(
        lambda: rbd.expected_cost(times, discount_rate=discount)
    )
    said = "RepairableRBD.expected_cost "
    said += "discounted " if discount else ""
    yield Answer(said + "mean", lambda: ask().mean, sum(bill.values()))
    for category, amount in by_category(bill).items():
        yield Answer(
            said + "by_category",
            functools.partial(lambda c: ask().by_category[c], category),
            amount,
        )
    for name in system.units:
        yield Answer(
            said + "by_component",
            functools.partial(lambda name: ask().by_component[name], name),
            sum(a for (_, unit), a in bill.items() if unit == name),
        )


@drawn(HOW)
def what_a_plan_saves(rng):
    """How much of a system's downtime its planned work brings, and what
    replacing its units on dates saves on running them to failure, over a
    time or in the long run."""
    priced = a_priced_system(rng, most=2)
    system, lost = priced.system, priced.lost
    steps = int(32 * 10 ** rng.uniform(-1, 2)) + 1
    over = steps if rng.random() < 0.5 else None

    def counted(system: System):
        """What is counted by the end of the time, or a unit of time."""
        chain, step = system.chain(), system.step
        if over is None:
            period = system.period
            ever = chain.long_run(step, period, system.schedule(period or 0))
            return lambda name: ever.get(name, 0.0)
        seen = chain.follow([0, over], step, system.schedule(over))
        return lambda name: float(seen.count(name)[-1])

    none = {
        name: replace(unit, replaced=None)
        for name, unit in system.units.items()
    }
    to_failure = counted(replace(system, units=none))
    planned = counted(system)
    down, less = planned("downtime"), planned("planned downtime")
    spent, without = (
        math.fsum(priced.bill(lambda *_, count=count: count).values())
        for count in (planned, to_failure)
    )
    fails, more = planned("failures"), to_failure("failures")
    ask = functools.cache(
        lambda: priced.rbd().maintenance_effect(
            None if over is None else over * system.step, method="exact"
        )
    )
    long = to_failure("downtime")
    right = {
        "system_downtime": (down, down),
        "system_planned_downtime": (less, down),
        "system_unplanned_downtime": (down - less, down),
        "lost_production_planned": (lost * less, lost * down),
        "lost_production_unplanned": (lost * (down - less), lost * down),
        "system_failures": (fails, fails),
        "system_failures_without": (more, more),
        "system_failures_avoided": (more - fails, more + fails),
        "system_downtime_without": (long, long),
        "downtime_saved": (long - down, long + down),
        "cost": (spent, spent),
        "cost_without": (without, without),
        "cost_saved": (without - spent, without + spent),
    }
    for field, (value, size) in right.items():
        yield Answer(
            f"RepairableRBD.maintenance_effect {field}",
            functools.partial(lambda field: getattr(ask(), field), field),
            value,
            size,
        )


@problem("how many are down followed from one replacement to the next")
def two_pumps_replaced_each_year():
    """Two pumps, one enough, that last five years on average and are both
    replaced on the same day each year: how often one fails with the other
    down, most often on the days one is back before the other."""
    year, fails = 8760.0, 1 / 43_800
    pumps = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
    for hours in (24.0, 8.0, 2.0):
        back = 1 / hours
        # None, one and both down, and the times the last has failed.
        rates = np.array(
            [
                [-2 * fails, 2 * fails, 0, 0],
                [back, -back - fails, fails, fails],
                [0, 2 * back, -2 * back, 0],
                [0, 0, 0, 0],
            ]
        )
        now = np.array([1.0, 0, 0, 0])
        for _ in range(5):
            now = now @ linalg.expm(rates * year)
            now = np.array([0, 0, 1.0, now[3]])
        now = now @ linalg.expm(rates * year / 2)
        gone = surv.Exponential.from_params([back])
        pump = {
            "reliability": surv.Exponential.from_params([fails]),
            "repairability": gone,
            "preventive": {
                "interval": year,
                "policy": "block",
                "duration": gone,
            },
        }
        rbd = RepairableRBD(pumps, {"a": pump, "b": pump})
        yield Answer(
            "RepairableRBD.maintenance_effect system_failures, two at once",
            lambda rbd=rbd: rbd.maintenance_effect(
                5.5 * year, method="exact"
            ).system_failures,
            float(now[3]),
        )


@drawn(
    "each unit's renewal cycle, over all ages, and every state of the system"
)
def when_to_replace_each(rng):
    """The ages to replace a system's units at, chosen together: for the
    least cost a unit of time, the system's time down among it."""
    fits = [name for name, shape in SHAPES.items() if len(shape[0]) < 3]
    names, wired, votes = SHAPES[str(rng.choice(fits))]
    system = System(dict.fromkeys(names), wired, votes)
    mean, nodes, units = float(1000 * 10 ** rng.uniform(-1, 2)), {}, []
    for name in names:
        wears = bool(rng.random() < 0.7)
        own = mean * float(10 ** rng.uniform(-0.3, 0.3))
        life = a_life(rng, own, wears, shares=False)
        mends, swaps = own * 10 ** rng.uniform(-4, -1, 2)
        planned, unplanned = prices(rng)
        units.append((life, mends, swaps, planned, unplanned))
        nodes[name] = {
            "reliability": life.model(),
            "repairability": surv.Exponential.from_params([1 / mends]),
            "replace_cost": unplanned,
            "preventive": {
                "interval": own,
                "duration": surv.Exponential.from_params([1 / swaps]),
                "cost": planned,
            },
        }
    dearest = max(unit[-1] for unit in units)
    lost = dearest / mean * float(10 ** rng.uniform(-1, 3))
    rbd = RepairableRBD(wired, nodes, k=votes, downtime_cost_rate=lost)

    def shares(unit, lasting, served) -> tuple:
        """Its cost a unit of time and the share of the time it is up."""
        _, mends, swaps, planned, unplanned = unit
        length = served + mends * (1 - lasting) + swaps * lasting
        cost = planned * lasting + unplanned * (1 - lasting)
        return cost / length, served / length

    def at(unit, age) -> tuple:
        age = min(age, unit[0].ends)
        return shares(unit, unit[0].lasts(age), unit[0].time_to(age))

    def whole(each) -> tuple:
        """The system's cost a unit of time, and its share of time up."""
        up = 0.0
        for state in itertools.product((True, False), repeat=len(names)):
            if system.works({n for n, works in zip(names, state) if works}):
                chances = (u if s else 1 - u for s, (_, u) in zip(state, each))
                up = up + math.prod(chances)
        return sum(cost for cost, _ in each) + lost * (1 - up), up

    # Every pair of ages closely spaced, then each closed in on in turn.
    tried = [ahead(unit[0], 0.0) for unit in units]
    grids = np.ix_(*(times for times, *_ in tried))
    each = [
        shares(
            unit,
            np.interp(grid, times, lasting),
            np.interp(grid, times, served),
        )
        for unit, grid, (times, lasting, _, served) in zip(units, grids, tried)
    ]
    costs = whole(each)[0]
    places = np.unravel_index(np.argmin(costs), costs.shape)
    best = [float(times[i]) for i, (times, *_) in zip(places, tried)]
    for i in 2 * list(range(len(units))):
        others = [at(unit, age) for unit, age in zip(units, best)]

        def cost(age, i=i, others=others):
            return whole([*others[:i], at(units[i], age), *others[i + 1 :]])[0]

        best[i], fewest = least(
            cost, best[i] / 1.1, best[i] * 1.1, points=5, thirds=30
        )
    plan = functools.cache(rbd.optimal_replacement_intervals)

    def chosen() -> tuple:
        ages = plan().intervals
        return whole([at(u, ages[n]) for n, u in zip(names, units)])

    said = "RepairableRBD.optimal_replacement_intervals "
    yield Answer(said + "cost", lambda: chosen()[0], fewest)
    # What it says of its own choice (which is worked out on being asked).
    yield Answer(
        said + "cost_rate and availability",
        lambda: np.divide([plan().cost_rate, plan().availability], chosen()),
        1.0,
    )


@drawn("its renewal cycle, over all ages, or all times between tests")
def when_to_replace_or_test_one(rng):
    """The best age to replace a unit at, or the best time between the
    tests that find it failed, for the least cost a unit of time."""
    mean = float(1000 * 10 ** rng.uniform(-1, 2))
    life, tested = a_life(rng, mean), bool(rng.random() < 0.5)
    planned, unplanned = prices(rng)
    lost = unplanned / mean * float(10 ** rng.uniform(-1, 3))
    off = mean * float(10 ** rng.uniform(-4, -2) * (rng.random() < 0.5))
    if tested:
        # (The search takes minutes where a test takes time.)
        life, off = Life(life.modes, life.offset, life.dead), 0.0
    task = (Inspection if tested else AgePolicy)(
        interval=mean,
        cost=planned,
        duration=surv.ExactEventTime.from_params(off) if off else "instant",
    )

    def cost(every):
        if tested:
            found, _, down = hidden(life, every, off, False)
            return planned / every + unplanned * found + lost * down
        lasts, up = float(life.lasts(every)), life.time_to(every)
        spent = unplanned * float(life.failed(every))
        return (spent + (planned + lost * off) * lasts) / (up + off * lasts)

    never = lost  # what leaving it alone costs
    if not tested:
        lasted = (1 - life.dead) * life.mean
        never = 0.0 if life.never else unplanned / lasted
    # (Of tests at a small price, the best may be closer together: about
    # where each costs what is lost while a failure waits for it.)
    low = max(1e-3 * mean, 1.01 * off)
    if tested:
        low = min(low, 0.5 * math.sqrt(planned * mean / lost))
    best, found = least(cost, low, life.ends)
    tried = [never, found]
    if life.offset > off:
        tried.append(cost(life.offset))
    if tested and life.offset:
        # The cost dips between each two intervals that divide the offset,
        # each dip's bottom a little higher or lower than the next one's:
        # on from the best's, a dip at a time, while that is better.
        def dip(k):
            ends = life.offset / (k + 1), life.offset / k
            return least(cost, *ends, points=12, thirds=30)[1]

        for way in (1, -1):
            k = max(1, math.floor(life.offset / best))
            found = dip(k)
            while k + way >= 1 and (then := dip(k + way)) < found:
                k, found = k + way, then
            tried.append(found)
    kind = "inspection" if tested else "replacement"
    lone = rng.random() < 0.5  # by its plan, or by a diagram of it
    alone = UnitPlan(
        life.model(),
        "instant",
        tasks=(task,),
        prices=Prices(replace=unplanned, downtime=lost if lone else None),
    )
    if lone:
        said = f"UnitPlan.optimal_{kind}_interval"
        ask = getattr(alone, f"optimal_{kind}_interval")
    else:
        said = f"RepairableRBD.optimal_{kind}_intervals one unit"
        ask = getattr(
            RepairableRBD(
                [("s", "unit"), ("unit", "t")],
                {"unit": alone},
                downtime_cost_rate=lost,
            ),
            f"optimal_{kind}_intervals",
        )

    def chosen():
        every = ask().intervals["unit"]
        return never if math.isinf(every) else cost(min(every, life.ends))

    yield Answer(said, chosen, min(tried))


@drawn(HOW)
def what_it_is_worth_now(rng):
    """The net present value of running a system: what it earns while it
    works, in steps or at one rate, less what it costs, some prices growing
    with time, and what is left at the end."""
    priced = a_priced_system(rng, most=2)
    system, rbd = priced.system, priced.rbd()
    chain, step, names = system.chain(), system.step, list(system.units)
    until = int(32 * 10 ** rng.uniform(-0.5, 0.5)) + 4
    horizon = until * step
    rate = a_rate(rng)
    # Prices that grow by up to 10% a year, or fall by up to 5%.
    keys = [*CHARGED, "system_downtime", *names, "value", "salvage"]
    growths = {
        str(key): math.log1p(float(rng.uniform(-0.05, 0.1))) / 8760
        for key in rng.choice(keys, int(rng.integers(0, 4)), replace=False)
    }
    real = rng.random() < 0.3
    inflation = math.log1p(float(rng.uniform(0.01, 0.1))) / 8760 if real else 0
    earned = priced.lost * float(10 ** rng.uniform(-1, 1))
    ends = np.array([until // 4, until // 2, until])
    levels = earned * rng.uniform(0.2, 2, 3) if rng.random() < 0.4 else None
    left = an_amount(rng)

    @functools.cache
    def seen(net):
        """The counts by a quarter, a half and all of the time, weighed at
        the rate ``net`` of growth."""
        return worth(chain, net).follow(
            [0, *ends], step, system.schedule(until)
        )

    def growth(*those):
        return next((growths[k] for k in those if k in growths), 0.0)

    def valued(discount, lift):
        """The cost of each quarter, half and all by category and unit, the
        value earned and the salvage, discounted at ``discount`` with
        ``lift`` more growth."""
        bill = priced.bill(
            lambda category, unit: seen(
                discount - lift - growth(unit, category)
            ).count
        )
        grown = discount - lift - growth("value")
        spans = ends * step
        whole = -np.expm1(-grown * spans) / grown if grown else spans
        up = whole - seen(grown).count("downtime")[1:]
        up = np.diff(np.r_[0.0, up])
        value = float(up @ (np.full(3, earned) if levels is None else levels))
        rest = left * math.exp(
            -(discount - lift - growth("salvage")) * horizon
        )
        return bill, value, rest

    options = {
        "discount_rate": rate,
        "value_rate": (
            earned
            if levels is None
            else ValueSchedule([0.0, *(ends[:2] * step)], levels)
        ),
        "escalation": growths or None,
        "salvage": left,
        "periods": ends * step,
    }
    if real:
        options |= {"rates": "real", "inflation": inflation}
    ask = functools.cache(lambda: rbd.expected_npv(horizon, **options))
    said = "RepairableRBD.expected_npv "
    bill, value, rest = valued(rate, 0.0)
    cost = priced.bought + sum(amount[-1] for amount in bill.values())
    size = value + cost + rest
    yield Answer(said + "value", lambda: ask().value, value)
    yield Answer(said + "cost", lambda: ask().cost, cost)
    yield Answer(said + "salvage", lambda: ask().salvage, rest)
    yield Answer(said + "npv", lambda: ask().npv, value - cost + rest, size)
    span = -math.expm1(-rate * horizon) / rate if rate else horizon
    yield Answer(said + "eac", lambda: ask().eac, cost / span)
    for category, amount in by_category(bill).items():
        yield Answer(
            said + "cost_by_category",
            lambda c=category: ask().cost_by_category.get(c, 0.0),
            amount[-1],
        )
    spent = np.diff(sum(bill.values()))
    spent[0] += priced.bought

    def flows(period):
        """A period's costs in the table of cash flows."""
        return -math.fsum(
            row["present_value"]
            for row in ask().cash_flows
            if row["period"] == period
            and row["category"] not in ("value", "salvage")
        )

    yield Answer(
        said + "cash_flows",
        lambda: [flows(period) for period in (1, 2, 3)],
        spent,
    )
    # Undiscounted, each amount has grown by its own rate and by inflation.
    bill, value, rest = valued(0.0, inflation)
    cost = priced.bought + sum(amount[-1] for amount in bill.values())
    yield Answer(
        said + "undiscounted_npv",
        lambda: ask().undiscounted_npv,
        value - cost + rest,
        value + cost + rest,
    )


def met(priced: Priced, seen, ends) -> np.ndarray:
    """Whether what is spent by each of ``ends`` after the one before is
    made of things that happen in some 25 of the runs or more: a standard
    error from the runs is no guide to a cost that hardly any has met. Nor
    is it where hardly any has missed one, of a planned replacement that is
    done but when its date finds the unit down: with no miss among the
    runs, they all pay the same."""
    whole = rare = np.zeros(len(ends))
    all_but_sure = np.zeros(len(ends), bool)
    amounts = priced.bill(lambda *_: seen.count)
    for (category, unit), amount in amounts.items():
        names = {"corrective", "preventive", "inspections"}
        if category in CHARGED and CHARGED[category][0] in names:
            names = {CHARGED[category][0]}
        if unit is None:
            number = seen.count("failures") + seen.count("planned outages")
        else:
            number = sum(seen.count((unit, name)) for name in names)
        whole = whole + np.diff(amount)
        each = np.diff(number)
        few = each * RUNS < 25
        rare = rare + np.where(few, np.diff(amount), 0.0)
        if category in CHARGED and names <= {"preventive", "inspections"}:
            missed = (np.ceil(each - 1e-9) - each) * RUNS
            all_but_sure |= (missed > 1e-6) & (missed < 25)
    return (rare <= 0.01 * whole) & ~all_but_sure


@drawn(HOW)
def what_the_runs_say(rng):
    """The simulated cost of a time and net present value, and the cost of
    each of a run of windows, against what they come to on average."""
    # A run's present value needs all that is charged to be in its record: a
    # test is not, nor a replacement in no time (a system of three's).
    recorded = bool(rng.random() < 0.5)
    priced = a_priced_system(rng, 2 if recorded else 3, tested=not recorded)
    system, rbd = priced.system, priced.rbd()
    chain, step = system.chain(), system.step
    until = 4 * (int(8 * 10 ** rng.uniform(-0.3, 0.8)) + 1)
    horizon, plan = until * step, system.schedule(until)
    seed = int(rng.integers(2**31))
    ends = np.array([until // 4, until // 2, until])
    seen = chain.follow([0, *ends], step, plan)
    total = sum(priced.bill(lambda *_: seen.count).values())
    windows = functools.cache(
        lambda: rbd.cost_by_window(ends * step, mc_samples=RUNS, seed=seed)
    )
    said = "RepairableRBD.cost_by_window "

    def worked_out():
        rbd.expected_cost(horizon)  # where this refuses, it is simulated
        return windows().mean

    yield Answer(said + "mean", worked_out, np.diff(total))
    fair = met(priced, seen, ends)
    if fair.any():
        yield Answer(
            said + "simulated_mean",
            lambda: windows().simulated_mean[fair],
            np.diff(total)[fair],
            standard_error=lambda _: windows().standard_error[fair],
        )
    whole = chain.follow([0, until], step, plan)
    if not met(priced, whole, [until])[0]:
        return
    ask = functools.cache(
        lambda: rbd.cost(
            horizon,
            mc_samples=RUNS,
            seed=seed,
            control_variate=False,
            conditional=False,
        )
    )
    yield Answer(
        "RepairableRBD.cost sample_mean",
        lambda: ask().sample_mean,
        total[-1],
        standard_error=lambda _: ask().mean_interval().standard_error,
    )
    if not recorded:
        return
    rate = a_rate(rng)
    earned = priced.lost * float(10 ** rng.uniform(-1, 1))
    now = worth(chain, rate).follow([until], step, plan)
    cost = sum(priced.bill(lambda *_: now.count).values())
    span = -math.expm1(-rate * horizon) / rate if rate else horizon
    up = span - now.count("downtime")
    runs = functools.cache(
        lambda: rbd.npv_distribution(
            horizon,
            discount_rate=rate,
            value_rate=earned,
            mc_samples=RUNS,
            seed=seed,
        )
    )
    yield Answer(
        "RepairableRBD.npv_distribution mean",
        lambda: runs().mean,
        float((earned * up - cost)[0] - priced.bought),
        standard_error=lambda _: runs().mean_interval().standard_error,
    )


@problem("closed forms of a Poisson process")
def failures_mended_in_no_time():
    """A unit of a constant failure rate, mended in no time for 500: over
    1,000 hours, 5 failures on average. The spread of the cost of a run,
    and of its present value."""
    rate, often, price = 0.2 / 1000, 5 / 1000, 500.0
    rbd = RepairableRBD(
        [("s", "unit"), ("unit", "t")],
        {
            "unit": {
                "reliability": surv.Exponential.from_params([often]),
                "repairability": "instant",
                "repair_cost": price,
            }
        },
    )
    runs = 5000
    ask = functools.cache(
        lambda: rbd.cost(1000.0, mc_samples=runs, seed=1).samples
    )
    for count in (2, 5, 8, 11):
        chance = float(stats.poisson.cdf(count, often * 1000))
        yield Answer(
            "RepairableRBD.cost samples",
            lambda count=count: np.mean(ask() <= price * count + 1e-6),
            chance,
            standard_error=math.sqrt(chance * (1 - chance) / runs),
        )
    # Discounted, a Poisson process's cost has the variance of its squared
    # prices, each discounted twice.
    worth_now = -math.expm1(-rate * 1000) / rate * often * price
    varies = -math.expm1(-2 * rate * 1000) / (2 * rate) * often * price**2
    values = functools.cache(
        lambda: rbd.npv_distribution(
            1000.0, discount_rate=rate, mc_samples=runs, seed=1
        )
    )
    yield Answer(
        "RepairableRBD.npv_distribution mean",
        lambda: values().mean,
        -worth_now,
        standard_error=math.sqrt(varies / runs),
    )
    yield Answer(
        "RepairableRBD.npv_distribution samples",
        lambda: float(np.var(values().samples)),
        varies,
        standard_error=varies * math.sqrt((2 + 1 / 5) / runs),
    )


@dataclass(frozen=True)
class Pump:
    """A pump bought for 20,000, up or down at constant rates and up at 0,
    500 a repair."""

    fails: float
    mends: float

    def rbd(self, *names, **options) -> RepairableRBD:
        """Pumps like it side by side, one of which is enough."""
        node = {
            "reliability": surv.Exponential.from_params([self.fails]),
            "repairability": surv.Exponential.from_params([self.mends]),
            "repair_cost": 500.0,
            "acquisition_cost": 20_000.0,
        }
        edges = [e for name in names for e in (("s", name), (name, "t"))]
        return RepairableRBD(edges, dict.fromkeys(names, node), **options)

    def down(self, rate, start, end, pumps=1):
        """The time that so many are all down together, discounted."""
        both, found = self.fails + self.mends, 0.0
        for k in range(pumps + 1):
            falls = rate + k * both
            span = np.exp(-falls * start) - np.exp(-falls * end)
            span = span / falls if falls else end - start
            found += math.comb(pumps, k) * (-1) ** k * span
        return (self.fails / both) ** pumps * found

    def mended(self, rate, end):
        """What one's repairs cost by a time, discounted."""
        span = -np.expm1(-rate * end) / rate if rate else end
        return 500 * self.fails * (span - self.down(rate, 0.0, end))


@problem("closed forms of a unit up or down at constant rates")
def a_pump_over_five_years():
    """The guide's pump: it lasts 1,000 hours and its repairs take 10, at
    500 each; it earns 10 an hour, was bought for 20,000, and is valued
    over five years at 8% a year, or at 8% until it is retired then."""
    pump, years = Pump(1 / 1000, 1 / 10), 5 * 8760.0
    rate = math.log(1.08) / 8760
    rbd = pump.rbd("pump", downtime_cost_rate=100.0)

    def spent(rate):
        lost = 100 * pump.down(rate, 0.0, years)
        return 20_000 + pump.mended(rate, years) + lost

    def earned(rate):
        return 10 * (
            -np.expm1(-rate * years) / rate - pump.down(rate, 0.0, years)
        )

    said = "RepairableRBD.expected_npv "
    for more in ({}, {"retire_at": years}):
        ask = functools.cache(
            functools.partial(
                rbd.expected_npv,
                2 * years if more else years,
                discount_rate=rate,
                value_rate=10.0,
                rate_sensitivity=not more,
                **more,
            )
        )
        yield Answer(said + "value", lambda ask=ask: ask().value, earned(rate))
        yield Answer(said + "cost", lambda ask=ask: ask().cost, spent(rate))
        yield Answer(
            said + "eac",
            lambda ask=ask: ask().eac,
            spent(rate) * rate / -math.expm1(-rate * years),
        )
        yield Answer(
            said + "undiscounted_cost",
            lambda ask=ask: ask().undiscounted_cost,
            spent(0.0),
        )
        if not more:
            # The slope of the closed form, by a step off the real line.
            slope = (earned(rate + 1e-20j) - spent(rate + 1e-20j)).imag / 1e-20
            yield Answer(
                said + "rate_sensitivity",
                lambda ask=ask: rate * ask().rate_sensitivity,
                rate * slope,
                size=slopes_beside(rate * slope, earned(rate) - spent(rate)),
            )
    ever = (500 + 100 * 10) / 1010
    yield Answer(
        "RepairableRBD.expected_cost_rate", rbd.expected_cost_rate, ever
    )
    yield Answer(
        "RepairableRBD.total_cost",
        lambda: rbd.total_cost(math.inf, discount_rate=rate),
        20_000 + ever / rate,
    )


@problem("closed forms of units up or down at constant rates")
def a_pump_beside_another():
    """Two of the guide's pumps, one enough, one of them retired after two
    years of five; and one pump against one mended in half the time."""
    pump, years, two = Pump(1 / 1000, 1 / 10), 5 * 8760.0, 2 * 8760.0
    rate = math.log(1.08) / 8760
    pair = pump.rbd("a", "b", downtime_cost_rate=10_000.0)
    lost = pump.down(rate, 0.0, two, pumps=2) + pump.down(rate, two, years)
    yield Answer(
        "RepairableRBD.expected_npv cost, one retired",
        lambda: pair.expected_npv(
            years, discount_rate=rate, retire_at={"b": two}
        ).cost,
        40_000
        + pump.mended(rate, years)
        + pump.mended(rate, two)
        + 10_000 * lost,
    )
    quick = Pump(pump.fails, 1 / 5)

    def worth_to_a_year(pump):
        span = -math.expm1(-rate * 8760) / rate
        up = span - pump.down(rate, 0.0, 8760.0)
        return 10 * up - pump.mended(rate, 8760.0)

    gain = functools.cache(
        lambda: quick.rbd("pump").compare_npv(
            pump.rbd("pump"),
            8760.0,
            discount_rate=rate,
            value_rate=10.0,
            mc_samples=RUNS,
            seed=1,
        )
    )
    yield Answer(
        "RepairableRBD.compare_npv mean",
        lambda: gain().mean,
        worth_to_a_year(quick) - worth_to_a_year(pump),
        standard_error=lambda _: gain().interval.standard_error,
    )


@drawn("a renewal equation, its step halved until two agree")
@drawn_again
def a_unit_s_plan(rng):
    """One unit of any life, replaced in no time when it fails and at an
    age: its plan's cost over a time, in the long run, and now."""
    mean = float(1000 * 10 ** rng.uniform(-1, 2))
    life = a_life(rng, mean)
    planned, unplanned = prices(rng)
    unit = few_digits(mean / 16)
    # (The widest lives take the smallest steps: those are not as far.)
    far = 2 if life.spread < 1.5 else 0.8
    until = int(16 * 10 ** rng.uniform(-0.5, far)) + 1
    every = None
    if rng.random() < 0.7:
        every = int(rng.integers(1, min(2 * until, 160)))
    bought, rate = an_amount(rng), a_rate(rng)
    tasks = ()
    if every:
        tasks = (AgePolicy(interval=every * unit, cost=planned),)
    half = unplanned * float(rng.uniform(0, 1))
    plan = UnitPlan(
        life.model(),
        "instant",
        tasks=tasks,
        prices=Prices(
            repair=half, replace=unplanned - half, acquisition=bought
        ),
    )
    age = every * unit if every else None
    if every or not life.never:
        yield Answer(
            "UnitPlan.expected_cost_rate",
            plan.expected_cost_rate,
            eac(life, planned, unplanned, 0.0, age or math.inf),
        )
    for discount in dict.fromkeys([0.0, rate]):
        failures, replaced = replacements(
            life, until * unit, 0.0, discount, age, unit
        )
        right = unplanned * failures + planned * replaced
        name = "discounted" if discount else "mean"
        yield Answer(
            f"UnitPlan.expected_cost {name}",
            functools.partial(
                lambda d: plan.expected_cost(
                    until * unit, discount_rate=d
                ).mean,
                discount,
            ),
            right,
        )
    span = -math.expm1(-rate * until * unit) / rate if rate else until * unit
    ask = functools.cache(
        lambda: plan.expected_npv(until * unit, discount_rate=rate)
    )
    yield Answer(
        "UnitPlan.expected_npv eac",
        lambda: ask().eac,
        (bought + right) / span,
    )


@dataclass(frozen=True)
class Run:
    """A unit run in stretches, each from its start at a speed at which its
    hazard, that of a Weibull life at a speed of 1, is multiplied; a new
    one is put in a time ``off`` after each failure."""

    scale: float
    shape: float
    starts: tuple
    speeds: tuple
    off: float
    age: float

    def used(self, a, b):
        """The hazard gathered from ``a`` to ``b`` by a unit put in at
        ``a``."""
        found = 0.0
        ends = (*self.starts[1:], math.inf)
        for start, end, speed in zip(self.starts, ends, self.speeds):
            low, high = np.clip(start, a, b) - a, np.clip(end, a, b) - a
            found = found + speed * (
                (high / self.scale) ** self.shape
                - (low / self.scale) ** self.shape
            )
        return found

    def follow(self, ends: np.ndarray, rate: float, n: int) -> np.ndarray:
        """The failures between each two of ``ends`` and the time up, each
        discounted at ``rate``, on ``n`` steps to each stretch between
        ``ends``: units are put in at the middle of a step, evenly through
        it, and the one in now has run to its age at the first speed."""
        at = np.concatenate(
            [np.linspace(a, b, n + 1)[1:] for a, b in zip(ends, ends[1:])]
        )
        at = np.r_[ends[0], at]
        middle = (at[1:] + at[:-1]) / 2
        aged = 0.0
        stretches = (*self.starts[1:], math.inf)
        for start, end, speed in zip(self.starts, stretches, self.speeds):
            low = np.clip(start, 0, at) + self.age
            high = np.clip(end, 0, at) + self.age
            aged = aged + speed * (
                (high / self.scale) ** self.shape
                - (low / self.scale) ** self.shape
            )
        first = -np.expm1(-aged)
        late = np.arange(len(at))[:, None] > np.arange(len(middle))
        over = np.where(
            late,
            -np.expm1(-self.used(middle, np.maximum(at[:, None], middle))),
            0.0,
        )
        failed = np.zeros(len(at))
        put_in = np.zeros(len(middle))
        for i in range(1, len(at)):
            # Those put in by the end of the step are those that had failed
            # a time off before it, which may be a part of the way (soon)
            # through this very step.
            known = first[i] + over[i, : i - 1] @ put_in[: i - 1]
            already, share = put_in[: i - 1].sum(), over[i, i - 1]
            back = np.interp(at[i] - self.off, at[:i], failed[:i])
            soon = 1 - self.off / (at[i] - at[i - 1])
            if soon > 0:
                back = (1 - soon) * failed[i - 1]
                now = known + share * (back - already)
                failed[i] = now / (1 - share * soon)
                back += soon * failed[i]
            else:
                failed[i] = known + share * (back - already)
            put_in[i - 1] = back - already
        up = 1 - failed + np.interp(at - self.off, at, failed)
        weigh = np.exp(-rate * at)
        middles = np.exp(-rate * middle)
        step = np.diff(at)
        # In a step the failures come evenly, and the time up is a line.
        found = [
            np.diff(failed) * middles,
            step * (up[1:] * weigh[1:] + up[:-1] * weigh[:-1]) / 2,
        ]
        return np.array(
            [part.reshape(len(ends) - 1, n).sum(1) for part in found]
        )


def on_a_schedule(run: Run, until: float, earns, price, rate) -> tuple:
    """What a unit run in stretches is worth over a time: the value of each
    stretch, its failures and its time up."""
    ends = np.array([*(s for s in run.starts if s < until), until])
    # (With a time off that is no whole number of steps, two answers come to
    # agree less steadily.)
    cells = max(16, math.ceil(4 * until / run.scale))
    failures, up = halved(
        lambda n: run.follow(ends, rate, n), cells, agree=3e-5, most=7
    )
    earned = np.array(earns)[: len(up)] * up
    return earned, price * failures, up


def a_way_of_running(rng):
    """A unit's life and how it depends on the load it runs at."""
    scale = float(1000 * 10 ** rng.uniform(-1, 1.5))
    shape = float(rng.uniform(1, 5))
    by_load = float(rng.uniform(0.2, 1.5))
    start = surv.WeibullPH.fit(
        np.array([500.0, 1000.0, 1500.0, 125.0, 250.0, 375.0]),
        Z=np.array([[1.0], [1.0], [1.0], [2.0], [2.0], [2.0]]),
    )
    model = start.with_params([scale, shape, by_load])
    return scale, shape, by_load, model


@drawn("a renewal equation, its step halved until two agree")
def run_on_a_schedule(rng):
    """One unit run harder and easier by turns: what it earns and what its
    failures cost, now; or for a third of them, the best time to turn it
    from one load to another."""
    if rng.random() < 1 / 3:  # (each search takes the package seconds)
        yield from when_to_run_it_harder(rng)
        return
    scale, shape, by_load, model = a_way_of_running(rng)
    many = int(rng.integers(1, 4))
    until = scale * float(10 ** rng.uniform(-0.5, 0.7))
    starts = (0.0, *np.sort(rng.uniform(0.1, 0.9, many - 1)) * until)
    loads = rng.uniform(0, 2, many)
    off = 0.0
    if rng.random() < 0.6:
        off = scale * float(10 ** rng.uniform(-3, -1))
    age = scale * float(rng.uniform(0, 0.7)) if rng.random() < 0.4 else 0.0
    run = Run(scale, shape, starts, tuple(np.exp(by_load * loads)), off, age)
    earns = an_amount(rng) / scale * rng.uniform(0.2, 2, many)
    price = an_amount(rng)
    rate = a_rate(rng)
    earned, cost, _ = on_a_schedule(run, until, earns, price, rate)
    _, fails, up = on_a_schedule(run, until, earns, 1.0, 0.0)
    ask = functools.cache(
        lambda: operating_schedule_value(
            model,
            list(starts),
            [[load] for load in loads],
            list(earns),
            until,
            failure_cost=price,
            down_time=off,
            discount_rate=rate,
            age=age,
        )
    )
    said = "operating_schedule_value "
    size = float(earned.sum() + cost.sum())
    yield Answer(said + "value", lambda: ask().value, earned.sum())
    yield Answer(said + "cost", lambda: ask().cost, cost.sum())
    yield Answer(
        said + "npv", lambda: ask().npv, earned.sum() - cost.sum(), size
    )
    yield Answer(said + "failures", lambda: ask().failures, fails.sum())
    yield Answer(said + "up_time", lambda: ask().up_time, up.sum())


def when_to_run_it_harder(rng):
    """When to turn a unit from one load to another: the value of the
    switch chosen, and of never switching and switching at once."""
    scale, shape, by_load, model = a_way_of_running(rng)
    until = scale * float(10 ** rng.uniform(-0.5, 0))
    loads = np.sort(rng.uniform(0, 1.5, 2))
    if rng.random() < 0.3:
        loads = loads[::-1]
    speeds = tuple(np.exp(by_load * loads))
    # Running harder earns more, by about what the more failures cost.
    price, earned = 1000.0, 1000.0 / scale
    pays = float(10 ** rng.uniform(-0.5, 0.5))
    harder = pays * (speeds[1] - speeds[0]) * (until / scale) ** (shape - 1)
    earns = np.maximum(earned * np.array([1.0, 1.0 + harder]), 0.05 * earned)
    rate = a_rate(rng)

    def valued(switch, agree=1e-5):
        ends = np.unique([0.0, min(max(switch, 0.0), until), until])
        first = int(switch <= 0)
        run = Run(scale, shape, (0.0, switch), speeds, 0.0, 0.0)
        cells = max(16, math.ceil(4 * until / scale))
        failures, up = halved(
            lambda n: run.follow(ends, rate, n), cells, agree=agree, most=6
        )
        value = float(earns[first : first + len(up)] @ up)
        return value - price * failures.sum(), value + price * failures.sum()

    ask = functools.cache(
        lambda: best_switch_time(
            model,
            [[load] for load in loads],
            list(earns),
            until,
            failure_cost=price,
            discount_rate=rate,
        )
    )
    said = "best_switch_time "
    never, size = valued(until)
    yield Answer(said + "never", lambda: ask().never_switch_npv, never, size)
    at_once, size = valued(0.0)
    yield Answer(
        said + "at once", lambda: ask().switch_at_once_npv, at_once, size
    )
    tried = np.linspace(0, until, 25)
    worths = [valued(switch, 1e-4)[0] for switch in tried]
    best = int(np.argmax(worths))
    around = np.linspace(tried[max(best - 1, 0)], tried[min(best + 1, 24)], 9)
    most = max(valued(switch)[0] for switch in around)

    def chosen():
        return valued(float(ask().switch_time))[0]

    yield Answer(said + "switch_time", chosen, most, size)
    yield Answer(said + "npv", lambda: ask().npv, most, size)
