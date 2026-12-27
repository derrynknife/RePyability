"""Spares: how many a fleet uses by a time, how many a shelf needs when each
takes a while to come, and how many to hold at bases and at a depot.

A demand's right answers are the chances of each number of replacements,
followed a small step at a time (``lives``) or through a chain of the
unit's stages. A shelf's come from the machine repairman's closed form, and
for one unit with one spare from the chain of its waits. A depot's and its
bases' come from the model as its textbook states it, and what is best from
trying every stock.
"""

import functools
import itertools
import math
from dataclasses import dataclass, replace
from typing import Tuple

import numpy as np
import surpyval as surv
from scipy import stats

from repyability import PerfectReliability, RepairableRBD
from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.chain import exponential as moved_on
from repyability.tests.accuracy.lives import (
    Life,
    a_gamma_life,
    a_life,
    counted,
    drawn_again,
    exponential,
    few_digits,
    halved,
    in_a_row,
    integral,
)
from repyability.tests.accuracy.repairable import TAKES, a_time
from repyability.tests.accuracy.shared import Asked, on_order_of
from repyability.tests.accuracy.standard import (
    SMALLEST,
    Answer,
    drawn,
    problem,
    within,
)
from repyability.tests.accuracy.systems import Unit

STEPS = "the replacements followed a small step at a time, the step halved"
#: Chances below this are not asked for one by one.
SEEN = SMALLEST


def in_series(specs: dict, **options) -> RepairableRBD:
    """Components all of which are needed."""
    names = list(specs)
    ends = list(zip(["s", *names], [*names, "t"]))
    return RepairableRBD(ends, specs, **options)


def swapped(model) -> dict:
    """A component replaced by a new one, in no time, when it fails."""
    return {"reliability": model, "repairability": "instant"}


def added(*numbers) -> np.ndarray:
    """The chance of each number in all, of independent numbers."""
    return functools.reduce(np.convolve, numbers)


def a_fleet_of(count: int, chances: np.ndarray) -> np.ndarray:
    return added(*[chances] * count)


def enough(chances: np.ndarray, probability: float) -> int:
    """The fewest that are enough with a probability."""
    return int(np.argmax(np.cumsum(chances) >= probability))


def used(result: str, ask, chances: np.ndarray, probability: float):
    """What ``spares_demand`` says of a number of spares."""
    ask = functools.cache(ask)
    said = f"RepairableRBD.spares_demand {result}"
    numbers = np.arange(len(chances))
    mean = float(chances @ numbers)
    yield Answer(said + "mean", lambda: ask().mean, mean)
    std = math.sqrt(chances @ (numbers - mean) ** 2)
    if chances.max() < 1 - SEEN:  # or it is the rounding of a sure number
        yield Answer(said + "std", lambda: ask().std, std)
    seen = np.flatnonzero(chances > SEEN)

    def given():
        found = np.zeros(len(chances))
        those = ask().probabilities[: len(chances)]
        found[: len(those)] = those
        return found[seen]

    yield Answer(said + "probabilities", given, chances[seen])
    stock = enough(chances, probability)
    yield Answer(said + "stock", lambda: ask().stock(probability), stock)
    yield Answer(
        said + "covered",
        lambda: ask().covered(stock),
        float(chances[: stock + 1].sum()),
    )


@problem("a Poisson number: https://en.wikipedia.org/wiki/Poisson_process")
def steady_demand():
    """Parts of constant failure rates replaced in no time: five systems of
    a pump that lasts 100 hours on average and two seals off one shelf that
    last 400, over 1,000 hours."""
    rbd = in_series(
        {
            "pump": swapped(surv.Exponential.from_params([0.01])),
            "seal": swapped(surv.Exponential.from_params([0.0025])),
            "other": swapped(surv.Exponential.from_params([0.0025])),
        }
    )
    ask = functools.cache(
        lambda: rbd.spares_demand(
            1000.0, fleet=5, nodes=["pump"], parts={"seals": ["seal", "other"]}
        )
    )
    for part, mean in (("pump", 50.0), ("seals", 25.0)):
        chances = stats.poisson.pmf(np.arange(200), mean)
        yield from used("", functools.partial(ask().get, part), chances, 0.95)


def with_the_dead(chances: np.ndarray, dead: float) -> np.ndarray:
    """The number of units used, given that of those that last, of which
    each put in (the first too) follows as many dead ones as chance
    has it."""
    if not dead:
        return chances
    most = len(chances) + 60 + round(20 * len(chances) * dead / (1 - dead))
    found = np.zeros(most)
    for lasting, chance in enumerate(chances):
        extra = np.arange(most - lasting)
        found[lasting:] += chance * stats.nbinom.pmf(
            extra, lasting + 1, 1 - dead
        )
    return found


@drawn(STEPS)
@drawn_again
def used_by_a_time(rng):
    """A fleet's parts of any life, replaced in no time when they fail and,
    some of them, at an age: the spares used by a time, each part's own and
    those of all of them off one shelf."""
    mean = 1000 * 10 ** rng.uniform(-1, 2)
    until = float(mean * 10 ** rng.uniform(-1.5, 2))
    fleet = int(rng.choice([1, 2, 5, 20]))
    specs, numbers = {}, []
    for i in range(int(rng.integers(1, 4))):
        life = a_life(rng, mean * float(10 ** rng.uniform(-0.5, 0.5)))
        specs[f"part {i}"] = spec = swapped(life.model())
        never = life.never / (1 - life.dead)
        alive = Life(life.modes, life.offset, 0.0, never)
        parts, every = 1, None
        if rng.random() < 0.4:
            # Replaced at an age that is a whole share of the time.
            parts = int(rng.integers(1, 5))
            every = until / parts
            spec["preventive"] = {"interval": every, "duration": "instant"}
        table = counted(
            alive, 0.0, until, every=every, unit=until / parts, parts=fleet
        )
        chances = np.zeros(sum(table.shape) - 1)
        for (i, j), chance in np.ndenumerate(table):
            chances[i + j] += chance
        numbers.append(a_fleet_of(fleet, with_the_dead(chances, life.dead)))
    rbd = in_series(specs)
    probability = float(rng.uniform(0.5, 0.999))
    ask = functools.cache(lambda: rbd.spares_demand(until, fleet=fleet))
    for name, chances in zip(specs, numbers):
        ours = functools.partial(lambda name: ask()[name], name)
        yield from used("", ours, chances, probability)
    if len(specs) > 1:
        shelf = {"all": list(specs)}
        yield from used(
            "of a shelf ",
            lambda: rbd.spares_demand(until, fleet=fleet, parts=shelf)["all"],
            added(*numbers),
            probability,
        )


@drawn("closed form: so many gamma lives in a row (lives.in_a_row)")
def used_over_a_long_time(rng):
    """The spares that a fleet of like units uses by a time, of up to 100 of
    their lives."""
    mean = 1000 * 10 ** rng.uniform(-1, 2)
    life = a_gamma_life(rng, mean)
    until = float(mean * 10 ** rng.uniform(-2, 2))
    fleet = int(rng.choice([1, 1, 2, 5]))
    alive = Life(life.modes, life.offset, 0.0, life.never / (1 - life.dead))
    chances = with_the_dead(in_a_row(alive, until), life.dead)
    rbd = in_series({"unit": swapped(life.model())})
    yield from used(
        "",
        lambda: rbd.spares_demand(until, fleet=fleet)["unit"],
        a_fleet_of(fleet, chances),
        float(rng.uniform(0.5, 0.999)),
    )


def numbered(unit: Unit, first, most: int) -> Chain:
    """A unit's chain from the outcomes ``first`` on, whose states say how
    many spares it has used, up to ``most``, and that counts the time at
    each number."""

    def on(state, outcomes):
        so_far, _ = state
        for chance, after, counts in outcomes:
            more = counts.get("corrective", 0) + counts.get("preventive", 0)
            yield chance, (min(so_far + round(more), most), after), {}

    start: dict = {}
    for chance, state, _ in on((0, None), first):
        start[state] = start.get(state, 0.0) + chance
    tasks = {}
    if unit.replaced or unit.tested:
        full = unit.tested[4] if unit.tested else 1
        every = (unit.replaced or unit.tested)[0]
        for nth in range(1, full + 1):
            rule = unit.due(nth * every)
            tasks[nth % full] = lambda s, rule=rule: on(s, rule(s[1]))
    return Chain(
        start,
        lambda state: on(state, unit.moves(state[1])),
        lambda state: {state[0]: 1.0},
        tasks,
    )


def how_many(seen, most: int) -> np.ndarray:
    """The chance of each number used, of a chain of ``numbered``."""
    return np.array(
        [
            float(seen.probability(lambda state, n=n: state[0] == n)[0])
            for n in range(most + 1)
        ]
    )


@drawn("a chain of the unit's stages, with the number used so far")
def used_with_time_off(rng):
    """Units whose repairs take time, some replaced on a calendar or tested
    for failures nobody sees: the spares a fleet uses by a time."""
    mean = float(1000 * 10 ** rng.uniform(-1, 2))
    step, steps = few_digits(mean / 32), int(rng.integers(8, 129))
    short = mean * within(rng, TAKES)
    kind = str(rng.choice(["mended", "on dates", "tested"]))
    every = int(rng.integers(4, 41))
    unit = Unit(a_time(rng, mean, most=4), a_time(rng, short, most=2))
    if kind == "on dates":
        off = a_time(rng, short / 2, most=2) if rng.random() < 0.7 else None
        unit = Unit(unit.life, unit.repair, replaced=(every, off))
    elif kind == "tested":
        found, full = 1.0, 1
        if rng.random() < 0.5:
            found, full = float(rng.uniform(0.5, 0.95)), int(
                rng.integers(2, 5)
            )
        quick = rng.random() < 0.5
        unit = Unit(
            unit.life,
            None if quick else unit.repair,
            tested=(every, every, None, found, full),
        )
    dates = range(every, steps, every)
    full = unit.tested[4] if unit.tested else 1
    for most in (24, 96, 384):
        chain = numbered(unit, unit.new(), most)
        seen = chain.follow(
            [steps],
            step,
            [(t, t // every % full) for t in dates] if chain.tasks else (),
        )
        chances = how_many(seen, most)
        if chances[-1] < 1e-16:
            break
    fleet = int(rng.choice([1, 2, 10]))
    rbd = in_series({"unit": unit.spec(step)})
    yield from used(
        kind + " ",
        lambda: rbd.spares_demand(steps * step, fleet=fleet)["unit"],
        a_fleet_of(fleet, chances),
        float(rng.uniform(0.5, 0.999)),
    )


def shelf_of(units: int, load: float, stock: int) -> tuple:
    """The machine repairman's closed form: ``units`` of a constant
    failure rate, each of which would fail ``load`` times in a lead time,
    and a ``stock`` whose spares are ordered as they are used. The share of
    demands met from the shelf, and of the time it is empty."""
    on = np.arange(units + stock + 1)
    working = np.minimum(units, units - (on - stock))
    logs = np.log(np.maximum(working, 1e-300) * load) - np.log(on + 1)
    total = np.r_[0.0, np.cumsum(logs[:-1])]
    chance = np.exp(total - total.max())
    chance /= chance.sum()
    asked = chance * working
    return (
        float(asked[:stock].sum() / asked.sum()),
        float(chance[stock:].sum()),
    )


@drawn("the machine repairman's closed form (Palm's theorem)")
def a_shelf_of_steady_parts(rng):
    """Units of one constant failure rate that share a shelf: what a stock
    achieves, and the fewest that meet a target."""
    mean = float(1000 * 10 ** rng.uniform(-1, 2))
    fleet, alike = int(rng.choice([1, 2, 5, 20, 100])), int(rng.integers(1, 4))
    units = fleet * alike
    load = float(10 ** rng.uniform(-3, 0.5))
    names = [f"unit {i}" for i in range(alike)]
    rbd = in_series(
        {name: swapped(exponential(mean).model()) for name in names}
    )
    target = float(rng.uniform(0.5, 0.999))
    by = [shelf_of(units, load, s) for s in range(1000)]
    said = "RepairableRBD.spares_stock "
    ask = functools.cache(
        lambda: rbd.spares_stock(
            load * mean, fill_rate=target, fleet=fleet, parts={"part": names}
        )["part"]
    )
    right = next(s for s, (met, _) in enumerate(by) if met >= target)
    yield Answer(said + "stock", lambda: ask().stock, right)
    yield Answer(said + "fill_rate", lambda: ask().fill_rate, by[right][0])
    yield Answer(
        said + "stockout_probability",
        lambda: ask().stockout_probability,
        by[right][1],
    )
    near = [max(right - 2, 0), right + 1, right + 3]
    yield Answer(
        said + "fill_rate_for",
        lambda: [ask().fill_rate_for(s) for s in near],
        [by[s][0] for s in near],
    )
    yield Answer(
        said + "stockout_probability_for",
        lambda: [ask().stockout_probability_for(s) for s in near],
        [by[s][1] for s in near],
    )
    empty = 1 - target
    fewest = next(s for s, (_, out) in enumerate(by) if out <= empty)
    yield Answer(
        said + "stock for a time empty",
        lambda: rbd.spares_stock(
            load * mean,
            stockout_probability=empty,
            fleet=fleet,
            parts={"part": names},
        )["part"].stock,
        fewest,
    )


@drawn("a chain of the unit's stages, with the number used so far")
def on_order(rng):
    """The spares used in a lead time, at a random time in the long run and
    before a demand, were the demand to go on while a repair waits."""
    mean = float(1000 * 10 ** rng.uniform(-1, 2))
    life = a_time(rng, mean, most=4)
    repair = a_time(rng, mean * within(rng, TAKES), most=2)
    if rng.random() < 0.4:
        repair = None
    unit = Unit(life, repair)
    lead = mean * float(10 ** rng.uniform(-2, 0.5))
    fleet = int(rng.choice([1, 2, 10]))
    # From a replacement on: a new unit, or one whose repair starts.
    for most in (24, 96, 384):
        chain = numbered(unit, unit.mending(), most)
        seen = chain.follow([1], lead)
        after = how_many(seen, most)
        if after[-1] < 1e-16:
            break
    # The rate of replacements by the time spent having used just n - 1
    # since one is the chance of n or more in a lead time.
    cycle = life.mean + (repair.mean if repair else 0.0)
    more = [float(seen.count(n)[0]) / cycle for n in range(most)]
    ever = -np.diff([1.0, *more, 0.0])
    others = a_fleet_of(fleet - 1, ever) if fleet > 1 else np.ones(1)
    yield from ordered(
        unit.spec(1.0), fleet, lead, added(others, ever), added(others, after)
    )


def ordered(spec, fleet: int, lead: float, usual, found, said=""):
    """The spares on order for a fleet: the chances of each number at a random
    time, and as a demand finds it."""
    rbd = in_series({"unit": spec})
    # (With stock-outs this rare, none of it is simulated.)
    ask = on_order_of(
        lambda: rbd.spares_stock(lead, stockout_probability=1e-4, fleet=fleet)[
            "unit"
        ]
    )
    for name, right in (("on_order", usual), ("on_order_at_demand", found)):
        at = np.flatnonzero(right > SEEN)

        def given(name=name, at=at):
            return np.pad(getattr(ask(), name), (0, at.max() + 1))[at]

        yield Answer(
            f"RepairableRBD.spares_stock {name}{said}", given, right[at]
        )


SAME = ", on the same dates"


@problem("a Poisson number, and the units replaced on the dates before")
def on_order_for_pumps_swapped_together():
    """Twenty pumps of a constant failure rate, every one swapped every 1,000 h
    in no time, and a spare that takes 300 h, two whole intervals, or 2,016 h.
    A failure finds what a random time does; of a date's 20 swaps the first
    finds those of the dates in the lead time before it (one just a lead time
    before has come in), and each next one more."""
    pumps, mean, every = 20, 5000.0, 1000.0
    spec = swapped(exponential(mean).model())
    spec["preventive"] = {"policy": "block", "interval": every}
    for lead in (300.0, 2000.0, 2016.0):
        fails = stats.poisson.pmf(np.arange(200), pumps * lead / mean)
        whole, share = divmod(lead / every, 1)

        def with_swaps(number):
            return np.pad(fails, (number, 0))[:200]

        dates = pumps * int(whole)
        usual = (1 - share) * with_swaps(dates)
        usual = usual + share * with_swaps(dates + pumps)
        # (A date's demands, and the failures of an interval.)
        before = dates if share else dates - pumps
        found = sum(with_swaps(before + served) for served in range(pumps))
        failures = pumps * every / mean
        found = (found + failures * usual) / (pumps + failures)
        yield from ordered(spec, pumps, lead, usual, found, SAME)


@drawn("the units' states and the spares each uses, over a round of dates")
def on_order_for_a_fleet_on_the_same_dates(rng):
    """Units that wear out or not, each replaced on the same dates as the
    others if it is up then, and down for a while each time or not at all: the
    spares on order at a random time, and as a demand finds them, of a date's
    demands one after another."""
    every = 1000 * 10 ** rng.uniform(-1, 2)
    stages = int(rng.choice([1, 2, 4]))
    rate = float(stages * 10 ** rng.uniform(-1, 0.2) / every)
    mends, swaps = (
        (
            float(every * 10 ** rng.uniform(-2.3, -0.7))
            if rng.random() < 0.6
            else None
        )
        for _ in range(2)
    )
    fleet, lead = int(rng.choice([2, 3, 5])), every * float(
        rng.uniform(0.2, 2.5)
    )
    # A unit is at a stage of its life, being mended or being replaced; with
    # no time for those it is at once at the first stage of its next life.
    size, new = stages + 2, 0
    failed = new if mends is None else stages
    taken = new if swaps is None else stages + 1
    moves, uses, on = np.zeros((3, size, size))
    for stage in range(stages):
        moves[stage, stage] = -rate
        on[stage, taken] = 1.0
    moves[np.arange(stages - 1), np.arange(1, stages)] = rate
    uses[stages - 1, failed] = rate
    for down, time in ((stages, mends), (stages + 1, swaps)):
        if time is not None:
            moves[down, [down, new]] = -1 / time, 1 / time
    stays = np.diag(np.r_[np.zeros(stages), 1.0, 1.0])
    # In the long run, just after a date: the round that repeats itself.
    turn = moved_on(moves + uses, every) @ (stays + on)
    begins = np.linalg.matrix_power(turn, 2**20)[new]
    begins = begins / begins.sum()

    def used_by_one(most: int):
        """How many a unit uses in a lead time that starts a time after a date,
        from each of some states (the last number: so many or more)."""
        one, more = np.eye(most + 1), np.eye(most + 1, k=1)
        more[-1, -1] = 1.0
        rates = np.kron(one, moves) + np.kron(more, uses)
        date = np.kron(one, stays) + np.kron(more, on)
        round_ = moved_on(rates, every) @ date

        def used(starts, since: float) -> np.ndarray:
            now = np.pad(np.atleast_2d(starts), ((0, 0), (0, size * most)))
            left = lead
            if since + left >= every:
                now = now @ moved_on(rates, every - since) @ date
                left -= every - since
                while left >= every:
                    now, left = now @ round_, left - every
            now = now @ moved_on(rates, left)
            return now.reshape(len(now), most + 1, size).sum(axis=2)

        return used

    for most in (12, 24, 48):
        used = used_by_one(most)
        if used(begins, 0.0)[0, -1] < 1e-17:
            break
    x, w = np.polynomial.legendre.leggauss(24)
    usual = np.zeros(fleet * most + 1)
    found = np.zeros((fleet + 1) * most + 1)
    # A demand finds as many before it, over the long run, as come after one:
    # so those after a unit fails, at any time between the dates (split where
    # the lead time takes in one date more, and closer just after a date), ...
    ends = every * (1 - lead / every % 1)
    for a, b in ((0.0, ends), (ends, every)):
        cuts = a + (b - a) * np.array([0.0, 0.02, 0.2, 1.0])
        for low, high in zip(cuts, cuts[1:]):
            for at, share in zip(
                low + (high - low) * (1 + x) / 2, w * (high - low) / 2
            ):
                now = begins @ moved_on(moves + uses, at)
                any_, after = used([now, np.eye(size)[failed]], at)
                others = a_fleet_of(fleet - 1, any_)
                usual += share / every * added(others, any_)
                fails = share * fleet * now[stages - 1] * rate
                found[: len(usual)] += fails * added(others, after)
    # ... and after each of those replaced on a date, the later ones of the
    # same date first.
    now = begins @ moved_on(moves + uses, every)
    up = now[:stages].sum()
    after, down = used([np.eye(size)[taken], now @ stays], 0.0)
    for replaced in range(1, fleet + 1):
        some = [up * after] * replaced + [down] * (fleet - replaced)
        chance = math.comb(fleet, replaced) * added(*some)
        for later in range(replaced):
            found[later : later + len(chance)] += chance
    spec = {
        "reliability": surv.Gamma.from_params([stages, rate]),
        "repairability": "instant",
        "preventive": {"policy": "block", "interval": every},
    }
    if mends is not None:
        spec["repairability"] = surv.Exponential.from_params([1 / mends])
    if swaps is not None:
        spec["preventive"]["duration"] = surv.Exponential.from_params(
            [1 / swaps]
        )
    yield from ordered(spec, fleet, lead, usual, found / found.sum(), SAME)


def one_spare_for(life: Life, lead: float) -> tuple:
    """One unit and one spare, ordered as it is used: the share of failures
    that find it on the shelf, and of the time the shelf is empty.

    A failure waits for what is left of the lead time since the one before
    it: ``lead`` less the wait of that one and the life since. Those waits
    are a chain, followed on a grid of them."""

    def work(n):
        h = lead / n
        # Waits: none, or in one of n cells, each taken at its middle.
        at = np.r_[0.0, (np.arange(n) + 0.5) * h]
        left = lead - np.arange(n + 1) * h
        by = life.failed(np.maximum(left[None, :] - at[:, None], 0.0))
        by[left[None, :] <= at[:, None]] = 0.0
        moves = np.c_[1 - by[:, 0], by[:, :-1] - by[:, 1:]]
        balance = moves.T - np.eye(n + 1)
        balance[0] = 1.0
        often = np.linalg.solve(balance, np.eye(n + 1)[0])
        apart = often @ at + life.mean
        late = [
            integral(life.lasts, 0, lead - wait, life.offset) for wait in at
        ]
        # The shelf is empty for the lead time after each failure, or until
        # the next failure if that is sooner.
        return np.array([often[0], often @ (at + late) / apart])

    return tuple(float(x) for x in halved(work, 32, agree=1e-5))


@drawn("a chain of the unit's waits")
@drawn_again
def one_spare_for_one_unit(rng):
    """One unit of any life and one spare for it: how often a failure finds
    it on the shelf, and how long the shelf is empty."""
    mean = float(1000 * 10 ** rng.uniform(-1, 2))
    life = a_life(rng, mean, shares=False)
    lead = mean * float(10 ** rng.uniform(-2, 0.3))
    met, empty = one_spare_for(life, lead)
    rbd = in_series({"unit": swapped(life.model())})
    # (An approximation but at a constant rate, which it warns of.)
    ask = Asked(lambda: rbd.spares_stock(lead, fill_rate=0.5)["unit"])
    said = "RepairableRBD.spares_stock "
    yield Answer(
        said + "fill_rate_for one unit's one spare",
        ask.of(lambda stock: stock.fill_rate_for(1)),
        met,
    )
    yield Answer(
        said + "stockout_probability_for one unit's one spare",
        ask.of(lambda stock: stock.stockout_probability_for(1)),
        empty,
    )


@dataclass(frozen=True)
class Part:
    """A part repaired at its base, with a chance, or else at the depot:
    its price, the failures of one a unit of time, how many a system has and
    how many of those it needs; and for each base the chance of repair
    there, its time, and the time of a delivery from the depot."""

    price: float
    rate: float
    has: int
    needs: int
    depot: float
    here: Tuple[float, ...]
    mended: Tuple[float, ...]
    sent: Tuple[float, ...]

    def pipelines(self, systems: np.ndarray, held: int, metric=False):
        """The chance of each number of parts of each base's in repair or
        on order, with ``held`` at the depot (Sherbrooke, "Optimal
        Inventory Modeling of Systems", 2nd ed., 2004, chapters 2 and 3)."""
        numbers = np.arange(400)
        asked = systems * self.has * self.rate
        away = asked * (1 - np.array(self.here))
        steady = asked * np.array(self.here) * np.array(self.mended)
        steady = steady + away * np.array(self.sent)
        depot = stats.poisson.pmf(numbers, away.sum() * self.depot)
        late = np.maximum(numbers - held, 0)
        owed = float(depot @ late)
        varies = float(depot @ (late - owed) ** 2)
        shares = away / (away.sum() or 1.0)
        found = []
        for mean, share in zip(steady + shares * owed, shares):
            more = share**2 * (varies - owed)  # variance above the mean
            if metric or more <= 1e-15 * mean:
                found.append(stats.poisson.pmf(numbers, mean))
            else:
                size = mean**2 / more
                found.append(
                    stats.nbinom.pmf(numbers, size, size / (size + mean))
                )
        return owed, owed / (away.sum() or 1.0), found

    def working(self, pipeline: np.ndarray, held: int, systems: int):
        """The chance that a system at a base has as many of the part as it
        needs. Where it needs them all each place is taken on its own, and
        otherwise the base's holes fall in its places evenly."""
        numbers = np.arange(len(pipeline))
        places = systems * self.has
        if self.needs == self.has:
            owed = pipeline @ np.maximum(numbers - held, 0)
            return max(1 - owed / places, 0.0) ** self.has
        holes = np.clip(numbers - held, 0, places)
        spared = self.has - self.needs
        return pipeline @ stats.hypergeom.cdf(spared, places, self.has, holes)


def the_bases(parts: dict, bases: dict) -> tuple:
    """RePyability's diagram of a system with ``parts``, and its spec of
    them."""
    nodes, votes, specs = {}, {}, {}
    edges, last = [], "s"
    for name, part in parts.items():
        those = [f"{name} {i}" for i in range(part.has)]
        nodes |= {
            each: swapped(exponential(1 / part.rate).model()) for each in those
        }
        edges += [(last, each) for each in those]
        last = f"enough {name}"
        nodes[last], votes[last] = PerfectReliability, part.needs
        edges += [(each, last) for each in those]
        specs[name] = {
            "price": part.price,
            "nodes": those,
            "depot_repair_time": part.depot,
            "base_repair_fraction": dict(zip(bases, part.here)),
            "base_repair_time": dict(zip(bases, part.mended)),
            "ship_time": dict(zip(bases, part.sent)),
        }
    return RepairableRBD([*edges, (last, "t")], nodes, k=votes), specs


#: Expected backorders at each of two bases like each other, 4.8 a week
#: asked for at each, a week's quarter to repair at the depot and a tenth to
#: send: by the depot's stock (a row) and the base's own, 0 to 2.
PUBLISHED = {
    "metric": [
        [1.680, 0.866, 0.366],
        [1.225, 0.519, 0.173],
        [0.880, 0.294, 0.075],
        [0.664, 0.179, 0.036],
        [0.554, 0.129, 0.022],
        [0.506, 0.109, 0.017],
    ],
    "vari-metric": [
        [1.680, 0.866, 0.366],
        [1.225, 0.538, 0.196],
        [0.880, 0.321, 0.098],
        [0.664, 0.198, 0.048],
        [0.554, 0.137, 0.027],
        [0.506, 0.112, 0.018],
    ],
}


@problem(
    "A. Diaz and M. C. Fu, Multi-Echelon Models for Repairable Items: A "
    "Review, University of Maryland, 1995, the tables of the METRIC and the "
    "negative binomial model's numerical example"
)
def two_bases_like_each_other():
    """The expected backorders of a depot and two bases. They are published
    to three places, the last of them not always the nearest, so they are
    held to a thousandth and not to a share of themselves."""
    part = Part(1.0, 4.8, 1, 1, 0.25, (0.0, 0.0), (0.0, 0.0), (0.1, 0.1))
    bases = {"one": 1, "two": 1}
    rbd, specs = the_bases({"part": part}, bases)
    for method, table in PUBLISHED.items():
        for point in rbd.spares_front(
            bases, specs, budget=9.0, method=method, objective="backorders"
        ):
            depot = point.depot_stock["part"]
            for base in bases:
                own = point.base_stock[base]["part"]
                if depot < 6 and own < 3:
                    yield Answer(
                        f"RepairableRBD.spares_front {method} published",
                        point.base_backorders[base]["part"],
                        table[depot][own],
                        size=1.0,
                    )


class OnTheWay:
    """Marginal analysis in the guide's words. Each part's best split of each
    count between the depot and the bases is found, and the counts on the
    lower convex hull of what is lost against the count are kept; the steps
    are taken in the order of the loss they remove per dollar. What is lost
    is the backorders, or the availability at the stocks held of the other
    parts, from which every hull is then drawn again."""

    MOST = 24

    def __init__(self, parts: dict, systems, metric: bool, objective: str):
        self.parts, self.systems = list(parts.values()), systems
        self.shares = systems / systems.sum()
        self.backorders = objective == "backorders"
        numbers = np.arange(400)
        own = np.arange(self.MOST + 1)
        late = np.maximum(numbers - own[:, None], 0)
        # Of each part, by the depot's stock and a base's own.
        self.owed, self.works = [], []
        for part in self.parts:
            pipes = np.array(
                [part.pipelines(systems, held, metric)[2] for held in own]
            )
            owed = pipes @ late.T
            self.owed.append(owed)
            if part.needs == part.has:
                places = systems[:, None] * part.has
                works = np.maximum(1 - owed / places, 0.0) ** part.has
            else:
                works = np.empty(owed.shape)
                for i, many in enumerate(systems * part.has):
                    enough = stats.hypergeom.cdf(
                        part.has - part.needs,
                        many,
                        part.has,
                        np.arange(many + 1),
                    )
                    works[:, i] = (
                        pipes[:, i] @ enough[np.minimum(late, many)].T
                    )
            self.works.append(works)
        self.at = [0] * len(self.parts)
        self.split = [(0,) * (len(systems) + 1)] * len(self.parts)

    def up(self, but: int = -1) -> np.ndarray:
        """Each base's availability (``but`` for one of the parts)."""
        found = np.ones(len(self.systems))
        for j, (works, held) in enumerate(zip(self.works, self.split)):
            if j != but:
                found *= works[held[0], np.arange(found.size), held[1:]]
        return found

    def availability(self) -> float:
        return float(self.shares @ self.up())

    def best(self, j: int) -> tuple:
        """The least lost with each count held of a part, and its split."""
        if self.backorders:
            lost = self.owed[j]
        else:
            others = (self.shares * self.up(but=j))[None, :, None]
            lost = others * (1 - self.works[j])
        n = self.MOST + 1
        least, splits = np.full(n, math.inf), [()] * n
        for depot in range(n):
            here, held = np.zeros(1), [(depot,)]
            for base in lost[depot]:
                room = n - depot
                each = [
                    min(
                        (here[k - own] + base[own], own)
                        for own in range(max(k + 1 - here.size, 0), k + 1)
                    )
                    for k in range(room)
                ]
                held = [
                    (*held[k - own], own) for k, (_, own) in enumerate(each)
                ]
                here = np.array([loss for loss, _ in each])
            for k, loss in enumerate(here):
                if loss < least[depot + k] - 1e-15:
                    least[depot + k], splits[depot + k] = loss, held[k]
        return least, splits

    def until(self, target: float) -> float:
        """What is spent by the first point as available as ``target``."""
        found = [self.best(j) for j in range(len(self.parts))]
        while self.availability() < target:
            steps = []
            for j, (least, _) in enumerate(found):
                here = self.at[j]
                removed = least[here] - least[here + 1 :]
                each = removed / np.arange(1, removed.size + 1)
                # (The last of those as good is a step off the hull's end.)
                more = int(np.argmax(each))
                assert least[here] <= each[more] * (removed.size + 1)
                steps.append((each[more] / self.parts[j].price, j, more + 1))
            _, j, more = max(steps)
            self.at[j] += more
            self.split[j] = found[j][1][self.at[j]]
            if self.backorders:
                continue
            for i in range(len(self.parts)):
                found[i] = self.best(i)
                self.split[i] = found[i][1][self.at[i]]
        return float(
            sum(part.price * n for part, n in zip(self.parts, self.at))
        )


@drawn("the textbook's sums, and every stock tried")
def bases_and_a_depot(rng):
    """Spares held at bases and at a depot behind them: what each stock on
    the way from none is worth, and whether any that costs no more is
    better."""
    count = int(rng.integers(1, 4))
    systems = rng.integers(1, 31, count)
    bases = {f"base {i}": int(n) for i, n in enumerate(systems)}
    scale = float(1000 * 10 ** rng.uniform(-1, 2))
    many = int(rng.integers(1, 4))
    needed = rng.random() < 0.6  # every part, in every system
    objective = "backorders" if needed else "availability"
    parts = {}
    for i in range(many):
        has = int(rng.integers(1 if needed else 2, 4))
        rate = float(10 ** rng.uniform(-2, 0.7)) / (
            scale * systems.sum() * has
        )
        here = [(0.0,) * count, tuple(rng.uniform(0, 1, count))]
        here.append((1.0,) * count)
        parts[f"part {i}"] = Part(
            float(10 ** rng.uniform(0, 3)),
            rate,
            has,
            has if needed else int(rng.integers(1, has)),
            scale * float(rng.uniform(0.1, 1)),
            here[int(rng.integers(0, 3))],
            tuple(scale * rng.uniform(0.02, 1, count)),
            tuple(scale * rng.uniform(0.02, 0.5, count)),
        )
    metric = bool(rng.random() < 0.3)
    method = "metric" if metric else "vari-metric"
    rbd, specs = the_bases(parts, bases)
    most = 7
    # Each part's backorders at each base and its chance of working there,
    # with each number at the depot and at the base.
    owed, works, delays = {}, {}, {}
    for name, part in parts.items():
        for held in range(most + 1):
            _, delay, pipelines = part.pipelines(systems, held, metric)
            delays[name, held] = delay
            for i, pipeline in enumerate(pipelines):
                for own in range(most + 1):
                    late = np.maximum(np.arange(len(pipeline)) - own, 0)
                    owed[name, held, i, own] = float(pipeline @ late)
                    works[name, held, i, own] = part.working(
                        pipeline, own, systems[i]
                    )

    def valued(stocks: dict) -> tuple:
        """The backorders and each base's availability with ``stocks``, the
        depot's first, of each part."""
        late = sum(
            owed[name, held[0], i, own]
            for name, held in stocks.items()
            for i, own in enumerate(held[1:])
        )
        up = [
            math.prod(
                works[name, held[0], i, held[i + 1]]
                for name, held in stocks.items()
            )
            for i in range(count)
        ]
        return late, np.array(up)

    def best(spend: float) -> float:
        """The fewest backorders of any stock that costs no more; or for a
        single part, its best availability."""
        by = {}
        for name in parts:
            by[name] = {}
            for held in itertools.product(range(most + 1), repeat=count + 1):
                if sum(held) <= most:
                    late, up = valued({name: held})
                    if objective == "availability":
                        late = -float(up @ systems / systems.sum())
                    least = by[name].get(sum(held), math.inf)
                    by[name][sum(held)] = min(late, least)
        prices = [part.price for part in parts.values()]
        return min(
            sum(by[name][n] for name, n in zip(parts, numbers))
            for numbers in itertools.product(range(most + 1), repeat=many)
            if np.dot(prices, numbers) <= spend * (1 + 1e-12)
        )

    # As much as buys a few of any part, and no more than ``most`` of one.
    budget = most * min(part.price for part in parts.values())
    front = functools.cache(
        lambda: rbd.spares_front(bases, specs, budget=budget, method=method)
    )
    said = f"RepairableRBD.spares_front {method} "
    points = front()
    for point in points[:: max(1, len(points) // 4)]:
        stocks = {
            name: (
                point.depot_stock[name],
                *(point.base_stock[base][name] for base in bases),
            )
            for name in parts
        }
        late, up = valued(stocks)
        spend = sum(
            part.price * sum(stocks[name]) for name, part in parts.items()
        )
        yield Answer(said + "spend", point.spend, spend)
        yield Answer(said + "backorders", point.backorders, late)
        yield Answer(
            said + "base_availability",
            [point.base_availability[base] for base in bases],
            up,
        )
        yield Answer(
            said + "availability",
            point.availability,
            up @ systems / systems.sum(),
        )
        yield Answer(
            said + "depot_delay",
            [point.depot_delay[name] for name in parts],
            [delays[name, stocks[name][0]] for name in parts],
        )
    point = points[-1]
    if objective == "backorders":
        yield Answer(
            said + "fewest backorders", point.backorders, best(point.spend)
        )
    elif many == 1:
        yield Answer(
            said + "best availability", point.availability, -best(point.spend)
        )
    # The first point on the way with the availability asked for.
    way = OnTheWay(parts, systems, metric, objective)
    least = way.availability()
    target = least + (point.availability - least) * float(rng.uniform(0, 1))
    target *= 1 - 1e-12  # (it may be that of the first)
    spend = way.until(target)
    yield Answer(
        "RepairableRBD.spares_allocation spend",
        lambda: rbd.spares_allocation(
            bases, specs, target_availability=target, method=method
        ).spend,
        spend,
    )


@drawn("the textbook's sums, each base's demand its own")
def bases_worked_harder(rng):
    """The spares of bases that work their systems harder than others, one of
    them perhaps not at all: what stocks held there and at the depot give."""
    count = int(rng.integers(2, 5))
    systems = rng.integers(1, 31, count)
    bases = {f"base {i}": int(n) for i, n in enumerate(systems)}
    scale = float(1000 * 10 ** rng.uniform(-1, 2))
    drawn_parts, worked = {}, {}
    for i in range(int(rng.integers(1, 4))):
        has = int(rng.integers(1, 4))
        harder = 10 ** rng.uniform(-1, 1, count)
        if rng.random() < 0.3:
            harder[0] = 0.0
        rate = float(10 ** rng.uniform(-2, 0.7)) / (
            scale * (systems @ harder) * has
        )
        drawn_parts[f"part {i}"] = Part(
            1.0,
            rate,
            has,
            has,
            scale * float(rng.uniform(0.1, 1)),
            tuple(rng.uniform(0, 1, count)),
            tuple(scale * rng.uniform(0.02, 1, count)),
            tuple(scale * rng.uniform(0.02, 0.5, count)),
        )
        worked[f"part {i}"] = harder
    metric = bool(rng.random() < 0.3)
    rbd, specs = the_bases(drawn_parts, bases)
    given = rng.random() < 0.5
    up = np.ones(count)
    late = np.zeros(count)
    stocks = {}
    for name, part in drawn_parts.items():
        rates = part.rate * worked[name]
        held = stocks[name] = rng.integers(0, 4, count + 1)
        of_its_own = replace(part, rate=rates)
        *_, pipelines = of_its_own.pipelines(systems, held[0], metric)
        *_, plain = of_its_own.pipelines(systems, held[0], True)
        for i, own in enumerate(held[1:]):
            pipeline = pipelines[i]
            if abs(pipeline @ np.arange(400) - plain[i] @ np.arange(400)) > (
                1e-9 * (plain[i] @ np.arange(400))
            ):
                # A negative binomial that is all but a Poisson: scipy's has
                # lost its digits, and even its mean.
                pipeline = plain[i]
            late[i] += pipeline @ np.maximum(np.arange(len(pipeline)) - own, 0)
            up[i] *= part.working(pipeline, own, systems[i])
        # Its own rates, or how many times the diagram's they are.
        if given:
            rates = dict(zip(bases, part.has * rates))
            specs[name]["demand_rate"] = rates
        else:
            specs[name]["demand_factor"] = dict(zip(bases, worked[name]))
    ask = functools.cache(
        lambda: rbd.spares_allocation(
            bases,
            specs,
            method="metric" if metric else "vari-metric",
            depot_stock={name: int(held[0]) for name, held in stocks.items()},
            base_stock={
                base: {name: int(held[i]) for name, held in stocks.items()}
                for i, base in enumerate(bases, 1)
            },
        )
    )
    said = "RepairableRBD.spares_allocation "
    yield Answer(
        said + "base_backorders at rates of their own",
        lambda: [sum(ask().base_backorders[base].values()) for base in bases],
        late,
    )
    yield Answer(
        said + "base_availability at rates of their own",
        lambda: [ask().base_availability[base] for base in bases],
        up,
    )


@drawn("the machine repairman's closed form (Palm's theorem)")
def bases_that_ask_for_less_as_they_wait(rng):
    """Bases whose systems ask for no more of a part they wait for, each
    part back after a time of its own (with nothing held at the depot): how
    many wait, and the availability."""
    count = int(rng.integers(1, 4))
    systems = rng.integers(1, 31, count)
    bases = {f"base {i}": int(n) for i, n in enumerate(systems)}
    scale = float(1000 * 10 ** rng.uniform(-1, 2))
    up, late = np.ones(count), np.zeros(count)
    parts, stocks = {}, {}
    for number in range(int(rng.integers(1, 4))):
        has = int(rng.integers(1, 4))
        load = float(10 ** rng.uniform(-2, 0.7))  # of one place
        here = float(rng.choice([0.0, rng.uniform(0, 1), 1.0]))
        mended, depot = scale * rng.uniform(0.02, 1, 2)
        sent = scale * float(rng.uniform(0.02, 0.5))
        time = here * mended + (1 - here) * (depot + sent)
        name = f"part {number}"
        parts[name] = {
            "price": 1.0,
            "quantity": has,
            "demand_rate": has * load / time,
            "base_repair_fraction": here,
            "base_repair_time": mended,
            "depot_repair_time": depot,
            "ship_time": sent,
        }
        stocks[name] = rng.integers(0, 5, count)
        for i, held in enumerate(stocks[name]):
            places = systems[i] * has
            waits = np.maximum(np.arange(held + places + 1) - held, 0)
            logs = np.log((places - waits[:-1]) * load)
            logs = np.r_[
                0.0, np.cumsum(logs - np.log(1 + np.arange(waits.size - 1)))
            ]
            chance = np.exp(logs - logs.max())
            mean = float(chance @ waits / chance.sum())
            late[i] += mean
            up[i] *= (1 - mean / places) ** has
    rbd = in_series({"unit": swapped(exponential(scale).model())})
    ask = functools.cache(
        lambda: rbd.spares_allocation(
            bases,
            parts,
            waiting_demand="part",
            base_stock={
                base: {name: int(held[i]) for name, held in stocks.items()}
                for i, base in enumerate(bases)
            },
        )
    )
    said = "RepairableRBD.spares_allocation "
    yield Answer(
        said + "base_backorders of systems that ask for less",
        lambda: [sum(ask().base_backorders[base].values()) for base in bases],
        late,
    )
    yield Answer(
        said + "base_availability of systems that ask for less",
        lambda: [ask().base_availability[base] for base in bases],
        up,
    )


@drawn("the textbook's sums, and every stock tried")
def one_base_s_best_stocks(rng):
    """The spares of a base with a depot of its own, for systems that need
    every part, some of them in a sub-system: whether each stock on the way
    from none is worth the most that its price buys."""
    systems = np.array([int(rng.integers(1, 21))])
    bases = {"base": int(systems[0])}
    scale = float(1000 * 10 ** rng.uniform(-1, 2))
    parts, specs, diagrams = {}, {}, {}
    for i in range(int(rng.integers(1, 4))):
        has = int(rng.integers(1, 3))
        name = f"part {i}"
        part = parts[name] = Part(
            float(rng.integers(1, 6)),
            float(10 ** rng.uniform(-2, 0.7)) / (scale * systems[0] * has),
            has,
            has,
            scale * float(rng.uniform(0.1, 1)),
            (float(rng.choice([0.0, rng.uniform(0, 1), 1.0])),),
            (scale * float(rng.uniform(0.02, 1)),),
            (scale * float(rng.uniform(0.02, 0.5)),),
        )
        those = [f"{name} {j}" for j in range(has)]
        life = swapped(exponential(1 / part.rate).model())
        own = dict.fromkeys(those, life)
        if rng.random() < 0.5:
            diagrams[name] = in_series(own)
            those = [(name, each) for each in those]
        else:
            diagrams |= own
        specs[name] = {
            "price": part.price,
            "nodes": those,
            "depot_repair_time": part.depot,
            "base_repair_fraction": part.here[0],
            "base_repair_time": part.mended[0],
            "ship_time": part.sent[0],
        }
    rbd = in_series(diagrams)
    budget = 12
    # The most that each number of a part gives, wherever it is held, and
    # then of all of them at each spend.
    most = np.ones(budget + 1)
    for part in parts.values():
        works = np.zeros(budget + 1)
        for held in range(int(budget // part.price) + 1):
            _, _, (pipeline,) = part.pipelines(systems, held)
            for own in range(int(budget // part.price) + 1 - held):
                spend = int((held + own) * part.price)
                works[spend] = max(
                    works[spend], part.working(pipeline, own, systems[0])
                )
        most = np.array(
            [
                max(
                    most[spend - spent] * works[spent]
                    for spent in range(spend + 1)
                )
                for spend in range(budget + 1)
            ]
        )
    most = np.maximum.accumulate(most)
    said = "RepairableRBD.spares_front "
    for point in rbd.spares_front(
        bases, specs, budget=float(budget), objective="log-availability"
    ):
        yield Answer(
            said + "best availability at one base",
            point.availability,
            most[int(point.spend)],
        )
