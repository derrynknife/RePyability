"""What to do with a unit: how often to replace or to test it, over any
interval or a few, within a limit, at a discount or until it is given up; and
how many of it to buy to be sure enough of its downtime.

The right answers come from its renewal cycle, summed over all it may do
(``lives``), from the renewals of a fixed time (``lives.replacements``,
``kept.Kept``), or from a Markov chain's closed form. A choice is judged by
what it comes to by them, against the best there is.
"""

import functools
import math
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np
import surpyval as surv
from scipy import special, stats

from repyability.maintenance import (
    AgePolicy,
    BlockPolicy,
    Inspection,
    Prices,
    UnitPlan,
)
from repyability.tests.accuracy.kept import Kept
from repyability.tests.accuracy.lives import (
    Life,
    a_life,
    few_digits,
    integral,
    least,
    replacements,
)
from repyability.tests.accuracy.money import an_amount
from repyability.tests.accuracy.repairable import a_life as staged_life
from repyability.tests.accuracy.repairable import a_time
from repyability.tests.accuracy.single_parts import a_rate, eac, prices
from repyability.tests.accuracy.standard import Answer, drawn
from repyability.tests.accuracy.systems import Unit


def tests_to_find(life: Life, first: float, runs: float) -> float:
    """The mean number of tests of a new unit up to the one that finds it
    failed, the first at the age ``first`` and the rest ``runs`` apart: a sum
    over the tests, and past ten thousand of them the integral they are the
    midpoints of."""
    ages = first + runs * np.arange(10_000)
    found = 1.0 + float(life.lasts(ages).sum())
    last = float(ages[-1]) + runs / 2
    if last < life.ends:
        found += integral(life.lasts, last, life.ends) / runs
    return found


@dataclass(frozen=True)
class Cycled:
    """A unit with one task: replaced at an age, or tested as often, its
    failures hidden until then. ``mends`` and ``takes`` are the mean times of
    a repair and of the task, ``failed`` and ``price`` what each costs, and
    ``lost`` what a unit of time down does. Where it is ``tested``, both
    times are fixed ones, over by the next test. ``finds`` is the share of
    the failures that a test finds, but for the full tests ``full`` apart,
    which find them all."""

    life: Life
    tested: bool
    mends: float
    takes: float
    failed: float
    price: float
    lost: float
    finds: float = 1.0
    full: float = 0.0

    def by(self, every: float) -> tuple:
        """What it costs a unit of time, and the share of the time it is
        down, with its task ``every`` so long (``inf``: never done)."""
        life = self.life
        if self.tested:
            if math.isinf(every):
                return self.lost, 1.0
            runs = every - self.takes
            if self.finds < 1:
                tests = self.in_steps(every)
            else:
                tests = tests_to_find(life, runs - self.mends, runs)
            down = 1 - (1 - life.dead) * life.mean / (tests * every)
            spent = (self.price + self.failed / tests) / every
            return spent + self.lost * down, down
        until = min(every, life.ends)
        up = life.time_to(until)
        if life.never and every > until:
            up += life.never * (every - until)
        lasts = life.never
        if math.isfinite(every):
            lasts = float(life.lasts(every))
        down = self.mends * (1 - lasts) + self.takes * lasts
        spent = self.failed * (1 - lasts) + self.price * lasts
        return (spent + self.lost * down) / (up + down), down / (up + down)

    def in_steps(self, every: float) -> float:
        """The mean number of tests from one that finds it failed to the
        next, where only one in ``n`` finds all there is to find: by how many
        tests after a full one it is put in, a Markov chain."""
        n = round(self.full / every)
        k = np.arange(1, int(self.life.ends / every) + 2)
        lasts = np.r_[1.0, self.life.lasts(k * every)]
        fails = -np.diff(lasts)
        # Those that fail so many tests after they are put in, but for whole
        # rounds; and the tests until they do.
        after = np.bincount(k % n, fails, n)
        until = float(fails @ k)
        # From j tests after a full one, one fails i after a full one.
        i = np.arange(n)
        chance = after[(i - i[:, None]) % n]
        seen = np.where(i == 0, 1.0, self.finds)
        moves = chance * seen
        moves[:, 0] += chance @ (1 - seen)
        lasting = until + chance @ ((1 - seen) * (-i % n))
        balance = moves.T - np.eye(n)
        balance[0] = 1.0
        share = np.linalg.solve(balance, np.eye(n)[0])
        return float(share @ lasting)

    def at(self, every: float, rate: float) -> float:
        """What it costs a unit of time for ever, discounted at ``rate``:
        mended, replaced and tested in no time."""
        life = self.life
        if not self.tested:
            return eac(life, self.price, self.failed, rate, every)
        if math.isinf(every):
            # (It fails once, and is down from then on.)
            return self.lost * life.failures_to(life.ends, rate)
        n = np.arange(1, int(life.ends / every) + 2)
        lasts = np.r_[1.0, life.lasts(n * every)]
        now = np.exp(-rate * n * every)
        found, tests = float(now @ -np.diff(lasts)), float(now @ lasts[:-1])
        down = (life.failures_to(life.ends, rate) - found) / rate
        spent = self.price * tests + self.failed * found + self.lost * down
        return rate * spent / (1 - found)


def the_best(cost: Callable, tried, closed: bool) -> float:
    """The least that ``cost`` comes to at the times ``tried``, or, unless
    those are all there are (``closed``), between them: ``inf`` where a limit
    is not kept, which it may be up to some time or from it on."""
    found = np.array([cost(every) for every in tried])
    best = [float(found.min())]
    if closed or not np.isfinite(found).any():
        return best[0]
    kept, last = np.isfinite(found), len(tried) - 1
    for i in np.flatnonzero(kept[1:] != kept[:-1]):
        inside, outside = tried[i + (not kept[i])], tried[i + kept[i]]
        for _ in range(60):
            middle = (inside + outside) / 2
            if math.isfinite(cost(middle)):
                inside = middle
            else:
                outside = middle
        best.append(cost(inside))
    for i in np.argsort(found)[:3]:
        low, high = tried[max(i - 1, 0)], tried[min(i + 1, last)]
        best.append(cost(least(cost, low, high, points=9, thirds=40)[0]))
    return min(best)


def all_times(life: Life, shortest: float) -> list:
    """Times spaced by their logarithm, from the shortest there may be to
    one that no unit but those that never fail outlasts."""
    times = np.geomspace(max(1e-3 * life.mean, shortest), life.ends, 300)
    kinks = [life.offset] if life.offset > times[0] else []
    return sorted([*times.tolist(), *kinks])


def some_times(rng, unit: Cycled, shortest: float) -> list:
    """A few times to choose from, up to ten mean lives, and perhaps never
    (which a test is not allowed to be)."""
    mean = unit.life.mean
    low = max(1e-2 * mean, shortest)
    found = low * (10 * mean / low) ** rng.random(int(rng.integers(3, 8)))
    times = sorted({few_digits(float(x)) for x in found})
    return times + [math.inf] * bool(rng.random() < 0.3 and not unit.tested)


def of_length(rng, mean: float, fixed: bool = False):
    """The model of a time of a mean length, fixed or not; none for none."""
    if not mean:
        return "instant"
    kind = "fixed" if fixed else str(rng.choice(["fixed", "gamma", "exp"]))
    if kind == "gamma":
        stages = float(10 ** rng.uniform(-0.5, 1))
        return surv.Gamma.from_params([stages, stages / mean])
    if kind == "exp":
        return surv.Exponential.from_params([1 / mean])
    return surv.ExactEventTime.from_params([mean])


def a_unit_with_a_task(rng, timed: bool) -> tuple:
    """A ``Cycled`` unit, the shortest its task may be apart, and its plan's
    ways of being mended and of doing the task."""
    mean = float(1000 * 10 ** rng.uniform(-1, 2))
    tested = bool(rng.random() < 0.5)
    planned, unplanned = prices(rng)
    lost = unplanned / mean * float(10 ** rng.uniform(-1, 3))
    life = a_life(rng, mean)
    mends = takes = shortest = 0.0
    if tested:
        # (None that never fails: it would be left working in the end. And
        # not so dear a time down that it is best tested all the time.)
        life = replace(life, never=0.0)
        lost = min(lost, 1e3 * planned / mean)
    if timed:
        # (The best time between tests takes minutes to find with long ones.)
        far = (-4, -1) if tested else (-5, 0)
        mends, takes = mean * 10 ** rng.uniform(*far, 2)
    if timed and tested:
        # (Only a plain life is tested in some time, or its tests refused.)
        life = Life(((1.0, *life.modes[-1][1:]),), life.offset)
        while life.spread > 1.2:  # (Each time takes seconds with a wide one.)
            life = a_life(rng, mean, wears=True, shares=False)
            life = Life(((1.0, *life.modes[-1][1:]),), life.offset)
        shortest = 1.01 * (mends + takes)
    unit = Cycled(life, tested, mends, takes, unplanned, planned, lost)
    lengths = [of_length(rng, time, tested) for time in (mends, takes)]
    return unit, shortest, lengths


def as_planned(unit: Cycled, lengths, **more) -> UnitPlan:
    """The plan of a unit, as a user gives it."""
    repair, takes = lengths
    task = (Inspection if unit.tested else AgePolicy)(
        interval=more.pop("interval", unit.life.mean),
        cost=unit.price,
        duration=takes,
        **more,
    )
    return UnitPlan(
        unit.life.model(),
        repair,
        tasks=(task,),
        prices=Prices(replace=unit.failed, downtime=unit.lost),
    )


@drawn("its renewal cycle, for every time between its tasks, or a few")
def how_often_to_do_its_task(rng):
    """The age to replace a unit at, or the time between its tests, whose
    cost a unit of time is the least: of all there are or of those allowed,
    and perhaps of those that keep it up for enough of the time; or the one
    that keeps it up the most for no more than a cost."""
    timed = bool(rng.random() < 0.5)
    unit, shortest, lengths = a_unit_with_a_task(rng, timed)
    mean, more, never = unit.life.mean, {}, True
    # (The search takes minutes where a test takes time.)
    closed = timed and unit.tested or bool(rng.random() < 0.5)
    if closed:
        tried = some_times(rng, unit, shortest)
    else:
        tried = all_times(unit.life, shortest)
    if unit.tested and not timed and rng.random() < 0.4:
        # Tests that do not find it all, and now and then one that does.
        part = few_digits(mean * float(10 ** rng.uniform(-1, 0.5)) / 60)
        finds = float(rng.uniform(0.3, 0.99))
        unit = replace(unit, finds=finds, full=60 * part)
        more = {"coverage": finds, "full_test": 60 * part}
        more["interval"] = 60 * part
        ways = [1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30, 60]
        # (Of a few alone: the search of them all takes a minute or more.)
        ways = sorted(rng.choice(ways, 4, replace=False).tolist())
        tried = [60 * part / n for n in reversed(ways)]
        closed, never = True, False
    plan = as_planned(unit, lengths, **more)
    finite = [every for every in tried if math.isfinite(every)]
    target = str(rng.choice(["", "min_availability", "max_cost_rate"]))
    cost, down = unit.by(finite[int(rng.integers(len(finite)))])
    limit = cost if target == "max_cost_rate" else down
    limit *= float(rng.uniform(1.01, 1.3))
    if not down or target == "min_availability" and limit > 0.9:
        target = ""
    options = {"allowed": tried} if closed else {}
    if target:
        options[target] = limit if target == "max_cost_rate" else 1 - limit

    def judged(every, slack=0.0) -> float:
        """What is to be the least with its task ``every`` so long, if it
        keeps the limit."""
        cost, down = unit.by(every)
        met = {"max_cost_rate": cost, "min_availability": down}.get(target, 0)
        if met > (1 + slack) * limit:
            return math.inf
        return down if target == "max_cost_rate" else cost

    best = the_best(judged, finite, closed)
    if never and (not closed or math.inf in tried):
        best = min(best, judged(math.inf))
    kind = "inspection" if unit.tested else "replacement"
    ask = functools.cache(
        functools.partial(getattr(plan, f"optimal_{kind}_interval"), **options)
    )

    def chosen() -> float:
        return ask().intervals["unit"]

    said = f"UnitPlan.optimal_{kind}_interval "
    yield Answer(said + "choice", lambda: judged(chosen(), 1e-3), best)

    def own_words():
        """What it says of its own choice, over what that comes to."""
        given = np.array([ask().cost_rate, 1 - ask().availability])
        right = np.array(unit.by(chosen()))
        return np.where(
            right > 0, given / np.where(right, right, 1), 1 + given
        )

    yield Answer(said + "cost_rate and availability", own_words, 1.0)


@drawn("its renewal cycle, each cost discounted, for every time or a few")
def how_often_at_a_discount(rng):
    """The age to replace a unit at, or the time between its tests, whose
    equivalent annual cost for ever is the least."""
    unit, shortest, lengths = a_unit_with_a_task(rng, timed=False)
    plan = as_planned(unit, lengths)
    rate = a_rate(rng) or math.log1p(0.07) / 8760
    # (Over all times, the search takes minutes for a life of a long tail.)
    closed = bool(rng.random() < 0.5 or unit.tested and unit.life.spread > 1)
    if closed:
        tried = some_times(rng, unit, shortest)
    else:
        tried = [*all_times(unit.life, shortest), math.inf]
    finite = [every for every in tried if math.isfinite(every)]

    def cost(every) -> float:
        return unit.at(every, rate)

    best = the_best(cost, finite, closed)
    if math.inf in tried:
        best = min(best, cost(math.inf))
    # (What a unit that is down does not earn is worked out on average.)
    earns = 0.0 if unit.tested else an_amount(rng) / unit.life.mean
    kind = "inspection" if unit.tested else "replacement"
    ask = functools.cache(
        lambda: getattr(plan, f"optimal_{kind}_interval")(
            allowed=tried if closed else None,
            objective="eac",
            discount_rate=rate,
            value_rate=earns,
        )
    )
    said = f"UnitPlan.optimal_{kind}_interval eac "
    yield Answer(said + "choice", lambda: cost(ask().intervals["unit"]), best)
    yield Answer(
        said + "objective_value",
        lambda: (ask().objective_value + earns)
        / cost(ask().intervals["unit"]),
        1.0,
        size=1 + earns / best if best else None,
    )


@drawn("its renewals up to the end, on a grid or a stage at a time")
def how_often_until_it_is_given_up(rng):
    """The age to replace a unit at, or the time between its tests, of a few,
    that leaves the most of what it earns by the time it is given up."""
    mean = float(1000 * 10 ** rng.uniform(-1, 2))
    steps = 24 * int(rng.integers(1, 6))
    step = few_digits(mean * float(10 ** rng.uniform(-1, 1)) / steps)
    until, rate = steps * step, a_rate(rng)
    planned, unplanned = prices(rng)
    lost = unplanned / mean * float(10 ** rng.uniform(-1, 2))
    earns = an_amount(rng) / mean
    span = -math.expm1(-rate * until) / rate if rate else until
    tested = bool(rng.random() < 0.5)
    # (Whole parts of the time it is kept, and longer ones, among them.)
    tried = {int(steps * 10 ** rng.uniform(-1.3, 0.2)) + 1 for _ in range(4)}
    tried |= {steps // int(n) for n in rng.integers(1, 9, 3)}
    if tested:
        life = staged_life(rng, mean, most=4, one=True)
        repair = off = None
        if rng.random() < 0.5:
            repair, off = (
                a_time(
                    rng, step * float(rng.uniform(0.001, 0.03)), 2, one=True
                )
                for _ in range(2)
            )
        unit = Unit(life, repair, None, tested=(1, 1, off, 1.0, 1))
        lengths = [
            time.model() if time else "instant" for time in (repair, off)
        ]
    else:
        life, lengths = a_life(rng, mean), ["instant"] * 2
    tried = sorted(tried)

    @functools.cache
    def spent(every: int) -> tuple:
        """What its failures, its tasks and its time down cost, and the time
        down, in the money of the start."""
        if tested:
            kept = Kept(
                unit, np.ones(steps), np.arange(every, steps, every), step
            )
            seen = kept.by_period([steps], rate * step)
            found = (
                float(seen[name][0]) if name in seen else 0.0
                for name in ("corrective", "inspections", "downtime")
            )
            failures, tasks, down = found
        else:
            age = every * step if every < steps else None
            failures, tasks = replacements(life, until, 0.0, rate, age, step)
            down = 0.0
        return unplanned * failures + planned * tasks + lost * down, down

    plan = as_planned(
        Cycled(life, tested, 0, 0, unplanned, planned, lost), lengths
    )
    kind = "inspection" if tested else "replacement"
    ask = functools.cache(
        lambda: getattr(plan, f"optimal_{kind}_interval")(
            allowed=[every * step for every in tried],
            objective="npv",
            discount_rate=rate,
            value_rate=earns,
            horizon=until,
        )
    )

    def chosen() -> int:
        return round(ask().intervals["unit"] / step)

    def worth(every) -> float:
        cost, down = spent(every)
        return earns * (span - down) - cost

    best = max(tried, key=worth)
    size = earns * span + spent(best)[0]
    said = f"UnitPlan.optimal_{kind}_interval npv "
    # (Its choice is worth as much as the best but for some of the costs.)
    yield Answer(
        said + "choice",
        lambda: worth(chosen()),
        worth(best),
        size=earns * spent(best)[1] + spent(best)[0],
    )
    yield Answer(
        said + "objective_value",
        lambda: ask().objective_value - worth(chosen()),
        0.0,
        size=size,
    )


class AllDown:
    """How long ``copies`` of a unit are all down at once, in a time
    ``until``: each fails and is mended at constant rates, and all are up at
    0. The chain of how many are down is followed at the pace of its fastest
    state, whose changes come at random: of ``n`` of them, ``k`` of the
    ``n + 1`` stretches between which are spent all down, those last a share
    of the time that is a beta variable's (de Souza e Silva and Gail 1986)."""

    def __init__(self, copies: int, fails: float, mends: float, until: float):
        down = np.arange(copies + 1)
        out, back = (copies - down) * fails, down * mends
        pace = float((out + back).max())
        steps = np.diag(1 - (out + back) / pace)
        steps += np.diag(out[:-1] / pace, 1) + np.diag(back[1:] / pace, -1)
        often = pace * until
        most = int(often + 12 * math.sqrt(often) + 40)
        # By how many stretches all down, and how many are down now.
        now = np.zeros((most + 2, copies + 1))
        now[0, 0] = 1.0
        found = []
        for n in range(most + 1):
            weight = stats.poisson.pmf(n, often)
            chance = now[: n + 2].sum(axis=1) * weight
            k = np.flatnonzero(chance > 1e-15)
            found.append((np.full(k.size, n), k, chance[k]))
            now = now @ steps
            now[1:, -1] = now[:-1, -1].copy()
            now[0, -1] = 0.0
        self.until = until
        self.n, self.k, self.chance = map(np.concatenate, zip(*found))
        share = self.k / (self.n + 1)
        self.mean = until * float(self.chance @ share)
        square = share * (self.k + 1) / (self.n + 2)
        square = until**2 * float(self.chance @ square)
        self.spread = math.sqrt(max(square - self.mean**2, 0.0))

    def within(self, time: float) -> float:
        """The chance that it is at most ``time`` in all."""
        if time < 0 or time >= self.until:
            return float(time >= self.until)
        some, share = self.k > 0, time / self.until
        k, n = self.k[some], self.n[some]
        less = special.betainc(k, np.maximum(n + 1 - k, 1e-300), share)
        return float(self.chance[~some].sum() + self.chance[some] @ less)

    def bad(self, level: float) -> float:
        """The time that it is within with the chance ``level``."""
        low, high = 0.0, self.until
        if self.within(0.0) >= level:
            return 0.0
        for _ in range(60):
            middle = (low + high) / 2
            low, high = (
                (low, middle)
                if self.within(middle) >= level
                else (middle, high)
            )
        return high


@drawn("closed form: how long a Markov chain is in one of its states")
def what_to_spend_to_be_sure(rng):
    """What to buy to be sure enough that a bad run of a unit is down for no
    longer than a limit, copies of it or better ones, and how bad it is with
    each."""
    mean = float(1000 * 10 ** rng.uniform(-1, 2))
    until = mean * float(10 ** rng.uniform(-0.3, 1))
    fails, mends = 1 / mean, 1 / (mean * float(10 ** rng.uniform(-2.3, -0.3)))
    level, runs = float(rng.choice([0.8, 0.9, 0.95])), 1000
    noise = math.sqrt(level * (1 - level) / runs)
    price, most = an_amount(rng), 3
    kinds = 1 + int(rng.random() < 0.6)  # (With better ones to be had.)
    lasts = float(10 ** rng.uniform(0.2, 1.5))
    dearer = price * float(10 ** rng.uniform(-1, 0.5))
    # By how many copies there are, and whether they are of the better kind:
    # how long all are down, and what they cost more than the unit alone.
    each, costs = {}, {}
    for better in range(kinds):
        for copies in range(most + 1):
            design = copies, better
            own = fails / lasts**better
            each[design] = AllDown(copies + 1, own, mends, until)
            costs[design] = copies * price + better * (1 + copies) * dearer
    some = most * better + int(rng.integers(most))
    limit = list(each.values())[some].bad(level) or until / 1000
    limit *= float(rng.uniform(0.3, 1.5))
    life = surv.Exponential.from_params([fails])
    plan = UnitPlan(life, surv.Exponential.from_params([mends]))
    offer = {
        "reliability": surv.Exponential.from_params([fails / lasts]),
        "cost": dearer,
    }
    ask = functools.cache(
        lambda: plan.least_spend_for_downtime(
            until,
            limit,
            level=level,
            redundancy={"unit": price},
            max_units={"unit": most},
            upgrades={"unit": offer} if kinds > 1 else None,
            mc_samples=runs,
            seed=1,
        )
    )
    said = "UnitPlan.least_spend_for_downtime "

    def of(design) -> tuple:
        """Its copies, and whether they are better ones."""
        return design.copies["unit"], design.upgrades.get("unit") or 0

    def by_design(measure):
        """``measure`` of each design that no other found beats."""
        return np.array([measure(d, each[of(d)]) for d in ask().frontier])

    def reached(design, truth):
        near = 1e-9 * until
        low, high = design.estimate - near, design.estimate + near
        return np.clip(level, truth.within(low), truth.within(high))

    yield Answer(
        said + "estimate",
        lambda: by_design(reached),
        level,
        standard_error=noise,
    )

    def surely(design, truth):
        # (The bound is above the bad run by some 1.64 times the noise.)
        return min(truth.within(design.bound + 1e-9 * until), level + noise)

    yield Answer(
        said + "bound",
        lambda: by_design(surely),
        level + noise,
        standard_error=noise,
    )
    yield Answer(
        said + "mean",
        lambda: by_design(
            lambda d, truth: (d.unplanned["mean_hours"] - truth.mean)
            / (truth.spread + truth.mean + 1e-9 * until)
        ),
        0.0,
        standard_error=1 / math.sqrt(runs),
    )
    yield Answer(
        said + "spend of each",
        lambda: [d.spend - costs[of(d)] for d in ask().frontier],
        0.0,
        size=price + dearer,
    )
    met = {design: truth.within(limit) for design, truth in each.items()}
    clear = [d for d, chance in met.items() if chance > level + 7 * noise]
    if clear:
        yield Answer(said + "met", lambda: ask().met, 1.0)
        least = min(costs[design] for design in clear)
        yield Answer(
            # What its choice costs, if no less than the least.
            said + "spend",
            lambda: max(ask().design.spend, least),
            least,
        )
    yield Answer(
        said + "design",
        lambda: min(met[of(ask().design)], level) if ask().met else level,
        level,
        standard_error=noise,
    )


@drawn("its states followed a step at a time (kept.Kept)")
def how_often_to_replace_to_be_down_less(rng):
    """How long a unit replaced on fixed dates is down, and what replacing it
    more often costs, at each interval that a search for the least to spend
    tries."""
    steps, runs = 240, 1000
    mean = float(1000 * 10 ** rng.uniform(-1, 2))
    step = few_digits(mean * float(10 ** rng.uniform(-0.3, 1)) / steps)
    life = staged_life(rng, mean, most=4, one=True)
    repair = a_time(rng, mean * float(10 ** rng.uniform(-3, 0)), 3, one=True)
    unit = Unit(life, repair, (1, None))
    tried = np.sort(rng.choice(np.arange(6, 121), 3, replace=False))[::-1]
    price = an_amount(rng)

    @functools.cache
    def at(every: int) -> tuple:
        """The time it is down and the replacements in the time, and how far
        each goes from its mean."""
        done = np.arange(every, steps, every)
        kept, found = Kept(unit, np.ones(steps), done, step), []
        for count in ("downtime", "preventive"):
            each = float(kept.by_period([steps])[count][0])
            square = float(kept.squares([steps], count)[0])
            varies = math.sqrt(max(square - each**2, 0.0))
            # (No less than what one run in all of them may bring.)
            most = square / max(each, 1e-300)
            varies = max(varies, most / math.sqrt(runs))
            found += [each, varies / math.sqrt(runs)]
        return tuple(found)

    plan = UnitPlan(
        life.model(),
        repair.model(),
        (BlockPolicy(int(tried[0]) * step, cost=price),),
    )
    ask = functools.cache(
        lambda: plan.least_spend_for_downtime(
            steps * step,
            1e-9 * step,
            level=0.9,
            intervals={"unit": [int(every) * step for every in tried]},
            mc_samples=runs,
            seed=1,
        )
    )

    def by_design(measure) -> np.ndarray:
        """``measure`` of each design it gives, in the runs' errors."""
        found = []
        for design in ask().frontier:
            every = design.intervals["unit"] or tried[0] * step
            found.append(measure(design, at(round(every / step))))
        return np.array(found)

    first = at(int(tried[0]))

    def down(design, right) -> float:
        hours = design.planned["mean_hours"] + design.unplanned["mean_hours"]
        return (hours - right[0]) / right[1]

    def dearer(design, right) -> float:
        more = design.spend / price - (right[2] - first[2])
        return more / math.hypot(right[3], first[3])

    said = "UnitPlan.least_spend_for_downtime "
    for words, measure in (("mean, intervals", down), ("spend", dearer)):
        yield Answer(
            said + words,
            functools.partial(by_design, measure),
            0.0,
            standard_error=1.0,
        )
