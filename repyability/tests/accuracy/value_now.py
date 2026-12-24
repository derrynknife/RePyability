"""A plan part way through: what it is worth now, what each thing that has
happened did to it, and what its next planned replacements are worth done at
once, later or not at all.

Each of these is money of two kinds. What has been spent and earned by a time
is added up from the history, and what has happened to each unit by then is
followed from the guide's words (``Story``). What the rest is expected to come
to is worked out from the units as they are then: by every state of the
system (``chain.Chain``), or by a part's renewals (``lives.replacements``).
"""

import copy
import functools
import itertools
import math
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Tuple

import numpy as np
import surpyval as surv

from repyability import NodeState, PlanEvent, RepairableRBD
from repyability.maintenance import AgePolicy, BlockPolicy, Prices, UnitPlan
from repyability.tests.accuracy.lives import (
    a_life,
    drawn_again,
    replacements,
)
from repyability.tests.accuracy.money import (
    HOW,
    Pump,
    a_priced_system,
    worth,
)
from repyability.tests.accuracy.single_parts import (
    STEPS,
    a_rate,
    on_a_grid,
    prices,
)
from repyability.tests.accuracy.standard import Answer, drawn, problem
from repyability.tests.accuracy.systems import Unit

#: What a unit's work is called in a chain, by what happened to it.
WORK = {"failed": "repair", "replaced": "task"}
#: The least chance of a unit's having been down for so long: beyond it a
#: float cannot tell what is left of a repair.
POSSIBLE = 1e-290


class Story:
    """What has happened to a unit, by the guide's words and in whole steps:
    when the one in service was new (``born``), or what it is ``down`` for
    and since when; and its planned replacements still ahead (``dates``),
    the multiples of ``every`` or, ``by_age``, that age of each unit."""

    def __init__(self, every=0, until=0, by_age=False, age=0):
        self.every, self.by_age, self.moved = every, by_age, False
        self.dates: List[int] = []
        if every and not by_age:
            self.dates = list(range(every, until + 10 * every, every))
        self.put_in(0, age)

    def put_in(self, t: int, age: int = 0) -> None:
        self.born, self.down, self.since = t - age, "", t
        if self.by_age:
            self.dates, self.moved = [self.born + self.every], False

    def happens(self, t: int, what: str, lasts=False, due=0, age=0) -> None:
        """``what`` happens at ``t``: over at once, or (``lasts``) the unit
        is off line from then."""
        if self.down or what == "failed":
            # The dates while it was down are missed, and those before it
            # failed were not done.
            self.dates = [date for date in self.dates if date > t]
        if what == "rescheduled":
            later = [date for date in self.dates[1:] if date > due]
            self.dates, self.moved = [due, *later], True
        elif what == "skipped":
            next_ = [self.dates[0] + self.every] if self.by_age else []
            self.dates, self.moved = next_ or self.dates[1:], True
        elif what == "aged":
            self.born = t - age
            if self.by_age and not self.moved:
                self.dates = [self.born + self.every]
        else:
            if what == "replaced":
                later = self.dates[1:]
                self.dates = [date for date in later if date > t]
            self.put_in(t, age)
            self.down = what if lasts else ""


@dataclass
class Plan:
    """A plan of ``until`` steps, of units that each have their ``stories``
    as it begins. ``prices`` are a unit's, by what happens to it, and
    ``lasts`` what takes it off line for a time (both by ``(unit, what)``).
    An amount is discounted at ``rate`` a unit of time, and what is bought
    at the start is ``bought``."""

    stories: Dict[str, Story]
    until: int
    step: float
    rate: float
    prices: Dict[Tuple[str, str], float]
    lasts: set
    #: What the rest is expected to come to from the stories at a time, and
    #: what the time between two steps cost and earned: amounts to add up.
    rest: Callable[[Dict[str, Story], int], List[float]]
    passed: Callable[[Dict[str, Story], int, int], List[float]]
    bought: float = 0.0

    @property
    def ends(self) -> float:
        """When the plan ends: a rounding before the step it does, on it or
        after it, by which step. A date that falls then is past it."""
        return self.until * self.step * (1.0 + (self.until % 3 - 1) * 4e-16)

    def happens(self, stories, t: int, name: str, what: str, more) -> float:
        """It happens to a unit; what that cost, at the plan's price if it
        does not say."""
        said = dict(more)
        paid = said.pop("paid", self.prices.get((name, what), 0.0))
        stories[name].happens(t, what, (name, what) in self.lasts, **said)
        return -paid * math.exp(-self.rate * t * self.step)

    def ahead(self, stories, t: int) -> List[float]:
        """What the rest is expected to come to at ``t``, a planned
        replacement that is overdue done then."""
        own, owed = copy.deepcopy(stories), []
        for name, story in own.items():
            if not story.down and story.dates and story.dates[0] <= t:
                owed.append(self.happens(own, t, name, "replaced", {}))
        return owed + self.rest(own, t)

    def drawn(self, rng, now: int, oldest: int) -> list:
        """Things that happen before ``now``, each to a unit drawn and at a
        time of its own: ``(t, unit, what, more)``. No unit comes to be
        older than ``oldest``."""
        stories, found = copy.deepcopy(self.stories), []
        size = min(int(rng.integers(1, 6)), now - 1)
        for t in np.sort(rng.choice(now - 1, size, replace=False) + 1):
            t, name, more = int(t), str(rng.choice(list(stories))), {}
            story = stories[name]
            some = ["restored"] if story.down else ["failed", "aged"]
            if story.dates and not story.down:
                some += ["replaced", "rescheduled", "skipped"]
            what = str(rng.choice(some))
            if what == "aged" or what == "restored" and rng.random() < 0.3:
                more["age"] = int(rng.integers(0, oldest - (now - t) + 1))
            if what == "rescheduled":
                more["due"] = t + int(rng.integers(1, 2 * story.every + 1))
            if what in WORK and rng.random() < 0.3:
                price = self.prices[name, what] * float(rng.uniform(0.2, 3))
                more["paid"] = price
            self.happens(stories, t, name, what, more)
            found.append((t, name, what, more))
        return found

    def downs(self, events: list, now: int) -> List[Tuple[str, str, float]]:
        """Each time that a unit was off line, or still is ``now``: which,
        for what, and how long."""
        stories, found = copy.deepcopy(self.stories), []
        for t, name, what, more in [
            *events,
            *((now, name, "", {}) for name in self.stories),
        ]:
            story = stories[name]
            if story.down:
                lasted = (t - story.since) * self.step
                found.append((name, story.down, lasted))
            if what:
                self.happens(stories, t, name, what, more)
        return found

    def history(self, events: list) -> List[PlanEvent]:
        """``events`` as the package takes them."""
        return [
            PlanEvent(
                t * self.step,
                what,
                name,
                paid=more.get("paid"),
                due=more["due"] * self.step if "due" in more else None,
                age=more["age"] * self.step if "age" in more else None,
            )
            for t, name, what, more in events
        ]

    def values(self, said: str, events: list, now: int, ask):
        """What the plan comes to at ``now``, after ``events``: ``ask(method,
        history, now, horizon)`` of the class named in ``said``."""
        value = functools.cache(
            lambda: ask(
                "value_now",
                self.history(events),
                now * self.step,
                self.ends,
            )
        )
        stories, spent, at = copy.deepcopy(self.stories), [-self.bought], 0
        whose, lines = [], [spent + self.ahead(stories, 0)]
        for t, *event in [*events, (now,)]:
            if t > at:
                spent = spent + self.passed(stories, at, t)
                whose.append(None)
                lines.append(spent + self.ahead(stories, t))
                at = t
            if event:
                spent = spent + [self.happens(stories, t, *event)]
                whose.append(event[0])
                lines.append(spent + self.ahead(stories, t))
        worth = np.array([math.fsum(line) for line in lines])
        sizes = np.array([math.fsum(map(abs, line)) for line in lines])
        yield Answer(
            said + "value_now",
            lambda: [value().plan_npv, *(line.npv for line in value().lines)],
            worth,
            sizes,
        )
        yield Answer(
            said + "value_now so_far and rest_npv",
            lambda: [value().so_far, value().rest_npv],
            [math.fsum(spent), math.fsum(lines[-1][len(spent) :])],
            sizes[-1],
        )
        effects = np.diff(worth)
        for name in {None: 0, **stories}:
            yield Answer(
                said + "value_now by_component and time_passed",
                lambda name=name: (
                    value().by_component.get(name, 0.0)
                    if name
                    else value().time_passed
                ),
                math.fsum(effects[[own == name for own in whose]]),
                sizes.max(),
            )

    def choices(self, said: str, events: list, now: int, wait: int, ask):
        """What the next planned replacement of each unit is worth at
        ``now``, after ``events``, put off by ``wait`` among the others (see
        ``values``)."""
        stories = copy.deepcopy(self.stories)
        for t, *event in events:
            self.happens(stories, t, *event)
        given = functools.cache(
            lambda: ask(
                "next_actions",
                self.history(events),
                now * self.step,
                self.ends,
                defer_by=wait * self.step,
            )
        )
        for name, story in stories.items():
            if story.down or not story.dates:
                continue
            due = max(story.dates[0], now)
            chosen = [
                None,
                ("rescheduled", {"due": due + wait}),
                ("skipped", {}),
            ]
            if due > now:
                chosen.insert(1, ("replaced", {}))
            found = []
            for event in chosen:
                own = copy.deepcopy(stories)
                cost = self.happens(own, now, name, *event) if event else 0.0
                found.append([cost, *self.ahead(own, now)])
            worth = [math.fsum(amounts) for amounts in found]
            sizes = [math.fsum(map(abs, amounts)) for amounts in found]
            yield Answer(
                said + "next_actions",
                lambda name=name: [x.npv for x in given().actions[name]],
                worth,
                sizes,
            )
            yield Answer(
                said + "next_actions best",
                lambda name=name: given().best[name].npv,
                max(worth),
                max(sizes),
            )


def clear_of(until: int, step: float, *calendars) -> int:
    """``until``, or the first step after it that no date of the
    ``calendars``, ``(every, done)`` for one every so many steps and the last
    so many before the plan, falls at but for its last digits: just before
    the end to a computer, that one is in the plan."""

    def just_before(end):
        for every, done in calendars:
            n, apart = np.arange(1, (end + done) // every + 2), every * step
            for dates in (
                n * apart - done * step,
                (apart - done * step) + (n - 1) * apart,
            ):
                before = end * step - dates
                if np.any((before > 0) & (before < 1e-9 * step)):
                    return True
        return False

    return next(k for k in itertools.count(until) if not just_before(k))


@drawn(STEPS)
@drawn_again
def a_part_on_a_plan(rng):
    """A part replaced in no time when it fails and, as planned, at an age
    or on dates, the first of them moved at times: its plan's value after
    each thing that has happened to it, and its next replacement's."""
    oldest = 0
    while oldest < 3:
        life = a_life(rng, 1000 * 10 ** rng.uniform(-1, 2))
        step, every, age, _ = on_a_grid(rng, life)
        oldest = next(
            k
            for k in range(60)
            if k == 59 or life.lasts((k + 1) * step) < 1e-6
        )
    every, age = round(every / step), min(round(age / step), oldest - 2)
    planned, unplanned = prices(rng)
    rate, by_age = a_rate(rng), bool(rng.random() < 0.5)
    now = int(rng.integers(2, oldest - age + 1))
    until = now + int(rng.integers(1, 41))
    until = clear_of(until, step, (every, age if by_age else 0))

    def rest(stories, t):
        (story,) = stories.values()
        old, gone = (t - story.born) * step, math.exp(-rate * t * step)
        if by_age:
            failed, done = replacements(
                life,
                (until - t) * step,
                old,
                rate,
                every * step,
                step,
                (story.dates[0] - t) * step,
            )
        else:
            # Between two dates it is run to failure, from new after the
            # first.
            failed = done = 0.0
            dates = [date for date in story.dates if date < until]
            for start, end in itertools.pairwise([t, *dates, until]):
                then = math.exp(-rate * (start - t) * step)
                done += then if start > t else 0.0
                own = old if start == t else 0.0
                span = (end - start) * step
                failed += (
                    then * replacements(life, span, own, rate, unit=step)[0]
                )
        return [-planned * done * gone, -unplanned * failed * gone]

    plan = Plan(
        {"unit": Story(every, until, by_age, age)},
        until,
        step,
        rate,
        {("unit", "failed"): unplanned, ("unit", "replaced"): planned},
        set(),
        rest,
        lambda stories, start, end: [],
    )
    part = UnitPlan(
        life.model(),
        "instant",
        tasks=(
            (AgePolicy if by_age else BlockPolicy)(
                interval=every * step, cost=planned
            ),
        ),
        prices=Prices(replace=unplanned),
    )
    events = plan.drawn(rng, now, oldest)

    def ask(method, *asked, **options):
        start = NodeState(age=age * step)
        return getattr(part, method)(
            *asked, discount_rate=rate, start_state=start, **options
        )

    yield from plan.values("UnitPlan.", events, now, ask)
    wait = int(rng.integers(1, 2 * every))
    yield from plan.choices("UnitPlan.", events, now, wait, ask)


@dataclass(frozen=True)
class Begun(Unit):
    """A unit part way through a plan: up at its ``age``, or since so long
    ``down`` for its repair or its task, ``(which, how long)``."""

    down: Tuple[str, float] = ("", 0.0)

    def starts(self):
        doing, lasted = self.down
        if not doing:
            return super().starts()
        time = self.repair if doing == "repair" else self.replaced[1]
        return [(c, (doing, stage), {}) for c, stage in time.begins(lasted)]


@drawn(HOW)
def a_system_on_a_plan(rng):
    """A system's units mended or replaced on dates, in their own times:
    its plan's value after each thing that has happened to them, and each
    one's next replacement's."""
    priced = a_priced_system(rng, most=2, tested=False)
    system, step, rate = priced.system, priced.system.step, a_rate(rng)
    earned = priced.lost * float(10 ** rng.uniform(-1, 1))
    until = int(32 * 10 ** rng.uniform(-0.5, 0.5)) + 4
    calendars = [u.replaced[0] for u in system.units.values() if u.replaced]
    until = clear_of(until, step, *((every, 0) for every in calendars))
    now = int(rng.integers(2, until))

    def rest(stories, t):
        units = {}
        for name, unit in system.units.items():
            story, dates = stories[name], None
            if unit.replaced:
                # (One past the end, for the time that a task takes.)
                dates = [d - t for d in story.dates if t < d < until]
                dates = tuple([*dates, until - t + 1]), unit.replaced[1]
            units[name] = Begun(
                unit.life,
                unit.repair,
                dates,
                age=(t - story.born) * step,
                down=(WORK.get(story.down, ""), (t - story.since) * step),
            )
        own = replace(system, units=units)
        seen = worth(own.chain(), rate).follow(
            [until - t], step, own.schedule(until - t)
        )
        gone = math.exp(-rate * t * step)
        costs = priced.bill(lambda *_: seen.count).values()
        up = spanned(rate, 0, (until - t) * step) - seen.count("downtime")[0]
        return [-gone * float(sum(costs)[0]), gone * earned * up]

    def passed(stories, start, end):
        span = spanned(rate, start * step, end * step)
        up = {name for name, story in stories.items() if not story.down}
        lost = [
            priced.prices[n]["downtime_cost"] for n in stories if n not in up
        ]
        lost += [] if system.works(up) else [priced.lost]
        return [-price * span for price in lost] + (
            [earned * span] if system.works(up) else []
        )

    charged = {
        "failed": ("repair_cost", "replace_cost"),
        "replaced": ("preventive",),
    }
    lasts = {(name, "failed") for name, u in system.units.items() if u.repair}
    lasts |= {
        (name, "replaced")
        for name, unit in system.units.items()
        if unit.replaced and unit.replaced[1]
    }
    plan = Plan(
        {
            name: Story((unit.replaced or [0])[0], until)
            for name, unit in system.units.items()
        },
        until,
        step,
        rate,
        {
            (name, what): sum(own[price] for price in those)
            for name, own in priced.prices.items()
            for what, those in charged.items()
        },
        lasts,
        rest,
        passed,
        priced.bought,
    )
    events = plan.drawn(rng, now, now)
    while any(
        (unit.repair if what == "failed" else unit.replaced[1]).outlasts(lasts)
        < POSSIBLE
        for name, what, lasts in plan.downs(events, now)
        for unit in [system.units[name]]
    ):
        # No repair takes so long: such a history is refused.
        events = plan.drawn(rng, now, now)
    rbd = priced.rbd()

    def ask(method, *asked, **options):
        return getattr(rbd, method)(
            *asked, discount_rate=rate, value_rate=earned, **options
        )

    yield from plan.values("RepairableRBD.", events, now, ask)
    wait = int(rng.integers(1, 32))
    yield from plan.choices("RepairableRBD.", events, now, wait, ask)


def spanned(rate: float, start: float, end: float) -> float:
    """The time from ``start`` to ``end``, discounted."""
    if not rate:
        return end - start
    return math.exp(-rate * start) * -math.expm1(-rate * (end - start)) / rate


@problem("closed forms of a unit up or down at constant rates")
def a_pump_being_mended():
    """The guide's pump, bought for 20,000, four months into five years at
    8% a year: it earns 10 an hour, and an hour down loses 100. It failed at
    1,500 hours for 12, and again at 2,900, when a repair cost 700 and is not
    over yet at 2,920."""
    pump, years = Pump(1 / 1000, 1 / 10), 5 * 8760.0
    rate, both = math.log(1.08) / 8760, 1 / 1000 + 1 / 10
    history = [
        PlanEvent(1500.0, "failed", "pump"),
        PlanEvent(1512.0, "restored", "pump"),
        PlanEvent(2900.0, "failed", "pump", paid=700.0),
    ]

    def ahead(t, up=True):
        """What the rest is worth from the pump up, or down, at ``t``."""
        left = years - t
        whole = spanned(rate, 0.0, left)
        down = pump.fails / both * whole
        down += (
            (-pump.fails if up else pump.mends)
            / both
            * spanned(rate + both, 0.0, left)
        )
        earns = 10 * (whole - down) - 100 * down
        return math.exp(-rate * t) * (
            earns - 500 * pump.fails * (whole - down)
        )

    def paid(t, price):
        return -price * math.exp(-rate * t)

    cash = [
        10 * spanned(rate, 0.0, 1500.0),
        paid(1500.0, 500),
        -100 * spanned(rate, 1500.0, 1512.0),
        0.0,
        10 * spanned(rate, 1512.0, 2900.0),
        paid(2900.0, 700),
        -100 * spanned(rate, 2900.0, 2920.0),
    ]
    rest = [
        ahead(1500.0),
        ahead(1500.0, False),
        ahead(1512.0, False),
        ahead(1512.0),
        ahead(2900.0),
        ahead(2900.0, False),
        ahead(2920.0, False),
    ]
    values = np.cumsum(cash) - 20_000 + rest
    size = 20_000 + 10 * years
    effects = np.diff(np.r_[ahead(0.0) - 20_000, values])
    ask = functools.cache(
        lambda: pump.rbd("pump", downtime_cost_rate=100.0).value_now(
            history, 2920.0, years, discount_rate=rate, value_rate=10.0
        )
    )
    said = "RepairableRBD.value_now "
    yield Answer(said + "cash", lambda: [x.cash for x in ask().lines], cash)
    yield Answer(
        said + "npv", lambda: [x.npv for x in ask().lines], values, size
    )
    yield Answer(
        said + "effect", lambda: [x.effect for x in ask().lines], effects, size
    )
    yield Answer(
        said + "time_passed",
        lambda: [ask().time_passed, ask().by_component["pump"]],
        [effects[::2].sum(), effects[1::2].sum()],
        size,
    )


@problem("closed form: a life evenly spread, within one longest life")
def a_part_due_in_200_hours():
    """The use case's part: it lasts anything up to 1,000 hours, evenly, is
    600 hours old and due at 800, planned for 100 and unplanned for 1,000,
    with 400 hours left to value, at no discount or at 10% a year."""
    most, planned, unplanned = 1000.0, 100.0, 1000.0
    left = most - 600.0

    def from_new(t, rate):
        """What the failures of new parts cost over ``t``: they come at the
        rate ``exp(t / most) / most``."""
        grows = 1 / most - rate
        return unplanned / most * math.expm1(grows * t) / grows

    def kept(until, rate):
        """The 400 hours' cost where the part is kept ``until`` then: it
        fails evenly over the ``left`` that it can last, and is new."""
        grows = 1 / most - rate
        share = 1 / (most * grows)
        failed = (1 - share) * spanned(rate, 0.0, until)
        failed += share * math.exp(grows * 400) * spanned(1 / most, 0.0, until)
        lasts = math.exp(-rate * until) * (1 - until / left)
        then = planned + from_new(400 - until, rate)
        return unplanned * failed / left + lasts * then

    part = UnitPlan(
        surv.Uniform.from_params([0.0, most]),
        "instant",
        tasks=(AgePolicy(interval=800.0, cost=planned),),
        prices=Prices(replace=unplanned),
    )
    for rate in (0.0, math.log(1.1) / 8760):
        # When due, now, 100 hours late, and not at all, by when it has
        # failed.
        gone = math.exp(-rate * 600)
        right = [-gone * kept(until, rate) for until in (200, 0, 300, 400)]
        for said, plan in (
            ("UnitPlan.next_actions", part),
            (
                "RepairableRBD.next_actions",
                RepairableRBD([("s", "unit"), ("unit", "t")], {"unit": part}),
            ),
        ):
            yield Answer(
                said,
                lambda plan=plan, rate=rate: [
                    choice.npv
                    for choice in plan.next_actions(
                        [], 600.0, 1000.0, defer_by=100.0, discount_rate=rate
                    ).actions["unit"]
                ],
                right,
            )
