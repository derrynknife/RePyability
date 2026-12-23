"""Mission programmes: the parts that a fleet uses, the missions that it
flies and the spares that it has to hold.

The right answers are the guide's rules followed from mission to mission,
with every way that each can go counted with its chance: a component at a
time where every mission is flown (``Place``), and the whole fleet at once,
its work on the ground and its shelves with it, where some are not
(``Operation``). All their times are whole numbers, so that two of them are
at one instant or are not.
"""

import functools
import itertools
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Hashable, List, Optional, Tuple

import numpy as np
import surpyval as surv

from repyability import (
    MissionProgramme,
    NodeState,
    NonRepairableRBD,
    PhasedMission,
    ProgrammeTask,
)
from repyability.tests.accuracy.diagrams import built
from repyability.tests.accuracy.missions import renamed
from repyability.tests.accuracy.standard import Answer, drawn, problem
from repyability.tests.accuracy.unrepaired import Life, a_diagram, a_life

HOW = "every way each mission can go counted, by the guide's rules"

PROGRAMME = "MissionProgramme."

#: The programmes simulated for an answer, and for each stock tried.
SIZE, EACH = 10_000, 2_000


@dataclass
class Flight:
    """A mission drawn: how long each phase ``lasts`` and the diagram of it,
    over components of the ``lives`` given."""

    lasts: List[int]
    diagrams: list
    lives: Dict[str, Life]

    @property
    def lasting(self) -> int:
        return sum(self.lasts)

    def mission(self) -> PhasedMission:
        models = {name: life.model() for name, life in self.lives.items()}
        return PhasedMission(
            [
                (j, lasts, built(d, {name: models[name] for name in d.parts}))
                for j, (lasts, d) in enumerate(zip(self.lasts, self.diagrams))
            ]
        )

    def chances(self, name: str, age: int, ends) -> Tuple[Any, float]:
        """The chance that a unit has failed by each of the ``ends``, so
        long into a mission, and that it has not by the last."""
        # A new one may be dead on arrival.
        life = self.lives[name]
        unit: Any = life.aged(age) if age else life
        ends = np.array(ends, float)
        return unit.fails(ends), float(unit.lasts(ends[-1]))

    def ways(self, ages: Tuple[Optional[int], ...]):
        """How the mission can go for units of the ``ages`` given, None for
        one that has failed: the chance of each way, whether each unit has
        failed by its end, and whether it succeeds."""
        last, when = len(self.lasts), []
        for name, age in zip(self.lives, ages):
            if age is None:
                when.append([(-1, 1.0)])
                continue
            by, lasts = self.chances(name, age, np.cumsum(self.lasts))
            when.append([*enumerate([*np.diff(by, prepend=0.0), lasts])])
        found: Dict[Any, float] = defaultdict(float)
        for each in itertools.product(*when):
            up = [
                {n for n, (phase, _) in zip(self.lives, each) if phase > j}
                for j in range(last)
            ]
            ok = all(d.works(some) for d, some in zip(self.diagrams, up))
            gone = tuple(phase < last for phase, _ in each)
            found[gone, ok] += math.prod(chance for _, chance in each)
        return [(p, *way) for way, p in found.items() if p]


def a_flight(rng, size: int, mean: float, rare=0.0) -> Flight:
    """A mission of up to three phases over ``size`` components, whose mean
    lives are about ``mean``, or a millionth of it now and then where
    ``rare`` says how often."""
    names = [f"c{i + 1}" for i in range(size)]
    lives = {}
    for name in names:
        about = mean * math.exp(rng.uniform(-1, 1))
        lives[name] = a_life(rng, about * (1e6 if rng.random() < rare else 1))
    lasts = [int(n) for n in rng.integers(1, 9, int(rng.integers(1, 4)))]
    left, diagrams = set(names), []
    for j in range(len(lasts)):
        some = set(rng.choice(names, int(rng.integers(1, size + 1)), False))
        if j == len(lasts) - 1:
            some |= left
        left -= some
        diagrams.append(
            renamed(a_diagram(rng, len(some)), sorted(map(str, some)))
        )
    # Spares go to a member's components in the mission's order of them.
    order = Flight(lasts, diagrams, lives).mission().components
    return Flight(lasts, diagrams, {name: lives[name] for name in order})


def an_age(rng, life: Life, most: float = math.inf) -> int:
    """How old a unit is as a programme starts: new, or an age that more
    than one in twenty reach, up to ``most``."""
    if rng.random() < 0.4:
        return 0
    age = min(life.mean * rng.uniform(0, 1.5), most)
    while life.lasts(age) < 0.05:
        age /= 2
    return int(age)


def by_period(ends, t) -> int:
    """The period that ``t`` falls in, one that ends then being over."""
    return sum(end <= t for end in ends)


# -- the parts used when every mission is flown ------------------------------


class Place:
    """A component of one member that flies every mission of its own: the
    ``steps`` in turn, each ``(what, period)``, a ``"mission"``, one at
    whose landing a task replaces the unit (``"landing"``), or a task
    between two missions (``"ground"``). A unit is replaced too before it
    would be more than ``limit`` old. ``age`` is the first one's, None if it
    has failed."""

    def __init__(self, flight: Flight, name, age, limit, steps):
        self.age, self.steps, self.lasting = age, steps, flight.lasting
        self.limit = limit
        self.chances = functools.cache(
            lambda age: flight.chances(name, age, [flight.lasting])
        )

    def used(self, count) -> tuple:
        """The chance of each number of units used in the periods that
        ``count`` holds of, and the number expected after a failure and by
        a task."""
        after: Dict[str, float] = {"failure": 0.0, "task": 0.0}
        states: Dict[Tuple[int, int], float] = defaultdict(float)
        first = int(count(0))
        if self.age is None:
            after["failure"] += first
            states[0, first] = 1.0
        elif self.steps[:1] == [("start", 0)] or self.late(self.age):
            after["task"] += first
            states[0, first] = 1.0
        else:
            states[self.age, 0] = 1.0
        for what, period in self.steps:
            if what == "start":
                continue
            one, then = int(count(period)), defaultdict(float)
            for (age, n), p in states.items():
                if not p:
                    continue
                if what == "ground":
                    after["task"] += one * p
                    then[0, n + one] += p
                    continue
                (fails,), lasts = self.chances(age)
                after["failure"] += one * p * fails
                then[0, n + one] += p * fails
                age += self.lasting
                if what == "landing" or self.late(age):
                    after["task"] += one * p * lasts
                    then[0, n + one] += p * lasts
                else:
                    then[age, n] += p * lasts
            states = then
        chances = np.zeros(1 + max(n for _, n in states))
        for (_, n), p in states.items():
            chances[n] += p
        return chances, after["failure"], after["task"]

    def late(self, age: int) -> bool:
        """Whether one more mission would take a unit past its limit."""
        return self.limit is not None and age + self.lasting > self.limit


def steps_of(due, lasting, dates, ends) -> list:
    """What happens in turn at a component that flies the missions ``due``
    and that a task replaces on the ``dates``, or as it lands."""
    found, dates = [], sorted(dates)
    if dates and dates[0] == 0:
        found.append(("start", 0))
        dates = dates[1:]
    for t in due:
        while dates and dates[0] <= t:
            found.append(("ground", by_period(ends, dates.pop(0))))
        what = "mission"
        while dates and dates[0] <= t + lasting:
            what, dates = "landing", dates[1:]
        found.append((what, by_period(ends, t)))
    return found + [("ground", by_period(ends, t)) for t in dates]


def least_for(chances, share) -> int:
    """The least number that is enough with a chance of ``share``."""
    total, n = 0.0, -1
    while total < share and n + 1 < len(chances):
        n += 1
        total += chances[n]
    return n


@drawn(HOW)
def parts_used(rng):
    """The units of each part that a fleet uses, by period, with every
    mission flown: ages, tasks by hours, by missions and on the calendar,
    and one part in several places."""
    size, members = int(rng.integers(1, 4)), int(rng.integers(1, 5))
    each = int(np.exp(rng.uniform(0, math.log(40))))
    flight = a_flight(rng, size, 1.0, rare=0.3)
    lasting = flight.lasting
    # The hours that a member flies come to a hundredth of a mean life and
    # up to a hundred of them.
    mean = each * lasting * 10 ** rng.uniform(-2, 2)
    flight.lives = {n: life.scaled(mean) for n, life in flight.lives.items()}
    names = list(flight.lives)
    apart = max(1, math.ceil(lasting / members)) + int(rng.integers(0, 4))
    count = max(1, each * members - int(rng.integers(0, members)))
    due = [apart * n + 3 for n in range(count)]
    last = due[-1] + 1 + int(rng.integers(0, 2 * lasting))
    ends = sorted({last, *map(int, rng.integers(1, last + 1, 2))})
    ends = ends if rng.random() < 0.7 else ends[-1:]
    limits, dates, tasks = {}, {}, []
    for name in names:
        kind, wide = rng.integers(0, 4), flight.lives[name].mean
        interval = wide * 10 ** rng.uniform(-2, 1)
        limits[name], dates[name], gone = None, [], 0
        if kind == 1:
            basis, every = "operating", max(lasting, int(interval))
            limits[name] = every
        elif kind == 2:
            basis, every = "missions", max(1, round(interval / lasting))
            limits[name] = every * lasting
        elif kind == 3:
            basis, every = "calendar", max(2, int(min(interval, last)))
            gone = int(rng.integers(0, every + 1))
            dates[name] = list(range(every - gone, last, every))
        if kind:
            tasks.append(
                ProgrammeTask(name, every, basis, replaces=[name], since=gone)
            )
    parts = {name: str(rng.choice(["p", "q"])) for name in names}
    fleet, places = {}, defaultdict(list)
    for m in range(members):
        ages = {}
        for name, life in flight.lives.items():
            age = an_age(rng, life, 1e15)
            ages[name] = None if rng.random() < 0.1 else age
            places[parts[name]].append(
                Place(
                    flight,
                    name,
                    ages[name],
                    limits[name],
                    steps_of(due[m::members], lasting, dates[name], ends),
                )
            )
        fleet[m] = {
            name: NodeState(alive=False) if age is None else float(age)
            for name, age in ages.items()
        }
    programme = MissionProgramme(
        flight.mission(), fleet, due, tasks=tasks, parts=parts
    )
    alone = len(ends) == 1
    ask = functools.cache(
        lambda: programme.spares_demand(ends[0] if alone else ends)
    )
    periods = [] if alone else list(range(len(ends)))
    for part, theirs in places.items():
        for j in (None, *periods):
            of = [p.used(lambda k, j=j: j is None or k == j) for p in theirs]
            chances = functools.reduce(np.convolve, [each for each, *_ in of])
            failures, planned = (sum(row[i] for row in of) for i in (1, 2))

            def shown(name, part=part, j=j):
                found = ask()
                if j is not None:
                    return getattr(found, name)[part][j]
                return getattr(found if alone else found.total, name)[part]

            named = functools.partial(functools.partial, shown)
            what = PROGRAMME + "spares_demand "
            yield Answer(what + "used", named("used"), failures + planned)
            yield Answer(what + "failures", named("failures"), failures)
            yield Answer(what + "planned", named("planned"), planned)
            likely = np.flatnonzero(chances > 1e-13)[-1] + 1
            yield Answer(
                what + "demand",
                lambda named=named, n=likely: np.pad(
                    named("demand")().probabilities, (0, n)
                )[:n],
                chances[:likely],
            )
            yield Answer(
                what + "percentiles",
                named("percentiles"),
                [least_for(chances, 0.05), least_for(chances, 0.95)],
            )


@problem(
    "published: E. Welch, Reliability, Spares, and Other Considerations "
    "(2007): tables 2 and 3, and the nomograph's example (p. 9, after "
    "NAVSHIPS 94324, 1964)"
)
def spares_for_a_quarter():
    """Units that run all the time until more spares come: how many are
    enough 95 times in 100."""
    for units, months, mean_life, spares in (
        (20, 3, 10_000, 8),
        (10, 2, 10_000, 4),
        (10, 2, 20_000, 2),
    ):
        alone = NonRepairableRBD(
            [("s", "a"), ("a", "t")],
            {"a": surv.Exponential.from_params([1 / mean_life])},
        )
        hour = PhasedMission([("an hour", 1.0, alone)])
        hours = months * 30 * 24
        used = MissionProgramme(hour, units, units, per=1.0).spares_demand
        found = used(hours)
        # The number used is taken as a Poisson distribution's.
        mean = units * hours / mean_life
        enough = math.exp(-mean) * sum(
            mean**n / math.factorial(n) for n in range(spares + 1)
        )
        what, demand = PROGRAMME + "spares_demand ", found.demand["a"]
        yield Answer(what + "demand", demand.stock(0.95), spares)
        yield Answer(
            what + "demand", sum(demand.probabilities[: spares + 1]), enough
        )
        yield Answer(what + "used", found.used["a"], mean)


# -- the missions flown, and the spares to hold ------------------------------


@dataclass
class Operation:
    """A programme drawn, whose work on the ground takes time and whose
    spares may have to be waited for."""

    flight: Flight
    due: List[int]
    ends: List[int]
    #: Each member's units' ages, None for one that has failed.
    fleet: List[Dict[str, Optional[int]]]
    parts: Dict[str, str]
    turnaround: int
    #: How long each component's repair takes, and each part takes to come.
    repairs: Dict[str, int]
    comes: Dict[str, int]
    #: The missions after which a component is replaced, and how long that
    #: takes; those whose failures do not show, and the missions between two
    #: checks of them, with how long one takes.
    changes: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    hidden: Tuple[str, ...] = ()
    look: Tuple[int, int] = (0, 0)

    def programme(self, stock=None) -> MissionProgramme:
        """RePyability's, with the ``stock`` on its shelves."""
        tasks = [
            ProgrammeTask(
                f"change {name}",
                every,
                "missions",
                duration=takes,
                replaces=[name],
            )
            for name, (every, takes) in self.changes.items()
        ]
        if self.look[0]:
            tasks.append(
                ProgrammeTask(
                    "look",
                    self.look[0],
                    "missions",
                    duration=self.look[1],
                    checks=list(self.hidden),
                )
            )
        return MissionProgramme(
            self.flight.mission(),
            {
                m: {
                    name: NodeState(alive=False) if a is None else float(a)
                    for name, a in ages.items()
                }
                for m, ages in enumerate(self.fleet)
            },
            self.due,
            turnaround=self.turnaround,
            repair_time=self.repairs,
            tasks=tasks,
            hidden=self.hidden,
            lead_time=self.comes,
            stock=stock,
            parts=self.parts,
        )

    def followed(self, stock, of="flown") -> "Totals":
        """What to expect with ``stock``, every way it can go counted.

        A state is whose turn it is; each member's time of being ready, its
        units' ages and the missions since its last check; and when each
        spare held or on order is there. Its chance goes with that times
        what ``of`` has come to, and times its square."""
        totals = Totals(self.ends, of)
        names, lasting = list(self.flight.lives), self.flight.lasting
        ways = functools.cache(self.flight.ways)
        shelves = {part: (0,) * n for part, n in (stock or {}).items()}
        members = []
        for unit in self.fleet:
            ages = tuple(unit.values())
            found = {name: 0 for name in names if unit[name] is None}
            over, ages, shelves = self.landed(
                0, 0, ages, found, shelves, 1.0, totals
            )
            totals.time("unfit", 0, over, 1.0)
            members.append((over, ages, 0))
        start = 0, tuple(members), tuple(shelves.items())
        states = {start: np.array([1.0, 0.0, 0.0])}
        for t, then in zip(self.due, (*self.due[1:], self.ends[-1])):
            period, lands = by_period(self.ends, t), t + lasting
            after: Dict[tuple, Any] = defaultdict(float)
            for (turn, fleet, shelves), chances in states.items():
                order = [*range(turn, len(fleet)), *range(turn)]
                ready = [m for m in order if fleet[m][0] <= t]
                if not ready:
                    after[turn, fleet, shelves] += chances
                    continue
                m = ready[0]
                _, ages, since = fleet[m]
                for share, gone, ok in ways(ages):
                    p = chances * share
                    totals.count("flown", period, p[0])
                    totals.count("completed", period, p[0] * ok)
                    # When it is known of each unit that it has failed.
                    failed = [n for n, has in zip(names, gone) if has]
                    found = {
                        name: lands
                        for name in failed
                        if not ok or name not in self.hidden
                    }
                    over, flown = lands + self.turnaround, since + 1
                    if flown == self.look[0]:
                        flown, seen_at = 0, lands + self.look[1]
                        over = max(over, seen_at)
                        for name in failed:
                            found.setdefault(name, seen_at)
                    units = tuple(
                        None if has else age + lasting
                        for age, has in zip(ages, gone)
                    )
                    done, units, left = self.landed(
                        lands,
                        period,
                        units,
                        found,
                        dict(shelves),
                        p[0],
                        totals,
                    )
                    over = max(over, done)
                    totals.time("unfit", lands, over, p[0])
                    p = totals.moved(p, ok, lands, over)
                    # What is there by the next mission is there.
                    members = [
                        *fleet[:m],
                        (over, units, flown),
                        *fleet[m + 1 :],
                    ]
                    after[
                        (m + 1) % len(fleet),
                        tuple((max(at, then), *rest) for at, *rest in members),
                        tuple(
                            (part, tuple(max(at, then) for at in shelf))
                            for part, shelf in left.items()
                        ),
                    ] += p
            states = after
        totals.end(states)
        return totals

    def landed(self, t, period, ages, found, shelves, chance, totals):
        """The units of a member on the ground at ``t`` that have failed
        replaced, each known of at the time in ``found``, and those due for
        a change: when that is over, the units' ages, and the shelves."""
        ages, over, spares = list(ages), t, [t]
        for i, name in enumerate(self.flight.lives):
            why, begins, takes = "failures", 0, self.repairs[name]
            if name in found:
                begins = found[name]
            else:
                every, takes = self.changes.get(name, (math.inf, 0))
                last = (every - 1) * self.flight.lasting
                if ages[i] is None or ages[i] <= last:
                    continue
                why = "planned"
            part, spare = self.parts[name], t
            if part in self.comes:
                # The first there of those held and those on order.
                shelf = (*shelves[part], t + self.comes[part])
                spare = max(t, shelf[0])
                shelves = {**shelves, part: shelf[1:]}
            ages[i], over = 0, max(over, max(begins, spare) + takes)
            spares.append(spare)
            totals.count((why, part), period, chance)
            totals.count(("short", part), period, chance * (spare > t))
            totals.time(("backorders", part), t, spare, chance)
        totals.time("waiting", t, max(spares), chance)
        return over, tuple(ages), shelves


class Totals:
    """What to expect of an operation, by period: ``of[name]`` counts, and
    times within the periods. ``spread`` is the standard deviation of one of
    them over all the periods: ``"flown"`` or ``"completed"``, the missions,
    or ``"fit"``, the members' time that they are not."""

    def __init__(self, ends, which):
        self.ends, self.which, self.spread = ends, which, 0.0
        self.of: Dict[Hashable, np.ndarray] = defaultdict(
            lambda: np.zeros(len(ends))
        )

    def count(self, name, period, chance) -> None:
        self.of[name][period] += chance

    def time(self, name, begins, over, chance) -> None:
        for j, (low, high) in enumerate(zip((0, *self.ends), self.ends)):
            within = min(over, high) - max(begins, low)
            self.of[name][j] += chance * max(within, 0)

    def moved(self, p, ok, begins, over) -> np.ndarray:
        """A state's chances once a mission has been flown."""
        x = {
            "flown": 1,
            "completed": int(ok),
            "fit": max(min(over, self.ends[-1]) - begins, 0),
        }[self.which]
        chance, once, twice = p
        return np.array(
            [chance, once + x * chance, twice + 2 * x * once + x * x * chance]
        )

    def end(self, states) -> None:
        """Take the spread from the states it ends in."""
        chance, once, twice = sum(states.values())
        self.spread = math.sqrt(max(twice / chance - (once / chance) ** 2, 0))


def an_operation(rng, size, members, count, simple=False) -> Operation:
    """An operation of ``count`` missions, with everything that can happen
    on the ground but in a ``simple`` one."""
    flight = a_flight(rng, size, 1.0)
    lasting, names = flight.lasting, list(flight.lives)
    mean = lasting * 10 ** rng.uniform(-0.3, 1.2)
    flight.lives = {n: life.scaled(mean) for n, life in flight.lives.items()}
    due = np.cumsum(rng.integers(0, 2 + 2 * lasting // members, count))
    last = int(due[-1]) + int(rng.integers(1, 2 * lasting))
    middle = int(rng.integers(1, last)) if rng.random() < 0.6 else last
    wait = 1 + 3 * lasting
    one = {name: str(rng.choice(["p", "q"])) for name in names}
    operation = Operation(
        flight,
        [int(t) for t in due],
        sorted({middle, last}),
        [
            {name: an_age(rng, life) for name, life in flight.lives.items()}
            for _ in range(members)
        ],
        one,
        turnaround=int(rng.integers(0, 1 + lasting)),
        repairs={name: int(rng.integers(0, wait)) for name in names},
        comes={
            part: int(rng.integers(0, 2 * wait))
            for part in sorted(set(one.values()))
            if simple or rng.random() < 0.7
        },
    )
    if simple:
        return operation
    for ages in operation.fleet:
        for name in names:
            if rng.random() < 0.1:
                ages[name] = None
    hides = [name for name in names if rng.random() < 0.3]
    operation.hidden = tuple(hides)
    if hides and rng.random() < 0.7:
        operation.look = int(rng.integers(1, 4)), int(rng.integers(0, lasting))
    for name in names:
        if name not in hides and rng.random() < 0.3:
            every, takes = rng.integers(1, 6), rng.integers(0, wait)
            operation.changes[name] = int(every), int(takes)
    return operation


def seen(name, ask, right, most, size) -> Answer:
    """A mean over ``size`` programmes, no more than ``most`` in any one,
    against its own standard error, or that of ten programmes seen."""
    return Answer(
        PROGRAMME + name,
        lambda: ask()[0],
        right,
        standard_error=lambda _: np.maximum(ask()[1], most * 10**0.5 / size),
    )


@drawn(HOW)
def missions_flown(rng):
    """What a fleet flies, its fitness and its use of parts, by period."""
    size = int(rng.integers(1, 4))
    members = int(rng.integers(1, 4 if size < 2 else 3))
    count = int(rng.integers(2, 9 if size * members < 3 else 6))
    operation = an_operation(rng, size, members, count)
    stock = {part: int(rng.integers(0, 3)) for part in operation.comes}
    right = operation.followed(stock)
    programme, ends = operation.programme(stock), operation.ends
    alone = len(ends) == 1
    seed = int(rng.integers(1 << 30))
    ask = functools.cache(
        lambda: programme.simulate(
            ends[0] if alone else ends, mc_samples=SIZE, seed=seed
        )
    )
    due = np.bincount([by_period(ends, t) for t in operation.due])
    due = np.pad(due, (0, len(ends) - len(due)))
    lengths = np.diff([0, *ends])
    for whole in {alone, True}:

        def of(name, whole=whole):
            row = np.asarray(right.of[name], float)
            return row.sum() if whole else row

        def shown(name, whole=whole):
            found = ask() if alone or not whole else ask().total
            return getattr(found, name), found.standard_errors[name]

        time = members * (ends[-1] if whole else lengths)
        missions = due.sum() if whole else due
        some = missions > 0
        for name, value, most in (
            ("flown", of("flown"), count),
            ("completed", of("completed"), count),
            ("aborted", of("flown") - of("completed"), count),
            ("not_flown", missions - of("flown"), count),
            ("fit_share", 1 - of("unfit") / time, 1),
            ("waiting_share", of("waiting") / time, 1),
        ):
            yield seen(
                "simulate " + name,
                functools.partial(shown, name),
                value,
                most,
                SIZE,
            )
        for name in ("flown", "completed"):
            yield seen(
                f"simulate {name}_share",
                lambda name=name, shown=shown, some=some: [
                    np.asarray(row)[some] for row in shown(name + "_share")
                ],
                (of(name) / np.maximum(missions, 1))[some],
                1,
                SIZE,
            )
        for part in dict.fromkeys(operation.parts.values()):
            rows = {name: of((name, part)) for name in ("failures", "planned")}
            rows["used"] = rows["failures"] + rows["planned"]
            for name, value in rows.items():

                def used(name=name, part=part, whole=whole):
                    found = ask() if alone or not whole else ask().total
                    errors = found.spares.standard_errors[name][part]
                    return getattr(found.spares, name)[part], errors

                yield seen(f"simulate {name}", used, value, count, SIZE)
            if part not in operation.comes:
                continue
            length = ends[-1] if whole else lengths
            asked = rows["used"]
            yield seen(
                "simulate backorders",
                lambda part=part, shown=shown: [
                    row[part] for row in shown("backorders")
                ],
                of(("backorders", part)) / length,
                size * members,
                SIZE,
            )
            # The share of those asked for, where enough of them are.
            many = np.asarray(asked) > 0.05
            with np.errstate(divide="ignore", invalid="ignore"):
                filled = np.asarray(1 - of(("short", part)) / asked)
            yield seen(
                "simulate fill_rates",
                lambda part=part, shown=shown, many=many: [
                    np.asarray(row[part])[many] for row in shown("fill_rates")
                ],
                filled[many],
                1 / np.asarray(asked)[many],
                SIZE,
            )


@problem("closed form: a mission is flown unless the last one flown failed")
def one_and_its_repairs():
    """One member whose repair takes it past the next mission, and one with
    no spare and none to come: the chance of each mission in turn."""
    q, count = -math.expm1(-3 / 40), 60
    alone = NonRepairableRBD(
        [("s", "a"), ("a", "t")], {"a": surv.Exponential.from_params([1 / 40])}
    )
    flight = PhasedMission([("sortie", 3.0, alone)])
    # Flown n missions in: 1, 1 - q, 1 - q (1 - q), ...
    flown = [1.0]
    while len(flown) < count:
        flown.append(1 - q * flown[-1])
    kept = [(1 - q) ** n for n in range(count)]
    slow = MissionProgramme(flight, 1, 6, per=24.0, repair_time=3.0)
    bare = MissionProgramme(flight, 1, 6, per=24.0, lead_time=math.inf)
    for programme, right, away in (
        (slow, flown, [3 * q * p for p in flown]),
        (bare, kept, [(240 - 4 * n - 3) * q * p for n, p in enumerate(kept)]),
    ):
        found = programme.simulate(240.0, mc_samples=10_000, seed=1)
        for name, value in (
            ("flown", math.fsum(right)),
            ("completed", math.fsum(right) * (1 - q)),
            ("aborted", math.fsum(right) * q),
            ("not_flown", count - math.fsum(right)),
            ("fit_share", 1 - math.fsum(away) / 240),
        ):
            yield Answer(
                f"{PROGRAMME}simulate {name}",
                getattr(found, name),
                value,
                standard_error=found.standard_errors[name],
            )
        yield Answer(
            PROGRAMME + "simulate used",
            found.spares.used["a"],
            math.fsum(right) * q,
            standard_error=found.spares.standard_errors["used"]["a"],
        )


def a_target(rng, operation: Operation, of: str, most: int):
    """A target of ``of`` for an ``operation``, which no stock comes so near
    to that the simulation could take it for the other side, and what each
    stock of up to ``most`` of each part gives. None if there is no such
    target."""
    parts = list(dict.fromkeys(operation.parts.values()))
    whole = len(operation.due)
    if of == "fit":
        whole = len(operation.fleet) * operation.ends[-1]
    shares, spread = {}, 1e-3
    for held in itertools.product(range(most + 1), repeat=len(parts)):
        totals = operation.followed(dict(zip(parts, held)), of)
        share = totals.of["unfit" if of == "fit" else of].sum() / whole
        shares[held] = 1 - share if of == "fit" else share
        spread = max(spread, totals.spread / whole)
    levels = sorted(shares.values())
    targets = [
        (low + high) / 2
        for low, high in zip(levels, levels[1:])
        if high - low > 14 * spread / EACH**0.5
    ]
    return (float(rng.choice(targets)), shares) if targets else None


@drawn(HOW + ", for every stock")
def stock_to_hold(rng):
    """The cheapest stock on which enough of the missions are flown, or
    completed, or the fleet is fit for enough of the time."""

    def spend(held) -> float:
        return sum(prices[part] * n for part, n in zip(parts, held))

    while True:
        size, members = int(rng.integers(1, 3)), int(rng.integers(1, 3))
        count = int(rng.integers(4, 9 if size * members < 4 else 6))
        operation = an_operation(rng, size, members, count, simple=True)
        parts = list(dict.fromkeys(operation.parts.values()))
        prices = {part: float(rng.uniform(1, 10)) for part in parts}
        of = str(rng.choice(["flown", "completed", "fit"]))
        most = 4 if len(parts) == 1 else 2
        found = a_target(rng, operation, of, most)
        if found is None:
            continue
        target, shares = found
        best = min((h for h in shares if shares[h] > target), key=spend)
        # Any stock with more of a part than these is to cost more.
        if spend(best) <= (most + 1) * min(prices.values()):
            break
    seed = int(rng.integers(1 << 30))
    ask = functools.cache(
        lambda: operation.programme().spares_stock(
            operation.ends[-1],
            **{of: target},
            prices=prices,
            tries=100,
            mc_samples=EACH,
            seed=seed,
        )
    )
    what = "spares_stock "
    for name, given, right in (
        ("stock", lambda: [ask().stock[part] for part in parts], best),
        ("spend", lambda: ask().spend, spend(best)),
        ("cheapest", lambda: ask().cheapest, True),
    ):
        yield Answer(PROGRAMME + what + name, given, right)
    yield seen(
        what + "share",
        lambda: (ask().share, ask().standard_error),
        shares[best],
        1,
        EACH,
    )
