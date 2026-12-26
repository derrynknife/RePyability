"""Units that depend on each other and are of lives that no chain of stages
follows: safe for a time and then of a Weibull, lognormal or gamma life,
some of them dead on arrival and some that never fail.

Each kind (few repair crews, a spare standing by, shocks that fail several,
stages one after another, replacement on condition) is played here one
event at a time by the guide's words, many times over; the mean time up
and the mean number of failures are right to the plays' own standard
error, which RePyability's own, where it simulates too, is added to."""

import bisect
import functools
import heapq
import itertools
import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import surpyval as surv

from repyability import (
    CCFGroup,
    DegradingNode,
    PerfectReliability,
    RepairableRBD,
    Shocks,
)
from repyability.tests.accuracy.any_life import a_shape as a_shape_of
from repyability.tests.accuracy.any_life import law_of
from repyability.tests.accuracy.repairable import SHAPES
from repyability.tests.accuracy.shared import Asked, a_mean, a_shape
from repyability.tests.accuracy.standard import Answer, drawn, often, problem

HOW = "played one event at a time, by the guide's words; simulated"

PLAYS = 3000


@dataclass(frozen=True)
class Law:
    """A time: safe for ``offset``, then of a surpyval ``kind``; ``dead``
    is the share over at once and ``never`` that of no end."""

    kind: str
    params: Any
    offset: float = 0.0
    dead: float = 0.0
    never: float = 0.0

    def model(self):
        more = {}
        if self.offset:
            more["gamma"] = self.offset
        if self.dead:
            more["f0"] = self.dead
        if self.never:
            more["lfp_p"] = 1 - self.never
        return getattr(surv, self.kind).from_params(list(self.params), **more)

    def draws(self, rng, size):
        """So many of them, one after another."""
        times = self.offset + law_of(
            getattr(surv, self.kind), self.params
        ).rvs(size=size, random_state=rng)
        which = rng.random(size)
        times = np.where(which < self.dead, 0.0, times)
        return np.where(which >= 1 - self.never, math.inf, times)

    def lasts(self, t):
        """The chance that it is longer than each ``t``."""
        base = law_of(getattr(surv, self.kind), self.params).sf(
            np.maximum(t - self.offset, 0.0)
        )
        return self.never + (1 - self.dead - self.never) * base


class Drawn:
    """A ``Law``'s times, handed out one at a time."""

    def __init__(self, law: Optional[Law], rng):
        self.law, self.rng, self.left = law, rng, iter(())

    def next(self) -> float:
        if self.law is None:
            return 0.0
        for time in self.left:
            return time
        self.left = iter(self.law.draws(self.rng, 4096).tolist())
        return next(self.left)


class Clock:
    """What a system does by ``until``: how long it is up, and how often its
    units fail."""

    def __init__(self, works, up, until):
        self.works, self.up, self.until = works, set(up), until
        self.at = self.hours = 0.0
        self.failures = 0

    def to(self, t):
        """Time passes, up to ``t``."""
        t = min(t, self.until)
        if self.works(self.up):
            self.hours += t - self.at
        self.at = t


@dataclass(frozen=True)
class Crews:
    """Units in a diagram that share ``crews``, the first to fail repaired
    first, and that shocks at a ``rate`` fail, each with the chance ``p``."""

    lives: dict
    repairs: dict
    works: Any
    crews: float = math.inf
    rate: float = 0.0
    p: float = 0.0

    def play(self, rng, until, plays):
        lives = {n: Drawn(law, rng) for n, law in self.lives.items()}
        repairs = {n: Drawn(law, rng) for n, law in self.repairs.items()}
        for _ in range(plays):
            yield self._once(rng, lives, repairs, until)

    def _once(self, rng, lives, repairs, until):
        clock = Clock(self.works, (), until)
        events: list = []
        waiting: list = []
        count = itertools.count()
        due: dict = {}
        busy = 0

        def put(t, what, name=None):
            due[what, name] = key = next(count)
            if t < until:
                heapq.heappush(events, (t, key, what, name))

        def put_in(t, name):
            clock.up.add(name)
            life = lives[name].next()
            if life:
                put(t + life, "fails", name)
            else:
                fail(t, name)

        def fail(t, name):
            nonlocal busy
            clock.up.discard(name)
            clock.failures += 1
            due["fails", name] = None
            if busy < self.crews:
                busy += 1
                put(t + repairs[name].next(), "mended", name)
            else:
                waiting.append(name)

        for name in lives:
            put_in(0.0, name)
        if self.rate:
            put(rng.exponential(1 / self.rate), "shock")
        while events:
            t, key, what, name = heapq.heappop(events)
            if due[what, name] != key:
                continue
            clock.to(t)
            if what == "fails":
                fail(t, name)
            elif what == "mended":
                busy -= 1
                if waiting:
                    busy += 1
                    first = waiting.pop(0)
                    put(t + repairs[first].next(), "mended", first)
                put_in(t, name)
            else:
                for each in lives:
                    if each in clock.up and rng.random() < self.p:
                        fail(t, each)
                put(t + rng.exponential(1 / self.rate), "shock")
        clock.to(until)
        return clock.hours, clock.failures, clock.failures


@dataclass(frozen=True)
class InTurn:
    """One unit at a time, its life each of ``lives`` in turn; back after
    its ``repair``. It is inspected every so often, by ``condition``:
    ``(interval, chance)``, and replaced at once if a unit of its age fails
    before the next inspection with more than that chance."""

    lives: tuple
    repair: Optional[Law]
    condition: Any = None

    def play(self, rng, until, plays):
        lives = [Drawn(law, rng) for law in self.lives]
        repair = Drawn(self.repair, rng)
        replaces = self._rule(until)
        for _ in range(plays):
            t, hours, failures = 0.0, 0.0, 0
            while t < until:
                life = math.fsum(each.next() for each in lives)
                ends = t + life
                replaced = self._replaced(t, min(ends, until), replaces)
                if replaced is not None:
                    hours += replaced - t
                    t = replaced
                    continue
                hours += min(ends, until) - t
                if ends >= until:
                    break
                failures += 1
                t = ends + repair.next()
            yield hours, failures, failures

    def _rule(self, until):
        """The ages at which what an inspection does changes, the first a
        unit's that is kept: replaced from the first on, kept from the
        second, and so on."""
        if self.condition is None:
            return []
        (law,), (every, chance) = self.lives, self.condition

        def replaces(age):
            return 1 - law.lasts(age + every) / law.lasts(age) > chance

        ages = np.linspace(0.0, until, 20_001)
        old = replaces(ages)
        found = [0.0] if old[0] else []
        for k in np.flatnonzero(old[1:] != old[:-1]):
            low, high = ages[k], ages[k + 1]
            for _ in range(60):
                middle = (low + high) / 2
                if replaces(middle) == old[k]:
                    low = middle
                else:
                    high = middle
            found.append(high)
        return found

    def _replaced(self, t, ends, rule):
        """The inspection that replaces a unit put in at ``t``, if one does
        before it ``ends``."""
        if not rule:
            return None
        every = self.condition[0]
        # The first after it: one put in at an inspection waits for the next,
        # whichever side of it the division rounds to.
        nth = math.floor(t / every)
        while every * nth <= t:
            nth += 1
        while every * nth < ends:
            if bisect.bisect_right(rule, every * nth - t) % 2:
                return every * nth
            nth += 1
        return None


@dataclass(frozen=True)
class Spare:
    """A unit and its cold spare, switched in with a chance: if it is not,
    it waits on, and the failed unit works again once it is mended. One
    unit is repaired at a time, or both at once."""

    life: Law
    repair: Law
    switches: float
    crews: int

    def play(self, rng, until, plays):
        life, repair = Drawn(self.life, rng), Drawn(self.repair, rng)
        for _ in range(plays):
            yield self._once(rng, life, repair, until)

    def _once(self, rng, life, repair, until):
        # When the unit that works fails (None: none does), the spares that
        # wait, and when each repair under way ends; ``queued`` wait for it.
        t = hours = 0.0
        failures, broken, spares, queued = 0, 0, 1, 0
        ends, repairs = life.next(), []
        while True:
            then = min([until, *repairs, *([] if ends is None else [ends])])
            if ends is not None:
                hours += then - t
            t = then
            if t >= until:
                return hours, failures, broken
            if ends == t:
                broken, ends = broken + 1, None
                if len(repairs) < self.crews:
                    repairs.append(t + repair.next())
                else:
                    queued += 1
                if spares and rng.random() < self.switches:
                    spares -= 1
                    ends = t + life.next()
                failures += ends is None
                continue
            repairs.remove(t)
            if queued:
                queued -= 1
                repairs.append(t + repair.next())
            if ends is None:
                ends = t + life.next()
            else:
                spares += 1


def a_law(rng, mean, shares=True) -> Law:
    """A law of a mean and any spread to 3; with ``shares``, some are safe
    at first, dead on arrival, or never fail."""
    kind, params, _ = a_shape_of(rng, mean)
    law = Law(kind.name, tuple(map(float, params)))
    if not shares:
        return law
    offset = mean * rng.uniform(0.05, 1) if rng.random() < 0.6 else 0.0
    dead = rng.uniform(0.01, 0.5) if rng.random() < 0.3 else 0.0
    never = rng.uniform(0.01, 0.45) if rng.random() < 0.3 else 0.0
    return Law(law.kind, law.params, float(offset), float(dead), float(never))


def held(rng, rbd, played, until, names) -> list:
    """The time up and the failures of a system as it is worked out, and as
    it is simulated, beside what is ``played``: ``(hours up, the nodes'
    failures, the units' repairs begun or waited for)``."""
    plays = np.array(list(played.play(rng, until, PLAYS))).T
    if not often(min(plays[1].sum(), PLAYS - np.sum(plays[0] == until))):
        return []
    plays[0] /= until
    up, failures, broken = plays.mean(axis=1)
    errors = plays.std(axis=1, ddof=1) / math.sqrt(PLAYS)
    seed = int(rng.integers(2**31))
    run = Asked(
        lambda: rbd.availability(
            until, mc_samples=PLAYS, seed=seed, control_variate=False
        )
    )
    said = "RepairableRBD."
    events = functools.cache(lambda: rbd.expected_events(until))
    found = [
        Answer(
            said + "expected_events system_downtime",
            lambda: 1 - float(events().system_downtime) / until,
            up,
            standard_error=errors[0],
        ),
        Answer(
            said + "expected_events node_failures",
            lambda: math.fsum(
                float(events().node_failures[name]) for name in names
            ),
            failures,
            standard_error=errors[1],
        ),
    ]
    for what, interval, right, error in (
        ("up", lambda it: it.mean_availability_interval(), up, errors[0]),
        ("cost", lambda it: it.cost.mean_interval(), broken, errors[2]),
    ):

        def off_by(_, interval=interval, error=error):
            return math.hypot(interval(run.value).standard_error, error)

        found.append(
            Answer(
                f"{said}availability {what}",
                run.of(lambda it, interval=interval: interval(it).estimate),
                right,
                standard_error=off_by,
            )
        )
    return found


def specs(lives, repairs):
    return {
        name: {
            "reliability": life.model(),
            "repairability": repairs[name].model(),
            "repair_cost": 1.0,
        }
        for name, life in lives.items()
    }


def again(problem):
    """Draws until what is drawn fails often enough to say."""

    def run(rng):
        while not (found := problem(rng)):
            pass
        yield from found

    run.__name__, run.__doc__ = problem.__name__, problem.__doc__
    run.__module__ = problem.__module__
    return run


@drawn(HOW)
@again
def crews_and_shocks(rng):
    """Two or three units of any lives that share a repair crew or two, or
    that shocks fail together, or both."""
    names, edges, votes = a_shape(rng, 2, 3)
    means = {name: a_mean(rng) for name in names}
    lives = {name: a_law(rng, mean) for name, mean in means.items()}
    repairs = {
        name: a_law(rng, mean * 10 ** rng.uniform(-1.5, 0), shares=False)
        for name, mean in means.items()
    }
    options: dict = {}
    crews, rate, p, kind = math.inf, 0.0, 0.0, rng.integers(3)
    if kind != 0:
        rate = 1 / means[names[0]]
        p = float(rng.uniform(0.1, 0.9))
        options["ccf_groups"] = [CCFGroup(list(names), Shocks(rate, p))]
    if kind != 1:
        crews = options["repair_crews"] = int(rng.integers(1, len(names)))
    need = votes and next(iter(votes.values()))
    paths = {
        ("a", "b"): [{"a"}, {"b"}] if ("s", "b") in edges else [{"a", "b"}],
    }.get(tuple(names))

    def works(up):
        if need:
            return len(up) >= need
        if paths:
            return any(path <= up for path in paths)
        return "c" in up and ("a" in up or "b" in up)

    rbd = RepairableRBD(
        edges,
        specs(lives, repairs) | dict.fromkeys(votes, PerfectReliability),
        k=dict(votes),
        **options,
    )
    played = Crews(lives, repairs, works, crews, rate, p)
    until = float(max(means.values()) * rng.uniform(1, 5))
    return held(rng, rbd, played, until, names)


ONE = SHAPES["one"][1]


@drawn(HOW)
@again
def a_spare_of_any_life(rng):
    """A unit and its cold spare of any life, the switch sure or not, one
    repair at a time or both at once."""
    mean = a_mean(rng)
    life = a_law(rng, mean)
    repair = a_law(rng, mean * 10 ** rng.uniform(-1.5, 0), shares=False)
    switches = 1.0 if rng.random() < 0.5 else float(rng.uniform(0.5, 1))
    crews = int(rng.integers(1, 3))
    spec = specs({"a": life}, {"a": repair})
    spec["a"]["standby"] = {
        "units": 2,
        "k": 1,
        "dormancy_factor": 0.0,
        "switching_probability": switches,
    }
    rbd = RepairableRBD(ONE, spec, repair_crews=crews)
    played = Spare(life, repair, switches, crews)
    return held(rng, rbd, played, float(mean * rng.uniform(1, 5)), "a")


@drawn(HOW)
@again
def stages_of_any_life(rng):
    """A unit that degrades through two or three stages of any lives."""
    mean, count = a_mean(rng), int(rng.integers(2, 4))
    stages = tuple(
        a_law(rng, mean / count, shares=j == 0 or rng.random() < 0.3)
        for j in range(count)
    )
    repair = a_law(rng, mean * 10 ** rng.uniform(-1.5, 0), shares=False)
    spec = {
        "reliability": DegradingNode(
            [(100.0 - 10 * j, law.model()) for j, law in enumerate(stages)]
        ),
        "repairability": repair.model(),
        "repair_cost": 1.0,
    }
    rbd = RepairableRBD(ONE, {"a": spec}, capacity={"a": 100.0})
    until = float(mean * rng.uniform(1, 5))
    return held(rng, rbd, InTurn(stages, repair), until, "a")


@drawn(HOW)
@again
def any_life_on_condition(rng):
    """A unit of any life replaced, in no time, at an inspection that finds
    it more likely than so to fail before the next."""
    mean = a_mean(rng)
    life = a_law(rng, mean)
    repair = a_law(rng, mean * 10 ** rng.uniform(-2, -0.5), shares=False)
    every = float(mean * 10 ** rng.uniform(-1, 0))
    chance = float(rng.uniform(0.05, 0.8))
    spec = specs({"a": life}, {"a": repair})
    spec["a"]["preventive"] = {
        "policy": "condition",
        "interval": every,
        "threshold": chance,
        "duration": "instant",
    }
    rbd = RepairableRBD(ONE, spec)
    played = InTurn((life,), repair, (every, chance))
    return held(rng, rbd, played, float(mean * rng.uniform(1, 5)), "a")


@problem("closed form: none is replaced before the first can fail")
def guaranteed_for_many_inspections():
    """A unit that cannot fail in its first 1,000 hours, of 900 more on
    average after them, inspected every 100 hours and replaced only once it
    is 99.99% likely to fail before the next: how often it has failed by
    1,500 and by 2,000 hours, mended in no time."""
    life = surv.Exponential.from_params([1 / 900], gamma=1000.0)
    spec = {
        "reliability": life,
        "repairability": "instant",
        "preventive": {
            "policy": "condition",
            "interval": 100.0,
            "threshold": 0.9999,
            "duration": "instant",
        },
    }
    rbd = RepairableRBD(ONE, {"a": spec})
    for t in (1500.0, 2000.0):
        yield Answer(
            "RepairableRBD.expected_events node_failures",
            lambda t=t: rbd.expected_events(t).node_failures["a"],
            -math.expm1(-(t - 1000) / 900),
        )
