"""Repairable systems described once and worked out twice: ``System.rbd()``
builds RePyability's diagram, and ``System.chain()`` writes the same
system's rules for a ``Chain``, from the guide's words.

Every time in one is made of exponential stages (``Stages``), so that the
chain is exact, while RePyability is given an ordinary surpyval model of
it: an exponential, a gamma, or a mixture of gammas.
"""

import math
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import product
from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    List,
    NamedTuple,
    Optional,
    Tuple,
    Union,
)

import numpy as np
import surpyval as surv

from repyability import NodeState, PerfectReliability, RepairableRBD
from repyability.tests.accuracy.chain import Chain


@dataclass(frozen=True)
class Stages:
    """A time made of exponential stages. Each route is ``(share, stages,
    rate)``: taken with that chance, its stages one after another at that
    rate. ``at_once`` is the share of no length (dead on arrival) and
    ``never`` the share that never ends."""

    routes: Tuple[Tuple[float, int, float], ...]
    at_once: float = 0.0
    never: float = 0.0

    @property
    def mean(self) -> float:
        """The mean of those that end, and are not over at once."""
        return sum(share * k / rate for share, k, rate in self.routes)

    @property
    def spread(self) -> float:
        """The standard deviation over the mean."""
        square = sum(s * k * (k + 1) / r**2 for s, k, r in self.routes)
        return math.sqrt(square / self.mean**2 - 1)

    def model(self):
        """The surpyval model with this time."""
        if len(self.routes) > 1:
            return surv.MixtureModel.from_params(
                surv.Gamma,
                [[float(k), rate] for _, k, rate in self.routes],
                [share for share, _, _ in self.routes],
            )
        ((_, k, rate),) = self.routes
        shares = {}
        if self.at_once:
            shares["f0"] = self.at_once
        if self.never:
            shares["lfp_p"] = 1 - self.never
        if k == 1:
            return surv.Exponential.from_params([rate], **shares)
        return surv.Gamma.from_params([float(k), rate], **shares)

    def begins(self, age: float = 0.0):
        """``(chance, stage)`` for one of some length as it starts, or
        having lasted to ``age``. A stage is ``(route, stages left)``."""
        found = []
        never = self.never / (1 - self.at_once)
        # (What every route's chance of lasting so long has in common, which
        # is 0 to a computer after 700 mean stages, is left out.)
        common = 0.0 if never else min(rate for _, _, rate in self.routes)
        for i, (share, k, rate) in enumerate(self.routes):
            for done in range(k if age else 1):
                past = math.exp((common - rate) * age) * (rate * age) ** done
                past *= (1 - never) * share / math.factorial(done)
                found.append((past, (i, k - done)))
        if never:
            found.append((never, (None, 1)))
        total = math.fsum(chance for chance, _ in found)
        return [(chance / total, stage) for chance, stage in found]

    def rate(self, stage) -> float:
        return 0.0 if stage[0] is None else self.routes[stage[0]][2]

    def outlasts(self, time: float) -> float:
        """The chance that it is longer than ``time``."""
        return self.never + sum(
            share
            * math.exp(-rate * time)
            * math.fsum(
                (rate * time) ** j / math.factorial(j) for j in range(k)
            )
            for share, k, rate in self.routes
        )


def following(outcomes, counts):
    """``outcomes`` with ``counts`` added to what each counts."""
    return [
        (chance, state, dict(Counter(counts) + Counter(more)))
        for chance, state, more in outcomes
    ]


def starting(doing, time: Stages, after, *then):
    """What follows as a ``time`` starts in which a unit is ``doing`` what it
    says: the stage it starts at; or, for the share of such times that are of
    no length, what comes ``after`` it, once it has been off line."""
    some = 1.0 - time.at_once
    began = [
        (some * chance, (doing, stage, *then), {})
        for chance, stage in time.begins()
    ]
    if not time.at_once:
        return began
    return began + [
        (time.at_once * chance, state, {**more, OFF: 1.0})
        for chance, state, more in after()
    ]


#: Counts the work that takes a unit off line for no length of time.
OFF = "off line"


class Number(NamedTuple):
    """A number of a unit: its ``value``, how far ``one`` small move takes
    it, and ``moved(j)``, the unit with it ``j`` of them up."""

    value: float
    one: float
    moved: Callable[[int], "Unit"]


@dataclass(frozen=True)
class Unit:
    """One component. ``repair`` None mends it in no time. ``replaced``
    is block replacement, ``(every, time)`` with a time of None for one in
    no time, or replacement at given times, a tuple of them in place of
    ``every``. ``on_condition`` is replacement at the inspections, one
    every so often, that find it at least an age: ``(every, age, time)``,
    the age one that no unit has exactly at an inspection (so no multiple of
    ``every``), and the unit likelier to fail before the next the older it is;
    the time may be a fixed one, shorter than ``every``, too. ``tested``
    hides its failures until a test finds them, ``(every, first, time,
    found, full)``: the share of failures an ordinary test finds, and how
    many tests apart the full ones are, which find them all. What is set on
    the clock, a fixed time included, is in whole steps.

    A state is what the unit is doing and the stage it is at: ``("up",
    stage)``, ``("repair", stage)``, ``("task", stage)`` for planned
    maintenance (the stage None for one the clock ends), ``("hidden",
    seen)`` once failed, until a test sees it,
    and ``("test", stage, state after)``. Replaced on condition, one up is
    ``("up", stage, more)`` once it is known at how ``many`` more inspections
    it is replaced."""

    life: Stages
    repair: Optional[Stages] = None
    replaced: Optional[
        Tuple[Union[int, Tuple[int, ...]], Optional[Stages]]
    ] = None
    on_condition: Optional[Tuple[int, int, Union[Stages, int, None]]] = None
    tested: Optional[Tuple[int, int, Optional[Stages], float, int]] = None
    age: float = 0.0

    def spec(self, step: float) -> dict:
        """The unit as RePyability is given it."""

        def length(time):
            if time is None:
                return "instant"
            if isinstance(time, int):
                return surv.ExactEventTime.from_params(time * step)
            return time.model()

        spec = {
            "reliability": self.life.model(),
            "repairability": length(self.repair),
        }
        if self.replaced:
            every, time = self.replaced
            if isinstance(every, tuple):
                when = {"replace_at": [t * step for t in every]}
            else:
                when = {"policy": "block", "interval": every * step}
            spec["preventive"] = {**when, "duration": length(time)}
        if self.on_condition:
            every, age, time = self.on_condition
            left = self.life.outlasts((age + every) * step)
            spec["preventive"] = {
                "policy": "condition",
                "interval": every * step,
                "threshold": 1 - left / self.life.outlasts(age * step),
                "duration": length(time),
            }
        if self.tested:
            every, first, time, found, full = self.tested
            spec["inspection"] = {
                "interval": every * step,
                "duration": length(time),
            }
            if first != every:
                spec["inspection"]["offset"] = first * step
            if found < 1:
                spec["inspection"]["coverage"] = found
                spec["inspection"]["full_test"] = full * every * step
        return spec

    def numbers(self, step: float) -> Dict[str, "Number"]:
        """The numbers of the unit that can be moved a little, by the names
        ``parameter_sensitivity`` has for them. How many stages a time has is
        none here, as it is whole, though the package can move it."""
        found = {}

        def on_the_clock(name, value: int, moved):
            """A time in whole steps, moved a millionth, or a step."""
            by = max(1, value // 1_000_000)
            found[name] = Number(
                value * step, by * step, lambda j: moved(value + j * by)
            )

        def of_a_time(name, time, moved):
            if isinstance(time, int):
                on_the_clock(name + ".T", time, moved)
            if not isinstance(time, Stages) or len(time.routes) > 1:
                return
            ((share, k, rate),) = time.routes
            of = {
                "failure_rate" if k == 1 else "beta": (
                    rate,
                    lambda v: replace(time, routes=((share, k, v),)),
                )
            }
            if time.at_once:
                of["f0"] = time.at_once, lambda v: replace(time, at_once=v)
            if time.never:
                of["lfp_p"] = (
                    1 - time.never,
                    lambda v: replace(time, never=1 - v),
                )
            for number, (value, given) in of.items():
                found[f"{name}.{number}"] = Number(
                    value,
                    value / 1000,
                    lambda j, value=value, given=given: moved(
                        given(value + j * value / 1000)
                    ),
                )

        def planned(k, value):
            """Those replacements, with the ``k``-th of them at ``value``."""
            times, time = self.replaced
            times = (*times[:k], value, *times[k + 1 :])
            return replace(self, replaced=(times, time))

        of_a_time("reliability", self.life, lambda x: replace(self, life=x))
        of_a_time(
            "repairability", self.repair, lambda x: replace(self, repair=x)
        )
        if self.replaced:
            every, time = self.replaced
            if isinstance(every, tuple):
                for k, due in enumerate(every):
                    on_the_clock(
                        f"preventive.replace_at.{k}", due, partial(planned, k)
                    )
            else:
                on_the_clock(
                    "preventive.interval",
                    every,
                    lambda x: replace(self, replaced=(x, time)),
                )
            of_a_time(
                "preventive.duration",
                time,
                lambda x: replace(self, replaced=(every, x)),
            )
        if self.tested:
            every, first, time, share, full = self.tested

            def set_to(**given):
                now = {
                    "every": every,
                    "first": first,
                    "time": time,
                    "share": share,
                    **given,
                }
                return replace(self, tested=(*now.values(), full))

            # With no first test of its own, that is an interval away.
            on_the_clock(
                "inspection.interval",
                every,
                lambda x: (
                    set_to(every=x, first=x)
                    if first == every
                    else set_to(every=x)
                ),
            )
            if first != every:
                on_the_clock(
                    "inspection.offset", first, lambda x: set_to(first=x)
                )
            if share < 1:
                found["inspection.coverage"] = Number(
                    share,
                    share / 1000,
                    lambda j: set_to(share=share + j * share / 1000),
                )
            of_a_time("inspection.duration", time, lambda x: set_to(time=x))
        return found

    def new(self, age: float = 0.0):
        """What a unit put into service does, or one up at an age: ``(chance,
        state, counts)``. One dead on arrival fails at once."""
        up = [(c, ("up", s), {}) for c, s in self.life.begins(age)]
        dead = 0.0 if age else self.life.at_once
        if not dead:
            return up
        up = [((1 - dead) * chance, *rest) for chance, *rest in up]
        if self.tested:
            return up + [(dead * c, s, n) for c, s, n in self.failed()]
        # Those that are mended in no time are put in once more.
        at_once = self.mended_at_once
        again = dead * at_once
        many = {"failures": again / (1 - again)}
        many["corrective"] = many["failures"]
        failed = []
        if at_once < 1:
            begun = [
                (dead * (1 - at_once) * chance, state, counts)
                for chance, state, counts in self.under_repair()
            ]
            failed = following(begun, {"failures": 1.0, "corrective": 1.0})
        return [
            (chance / (1 - again), state, counts)
            for chance, state, counts in following(up + failed, many)
        ]

    @property
    def mended_at_once(self) -> float:
        """The share of its repairs that take no time."""
        return 1.0 if self.repair is None else self.repair.at_once

    def under_repair(self):
        """What a repair that takes some time starts with."""
        return [(c, ("repair", s), {}) for c, s in self.repair.begins()]

    def starts(self):
        """What it is doing at the start: up, at its age. (Where some are
        mended in no time, one that is dead on arrival is told from one that
        is not: as many more are, on average, before one works.)"""
        dead = 0.0 if self.age else self.life.at_once
        starts = self.new(self.age)
        if not dead or not self.mended_at_once or self.tested:
            return starts
        up = [(c, ("up", s), {}) for c, s in self.life.begins()]
        return [((1 - dead) * chance, *rest) for chance, *rest in up] + [
            (dead * chance, state, counts)
            for chance, state, counts in self.failed()
        ]

    def failed(self):
        """What a failure leads to."""
        if self.tested:
            found = self.tested[3]
            return [
                (chance, ("hidden", seen), {"failures": 1.0})
                for chance, seen in ((found, True), (1 - found, False))
                if chance
            ]
        return following(self.mending(), {"failures": 1.0, "corrective": 1.0})

    def mending(self):
        """What follows as a repair starts."""
        if self.repair is None:
            return self.new()
        return starting("repair", self.repair, self.new)

    def moves(self, state):
        """``(rate, state after, counts)`` from a state."""
        doing, stage = state[:2]
        if stage is None or doing == "hidden":
            return []
        time = {
            "up": self.life,
            "repair": self.repair,
            "task": (self.replaced or self.on_condition or (None,))[-1],
            "test": self.tested and self.tested[2],
        }[doing]
        rate, (route, left) = time.rate(stage), stage
        if not rate:
            return []
        if left > 1:
            return [(rate, (doing, (route, left - 1), *state[2:]), {})]
        if doing == "up":
            after = self.failed()
        elif doing != "test":
            after = self.new()
        elif state[2] == "failed":
            after = self.mending()
        else:
            after = [(1.0, state[2], {})]
        return [(rate * chance, s, counts) for chance, s, counts in after]

    def due(self, t: int):
        """The rule of the work due at step ``t``, if any is."""
        if t in self.replacements(t):
            return partial(self.replacement, time=self.replaced[1])
        if self.on_condition:
            every, age, time = self.on_condition
            if t % every == 0:
                return self.inspection
            if (t + age) % every == 0:
                return self.known
            if isinstance(time, int) and t % every == time:
                return self.finished
        if self.tested:
            every, first, _, _, full = self.tested
            nth, left = divmod(t - first % every, every)
            if not left:
                return partial(self.test, full=nth % full == 0)
        return None

    def replacements(self, until: int):
        """When it is replaced, up to step ``until``, but on condition."""
        if not self.replaced:
            return ()
        every = self.replaced[0]
        if isinstance(every, tuple):
            return [t for t in every if t <= until]
        return range(every, until + 1, every)

    def known(self, state):
        """Put into service so far since an inspection, it will be old
        enough an inspection before one put into service from now on."""
        every, age, _ = self.on_condition
        if state[0] == "up" and len(state) == 2:
            state = (*state, age // every + 1)
        return [(1.0, state, {})]

    def finished(self, state):
        """The end of a replacement of a fixed time."""
        if state != ("task", None):
            return [(1.0, state, {})]
        return self.new()

    def inspection(self, state):
        """What an inspection does that replaces a unit old enough: nothing
        to one that is down."""
        every, age, time = self.on_condition
        if state[0] != "up":
            return [(1.0, state, {})]
        more = (state[2] if len(state) > 2 else age // every + 2) - 1
        if more:
            after = [(1.0, ("up", state[1], more), {})]
        else:
            after = self.replacement(state, time)
        return following(after, {"inspections": 1.0})

    def replacement(self, state, time: Union[Stages, int, None]):
        """What a replacement does that takes ``time``: nothing to one that
        is down."""
        if state[0] != "up":
            return [(1.0, state, {})]
        if time is None:
            after = self.new()
        elif isinstance(time, int):
            after = [(1.0, ("task", None), {})]
        else:
            after = starting("task", time, self.new)
        return following(after, {"preventive": 1.0})

    def test(self, state, full: bool):
        """What a test does; one due in a repair or a test is not done."""
        if state[0] not in ("up", "hidden"):
            return [(1.0, state, {})]
        found = state[0] == "hidden" and (state[1] or full)
        time = self.tested[2]

        def over():
            return self.mending() if found else [(1.0, state, {})]

        if time is None:
            after = over()
        else:
            # The unit is off line for the test, and does not age.
            then = "failed" if found else state
            after = starting("test", time, over, then)
        # A failure is found, and its repair charged, at the test's start.
        counts = {"inspections": 1.0, "corrective": float(found)}
        return following(after, counts)


def is_planned(state) -> bool:
    """Whether planned work alone holds a unit off line: a replacement, or
    a test of a working one."""
    return state[0] == "task" or state[0] == "test" and state[2][0] == "up"


#: Where the spec of a unit has the price of each of its counts.
PRICED = {
    "corrective": ("repair_cost",),
    "downtime": ("downtime_cost",),
    "preventive": ("preventive", "cost"),
    "inspections": ("inspection", "cost"),
}


@dataclass
class System:
    """Units in a diagram of ``edges`` from ``"s"`` to ``"t"``, with
    ``votes`` (``{node: k}``, junctions that need ``k`` of the branches into
    them). ``step`` is the length of the clock's step. ``prices`` are what
    a unit's counts are charged, by ``(unit, count)`` (see ``PRICED``), and
    each hour that the system is down, as ``"downtime"``."""

    units: Dict[Hashable, Unit]
    edges: List[Tuple[Hashable, Hashable]]
    votes: Dict[Hashable, int] = field(default_factory=dict)
    step: float = 1.0
    crews: Optional[int] = None
    prices: Dict[Hashable, float] = field(default_factory=dict)
    _known: Dict[frozenset, bool] = field(default_factory=dict, repr=False)

    def rbd(self, **options) -> RepairableRBD:
        nodes = {}
        for name, unit in self.units.items():
            nodes[name] = spec = unit.spec(self.step)
            for count, (*into, key) in PRICED.items():
                if (name, count) in self.prices:
                    priced = spec[into[0]] if into else spec
                    priced[key] = self.prices[name, count]
        nodes |= {vote: PerfectReliability for vote in self.votes}
        if self.crews is not None:
            options["repair_crews"] = self.crews
        if "downtime" in self.prices:
            options["downtime_cost_rate"] = self.prices["downtime"]
        return RepairableRBD(self.edges, nodes, k=self.votes, **options)

    def spent(self, count: Callable[[Hashable], Any]) -> Any:
        """What is paid, at the ``prices``, for what ``count`` gives of each
        of the chain's counts."""
        return sum(price * count(name) for name, price in self.prices.items())

    @property
    def state(self) -> Optional[dict]:
        """The start, for ``state=``: None from new. (One that is tested has
        just been, and next is after an interval.)"""
        ages = {
            name: NodeState(
                age=unit.age, since_scheduled=0.0 if unit.tested else None
            )
            for name, unit in self.units.items()
            if unit.age
        }
        return ages or None

    def works(self, up) -> bool:
        """Whether the system works with the units ``up`` working."""
        into: Dict[Hashable, list] = {}
        for a, b in self.edges:
            into.setdefault(b, []).append(a)

        def passes(node) -> bool:
            if node == "s":
                return True
            if node in self.units and node not in up:
                return False
            return sum(map(passes, into[node])) >= self.votes.get(node, 1)

        return passes("t")

    def working(self, state, without=None, planned: bool = False) -> bool:
        """Whether it works in a state of the chain, the unit in place
        ``without`` taken as down, and with ``planned`` those held off line
        by planned work alone taken as up."""
        up = frozenset(
            name
            for i, (name, unit) in enumerate(zip(self.units, state))
            if i != without
            and (unit[0] == "up" or planned and is_planned(unit))
        )
        if up not in self._known:
            self._known[up] = self.works(up)
        return self._known[up]

    def slopes(
        self, values: Callable[["System"], Any], most: Optional[int] = None
    ) -> Dict[tuple, Any]:
        """How ``values``, a function of a system, moves with each number of
        each unit, ``{(unit, name): slope}``, for a change in proportion to
        the number: by the differences of four points. Nan where there is no
        slope: where it moves one way with a little more of the number and
        another with a little less, as when two units' work on one day is
        moved apart. With ``most``, of so many of the numbers, from the
        first to the last."""
        listed = [
            (name, number, each)
            for name, unit in self.units.items()
            for number, each in unit.numbers(self.step).items()
        ]
        if most is not None and len(listed) > most:
            some = np.linspace(0, len(listed) - 1, most).round().astype(int)
            listed = [listed[i] for i in some]
        found, here = {}, np.asarray(values(self))
        for name, number, (value, one, moved) in listed:
            low2, low, high, high2 = (
                np.asarray(
                    values(replace(self, units={**self.units, name: moved(j)}))
                )
                - here
                for j in (-2, -1, 1, 2)
            )
            rise = (8 * (high - low) - (high2 - low2)) / 12
            # The slope from above and from below, by three points each.
            above, below = 2 * high - high2 / 2, low2 / 2 - 2 * low
            apart = abs(above - below) > 1e-9 * abs(here) + 0.05 * np.maximum(
                abs(above), abs(below)
            )
            found[name, number] = value / one * np.where(apart, np.nan, rise)
        return found

    def chain(self, stop: bool = False, until: Optional[int] = None) -> Chain:
        """The system's rules, for a chain whose states list each unit's.
        With ``stop``, it is followed only to its first failure; the work
        due after step ``until`` is left out."""
        names = list(self.units)
        units = list(self.units.values())
        works = self.working

        def counts_of(outcome) -> Counter:
            """Each unit's counts, under ``(name, count)``."""
            return Counter(
                {
                    (name, count): amount
                    for name, more in zip(names, outcome)
                    for count, amount in more.items()
                }
            )

        def failures(state, i, more) -> float:
            """The system's failures by those of the unit in place ``i``:
            each is one if the system works with it up, and not without."""
            up = (*state[:i], ("up", None), *state[i + 1 :])
            if more.get("failures") and works(up) and not works(state, i):
                return more["failures"]
            return 0.0

        def moves(state):
            if stop and not works(state):
                return
            for i, unit in enumerate(units):
                for rate, after, more in unit.moves(state[i]):
                    counts = {(names[i], c): v for c, v in more.items()}
                    counts["failures"] = failures(state, i, more)
                    yield rate, (*state[:i], after, *state[i + 1 :]), counts

        def gains(state):
            counts = {
                (name, "downtime"): 1.0
                for name, unit in zip(names, state)
                if unit[0] != "up"
            }
            if not works(state):
                counts["downtime"] = 1.0
                if works(state, planned=True):
                    counts["planned downtime"] = 1.0
            return counts

        def task(due):
            """What happens at a time with these units' work due: each
            unit's rule, or none, by its place."""

            def rule(state):
                if stop and not works(state):
                    return [(1.0, state, {})]
                each = [
                    rule_of(unit) if rule_of else [(1.0, unit, {})]
                    for rule_of, unit in zip(due, state)
                ]
                found = []
                for outcome in product(*each):
                    chances, after, more = zip(*outcome)
                    counts = counts_of(more)
                    # At one instant the units taken off line stop first,
                    # however short the time.
                    now = tuple(
                        (
                            then
                            if is_planned(then)
                            else ("task", None) if each.get(OFF) else unit
                        )
                        for unit, then, each in zip(state, after, more)
                    )
                    if works(state) and not works(now):
                        counts["planned outages"] = 1.0
                    # Then those back in no time start, one by one; one
                    # dead on arrival fails before the next is back.
                    for i, then in enumerate(after):
                        counts["failures"] += failures(now, i, more[i])
                        now = (*now[:i], then, *now[i + 1 :])
                    found.append((math.prod(chances), after, counts))
                return found

            return rule

        last = self.period or self.planned
        tasks = {
            t: task([unit.due(t) for unit in units])
            for t in self._times(last if until is None else min(last, until))
        }
        start: Counter = Counter()
        begun: Counter = Counter()
        for outcome in product(*(unit.starts() for unit in units)):
            chances, state, more = zip(*outcome)
            chance = math.prod(chances)
            start[state] += chance
            # Those dead on arrival all fail at once.
            counts = counts_of(more)
            now = tuple(
                ("dead", None) if each.get("failures") else unit
                for unit, each in zip(state, more)
            )
            counts["failures"] = float(not works(now))
            # Those mended in no time are then back, one by one, each after
            # the others that are dead.
            for i, unit in enumerate(state):
                if now[i] != unit:
                    others = {"failures": more[i]["failures"] - 1}
                    counts["failures"] += failures(now, i, others)
                    now = (*now[:i], unit, *now[i + 1 :])
            for count, amount in counts.items():
                begun[count] += chance * amount
        return Chain(start, moves, gains, tasks, begun)

    @property
    def planned(self) -> int:
        """The last of the given times at which units are replaced (0 with
        none), which none of a system set on a period may have."""
        plans = [u.replaced[0] for u in self.units.values() if u.replaced]
        return max([p[-1] for p in plans if isinstance(p, tuple)], default=0)

    @property
    def period(self) -> Optional[int]:
        """How long the work set on the clock takes to repeat, in steps
        (None with none, or with given times)."""
        every = []
        for unit in self.units.values():
            if unit.replaced and not isinstance(unit.replaced[0], tuple):
                every.append(unit.replaced[0])
            if unit.on_condition:
                every.append(unit.on_condition[0])
            if unit.tested:
                every.append(unit.tested[0] * unit.tested[4])
        return math.lcm(*every) if every else None

    def _times(self, until: int) -> List[int]:
        """When any unit has work due, above 0 and up to ``until``."""
        found: set = set()
        for unit in self.units.values():
            found |= set(unit.replacements(until))
            if unit.on_condition:
                every, age, time = unit.on_condition
                found |= set(range(every, until + 1, every))
                found |= set(range(-age % every, until + 1, every))
                if isinstance(time, int):
                    found |= set(range(time, until + 1, every))
            if unit.tested:
                every, first = unit.tested[:2]
                found |= set(range(first, until + 1, every))
        return sorted(found)

    def schedule(self, until: int):
        """``(time, task)`` up to ``until``, for ``Chain.follow``."""
        period = self.period
        if period is None:
            return [(t, t) for t in self._times(until)]
        return [(t, (t - 1) % period + 1) for t in self._times(until)]
