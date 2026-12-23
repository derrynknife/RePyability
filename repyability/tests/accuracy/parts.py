"""Repairable diagrams whose units depend on each other, described once and
worked out twice: ``Diagram.rbd()`` builds RePyability's, and
``Diagram.chain()`` writes the same rules for a ``Chain``, from the guide's
words.

A diagram is made of *parts* that are independent of each other. A part is
one unit (``Alone``) or several that depend on each other: units sharing
repair crews, or failed together by a common cause (``Crewed``, ``Struck``),
the units of one node (``Group``), or a node of states (``Markov``,
``Degrading``). A part says what it may do next as ``Change``s, and which
of its nodes work.
"""

import itertools
import math
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Hashable,
    List,
    NamedTuple,
    Optional,
    Tuple,
)

import surpyval as surv

from repyability import (
    DegradingNode,
    MarkovComponent,
    PerfectReliability,
    RepairableRBD,
)
from repyability.tests.accuracy.chain import Chain, exponential
from repyability.tests.accuracy.systems import (
    Stages,
    System,
    Unit,
    following,
    is_planned,
)


class Change(NamedTuple):
    """One thing that may happen: its rate (or at a set time its
    probability), the state after it, what it counts (``{(node, count):
    1.0}``), and the nodes that go down for an instant on the way."""

    size: float
    after: Any
    counts: dict = {}
    meanwhile: FrozenSet[Hashable] = frozenset()


def failing(names, corrective: bool = True) -> dict:
    """What the failures of ``names`` count."""
    counts = ("failures", "corrective") if corrective else ("failures",)
    return {(name, count): 1.0 for name in names for count in counts}


class Part:
    """What every part has."""

    @property
    def names(self) -> Tuple[Hashable, ...]:
        """Its nodes."""
        raise NotImplementedError

    def specs(self, step: float) -> dict:
        """Its nodes as RePyability is given them."""
        raise NotImplementedError

    def begins(self) -> List[Tuple[float, Any]]:
        """``(chance, state)`` at 0."""
        raise NotImplementedError

    def moves(self, state) -> List[Change]:
        raise NotImplementedError

    def up(self, state) -> FrozenSet[Hashable]:
        """The nodes that work."""
        raise NotImplementedError

    def planned(self, state) -> FrozenSet[Hashable]:
        """The nodes held off line by planned work alone."""
        return frozenset()

    def due(self, t: int) -> Optional[Callable[[Any], List[Change]]]:
        """The rule of what is due at step ``t``, if anything is."""
        return None

    def period(self) -> Optional[int]:
        """How long what is set on the clock takes to repeat, in steps."""
        return None

    def times(self, until: int) -> set:
        """When something is due, above 0 and up to ``until``."""
        return set()


def times_due(unit: Unit, until: int) -> set:
    """When ``unit`` has something due, above 0 and up to ``until``."""
    if isinstance(unit, Timed):
        every, first = unit.tested[:2]
        found = set()
        for after in unit.stops():
            at = (first + after) % every or every
            found |= set(range(at, until + 1, every))
        return found
    return set(System({None: unit}, [])._times(until))


@dataclass(frozen=True)
class Alone(Part):
    """A unit that depends on nothing else."""

    name: Hashable
    unit: Unit

    @property
    def names(self):
        return (self.name,)

    def specs(self, step):
        return {self.name: self.unit.spec(step)}

    def begins(self):
        return [(c, state) for c, state, _ in self.unit.new(self.unit.age)]

    def _changes(self, listed):
        for size, after, more in listed:
            again = "failures" in more and after[0] == "up"
            yield Change(
                size,
                after,
                {(self.name, count): n for count, n in more.items()},
                frozenset([self.name] if again else []),
            )

    def moves(self, state):
        return self._changes(self.unit.moves(state))

    def up(self, state):
        return frozenset([self.name] if state[0] == "up" else [])

    def planned(self, state):
        return frozenset([self.name] if is_planned(state) else [])

    def due(self, t):
        rule = self.unit.due(t)
        return rule and (lambda state: list(self._changes(rule(state))))

    def period(self):
        return System({self.name: self.unit}, []).period

    def times(self, until):
        return times_due(self.unit, until)


@dataclass(frozen=True)
class Crewed(Part):
    """Units that fail at constant rates and are repaired at constant rates
    (None: in no time) by ``crews`` repair crews (None: enough).

    ``causes`` are the failures' causes, ``(rate, the units it fails)``: a
    unit's own, and those shared by several, which fail those that are up.
    A failed unit takes a free crew or waits for one, and a crew that is
    free takes the waiting unit of the highest ``priority``, then the first
    to fail. With ``call`` a call-out crew comes when that many wait, and
    leaves when a crew finds nothing to take.

    A state is ``(under repair, waiting)``, the waiting in the order they
    failed. The others are up."""

    units: Tuple[Hashable, ...]
    causes: Tuple[Tuple[float, Tuple[Hashable, ...]], ...]
    repairs: Dict[Hashable, Optional[float]]
    crews: Optional[int] = None
    priority: Dict[Hashable, float] = field(default_factory=dict)
    call: Optional[int] = None
    down: Tuple[Hashable, ...] = ()
    #: Each unit's rate of failing as RePyability is given it.
    rates: Dict[Hashable, float] = field(default_factory=dict)

    @property
    def names(self):
        return self.units

    def specs(self, step):
        found = {}
        for name in self.names:
            repair = self.repairs[name]
            found[name] = {
                "reliability": surv.Exponential.from_params(
                    [self.rates[name]]
                ),
                "repairability": (
                    "instant"
                    if repair is None
                    else surv.Exponential.from_params([repair])
                ),
            }
            if name in self.priority:
                found[name]["priority"] = self.priority[name]
        return found

    def begins(self):
        return [(1.0, (frozenset(self.down), ()))]

    def up(self, state):
        return frozenset(self.names) - state[0] - set(state[1])

    def moves(self, state):
        under, waiting = state
        up = self.up(state)
        for rate, struck in self.causes:
            fail = [
                name for name in self.names if name in struck and name in up
            ]
            if fail:
                after = state
                for name in fail:
                    after = self.falls_due(after, name)
                yield Change(rate, after, failing(fail), frozenset(fail))
        for name in under:
            rate = self.repairs[name]
            yield Change(rate, self.freed(under - {name}, waiting))

    def falls_due(self, state, name):
        """The repair of ``name`` falls due."""
        under, waiting = state
        if self.crews is None or len(under) < self.crews:
            mended = self.repairs[name] is None
            return state if mended else (under | {name}, waiting)
        waiting = (*waiting, name)
        if self.call == len(waiting) and len(under) == self.crews:
            return self.freed(under, waiting)
        return under, waiting

    def freed(self, under, waiting):
        """A crew is free: it takes the next to wait, and the next again
        if that takes no time."""
        while waiting:
            name = max(waiting, key=lambda each: self.priority.get(each, 0))
            waiting = tuple(each for each in waiting if each != name)
            if self.repairs[name] is not None:
                return under | {name}, waiting
        return under, waiting


@dataclass(frozen=True)
class Group(Part):
    """Several alike units in one node, up while at least ``k`` operate.

    By default a standby group: ``k`` operate and the rest are spares,
    which age at ``dormancy`` of an operating unit's rate. When an
    operating unit fails, the spare that has waited longest is switched
    in, if the switch works (with the chance ``switching``). A repaired
    unit fills an empty position, or joins the spares.

    With ``pace``, every unit that is up operates, each ageing at
    ``pace(how many operate)``.

    A state is ``(operating, spares, under repair, waiting)``: the stages
    of the lives and repairs, the spares in the order they wait, and how
    many wait for one of the ``crews`` (None: enough)."""

    name: Hashable
    life: Stages
    repair: Stages
    units: int
    k: int = 1
    dormancy: float = 0.0
    switching: float = 1.0
    crews: Optional[int] = None
    pace: Optional[Callable[[int], float]] = None
    given: dict = field(default_factory=dict)

    @property
    def names(self):
        return (self.name,)

    def specs(self, step):
        spec = {
            "reliability": self.life.model(),
            "repairability": self.repair.model(),
        }
        if self.pace is None:
            spec["standby"] = {
                "units": self.units,
                "k": self.k,
                "dormancy_factor": self.dormancy,
                "switching_probability": self.switching,
            }
        return {self.name: spec | self.given}

    def begins(self):
        found: Dict[Any, float] = {}
        for each in itertools.product(self.life.begins(), repeat=self.units):
            stages = tuple(stage for _, stage in each)
            first = self.units if self.pace else self.k
            state = (_sorted(stages[:first]), stages[first:], (), 0)
            chance = math.prod(c for c, _ in each)
            found[state] = found.get(state, 0.0) + chance
        return [(chance, state) for state, chance in found.items()]

    def up(self, state):
        return frozenset([self.name] if len(state[0]) >= self.k else [])

    def moves(self, state):
        on, spares, under, waiting = state
        pace = self.pace(len(on)) if self.pace and on else 1.0
        for i, stage in enumerate(on):
            rest = (*on[:i], *on[i + 1 :])
            rate = self.life.rate(stage) * pace
            if stage[1] > 1:
                after = _sorted((*rest, (stage[0], stage[1] - 1)))
                yield Change(rate, (after, spares, under, waiting))
                continue
            counts = {(self.name, "corrective"): 1.0}
            lost = len(on) >= self.k > len(rest)
            down = counts | {(self.name, "failures"): 1.0} if lost else counts
            for chance, mending in self.mended(under, waiting):
                if spares:
                    taken = _sorted((*rest, spares[0]))
                    yield Change(
                        rate * chance * self.switching,
                        (taken, spares[1:], *mending),
                        counts,
                    )
                stuck = 1 - self.switching if spares else 1.0
                yield Change(
                    rate * chance * stuck, (rest, spares, *mending), down
                )
        for i, stage in enumerate(spares):
            rate = self.life.rate(stage) * self.dormancy
            if stage[1] > 1:
                older = (stage[0], stage[1] - 1)
                after = (*spares[:i], older, *spares[i + 1 :])
                yield Change(rate, (on, after, under, waiting))
                continue
            rest = (*spares[:i], *spares[i + 1 :])
            for chance, mending in self.mended(under, waiting):
                yield Change(
                    rate * chance,
                    (on, rest, *mending),
                    {(self.name, "corrective"): 1.0},
                )
        for i, stage in enumerate(under):
            rate = self.repair.rate(stage)
            rest = (*under[:i], *under[i + 1 :])
            if stage[1] > 1:
                after = _sorted((*rest, (stage[0], stage[1] - 1)))
                yield Change(rate, (on, spares, after, waiting))
                continue
            taken = [(1.0, (rest, waiting))]
            if waiting:
                taken = self.mended(rest, waiting - 1)
            for chance, mending in taken:
                for new, stage in self.life.begins():
                    if self.pace or len(on) < self.k:
                        ready = (_sorted((*on, stage)), spares)
                    else:
                        ready = (on, (*spares, stage))
                    yield Change(rate * chance * new, (*ready, *mending))

    def mended(self, under, waiting):
        """A unit more to repair: ``(chance, (under repair, waiting))``."""
        if self.crews is not None and len(under) >= self.crews:
            return [(1.0, (under, waiting + 1))]
        return [
            (chance, (_sorted((*under, stage)), waiting))
            for chance, stage in self.repair.begins()
        ]


def _sorted(stages) -> tuple:
    return tuple(sorted(stages))


@dataclass(frozen=True)
class Struck(Part):
    """Units that shared causes fail together, ``(rate, the units)``: a
    cause fails those that are working when it strikes. Each has its own
    life, repair and tests (``Unit``; its life is its own causes' alone).
    Whether an ordinary test will see a cause's failures is decided once
    for all of them.

    ``known`` says how long before 0 each unit was last known to be up,
    if not at 0 itself, and ``down`` which units are under repair at 0.

    A state is each unit's, in order."""

    units: Dict[Hashable, Unit]
    causes: Tuple[Tuple[float, Tuple[Hashable, ...]], ...]
    #: Each unit as RePyability is given it.
    given: Dict[Hashable, Unit]
    known: Dict[Hashable, float] = field(default_factory=dict)
    down: Tuple[Hashable, ...] = ()

    @property
    def names(self):
        return tuple(self.units)

    def specs(self, step):
        return {name: unit.spec(step) for name, unit in self.given.items()}

    def begins(self):
        if self.known:
            return self._since_known()
        found = []
        for each in itertools.product(
            *(
                unit.mending() if name in self.down else unit.new(unit.age)
                for name, unit in self.units.items()
            )
        ):
            chance = math.prod(c for c, _, _ in each)
            found.append((chance, tuple(state for _, state, _ in each)))
        return found

    def _since_known(self):
        """The states at 0 of units that may have failed since they were
        last known to be up: every unit up at the earliest of those times,
        the causes followed to 0, and each unit up again when it was next
        known to be."""
        names = list(self.units)
        new = tuple(self.units[name].new()[0][1] for name in names)

        def known(name):
            def rule(state):
                i = names.index(name)
                return [(1.0, (*state[:i], new[i], *state[i + 1 :]), {})]

            return rule

        chain = Chain(
            {new: 1.0},
            lambda state: [
                (change.size, change.after, {}) for change in self.moves(state)
            ],
            tasks={name: known(name) for name in names},
        )
        row, now = chain.start, max(self.known.values())
        for name in sorted(names, key=lambda n: -self.known.get(n, 0.0)):
            until = self.known.get(name, 0.0)
            if now > until:
                row = row @ exponential(chain.rates, now - until)
            row, now = row @ chain.tasks[name], until
        if now > 0:
            row = row @ exponential(chain.rates, now)
        found: Dict[Any, float] = {}
        for state, chance in zip(chain.states, row):
            for each in itertools.product(
                *(
                    (
                        self.units[name].mending()
                        if name in self.down
                        else [(1.0, s, {})]
                    )
                    for name, s in zip(names, state)
                )
            ):
                then = tuple(s for _, s, _ in each)
                share = chance * math.prod(c for c, _, _ in each)
                found[then] = found.get(then, 0.0) + share
        return [(chance, state) for state, chance in found.items() if chance]

    def up(self, state):
        return frozenset(
            name for name, s in zip(self.units, state) if s[0] == "up"
        )

    def planned(self, state):
        return frozenset(
            name for name, s in zip(self.units, state) if is_planned(s)
        )

    def moves(self, state):
        for i, (name, unit) in enumerate(self.units.items()):
            for rate, after, more in unit.moves(state[i]):
                then = (*state[:i], after, *state[i + 1 :])
                counts = {(name, count): n for count, n in more.items()}
                again = "failures" in more and after[0] == "up"
                yield Change(
                    rate, then, counts, frozenset([name] if again else [])
                )
        up = self.up(state)
        for rate, struck in self.causes:
            fail = [name for name in struck if name in up]
            if fail:
                for change in self.together(state, fail):
                    yield change._replace(size=rate * change.size)

    def together(self, state, fail) -> List[Change]:
        """What follows when ``fail`` are failed at once."""
        shares = {u.tested[3] for u in self.units.values() if u.tested}
        edges = [0.0, *sorted(shares - {1.0}), 1.0]
        found = []
        for low, high in zip(edges, edges[1:]):
            each = []
            counts: dict = {}
            for (name, unit), s in zip(self.units.items(), state):
                if name not in fail:
                    each.append([(1.0, s)])
                    continue
                counts |= failing([name], corrective=not unit.tested)
                if unit.tested:
                    each.append([(1.0, ("hidden", high <= unit.tested[3]))])
                else:
                    each.append([(c, s) for c, s, _ in unit.mending()])
            for outcome in itertools.product(*each):
                after = tuple(s for _, s in outcome)
                again = [
                    name
                    for name, s in zip(self.units, after)
                    if name in fail and s[0] == "up"
                ]
                chance = math.prod(c for c, _ in outcome)
                found.append(
                    Change(
                        (high - low) * chance, after, counts, frozenset(again)
                    )
                )
        return found

    def due(self, t):
        rules = [unit.due(t) for unit in self.units.values()]
        if not any(rules):
            return None

        def rule(state):
            each = [
                rule_of(s) if rule_of else [(1.0, s, {})]
                for rule_of, s in zip(rules, state)
            ]
            found = []
            for outcome in itertools.product(*each):
                counts = {
                    (name, count): n
                    for name, (_, _, more) in zip(self.units, outcome)
                    for count, n in more.items()
                }
                found.append(
                    Change(
                        math.prod(c for c, _, _ in outcome),
                        tuple(s for _, s, _ in outcome),
                        counts,
                    )
                )
            return found

        return rule

    def period(self):
        return System(self.units, []).period

    def times(self, until):
        return set().union(
            *(times_due(unit, until) for unit in self.units.values())
        )


@dataclass(frozen=True)
class Timed(Unit):
    """A unit whose failures tests find, its tests and its repairs of fixed
    lengths in whole steps (``tested``'s time and ``mend``, 0 for none), the
    two together shorter than the time between tests. Its states are a
    ``Unit``'s, a test or a repair ending at a time on the clock."""

    mend: int = 0

    def spec(self, step):
        spec = Unit(self.life, tested=self._tested(None)).spec(step)
        length = self.tested[2]
        if length:
            spec["inspection"]["duration"] = fixed(length * step)
        if self.mend:
            spec["repairability"] = fixed(self.mend * step)
        return spec

    def _tested(self, time):
        return (*self.tested[:2], time, *self.tested[3:])

    def moves(self, state):
        return super().moves(state) if state[0] == "up" else []

    def stops(self) -> set:
        """How long after a test begins something may happen."""
        return {0, self.tested[2], self.tested[2] + self.mend}

    def due(self, t):
        every, first, length, _, full = self.tested
        nth, ago = divmod(t - first % every, every)
        if ago not in self.stops():
            return None

        def rule(state):
            doing = state[0]
            if ago == 0 and doing in ("up", "hidden"):
                found = doing == "hidden" and (state[1] or nth % full == 0)
                counts = {"inspections": 1.0, "corrective": float(found)}
                then = "failed" if found else state
                if length:
                    return [(1.0, ("test", None, then), counts)]
                return following(self._tested_as(then), counts)
            if ago == length and doing == "test":
                return self._tested_as(state[2])
            if ago == length + self.mend and doing == "repair":
                return self.new()
            return [(1.0, state, {})]

        return rule

    def _tested_as(self, then):
        """What follows a test."""
        if then != "failed":
            return [(1.0, then, {})]
        return [(1.0, ("repair", None), {})] if self.mend else self.new()


def fixed(length: float):
    """The surpyval model of a time of one length."""
    return surv.ExactEventTime.from_params([length])


@dataclass(frozen=True)
class Markov(Part):
    """A node given as its states and the rates between them."""

    name: Hashable
    rates: Dict[Tuple[Hashable, Hashable], float]
    works: FrozenSet[Hashable]
    start: Dict[Hashable, float]
    capacity: Optional[Dict[Hashable, float]] = None

    @property
    def names(self):
        return (self.name,)

    def specs(self, step):
        states = list(dict.fromkeys(itertools.chain(*self.rates)))
        given = {"up": sorted(self.works)}
        if self.capacity is not None:
            given = {"capacity": self.capacity}
        return {
            self.name: MarkovComponent(
                states, self.rates, start=self.start, **given
            )
        }

    def begins(self):
        return [(chance, state) for state, chance in self.start.items()]

    def up(self, state):
        return frozenset([self.name] if state in self.works else [])

    def moves(self, state):
        for (before, after), rate in self.rates.items():
            if before == state:
                fails = before in self.works and after not in self.works
                yield Change(
                    rate, after, failing([self.name] if fails else [])
                )


@dataclass(frozen=True)
class Degrading(Part):
    """A unit whose life is one stage after another, each with a capacity
    and a time of its own; failed once the last ends, and then repaired."""

    name: Hashable
    stages: Tuple[Tuple[float, Stages], ...]
    repair: Stages

    @property
    def names(self):
        return (self.name,)

    def specs(self, step):
        return {
            self.name: {
                "reliability": DegradingNode(
                    [(level, time.model()) for level, time in self.stages]
                ),
                "repairability": self.repair.model(),
            }
        }

    def _entered(self, j):
        if j == len(self.stages):
            times, doing = self.repair, ("repair",)
        else:
            times, doing = self.stages[j][1], ("up", j)
        return [(c, (*doing, stage)) for c, stage in times.begins()]

    def begins(self):
        return self._entered(0)

    def up(self, state):
        return frozenset([self.name] if state[0] == "up" else [])

    def moves(self, state):
        *doing, (route, left) = state
        j = doing[1] if doing[0] == "up" else len(self.stages)
        times = self.repair if j == len(self.stages) else self.stages[j][1]
        rate = times.rate((route, left))
        if left > 1:
            yield Change(rate, (*doing, (route, left - 1)))
            return
        fails = j == len(self.stages) - 1
        counts = failing([self.name] if fails else [])
        after = self._entered(0 if j == len(self.stages) else j + 1)
        for chance, then in after:
            yield Change(rate * chance, then, counts)


class Diagram:
    """Parts in a diagram of ``edges`` from ``"s"`` to ``"t"``, with
    ``votes`` (junctions that need so many of the branches into them).
    ``step`` is the length of the clock's step, ``options`` are given to
    RePyability's diagram, and ``state`` to its methods. ``steady`` starts
    the chain in its long run.

    It has what ``repairable.compared`` asks of a system."""

    def __init__(
        self,
        parts,
        edges,
        votes={},
        step: float = 1.0,
        options: dict = {},
        state: Any = None,
        steady: bool = False,
    ):
        self.parts: List[Part] = list(parts)
        self.edges, self.votes, self.step = edges, votes, step
        self.options, self.state, self.steady = options, state, steady
        self.units = [name for part in self.parts for name in part.names]
        self._places = System(
            {name: None for name in self.units},  # type: ignore[misc]
            edges,
            votes,
        )
        self._known: Dict[frozenset, bool] = {}

    def rbd(self, **options) -> RepairableRBD:
        nodes: dict = {}
        for part in self.parts:
            nodes |= part.specs(self.step)
        nodes |= {vote: PerfectReliability for vote in self.votes}
        return RepairableRBD(
            self.edges, nodes, k=dict(self.votes), **self.options, **options
        )

    def works(self, up) -> bool:
        """Whether the system works with the nodes ``up`` working."""
        up = frozenset(up)
        if up not in self._known:
            self._known[up] = self._places.works(up)
        return self._known[up]

    def up(self, state) -> FrozenSet[Hashable]:
        return frozenset().union(
            *(part.up(s) for part, s in zip(self.parts, state))
        )

    def planned(self, state) -> FrozenSet[Hashable]:
        return frozenset().union(
            *(part.planned(s) for part, s in zip(self.parts, state))
        )

    def working(self, state) -> bool:
        return self.works(self.up(state))

    def _counted(self, before, after, counts, meanwhile, cause):
        """``counts`` with the system's own. At one instant failures come
        first, then what planned work takes down, then all that comes
        back."""
        up = self.up(before)
        least = (up & self.up(after)) - meanwhile
        if self.works(up) and not self.works(least):
            return {**counts, cause: 1.0}
        return counts

    def chain(self, stop: bool = False) -> Chain:
        """The rules, for a chain whose states list each part's. With
        ``stop`` it is followed to the first failure alone, and is
        ``"failed"`` from then on."""

        def after(before, then, counts, meanwhile, cause):
            counts = self._counted(before, then, counts, meanwhile, cause)
            if stop and "failures" in counts:
                then = "failed"
            return then, counts

        def moves(state):
            if state == "failed":
                return
            for i, part in enumerate(self.parts):
                for change in part.moves(state[i]):
                    then = (*state[:i], change.after, *state[i + 1 :])
                    yield change.size, *after(
                        state,
                        then,
                        change.counts,
                        change.meanwhile,
                        "failures",
                    )

        def gains(state):
            if state == "failed":
                return {}
            up = self.up(state)
            counts: dict = {
                (name, "downtime"): 1.0
                for name in self.units
                if name not in up
            }
            if not self.works(up):
                counts["downtime"] = 1.0
                if self.works(up | self.planned(state)):
                    counts["planned downtime"] = 1.0
            return counts

        def task(due):
            def rule(state):
                if state == "failed":
                    return [(1.0, state, {})]
                each = [
                    rule_of(s) if rule_of else [Change(1.0, s)]
                    for rule_of, s in zip(due, state)
                ]
                found = []
                for outcome in itertools.product(*each):
                    counts: dict = {}
                    for change in outcome:
                        counts |= change.counts
                    then = tuple(change.after for change in outcome)
                    gone = frozenset().union(*(c.meanwhile for c in outcome))
                    found.append(
                        (
                            math.prod(change.size for change in outcome),
                            *after(
                                state, then, counts, gone, "planned outages"
                            ),
                        )
                    )
                return found

            return rule

        tasks = {
            t: task([part.due(t) for part in self.parts])
            for t in self._times(self.period)
        }
        start: dict = {}
        for outcome in itertools.product(*(p.begins() for p in self.parts)):
            state: Any = tuple(s for _, s in outcome)
            if stop and not self.working(state):
                state = "failed"
            chance = math.prod(c for c, _ in outcome)
            start[state] = start.get(state, 0.0) + chance
        chain = Chain(start, moves, gains, tasks)
        if self.steady:
            ever = chain.long_run(self.step)
            start = {state: ever[state] for state in chain.states}
            chain = Chain(start, moves, gains, tasks)
        return chain

    @property
    def period(self) -> Optional[int]:
        every = [p for p in (part.period() for part in self.parts) if p]
        return math.lcm(*every) if every else None

    def _times(self, until) -> List[int]:
        found: set = set()
        if until is not None:
            for part in self.parts:
                found |= part.times(until)
        return sorted(found)

    def schedule(self, until: int):
        """``(time, task)`` up to ``until``, for ``Chain.follow``."""
        period = self.period
        if period is None:
            return []
        return [(t, (t - 1) % period + 1) for t in self._times(until)]
