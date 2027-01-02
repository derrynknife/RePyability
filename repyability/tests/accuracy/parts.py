"""Repairable diagrams whose units depend on each other, described once and
worked out twice: ``Diagram.rbd()`` builds RePyability's, and
``Diagram.chain()`` writes the same rules for a ``Chain``, from the guide's
words.

A diagram is made of *parts* that are independent of each other. A part is
one unit (``Alone``) or several that depend on each other: units sharing
repair crews, or failed together by a common cause (``Crewed``, ``Struck``),
the units of one node (``Group``), a node of states (``Markov``,
``Degrading``), or a diagram as one node (``Inside``). A part says what it
may do next as ``Change``s, and which of its nodes work.
"""

import copy
import functools
import itertools
import math
from collections import Counter
from dataclasses import dataclass, field, replace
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
    Union,
)

import numpy as np
import surpyval as surv

from repyability import (
    DegradingNode,
    MarkovComponent,
    PerfectReliability,
    RepairableRBD,
)
from repyability.tests.accuracy.chain import Chain, exponential
from repyability.tests.accuracy.systems import (
    OFF,
    Stages,
    System,
    Unit,
    following,
    is_planned,
)


class Change(NamedTuple):
    """One thing that may happen: its rate (or at a set time its
    probability), the state after it, what it counts (``{(node, count):
    1.0}``), the nodes that go down for an instant on the way, and whose
    change it is: a node's, or a shared cause's, named by all the nodes its
    group has."""

    size: float
    after: Any
    counts: dict = {}
    meanwhile: FrozenSet[Hashable] = frozenset()
    by: Any = None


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

    def begins(self) -> List[Tuple[float, Any, dict]]:
        """``(chance, state, counts)`` at 0: a unit may be dead on
        arrival."""
        raise NotImplementedError

    def moves(self, state) -> List[Change]:
        raise NotImplementedError

    def up(self, state) -> FrozenSet[Hashable]:
        """The nodes that work."""
        raise NotImplementedError

    def carries(self, state) -> Dict[Hashable, float]:
        """What a node that sets its own capacity can carry."""
        return {}

    def without(self, names) -> "Part":
        """The part with some of its nodes out of it."""
        raise NotImplementedError

    @property
    def together(self) -> Tuple[Hashable, ...]:
        """The nodes that shared causes may fail."""
        return ()

    def apart(self) -> "Part":
        """The part with no shared causes, each node's own as they are."""
        return self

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


class Shared(Part):
    """A part whose nodes shared causes may fail together."""

    #: ``(rate, the nodes it fails)`` of each cause.
    causes: Tuple[Tuple[float, Tuple[Hashable, ...]], ...]

    @property
    def together(self):
        shared = [struck for _, struck in self.causes if len(struck) > 1]
        return tuple(
            name for name in self.names if any(name in each for each in shared)
        )

    def apart(self):
        own = tuple(cause for cause in self.causes if len(cause[1]) == 1)
        return replace(self, causes=own)  # type: ignore[type-var]


@dataclass(frozen=True)
class Alone(Part):
    """A unit that depends on nothing else, up at 0 or, if it has
    ``failed``, at the start of its repair. (One that is mended in no time
    is never dead on arrival.)"""

    name: Hashable
    unit: Unit
    failed: bool = False

    @property
    def names(self):
        return (self.name,)

    def specs(self, step):
        return {self.name: self.unit.spec(step)}

    def begins(self):
        unit = self.unit
        each = unit.mending() if self.failed else unit.new(unit.age)
        return [(c, state, self._named(more)) for c, state, more in each]

    def _named(self, counts):
        return {(self.name, count): n for count, n in counts.items()}

    def _changes(self, listed):
        for size, after, more in listed:
            again = "failures" in more and after[0] == "up"
            gone = frozenset([self.name] if again else [])
            yield Change(size, after, self._named(more), gone)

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


#: What is counted as a call-out crew comes.
CALLED_OUT = "the call-out crew comes"


@dataclass(frozen=True)
class Crewed(Shared):
    """Units repaired by ``crews`` repair crews (None: enough).

    ``causes`` are what fails them at a constant rate, ``(rate, the units
    it fails)``: a unit's own, and those shared by several, which fail those
    that are up. A unit of any other life has it among ``lives``, and is new
    each time it is put in: one dead on arrival fails then. Its repair is a
    rate or ``Stages`` (None: in no time, and none is dead on arrival).

    A failed unit takes a free crew or waits for one, and a crew that is
    free takes the waiting unit of the highest ``priority``, then the first
    to fail. With ``call`` a call-out crew comes when that many wait, and
    leaves when a crew finds nothing to take.

    A state is ``(each, waiting)``: what each unit does, with its stage, and
    the waiting in the order they failed."""

    units: Tuple[Hashable, ...]
    causes: Tuple[Tuple[float, Tuple[Hashable, ...]], ...]
    repairs: Dict[Hashable, Union[float, Stages, None]]
    crews: Optional[int] = None
    priority: Dict[Hashable, float] = field(default_factory=dict)
    call: Optional[int] = None
    down: Tuple[Hashable, ...] = ()
    #: Each unit's rate of failing as RePyability is given it.
    rates: Dict[Hashable, float] = field(default_factory=dict)
    lives: Dict[Hashable, Stages] = field(default_factory=dict)

    @property
    def names(self):
        return self.units

    def specs(self, step):
        found = {}
        for name in self.names:
            repair = self.repairs[name]
            found[name] = {
                "reliability": (
                    self.lives[name].model()
                    if name in self.lives
                    else surv.Exponential.from_params([self.rates[name]])
                ),
                "repairability": (
                    "instant"
                    if repair is None
                    else self._time(name, "repair").model()
                ),
            }
            if name in self.priority:
                found[name]["priority"] = self.priority[name]
        return found

    def _time(self, name, doing) -> Stages:
        """How long a unit does what it does, but for the causes."""
        times: dict = {"up": self.lives, "repair": self.repairs}[doing]
        time = times.get(name, 0.0)
        return time if isinstance(time, Stages) else Stages(((1.0, 1, time),))

    def begins(self):
        """Those that are not down are put in one after another."""
        nobody = (("out", None),) * len(self.units), ()
        found = [(1.0, nobody, Counter())]
        for name in sorted(self.units, key=lambda name: name not in self.down):
            first = self._falls_due if name in self.down else self._put_in
            found = _then(found, functools.partial(first, name))
        return found

    def up(self, state):
        return frozenset(
            name for name, s in zip(self.units, state[0]) if s[0] == "up"
        )

    def moves(self, state):
        up = self.up(state)
        for rate, struck in self.causes:
            fail = [
                name for name in self.names if name in struck and name in up
            ]
            if fail:
                by = struck[0] if len(struck) == 1 else self.together
                yield from self._failed(rate, state, fail, by)
        for name, (doing, stage) in zip(self.units, state[0]):
            if doing == "waits":
                continue
            rate = self._time(name, doing).rate(stage)
            if not rate:
                continue  # it is its causes' alone, or never ends
            if stage[1] > 1:
                older = (stage[0], stage[1] - 1)
                yield Change(rate, self._with(state, name, doing, older))
            elif doing == "up":
                yield from self._failed(rate, state, [name], name)
            else:
                # The crew takes the next, and then the unit is put in.
                left = self._freed(self._with(state, name, "out"))
                back = functools.partial(self._put_in, name)
                for chance, after, counts in _then(left, back):
                    yield Change(rate * chance, after, counts, by=name)

    def without(self, names):
        left = tuple(name for name in self.names if name not in names)
        causes = [
            (rate, tuple(name for name in struck if name in left))
            for rate, struck in self.causes
        ]
        return replace(
            self,
            units=left,
            causes=tuple(cause for cause in causes if cause[1]),
            down=tuple(name for name in self.down if name in left),
        )

    def called_out(self, state) -> bool:
        """Whether the call-out crew is there: one more than the crews is at
        work."""
        busy = sum(doing == "repair" for doing, _ in state[0])
        return self.call is not None and busy > (self.crews or 0)

    def _with(self, state, name, doing, stage=None):
        """The state with a unit ``doing`` something else."""
        each, waiting = state
        i = self.units.index(name)
        return (*each[:i], (doing, stage), *each[i + 1 :]), waiting

    def _failed(self, rate, state, fail, by):
        """What follows as the units ``fail`` do at once."""
        found = [(1.0, state, Counter(failing(fail)))]
        for name in fail:
            found = _then(found, functools.partial(self._falls_due, name))
        for chance, after, counts in found:
            yield Change(rate * chance, after, counts, frozenset(fail), by)

    # What follows at once: ``(chance, state, counts)``.

    def _put_in(self, name, state):
        """A unit is put in as new."""
        life = self._time(name, "up")
        lives = 1 - life.at_once
        found = [
            (lives * chance, self._with(state, name, "up", stage), Counter())
            for chance, stage in life.begins()
        ]
        if life.at_once:
            dead = [(life.at_once, state, Counter(failing([name])))]
            found += _then(dead, functools.partial(self._falls_due, name))
        return found

    def _falls_due(self, name, state):
        """The repair of a unit falls due."""
        busy = sum(doing == "repair" for doing, _ in state[0])
        if self.crews is None or busy < self.crews:
            return self._begun(name, state)
        each, waiting = self._with(state, name, "waits")
        state = each, (*waiting, name)
        if self.call == len(waiting) + 1 and busy == self.crews:
            come = Counter([CALLED_OUT])
            return [(p, then, n + come) for p, then, n in self._freed(state)]
        return [(1.0, state, Counter())]

    def _begun(self, name, state):
        """A crew starts on a unit."""
        if self.repairs[name] is None:
            return self._put_in(name, state)
        return [
            (chance, self._with(state, name, "repair", stage), Counter())
            for chance, stage in self._time(name, "repair").begins()
        ]

    def _freed(self, state):
        """A crew is free: it takes the next to wait, and the next again
        if that takes no time."""
        each, waiting = state
        if not waiting:
            return [(1.0, state, Counter())]
        name = max(waiting, key=lambda each: self.priority.get(each, 0))
        rest = tuple(other for other in waiting if other != name)
        found = self._begun(name, (each, rest))
        return (
            _then(found, self._freed) if self.repairs[name] is None else found
        )


@dataclass(frozen=True)
class Group(Part):
    """Several alike units in one node, up while at least ``k`` operate.

    By default a standby group: ``k`` operate and the rest are spares,
    which age at ``dormancy`` of an operating unit's rate. When an
    operating unit fails, the spare that has waited longest is switched
    in, if the switch works (with the chance ``switching``). A repaired
    unit fills an empty position, or joins the spares. One that is dead on
    arrival (``life.at_once``) fails as it starts to operate or, if spares
    age, to wait.

    With ``pace``, every unit that is up operates, each ageing at
    ``pace(how many operate)``.

    A state is ``(operating, spares, under repair, waiting)``: the stages
    of the lives and repairs, the spares in the order they wait (None for
    a cold one, whose life is yet to begin), and how many wait for one of
    the ``crews`` (None: enough)."""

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
        spares = 0 if self.pace else self.units - self.k
        found = [(1.0, ((), (), (), 0), 0)]
        for put_in in [self._waits] * spares + [self._operates] * (
            self.units - spares
        ):
            found = _then(found, put_in)
        return [
            (change.size, change.after, change.counts)
            for change in self._changes(1.0, self.k, found)
        ]

    def up(self, state):
        return frozenset([self.name] if len(state[0]) >= self.k else [])

    def moves(self, state):
        on, spares, under, waiting = state
        pace = self.pace(len(on)) if self.pace and on else 1.0
        for i, stage in enumerate(on):
            rate, rest = self.life.rate(stage) * pace, (*on[:i], *on[i + 1 :])
            if stage[1] > 1:
                older = _sorted((*rest, (stage[0], stage[1] - 1)))
                yield Change(rate, (older, spares, under, waiting))
                continue
            after = self._lost((rest, spares, under, waiting))
            yield from self._changes(rate, len(on), after)
        for i, stage in enumerate(spares):
            if stage is None:
                continue
            rate = self.life.rate(stage) * self.dormancy
            if stage[1] > 1:
                older = (stage[0], stage[1] - 1)
                after = (*spares[:i], older, *spares[i + 1 :])
                yield Change(rate, (on, after, under, waiting))
                continue
            rest = (*spares[:i], *spares[i + 1 :])
            after = self._failed((on, rest, under, waiting))
            yield from self._changes(rate, len(on), after)
        for i, stage in enumerate(under):
            rate, rest = self.repair.rate(stage), (*under[:i], *under[i + 1 :])
            if stage[1] > 1:
                sooner = _sorted((*rest, (stage[0], stage[1] - 1)))
                yield Change(rate, (on, spares, sooner, waiting))
                continue
            freed = [(1.0, (on, spares, rest, waiting), 0)]
            if waiting:
                # The crew takes the next.
                before = self._failed((on, spares, rest, waiting - 1))
                freed = [(chance, after, 0) for chance, after, _ in before]
            operates = self.pace or len(on) < self.k
            after = _then(freed, self._operates if operates else self._waits)
            yield from self._changes(rate, len(on) + bool(operates), after)

    def _changes(self, rate, most, outcomes):
        """The ``outcomes``, ``(chance, state, how many units have
        failed)``, as changes: ``most`` units operated on the way."""
        for chance, state, failed in outcomes:
            counts = {(self.name, "corrective"): float(failed)}
            if failed and most >= self.k > len(state[0]):
                counts[self.name, "failures"] = 1.0
            yield Change(rate * chance, state, counts if failed else {})

    def _new(self):
        """``(chance, stage)`` of a new unit, None for one dead on
        arrival."""
        dead = self.life.at_once
        found = [((1 - dead) * c, stage) for c, stage in self.life.begins()]
        return found + [(dead, None)] * bool(dead)

    def _operates(self, state, stage=None):
        """What follows as a unit starts to operate, at a ``stage`` of its
        life or as new: outcomes, as ``_changes`` takes them."""
        on, *rest = state
        if stage is not None:
            return [(1.0, (_sorted((*on, stage)), *rest), 0)]
        found = []
        for chance, stage in self._new():
            dead = stage is None
            after = self._lost(state) if dead else self._operates(state, stage)
            found += [(chance * c, s, failed) for c, s, failed in after]
        return found

    def _waits(self, state):
        """What follows as a unit joins the spares as new."""
        on, spares, *rest = state
        if not self.dormancy:
            return [(1.0, (on, (*spares, None), *rest), 0)]
        found = []
        for chance, stage in self._new():
            after = [(1.0, (on, (*spares, stage), *rest), 0)]
            if stage is None:
                after = self._failed(state)
            found += [(chance * c, s, failed) for c, s, failed in after]
        return found

    def _lost(self, state):
        """What follows as an operating unit, no longer in ``state``,
        fails: the first of the spares is switched in, if the switch
        works."""
        found = []
        for chance, after, failed in self._failed(state):
            on, spares, *rest = after
            works = self.switching if spares else 0.0
            found.append((chance * (1 - works), after, failed))
            if spares:
                for c, s, more in self._operates(
                    (on, spares[1:], *rest), spares[0]
                ):
                    found.append((chance * works * c, s, failed + more))
        return found

    def _failed(self, state):
        """What follows as a unit, no longer in ``state``, fails: it takes
        a free crew, or waits for one."""
        on, spares, under, waiting = state
        if self.crews is not None and len(under) >= self.crews:
            return [(1.0, (on, spares, under, waiting + 1), 1)]
        return [
            (chance, (on, spares, _sorted((*under, stage)), waiting), 1)
            for chance, stage in self.repair.begins()
        ]


def _then(outcomes, follows):
    """Each of ``outcomes``, ``(chance, state, how many units have
    failed)``, followed by what ``follows(state)`` gives."""
    return [
        (chance * c, after, failed + more)
        for chance, state, failed in outcomes
        for c, after, more in follows(state)
    ]


def _all_put_in(units) -> list:
    """What units do that are put in at once, ``(chance, the state of each,
    counts)``, from what each does alone, ``{name: [(chance, state,
    counts)]}``."""
    return [
        (
            math.prod(chance for chance, _, _ in each),
            tuple(state for _, state, _ in each),
            {
                (name, count): n
                for name, (_, _, counts) in zip(units, each)
                for count, n in counts.items()
            },
        )
        for each in itertools.product(*units.values())
    ]


def _sorted(stages) -> tuple:
    """``stages`` in one order (a life that never ends has no route)."""
    return tuple(sorted(stages, key=lambda each: (each[0] is None, each)))


@dataclass(frozen=True)
class Struck(Shared):
    """Units that shared causes fail together, ``(rate, the units)``: a
    cause fails those that are working when it strikes. Each has its own
    life, repair and tests (``Unit``; its life is its own causes' alone).
    Whether an ordinary test will see a cause's failures is decided once
    for all of them.

    ``known`` says how long before 0 each unit was last known to be up,
    if not at 0 itself, and ``down`` which units are under repair at 0;
    with ``known``, ``served`` how long before 0 each was put into service
    (if not when it was last known to be up), and ``found`` when each of
    those down was found to have failed.

    A state is each unit's, in order."""

    units: Dict[Hashable, Unit]
    causes: Tuple[Tuple[float, Tuple[Hashable, ...]], ...]
    #: Each unit as RePyability is given it.
    given: Dict[Hashable, Unit]
    known: Dict[Hashable, float] = field(default_factory=dict)
    down: Tuple[Hashable, ...] = ()
    served: Dict[Hashable, float] = field(default_factory=dict)
    found: Dict[Hashable, float] = field(default_factory=dict)

    @property
    def names(self):
        return tuple(self.units)

    def specs(self, step):
        return {name: unit.spec(step) for name, unit in self.given.items()}

    def begins(self):
        if self.known:
            return self._since_known()
        return _all_put_in(
            {
                name: (
                    unit.mending() if name in self.down else unit.new(unit.age)
                )
                for name, unit in self.units.items()
            }
        )

    def _since_known(self):
        """The states at 0 of units that may have failed since they were
        last known to be up: every unit up at the earliest of those times,
        the causes followed to 0, each unit new when it was put into service,
        and of all that may have been, what was found kept: the unit up when
        it was last known to be, and failed when it was found so."""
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
        up = {
            name: np.array([name in self.up(state) for state in chain.states])
            for name in names
        }
        first = now = max(self.known.values())
        seen = []
        for name in names:
            last = self.known.get(name, 0.0)
            seen.append((min(self.served.get(name, last), first), 0, name))
            seen.append((last, 1, name))
            if name in self.found:
                seen.append((self.found[name], 2, name))
        row = chain.start
        for until, what, name in sorted(seen, key=lambda s: (-s[0], s[1])):
            if now > until:
                row = row @ exponential(chain.rates, now - until)
            now = until
            if what == 0:
                row = row @ chain.tasks[name]
            else:
                row = row * (up[name] if what == 1 else ~up[name])
        if now > 0:
            row = row @ exponential(chain.rates, now)
        row = row / math.fsum(row)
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
        return [(c, state, {}) for state, c in found.items() if c]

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
                gone = frozenset([name] if again else [])
                yield Change(rate, then, counts, gone, name)
        up = self.up(state)
        for rate, struck in self.causes:
            fail = [name for name in struck if name in up]
            if fail:
                by = struck[0] if len(struck) == 1 else self.together
                for change in self.struck(state, fail):
                    yield change._replace(size=rate * change.size, by=by)

    def struck(self, state, fail) -> List[Change]:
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
                # (A test takes a unit off line however short it is.)
                gone = frozenset(name for name, n in counts if n == OFF)
                found.append(
                    Change(
                        math.prod(c for c, _, _ in outcome),
                        tuple(s for _, s, _ in outcome),
                        counts,
                        gone,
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
        return [(chance, state, {}) for state, chance in self.start.items()]

    def up(self, state):
        return frozenset([self.name] if state in self.works else [])

    def carries(self, state):
        if self.capacity is None or state not in self.works:
            return {}
        return {self.name: self.capacity[state]}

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
    and a time of its own (one of no length is passed at once); failed once
    the last ends, and then repaired."""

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
        """What follows as its stage ``j`` is entered, the last its repair:
        ``(chance, state, counts)``."""
        if j == len(self.stages):
            fails = failing([self.name])
            return [(c, ("repair", s), fails) for c, s in self.repair.begins()]
        time = self.stages[j][1]
        found = [
            ((1 - time.at_once) * c, ("up", j, stage), {})
            for c, stage in time.begins()
        ]
        if time.at_once:
            after = self._entered(j + 1)
            found += [(time.at_once * c, s, counts) for c, s, counts in after]
        return found

    def begins(self):
        return self._entered(0)

    def up(self, state):
        return frozenset([self.name] if state[0] == "up" else [])

    def carries(self, state):
        return (
            {self.name: self.stages[state[1]][0]} if state[0] == "up" else {}
        )

    def moves(self, state):
        *doing, (route, left) = state
        j = doing[1] if doing[0] == "up" else len(self.stages)
        times = self.repair if j == len(self.stages) else self.stages[j][1]
        rate = times.rate((route, left))
        if left > 1:
            yield Change(rate, (*doing, (route, left - 1)))
            return
        after = self._entered(0 if j == len(self.stages) else j + 1)
        for chance, then, counts in after:
            yield Change(rate * chance, then, counts)


@dataclass(frozen=True, eq=False)
class Inside(Part):
    """A diagram of its own as one node, which works while the diagram does.
    Its units share repair crews and causes with each other alone, and what
    the node counts are the diagram's failures. A state is the diagram's."""

    name: Hashable
    diagram: "Diagram"

    @property
    def names(self):
        return (self.name,)

    def specs(self, step):
        return {self.name: self.diagram.rbd()}

    def begins(self):
        return [
            (c, s, failing([self.name] if counts.get("failures") else []))
            for c, s, counts in self.diagram.begins()
        ]

    def up(self, state):
        return frozenset([self.name] if self.diagram.working(state) else [])

    def moves(self, state):
        inside = self.diagram
        for _, change, then in inside.changes(state):
            fails = "failures" in inside._counted(
                state, then, change.counts, change.meanwhile, "failures"
            )
            again = fails and inside.working(then)
            yield Change(
                change.size,
                then,
                failing([self.name] if fails else []),
                frozenset([self.name] if again else []),
            )


def lasts(time: Stages, t: float) -> float:
    """The probability that ``time`` is longer than ``t``."""
    return math.fsum(
        share
        * math.exp(-rate * t)
        * math.fsum((rate * t) ** j / math.factorial(j) for j in range(k))
        for share, k, rate in time.routes
    )


@dataclass(frozen=True)
class Judged(Part):
    """A unit replaced on condition: inspected every so many steps
    (``unit.replaced``'s, with the time a replacement takes) while it is
    up, and replaced if it is then likelier to fail before the next
    inspection than a unit ``old`` steps old, which is a unit that is
    older, as its failure rate rises with its age.

    A unit put into service ``x`` steps before an inspection is ``x + n *
    every`` steps old at the ``n``-th after it, so that how many more it
    is kept through follows from whether it was put in before or after the
    last ``old % every`` steps of an interval. A state is ``(the unit's,
    the inspection that will replace it, whether an interval is in those
    last steps)``. The last inspection was ``since`` steps before 0."""

    name: Hashable
    unit: Unit
    old: int
    since: int = 0

    @property
    def names(self):
        return (self.name,)

    @property
    def every(self) -> int:
        assert self.unit.replaced is not None
        return self.unit.replaced[0]

    def specs(self, step):
        spec = self.unit.spec(step)
        life, old, every = self.unit.life, self.old * step, self.every * step
        kept = lasts(life, old + every) / lasts(life, old)
        spec["preventive"] |= {"policy": "condition", "threshold": 1 - kept}
        return {self.name: spec}

    def _replaced_at(self, late: bool) -> int:
        """Which inspection from now replaces a unit put in now."""
        return self.old // self.every + 1 + late

    def begins(self):
        age, nth = round(self.unit.age), 1
        while age + nth * self.every - self.since <= self.old:
            nth += 1
        late = self.since >= self.every - self.old % self.every
        return [
            (c, (state, nth if state[0] == "up" else 0, late), self._own(more))
            for c, state, more in self.unit.new(self.unit.age)
        ]

    def _own(self, counts):
        return {(self.name, count): n for count, n in counts.items()}

    def moves(self, state):
        doing, nth, late = state
        for rate, after, more in self.unit.moves(doing):
            again = "failures" in more and after[0] == "up"
            if after[0] != "up":
                then = 0
            elif doing[0] == "up" and not again:
                then = nth
            else:
                then = self._replaced_at(late)
            yield Change(
                rate,
                (after, then, late),
                {(self.name, count): n for count, n in more.items()},
                frozenset([self.name] if again else []),
            )

    def up(self, state):
        return frozenset([self.name] if state[0][0] == "up" else [])

    def planned(self, state):
        return frozenset([self.name] if is_planned(state[0]) else [])

    def due(self, t):
        ago = (t + self.since) % self.every
        if ago == 0:
            return self.inspected
        if ago == self.every - self.old % self.every:
            return lambda state: [Change(1.0, (*state[:2], True))]
        return None

    def inspected(self, state):
        """What an inspection does: nothing to one that is down."""
        doing, nth, _ = state
        if doing[0] != "up":
            return [Change(1.0, (doing, 0, False))]
        counts = {(self.name, "inspections"): 1.0}
        if nth > 1:
            return [Change(1.0, (doing, nth - 1, False), counts)]
        counts[self.name, "preventive"] = 1.0
        new = self._replaced_at(False)
        return [
            Change(
                c,
                (s, new if s[0] == "up" else 0, False),
                self._own(more) | counts,
            )
            for c, s, more in self.unit.replacement(
                doing, self.unit.replaced[1]
            )
        ]

    def period(self):
        return self.every

    def times(self, until):
        late = self.every - self.old % self.every
        return {
            t
            for ago in (0, late)
            for t in range(
                (ago - self.since) % self.every, until + 1, self.every
            )
            if t > 0
        }


@dataclass(frozen=True)
class Together(Part):
    """Units maintained together: each failure of one of the ``members``
    is a stop, at which every other that works is replaced, in the time of
    its planned replacement (``unit.replaced``'s). With ``works`` (whether
    the system works with these units up) so is every outage of the
    system. A stop is an instant: units put in then that are dead on arrival
    fail at it, and those that work are replaced. (A unit replaced in no
    time is never dead on arrival.)

    A state is each unit's, in order."""

    units: Dict[Hashable, Unit]
    members: Tuple[Hashable, ...]
    works: Optional[Callable[[FrozenSet[Hashable]], bool]] = None
    #: What each unit's repairs and replacements cost.
    prices: Dict[Tuple[Hashable, str], float] = field(default_factory=dict)
    #: The age at which a unit is replaced on its own: too old to matter.
    interval: float = math.inf

    @property
    def names(self):
        return tuple(self.units)

    def specs(self, step):
        specs = {}
        for name, unit in self.units.items():
            specs[name] = unit.spec(step)
            specs[name]["repair_cost"] = self.prices[name, "corrective"]
            if name in self.members:
                specs[name]["preventive"] |= {
                    "policy": "age",
                    "interval": self.interval,
                    "opportunity": 0.0,
                    "cost": self.prices[name, "preventive"],
                }
                specs[name]["group"] = "together"
        return specs

    def begins(self):
        found = []
        for chance, state, counts in _all_put_in(
            {name: unit.new() for name, unit in self.units.items()}
        ):
            up, stop = frozenset(self.units), None
            for name in self.units:
                if (name, "failures") in counts:
                    stop = name if self._stops(up, name) else stop
                    up -= {name}
            if stop is None:
                found.append((chance, state, counts))
                continue
            for size, after, more, *_ in self.stopped(state, stop):
                found.append((chance * size, after, counts | more))
        return found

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
                up = self.up(state)
                if "failures" not in more or not self._stops(up, name):
                    again = "failures" in more and after[0] == "up"
                    gone = frozenset([name] if again else [])
                    yield Change(rate, then, counts, gone, name)
                    continue
                for change in self.stopped(then, name):
                    yield Change(
                        rate * change.size,
                        change.after,
                        counts | change.counts,
                        frozenset([name] if after[0] == "up" else []),
                        name,
                    )

    def _stops(self, up, name) -> bool:
        """Whether the failure of ``name`` is a stop, with those ``up``."""
        if name in self.members:
            return True
        return (
            self.works is not None
            and self.works(up | {name})
            and not self.works(up - {name})
        )

    def stopped(self, state, failed) -> List[Change]:
        """What a stop does, opened by the failure of one."""
        each = [
            (
                unit.replacement(s, unit.replaced[1])
                if name in self.members and name != failed
                else [(1.0, s, {})]
            )
            for (name, unit), s in zip(self.units.items(), state)
        ]
        found = []
        for outcome in itertools.product(*each):
            counts: dict = {"stops": 1.0}
            for name, (_, _, more) in zip(self.units, outcome):
                counts |= {(name, count): n for count, n in more.items()}
            found.append(
                Change(
                    math.prod(c for c, _, _ in outcome),
                    tuple(s for _, s, _ in outcome),
                    counts,
                )
            )
        return found


class Diagram:
    """Parts in a diagram of ``edges`` from ``"s"`` to ``"t"``, with
    ``votes`` (junctions that need so many of the branches into them).
    ``step`` is the length of the clock's step, ``options`` are given to
    RePyability's diagram, and ``state`` to its methods. ``steady`` starts
    the chain in its long run. ``capacity`` is what nodes can carry, a
    number or ``{level: chance}``, and ``held`` the nodes held working
    (True) or broken (False).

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
        capacity: Dict[Hashable, Any] = {},
        held: Dict[Hashable, bool] = {},
    ):
        self.parts: List[Part] = list(parts)
        self.edges, self.votes, self.step = edges, votes, step
        self.options, self.state, self.steady = options, state, steady
        self.capacity, self.held = capacity, held
        self.units = [name for part in self.parts for name in part.names]
        self._places = System(
            dict.fromkeys([*self.units, *held]),  # type: ignore[arg-type]
            edges,
            votes,
        )
        self._known: Dict[frozenset, bool] = {}
        self._cuts: Optional[list] = None

    def rbd(self, more: Dict[Hashable, dict] = {}, **options):
        """RePyability's diagram. ``more`` is added to its nodes' specs, by
        node, and ``options`` are its own."""
        nodes: dict = {}
        for part in self.parts:
            nodes |= part.specs(self.step)
        for name, entries in more.items():
            nodes[name] |= entries
        nodes |= {vote: PerfectReliability for vote in self.votes}
        if self.capacity:
            options["capacity"] = self.capacity
        return RepairableRBD(
            self.edges, nodes, k=dict(self.votes), **self.options, **options
        )

    def holding(self, held: Dict[Hashable, bool]) -> "Diagram":
        """The same with nodes held working (True) or broken (False), to be
        followed: the others share the crews without them."""
        parts = [
            part.without(held) if set(part.names) & set(held) else part
            for part in self.parts
            if set(part.names) - set(held)
        ]
        return Diagram(
            parts,
            self.edges,
            self.votes,
            self.step,
            self.options,
            self.state,
            self.steady,
            self.capacity,
            self.held | held,
        )

    def apart(self) -> "Diagram":
        """The same from new, in which no cause fails several units."""
        parts = [part.apart() for part in self.parts]
        return Diagram(parts, self.edges, self.votes, self.step)

    def works(self, up) -> bool:
        """Whether the system works with the nodes ``up`` working."""
        up = frozenset(up)
        if up not in self._known:
            self._known[up] = self._places.works(up)
        return self._known[up]

    def up(self, state) -> FrozenSet[Hashable]:
        return frozenset(n for n, works in self.held.items() if works).union(
            *(part.up(s) for part, s in zip(self.parts, state))
        )

    def planned(self, state) -> FrozenSet[Hashable]:
        return frozenset().union(
            *(part.planned(s) for part, s in zip(self.parts, state))
        )

    def working(self, state) -> bool:
        return self.works(self.up(state))

    def carried(self, state) -> Dict[float, float]:
        """The most that can flow through the system in a state, ``{amount:
        chance}``: the least that the nodes of any cut can carry between
        them, a node of several levels at each by its chance."""
        up = self.up(state)
        if not self.works(up):
            return {0.0: 1.0}
        if self._cuts is None:
            nodes = list(self._places.units)
            plain = System(self._places.units, self.edges)
            self._cuts = [
                cut
                for size in range(1, len(nodes) + 1)
                for cut in itertools.combinations(nodes, size)
                if not plain.works(set(nodes) - set(cut))
            ]
        each: dict = {name: self.capacity.get(name, math.inf) for name in up}
        for part, s in zip(self.parts, state):
            each |= part.carries(s)
        levels = [
            [*level.items()] if isinstance(level, dict) else [(level, 1.0)]
            for level in each.values()
        ]
        found: Dict[float, float] = {}
        for outcome in itertools.product(*levels):
            at = {name: level for name, (level, _) in zip(each, outcome)}
            most = min(sum(at.get(n, 0.0) for n in cut) for cut in self._cuts)
            chance = math.prod(chance for _, chance in outcome)
            found[most] = found.get(most, 0.0) + chance
        return found

    def changes(self, state):
        """What may happen next: ``(whose change it is, the change, the
        state after it)``."""
        for i, part in enumerate(self.parts):
            for change in part.moves(state[i]):
                by = part.names[0] if change.by is None else change.by
                then = (*state[:i], change.after, *state[i + 1 :])
                yield by, change, then

    def _counted(self, before, after, counts, meanwhile, cause):
        """``counts`` with the system's own. At one instant failures come
        first, then what planned work takes down, then all that comes
        back: a node that was down and has failed came back dead."""
        up, then = self.up(before), self.up(after)
        least, stopped = (up & then) - meanwhile, up & self.planned(after)
        if self.works(up) and not self.works(least):
            if self.works(least | stopped):
                cause = "planned outages"
            return {**counts, cause: 1.0}
        then |= stopped
        for name in self.units:
            if (name, "failures") in counts and name not in up:
                if self.works(then | {name}) and not self.works(then):
                    return {**counts, "failures": 1.0}
        return counts

    def given(self, state, counts) -> FrozenSet[Hashable]:
        """The nodes up as it is given, from a ``state`` it begins in and
        what that ``counts``: before those dead on arrival fail at 0, and a
        stop there takes any down (a replacement that a unit is found in
        began before)."""
        dead = {name for name in self.units if (name, "failures") in counts}
        stopped = {
            name
            for name in self.planned(state)
            if (name, "preventive") in counts
        }
        return self.up(state) | stopped | dead

    def begins(self) -> List[Tuple[float, Any, dict]]:
        """``(chance, state, counts)`` at 0. Those dead on arrival fail one
        after another."""
        if self.steady:
            new = copy.copy(self)
            new.steady = False
            chain = new.chain()
            ever = chain.long_run(self.step)
            return [(ever[state], state, {}) for state in chain.states]
        found = []
        for outcome in itertools.product(*(p.begins() for p in self.parts)):
            # (Of no part, there is one state.)
            chances, state, each = zip(*outcome) if outcome else ((), (), ())
            counts: dict = {}
            for more in each:
                counts |= more
            dead = [n for n in self.units if (n, "failures") in counts]
            up = self.given(state, counts)
            for name in dead:
                if self.works(up) and not self.works(up - {name}):
                    counts["failures"] = 1.0
                    counts[name, "fails the system"] = 1.0
                up -= {name}
            if self.works(up) and not self.working(state):
                counts["planned outages"] = 1.0
            found.append((math.prod(chances), state, counts))
        return found

    def chain(
        self,
        stop: bool = False,
        also: Callable[[Any], dict] = lambda state: {},
    ) -> Chain:
        """The rules, for a chain whose states list each part's. With
        ``stop`` it is followed to the first failure alone, and is
        ``"failed"`` from then on. What ``also`` gives for a state is added
        up as time passes, too."""

        def moves(state):
            if state == "failed":
                return
            for by, change, then in self.changes(state):
                counts = self._counted(
                    state, then, change.counts, change.meanwhile, "failures"
                )
                if "failures" in counts:
                    counts[by, "fails the system"] = 1.0
                    if stop:
                        then = "failed"
                yield change.size, then, counts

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
            return counts | also(state)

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
                    then: Any = tuple(change.after for change in outcome)
                    gone = frozenset().union(*(c.meanwhile for c in outcome))
                    counts = self._counted(
                        state, then, counts, gone, "planned outages"
                    )
                    if stop and "failures" in counts:
                        then = "failed"
                    chance = math.prod(change.size for change in outcome)
                    found.append((chance, then, counts))
                return found

            return rule

        tasks = {
            t: task([part.due(t) for part in self.parts])
            for t in self._times(self.period)
        }
        start: Dict[Any, float] = Counter()
        begun: Dict[Any, float] = Counter()
        for chance, state, counts in self.begins():
            ends = stop and not self.working(state)
            start["failed" if ends else state] += chance
            for count, amount in counts.items():
                begun[count] += chance * amount
        return Chain(start, moves, gains, tasks, begun)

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
