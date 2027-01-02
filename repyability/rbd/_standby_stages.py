"""A standby group, or units that share a load, whose lives or repairs are
not exponential: a chain of its units' lives and repairs in stages.

The rules are the simulation's (``_events._StandbyGroup``), which
``_standby_chain`` has for exponential units: ``k`` units operate and the
others wait, a cold spare without ageing and a warm one ageing at the
``dormancy`` of its life; the spare that has waited longest is switched in,
which may fail, and waits on if it does; a repaired unit is new, and fills an
empty position or waits. With ``rates`` (units that share a load, or of one
block) every unit up operates, its life running at the rate that so many
have.

Beside how many operate, wait, are repaired and wait for a crew (a *place*), a
state says which stage (``_exponentials.stages``) each life and each repair
under way is in. Units are not told apart: those that operate are alike, and so
are those in repair, and a state is one of each set that changing them makes.
Spares that age keep the order they came in.

The chain's states are worked with whole (``_joint_stages.Over``), so there may
be some two thousand: two units of any lives, three, or four that do not age as
they wait. They are followed at one of the ``LEVELS`` after another until
two agree to ``RTOL`` (the long run, which takes little, more closely where it
can be), or warn: a group that seldom fails does so while a repair lasts far
longer than most, which a coarse level has little of.

In the long run the states' chances are one linear solve. Over time they are
followed by doubling, and what is read of them is kept as polynomials, piece
by piece (``StagedCurve``). A chance of being down soon after the start is
that of the first lives ending early, which stages that follow a life to its
end say little of: so each of the first spans of time (``_BAND``) has a chain
of its own, its lives followed no further, and its own level.
"""

import functools
import math
import warnings
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

import numpy as np
from numpy.polynomial import chebyshev

from repyability.rbd._covariate_schedule import ClockLife
from repyability.rbd._exponentials import (
    Stages,
    Time,
    begun,
    one_stage,
    own_stages,
    stages,
)
from repyability.rbd._joint_stages import (
    MOST_STATES,
    Act,
    Over,
    Part,
    Work,
)
from repyability.rbd._model_utils import (
    MODEL_ERRORS,
    NoSlope,
    before_nudge,
    has_density,
    never_fails,
)
from repyability.rbd._phase_type import Unaffordable
from repyability.rbd._point_availability import Atoms, _events
from repyability.rbd._standby_chain import StandbyLongRun
from repyability.utils.wrappers import outside_level

#: What a unit does: the kinds of a state's units, in the order it lists them.
#: (Spares that age are of the kinds from ``SPARE`` on, by their turn.)
OPERATES, REPAIRED, WAITS, SPARE = 0, 1, 2, 3


#: How many moments of what is left of a repair are kept.
MOMENTS = 3


class Level(NamedTuple):
    """How closely lives and repairs are followed: to within ``tol``, on
    pieces of so many ``points``, so many ``parts`` before a jump."""

    tol: float
    points: int
    parts: int = 1


#: The levels the values are worked out at, one after another, and how close
#: two in a row are to be.
LEVELS = (
    Level(1e-3, 8),
    Level(1e-4, 10),
    Level(3e-5, 11),
    Level(1e-5, 12),
    Level(1e-6, 14),
    Level(1e-7, 16),
)
RTOL = 1e-3
#: How close the long run is taken, if it can be, as it takes so little.
_CLOSER = 1e-4
#: How much sooner than the last each of the first spans of time ends; and
#: the chance of a failure by then below which there is none to speak of.
_BAND, _NONE = 2.5, 1e-17
#: What rounding leaves of the chances of a chain's states.
_LEAST = 1e-17
#: The chances that levels need not agree on to more than their share of it.
_NOTHING = 1e-14
#: The share of a typical time up to which the first spans are followed
#: whether or not they are asked for.
_EARLY = 0.1
#: The points of a piece of a curve, how close a polynomial through them is to
#: be, and how much shorter than a typical time the first piece is.
_POINTS, _CLOSE, _FIRST = 14, 1e-6, 1e-2
#: How close to its long run a curve is as good as there.
_SETTLED = 1e-9


class Group(NamedTuple):
    """A group's units, how many it needs, how a spare ages, the chance that
    a switch works, how many are repaired at once (None: all), the rates that
    those that share a load age at, and a unit's life and repair."""

    units: int
    k: int
    dormancy: float
    switching: float
    crews: Optional[int]
    rates: Optional[Tuple[float, ...]]
    life: Any
    repair: Any

    @property
    def most(self) -> int:
        """How many operate, at the most."""
        return self.k if self.rates is None else self.units


#: A place: the kind of each unit, those of a kind together.
Place = Tuple[int, ...]
#: Where a unit of the place that is moved to comes from: its place in the
#: list of the state's units before, or None for one that begins anew.
Source = Optional[int]


class Step(NamedTuple):
    """What an event makes of the units of a place: with what ``chance``, the
    place that it leads to (each unit's kind) and where each came from; and
    how few operated meanwhile."""

    chance: float
    kinds: Place
    sources: Tuple[Source, ...]
    fewest: int


class _Units:
    """A state's units on their way through an event, by kind."""

    def __init__(self, group: Group, over: float, kinds, chance=1.0):
        self.group, self.over, self.chance = group, over, chance
        self.of: Dict[int, List[Source]] = {k: [] for k in range(SPARE + 1)}
        for i, kind in enumerate(kinds):
            self.of[min(kind, SPARE)].append(i)
        self.fewest = len(self.of[OPERATES])

    def but(self, chance: float) -> "_Units":
        out = object.__new__(_Units)
        out.group, out.over = self.group, self.over
        out.chance, out.fewest = self.chance * chance, self.fewest
        out.of = {kind: list(units) for kind, units in self.of.items()}
        return out

    def step(self) -> Step:
        kinds: List[int] = []
        sources: List[Source] = []
        for kind, units in self.of.items():
            turns = range(kind, kind + len(units))
            kinds += turns if kind == SPARE else [kind] * len(units)
            sources += units
        return Step(self.chance, tuple(kinds), tuple(sources), self.fewest)

    # -- what happens; each gives every outcome

    def new(self) -> List["_Units"]:
        """A unit is back from its repair."""
        if len(self.of[OPERATES]) < self.group.most:
            self.of[OPERATES].append(None)
        else:
            self.of[SPARE].append(None)
        return [self]

    def sent(self) -> List["_Units"]:
        """A unit goes for repair, some of which take no time."""
        crews = self.group.crews
        if crews is not None and len(self.of[REPAIRED]) >= crews:
            self.of[WAITS].append(None)
            return [self]
        out = []
        if self.over > 0.0:
            out += self.but(self.over).new()
        if self.over < 1.0:
            other = self.but(1.0 - self.over)
            other.of[REPAIRED].append(None)
            out.append(other)
        return out

    def mended(self, unit: int) -> List["_Units"]:
        """A repair ends: its crew goes on to the units that wait."""
        self.of[REPAIRED].remove(unit)
        return [out for one in self.taken() for out in one.new()]

    def taken(self) -> List["_Units"]:
        """A free crew takes a unit that waits, and the next where that
        takes no time."""
        if not self.of[WAITS]:
            return [self]
        self.of[WAITS].pop()
        out = []
        if self.over > 0.0:
            for one in self.but(self.over).new():
                out += one.taken()
        if self.over < 1.0:
            other = self.but(1.0 - self.over)
            other.of[REPAIRED].append(None)
            out.append(other)
        return out

    def switched(self) -> List["_Units"]:
        """An operating unit has failed: the first spare is switched in."""
        works = self.group.switching
        if not self.of[SPARE]:
            return [self]
        out = []
        if works > 0.0:
            in_use = self.but(works)
            first = in_use.of[SPARE].pop(0)
            # (One that did not age as it waited is as new.)
            ages = self.group.dormancy > 0.0
            in_use.of[OPERATES].append(first if ages else None)
            out.append(in_use)
        if works < 1.0:
            out.append(self.but(1.0 - works))
        return out

    def failed(self, unit: int, kind: int) -> List["_Units"]:
        """A unit fails, in use or as a spare."""
        self.of[kind].remove(unit)
        ways = self.switched() if kind == OPERATES else [self]
        for one in ways:
            one.fewest = len(one.of[OPERATES])
        return [out for one in ways for out in one.sent()]


class Staged:
    """The ``group``'s chain at a ``level`` (its lives followed to the
    ``last`` time, if one is given; or only ``sized``). Raise
    ``Unaffordable`` if it has too many states."""

    def __init__(
        self,
        group: Group,
        level: Any,
        last: float = math.inf,
        sized: bool = False,
    ):
        self.group = group
        (life, dead), (repair, over) = begun(group.life), begun(group.repair)
        assert dead == 0.0  # (``why_not``)
        least = level.tol * min(life.typical, repair.typical, 1e300)
        # (Under a load, a life may run faster than the clock.)
        last *= max(group.rates or (1.0,))
        self.life = _written(group.life, life, level, least, last, True)
        self.repair = one_stage(0.0)
        if over < 1.0:
            self.repair = _written(
                group.repair, repair, level, least, math.inf, False
            )
        self.over = over
        self._places()
        self._expand()
        if not sized:  # (else it is only found to be of a size)
            self._fill()

    def _stages(self, kind: int) -> Stages:
        if kind == OPERATES or (kind >= SPARE and self.group.dormancy > 0.0):
            return self.life
        return self.repair if kind == REPAIRED else one_stage(0.0)

    # -- its states

    def _events(self, kinds: Place) -> List[tuple]:
        """Each event of a place: whose, whether it is a failure, and its
        steps."""
        out = []
        for i, kind in enumerate(kinds):
            units = _Units(self.group, self.over, kinds)
            if kind == REPAIRED:
                out.append((i, False, units.mended(i)))
            elif kind == OPERATES:
                out.append((i, True, units.failed(i, OPERATES)))
            elif kind >= SPARE and self.group.dormancy > 0.0:
                out.append((i, True, units.failed(i, SPARE)))
        return [(i, fails, [w.step() for w in ways]) for i, fails, ways in out]

    def _places(self) -> None:
        group = self.group
        spares = group.units - group.most
        kinds = (OPERATES,) * group.most
        first = (*kinds, *range(SPARE, SPARE + spares))
        self.places: List[Place] = [first]
        self.events = {}
        for place in self.places:
            self.events[place] = self._events(place)
            for _, _, ways in self.events[place]:
                for step in ways:
                    if step.kinds not in self.places:
                        self.places.append(step.kinds)

    def _expand(self) -> None:
        """The states of each place: rows of its units' stages, those of one
        kind in order (but spares, each of its own turn)."""
        self.rows: Dict[Place, np.ndarray] = {}
        self.at: Dict[Place, int] = {}
        self.size = 0
        for place in self.places:
            sizes = [len(self._stages(kind).mass) for kind in place]
            count = 1.0
            for kind in {*place}:
                alike = sum(k == kind for k in place)
                count *= math.comb(
                    len(self._stages(kind).mass) + alike - 1, alike
                )
            if self.size + count > MOST_STATES:
                raise Unaffordable(
                    "Its units' lives and repairs are followed over more than "
                    f"the {MOST_STATES:,} states it takes"
                )
            rows = np.zeros((1, 0), dtype=np.intp)
            for i, size in enumerate(sizes):
                each = np.repeat(rows, size, axis=0)
                stage = np.tile(np.arange(size), len(rows))
                if i and place[i] == place[i - 1]:
                    keep = each[:, -1] <= stage
                    each, stage = each[keep], stage[keep]
                rows = np.column_stack([each, stage])
            self.rows[place], self.at[place] = rows, self.size
            self.size += len(rows)

    def _codes(self, place: Place, rows: np.ndarray) -> np.ndarray:
        """Where each of ``rows`` is among the states."""
        rows = rows.copy()
        for kind in {*place}:
            own = [i for i, k in enumerate(place) if k == kind]
            if len(own) > 1:
                rows[:, own] = np.sort(rows[:, own], axis=1)
        sizes = [len(self._stages(kind).mass) for kind in place]

        def code(each: np.ndarray) -> np.ndarray:
            out = np.zeros(len(each), dtype=np.int64)
            for i, size in enumerate(sizes):
                out = out * size + each[:, i]
            return out

        return self.at[place] + np.searchsorted(
            code(self.rows[place]), code(rows)
        )

    # -- what moves them

    def _fill(self) -> None:
        size, group = self.size, self.group
        self.mass = np.empty(size)
        self.up = np.empty(size, dtype=bool)
        self.moves, self.fails = np.zeros((2, size, size))
        self.unit_failures = np.zeros(size)
        for place in self.places:
            rows, first = self.rows[place], self.at[place]
            here = slice(first, first + len(rows))
            masses = np.stack(
                [
                    self._stages(kind).mass[rows[:, i]]
                    for i, kind in enumerate(place)
                ]
            )
            self.mass[here] = masses.prod(axis=0)
            operate = place.count(OPERATES)
            self.up[here] = operate >= group.k
            row = np.arange(first, first + len(rows))
            for i, fails, ways in self.events[place]:
                speed = self._speed(place[i], operate)
                each = self._stages(place[i])
                # Its stages, one after another.
                for j in range(len(each.mass)):
                    then = rows.copy()
                    then[:, i] = j
                    np.add.at(
                        self.moves,
                        (row, self._codes(place, then)),
                        speed * each.passing[rows[:, i], j],
                    )
                ends = speed * each.ends[rows[:, i]]
                if fails:
                    others = np.delete(masses, i, axis=0).prod(axis=0)
                    self.unit_failures[here] += ends * others
                for step in ways:
                    # (A repair that takes no time brings it back at the
                    # instant that it fails.)
                    falls = fails and step.fewest < group.k <= operate
                    into = self.fails if falls else self.moves
                    self._go(into, row, rows, step, ends * step.chance)
        self.start = np.zeros(size)
        first_place = self.places[0]
        nothing = np.zeros((1, len(first_place)), dtype=np.intp)
        begins = Step(1.0, first_place, (None,) * len(first_place), group.most)
        out = np.zeros((1, size))
        self._go(out, np.zeros(1, dtype=np.intp), nothing, begins, np.ones(1))
        self.start = out[0]

    def _speed(self, kind: int, operate: int) -> float:
        """How fast a unit's life, or its repair, runs."""
        if kind == REPAIRED:
            return 1.0
        if kind >= SPARE:
            return self.group.dormancy
        rates = self.group.rates
        return 1.0 if rates is None else float(rates[operate - 1])

    def _go(self, out, row, rows, step: Step, share: np.ndarray) -> None:
        """Add to ``out`` a ``share`` of each of ``rows`` (states of one
        place) as a ``step`` leaves them."""
        then = np.zeros((len(rows), 0), dtype=np.intp)
        for kind, source in zip(step.kinds, step.sources):
            if source is not None:
                then = np.column_stack([then, rows[:, source]])
                continue
            begins = self._stages(kind).begins
            size, count = len(begins), len(then)
            then = np.column_stack(
                [
                    np.repeat(then, size, axis=0),
                    np.tile(np.arange(size), count),
                ]
            )
            rows, row = np.repeat(rows, size, axis=0), np.repeat(row, size)
            share = np.repeat(share, size) * np.tile(begins, count)
        np.add.at(out, (row, self._codes(step.kinds, then)), share)


def _written(model, time: Time, level, least, last, life: bool) -> Stages:
    """A life or a repair in stages: its own, if it has any."""
    own = own_stages(model)
    if own is not None:
        return own
    return stages(
        time,
        level.tol,
        least,
        level.points,
        level.parts,
        last,
        sharp=life,
        moments=1 if life else MOMENTS,
    )


def part(chain: Staged) -> Part:
    """The group, from new, beside other parts of a system."""
    size = chain.size
    kind = np.zeros(size, dtype=np.intp)
    for i, place in enumerate(chain.places):
        first = chain.at[place]
        kind[first : first + len(chain.rows[place])] = i
    return Part(
        kind,
        chain.up,
        chain.mass,
        (chain.start, np.zeros(size)),
        Act(chain.moves, chain.fails),
    )


# -- its values ---------------------------------------------------------------


def why_not(rbd, node, over_time: bool = False) -> Optional[str]:
    """Why a group is not followed in stages, or None: what they are of, or
    how many they take at the second level. A fixed life, and ``over_time`` a
    fixed repair, ends all at once, which no few stages do."""
    from repyability.rbd import _crews

    group = rbd._standby[node]
    if group.key == "markov":
        return "its states are its own"
    if _crews._delays_crews(rbd, node):
        return (
            "its repairs wait out a delay (its repair_delay) before they ask "
            "for one of the limited repair crews"
        )
    own = group_of(rbd, node)
    for what, model in (("life", own.life), ("repair", own.repair)):
        if not callable(getattr(model, "ff", None)) or isinstance(
            model, ClockLife
        ):
            return f"its {what} is not a distribution of times"
    if not has_density(own.life):
        return "its life is a fixed time (it has no density)"
    if over_time and not has_density(own.repair):
        return "its repair takes a fixed time (it has no density)"
    if begun(own.life)[1] > 0.0:
        return "some of its units are dead on arrival"
    return _too_large(own)


@functools.lru_cache(maxsize=256)
def _too_large(group: Group) -> Optional[str]:
    """Why its chain is too large to follow, or None."""
    try:
        Staged(group, LEVELS[1], sized=True)
    except Unaffordable as error:
        return str(error)[0].lower() + str(error)[1:]
    return None


def group_of(rbd, node) -> Group:
    """The ``Group`` that a component of the diagram is."""
    from repyability.rbd import _long_run

    group = rbd._standby[node]
    return Group(
        group.units,
        group.k,
        group.dormancy_factor,
        group.switching_probability,
        _long_run._standby_crews(rbd),
        group.rates,
        rbd.components[node].reliability,
        _long_run._group_repair(rbd, node),
    )


class _Found(NamedTuple):
    """What was worked out, at which place of the ``LEVELS``, and how far the
    last two levels are apart where that is further than they should be."""

    value: Any
    at: int
    apart: float


def _settled(value: Callable, kept: int = -1) -> _Found:
    """What ``value`` gives of one of the ``LEVELS`` after another, beside
    the numbers it is judged by: of the first at which these agree with the
    last level's, or of the last it can take; or of the one that is ``kept``,
    whatever the numbers are."""
    before, found = None, None
    for i, level in enumerate(LEVELS):
        if i < kept:
            continue
        try:
            got, numbers = value(level)
        except Unaffordable:
            if found is None:
                raise
            break
        apart = 0.0 if i == kept else math.inf
        if before is not None:
            size = np.maximum(
                np.maximum(np.abs(numbers), np.abs(before)), _NOTHING
            )
            apart = float((np.abs(numbers - before) / size).max(initial=0.0))
        found, before = _Found(got, i, apart), numbers
        if apart <= _CLOSER:
            return found
    assert found is not None
    return found


def _told(found: _Found) -> Any:
    """What was found, with a warning if it has not settled."""
    if found.apart > RTOL:
        apart = (
            f"the last two that could be taken are {found.apart:.1e} of the "
            "value apart"
            if found.apart < math.inf
            else "only one could be taken, so how close it is is not known"
        )
        warnings.warn(
            "The units of a standby or a load-sharing group whose lives or "
            "repairs are not exponential are followed closer and closer, "
            f"until two levels in a row agree to {RTOL:g}: {apart}. "
            "Estimate it with availability(), or cost(), to be sure.",
            RuntimeWarning,
            stacklevel=outside_level(),
        )
    return found.value


def _was(group: Group) -> Optional[Group]:
    """The group before a slope moved a lever of it a little, or None. Raise
    if that changed the shape of its life or repair and not their length
    alone: the few stages of a time leave out what is as small as such a
    change, so that the slope would be of what they happen to keep."""
    was = group._replace(
        life=before_nudge(group.life), repair=before_nudge(group.repair)
    )
    if was == group:
        return None
    for now, before in ((group.life, was.life), (group.repair, was.repair)):
        if now is not before and not _as_shaped(now, before):
            raise NoSlope(
                "A group followed in stages has no slope in what shapes its "
                "units' lives or repairs"
            )
    return was


def _as_shaped(now, before) -> bool:
    """Whether one time is only longer, or shorter, than the other."""
    at = np.array([0.1, 0.5, 0.9])
    try:
        ratio = np.asarray(now.qf(at), float) / np.asarray(
            before.qf(at), float
        )
    except MODEL_ERRORS:
        return False
    moved = np.abs(ratio - 1.0).max()
    return bool(np.ptp(ratio) <= 1e-3 * moved + 1e-14)


def _steady(chain: Staged) -> np.ndarray:
    """The states' chances in the long run."""
    rates = (chain.moves + chain.fails).T
    # (One of the balances is the others', and its place that of the sum.)
    rates[0] = chain.mass
    one = np.zeros(chain.size)
    one[0] = 1.0
    return np.linalg.solve(rates, one)


def _read(chain: Staged, row: np.ndarray) -> np.ndarray:
    """From the states' chances: that it is down, how often it fails and how
    often its units do."""
    down = np.where(chain.up, 0.0, chain.mass)
    return np.array(
        [
            row @ down,
            row @ (chain.fails @ chain.mass),
            row @ chain.unit_failures,
        ]
    )


def long_run(group: Group) -> StandbyLongRun:
    """Its long-run values."""
    return _told(_long_run(group, _was(group)))


@functools.lru_cache(maxsize=256)
def _long_run(group: Group, was: Optional[Group]) -> _Found:
    """``long_run``, at the level of the group as it ``was``."""
    if never_fails(group.life) > 0.0:
        # Each that fails, in use or waiting, makes way for another: in the
        # end every unit is one that never does.
        return _Found(StandbyLongRun(1.0, 0.0, 0.0, 0.0), 0, 0.0)

    def value(level: Level) -> tuple:
        chain = Staged(group, level)
        # (A chance too small for the chain may be rounded to below 0.)
        numbers = np.maximum(_read(chain, _steady(chain)), 0.0)
        down, fails, units = map(float, numbers)
        return StandbyLongRun(1.0 - down, fails, units, down), numbers

    return _settled(value, -1 if was is None else _long_run(was, None).at)


class _Over:
    """A chain over time, from new: what is read of it (the chance that it is
    down, its failures and its units' by each time)."""

    def __init__(self, chain: Staged, work: Work):
        size = chain.size
        whole = np.zeros((size + 2, size + 2))
        whole[:size, :size] = chain.moves + chain.fails
        whole[:size, size] = chain.fails @ chain.mass
        whole[:size, size + 1] = chain.unit_failures
        self.size, self.mass = size, chain.mass
        self.down = np.where(chain.up, 0.0, chain.mass)
        self.start = np.append(chain.start, [0.0, 0.0])
        self.rates = whole[:size, size:]
        self.over = Over(whole, work, counts=2)

    def after(self, row: np.ndarray, x) -> np.ndarray:
        """The states' chances, and the counts, so long after ``row`` as each
        of ``x``."""
        return self.over(np.tile(row, (len(x), 1)), np.asarray(x, dtype=float))

    def read(self, rows: np.ndarray) -> np.ndarray:
        """Those three (rows) of each of the ``rows`` of the states, and how
        fast the failures come."""
        states = rows[:, : self.size]
        states = states / (states @ self.mass)[:, None]
        return np.vstack(
            [
                states @ self.down,
                rows[:, self.size :].T,
                (states @ self.rates).T,
            ]
        )


class _Pieces:
    """What is read of a chain (``_Over.read``), as a polynomial on each
    piece of the time from ``start`` to ``end``: the pieces are twice as long
    each, from the ``first``, and halved until it is one."""

    def __init__(self, chain: _Over, start: float, end: float, first: float):
        self.edges, coefficients = [start], []
        nodes = np.cos(np.pi * (np.arange(_POINTS) + 0.5) / _POINTS)
        fit = np.linalg.inv(chebyshev.chebvander(nodes, _POINTS - 1))
        long, share = first, np.append(0.5 * (1.0 + nodes), 1.0)
        row = chain.after(chain.start, [start])[0]
        while self.edges[-1] < end:
            a = self.edges[-1]
            b = a + long
            if b >= end or end - b < 0.1 * long:
                b = end
            rows = chain.after(row, share * (b - a))
            values = chain.read(rows[:-1])
            each = values @ fit.T
            size = np.maximum(np.abs(values).max(axis=1), _LEAST / _CLOSE)
            off = np.abs(each[:, -2:]).sum(axis=1) / size
            if off.max() > _CLOSE and b - a > 1e-6 * first:
                long = 0.5 * (b - a)
                continue
            self.edges.append(b)
            coefficients.append(each)
            row = rows[-1]
            # (As much longer as it was close.)
            long = (b - a) * (2.0 if off.max() < 0.01 * _CLOSE else 1.0)
        self.coefficients = np.array(coefficients)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """The values at the times ``x`` (columns)."""
        edges = np.array(self.edges)
        k = np.clip(
            np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2
        )
        at = 2.0 * (x - edges[k]) / (edges[k + 1] - edges[k]) - 1.0
        powers = chebyshev.chebvander(at, _POINTS - 1)
        return np.einsum("ijk,ik->ji", self.coefficients[k], powers)


class _Span:
    """What is read of a group from one time to another (``_Pieces``), at the
    levels it has been worked out at so far, by lives that are followed up to
    its ``end`` alone unless they are followed ``on``."""

    def __init__(self, begins: float, end: float, first: float, on: bool):
        self.begins, self.end = begins, end
        self.first, self.on = first, on
        #: Times it is judged by.
        self.at = np.linspace(begins, end, 12)
        if begins == 0.0:
            self.at = np.append(self.at[1:], end * np.geomspace(1e-3, 0.1, 9))
        self.done = False
        self.found: Optional[_Found] = None
        self.numbers: Optional[np.ndarray] = None

    def follow(self, group: Group, place: int, work: Work) -> None:
        """Work it out at the level at this ``place``, if it can be."""
        last = math.inf if self.on else self.end
        try:
            chain = _Over(Staged(group, LEVELS[place], last=last), work)
            pieces = _Pieces(chain, self.begins, self.end, self.first)
        except Unaffordable:
            if self.found is None:
                if self.on:
                    raise
                # (Whole lives may take fewer: one just after the time by
                # which none ends has a sharp edge.)
                self.on = True
                return self.follow(group, place, work)
            self.done = True
            return
        numbers, apart = pieces(self.at)[:3], math.inf
        if self.numbers is not None:
            size = np.maximum(np.abs(numbers), np.abs(self.numbers))
            off = np.abs(numbers - self.numbers) / np.maximum(size, _NOTHING)
            apart = float(off.max())
        self.found, self.numbers = _Found(pieces, place, apart), numbers
        self.done = apart <= RTOL


def _follow(group: Group, spans: List[_Span], like: List[_Span]) -> None:
    """Work out the ``spans`` at one of the ``LEVELS`` after another, each
    until two in a row agree; or each at the level that the one ``like`` it
    was."""
    work = Work()
    for span, was in zip(spans, like):
        assert was.found is not None
        span.follow(group, was.found.at, work)
        assert span.found is not None
        span.found, span.done = span.found._replace(apart=0.0), True
    for place in range(len(LEVELS)):
        for span in spans:
            if not span.done:
                span.follow(group, place, work)


class StagedCurve:
    """A group over time, from new (see ``_point_availability`` for what a
    curve gives), up to the ``horizon`` or to where it has settled: past that
    it holds its ``long_run``. It is worked out in spans of time, each at the
    level it takes; and as the curve that it is ``like``, if there is one."""

    period = None
    spans: List[_Span]
    kept: int

    def __init__(
        self,
        group: Group,
        horizon: float,
        like: Optional["StagedCurve"] = None,
    ):
        life, repair = begun(group.life)[0], begun(group.repair)[0]
        self.group, self.life, self.like = group, life, like
        self.short = min(life.typical, repair.typical, horizon)
        self.long_run: Optional[StandbyLongRun] = None
        self.settle, self.end = math.inf, horizon
        if like is not None:
            self.settle, self.end, self.short = (
                like.settle,
                like.end,
                like.short,
            )
            if like.long_run is not None:
                self.long_run = _long_run(group, like.group).value
            self.spans = [
                _Span(s.begins, s.end, s.first, s.on)
                for s in like.spans[: like.kept]
            ]
        else:
            if never_fails(group.life) == 0.0:
                self._to_settled(life.typical)
            begins = min(self.end, life.typical) / _BAND
            if own_stages(group.life) is not None:
                begins = 0.0  # (Followed as closely at any age.)
            first = _FIRST * self.short
            while begins == 0.0 and self._some(first):
                first *= 0.5  # (So that the least chances have their digits.)
            #: The spans of time, the last first: those far before any that
            #: are looked at once asked for.
            self.spans = [_Span(begins, self.end, first, True)]
            while self.spans[-1].begins > _EARLY * self.short:
                self.spans.append(self._before())
        #: How many of them there are at once.
        self.kept = len(self.spans)
        _follow(group, self.spans, like.spans if like is not None else [])
        # (Two spans count alike to within their levels alone, so each goes
        # on from what the one before it has counted.)
        self.offsets = np.zeros((self.kept, 2))
        for i in range(self.kept - 2, -1, -1):
            at = np.array([self.spans[i].begins])
            self.offsets[i] = (
                self.offsets[i + 1]
                + (self._read(i + 1, at) - self._read(i, at))[1:3, 0]
            )

    @property
    def apart(self) -> float:
        """How far the last two levels are apart, at the most."""
        return max(s.found.apart for s in self.spans if s.found is not None)

    def _before(self) -> _Span:
        """One span more, before the first."""
        until = self.spans[-1].begins
        first = _FIRST * min(self.short, until)
        return _Span(until / _BAND, until, first, False)

    def _read(self, i: int, x: np.ndarray) -> np.ndarray:
        """What a span has at the times ``x`` (columns)."""
        found = self.spans[i].found
        assert found is not None
        return found.value(x)

    def _failed(self, x: np.ndarray) -> np.ndarray:
        """The units that have failed by a time by which next to none has."""
        group = self.group
        fast = 1.0 if group.rates is None else group.rates[-1]
        return group.most * self.life.over(fast * x) + (
            group.units - group.most
        ) * self.life.over(group.dormancy * x)

    def _some(self, x):
        """Whether there is a chance to speak of that it has failed by a
        time: with a sure switch it takes a failure of every spare, and one
        more."""
        group = self.group
        least = group.units - group.k + 1 if group.switching == 1.0 else 1
        return self._failed(np.asarray(x)) ** least >= _NONE

    def _to_settled(self, typical: float) -> None:
        """Where it is as good as in its long run, if before its end."""
        found = _long_run(self.group, None)
        self.long_run = found.value
        chain = Staged(self.group, LEVELS[found.at])
        whole = _Over(chain, Work())
        steady = _read(chain, _steady(chain))
        time = typical
        row = whole.after(whole.start, [time])[0]
        while time < self.end:
            now = whole.read(whole.after(row, [0.0, 0.03 * time, 0.1 * time]))
            off = np.abs(now[[0, 3, 4]] - steady[:, None])
            if np.all(off <= _SETTLED * steady[:, None]):
                self.settle = self.end = time
                return
            row = whole.after(row, [0.25 * time])[0]
            time *= 1.25

    def _at(self, x: np.ndarray) -> np.ndarray:
        """What is read at each of the times ``x`` (columns): that it is
        down, its failures and its units' by then, and how fast these
        come."""
        flat = np.ravel(np.asarray(x, dtype=float))
        out = np.zeros((5, flat.size))
        within = np.minimum(flat, self.end)
        out[2], some = self._failed(within), self._some(within)
        while some.any() and within[some].min() < self.spans[-1].begins:
            self._one_more()
        above = math.inf
        for i, span in enumerate(self.spans):
            here = some & (within >= span.begins) & (within < above)
            if here.any():
                out[:, here] = self._read(i, within[here])
                if i < self.kept:
                    out[1:3, here] += self.offsets[i][:, None]
            above = span.begins
        if self.long_run is not None:
            past = np.maximum(flat - self.end, 0.0)
            late = flat > self.end
            out[0, late] = self.long_run.unavailability
            out[3, late] = self.long_run.failure_frequency
            out[4, late] = self.long_run.unit_failure_frequency
            out[1] += self.long_run.failure_frequency * past
            out[2] += self.long_run.unit_failure_frequency * past
        return np.maximum(out, 0.0).reshape(5, *np.shape(x))

    def _one_more(self) -> None:
        """A span before the first, worked out as it is asked for."""
        span, like = self._before(), []
        if self.like is not None:
            while len(self.like.spans) <= len(self.spans):
                self.like._one_more()
            like = [self.like.spans[len(self.spans)]]
        try:
            _follow(self.group, [span], like)
        except Unaffordable as error:
            raise _too_much(error) from error
        assert span.found is not None
        _told(span.found)
        self.spans.append(span)

    def down_at(self, x: np.ndarray) -> np.ndarray:
        """The probability of being down at each time ``x``."""
        return np.minimum(self._at(x)[0], 1.0)

    def at(self, x: np.ndarray) -> np.ndarray:
        return 1.0 - self.down_at(x)

    def intensity(self, x: np.ndarray) -> np.ndarray:
        """The group's failures per unit of time at each time ``x``."""
        return self._at(x)[3]

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """Its expected failures before each time ``x``, and the repairs it
        pays for (its units' failures)."""
        values = self._at(x)
        return _events(values[1], corrective=values[2])

    def atoms(self, stop: float) -> Atoms:
        """None: it fails at random times alone."""
        return Atoms.none()

    def knots(self, start: float, stop: float) -> np.ndarray:
        """The edges of its pieces: of the spans there were at once, as
        nothing may go by what else was asked for."""
        spans = self.spans[: self.kept]
        found = [s.found.value.edges for s in spans if s.found is not None]
        edges = np.unique(np.concatenate(found))
        return edges[(edges >= start) & (edges <= stop)]


def _too_much(error: Unaffordable) -> NotImplementedError:
    """The refusal of a group that no level can follow over time."""
    return NotImplementedError(
        "A standby or a load-sharing group whose lives or repairs are not "
        f"exponential is followed in stages over time. {error}: simulate it "
        "with availability() or cost()."
    )


#: The curves that have settled, by the group and what it was before a slope:
#: each is its group's for any horizon past where it did.
_AT_REST: Dict[Tuple[Group, Optional[Group]], StagedCurve] = {}
_KEPT = 32
#: How far apart the horizons are that curves are worked out to.
_APART = 8.0


def over_time(group: Group, horizon: float) -> StagedCurve:
    """Its curve from new, up to the ``horizon`` at least."""
    # (The same for horizons near each other.)
    typical = begun(group.life)[0].typical
    if typical == math.inf:
        typical = 1.0
    times = max(horizon / typical, 1e-6)
    reach = typical * _APART ** math.ceil(math.log(times, _APART) - 1e-9)
    was = _was(group)
    curve = _AT_REST.get((group, was))
    if curve is None or reach < curve.settle:
        try:
            curve = _over_time(group, was, reach)
        except Unaffordable as error:
            raise _too_much(error) from error
        if curve.settle < math.inf:
            if len(_AT_REST) >= _KEPT:
                _AT_REST.clear()
            _AT_REST[group, was] = curve
    return _told(_Found(curve, 0, curve.apart))


@functools.lru_cache(maxsize=_KEPT)
def _over_time(
    group: Group, was: Optional[Group], horizon: float
) -> StagedCurve:
    """``over_time``, at the levels of the group as it ``was``."""
    like = None if was is None else _over_time(was, None, horizon)
    return StagedCurve(group, horizon, like)
