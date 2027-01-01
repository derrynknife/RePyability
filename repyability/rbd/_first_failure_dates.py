"""The first failure of a system with tests and planned replacements.

A component that is tested at a fixed interval, or replaced or serviced at
one, by its age or on dates, has *dates*: times known from the start at which
it goes off line, is replaced, or a failure that nobody saw is found. Between
two dates nothing new happens, and the system's states follow one chain
(``_joint_stages.Joint``), every life and repair under way in a few stages
(``_exponentials.stages``); at a date each state goes at once to another.

What a component does (``_Built``) is what the simulation has it do
(``_event_loop._maintained_follow_up``, ``_inspected_follow_up``):

- a failure nobody sees waits for the next test, or, missed by the tests that
  can miss it, for the next full one: whether they do is settled as it fails;
- a test, or a task, of a component that is down is not done; one that takes
  time takes a working unit off line, a test without ageing it;
- replaced at an age, a unit that has not failed since the start is replaced
  on dates (its own ages'), and any later one as its life reaches the age: the
  dates are then at random, as its last failure was;
- at one instant failures come first, then what is planned, in the
  components' order, then what comes back; and one put in dead fails then.

A system that planned work takes down has not failed. It fails when a
component does and it worked until then.

The first life of a unit that nothing replaces for longer than is asked about
is followed only as far as that (``last``), so that a small chance of failing
soon keeps its digits. A system on dates that repeat together has a cycle: a
time any number of cycles away is reached by doubling them, and the mean time
to the failure by their sum, which is geometric once the states' shares no
longer change (``Followed``).
"""

import heapq
import itertools
import math
from functools import cached_property, partial
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Tuple,
)

import numpy as np

from repyability.rbd import _overrides
from repyability.rbd._common import (
    _cdf_values,
    _constant_rate,
    _repair_rate,
    _sf_values,
)
from repyability.rbd._exponentials import (
    Stages,
    Time,
    at_rate,
    begun,
    one_stage,
    own_stages,
    stages,
    time_of,
)
from repyability.rbd._joint_stages import Act, Joint, Over, Part, Work
from repyability.rbd._mean_lifetime import _integrate
from repyability.rbd._model_utils import from_age
from repyability.rbd._phase_type import Unaffordable
from repyability.rbd.ccf import Shocks
from repyability.utils.vectors import ROUNDED, WITHIN

#: The most dates followed one after another.
MOST_DATES = 20_000
#: How many of the first dates say how far apart they mostly are.
_LOOKED = 50
#: The most times the longest interval that the dates may take to repeat.
_CYCLES = 1_000
#: The most of these cycles that a mean is summed over, one after another.
MOST_CYCLES = 3_000
#: The shares of the states no longer change once none does by more, from
#: one cycle (or several) to the next; a system that lasts with a chance below
#: ``_ENDED`` has ended; and one that fails in a cycle with a chance below
#: ``_NEVER`` cannot be told from one that never does.
_SETTLED, _ENDED, _NEVER = 1e-10, 1e-18, 1e-14
#: How close a mean is summed over a cycle, where several factors fail the
#: system: well within what two levels agree to.
_SUMMED = 1e-6


class Fine(NamedTuple):
    """How closely lives and repairs are followed (``stages``): to within
    ``tol``, on pieces of so many ``points``, so many ``parts`` before a
    jump. One that is planned to end at an age is followed on ``dated``
    points and parts of the ages up to it, and planned work that always takes
    as long on those of ``work``: what fails there matters by itself, and that
    end only by what else happens near it, so a few points say as much as
    many would."""

    tol: float
    points: int
    parts: int
    dated: Tuple[int, int]
    work: Tuple[int, int]


#: The levels that they are followed at, one after another.
LEVELS = (
    Fine(3e-4, 8, 1, (10, 1), (4, 1)),
    Fine(1e-4, 10, 1, (20, 1), (6, 1)),
    Fine(2e-5, 12, 1, (16, 2), (8, 1)),
    Fine(5e-6, 14, 2, (16, 4), (12, 1)),
)

#: Those beside a standby group of units that are not exponential: it seldom
#: fails but in a repair far longer than most, which takes finer ones.
GROUPED = (
    Fine(1e-3, 8, 1, (10, 1), (4, 1)),
    Fine(1e-4, 10, 1, (20, 1), (6, 1)),
    Fine(1e-5, 12, 1, (16, 2), (8, 1)),
    Fine(1e-6, 14, 1, (16, 4), (12, 1)),
    Fine(1e-7, 16, 1, (16, 4), (12, 2)),
)

#: A date of a component's: when, whether something comes back then (which
#: is after what is planned), and what happens.
Date = Tuple[float, bool, str]


class Dates(NamedTuple):
    """A component's dates, from the first; and, where they repeat, after
    which time and how often."""

    each: Callable[[], Iterator[Date]]
    since: float
    period: float


class Built(NamedTuple):
    """A component as a part of the chain, what each of its dates does to it,
    and the dates; and, for one whose dates are only those of a unit that has
    not failed since the start, the states it is in until then."""

    part: Part
    acts: Dict[str, Act]
    dates: Optional[Dates]
    until: Optional[np.ndarray]


# -- a component --------------------------------------------------------------


class _Kinds:
    """A component's kinds of state as they are added, and what moves it
    between them."""

    def __init__(self) -> None:
        self.stages: List[Stages] = []
        self.ups: List[bool] = []
        self.at: Dict[str, slice] = {}
        self.size = 0

    def add(self, name: str, each: Optional[Stages], up: bool) -> None:
        """One more kind (None: nothing goes on in it)."""
        each = one_stage(0.0) if each is None else each
        self.at[name] = slice(self.size, self.size + len(each.mass))
        self.stages.append(each)
        self.ups.append(up)
        self.size += len(each.mass)

    def __contains__(self, name: str) -> bool:
        return name in self.at

    def __getitem__(self, name: str) -> Stages:
        return self.stages[list(self.at).index(name)]

    def begins(self, name: str) -> np.ndarray:
        """One that comes to that kind now, over the states."""
        out = np.zeros(self.size)
        out[self.at[name]] = self[name].begins
        return out


class _Into(NamedTuple):
    """Where one goes: over the states as it is, and by a failure."""

    plain: np.ndarray
    fails: np.ndarray

    def times(self, share: float) -> "_Into":
        return _Into(share * self.plain, share * self.fails)

    def plus(self, other: "_Into") -> "_Into":
        return _Into(self.plain + other.plain, self.fails + other.fails)


def _frozen(life: Stages, test: Optional[Stages]) -> Stages:
    """A life that stands still, in a test that ends on a date, or in one
    that goes on beside it."""
    size = len(life.mass)
    if test is None:
        none = np.zeros(size)
        return Stages(none, np.zeros((size, size)), none, none, life.mass)
    mass = np.kron(test.mass, life.mass)
    return Stages(
        0.0 * mass,
        np.kron(test.passing, np.eye(size)),
        0.0 * mass,
        0.0 * mass,
        mass,
    )


class Asked(NamedTuple):
    """How a component's lives and repairs are written in stages: at which
    ``level``, how short a time is told apart, and up to which age lives
    matter."""

    level: Fine
    least: float
    last: float

    def life(
        self,
        time: Time,
        last: float = math.inf,
        own: Optional[Stages] = None,
    ) -> Stages:
        """One that nothing ends but itself, up to an age; with phases of
        its ``own``, if it has any."""
        if own is not None:
            return own
        tol, points, parts = self.level[:3]
        last = min(last, self.last)
        return stages(time, tol, self.least, points, parts, last)

    def dated(self, time: Time, planned: float) -> Stages:
        """One that is ended at an age, if it is still going then."""
        if self.last < planned:
            return self.life(time)
        points, parts = self.level.dated
        tol = 10.0 * self.level.tol
        return stages(time, tol, self.least, points, parts, planned=planned)

    def repair(self, time: Time, own: Optional[Stages] = None) -> Stages:
        """A repair, or work of a length that varies."""
        if own is not None:
            return own
        tol, points, parts = self.level[:3]
        return stages(time, tol, self.least, points, parts, sharp=False)

    def work(
        self, time: Time, long: Optional[float], own: Optional[Stages]
    ) -> Stages:
        """Planned work, that may always take as ``long``."""
        if long is None:
            return self.repair(time, own)
        tol, (points, parts) = self.level.tol, self.level.work
        return stages(time, tol, self.least, points, parts, sharp=False)


def fixed(model) -> Optional[float]:
    """The one length that a time always has, or None."""
    from repyability.rbd._model_utils import distribution_name

    if model is None:
        return None
    if distribution_name(model) not in ("ExactEventTime", "Exact"):
        return None
    return float(np.ravel(model.params)[0])


class Component(NamedTuple):
    """A component as it is followed: its life (``own``, a common-cause
    group's member's own rate, in its place) and repair, its schedule and
    tests, and its state at the start (None: new)."""

    node: Any
    model: Any
    own: Optional[float]
    repair: Any
    instant: bool
    schedule: Any
    inspection: Any
    state: Any

    def lives(self) -> Tuple[Time, float]:
        if self.own is not None:
            return at_rate(self.own), 0.0
        return begun(self.model)

    @property
    def own_phases(self) -> Optional[Stages]:
        """A life's own phases, if it has any."""
        return own_stages(self.model) if self.own is None else None

    @property
    def age(self) -> float:
        state = self.state
        return 0.0 if state is None or not state.alive else float(state.age)

    def first(self) -> Optional[Time]:
        """What is left of the life under way at the start (None: it is as a
        new one's)."""
        state = self.state
        if state is None or not state.alive or self.own is not None:
            return None
        if state.own_life:
            life, at = _overrides.life_now(self.node, self.model, state)
            return time_of(life, 0.0 if at is None else at)
        return time_of(self.model, self.age) if self.age > 0.0 else None

    def unseen(self) -> float:
        """The chance that it has failed since it was last known up."""
        state = self.state
        if self.inspection is None or state is None or not state.alive:
            return 0.0
        since = min(self.age, state.since_scheduled or 0.0)
        if since == 0.0:
            return 0.0
        if self.own is not None:
            return -math.expm1(-self.own * since)
        gone = from_age(self.model, self.age - since, self.age)[1]
        return float(np.ravel(gone)[0])

    def sound(self, x: np.ndarray) -> np.ndarray:
        """Whether it is sure not to have failed by each time."""
        state, (time, dead) = self.state, self.lives()
        up = state is None or (state.alive and state.start_probability == 1.0)
        if not up or dead or self.unseen():
            return np.zeros(np.shape(x), dtype=bool)
        first = self.first()
        out = time.over(np.ravel(x)) == 0.0
        if first is not None:
            out &= first.over(np.ravel(x)) == 0.0
        return out.reshape(np.shape(x))

    @property
    def takes(self) -> Any:
        """The time that its planned work, or a test, takes (None: none)."""
        each = self.schedule or self.inspection
        takes = getattr(each, "duration", None)
        return None if fixed(takes) == 0.0 else takes

    @property
    def long(self) -> Optional[float]:
        """That time, where it is always the same."""
        return fixed(self.takes)

    def dates(self) -> Optional[Dates]:
        """When its planned work and its tests are."""
        state, long = self.state, self.long
        off = None  # (when one off line for a task at the start is back)
        if state is not None and state.maintenance and long is not None:
            off = max(long - float(state.down_for), 0.0)
        schedule = self.schedule or self.inspection
        if schedule is None:
            return None
        more = 0.0 if long is None else long
        phase = None if state is None else state.since_scheduled
        if getattr(schedule, "policy", None) == "age":
            due = max(schedule.interval - self.age, 0.0)

            def by_age() -> Iterator[Date]:
                k = 0
                while True:
                    if off is not None:
                        if k == 0:
                            yield off, True, "back"
                        t = off + (k + 1) * schedule.interval + k * more
                    else:
                        t = due + k * (schedule.interval + more)
                    yield t, False, "task"
                    if long is not None:
                        yield t + long, True, "back"
                    elif self.takes is not None:
                        return  # Any later one's are at random.
                    k += 1

            every = schedule.interval + more
            if self.takes is not None and long is None:
                every = math.inf
            return Dates(by_age, (off or 0.0) + due + more, every)
        if self.inspection is not None and phase is not None:
            schedule = schedule.without_offset()

        def on_dates() -> Iterator[Date]:
            from repyability.rbd._events import due_on

            if off is not None:
                yield off, True, "back"
            t = 0.0
            if phase is not None and phase == schedule.interval:
                t = -0.5 * phase
            while True:
                t = (
                    schedule.due(t)
                    if phase is None
                    else due_on(schedule, t, phase)
                )
                if not t < math.inf:
                    return
                name = "task"
                if self.inspection is not None:
                    name = "full" if schedule.is_full(t) else "part"
                yield t, False, name
                if long is not None:
                    yield t + long, True, "back"

        if schedule.times is not None:
            last = [0.0, *(t for t, _, _ in on_dates())][-1]
            return Dates(on_dates, last, math.inf)
        first = next(t for t, back, _ in on_dates() if not back)
        every = getattr(schedule, "period", schedule.interval)
        return Dates(on_dates, max(first, off or 0.0) + more, every)

    def build(self, asked: Asked) -> Built:
        return _Build(self, asked).built()


class _Build:
    """A component's part of the chain (``Built``), at how closely it is
    ``asked`` for."""

    def __init__(self, component: Component, asked: Asked):
        self.of, self.asked = component, asked
        self.kinds = _Kinds()
        self.dead = 0.0
        self.policy = getattr(component.schedule, "policy", None)
        self._lives()
        self._repairs()
        self._planned()
        self.moves = np.zeros((2, self.kinds.size, self.kinds.size))
        self._always()

    # -- the kinds of state

    def _lives(self) -> None:
        of, kinds = self.of, self.kinds
        time, self.dead = of.lives()
        first, schedule = of.first(), of.schedule
        due = left = math.inf
        if schedule is not None and self.policy == "age":
            due, left = schedule.interval, max(schedule.interval - of.age, 0.0)
        elif schedule is not None and schedule.times is None:
            left = schedule.interval
        whole = left if self.policy == "block" else math.inf
        state = of.state
        up = state is None or state.alive
        if state is not None and state.maintenance and schedule is not None:
            up = fixed(schedule.duration) is not None
        #: The kinds of the units on their own dates, under age replacement.
        self.dated = []
        if first is not None and left > 0.0:
            kinds.add("first", self.asked.life(first, left), True)
            self.dated.append("first")
        if self.policy == "age":
            if up:
                life = self.asked.life(time, due, of.own_phases)
                kinds.add("dated", life, True)
                self.dated.append("dated")
            kinds.add("life", self.asked.dated(time, due), True)
        else:
            life = self.asked.life(time, whole, of.own_phases)
            kinds.add("life", life, True)
        self.working = list(kinds.at)

    def _repairs(self) -> None:
        of, kinds = self.of, self.kinds
        self.at_once = 1.0
        if not of.instant:
            time, self.at_once = begun(of.repair)
            if self.at_once < 1.0:
                mends = self.asked.repair(time, own_stages(of.repair))
                kinds.add("repair", mends, False)
        state = of.state
        if state is not None and not state.alive:
            if not state.maintenance and state.down_for > 0.0:
                time = time_of(of.repair, float(state.down_for))
                kinds.add("first repair", self.asked.repair(time), False)
        self.hidden = []
        if of.inspection is not None:
            self.hidden = ["unseen"]
            kinds.add("unseen", None, False)
            if of.inspection.coverage < 1.0:
                self.hidden.append("missed")
                kinds.add("missed", None, False)

    def _planned(self) -> None:
        """Those of planned work that takes time: of a length that is known,
        and begun on a date, one that ends on another."""
        of, kinds = self.of, self.kinds
        self.takes, self.long = of.takes, of.long
        self.over = 0.0
        if self.takes is None:
            return
        time, self.over = begun(self.takes)
        if of.inspection is not None:
            going = None
            if self.long is None:
                going = self.asked.repair(time, own_stages(self.takes))
            for name in self.working:
                kinds.add("in " + name, _frozen(kinds[name], going), False)
            self.test = going
            kinds.add("test", going, False)
            return
        if self.long is not None:
            kinds.add("off", None, False)
        if self.long is None or self.policy == "age":
            work = self.asked.work(time, self.long, own_stages(self.takes))
            kinds.add("task", work, False)
        state = of.state
        if state is not None and not state.alive and state.maintenance:
            if self.long is None and state.down_for > 0.0:
                time = time_of(self.takes, float(state.down_for))
                kinds.add("first task", self.asked.repair(time), False)

    # -- where it goes

    def _to(self, name: str) -> _Into:
        plain = self.kinds.begins(name)
        return _Into(plain, 0.0 * plain)

    def _broken(self, hidden: Optional[str] = None) -> np.ndarray:
        """Where a failure leads: to its repair, a new unit after one that
        takes no time, or a wait for a test (``hidden``: which)."""
        if self.hidden:
            if hidden is not None:
                return self.kinds.begins(hidden)
            covers = self.of.inspection.coverage
            out = covers * self.kinds.begins("unseen")
            if covers < 1.0:
                out += (1.0 - covers) * self.kinds.begins("missed")
            return out
        live, dead = 1.0 - self.dead, self.dead
        out = np.zeros(self.kinds.size)
        if self.at_once < 1.0:
            out = (1.0 - self.at_once) * self.kinds.begins("repair")
        out = out + self.at_once * live * self.kinds.begins("life")
        # (New ones dead on arrival, one after another.)
        return out / (1.0 - self.at_once * dead)

    def _new(self, name: str = "life") -> _Into:
        """A new unit put in, some of them dead."""
        return _Into(
            (1.0 - self.dead) * self.kinds.begins(name),
            self.dead * self._broken(),
        )

    def _mended(self) -> _Into:
        """A failure found: its repair begins."""
        out = self._new().times(self.at_once)
        if self.at_once < 1.0:
            out = out.plus(self._to("repair").times(1.0 - self.at_once))
        return out

    def _off(self) -> _Into:
        """A planned replacement begun: by a unit whose dates are at random,
        or in a time that is."""
        if self.takes is None:
            return self._new()
        out = self._to("task").times(1.0 - self.over)
        return out.plus(self._new().times(self.over)) if self.over else out

    # -- what moves it

    def _ends(self, name: str, rate: np.ndarray, into: _Into) -> None:
        at = self.kinds.at[name]
        self.moves[0, at] += np.multiply.outer(rate, into.plain)
        self.moves[1, at] += np.multiply.outer(rate, into.fails)

    def _always(self) -> None:
        kinds = self.kinds
        for name, at in kinds.at.items():
            self.moves[0, at, at] += kinds[name].passing
        nothing = np.zeros(kinds.size)
        for name in self.working:
            life = kinds[name]
            self._ends(name, life.ends, _Into(nothing, self._broken()))
            if life.planned.any():
                self._ends(name, life.planned, self._off())
        for name in ("repair", "first repair"):
            if name in kinds:
                self._ends(name, kinds[name].ends, self._new())
        for name in ("task", "first task"):
            if name in kinds:
                self._ends(name, kinds[name].ends, self._new())
        if self.of.inspection is None or "test" not in kinds:
            return
        if self.test is None:
            return
        self._ends("test", self.test.ends, self._mended())
        for name in self.working:
            size = len(kinds[name].mass)
            back = np.kron(self.test.ends[:, None], np.eye(size))
            self.moves[0, kinds.at["in " + name], kinds.at[name]] += back

    def _act(self, goes: Dict[str, _Into], rows=()) -> Act:
        """What a date does: ``goes``, where every one in a kind goes, and
        ``rows``, ``(from, to, matrix)``, those that keep their stage."""
        size, kinds = self.kinds.size, self.kinds
        moves, fails = np.eye(size), np.zeros((size, size))
        for name, into in goes.items():
            at, mass = kinds.at[name], kinds[name].mass
            moves[at] = np.multiply.outer(mass, into.plain)
            fails[at] = np.multiply.outer(mass, into.fails)
        for name, to, matrix in rows:
            moves[kinds.at[name]] = 0.0
            moves[kinds.at[name], kinds.at[to]] = matrix
        return Act(moves, fails)

    def struck(self, hidden: Optional[str] = None) -> Act:
        """What a shared cause does to it."""
        kinds, size = self.kinds, self.kinds.size
        moves, fails = np.eye(size), np.zeros((size, size))
        for name in self.working:
            at = kinds.at[name]
            moves[at] = 0.0
            fails[at] = np.multiply.outer(
                kinds[name].mass, self._broken(hidden)
            )
        return Act(moves, fails)

    def _acts(self) -> Dict[str, Act]:
        of, working = self.of, self.working
        if of.schedule is not None:
            if self.policy == "age":
                working = self.dated
            new = self._new("dated" if "dated" in self.kinds else "life")
            if self.long is not None:
                off = self._to("off")
                return {
                    "task": self._act(dict.fromkeys(working, off)),
                    "back": self._act({"off": new}),
                }
            if self.takes is None:
                return {"task": self._act(dict.fromkeys(working, new))}
            return {"task": self._act(dict.fromkeys(working, self._off()))}
        if of.inspection is None:
            return {}
        acts: Dict[str, Act] = {}
        for test, found in (("full", self.hidden), ("part", ["unseen"])):
            if self.takes is None:
                acts[test] = self._act(dict.fromkeys(found, self._mended()))
                continue
            begins = self._to("test").times(1.0 - self.over)
            if self.over:
                begins = begins.plus(self._mended().times(self.over))
            rows = []
            for name in working:
                size = len(self.kinds[name].mass)
                go = np.eye(size)
                if self.test is not None:
                    go = np.kron(self.test.begins[None], go)
                rows.append((name, "in " + name, (1.0 - self.over) * go))
            acts[test] = self._act(dict.fromkeys(found, begins), rows)
            if self.over:
                for name in working:
                    at = self.kinds.at[name]
                    acts[test].moves[at, at] = self.over * np.eye(
                        at.stop - at.start
                    )
        if self.long is not None:
            back = [
                ("in " + name, name, np.eye(len(self.kinds[name].mass)))
                for name in working
            ]
            acts["back"] = self._act({"test": self._mended()}, back)
        return acts

    # -- all of it

    def _start(self) -> Tuple[np.ndarray, np.ndarray]:
        state, kinds = self.of.state, self.kinds
        broken = "repair"  # (what one down at the start is in)
        up = 1.0 if state is None else float(state.start_probability)
        if state is not None and not state.alive:
            up = 0.0
            if state.maintenance:
                broken = "off" if self.long is not None else "task"
            for first in ("first repair", "first task"):
                broken = first if first in kinds else broken
        if state is not None and (state.age > 0.0 or state.own_life):
            name = "first" if "first" in kinds else self.working[0]
            into = self._to(name)
            unseen = self.of.unseen()
            if unseen:
                found = self._to("unseen").times(unseen)
                into = into.times(1.0 - unseen).plus(found)
        else:
            into = self._new("dated" if "dated" in kinds else "life")
        into = into.times(up)
        if up < 1.0:
            into = into.plus(self._to(broken).times(1.0 - up))
        return into.plain, into.fails

    def built(self) -> Built:
        kinds = self.kinds
        sizes = [len(each.mass) for each in kinds.stages]
        part = Part(
            np.repeat(np.arange(len(sizes)), sizes),
            np.repeat(kinds.ups, sizes),
            np.concatenate([each.mass for each in kinds.stages]),
            self._start(),
            Act(*self.moves),
        )
        dates, until = self.of.dates(), None
        if self.policy == "age":
            until = np.zeros(kinds.size)
            for name in [*self.dated, "off"]:
                if name in kinds:
                    until[kinds.at[name]] = 1.0
            if not self.dated and "off" not in kinds:
                dates = None
        return Built(part, self._acts(), dates, until)


# -- the system ---------------------------------------------------------------


class System(NamedTuple):
    """Components side by side: those that have a schedule, or tests, or
    neither, and standby groups by the parts that their own chains make;
    ``alike``, ``works`` and the shared causes as ``Joint`` has them, but for
    what a cause does, by the components it names."""

    components: List[Any]
    alike: List[int]
    works: Callable[[np.ndarray], np.ndarray]
    causes: List[Tuple[float, Tuple[int, ...]]]

    @property
    def shortest(self) -> float:
        """The shortest typical life, repair or task."""
        typical = [1e300]
        for each in self.components:
            if isinstance(each, Units):
                times = each.group.life, each.group.repair
                typical += [begun(time)[0].typical for time in times]
            if isinstance(each, Component):
                typical.append(each.lives()[0].typical)
                if not each.instant:
                    typical.append(begun(each.repair)[0].typical)
        least = min(t for t in typical if t > 0.0)
        return least if least < 1e300 else 1.0

    @property
    def exact(self) -> bool:
        """Whether every life, repair and task is one stage by itself."""
        for each in self.components:
            if isinstance(each, Units):
                return False
            if not isinstance(each, Component):
                continue
            by_age = getattr(each.schedule, "policy", None) == "age"
            times = [each.model] if each.own is None else []
            times += [] if each.instant else [each.repair]
            if each.takes is not None and each.long is None:
                times.append(each.takes)
            if by_age or any(own_stages(time) is None for time in times):
                return False
            state = each.state
            if state is not None and (state.age or state.down_for):
                return False
        return True

    def longest(self) -> float:
        """Up to which time lives that nothing replaces are followed closer
        the sooner is asked about (0: none is)."""
        out = 0.0
        for each in self.components:
            if isinstance(each, Units):
                out = max(out, each.longest)
            if isinstance(each, Component):
                lives = [each.first()]
                if each.own_phases is None:
                    lives.append(each.lives()[0])
                for one in lives:
                    if one is None or one.rate or one.typical == math.inf:
                        continue
                    whole = one.typical
                    if (
                        each.schedule is not None
                        and each.schedule.times is None
                    ):
                        whole = min(whole, each.schedule.interval)
                    out = max(out, whole)
        return out

    def none_yet(self, x: np.ndarray) -> np.ndarray:
        """Whether it is sure not to have failed by each time: no component
        can have, or those that cannot, and that nothing takes down, keep it
        working by themselves."""
        struck = {i for _, members in self.causes for i in members}
        none = np.ones(np.size(x), dtype=bool)
        kept = np.zeros((np.size(x), len(self.components)), dtype=bool)
        for i, each in enumerate(self.components):
            if not isinstance(each, Component) or i in struck:
                none[:] = False
                continue
            sound = each.sound(np.ravel(x))
            none &= sound
            if each.takes is None:
                kept[:, i] = sound
        return (none | self.works(kept)).reshape(np.shape(x))


def _together(first: float, second: float) -> bool:
    """Whether two times are one instant."""
    return max(first, second) <= min(first, second) * WITHIN


class Followed:
    """The chance that a ``system`` has not failed, at a ``level``, and up to
    the ``last`` of the times where only those matter. Raise ``Unaffordable``
    if its chain is too large, or too long to follow."""

    def __init__(
        self,
        system: System,
        level: Fine,
        last: float = math.inf,
        work: Optional[Work] = None,
    ):
        self.work = Work() if work is None else work
        asked = Asked(level, level.tol * system.shortest, last)
        kept: List[Tuple[Any, Built]] = []

        def build(component) -> Built:
            if isinstance(component, Built):
                return component
            for other, built in kept:
                if other is component:
                    return built
            kept.append((component, component.build(asked)))
            return kept[-1][1]

        #: The longest of its typical lives; and whether some never end.
        lives = [
            (
                begun(each.group.life)[0]
                if isinstance(each, Units)
                else each.lives()[0]
            )
            for each in system.components
            if isinstance(each, (Units, Component))
        ]
        self.long = max(
            (life.typical for life in lives if life.typical < math.inf),
            default=0.0,
        )
        self.may_last = any(life.never > 0.0 for life in lives)
        # (Those alike are one, but for their place.)
        self.built = [build(system.components[i]) for i in system.alike]
        self.kinds = [each.until for each in self.built]
        self.cycle, self.since = self._cycle()
        causes = self._causes(system, asked)
        self.joint = Joint(
            [each.part for each in self.built],
            system.alike,
            system.works,
            causes,
            self._ahead(),
        )
        self.maps: Dict[tuple, np.ndarray] = {}
        self.cycles: List[np.ndarray] = []
        size = self.joint.size
        self.first = np.concatenate([self.joint.start, [self.joint.failed, 0]])
        self.mass = np.append(self.joint.mass, [0.0, 0.0])
        self.size = size
        self.at_start = 1.0 - self.joint.failed

    @cached_property
    def over(self) -> Over:
        """What the states become over any time between two dates."""
        gaps: Dict[float, int] = {}
        now = 0.0
        for t, _ in itertools.islice(self._dates(), _LOOKED):
            long = float(np.format_float_scientific(t - now, precision=9))
            if long > 0.0:
                gaps[long] = gaps.get(long, 0) + 1
            now = t
        often = max(gaps, key=gaps.__getitem__) if gaps else math.inf
        return Over(self.joint.generator, self.work, often)

    def _causes(self, system: System, asked: Asked) -> list:
        out = []
        for rate, struck in system.causes:
            by = {i: system.components[i] for i in struck}
            builds = {i: _Build(each, asked) for i, each in by.items()}
            covers = {
                i: 1.0 if each.inspection is None else each.inspection.coverage
                for i, each in by.items()
            }
            # One chance decides, for all that it fails, whether tests that
            # can miss a failure do.
            cuts = sorted({0.0, 1.0, *covers.values()})
            for low, high in zip(cuts[:-1], cuts[1:]):
                acts = {}
                for i, b in builds.items():
                    seen = "unseen" if covers[i] >= high else "missed"
                    acts[i] = b.struck(seen if b.hidden else None)
                out.append(((high - low) * rate, acts))
        return out

    # -- when

    def _cycle(self) -> Tuple[float, float]:
        """How often all the dates repeat together (inf: they do not, or
        there are none), and since when."""
        dates = [each.dates for each in self.built if each.dates is not None]
        since = max((each.since for each in dates), default=0.0)
        return _repeat([each.period for each in dates]), since

    def _dates(self) -> Iterator[Tuple[float, tuple]]:
        """Every date, in order, with what happens then: ``(part, act)``,
        what is planned and then what comes back, each in turn."""
        streams = [
            (
                ((t, back, i, name) for t, back, name in each.dates.each())
                if each.dates is not None
                else iter(())
            )
            for i, each in enumerate(self.built)
        ]

        def tagged(i, stream):
            for t, back, _, name in stream:
                yield t, back, i, name

        merged = heapq.merge(*(tagged(i, s) for i, s in enumerate(streams)))
        now: List[tuple] = []
        for each in merged:
            if now and not _together(now[0][0], each[0]):
                yield now[-1][0], self._in_turn(now)
                now = []
            now.append(each)
        if now:
            yield now[-1][0], self._in_turn(now)

    @staticmethod
    def _in_turn(now: List[tuple]) -> tuple:
        return tuple(
            (i, name) for _, back, i, name in sorted(now, key=lambda e: e[1:3])
        )

    def _ahead(self) -> List[List[Tuple[int, Act]]]:
        """Every kind of date that there is."""
        names: Dict[tuple, None] = {}
        if self.cycle < math.inf:
            for t, name in self._dates():
                if t > (self.since + self.cycle) * WITHIN:
                    break
                names[name] = None
        else:
            for i, each in enumerate(self.built):
                for act in each.acts:
                    names[((i, act),)] = None
        return [self._acts(name) for name in names]

    def _acts(self, name: tuple) -> List[Tuple[int, Act]]:
        return [(i, self.built[i].acts[act]) for i, act in name]

    def _at(self, rows: np.ndarray, name: tuple) -> np.ndarray:
        """``rows`` just after a date."""
        if name not in self.maps:
            self.maps[name] = self.joint.at(self._acts(name))
        self.work.more(rows.size * len(self.maps[name]))
        return rows @ self.maps[name]

    # -- in time

    def _steady(self, row: np.ndarray) -> np.ndarray:
        """``row`` with as much in its states as has not failed: what
        rounding leaves of the one or the other, whichever is less."""
        size = self.size
        left = float(row[:size] @ self.joint.mass)
        if row[size] < 0.5 and left > 0.0:
            row = row.copy()
            row[:size] *= (1.0 - row[size]) / left
        return row

    def _walk(
        self, row: np.ndarray, x: np.ndarray, before: float
    ) -> np.ndarray:
        """``row``, as it is just after the dates up to ``before``, at each of
        the times ``x`` (sorted; what happens at one has happened)."""
        out = np.empty((len(x), len(row)))
        now, done, taken = before, 0, 0
        dates = self._dates()
        for t, name in dates:
            if t <= before * WITHIN:
                continue
            before_it = int(np.searchsorted(x * WITHIN, t))
            out[done:before_it] = self._then(row, x[done:before_it] - now)
            done = max(done, before_it)
            if done == len(x):
                return out
            row = self._steady(self._at(self._then(row, [t - now])[0], name))
            now, taken = max(t, now), taken + 1
            if row[: self.size] @ self.joint.mass <= _ENDED:
                break
            if taken % 64 == 0 and not self._dated(row):
                break
            if taken > MOST_DATES:
                raise Unaffordable(
                    "Its dates do not repeat together, and there are more "
                    f"than the {MOST_DATES:,} that are followed one after "
                    "another"
                )
        out[done:] = self._then(row, x[done:] - now)
        return out

    def _then(self, row: np.ndarray, long) -> np.ndarray:
        """``row`` after each of the times ``long``, with no date between."""
        if not len(long):
            return np.empty((0, len(row)))
        out = self.over(np.tile(row, (len(long), 1)), np.asarray(long))
        return np.array([self._steady(each) for each in out])

    def _dated(self, row: np.ndarray) -> bool:
        """Whether anything is still on dates."""
        for i, each in enumerate(self.built):
            if each.dates is None:
                continue
            if each.until is None:
                return True
            on = each.until[self.joint.states[:, i]] * self.joint.mass
            if row[: self.size] @ on > _ENDED * (
                row[: self.size] @ self.joint.mass
            ):
                return True
        return False

    def _cycled(self, level: int) -> np.ndarray:
        """What ``2 ** level`` cycles make of the states, from just after the
        dates at ``since``."""
        while level >= len(self.cycles):
            if self.cycles:
                half = self.cycles[-1]
                self.work.more(half.size * len(half))
                self.cycles.append(half @ half)
                continue
            whole, now = np.eye(self.size + 2), self.since
            passing: Dict[float, np.ndarray] = {}
            for t, name in self._dates():
                if t <= self.since * WITHIN:
                    continue
                if t > (self.since + self.cycle) * WITHIN:
                    break
                # (Dates as far apart are, whatever they round to.)
                long = float(np.format_float_scientific(t - now, precision=9))
                if abs(long - (t - now)) > ROUNDED * t:
                    long = t - now
                if long not in passing:
                    passing[long] = self.over(np.eye(self.size + 2), long)
                whole = self._at(whole @ passing[long], name)
                now = t
            left = self.since + self.cycle - now
            if left > ROUNDED * now:
                whole = self.over(whole, left)
            self.cycles.append(whole)
        return self.cycles[level]

    def rows(self, x: np.ndarray) -> np.ndarray:
        """The states' chances at each of the times ``x`` (sorted), and the
        two beside them."""
        if self.cycle == math.inf:
            return self._walk(self.first, x, 0.0)
        out = np.empty((len(x), self.size + 2))
        with np.errstate(over="ignore"):
            whole = np.floor((x * WITHIN - self.since) / self.cycle)
        soon = whole < 1.0
        out[soon] = self._from_start(x[soon])
        if not soon.all():
            row = self._from_start(np.array([self.since]))[0]
            gone = 0.0
            for k in np.unique(whole[~soon]):
                row = self._after(row, k - gone)
                gone = k
                at = whole == k
                out[at] = self._walk(
                    row,
                    np.maximum(x[at] - k * self.cycle, self.since),
                    self.since,
                )
        return out

    def _from_start(self, x: np.ndarray) -> np.ndarray:
        row = self.first
        now = next(self._dates(), (math.inf, ()))
        if now[0] == 0.0:  # (due now, and not done yet)
            row = self._at(row, now[1])
        return self._walk(row, x, 0.0)

    def _per_cycle(self, row: np.ndarray, now: np.ndarray) -> float:
        """The share of what has not failed that fails from ``row`` to
        ``now``."""
        size = self.size
        left = max(float(row[:size] @ self.joint.mass), 0.0)
        return (now[size] - row[size]) / left if left > 0.0 else 1.0

    @staticmethod
    def _rate(share: float, level: int) -> float:
        """How fast a ``share`` that fails in ``2 ** level`` cycles does, a
        cycle."""
        if not share < 1.0:
            return math.inf
        return -math.log1p(-share) * 2.0**-level

    def _same(self, row: np.ndarray, now: np.ndarray) -> bool:
        """Whether the shares of the states are those they were."""
        size = self.size
        one, other = (
            each[:size] / max(float(each[:size] @ self.joint.mass), 1e-300)
            for each in (row, now)
        )
        off = np.abs(one - other).max()
        return bool(off <= _SETTLED * np.abs(other).max())

    def _after(self, row: np.ndarray, cycles: float) -> np.ndarray:
        """``row`` so many cycles later: once the shares of the states no
        longer change, as much of it as is left after each."""
        size, level, rate = self.size, 0, math.inf
        while cycles:
            if row[:size] @ self.joint.mass <= _ENDED:
                break
            now = self._steady(row @ self._cycled(level))
            share = self._per_cycle(row, now)
            each = self._rate(share, level)
            if (
                self._same(row, now)
                and each < math.inf
                and abs(each - rate) <= 1e-7 * each
            ):
                if each <= 0.0:
                    out = row.copy()
                    out[size + 1] += (now - row)[size + 1] * cycles
                    return out
                kept = math.exp(cycles * math.log1p(-share))
                gone = (
                    1.0 - kept
                    if kept < 0.5
                    else -math.expm1(cycles * math.log1p(-share))
                )
                left = float(row[:size] @ self.joint.mass)
                out = row.copy()
                out[:size] = now[:size] * (
                    left * kept / float(now[:size] @ self.joint.mass)
                )
                out[size] += left * gone
                out[size + 1] += (now - row)[size + 1] * gone / share
                return out
            rate = each
            if cycles % 2.0:
                row = now
            cycles = np.floor(cycles / 2.0)
            level += 1
        return row

    # -- the answers

    def chances(self, x: np.ndarray, to_end: bool = False) -> np.ndarray:
        """The chance of no failure by each time, and that of one, each
        worked out as itself."""
        flat = np.ravel(np.asarray(x, dtype=float))
        order = np.argsort(flat, kind="stable")
        there = np.isfinite(flat[order])
        out = np.zeros((2, flat.size))
        out[1] = 1.0  # (What is asked at inf has ended, or never does.)
        rows = self.rows(flat[order][there])
        left = rows[:, : self.size] @ self.joint.mass
        gone = rows[:, self.size]
        few = gone < 0.5
        at = order[there]
        out[0, at] = np.where(few, 1.0 - gone, left)
        out[1, at] = np.where(few, gone, 1.0 - left)
        return out.reshape(2, *np.shape(x))

    def mean(self) -> float:
        """The mean time to the failure: inf if it may never come."""
        size, mass = self.size, self.joint.mass
        if self.at_start <= 0.0:
            return 0.0
        if self.cycle == math.inf:
            row, step = self._on_no_dates()
        else:
            row, step = self._from_start(np.array([self.since]))[0], None
        rate = math.inf
        for level in range(200):
            left = float(row[:size] @ mass)
            if left <= _ENDED:
                return float(row[size + 1])
            if step is None:
                now = row @ self._cycled(level)
            else:
                now = self._then(row, [step * 2.0**level])[0]
            now = self._steady(now)
            share = self._per_cycle(row, now)
            each = self._rate(share, level)
            if self._same(row, now) and (
                each <= _NEVER or abs(each - rate) <= 1e-7 * each
            ):
                if each <= _NEVER:
                    if self.may_last or not self._fails():
                        return math.inf
                    raise Unaffordable(
                        "It fails too seldom to be told from one that never "
                        "does"
                    )
                return float(row[size + 1] + (now - row)[size + 1] / share)
            row, rate = now, each
        raise Unaffordable("Its states do not settle")

    def _fails(self) -> bool:
        """Whether the system ever fails."""
        ways = [self.joint.generator, *self.maps.values()]
        return any(np.any(way[: self.size, self.size]) for way in ways)

    def _on_no_dates(self) -> Tuple[np.ndarray, float]:
        """The states' chances once nothing is on dates any more, and a time
        to follow them by."""
        now = max(self.since, self.over.span, self.long)
        for each in self.built:
            if each.dates is not None and each.until is None:
                if each.dates.period < math.inf:
                    raise Unaffordable(
                        "Its dates do not repeat together, so its mean time "
                        "to a failure has no end to follow them to"
                    )
        while True:
            row = self._from_start(np.array([now]))[0]
            if not self._dated(row) or not self._more(now):
                return row, now
            now *= 2.0

    def _more(self, now: float) -> bool:
        """Whether there is a date after ``now``."""
        return any(t > now * WITHIN for t, _ in _first_of(self._dates(), now))


def _first_of(dates, now: float):
    """The first of the ``dates`` after ``now``, if there is one."""
    for each in dates:
        if each[0] > now * WITHIN:
            yield each
            return


# -- of a diagram -------------------------------------------------------------


def on_dates(rbd) -> bool:
    """Whether a component of the diagram has tests, or planned work, at an
    interval."""
    return bool(rbd._preventive or rbd._inspection)


def groups_that_wear(rbd) -> bool:
    """Whether the diagram has a standby group whose units are not
    exponential, or a group that shocks fail (``Shocks``) of members that are
    not."""
    from repyability.rbd import _long_run

    return any(
        _long_run._standby_by_cycle(rbd, node) for node in rbd._standby
    ) or any(
        isinstance(group.model, Shocks)
        and any(
            _constant_rate(rbd.components[m].reliability) is None
            or not _repair_rate(rbd.components[m].time_to_replace)
            for m in group.members
            if m not in rbd._standby
        )
        for group in rbd.ccf_groups
    )


def followed(rbd) -> bool:
    """Whether the diagram's first failure is worked out here."""
    return on_dates(rbd) or groups_that_wear(rbd)


def _says(rbd) -> str:
    """How a refusal begins."""
    what = "tests or planned replacements"
    if not on_dates(rbd):
        what = "a group of units that wear"
    return f"The exact values, beside {what}, do not "


def require(rbd) -> None:
    """Raise if the first failure of a diagram with tests or planned work is
    not worked out: for what a component has, or how large its chain is at
    the second of the levels, as two have to agree."""
    from repyability.rbd import _crews, _requirements
    from repyability.rbd._first_failure import _refuse

    says = _says(rbd)
    if rbd._maintenance:
        _refuse(
            says
            + "cover maintenance groups, which stop their members together"
        )
    if rbd._shutdowns:
        _refuse(says + "cover shutdowns, which hold components off line")
    if rbd.dependencies:
        _refuse(says + "cover dependencies between components")
    if rbd._crews_couple():
        _refuse(says + "cover repairs that wait for a crew")
    if any(delay is not None for delay in _crews._delays(rbd)):
        _refuse(says + "cover a delay before a repair crew comes (crew_delay)")
    members = {m for group in rbd.ccf_groups for m in group.members}
    split = {
        member
        for group in rbd.ccf_groups
        if not isinstance(group.model, Shocks)
        for member in group.members
    }
    for node, component in rbd.components.items():
        for table, what in (
            (rbd._imperfect, "imperfect repair"),
            (rbd._restoring, "maintenance that restores a unit partly"),
            (rbd._upgrades, "an upgrade"),
        ):
            if node in table:
                _refuse(says + f"cover {what}, which component {node!r} has")
        _requirements._require_reliabilities(rbd, node)
        if node in rbd._standby:
            _standby_fits(rbd, node, members)
            continue
        for each in (rbd._preventive.get(node), rbd._inspection.get(node)):
            if each is not None:
                _schedule_fits(rbd, node, each, says)
        work = rbd._preventive.get(node) or rbd._inspection.get(node)
        for what, model in (
            ("life", component.reliability),
            ("repair times", component.time_to_replace),
            ("planned work", getattr(work, "duration", None)),
        ):
            if model is not None and not callable(getattr(model, "ff", None)):
                _refuse(
                    f"The {what} of component {node!r} have no distribution "
                    "function (ff) to follow them over time by"
                )
        if node in split and _constant_rate(component.reliability) is None:
            _refuse(
                "The exact values cover a common-cause group that splits its "
                "members' failure rate only of members with exponential "
                f"lives, which that of member {node!r} is not"
            )


def _standby_fits(rbd, node, members) -> None:
    from repyability.rbd import _long_run, _standby_stages
    from repyability.rbd._first_failure import _refuse

    what = rbd._standby[node].what
    if _long_run._standby_by_cycle(rbd, node):
        why = _standby_stages.why_not(rbd, node)
        if why is not None:
            _refuse(
                f"The first failure of {what}, component {node!r}, is that of "
                f"a chain of its units' lives and repairs in stages, and {why}"
            )
    if node in members:
        _refuse(
            "The exact values do not cover a standby group in a common-cause "
            f"group, as component {node!r} is"
        )


def _schedule_fits(rbd, node, each, says: str) -> None:
    from repyability.rbd._first_failure import _refuse

    policy = getattr(each, "policy", "block")
    if policy not in ("age", "block"):
        what = {"condition": "on condition"}.get(policy, "by a policy")
        _refuse(
            says + f"cover replacement {what}, which component {node!r} has"
        )
    if each.shutdown is not None:
        _refuse(
            says + f"cover work done at a shutdown, as that of component "
            f"{node!r} is"
        )
    if each.clock is not None:
        _refuse(
            says + "cover work counted in operating time on a duty plan, as "
            f"that of component {node!r} is"
        )
    long = fixed(each.duration)
    if long is not None and long >= each.interval and policy != "age":
        _refuse(
            says + "cover planned work that takes as long as the time between "
            f"two of its dates, as that of component {node!r} does"
        )


def _log_lasts(over: Callable, left: Callable) -> Callable:
    """The log of the chance that a time lasts, of the chances that it is
    ``over`` by then and that it is ``left``: of whichever is small."""

    def log(x: np.ndarray) -> np.ndarray:
        gone = over(x)
        with np.errstate(divide="ignore"):
            return np.where(gone < 0.5, np.log1p(-gone), np.log(left(x)))

    return log


class _Alone:
    """A component that fails the system by itself, whose planned work takes
    no time: up from each of its dates, as new, until it fails."""

    def __init__(self, component: Component):
        self.component, state = component, component.state
        #: The log of the chance that a new life lasts to an age.
        self.new: Callable = _log_lasts(
            partial(_cdf_values, component.model),
            partial(_sf_values, component.model.sf),
        )
        if component.own is not None:
            of_own = at_rate(component.own)
            self.new = _log_lasts(of_own.over, of_own.left)
        first = component.first()
        #: The first one's, and the chance that it is up at the start.
        self.first = (
            self.new if first is None else _log_lasts(first.over, first.left)
        )
        self.up = 1.0 - component.unseen()
        if state is not None:
            self.up *= state.start_probability if state.alive else 0.0
        self.dates: Optional[Dates] = None
        if component.schedule is not None:
            self.dates = component.dates()

    def chances(self, x: np.ndarray) -> np.ndarray:
        """The chance of no failure by each time, and that of one."""
        new, up, first, dates = self.new, self.up, self.first, self.dates
        flat = np.ravel(x)
        latest = flat[np.isfinite(flat)].max(initial=0.0)
        starts, kept = [0.0], [math.log(up) if up else -math.inf]
        for t, _, _ in dates.each() if dates is not None else ():
            if t > latest * WITHIN:
                break
            over = first if len(starts) == 1 else new
            kept.append(kept[-1] + float(over(np.array([t - starts[-1]]))[0]))
            starts.append(t)
            if len(starts) > MOST_DATES:
                raise Unaffordable(
                    "It has more planned replacements by then than the "
                    f"{MOST_DATES:,} that are followed"
                )
        begins = np.array(starts)
        which = np.searchsorted(begins, flat * WITHIN, side="right") - 1
        since = np.maximum(flat - begins[which], 0.0)
        last = np.where(which == 0, first(since), new(since))
        total = np.array(kept)[which] + last
        return np.stack([np.exp(total), -np.expm1(total)]).reshape(
            2, *np.shape(x)
        )


def _until(dates: Dates, last: float) -> Iterator[float]:
    """The dates up to the ``last``."""
    for t, _, _ in dates.each():
        if t > last:
            return
        yield t


class Units(NamedTuple):
    """A standby group (or units that share a load) that is not exponential:
    a part whose states are its units', in stages (``_standby_stages``)."""

    group: Any

    def build(self, asked: "Asked") -> Built:
        from repyability.rbd import _standby_stages

        chain = _standby_stages.Staged(self.group, asked.level, asked.last)
        return Built(_standby_stages.part(chain), {}, None, None)

    @property
    def longest(self) -> float:
        """Up to which time its lives are followed closer the sooner is asked
        about."""
        time = begun(self.group.life)[0]
        own = own_stages(self.group.life) is not None
        return 0.0 if own or time.typical == math.inf else time.typical


def _of_chain(chain, first: np.ndarray) -> Built:
    """A standby group, or a Markov component, as a part: each state of its
    own ``chain`` a kind, from the chances ``first``."""
    from scipy import sparse

    rates = sparse.csr_matrix(chain.generator).toarray()
    up = np.asarray(chain.up, dtype=bool)
    falls = np.multiply.outer(up, ~up)
    part = Part(
        np.arange(len(up)),
        up,
        np.ones(len(up)),
        (np.asarray(first, dtype=float), np.zeros(len(up))),
        Act(np.where(falls, 0.0, rates), np.where(falls, rates, 0.0)),
    )
    return Built(part, {}, None, None)


def _alike(rbd, nodes: list, alike: List[int]) -> List[int]:
    """``alike`` (``_first_failure.alike_to``) of those with the same tests and
    planned work too."""
    from repyability.rbd.non_repairable_rbd import NonRepairableRBD

    def same(a, b) -> bool:
        for table in (rbd._preventive, rbd._inspection):
            one, other = table.get(a), table.get(b)
            if (one is None) != (other is None):
                return False
            if one is None:
                continue
            if one._replace(duration=None) != other._replace(duration=None):
                return False
            takes = one.duration, other.duration
            if (takes[0] is None) != (takes[1] is None) or (
                takes[0] is not None
                and not NonRepairableRBD._same_model(*takes)
            ):
                return False
        return True

    out: List[int] = []
    for i, first in enumerate(alike):
        own = [j for j in range(i) if alike[j] == first and out[j] == j]
        out.append(next((j for j in own if same(nodes[j], nodes[i])), i))
    return out


def _repeat(periods: List[float]) -> float:
    """After how long dates of these periods repeat together, once those that
    come to an end (of a period without one) have (inf: they do not)."""
    each = sorted({p for p in periods if p < math.inf}, reverse=True)
    if not each:
        return math.inf
    for k in range(1, _CYCLES + 1):
        whole = k * each[0]
        times = [whole / period for period in each]
        if all(abs(n - round(n)) <= 1e-12 * n for n in times):
            return whole
    return math.inf


class Factors:
    """The first failure of a diagram with tests or planned work: its
    components that fail it alone, and the rest of its structure's series
    factors, each by its chain (``Followed``), at a level. Planned work that
    takes time ties them all: what fails while the system is off line for
    another is no failure of the system."""

    def __init__(self, rbd, states: dict):
        from repyability.rbd import _first_failure

        alone, modules = _first_failure._modules(rbd)
        each = {
            node: self._component(rbd, node, states.get(node))
            for node in rbd.components
        }
        if any(
            isinstance(one, Component) and one.takes is not None
            for one in each.values()
        ):
            nodes = {node for one in [alone, *modules] for node in one}
            alone, modules = [], [[n for n in rbd.components if n in nodes]]
        self.alone = [_Alone(each[node]) for node in alone]
        self.systems = [
            self._system(rbd, module, states, each)
            for module in modules
            if module
        ]
        #: Whether they are followed at a level; and up to which time closer
        #: the sooner is asked about (see ``System.longest``).
        self.runs = [s for s in self.systems if not s.exact]
        self.longest = max((s.longest() for s in self.runs), default=0.0)
        grouped = any(isinstance(one, Units) for one in each.values())
        self.levels = GROUPED if grouped else LEVELS
        self.work = Work()
        #: (So many halvings of the longest are taken together.)
        self.halvings = 2
        self.chains: List[Followed] = []

    @staticmethod
    def _component(rbd, node, state) -> Any:
        from repyability.rbd import (
            _ccf_groups,
            _first_failure,
            _long_run,
            _standby_stages,
        )

        if node in rbd._standby:
            if _long_run._standby_by_cycle(rbd, node):
                return Units(_standby_stages.group_of(rbd, node))
            chain, first = _first_failure._group(rbd, node, state)
            return _of_chain(chain, first)
        component = rbd.components[node]
        return Component(
            node,
            component.reliability,
            _ccf_groups._own_rate(rbd, node),
            component.time_to_replace,
            _repair_rate(component.time_to_replace) == math.inf,
            rbd._preventive.get(node),
            rbd._inspection.get(node),
            state,
        )

    @staticmethod
    def _system(rbd, module: list, states: dict, each: dict) -> System:
        from repyability.rbd import _ccf_groups, _first_failure

        structure = rbd._decomposition()
        place = {node: i for i, node in enumerate(module)}

        def works(up: np.ndarray) -> np.ndarray:
            # The other components are taken as up.
            at = {
                node: (
                    up[:, place[node]].astype(float)
                    if node in place
                    else np.ones(len(up))
                )
                for node in structure.nodes
            }
            return structure.probabilities(at, shape=(len(up),))[0] > 0.5

        # (Members that the system does not need are left out: with a group
        # all that it needs is one module.)
        struck = [
            (
                cause.rate,
                tuple(sorted(place[m] for m in cause.struck if m in place)),
            )
            for cause in (
                _ccf_groups._shared_causes(rbd) if rbd.ccf_groups else ()
            )
        ]
        causes = [(rate, members) for rate, members in struck if members]
        return System(
            [each[node] for node in module],
            _alike(rbd, module, _first_failure.alike_to(rbd, module, states)),
            works,
            causes,
        )

    def at(self, level: Fine, last: float = math.inf) -> "Factors":
        """These, each chain at a ``level``, for times up to the ``last``."""
        out = object.__new__(Factors)
        out.__dict__.update(self.__dict__)
        out.chains = [
            Followed(s, self.levels[-1] if s.exact else level, last, self.work)
            for s in self.systems
        ]
        return out

    def chances(self, x: np.ndarray, to_end: bool = False) -> np.ndarray:
        """The chance of no failure by each time, and that of one, each
        worked out as itself."""
        x = np.asarray(x, dtype=float)
        lasts, gone = np.ones(x.shape), np.zeros(x.shape)
        # (No stages say that a guaranteed life has none failed in it.)
        none = [np.zeros(x.shape, dtype=bool) for _ in self.alone]
        none += [system.none_yet(x) for system in self.systems]
        factors: List[Any] = [*self.alone, *self.chains]
        for each, yet in zip(factors, none):
            left, failed = np.ones(x.shape), np.zeros(x.shape)
            if not yet.all():
                left[~yet], failed[~yet] = each.chances(x[~yet])
            gone = gone + lasts * failed
            lasts = lasts * left
        return np.stack([lasts, gone])

    def off(self, x: np.ndarray, lasts: np.ndarray) -> np.ndarray:
        """How far off a small chance of no failure is known to be."""
        return np.zeros(np.shape(x))

    def mean(self) -> float:
        """The mean time to the failure."""
        if not self.alone and len(self.chains) == 1:
            return self.chains[0].mean()
        return self._summed()

    def _unreplaced(self) -> List[Tuple[float, Time]]:
        """The lives that no planned work replaces, each with when it starts
        at the latest: at the start, or at the last of the unit's dates if
        they come to an end."""
        parts = [one.component for one in self.alone]
        parts += [one for system in self.systems for one in system.components]
        out: List[Tuple[float, Time]] = []
        for one in parts:
            if isinstance(one, Units):
                out.append((0.0, begun(one.group.life)[0]))
            if not isinstance(one, Component):
                continue
            if one.schedule is None:
                first = one.first()
                out += [] if first is None else [(0.0, first)]
                out.append((0.0, one.lives()[0]))
                continue
            dates = one.dates()
            if dates is not None and dates.period == math.inf:
                out.append((dates.since, one.lives()[0]))
        return out

    def _may_last(self, lives: List[Tuple[float, Time]]) -> bool:
        """Whether it may never fail."""
        return any(life.never > 0.0 for _, life in lives) or any(
            chain.may_last for chain in self.chains
        )

    def _summed(self) -> float:
        """The mean where several factors fail the system, from the chance
        that none has: over one cycle of their dates after another, until as
        large a share of it goes in each."""
        dates = [one.dates for one in self.alone]
        dates += [one.dates for chain in self.chains for one in chain.built]
        every = [each for each in dates if each is not None]
        cycle = _repeat([each.period for each in every])
        since = max((each.since for each in every), default=0.0)
        # A life that nothing replaces is as likely to end in one cycle as in
        # the last only if these are not short beside it, or beside the
        # system's own.
        lives = self._unreplaced()
        bends = [
            after + float(b) for after, life in lives for b in life.breaks
        ]
        since = max([since, *bends])
        long = max(
            (
                after + life.typical
                for after, life in lives
                if life.typical < math.inf
            ),
            default=0,
        )
        if cycle == math.inf and all(e.period == math.inf for e in every):
            cycle = max([long, since, *(c.long for c in self.chains)]) or 1.0
        while (
            cycle < long and self.chances(np.array([since + cycle]))[1] < 0.5
        ):
            cycle += cycle
        if cycle == math.inf:
            raise Unaffordable(
                "The dates of its components do not repeat together, so its "
                "mean time to a failure has no end to follow them to"
            )
        cuts = {
            t for each in every for t in _until(each, (since + cycle) * WITHIN)
        }
        cuts.update(bends)
        if len(cuts) > MOST_DATES:
            raise Unaffordable(
                "Its mean time to a failure takes too many dates"
            )
        whole = np.unique([0.0, *cuts, since, since + cycle])
        first = whole[whole <= since]
        again = whole[whole >= since] - since
        total, rate = 0.0, math.inf

        def lasts(t: np.ndarray) -> np.ndarray:
            return self.chances(t)[0]

        if len(first) > 1:
            total = _integrate(lasts, first, _SUMMED)
        for k in range(MOST_CYCLES):
            start = since + k * cycle
            left, gone = self.chances(np.array([start, start + cycle]))
            if left[0] <= _ENDED:
                return total
            own = _integrate(lasts, start + again, _SUMMED)
            lost = (gone[1] - gone[0]) if gone[1] < 0.5 else left[0] - left[1]
            share = lost / left[0]
            if share <= _NEVER and k:
                if share == 0.0 or self._may_last(lives):
                    return math.inf
                raise Unaffordable(
                    "It fails too seldom to be told from one that never does"
                )
            settled = k > 1 and abs(share - rate) <= 1e-7 * share
            if settled or own <= 1e-9 * share * total:
                return total + own / share
            total, rate = total + own, share
        raise Unaffordable("Its mean time to a failure takes too many dates")


def check_states(rbd, states: dict) -> None:
    """Raise if the chain does not start from a component's state."""
    from repyability.rbd._first_failure import _refuse

    says = _says(rbd)
    for node, state in states.items():
        if state.stationary:
            _refuse(
                says + "start from the long-run state, as component "
                f"{node!r} would"
            )
        if state.due_in is not None:
            _refuse(
                says + "take a planned replacement that has been moved (the "
                f"due_in of component {node!r})"
            )
        tested = node in rbd._inspection and state.alive and state.age > 0.0
        if tested and any(node in group.members for group in rbd.ccf_groups):
            _refuse(
                says + "take the age of a tested component in a common-cause "
                f"group, as {node!r} is: one of its causes may have struck "
                "since its last test"
            )


def require_sizes(rbd) -> None:
    """Raise if the diagram's chains are too large (see ``require``)."""
    from repyability.rbd._first_failure import _refuse

    try:
        factors = Factors(rbd, {})
        for system in factors.systems:
            Followed(system, factors.levels[1])
    except Unaffordable as error:
        _refuse(f"The first failure: {error}")


def settled(rbd) -> bool:
    """Whether the values cannot be refused once asked for: every chain is
    exact, or there is none, and the dates repeat together."""
    factors = Factors(rbd, {})
    every = [each.dates for each in factors.alone]
    every += [
        each.dates()
        for system in factors.systems
        for each in system.components
        if isinstance(each, Component)
    ]
    periods = [each.period for each in every if each is not None]
    endless = [period for period in periods if period < math.inf]
    return not factors.runs and (not endless or _repeat(periods) < math.inf)
