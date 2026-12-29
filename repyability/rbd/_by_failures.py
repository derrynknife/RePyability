"""Groups of units worked out by when each of them has failed.

Several units run at once, each at an age that follows from when those before
it failed and from nothing else: units that share a load, which age faster
the fewer are left, and units on standby, where each failure calls on the next
spare. Given the times of the failures, ``u1 < u2 < ... < t``, the units'
lives are independent. So the density of the group's failing at ``t`` is an
integral over the times of the failures before, of a sum over which unit fails
at which of them: of products of the units' densities, at the ages that they
have come to, and of their chances of lasting (proven in Lean,
``docs/proofs/lean``, ``ByFailures``). Nothing is taken from anything else, so
that a small density keeps its digits, and that it adds up to 1 over all times
is a check of the whole.

The sum over who fails when is taken a unit at a time, over the sets of the
failures that the units before have accounted for (:func:`with_unit`): of
``r`` failures there are ``2^r``, and not the ``r!`` orders.

The integral is Gauss's rule in as many dimensions as there are failures
before the last, whose points go where the density is
(``_by_failures_places``): the last failure but one is placed given the last,
the one before given that, each by its own share of the density, worked out
roughly first. How roughly makes no difference to what the integral is, only
to how many points it takes; and points are added until it stands still.

No such rule follows a density that starts all at once, and two things about
it are known beforehand:

- Before a guaranteed period is over a unit does not fail. Each failure that
  is such a unit's own is taken apart from the others (:class:`Case`), so that
  the ages that it cannot fail before bound the integral rather than lie
  within it; and where what bounds a failure changes, the integral over the
  next is cut in two (:meth:`Case._cuts`).
- A life starts to end as a power of the time, which may be a small one. The
  points go to either end of where a failure may be by that power
  (:class:`Room`), and a unit's age since it may fail is worked out as itself,
  not as what is left of its age (:meth:`Case.since`).

The density over time is followed, and added up, by ``_by_failures_curve``.
"""

import functools
import itertools
import math
from typing import (
    Dict,
    Iterable,
    Iterator,
    List,
    NamedTuple,
    Sequence,
    Tuple,
    Union,
)

import numpy as np

from ._by_failures_curve import Curve
from ._by_failures_places import NONE, Places, Points, Room, Within
from ._dependent_lifetimes import TabulatedLife
from ._tabulated import INSTANT, Tabulated, tabulated_life

#: A unit's life is read off tables of this many ages, evenly apart in their
#: logs, between those by which so little of it has ended or is left.
_AGES, _LITTLE = 2**17 + 1, 1e-24
#: How many of the ages that these are looked for among go to each cell of the
#: life's own table.
_WITHIN = 64
#: The least power of the time that a life is taken to start to end as.
_LEAST_POWER = 0.02
#: How closely the last two answers come to agree, as a part of the density,
#: by how many dimensions there are; and a part of it that need not come to
#: agree at all; and how far off the density times the time may be, however
#: small.
_AGREE, _NO_MATTER, _NIL = (0.0, 5e-5, 5e-5, 2e-4, 5e-4, 5e-4), 1e-6, 1e-18
#: The most points that are worked out at once: as many as are quickly read.
_MANY = 8_000
#: The most work that it takes on, some ten minutes: in ways of failing with
#: four failures after 0, for each unit.
_MOST_WORK = 5_000.0
#: What is next to nothing beside the chances told.
_TOLD = 1e-19

#: Of a unit whose failures are taken together with the others', and of one
#: whose own failure comes after those that are looked at.
ANY, LATER = -1, 99
#: Which failure is a unit's own: ANY, LATER, which after 0 (from 0 on), or
#: None (it does not fail). A spare's comes with the call it answers; or it is
#: the failure that it is called on at, and it was lost before that as it
#: waited.
Which = Union[int, Tuple[int, int], None]
Own = Dict[int, Which]
#: How far past the ages from which they may fail some units are when they do.
Since = Dict[int, np.ndarray]
#: What the units that have been looked at came to: which of the failures after
#: 0 are theirs (a bit to each), how many of them were dead at 0, and how
#: likely that is (a number to a point).
Sets = Dict[Tuple[int, int], np.ndarray]


def may_end_from(life: Tabulated) -> float:
    """The age before which a unit does not end, but at 0: the last break of
    its life before which it does not."""
    before = life.at(life.breaks * (1.0 - 8.0 * INSTANT))[0]
    # (Before the first of them it does not, whatever rounding makes of it: a
    # life that would end before 0 is known to the last digit of its chance.)
    before[0] = 0.0
    return float(life.breaks[before <= _LITTLE].max())


class Ages:
    """What a unit's life comes to at an age, read off tables."""

    def __init__(self, life: Tabulated):
        #: The chances that it is dead on arrival, and that it never ends;
        #: and whether it may end after 0.
        self.now, self.never = life.now, 1.0 - life.ever
        self.ends = life.ever > life.now
        #: The age before which it does not end, but at 0.
        self.begins = may_end_from(life)
        after = life.times[life.times > self.begins] - self.begins
        after = np.log(after[after > 1e-10 * self.begins])
        # (Within the life's own cells too: a chance that is next to none by
        # the end of one of them may not be at its start.)
        places = np.arange(max(1, _WITHIN * (len(after) - 1) + 1)) / _WITHIN
        after = np.exp(np.interp(places, np.arange(len(after)), after))
        by, later = life.at(self.begins + after)
        some = after[(by > _LITTLE) & (later > _LITTLE + 8.0 * life.least[1])]
        if len(some) < 2:  # it never ends, but at 0
            some = np.array([1.0, np.e])
        self._first = math.log(some[0])
        self._apart = (math.log(some[-1]) - self._first) / (_AGES - 1)
        ages = self.begins + np.exp(
            self._first + self._apart * np.arange(_AGES)
        )
        ended, lasts = life.ever * life.at(ages)
        lasts += self.never
        rows = np.stack((life.density(ages), lasts, ended))
        self._logs = np.log(np.maximum(rows, NONE))
        self._whole = lasts[0] + ended[0]
        #: The power of the time that it starts to end as, over the first of
        #: the cells and over more of them (at most 1, for a density that
        #: starts without bound).
        self._power = (self._logs[2, 1] - self._logs[2, 0]) / self._apart
        # (By the density, where that is given: a chance that is less than the
        # last digit of the one at 0 is not told.)
        row = 0 if life.given else 2
        power = (self._logs[row, 200] - self._logs[row, 0]) / 200.0
        power = power / self._apart + (row == 0)
        self.power = 1.0
        if self._logs[row, 0] > np.log(NONE) / 2.0:
            self.power = float(np.clip(power, _LEAST_POWER, 1.0))

    def __call__(self, age, rows: Tuple[int, ...], since=None) -> list:
        """At each ``age``, the density of its end (row 0), the chance that
        it ends later (1), and that it has ended, after 0 (2); ``since`` is
        the age less that before which it does not end, where that is
        known."""
        if since is None:
            since = age - self.begins if self.begins else age
        place = np.log(np.maximum(since, NONE))
        place -= self._first
        place /= self._apart
        cell = np.minimum(np.maximum(place, 0.0), _AGES - 2.0).astype(np.int64)
        place -= cell
        early = place < 0.0
        some = bool(early.any())
        out = []
        for row in rows:
            logs = self._logs[row]
            low = logs[cell]
            value = np.exp(low + place * (logs[cell + 1] - low))
            if some and row == 1:
                # Before the first of them it has ended by a power of the
                # time, and lasts but for that.
                ended = np.exp(
                    self._logs[2, 0] + place * self._apart * self._power
                )
                ended = np.where(since > 0.0, ended, 0.0)
                value = np.where(early, self._whole - ended, value)
            elif some:
                value = np.where(since > 0.0, value, 0.0)
            out.append(value)
        return out


def with_unit(sets: Sets, lasts, ends: Sequence, dead: float = 0.0) -> Sets:
    """The ``sets`` with one unit more: it ``lasts``, or its end is one of the
    failures (``ends``, the density of its ending then), or it is ``dead``
    from the start: a chance each, or None."""
    out: Sets = {}
    for (failures, n), value in sets.items():
        ways = [((failures, n), lasts), ((failures, n + 1), dead or None)]
        ways += [
            ((failures | 1 << at, n), dense)
            for at, dense in enumerate(ends)
            if not failures >> at & 1
        ]
        for key, chance in ways:
            if chance is not None:
                more = value * chance
                out[key] = out[key] + more if key in out else more
    return out


class ByFailuresSurvival(TabulatedLife):
    """Numerical lifetime distribution of a group of units, by when each of
    them fails (see the module's text).

    A subclass says how the units follow one another."""

    how = "when each of its units that has failed did, integrated over"
    #: The most failures, before the one that it fails at, that it takes.
    most = Points.most
    #: The units' models, and how many of them it needs.
    models: List
    _k: int

    # What a subclass gives.

    @functools.cached_property
    def powers(self) -> Tuple[float, float]:
        """The least powers of the time that the lives of units with no
        guaranteed period start to end as: of those in service from 0, and of
        those put in at a failure."""
        raise NotImplementedError

    @functools.cached_property
    def times(self) -> np.ndarray:
        """Times between which all that may happen after 0 does."""
        raise NotImplementedError

    @functools.cached_property
    def dead_at_once(self) -> float:
        """The chance that it fails at 0."""
        raise NotImplementedError

    @functools.cached_property
    def _never(self) -> Tuple[float, bool]:
        """The chance that it never fails, and whether that has settled."""
        raise NotImplementedError

    def paces(self, unit: int, own: Which, dead: int, count: int) -> list:
        """How fast a ``unit`` ages before each of so many failures after 0,
        with so many ``dead`` at 0, if its ``own`` failure is one of them."""
        raise NotImplementedError

    def _changes(self, then: str) -> Sequence[int]:
        """How many failures there may be, at 0 and after, that it goes on
        from."""
        raise NotImplementedError

    def _own_failures(
        self, dead: int, count: int, changes: int, then: str
    ) -> Iterator[Tuple[Own, float]]:
        """The ways that the failures may be those of the units with
        guaranteed periods, and how many ways each stands for."""
        raise NotImplementedError

    def sums(
        self,
        gaps: List[np.ndarray],
        dead: int,
        own: Own,
        then: str,
        units: Sequence,
        since: Since,
    ) -> np.ndarray:
        """The density of its failures' coming at some times: the first
        ``gaps[0]`` after 0, and each of the others so long after the one
        before, with ``dead`` more at 0. ``then`` says what follows the last
        of them: the group fails (``"fails"``), nothing fails again
        (``"lasts"``), or anything (``"any"``)."""
        raise NotImplementedError

    # What follows from it.

    @functools.cached_property
    def _lives(self) -> List[Tabulated]:
        return [tabulated_life(model) for model in self.models]

    @functools.cached_property
    def units(self) -> List[Ages]:
        read = {id(life): Ages(life) for life in self._lives}
        return [read[id(life)] for life in self._lives]

    @property
    def never_fails(self) -> float:  # type: ignore[override]
        return self._never[0]

    @functools.cached_property
    def _curve(self) -> Curve:
        return Curve(self)

    @functools.cached_property
    def _fails_later(self) -> bool:
        """Whether it may fail after 0."""
        return any(True for _ in self._parts("fails"))

    def _ends(self) -> Tabulated:
        rest, now = [life.settled for life in self._lives], self.dead_at_once
        if not self._fails_later:
            life = Tabulated(
                lambda t: np.outer([now, 0.0, 0.0, 0.0], np.ones(len(t))),
                [0.0],
                1.0,
                2.0,
                now,
            )
            life.settled &= all(rest)
            return life
        curve = self._curve
        breaks, low = self.breaks("fails"), curve.low
        if now > 0.0:
            # What is dead on arrival is at 0, however late the next failure:
            # the table is to start before that.
            breaks = np.unique(np.append(0.0, breaks))
            low = min([low, *(breaks[1:2] / 2.0)])
        life = Tabulated(
            curve.chances,
            breaks,
            low,
            curve.high,
            1.0 - curve.never,
            (_TOLD, _TOLD),
        )
        life.settled &= curve.settled and self._never[1] and all(rest)
        return life

    def breaks(self, then: str) -> np.ndarray:
        """The times at which some way of failing (or of coming to ``then``)
        is first possible: the density bends there."""
        return apart(case.earliest[-1] for case, _ in self._parts(then))

    def settled(self, t, then: str = "fails") -> Tuple[np.ndarray, np.ndarray]:
        """The density at some times (a row to each stretch of them), each of
        its parts at more and more points until it stands still, a row at a
        time; and by how much the last two answers were apart."""
        parts = self._parts(then)
        before = [self._part(part, t, Points(0), then) for part in parts]
        whole = np.sum(before, axis=0) if parts else np.zeros(t.shape)
        out, off = np.zeros(t.shape), np.zeros(t.shape)
        for part, value in zip(parts, before):
            matters = np.any(value > _NO_MATTER * whole, axis=1)
            left, last = np.flatnonzero(matters), np.zeros(t.shape)
            many = part[0].count - 1
            for step in Points.steps(many):
                if not len(left):
                    break
                new = self._part(part, t[left], Points(step), then)
                last[left] = np.abs(new - value[left])
                value[left] = new
                far = last[left] > _AGREE[many] * whole[left] + _NIL / t[left]
                left = left[np.any(far, axis=1)]
            out += value
            off += last
        return out, off

    def dense(self, t, points: Points, then: str = "fails") -> np.ndarray:
        """The density, at each of the times ``t``, of the group's failing,
        or of the last of its failures, that it survives for ever."""
        parts = self._parts(then)
        return sum(
            (self._part(part, t, points, then) for part in parts),
            np.zeros(len(t)),
        )

    def in_minutes(self) -> bool:
        """Whether it is worked out in minutes, and not in hours: units with
        guaranteed periods are told apart by when they fail, and there may be
        very many ways to."""
        if all(unit.begins == 0.0 for unit in self.units):
            return True
        work = 0.0
        for case, _ in self._all_parts("fails"):
            # (One integral more takes some eight times as long.)
            work += len(self.units) * 8.0 ** (case.count - 4)
            if work > _MOST_WORK:
                return False
        return True

    def _parts(self, then: str) -> List[Tuple["Case", float]]:
        """The integrals that the density is the sum of, and how many ways of
        failing each stands for."""
        if then not in self._kept_parts:
            self._kept_parts[then] = list(self._all_parts(then))
        return self._kept_parts[then]

    @functools.cached_property
    def _kept_parts(self) -> Dict[str, List[Tuple["Case", float]]]:
        return {}

    def _all_parts(self, then: str) -> Iterator[Tuple["Case", float]]:
        may_die = any(unit.now > 0.0 for unit in self.units)
        for changes in reversed(self._changes(then)):
            most = changes if then == "fails" else changes - 1
            for dead in range(most + 1 if may_die else 1):
                count = changes - dead + (then == "fails")
                ways = self._own_failures(dead, count, changes, then)
                for own, many in ways:
                    yield self.case(own, dead, count), many

    def _part(self, part, t, points: Points, then: str) -> np.ndarray:
        """One of the density's ``_parts`` at each of the times ``t``."""
        case, ways = part
        out, flat = np.zeros(t.size), t.ravel()
        some = np.flatnonzero(flat > case.earliest[-1])
        each = len(points.of(case.count - 1)[0]) ** (case.count - 1)
        many = max(1, _MANY // each)
        for i in range(0, len(some), many):
            at = some[i : i + many]
            found = case.over(flat[at], case.count - 1, [], points, then, {})
            out[at] = ways * found
        return out.reshape(t.shape)

    @functools.cached_property
    def _cases(self) -> Dict[tuple, "Case"]:
        return {}

    def case(self, own: Own, dead: int, count: int) -> "Case":
        """So many failures after 0, with ``dead`` more at 0."""
        key = (tuple(sorted(own.items())), dead, count)
        if key not in self._cases:
            self._cases[key] = Case(self, own, dead, count)
        return self._cases[key]

    @functools.cached_property
    def places(self) -> Dict[tuple, Places]:
        return {}


class _Bound(NamedTuple):
    """A unit whose own failure is one of a case's: how fast it ages before
    each, which of them its own is, and from what age that may be, and rises
    as what power of the time since."""

    unit: int
    paces: Sequence[float]
    last: int
    begins: float
    power: float

    def faster(self, i: int) -> float:
        """How much faster it ages after the ``i``-th failure."""
        return self.paces[i + 1] - self.paces[i]

    @property
    def first(self) -> int:
        """The first failure that it ages faster after, or its own."""
        rises = (i for i in range(self.last) if self.faster(i) > 0.0)
        return next(rises, self.last)


class Case:
    """The failures after 0 of a ``group``, some of them the ``own`` failures
    of given units: the ages that these may fail from bound when they may
    come."""

    def __init__(
        self, group: ByFailuresSurvival, own: Own, dead: int, count: int
    ):
        self.group, self.own = group, own
        self.dead, self.count = dead, count
        self._bounds = []
        for i, at in own.items():
            unit, last = group.units[i], last_of(at)
            if at is not None and last < count and unit.begins > 0.0:
                paces = group.paces(i, at, dead, count)
                self._bounds.append(
                    _Bound(i, paces, last, unit.begins, unit.power)
                )
        # The earliest that each failure can be, and the ages by then: as
        # they age no slower for each failure, all before it at their
        # earliest too.
        self.earliest = np.zeros(count)
        self._ages = np.zeros((len(self._bounds), count))
        when, ages = 0.0, np.zeros(len(self._bounds))
        for i in range(count):
            wait = 0.0
            for bound, age in zip(self._bounds, ages):
                if bound.last == i:
                    wait = max(wait, (bound.begins - age) / bound.paces[i])
            when += wait
            ages = ages + wait * np.array([x.paces[i] for x in self._bounds])
            self.earliest[i], self._ages[:, i] = when, ages

    def _binding(self, i: int, known: int) -> List[int]:
        """Which of the units bound how late the ``i``-th failure may be,
        given those after it up to one."""
        return [
            b
            for b, bound in enumerate(self._bounds)
            if 0 <= i < bound.last <= known and bound.faster(i) > 0.0
        ]

    def _least(self, b: int, i: int, when, gaps) -> np.ndarray:
        """How long before the next failure, which comes at ``when``, the
        ``i``-th must be at least, for a unit to be as old by its own as it
        must: ``gaps`` are those after the next."""
        bound = self._bounds[b]
        before = self.earliest[i - 1] if i else 0.0
        age = self._ages[b][i - 1] if i else 0.0
        age = age + bound.paces[i] * (when - before)
        for pace, gap in zip(bound.paces[i + 2 : bound.last + 1], gaps):
            age = age + pace * gap
        return (bound.begins - age) / bound.faster(i)

    def _places(self, i: int) -> Places:
        """Where the ``i``-th failure goes, given the next."""
        own = {unit: _seen(at, i + 2) for unit, at in sorted(self.own.items())}
        key, places = (tuple(own.items()), self.dead, i), self.group.places
        if key not in places:
            places[key] = Places(self.group.case(own, self.dead, i + 2), i)
        return places[key]

    def room(self, i: int, when, gaps) -> Tuple["Room", Dict[int, np.ndarray]]:
        """Where the ``i``-th failure may be, given when the next comes and
        the gaps after it; and how long before the next each of the units that
        bound it has it be."""
        start, call = self.group.powers
        least, high = np.zeros(len(when)), np.full(len(when), call)
        leasts = {
            b: self._least(b, i, when, gaps)
            for b in self._binding(i, i + 1 + len(gaps))
        }
        for b, mine in leasts.items():
            high = np.where(mine > least, self._bounds[b].power, high)
            least = np.maximum(least, mine)
        low = [x.power for x in self._bounds if x.last == i] + [1.0]
        if self.earliest[i] == 0.0:
            low.append(start)
        room = Room(self.earliest[i], when, least, 1.0 / min(low), 1.0 / high)
        return room, leasts

    def _cuts(self, i: int, room: "Room", gaps) -> List[np.ndarray]:
        """The parts of its ``room`` for the ``i``-th failure at which what
        bounds the one before it is another (0 where nothing is)."""
        units = self._binding(i - 1, i + 1 + len(gaps))
        if not units:
            return []
        # How long before it the one before must be, by each of the units (and
        # by none), with it at either end of its room: in between it is a
        # line.
        rows = []
        for when, gap in (
            (np.full(len(room.wide), room.low), room.least + room.wide),
            (room.low + room.wide, room.least),
        ):
            each = [self._least(b, i - 1, when, [gap, *gaps]) for b in units]
            rows.append(np.stack([np.zeros(len(when)), *each]))
        first, last = rows
        out = []
        for a, b in itertools.combinations(range(len(units) + 1), 2):
            one, other = first[a] - first[b], last[a] - last[b]
            crosses = one * other < 0.0
            at = np.where(crosses, one / np.where(crosses, one - other, 1), 0)
            there = first + at * (last - first)
            most = there.max(axis=0)
            crosses &= there[a] >= most - 1e-9 * np.abs(first).max(axis=0)
            out.append(np.where(crosses, at, 0.0))
        return out

    def since(self, i: int, room: "Room", leasts, to, after, gap) -> Since:
        """How far past the ages from which they may fail the units are when
        they do, of those for which that follows from where the ``i``-th
        failure is in its ``room`` (in the ``to``-th of them)."""
        out = self.since_first(i, after)
        for b, least in leasts.items():
            bound = self._bounds[b]
            if bound.first == i:
                more = (room.least - least)[to]
                out[bound.unit] = bound.faster(i) * (more + gap)
        return out

    def since_first(self, i: int, after) -> Since:
        """``since``, of the units whose own failure is the ``i``-th, which
        comes so long ``after`` its earliest, and that age no faster for any
        before it."""
        out = {}
        for bound in self._bounds:
            if bound.last == bound.first == i:
                pace = bound.paces[i]
                more = pace * self.earliest[i] - bound.begins
                more = more if more > 1e-12 * bound.begins else 0.0
                out[bound.unit] = more + pace * after
        return out

    def over(
        self, when, i: int, gaps, points: Points, then: str, since: Since
    ) -> np.ndarray:
        """The integral over the times of the first ``i`` failures, given
        when the next comes (each of ``when``) and the ``gaps`` after it, and
        what is known of the units' ages ``since`` they may fail."""
        whole, which = len(when), np.arange(len(when))
        weight, (x, w) = np.ones(whole), points.of(i)
        for j in range(i - 1, -1, -1):
            room, leasts = self.room(j, when, gaps)
            # (Its places are drawn given the next failure alone; those after
            # it may leave it less room.)
            given, known = room, self._binding(j, j + 1)
            if self._binding(j, j + 1 + len(gaps)) != known:
                given = self.room(j, when, [])[0]
            within = Within(self._places(j), given, when, room)
            cuts = self._cuts(j, room, gaps)
            if any(np.any(cut > 0.0) for cut in cuts):
                nil = np.zeros(len(when))
                shares = [nil, *map(within.share, cuts), nil + 1.0]
                ends = np.sort(np.stack(shares), axis=0)
                wide = np.diff(ends, axis=0)
                part, one = np.nonzero(wide > 1e-12)
                wide, low = wide[part, one], ends[part, one]
                to = np.repeat(one, len(x))
                share = (low[:, None] + wide[:, None] * x).ravel()
                weight = weight[to] * (wide[:, None] * w).ravel()
                after, gap, rate = within.at(to, share)
            else:
                to = np.repeat(np.arange(len(when)), len(x))
                weight = (weight[:, None] * w).ravel()
                after, gap, rate = within.nodes(to, x)
            weight *= rate
            since = {unit: ages[to] for unit, ages in since.items()}
            since.update(self.since(j, room, leasts, to, after, gap))
            when, which = room.low + after, which[to]
            gaps = [room.least[to] + gap, *(gap[to] for gap in gaps)]
        out = np.zeros(whole)
        for j in range(0, len(when), _MANY):
            some = slice(j, j + _MANY)
            dense = self.group.sums(
                [gap[some] for gap in (when, *gaps)],
                self.dead,
                self.own,
                then,
                self.group.units,
                {unit: ages[some] for unit, ages in since.items()},
            )
            value = np.where(weight[some] > 0.0, dense * weight[some], 0.0)
            out += np.bincount(which[some], value, whole)
        return out


def apart(times: Iterable[float]) -> np.ndarray:
    """The ``times`` in order, one of those that only rounding tells apart."""
    out: List[float] = []
    for at in sorted(times):
        if not out or at > out[-1] * (1.0 + 1e-9):
            out.append(float(at))
    return np.array(out)


def last_of(own: Which) -> int:
    """Which failure is a unit's own (``LATER`` than any if none is)."""
    if own is None:
        return LATER
    return own[1] if isinstance(own, tuple) else own


def _seen(own: Which, count: int) -> Which:
    """A unit's own failure, as seen by the first so many failures."""
    if own is None:
        return None
    last = last_of(own) if last_of(own) < count else LATER
    return (own[0], last) if isinstance(own, tuple) else last


def quantiles(life: Tabulated) -> np.ndarray:
    """Times that a life ends by with chances from next to none to next to
    all, if it ends."""
    t = life.times[life.times > 0.0]
    if life.ever <= life.now or len(t) < 2:
        return np.empty(0)

    def odds(t):
        by, later = np.log(life.at(t) + 1e-18)
        return by - later

    far = np.geomspace(1.0, 37.0, 14)
    want = np.concatenate((-far[::-1], [-0.5, 0.0, 0.5], far))
    low, high = np.full(len(want), t[0]), np.full(len(want), t[-1])
    for _ in range(50):
        middle = np.sqrt(low * high)
        early = odds(middle) < want
        low = np.where(early, middle, low)
        high = np.where(early, high, middle)
    return np.sqrt(low * high)
