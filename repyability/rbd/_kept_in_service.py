"""A unit under age replacement that an upgrade keeps in service.

Upgraded at a time, a unit that is kept in service has its own life until it
fails or comes to its age, and those put in from then on have the new one. So
until the first of them is put in, the component is as if it were never
upgraded, and from there it is one of the new life put in then: its curve is
its own, with the old life throughout, less that of those first units with
the old life, plus theirs with the new (``_curves._kept_curve``,
``_point_availability.SwitchedCurve``); and once no unit put in before is
left, theirs with the new alone.

Each of the three is followed as any unit under age replacement is, those on
schedule by themselves (``_on_schedule``). What is worked out here is when the
first of those units is put in (``Successors``): as the one before it, put in
before the upgrade, is out, after its maintenance if it came to its age, and
else after its repair, as it failed or was dead on arrival. That is known as
closely as the unit's own curve has it: of the units on schedule at a time
known exactly, or as closely as their maintenance times are, and of the others
as the grid follows them. At once more of them are put in, or fewer, as one on
schedule may be back from a failure, or comes to its age and fails no more,
and as those put in before the upgrade have come to theirs: those before each
such time are told apart from those after it.
"""

from functools import cached_property
from typing import Any, Callable, List, NamedTuple, Optional, Tuple, Union

import numpy as np

from repyability.utils.vectors import WITHIN

from ._on_schedule import Life

#: The CDF or the survival function of a time, and its quantiles.
Time = Tuple[Callable, Any]

#: So small a chance is none.
_NONE = 1e-12
#: How close the times that units are put in at are known, as a part of their
#: chances: closer than a unit's own curve is (``_on_schedule._CLOSE``), as
#: that is taken from what follows from them, and a far better life may leave
#: a hundredth of either.
_CLOSE = 1e-6
#: A time that a unit is put in at is as likely as the likeliest if it has this
#: share of its chance, or more.
_LIKELY = 0.1
#: When units are put in bends at a time if just before and just after it as
#: many are but for this part of them or more: within so much of the time to
#: the next that it may bend at, and no less than so much of the time itself,
#: as it is all but none then.
_BENT = 1e-3
_JUST = 1e-4
_SOON = 1e-9


class PutIn(NamedTuple):
    """A unit put into service, with the chance ``chance``: at ``time`` (inf:
    past the last asked for) or, where that varies, ``later`` than it by a
    time of that survival function and those quantiles."""

    chance: float
    time: float
    later: Optional[Time] = None


def _longest(time: Time) -> float:
    """The longest that ``time`` may be (inf, if it may never be over)."""
    sf, splits = time
    last = float(np.max(splits, initial=0.0))
    return last if float(sf(np.array([last]))[0]) <= _NONE else np.inf


class _Late(NamedTuple):
    """Some put in after ``time``, by ``end``: how many of them, and of some
    more, are later than each time after it is ``waiting``, a smooth function
    but where they start and end."""

    time: float
    end: float
    waiting: Callable

    def left(self, x: np.ndarray) -> np.ndarray:
        """How many are put in after each time ``x``, and those more."""
        return self.waiting(np.clip(x, self.time, self.end) - self.time)

    @property
    def chance(self) -> float:
        most, rest = self.left(np.array([self.time, self.end])).tolist()
        return most - rest

    def put_in(self) -> List[PutIn]:
        """They, as one that varies (none, if they are next to none)."""
        from ._on_schedule import sampled
        from ._point_availability import tabulated

        chance, last = self.chance, self.end - self.time
        if chance <= _NONE:
            return []
        rest = self.waiting(np.array([last]))
        ((y, left),) = sampled(
            lambda y: self.waiting(y) - rest,
            np.array([0.0, last]),
            1e-12 * last,
            1.0,
            whole=chance,
            within=_CLOSE,
        )
        return [PutIn(chance, self.time, tabulated(y, left / left[0]))]


#: Some of them put in, at a time or at times that vary.
_Some = List[Union[PutIn, _Late]]


def _together(some: _Some) -> List[PutIn]:
    """All of ``some``, as few as can be told apart: one at each of the times
    that any are put in at exactly, and one between each two of those at which
    when the others are bends."""
    from ._on_schedule import apart

    exact = [one for one in some if isinstance(one, PutIn)]
    late = [
        one for one in some if isinstance(one, _Late) and one.chance > _NONE
    ]
    starts: List[PutIn] = []
    if exact:
        times = np.array([one.time for one in exact])
        each = apart(times, float(times.max()))
        at = np.searchsorted(0.5 * (each[1:] + each[:-1]), times)
        chances = np.bincount(at, [one.chance for one in exact])
        starts += map(PutIn, chances.tolist(), each.tolist())
    if late:
        begins = np.array([one.time for one in late])
        ends = np.array([one.end for one in late])
        edges = apart(np.append(begins, ends), float(ends.max()))
        gaps = np.diff(edges)
        near = np.minimum(gaps[:-1], gaps[1:])
        near = np.maximum(_JUST * near, _SOON * edges[1:-1])
        x = np.array([edges[1:-1] - near, edges[1:-1], edges[1:-1] + near])
        left = np.sum([one.left(x.ravel()) for one in late], axis=0)
        before, after = -np.diff(left.reshape(x.shape), axis=0)
        bent = np.abs(before - after) > _BENT * np.maximum(before, after)
        edges = edges[np.concatenate([[True], bent, [True]])]
        for start, stop in zip(edges[:-1].tolist(), edges[1:].tolist()):
            here = [one for one in late if one.time < stop and one.end > start]
            if not here:
                continue

            def waiting(y, start=start, here=here):
                return np.sum([one.left(start + y) for one in here], axis=0)

            starts += _Late(start, stop, waiting).put_in()
    return starts


def _pieces(
    by: Callable, begin: float, bends: np.ndarray, stop: float
) -> _Some:
    """Those that ``by`` counts up to each time, from ``begin`` to ``stop``:
    at each of the times ``bends`` at which it may jump, and between each two
    of them, where it is smooth."""
    from ._on_schedule import apart

    # (What happens at a time does within its rounding.)
    inside = (bends > begin * WITHIN) & (bends < stop / WITHIN)
    edges = apart(np.append(begin, bends[inside]), stop)
    pieces: _Some = []
    for start, end in zip(edges[:-1].tolist(), edges[1:].tolist()):
        before, soonest, last = start / WITHIN, start * WITHIN, end / WITHIN
        none, some = by(np.array([before, soonest])).tolist()
        if some - none > _NONE:
            pieces.append(PutIn(some - none, start))

        def waiting(y, start=start, soonest=soonest, last=last):
            return -by(np.clip(start + y, soonest, last))

        pieces.append(_Late(start, end, waiting))
    return pieces


def _from_then(span: Any, since: float, end: float) -> _Some:
    """What ``span`` has begin from the time ``since`` to ``end``."""
    exactly = float(span.begins.started(np.zeros(1))[0])
    longest = float(span.begins.points()[-1])
    starts: _Some = []
    for time, number in zip(
        span.starts().tolist(), (span.chance * span.numbers).tolist()
    ):
        if since <= time <= end and number * exactly > _NONE:
            starts.append(PutIn(number * exactly, time))
        begin, last = max(since, time), min(time + longest, end)
        if begin >= last:
            continue

        def waiting(y, past=begin - time, number=number):
            return number * span.begins.waiting(past + y)

        starts.append(_Late(begin, last, waiting))
    return starts


class _Before(NamedTuple):
    """Units on schedule that were put in before a time, after the ``n``-th
    maintenance (-1: at first): when they were (``put_in``), and when the
    maintenance at their age is over (None: past the last)."""

    n: int
    put_in: Any
    over: Optional[Any]


def _some(span: Any, which: np.ndarray) -> Any:
    """Those of ``span`` that ``which`` says."""
    return span._replace(
        later=span.later[which],
        until=span.until[which],
        numbers=span.numbers[which],
    )


def _put_in_before(chain: Any, since: float, end: float) -> List[_Before]:
    """The units that ``chain`` (a ``ChainDips``) has put in before the time
    ``since``, and what comes of them up to ``end``."""
    units = []
    for n in range(-1, chain.count + 1):
        span = chain.put_in_after(n)
        starts = span.starts()
        before = np.flatnonzero(starts < since)
        if not len(before):
            break
        late = span.begins.waiting(since - starts[before])
        surely, others = before[late <= _NONE], before[late > _NONE]
        if len(surely):
            over = None
            if n < chain.count:
                over = _over(_some(chain.maintained(n + 1), surely))
            units.append(_Before(n, _some(span, surely), over))
        exactly = float(span.begins.started(np.zeros(1))[0])
        for start, number in zip(
            starts[others].tolist(),
            (span.chance * span.numbers[others]).tolist(),
        ):

            def waiting(y, number=number):
                return number * span.begins.waiting(y)

            some = _Late(start, since, waiting).put_in()
            if number * exactly > _NONE:
                some.append(PutIn(number * exactly, start))
            for one in some:
                # Put in by then, it is as one back from a down time so long.
                then = chain.after(one.later, end - one.time)
                put_in, over = (
                    each._replace(
                        due=one.time + each.due,
                        chance=one.chance * each.chance,
                    )
                    for each in (then.put_in_after(-1), then.maintained(0))
                )
                units.append(_Before(n, put_in, _over(over)))
    return units


def _over(maintained: Any) -> Any:
    """When the maintenance ``maintained`` is over."""
    return maintained._replace(begins=maintained.ends, later=maintained.until)


class Successors:
    """When the unit after each one is put in, of a unit under age replacement
    as a grid ``t`` of its curve follows it (see
    ``_point_availability._grid_curve``).

    ``plan`` is what is followed by itself of the units on schedule (see
    ``GridCurve.plan``); ``life`` that of a unit put in (its CDF, quantiles
    and density), and ``first`` that of one up at 0 (None: none is);
    ``repair`` the survival function of a repair, and its quantiles, and
    ``until_live`` what comes after it where a unit may be dead on arrival
    (see ``_dead_on_arrival``: the units here are the live ones). The grid has
    ``units`` put in after a failure, and ``on_plan`` those on schedule, which
    fail an age later by ``fails`` (and the first of all by ``first_fails``),
    and those ``held`` for maintenance at their age (None: none)."""

    def __init__(
        self,
        t: np.ndarray,
        plan: tuple,
        life: Life,
        first: Optional[Life],
        repair: Time,
        until_live: Any,
        units: np.ndarray,
        on_plan: np.ndarray,
        fails: np.ndarray,
        first_fails: np.ndarray,
        held: Optional[np.ndarray],
    ):
        self.t, self.plan = t, plan
        self.life, self.first = life, first
        #: No unit is out of service for longer, before the next is in.
        self.longest = sum(map(_longest, [repair, *plan[0].times]))
        self.repair, self.odds = repair, 0.0
        self.fixed: Optional[float] = None
        if until_live is not None:
            self.repair, self.odds = until_live.repair, until_live.odds
            self.fixed = until_live.fixed
        self.units, self.on_plan, self.held = units, on_plan, held
        self.fails, self.first_fails = fails, first_fails

    def first_since(self, since: float, end: float) -> List[PutIn]:
        """When the first unit from the time ``since`` on is put in: by ``end``
        (and by the end of the grid), or past it."""
        from ._point_availability import Span

        chain, none = self.plan[0], np.zeros(1)
        end = min(end, float(self.t[-1]))
        # One may be put in at first, as a down time then is over.
        first = chain.sum_of(0, 0)
        first = Span(0.0, 1.0, first, first, none, none, np.ones(1))
        some = _from_then(first, since, end)
        before = _put_in_before(chain, since, end)
        for one in before:
            if one.over is not None:
                some += _from_then(one.over, since, end)
        bends = self._bends(before, since)
        some += self._repaired(before, bends, since, end)
        some += self._maintained(bends + chain.age, since, end)
        starts = _together(some)
        # (The one before it is out by its age. If one must be in by the end,
        # what the chances lack of 1 is their own error.)
        out = max(since + chain.age, chain.first_due)
        rest = 1.0 - sum(one.chance for one in starts)
        if rest > _NONE and end < out + self.longest:
            starts.append(PutIn(rest, np.inf))
        return starts

    @cached_property
    def _exactly(self) -> np.ndarray:
        """The times that a repair may take exactly, and none."""
        from ._point_availability import _atoms, _ended

        sf, splits = self.repair
        exact = _atoms(_ended(sf), splits, float(self.t[-1]))
        return np.array([0.0, *(time for time, _ in exact)])

    @cached_property
    def _brief(self) -> tuple:
        """The repairs in two, as ``parted`` has them: those that the units on
        schedule are followed by themselves until the end of, and the rest."""
        from ._on_schedule import parted

        age = self.plan[0].age
        if age <= self.t[-1]:
            return parted(*self.repair, age, float(self.t[-1]))
        return self.repair, None

    @cached_property
    def _tables(self) -> tuple:
        """What follows of a unit from when it is put in, up to its age, and
        of one up at 0 (``Own``; None: none is); and, where the repairs of
        those dead on arrival vary, how many are not over by each time (else
        None)."""
        from ._on_schedule import Tables, apart, own, sampled

        chain, _, schedule, _ = self.plan
        if not self.odds:
            return schedule.unit, schedule.first, None
        # (The curve's own have a repair and, after it, those of the dead ones
        # until a live one is in, as one.)
        step, end = float(self.t[1]), float(self.t[-1])
        repair = self._brief[0]
        unit = own(*self.life, min(chain.age, end), repair, step, end)
        first = schedule.first
        if first is not None:
            assert self.first is not None
            due = min(chain.first_due, end)
            first = own(*self.first, due, repair, step, end)
        if self.fixed is not None:
            return unit, first, None
        top = min(float(np.max(self.repair[1])), end)
        edges = apart(self._exactly, top)
        repair_sf = self.repair[0]
        dead = sampled(repair_sf, edges, 1e-12 * top, 1.0, whole=1.0)
        return unit, first, Tables.of(dead)

    def _own(self, n: int) -> Any:
        """The ``Own`` of those put in after the ``n``-th maintenance; None
        for those that the grid follows (after the last that is followed by
        itself), and for a first unit that comes to its age at 0."""
        chain, follow, *_ = self.plan
        if n >= (follow if follow < chain.count else follow + 1):
            return None
        return self._tables[n < 0 and self.first is not None]

    def _bends(self, before: List[_Before], since: float) -> np.ndarray:
        """The times from which more of the units after ``before`` are put in
        than just before them, or fewer: once one may have failed, or was
        dead, and is back, and from when one comes to its age, and fails no
        more. (Of the likeliest times that those were put in at alone, and of
        ``since``, which some were put in just before.)"""

        def of(own, starts) -> np.ndarray:
            jumps = own.failed.jumps[0]
            if len(self._exactly) == 1:
                jumps = jumps[:-1]  # the last is the end of the longest repair
            return np.add.outer(starts, jumps).ravel()

        bends = [since + self._exactly, of(self._tables[0], [since])]
        for n, put_in, _ in before:
            own = self._own(n)
            if own is not None:
                likely = put_in.numbers >= _LIKELY * put_in.numbers.max()
                starts = put_in.starts()[likely] + put_in.begins.points()[0]
                bends.append(of(own, starts))
        return np.concatenate(bends)

    def _repaired(
        self,
        before: List[_Before],
        bends: np.ndarray,
        since: float,
        end: float,
    ) -> _Some:
        """Those put in after the repair of one that has failed, or was dead
        on arrival."""
        from ._on_schedule import from_start, summed

        failed, repairing, starts = [], [], []
        for n, put_in, _ in before:
            own = self._own(n)
            latest = put_in.starts()[-1] + put_in.begins.points()[-1]
            if own is None or latest + own.failed.end[0] < since:
                continue
            failed.append(from_start(put_in, put_in.chance, own.failed))
            repairing.append(from_start(put_in, put_in.chance, own.repairing))
            if not self.odds or (n < 0 and self.first is not None):
                continue
            # So many are dead for each that is live, put in as it was, and in
            # a repair from then on.
            dead = self.odds * put_in.chance
            if self.fixed is None:
                repairing.append(from_start(put_in, dead, self._tables[2]))
                continue
            back = put_in._replace(due=put_in.due + self.fixed, chance=dead)
            starts += _from_then(back, since, end)
        fails, repairs = (
            summed(each, end, within=_CLOSE) for each in (failed, repairing)
        )
        again = self._again(since)
        return starts + _pieces(
            lambda x: fails.at(x) - repairs.at(x) + again(x),
            since,
            bends,
            end,
        )

    def _counted(self, lattice: Optional[np.ndarray]) -> Callable:
        """What ``lattice`` has on the grid, up to each time."""
        from ._point_availability import _bends, _read, _running

        if lattice is None:
            return lambda x: np.zeros(np.shape(x))
        counts = _running(lattice)
        bends = _bends(counts, lattice)
        return lambda x: _read(self.t, counts, bends, x)

    def _again(self, since: float) -> Callable:
        """How many of those that the grid has put in before ``since`` have
        failed, or were dead, and been repaired by each time; and of those on
        schedule, what longer repairs change."""
        from ._point_availability import (
            _cells,
            _ended,
            _hat_before,
            _lattice,
            _Spectra,
        )

        def ended(sf: Callable, splits) -> np.ndarray:
            return _lattice(*_cells(_ended(sf), self.t, splits))

        convolve = _Spectra(len(self.t)).convolve
        early, repairs = _hat_before(self.t, since), ended(*self.repair)
        back = convolve(self.fails, repairs)
        if self.fixed is None:
            back += self.odds * repairs
        back = convolve(early * self.units, back)
        brief, long = self._brief
        if long is not None:
            failing = convolve(early * self.on_plan, self.fails)
            back += convolve(
                failing + self.first_fails, repairs - ended(*brief)
            )
        again = self._counted(back)
        if not self.fixed:
            return again
        # (A dead one's repair is over exactly so long after it was put in.)
        units, fixed = self._counted(self.units), self.fixed
        return lambda x: again(x) + self.odds * units(
            np.clip(x - fixed, 0.0, since)
        )

    def _maintained(
        self, bends: np.ndarray, since: float, end: float
    ) -> _Some:
        """Those put in after the maintenance of one not on schedule, which,
        put in before, has come to its age then."""
        chain, _, schedule, _ = self.plan
        least, most = chain.takes
        begin = max(since - most, 0.0)
        stop = min(since + chain.age, end - least)
        if not begin < stop:
            return []
        begun, others = (
            schedule.counted(_CLOSE).begun,
            self._counted(self.held),
        )
        starts: _Some = []
        for each in _pieces(
            lambda x: begun.at(x) + others(x), begin, bends, stop
        ):
            for one in each.put_in() if isinstance(each, _Late) else [each]:
                over = chain.after(one.later, end - one.time).maintained(0)
                over = _over(over)._replace(due=one.time, chance=one.chance)
                starts += _from_then(over, since, end)
        return starts
