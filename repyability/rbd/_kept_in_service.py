"""A unit under age replacement that an upgrade keeps in service.

Upgraded at a time, a unit that is kept in service has its own life until it
fails or comes to its age, and those put in from then on have the new one. So
from then on the component is down as the units put in before are, and as each
of those put in since is (``_curves._kept_curve``,
``_point_availability.KeptCurve``): a sum of what each adds, from which
nothing is taken. (Were it what is left of a difference of two curves, it
would be their errors that are left once the units put in before are all but
out, and the new ones hardly ever down.)

What follows from a unit from when it is put in is known: it fails and is in a
repair until the next is in, or it comes to its age, and is in the maintenance
then (``_on_schedule.Own``); and for each live one put in so many are dead on
arrival, put in when it is, and in a repair from then on. So what is worked
out here (``Kept``) is when the units before the upgrade were put in: those on
schedule at times known exactly, or as closely as their maintenance times are;
those after one failure as what follows from the units on schedule has them;
and the others as the grid does. What comes of all of them from the upgrade on
(``Leaving``) is that summed over them, and a unit of the new life is put in as
each is out (``PutIn``). At once more are put in, or fewer, as one on schedule
may be back from a failure, or comes to its age and fails no more: those
before each such time are told apart from those after it.
"""

from typing import (
    Any,
    Callable,
    Dict,
    List,
    NamedTuple,
    Optional,
    Tuple,
    Union,
)

import numpy as np

from repyability.utils.vectors import WITHIN, just_after

from ._on_schedule import Life

#: The CDF or the survival function of a time, and its quantiles.
Time = Tuple[Callable, Any]

#: So small a chance is none.
_NONE = 1e-12
#: How close the times that units are put in at are known, as a part of their
#: chances: closer than what follows from each is (``_on_schedule._CLOSE``).
_CLOSE = 1e-6
#: What follows from a unit counts where it bends if it is put in with this
#: share of the chance of the likeliest, or more.
_LIKELY = 1e-4
#: When units are put in bends at a time if as many are just before it as just
#: after but for this part of them or more: within so much of the time to the
#: next that it may bend at, and no less than so much of the time itself, as
#: it is all but none then.
_BENT = 1e-3
_JUST = 1e-4
_SOON = 1e-9
#: And some are put in at a time if so many times as many as come evenly are.
_AT_ONCE = 10.0
#: No sooner than so much of the most that a time can be is it told how many
#: are later, nor than when so few of all that are counted are not: how many
#: are not has too few digits left for how soon they come.
_SOONEST = 1e-9
_DIGITS = 1e5 * np.finfo(float).eps


class PutIn(NamedTuple):
    """A unit put into service, with the chance ``chance``: at ``time`` or,
    where that varies, ``later`` than it by a time of that survival function
    and those quantiles."""

    chance: float
    time: float
    later: Optional[Time] = None


class _Late(NamedTuple):
    """Some put in after ``time``, by ``end``: how many of them, and of some
    more, are later than each time after it is ``waiting``, a smooth function
    but where they start and end; how fast they are put in then, ``coming``
    (None: that is not asked for); and the times between at which that
    ``turns``."""

    time: float
    end: float
    waiting: Callable
    coming: Optional[Callable] = None
    turns: Tuple[float, ...] = ()

    def left(self, x: np.ndarray) -> np.ndarray:
        """How many are put in after each time ``x``, and those more."""
        return self.waiting(np.clip(x, self.time, self.end) - self.time)

    def rate(self, x: np.ndarray) -> np.ndarray:
        """How fast they are put in at each time ``x`` (a time a rounding
        before they start is at it, and one before they end is not in it)."""
        assert self.coming is not None
        on, out = just_after(x), np.zeros(len(x))
        some = (on >= self.time) & (on < self.end)
        out[some] = self.coming(np.maximum(x[some] - self.time, 0.0))
        return out

    @property
    def chance(self) -> float:
        most, rest = self.left(np.array([self.time, self.end])).tolist()
        return most - rest

    def shares(self) -> Tuple[np.ndarray, np.ndarray]:
        """Some times after ``time``, and the share of them that is later than
        each."""
        from ._on_schedule import sampled

        last, chance = self.end - self.time, self.chance
        most, rest = self.waiting(np.array([0.0, last])).tolist()
        soonest = max(_SOONEST, _DIGITS * abs(most) / chance)
        ((y, left),) = sampled(
            lambda y: self.waiting(y) - rest,
            np.array([0.0, last]),
            min(soonest, 0.5) * last,
            1.0,
            whole=chance,
            within=_CLOSE,
            turns=np.array(self.turns) - self.time,
        )
        return y, left / left[0]

    def law(self) -> Any:
        """How much later than ``time`` they are put in, as a ``_Sum``."""
        from ._point_availability import _Sum

        y, left = self.shares()
        # (At the end as just before it.)
        at = np.minimum(self.time + y, self.end / WITHIN**2)
        return _Sum.read(y, left, self.rate(at) / self.chance)

    def put_in(self) -> List[PutIn]:
        """They, as one that varies (none, if they are next to none)."""
        from ._point_availability import tabulated

        chance = self.chance
        if chance <= _NONE:
            return []
        law, splits = tabulated(*self.shares())
        law.density = lambda y: self.rate(self.time + y) / chance
        return [PutIn(chance, self.time, (law, splits))]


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
        edges = _bent(
            lambda x: -np.sum([one.left(x) for one in late], axis=0),
            apart(np.append(begins, ends), float(ends.max())),
        )
        for start, stop in zip(edges[:-1].tolist(), edges[1:].tolist()):
            here = [one for one in late if one.time < stop and one.end > start]
            if not here:
                continue

            def waiting(y, start=start, here=here):
                return np.sum([one.left(start + y) for one in here], axis=0)

            def coming(y, start=start, here=here):
                return np.sum([one.rate(start + y) for one in here], axis=0)

            starts += _Late(start, stop, waiting, coming).put_in()
    return starts


def _bent(
    by: Callable, edges: np.ndarray, at_once: float = _AT_ONCE
) -> np.ndarray:
    """``edges``, but for those between the first and the last at which none
    are put in, and after which as many are as before, as ``by`` counts them
    up to each time (see ``_BENT``). At one are those within its rounding, if
    they are ``at_once`` times as many as come so soon about it or more."""
    gaps, at = np.diff(edges), edges[1:-1]
    near = np.minimum(gaps[:-1], gaps[1:])
    near = np.maximum(_JUST * near, _SOON * at)
    x = np.array([at - near, at / WITHIN, at * WITHIN, at + near])
    before, there, after = np.diff(by(x.ravel()).reshape(x.shape), axis=0)
    bent = np.abs(before - after) > _BENT * np.maximum(before, after)
    evenly = (before + after) * (x[2] - x[1]) / (x[3] - x[2] + x[1] - x[0])
    bent |= there > np.maximum(_NONE, at_once * evenly)
    return edges[np.concatenate([[True], bent, [True]])]


def _pieces(
    by: Callable,
    begin: float,
    bends: np.ndarray,
    stop: float,
    rate: Optional[Callable] = None,
    at_once: float = _AT_ONCE,
) -> _Some:
    """Those that ``by`` counts up to each time, from ``begin`` to ``stop``:
    at each of the times ``bends`` at which it may jump, and between each two
    of them, where it is smooth and rises at the ``rate`` (which may turn at
    the others). ``at_once``: see ``_bent``."""
    from ._on_schedule import apart

    # (What happens at a time does within its rounding.)
    inside = (bends > begin * WITHIN) & (bends < stop / WITHIN)
    every = apart(np.append(begin, bends[inside]), stop)
    edges = _bent(by, every, at_once)
    at_first = bends[(bends >= begin / WITHIN) & (bends <= begin * WITHIN)]
    pieces: _Some = []
    for start, end in zip(edges[:-1].tolist(), edges[1:].tolist()):
        first, soonest, last = start / WITHIN, start * WITHIN, end / WITHIN
        about = np.array([first / WITHIN, first, soonest, soonest * WITHIN])
        before, there, after = np.diff(by(about)).tolist()
        # (Not as many as come in as little time either side.)
        if there > max(_NONE, 1e3 * (before + after)):
            time = start
            if start == begin and len(at_first):
                time = float(at_first.max())
            pieces.append(PutIn(there, time))
            first = soonest

        def waiting(y, start=start, first=first, soonest=soonest, last=last):
            x = np.clip(start + y, soonest, last)
            return -by(np.where(y > 0.0, x, first))

        def coming(y, start=start):
            assert rate is not None
            return rate(start + y)

        turns = every[(every > start) & (every < end)].tolist()
        pieces.append(_Late(start, end, waiting, coming, tuple(turns)))
    return pieces


def _bends(starts: List[Tuple[Any, Any]]) -> np.ndarray:
    """The times from which there may be more, or fewer, of what follows from
    ``starts`` (a ``Span`` each, and by the time since it begins a
    ``Tables``): of the likeliest times that each begins at alone, and as some
    of them first do or last do."""
    bends = [np.empty(0)]
    for span, table in starts:
        likely = span.numbers >= _LIKELY * span.numbers.max()
        ends = np.unique(span.begins.points()[[0, -1]])
        begins = np.add.outer(span.starts()[likely], ends)
        bends.append(np.add.outer(begins, table.jumps[0]).ravel())
    return np.concatenate(bends)


def _from_then(span: Any, since: float, end: float) -> _Some:
    """What ``span`` has begin from the time ``since`` to ``end``."""
    exactly = float(span.begins.started(np.zeros(1))[0])
    longest = float(span.begins.points()[-1])
    starts: _Some = []
    for time, number in zip(
        span.starts().tolist(), (span.chance * span.numbers).tolist()
    ):
        if since / WITHIN <= time <= end and number * exactly > _NONE:
            starts.append(PutIn(number * exactly, max(since, time)))
        begin = since if time < since / WITHIN else time
        last = min(time + longest, end)
        if begin >= last:
            continue

        def waiting(y, past=begin - time, number=number):
            return number * span.begins.waiting(past + y)

        def coming(y, past=begin - time, number=number):
            return number * span.begins.by.rate(past + y)

        starts.append(_Late(begin, last, waiting, coming))
    return starts


def _longest(time: Optional[Time]) -> float:
    """The most that a time may be (0: one that may never end)."""
    if time is None:
        return 0.0
    sf, splits = time
    top = float(np.max(splits, initial=0.0))
    return top if float(sf(np.array([top]))[0]) <= _NONE else np.inf


class _Work:
    """What is done for a ``time`` (None: no time), a repair or a maintenance:
    ``fixed``, or where that varies (None) the chances that it goes on by the
    time since it began (``going_on``), and that it is over (``over``), up to
    ``end`` after it (``Tables``, each)."""

    def __init__(self, time: Optional[Time], end: float):
        from ._dead_on_arrival import fixed_time

        self.fixed = 0.0 if time is None else fixed_time(*time)
        if time is not None and self.fixed is None:
            self.going_on, self.over = self._tables(*time, end)

    @staticmethod
    def _tables(sf: Callable, splits, end: float) -> list:
        from ._on_schedule import Tables, apart, sampled
        from ._point_availability import (
            _atoms,
            _density,
            _ended,
            _time_range,
        )

        least, most = _time_range(sf, splits)
        top = min(most, end)
        exact = [time for time, _ in _atoms(_ended(sf), splits, top)]
        edges = apart(np.array([0.0, min(least, top), *exact]), top)
        tables = []
        for of, sign in ((sf, -1.0), (_ended(sf), 1.0)):
            pieces: List[tuple] = []
            for y, value in sampled(of, edges, 1e-12 * top, 1.0, whole=1.0):
                piece: tuple = (y, value)
                if not exact:
                    # (Before the last, where it may jump.)
                    u = np.minimum(y, y[-1] * (1.0 - 2.0**-40))
                    piece += (sign * _density(sf, u, splits),)
                pieces.append(piece)
            tables.append(Tables.of(pieces))
        return tables

    def under_way(self, begun: list, end: float) -> list:
        """How likely one is to be under way at each time up to ``end``, of
        those that ``begun`` (each a ``Span``) has begin: ``Spans``, or a
        ``Following`` (none, if they take no time)."""
        from ._on_schedule import from_start, summed
        from ._point_availability import Spans

        if not begun or self.fixed == 0.0:
            return []
        if self.fixed is not None:
            fixed = self.fixed
            return [
                Spans([one._replace(until=one.later + fixed) for one in begun])
            ]
        table = self.going_on
        each = [from_start(one, one.chance, table) for one in begun]
        return [summed(each, end)]


def _at(time: float, chance: float, law: Any = None) -> Any:
    """So many put in at ``time``, or later than it by ``law`` (a ``_Sum``),
    as a ``Span`` that begins then."""
    from ._point_availability import Span, _Sum

    law, none = law or _Sum(0.0), np.zeros(1)
    return Span(time, chance, law, law, none, none, np.ones(1))


def _before(put_in: Any, due: float, since: float) -> List[Tuple[Any, Any]]:
    """Those of ``put_in`` (a ``Span``) that begin before the time ``since``,
    and those that begin after the time ``due`` as they do after its own, a
    ``Span`` each: some of them after others."""
    both = put_in, put_in._replace(due=due)
    starts = put_in.starts()
    before = np.flatnonzero(starts < since / WITHIN)
    late = put_in.begins.waiting(since - starts[before])
    surely, others = before[late <= _NONE], before[late > _NONE]
    some = []
    if len(surely):
        later, until, numbers = (
            each[surely]
            for each in (put_in.later, put_in.until, put_in.numbers)
        )
        first, second = (
            one._replace(later=later, until=until, numbers=numbers)
            for one in both
        )
        some.append((first, second))
    exactly = float(put_in.begins.started(np.zeros(1))[0])
    for k in others.tolist():
        number = float(put_in.chance * put_in.numbers[k])
        start, then = (float(one.starts()[k]) for one in both)

        def waiting(y, number=number):
            return number * put_in.begins.waiting(y)

        def coming(y, number=number):
            return number * put_in.begins.by.rate(y)

        few = _Late(start, since, waiting, coming)
        if few.chance > _NONE:
            law = few.law()
            some.append(
                (_at(start, few.chance, law), _at(then, few.chance, law))
            )
        if number * exactly > _NONE:
            few_at_once = number * exactly
            some.append((_at(start, few_at_once), _at(then, few_at_once)))
    return some


class _Units(NamedTuple):
    """Some units put in before the upgrade: when they were (``put_in``), and
    when those that do not fail come to their age (``begun``; None: never), a
    ``Span`` each; what follows from one by the time since (``own``, an
    ``_on_schedule.Own``; None, of one that comes to its age at once); and
    whether they are ``new`` then, some of them dead on arrival (not one that
    is up at 0)."""

    put_in: Any
    begun: Any
    own: Any
    new: bool = True


class Leaving:
    """What comes of the units put into service before a time, from that time
    ``since`` on, as a curve has it: but its totals are from then on, and it
    is down with the chance that one of them is what the component is down
    for.

    ``repairs`` and ``planned`` make up that chance, in the repair of one of
    them and in planned work (``Spans``, or ``Following``). ``failed`` is how
    many of them have failed by each time (a ``Following``), ``exactly`` when
    some do at exact times (those, and their chances), and ``begun`` when
    those that come to their age do (``Spans``). A repair takes some time with
    the chance ``mends``, and what is done at their age with the chance
    ``takes`` (None: that takes nothing down), which is one more failure's
    repair if ``failing`` (see ``_point_availability._failing_at_age``)."""

    period = None

    def __init__(
        self,
        since: float,
        repairs: list,
        planned: list,
        failed: Any,
        exactly: Tuple[np.ndarray, np.ndarray],
        begun: Any,
        mends: float,
        takes: Optional[float],
        failing: bool,
    ):
        self.since = since
        self._repairs, self._down = repairs, [*repairs, *planned]
        self._failed, self._exactly, self._begun = failed, exactly, begun
        self._mends, self._takes, self._failing = mends, takes, failing
        #: When all of them are out, and all that is done for them over.
        self.settle = float(np.max(self.knots(since, np.inf), initial=since))

    @staticmethod
    def _sum(parts: list, value: str, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return sum((getattr(part, value)(x) for part in parts), 0.0 * x)

    def down_at(self, x: np.ndarray) -> np.ndarray:
        """The chance that the component is down for one of them at each time
        ``x``."""
        return self._sum(self._down, "at", x)

    def failed_at(self, x: np.ndarray) -> np.ndarray:
        """And that it is in the repair of one."""
        return self._sum(self._repairs, "at", x)

    def derivative(self, x: np.ndarray, scale: float) -> np.ndarray:
        """How fast that it is not down for one rises at each ``x``."""
        return -self._sum(self._down, "rate", x)

    def _from_then(self, parts: list, x: np.ndarray) -> np.ndarray:
        """The integral of ``parts`` from ``since`` to each time ``x``."""
        before = self._sum(parts, "integral", np.array([self.since]))
        return self._sum(parts, "integral", x) - before

    def downtime(self, x: np.ndarray) -> np.ndarray:
        """The integral of ``down_at`` from ``since`` to each ``x``."""
        return self._from_then(self._down, x)

    def failed_time(self, x: np.ndarray) -> np.ndarray:
        """The integral of ``failed_at`` from ``since`` to each ``x``."""
        return self._from_then(self._repairs, x)

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """Their expected events from ``since`` to before each time ``x``."""
        from ._point_availability import _events

        x, since = np.asarray(x, dtype=float), np.array([self.since])
        failures, begun = (
            part.before(x) - part.before(since)
            for part in (self._failed, self._begun)
        )
        if self._failing:
            return _events(failures + begun)
        planned = None if self._takes is None else begun
        return _events(failures, planned, preventive=begun)

    def intensity(self, x: np.ndarray) -> np.ndarray:
        """How many of them fail per unit of time at each ``x``, but for those
        that fail at exact times."""
        rate = self._failed.rate(x)
        return rate + self._begun.beginning(x) if self._failing else rate

    def atoms(self, stop: float) -> Any:
        """Their events at exact times from ``since`` to before ``stop``."""
        from ._point_availability import Atoms

        takes, failing = self._takes, float(self._failing)
        planned = 0.0 if takes is None else 1.0 - failing
        # (So many failures, planned outages and preventive actions, and how
        # much availability each takes off.)
        failed = 1.0, 0.0, 0.0, self._mends
        worked = failing, planned, 1.0 - failing, takes or 0.0
        times, columns = [], []
        for (at, chances), kinds in (
            (self._exactly, failed),
            (self._begun.known(), worked),
        ):
            on = (at >= self.since) & (at < stop)
            times.append(at[on])
            columns.append(np.outer(kinds, chances[on]))
        time, each = np.concatenate(times), np.concatenate(columns, axis=1)
        order = np.argsort(time, kind="stable")
        failure, outage, preventive, drop = each[:, order]
        dead = np.zeros(len(order))
        return Atoms(time[order], failure, outage, preventive, drop, dead)

    def _times(self, of: str, start: float, stop: float) -> np.ndarray:
        parts = [*self._down, self._failed, self._begun]
        start = max(start, self.since)
        if start > stop:
            return np.empty(0)
        return np.concatenate([getattr(p, of)(start, stop) for p in parts])

    def knots(self, start: float, stop: float) -> np.ndarray:
        """Times in ``[start, stop]`` between which all of it is smooth."""
        return self._times("knots", start, stop)

    def may_jump(self, start: float, stop: float) -> np.ndarray:
        """The times in ``[start, stop]`` at which it may jump."""
        return self._times("may_jump", start, stop)


class Kept:
    """The units of a component under age replacement as a grid ``t`` of its
    curve follows them (see ``_point_availability._grid_curve``), and what
    comes of them from a time on at which it is upgraded, the one in service
    kept.

    ``plan`` is what is followed by itself of the units on schedule (see
    ``GridCurve.plan``), and ``others`` how many units the grid has put in at
    each of its points but for those (after a second failure, say). ``life``
    is that of a live unit put in (its CDF, quantiles and density), and
    ``first`` that of one up at 0 (None: none is), which comes to its age at
    ``due`` (None: never). ``repair`` is the time that a repair takes, and
    ``maintenance`` what is done at their age (None: it takes nothing down),
    each its survival function and quantiles; ``odds`` how many units are dead
    on arrival for each live one; ``left`` what is left of a down time that
    the component starts in (None: it does not), for planned work if
    ``planned``; and ``soon`` what the grid lacks just after failures start to
    come (its ``Moments``; None: nothing)."""

    def __init__(
        self,
        t: np.ndarray,
        plan: tuple,
        others: np.ndarray,
        life: Life,
        first: Optional[Life],
        due: Optional[float],
        repair: Time,
        maintenance: Optional[Time],
        odds: float,
        left: Optional[Time],
        planned: bool,
        soon: Any,
    ):
        self.t, self.plan, self.others = t, plan, others
        self.life, self.first, self.due = life, first, due
        self.repair, self.maintenance, self.odds = repair, maintenance, odds
        self.left, self.planned, self.soon = left, planned, soon

    def leaving(
        self, at: float, end: float, failing: bool
    ) -> Tuple[Leaving, List[PutIn]]:
        """What comes of the units put in before the time ``at`` (and not
        within its rounding) from then on, by ``end``; and when the first one
        put in from then on is. (``failing``: what is done at their age is the
        repair of a failure, see ``_point_availability._failing_at_age``.)"""
        from ._on_schedule import from_start, summed
        from ._point_availability import Spans

        longest = max(_longest(self.repair), _longest(self.maintenance))
        begin = max(at - self.plan[0].age - longest, 0.0)
        repair = _Work(self.repair, end - begin)
        work = _Work(self.maintenance, end - begin)
        units = self._units(begin, at, end)
        live = [unit for unit in units if unit.own is not None]
        begun = [unit.begun for unit in units if unit.begun is not None]
        # The dead ones, put in as the live ones are: each in a repair from
        # then on.
        dead = [
            unit.put_in._replace(chance=self.odds * unit.put_in.chance)
            for unit in units
            if unit.new and self.odds > 0.0
        ]

        def follow(what: str) -> Any:
            """What follows from the live ones, summed."""
            each = [
                from_start(
                    one.put_in, one.put_in.chance, getattr(one.own, what)
                )
                for one in live
            ]
            return summed(each, end)

        repairs = [follow("repairing"), *repair.under_way(dead, end)]
        planned = work.under_way(begun, end)
        # The next is in as each repair is over, and what is done at an age.
        over = [(one.put_in, one.own.back) for one in live]
        each = [(repair, dead), (work, begun)]
        if self.left is not None:
            first = _Work(self.left, end), [_at(0.0, 1.0)]
            each.append(first)
            downs = planned if self.planned else repairs
            downs += first[0].under_way(first[1], end)
        some: _Some = []
        for done, starts in each:
            for one in starts:
                if done.fixed is None:
                    over.append((one, done.over))
                    continue
                back = one._replace(later=one.later + done.fixed)
                some += _from_then(back, at, end)
        back = summed(
            [from_start(one, one.chance, table) for one, table in over],
            end,
            within=_CLOSE,
        )
        some += _pieces(back.at, at, _bends(over), end, back.rate)
        if failing:
            repairs, planned = [*repairs, *planned], []

        def takes(time: Optional[Time]) -> Optional[float]:
            """How likely it is that ``time`` is some time."""
            return None if time is None else float(time[0](np.zeros(1))[0])

        leaving = Leaving(
            at / WITHIN,
            repairs,
            planned,
            follow("failed"),
            self._exactly(live, end),
            Spans(begun),
            takes(self.repair) or 0.0,
            takes(self.maintenance),
            failing,
        )
        return leaving, _together(some)

    def _units(self, begin: float, since: float, end: float) -> List[_Units]:
        """Those put in before the time ``since``, but for some that are out
        by then, as all put in before ``begin`` are; followed to ``end``."""
        from ._on_schedule import own, summed
        from ._point_availability import _bends as _turns
        from ._point_availability import _read, _running

        chain, _, schedule, _ = self.plan
        step, age, length = float(self.t[1]), chain.age, end - begin
        units = []
        if self.first is not None:
            due = np.inf if self.due is None else self.due
            cdf = self.first[0]
            unit = None
            if due > 0.0:
                unit = own(*self.first, min(due, end), self.repair, step, end)
            comes = 1.0 - float(cdf(np.array([due]))[0]) if due <= end else 0.0
            begun = _at(due, comes) if comes > 0.0 else None
            units.append(_Units(_at(0.0, 1.0), begun, unit, False))
        new = own(*self.life, min(age, length), self.repair, step, length)
        comes = 1.0 - float(self.life[0](np.array([age]))[0])

        def add(put_in: Any, then: Any) -> None:
            then = then._replace(chance=comes * then.chance)
            units.append(_Units(put_in, then if comes > 0.0 else None, new))

        # Those on schedule.
        followed = [(one.put_in, one.own.back) for one in units if one.own]
        for n in range(-1 if self.first is None else 0, chain.count + 1):
            put_in = chain.put_in_after(n)
            followed.append((put_in, new.back))
            if put_in.starts()[-1] + put_in.begins.points()[-1] >= begin:
                for some in _before(put_in, chain.due(n + 1)[0], since):
                    add(*some)
        # And the others, put in after a failure: more of them, or fewer, once
        # one on schedule may be back from one.
        returns = summed(schedule.returns, since, within=_CLOSE)
        counts = _running(self.others)
        turns = _turns(counts, self.others)

        def put_in_by(x: np.ndarray) -> np.ndarray:
            by = returns.at(x) + _read(self.t, counts, turns, x)
            return by if self.soon is None else by + self.soon.put_in(x)

        def rate(x: np.ndarray) -> np.ndarray:
            rate = returns.rate(x) + np.interp(x, self.t, self.others) / step
            return (
                rate if self.soon is None else rate + self.soon.putting_in(x)
            )

        # (They may turn as more of any of those kinds start to come.)
        bends = [_bends(followed), returns.may_jump(begin, since)]
        if self.soon is not None:
            bends.append(self.soon.times)
        every = np.concatenate(bends)
        # (Apart wherever more may start to come, for what follows from each to
        # be as close as a part of its own chance, not of that of them all.)
        for one in _pieces(put_in_by, begin, every, since, rate, at_once=0.0):
            law = None
            if isinstance(one, _Late):
                if one.chance <= _NONE:
                    continue
                law = one.law()
            times = one.time, one.time + age
            add(*(_at(time, one.chance, law) for time in times))
        return units

    def _exactly(
        self, live: List[_Units], end: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """When any of those ``live`` fail at exact times by ``end``, and with
        what chances."""
        from ._point_availability import _MAX_ATOMS, Spans, _atoms

        times, chances = [np.empty(0)], [np.empty(0)]
        for one in live:
            (cdf, splits, _), last = self.life, self.plan[0].age
            if not one.new:
                assert self.first is not None
                (cdf, splits, _), last = self.first, self.due or np.inf
            ages = _atoms(cdf, splits, min(last, end))
            if len(ages) > _MAX_ATOMS:
                continue
            age, share = np.array(ages, dtype=float).reshape(-1, 2).T
            time, chance = Spans([one.put_in]).known()
            times.append(np.add.outer(time, age).ravel())
            chances.append(np.multiply.outer(chance, share).ravel())
        return np.concatenate(times), np.concatenate(chances)
