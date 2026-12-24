"""Units under age replacement that run to plan, followed by themselves.

Under age replacement the units that each reach their age, one after another,
are maintained at nearly fixed times (``_point_availability.ChainDips``), and
a new one is put in as each maintenance is over: at that time exactly, for a
maintenance of a fixed time or none, and else within the spread of a few of
them, which may be far less than a step of the unit's grid. So its failures
and repairs start there, and stop an age later, all at once, as the next is
put in; and a unit that has failed soon after it was put in, and is back, comes
to its age soon after the others do. The unit's curve bends at every one of
those times as sharply as it does at 0 (where it has its early grids), and a
grid that spreads what starts and stops there over a step either side was off
by a tenth and more within that step.

So the units on schedule are kept out of the grid, as their maintenance is,
until each has failed and been repaired once: what is worked out for one unit
from when it is put in (``Own``, by ``unit_curve`` alone, with its early grids)
is summed over all of them (``Following``), each from the times its start may
be at (``Table.spread``). That leaves the grid the units that came after a
failure: those that fail again, and the maintenance of those that have failed
twice, which fall at times spread over two lives. Once the maintenance times
have spread the starts over many steps of the grid (``resolved``), it follows
the rest of those on schedule as well as it does these.

A repair may outlast the age many times over. Its survival function is then
brought smoothly to 0 from one age to two (``parted``), and the grid has what
is left, which starts an age after the failure and bends no more than the age
is long.
"""

import functools
from typing import Any, Callable, List, NamedTuple, Optional, Tuple

import numpy as np

#: The least steps an age has on a grid of a unit's own curve.
_STEPS = 64
#: How close a ``Table`` is to what it stands for between its times, as a part
#: of it, or (for one next to nothing) of the largest values it is made of,
#: whose last digits it is then.
_CLOSE = 1e-5
_LAST_DIGITS = 1e-14
#: How much sooner than the least step of its curve what is worked out of a
#: unit is told apart from none.
_SOONEST = 1024
#: Where what bends from each of many starts bends, summed over them: how far
#: from where it does from their mean, in their standard deviations.
_AROUND = np.array([-2.0, 0.0, 2.0])
#: A grid follows what starts at a time so spread that no ``_RESOLVED`` steps
#: of it have more than one in so many of its chance.
_RESOLVED = 8


class Table:
    """A function of the time since something started, from 0 to its ``end``
    and ``last`` after it: between the times it is given at, the cubic that
    rises or falls only as they do (PCHIP). ``pieces`` are its smooth parts,
    one after another: the times from a jump or bend to the next, and the
    values at them (the last from the left), and ``ends`` where they start and
    end. ``size`` is that of the largest values it is made of, ``least`` the
    time it may change over past where it first starts, and ``bends`` are the
    times between which it is smooth, if not those ends."""

    def __init__(
        self,
        pieces: List[Tuple[np.ndarray, np.ndarray]],
        size: float,
        least: float,
        bends: Optional[np.ndarray] = None,
    ):
        from scipy.interpolate import PchipInterpolator, PPoly

        curves = [PchipInterpolator(*piece) for piece in pieces]
        self._value = PPoly(
            np.concatenate([curve.c for curve in curves], axis=1),
            np.concatenate([[0.0], *(curve.x[1:] for curve in curves)]),
        )
        self._rate = self._value.derivative()
        self._integral = self._value.antiderivative()
        self.ends = np.array([0.0, *(times[-1] for times, _ in pieces)])
        self.size, self.least = size, least
        self.bends = self.ends if bends is None else bends
        self.end = float(self.ends[-1])
        self.last = float(pieces[-1][1][-1])
        self.total = float(self._integral(self.end))

    def at(self, y: np.ndarray) -> np.ndarray:
        return self._value(y)

    def rate(self, y: np.ndarray) -> np.ndarray:
        """The rate at which it changes at each time ``y``."""
        return self._rate(y)

    def integral(self, y: np.ndarray) -> np.ndarray:
        """Its integral from 0 to each time ``y``, up to its end."""
        return self._integral(y)

    def spread(self, laws: List[Tuple[np.ndarray, np.ndarray]]) -> "Table":
        """The sum of it from each of many starts, as one smooth function of
        the time: from some that are, by each of ``laws``, late by one of its
        times (in order) with that one's chance (or less that one, for a
        chance below 0)."""
        late, chances = np.concatenate(laws, axis=1)
        end = self.end + float(late.max())
        edges, bends, least = [self.bends], [self.bends], []
        for times, chance in laws:
            total = float(chance.sum())
            mean = float(chance @ times) / total
            width = np.sqrt(float(chance @ (times - mean) ** 2) / total)
            # It changes fastest from where it first bends, and about where
            # it does from the mean start; and, but for a time known exactly,
            # over no less than from one of the starts to the next.
            edges += [self.bends + times[0], self.bends + mean]
            around = np.add.outer(self.bends + mean, width * _AROUND)
            bends.append(around.ravel())
            gaps = np.diff(times)
            least.append(np.median(gaps) if len(gaps) else self.least)

        def summed(y: np.ndarray) -> np.ndarray:
            since = np.subtract.outer(y, late)
            values = self.at(np.clip(since, 0.0, self.end))
            return np.where(since < 0.0, 0.0, values) @ chances

        size, shortest = self.size, float(min(least))
        at = apart(np.concatenate(edges), end)
        return Table(
            sampled(summed, at, shortest, size),
            size,
            shortest,
            np.append(np.clip(np.concatenate(bends), 0.0, end), end),
        )


def apart(times: np.ndarray, end: float) -> np.ndarray:
    """The different ones of ``times`` up to ``end``, in order, and it."""
    times = np.unique(np.append(times[times < end], end))
    return times[np.append(True, np.diff(times) > 1e-12 * end)]


def sampled(
    function: Callable, edges: np.ndarray, least: float, size: float
) -> list:
    """The pieces of the ``Table`` of ``function``, which is smooth between
    each of ``edges`` and the next, and made of values of up to ``size``: at
    times ever closer to them, and then at the thirds of what is between any
    two of those that the cubic does not follow it between (see ``_CLOSE``),
    unless that is ``least`` or less."""
    from scipy.interpolate import PchipInterpolator

    pieces = []
    for start, stop in zip(edges[:-1], edges[1:]):
        width, before = stop - start, np.nextafter(stop, 0.0)
        count = int(np.ceil(np.log2(max(width / least, 2.0))))
        near = width * 0.5 ** np.arange(1, count + 1)
        times = np.concatenate([[start, stop], start + near, stop - near[1:]])
        times = np.unique(times)
        values = function(np.minimum(times, before))
        cut = np.ones(len(times) - 1, dtype=bool)
        while cut.any():
            at = np.flatnonzero(cut)
            thirds = np.outer(np.diff(times)[at], [1.0 / 3.0, 2.0 / 3.0])
            thirds += times[at, None]
            found = function(thirds.ravel())
            read = PchipInterpolator(times, values)(thirds.ravel())
            close = _CLOSE * np.abs(found) + _LAST_DIGITS * size
            after = np.repeat(at + 1, 2)
            times = np.insert(times, after, thirds.ravel())
            values = np.insert(values, after, found)
            parts = 1 + 2 * cut
            far = np.abs(read - found) > close
            cut[at] = far.reshape(-1, 2).any(axis=1)
            cut = np.repeat(cut, parts) & (np.diff(times) > least)
        pieces.append((times, values))
    return pieces


class Following:
    """What follows from many starts, summed. Each of ``groups`` is of so
    many (``numbers``) that start at each of some ``times``, in order, each
    worth what a ``Table`` says from then on, and nothing before."""

    def __init__(self, groups: List[Tuple[np.ndarray, np.ndarray, Table]]):
        self.groups = groups

    def _summed(
        self, x: np.ndarray, value: Callable, past: Callable, side="right"
    ) -> np.ndarray:
        """The sum of ``value(table, y)``, ``y`` the time since each start up
        to each ``x`` (before it, for a ``side`` of ``"left"``) that is not
        past its end by then, and, of each that is, what ``past(table)`` says
        it comes to at its end and the rate it goes on at from there."""
        order = np.argsort(x, kind="stable")
        ordered = x[order]
        out = np.zeros(len(x))
        for times, numbers, table in self.groups:
            ends = times + table.end
            first, last = np.searchsorted(ordered, [times[0], ends[-1]])
            at = ordered[first:last]
            begun = np.searchsorted(times, at, side=side)
            over = np.searchsorted(ends, at, side="right")
            over = np.minimum(over, begun)
            for later in range(int((begun - over).max(initial=0))):
                on = np.flatnonzero(over + later < begun)
                start = over[on] + later
                y = np.minimum(at[on] - times[start], table.end)
                out[first + on] += numbers[start] * value(table, y)
            # Those past their ends: how many, and the sum of their ends.
            level, rate = past(table)
            count = np.append(0.0, np.cumsum(numbers))
            moment = np.append(0.0, np.cumsum(numbers * ends))
            level, moment = level * count - rate * moment, rate * count
            out[first:last] += level[over] + moment[over] * at
            out[last:] += level[-1] + moment[-1] * ordered[last:]
        summed = np.empty(len(x))
        summed[order] = out
        return summed

    def at(self, x: np.ndarray) -> np.ndarray:
        """The sum at each time ``x``, of the starts up to it."""
        return self._summed(x, Table.at, lambda table: (table.last, 0.0))

    def before(self, x: np.ndarray) -> np.ndarray:
        """The sum at each time ``x``, of the starts before it."""
        return self._summed(
            x, Table.at, lambda table: (table.last, 0.0), side="left"
        )

    def integral(self, x: np.ndarray) -> np.ndarray:
        """The integral of ``at`` from 0 to each ``x``."""
        return self._summed(
            x, Table.integral, lambda table: (table.total, table.last)
        )

    def rate(self, x: np.ndarray) -> np.ndarray:
        """The rate at which ``at`` changes at each ``x``."""
        return self._summed(x, Table.rate, lambda _: (0.0, 0.0))

    def knots(self, start: float, stop: float) -> np.ndarray:
        """Times in ``[start, stop]`` between which it is smooth."""
        return self._from_each(start, stop, lambda table: table.bends)

    def may_jump(self, start: float, stop: float) -> np.ndarray:
        """The times in ``[start, stop]`` at which it may jump: where a
        smooth part of what follows from a start ends."""
        return self._from_each(start, stop, lambda table: table.ends)

    def _from_each(
        self, start: float, stop: float, after: Callable
    ) -> np.ndarray:
        """The times in ``[start, stop]`` that are one of ``after(table)``
        after a start."""
        parts = [np.empty(0)]
        for times, _, table in self.groups:
            first = np.searchsorted(times, start - table.end)
            last = np.searchsorted(times, stop, side="right")
            each = np.add.outer(times[first:last], after(table))
            parts.append(each.ravel())
        out = np.concatenate(parts)
        return out[(out >= start) & (out <= stop)]


class Own(NamedTuple):
    """A unit from when it is put in to when it is back from its first
    failure's repair or, unless it fails, comes to its age: by the time since,
    the chance that it is in that repair, that it is back from it (having had
    time to fail), and that it has failed."""

    repairing: Table
    back: Table
    failed: Table


class Counted(NamedTuple):
    """The events of the units on schedule: how many of those back from a
    repair have started the maintenance at their age (``begun``); the
    ``failures`` of those put in after a maintenance; and when those are
    ``put_in``, where that is known exactly, and how many of them are dead on
    arrival."""

    begun: Following
    failures: Following
    put_in: Tuple[np.ndarray, np.ndarray]


class OnSchedule(NamedTuple):
    """What follows from the units on schedule (see this module): the
    ``repairs`` of the first failure of each; how many of those back from one
    are in the maintenance at their age (``under_way``); and their events
    (``counted``), worked out when they are first asked for."""

    repairs: Following
    under_way: Following
    counted: Callable[[], Counted]


def resolved(chain: Any, step: float) -> int:
    """How many maintenances of ``chain`` (a ``ChainDips``), the first aside,
    spread the times of those after them so far that a grid of ``step``
    follows what starts then (see ``_RESOLVED``): all it has, if none do."""
    for n in range(1, chain.count + 1):
        _, exact, late, chances = chain.sum_of(n)
        by = np.append(0.0, np.cumsum(chances))
        last = np.searchsorted(late, late + _RESOLVED * step, side="right")
        within = (by[last] - by[:-1]).max(initial=0.0)
        if max(exact / _CLOSE, _RESOLVED * within) <= 1.0:
            return n
    return chain.count


def parted(
    sf: Callable, splits, age: float
) -> Tuple[Tuple[Callable, Any], Optional[Tuple[Callable, Any]]]:
    """A down time in two, each a survival function and the times it changes
    quickly at: ``sf`` (quantiles ``splits``) brought smoothly to 0 from
    ``age`` to twice it, and the rest (None, where all but none last less
    than ``age``)."""
    from ._point_availability import _NEVER

    q = np.asarray(splits, dtype=float)
    q = q[np.isfinite(q) & (q > 0.0)]
    if float(np.asarray(sf(np.array([age])))[0]) <= _NEVER:
        return (sf, q), None

    def left_out(s):
        u = np.clip(np.asarray(s, dtype=float) / age - 1.0, 0.0, 1.0)
        return u**3 * (10.0 - 15.0 * u + 6.0 * u**2)

    ages = np.linspace(age, 2.0 * age, 17)
    return (
        lambda s: (1.0 - left_out(s)) * sf(s),
        np.union1d(q[q < 2.0 * age], ages),
    ), (lambda s: left_out(s) * sf(s), np.union1d(q[q > age], ages))


def own(
    cdf: Callable, splits, due: float, repair: tuple, step: float, end: float
) -> Own:
    """The ``Own`` of a unit of life ``cdf`` (quantiles ``splits``) that comes
    to its age at ``due``, and of ``repair`` (its survival function and
    quantiles), to ``end`` at most: from ``unit_curve`` alone, on a grid of
    ``step`` or less and its early grids, from when it can first fail."""
    from ._point_availability import (
        First,
        _atoms,
        _capped,
        _ended,
        _guaranteed,
        unit_curve,
    )

    sf, sf_splits = repair
    begin = _guaranteed(cdf, splits, np.linspace(0.0, due, 1025), due)
    life = First(cdf, splits).after(begin)
    assert life.cdf is not None
    due = due - begin
    last = due + min(float(np.max(sf_splits, initial=0.0)), end)
    # ``due`` is on the grid's points or, within its first steps, on those of
    # the early grids that are fine enough beside it.
    steps = float(np.ceil(due / step - 1e-9))
    if steps < _STEPS:
        finer = np.floor(np.log(_STEPS * step / due) / np.log(4.0) + 1e-9)
        steps = _STEPS / 4.0**finer
    curve = unit_curve(
        life.cdf,
        life.splits,
        sf,
        sf_splits,
        due / steps,
        int(np.ceil(last * steps / due)) + 2,
        age=due,
        alone=True,
    )
    failed = _capped(life.cdf, due, float(life.cdf(np.array([due]))[0]))
    # It may jump or bend where failures start or stop, or happen at an
    # exact time, and an exact repair time after that.
    starts = np.array([0.0, due, *(at for _, at, _, _ in curve.dips)])
    exact = [r for r, _ in _atoms(_ended(sf), sf_splits, last)]
    after = np.add.outer(starts, exact).ravel()
    edges = apart(np.concatenate([starts, after]), last)
    finest = curve
    while finest.early is not None:
        finest = finest.early
    least = float(finest.times[1])

    def table(function: Callable, size: Callable) -> Table:
        largest = float(np.max(size(curve.times)))
        # (What has failed is known within a step too, however soon.)
        pieces = sampled(function, edges, least / _SOONEST, largest)
        if begin > 0.0:
            pieces = [(begin + times, values) for times, values in pieces]
            pieces.insert(0, (np.array([0.0, begin]), np.zeros(2)))
        return Table(pieces, largest, least)

    # (One dead on arrival and replaced in no time is back at once: the unit
    # is then another, put in at the same time.)
    at_once = float((failed(np.zeros(1)) - curve.down_at(np.zeros(1)))[0])
    return Own(
        table(curve.down_at, curve.down_at),
        table(lambda y: failed(y) - curve.down_at(y) - at_once, failed),
        table(failed, failed),
    )


def on_schedule(
    chain: Any,
    follow: int,
    link: float,
    units: float,
    first: Optional[Tuple[Callable, Any]],
    new: Tuple[Callable, Any],
    repair: Tuple[Callable, Any],
    step: float,
    end: float,
) -> OnSchedule:
    """What follows from the units on schedule up to ``end``, those that
    ``chain`` (a ``ChainDips``) has the maintenance of, each reaching its age
    after another with probability ``link``: the first, and the ``follow``
    after it.

    ``first`` is the life of the unit up at 0 (its CDF and quantiles; None
    for a new one, which is then like those put in after a maintenance), and
    ``new`` theirs; ``units`` of them are put in at once (one, but for those
    dead on arrival and repaired in no time). ``repair`` is the time of their
    repairs, and ``step`` the grid's.

    The unit put in after the ``n``-th maintenance starts as that ends. A
    unit back from the one failure there has been since 0 comes to its age
    ``n`` maintenance times after the ages of all those before it that
    reached theirs: at the ``n``-th maintenance's own time less one of them,
    and later by the time from when the one that failed was put in to when it
    was back. That one may have been any of them (but for the first unit, if
    it was not new, whose failure is followed by itself)."""
    sums = [chain.sum_of(n) for n in range(follow + 2)]
    spreads: dict = {}

    def summed(starts: list) -> Following:
        """The sum of a ``Table`` from each of ``starts``: when it is but for
        the first so many maintenance times, how many start then, of how many
        times that is (and less, those of how many), and the ``Table``."""
        exact: dict = {}
        groups = []
        for due, number, of, table in starts:
            if due + sums[of[0]][0] > end:
                continue
            known, laws = [], []
            for n, sign in zip(of, [1.0, -1.0]):
                least, atom, late, chances = sums[n]
                if atom:
                    known.append((least, sign * atom))
                if len(late):
                    laws.append(np.array([least + late, sign * chances]))
            if laws and len(of) > 1:
                # (What one sum leaves of another is a table of its own,
                # which keeps the digits of a small one.)
                laws += [np.array([each]).T for each in known]
                known = []
            for least, atom in known:
                each = exact.setdefault(id(table), (table, []))[1]
                each.append((due + least, number * atom))
            if laws:
                if (id(table), of) not in spreads:
                    spreads[id(table), of] = table.spread(laws)
                start = np.array([due]), np.array([number])
                groups.append((*start, spreads[id(table), of]))
        for table, each in exact.values():
            times, numbers = np.array(sorted(each)).T
            groups.append((times, numbers, table))
        return Following(groups)

    unit = own(*new, min(chain.age, end), repair, step, end)
    starts, back = [], []
    for n in range(follow + 1):
        due, chance = chain.due(n)
        starts.append((due, units * chance, (n + 1,)))
        back.append((due, units * chance * (n + (first is None)), n, unit))
    if follow < chain.count:
        starts.pop()  # those put in from then on are the grid's
    later, later_unit = list(starts), unit
    if first is None:
        starts.insert(0, (0.0, units, (0,)))
    repairs = [(*start, unit.repairing) for start in starts]
    if first is not None and chain.first_due > 0.0:
        due = min(chain.first_due, end)
        unit = own(*first, due, repair, step, end)
        repairs.insert(0, (0.0, 1.0, (0,), unit.repairing))
        for n in range(follow + 1):
            back.append(((n + 1) * chain.age, link ** (n + 1), n, unit))

    @functools.cache
    def counted() -> Counted:
        known = [
            (due + sums[n][0], number * sums[n][1])
            for due, number, (n,) in later
        ]
        times, numbers = np.array(known).reshape(-1, 2).T
        failed = later_unit.failed
        return Counted(
            summed([(due, k, (n,), one.back) for due, k, n, one in back]),
            summed([(*start, failed) for start in later]),
            (times, numbers * failed.at(np.zeros(1))),
        )

    return OnSchedule(
        summed(repairs),
        summed([(due, k, (n, n + 1), one.back) for due, k, n, one in back]),
        counted,
    )
