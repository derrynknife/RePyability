"""What a unit does just after the moments at which failures start to come.

The units put into service at one time can first fail at one time, once what
their life is guaranteed for is over, and they come to their age at one time,
where new ones take their place. So the chance that a unit has failed for the
``n``-th time starts to rise at known times: its *moments*. A grid sized by the
life puts some of those failures a step too soon and some a step too late.
That is next to nothing, but so is all there is just after a moment, at times:
once the units put in together have failed and been repaired, next to none is
down, or fails, until they can fail again; and new ones may fail far more
often at first than the ones they replace.

A life ends in a failure, by its law ``F``, less what of it would come after
its age ``T``: by ``y`` after that, ``F(T + y) - F(T)``. Or it ends at its
age, with the chance ``S = 1 - F(T)``. So a unit's ``n``-th failure, if it has
come to its age ``a`` times before it, in whatever order, is by

``C(n - 1 + a, a) S ** a`` times ``C(n, i) (-1) ** i``, for each ``i``,

of a *way* to it: ``n - i`` lives by ``F`` and ``i`` of those that would go on
past their age, the ``n - 1`` repairs between them, and the maintenance at each
of the ages. Those times are independent, and none is sooner than it can be: a
way starts at a moment, the sum of the least they can be.

So long after a moment as ``y``, how many have come by a way takes nothing but
how each of its times goes on from its least. It is worked out from there on
grids that each have a quarter of the step of the one before, and takes the
place of what the unit's own grid has of it, the same sums on that grid's step
(``Moments``).

Where every repair takes the same time, those that failed all but at once are
back all but at once, another moment; and those put in then may be dead on
arrival, and are back as long after that, ... Each number of dead ones so far
is then taken by itself: what there is of a way, so many repairs later, as
often as that many come before its live ones (``Repeated``).
"""

import functools
import itertools
import math
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Tuple,
)

import numpy as np
from scipy.special import comb
from scipy.stats import nbinom

from repyability.rbd._first_cells import _AT_A_RATE, _starts
from repyability.rbd._point_availability import (
    _atoms,
    _bends,
    _cells,
    _curved,
    _grid_moments,
    _guaranteed,
    _lag_kernels,
    _lasting,
    _lattice,
    _running,
    _Spectra,
    _survival_weights,
    _time_range,
)
from repyability.utils.vectors import convolved, since_dates

#: The finer grids: so many, each of a step so many times smaller, and of so
#: many steps.
_GRIDS, _RATIO, _STEPS = 24, 4, 1024
#: Failures of which the unit's own grid is off by less than this part of all
#: that come in the same step are left as they are, and so are any that next
#: to none has in a step. (That grid is off by about ``_OFF`` times what it has
#: of them, over the square of the steps since the moment.) What is down
#: follows from the failures before: its part is no larger.
_SHARE, _OFF, _LEAST = 3e-5, 10.0, 1e-15
#: The part of itself by which that grid may be off for a way that takes from
#: one that is followed, or it is followed there too.
_CLOSE = 1e-9
#: The share of the failures in a step that come in its first half, from which
#: on they come ever more slowly (at a constant rate, half do).
_HALF = 0.51
#: The chance of more units dead on arrival than are looked at one by one.
_NONE = 1e-13
#: Those are, for so many times as long as they take: later a grid's own steps
#: tell when each of them is back.
_FAR = 8.0
#: The part of an age within which lives that would go on past it end.
_WIDTH = 8.0
#: How many steps before another way starts one is followed again.
_BEFORE = 16
#: How many of the values that are read off a grid it keeps.
_KEPT = 64
#: How many ages from 0 on that is looked at after.
_LOOKED_AT = np.append(np.arange(8), 2 ** np.arange(3, 40))


def _over(y: np.ndarray) -> np.ndarray:
    """The CDF of no time."""
    return np.ones(len(y))


class Time(NamedTuple):
    """A time that is at least ``least``: the CDF ``cdf`` of what it is past
    that, and its quantiles ``splits``."""

    least: float
    cdf: Callable = _over
    splits: np.ndarray = np.empty(0)

    @property
    def fixed(self) -> bool:
        """Whether it is always the same."""
        return self.cdf is _over

    @classmethod
    def past(cls, cdf: Callable, splits, least: float) -> "Time":
        """What of the time of the CDF ``cdf`` (quantiles ``splits``) comes
        after ``least``."""
        before = float(cdf(np.array([least]))[0])
        splits = np.asarray(splits, dtype=float)
        return cls(
            least,
            lambda y: np.asarray(cdf(least + y), dtype=float) - before,
            splits[np.isfinite(splits) & (splits > least)] - least,
        )

    @classmethod
    def of(cls, sf: Callable, splits) -> "Time":
        """That of survival function ``sf`` (quantiles ``splits``)."""
        least, more = _lasting(sf, splits)
        if more is None:
            return cls(least)
        return cls(least, lambda y: 1.0 - more.sf(y), more.splits)

    def from_0(self) -> "Time":
        """It by how long it is, not by how much longer than its least."""

        def over(y: np.ndarray) -> np.ndarray:
            after = np.maximum(y - self.least, 0.0)
            return np.where(y >= self.least, self.cdf(after), 0.0)

        splits = np.append(self.least, self.least + self.splits)
        return Time(0.0, over, splits)

    def point(self, h: float) -> float:
        """The last point of a unit's own grid, of ``h``, by its least."""
        return h * math.floor(self.least / h + 1e-6)

    def on(self, h: float, cells: int, own: bool) -> "_On":
        """It on a grid of so many ``cells`` of ``h``, from its least on or,
        on a unit's ``own`` grid, from the point before."""
        into = max(self.least - self.point(h), 0.0) if own else 0.0

        def over(y: np.ndarray) -> np.ndarray:
            by = np.asarray(self.cdf(np.maximum(y - into, 0.0)), dtype=float)
            return np.where(y >= into, by, 0.0)

        t = h * np.arange(cells + 1)
        splits = np.append(into, into + self.splits)
        if not own:
            # (Closing in on its least, from where it may rise with no bound:
            # the unit's own grid does not.)
            splits = np.append(splits, h * 0.5 ** np.arange(0, 45))
        lattice = _lattice(*_cells(over, t, np.unique(splits)))
        return _On(lattice, over(t))


class _On(NamedTuple):
    """How much of a time is on each point of a grid, and the chance that it
    is over by it."""

    each: np.ndarray
    over: np.ndarray


class Down(NamedTuple):
    """A time that a unit is down for: the survival function ``sf`` and its
    quantiles, and the ``time`` that they are of."""

    sf: Callable
    splits: Any
    time: Time

    @classmethod
    def of(cls, down: Optional[Tuple[Callable, Any]]) -> Optional["Down"]:
        """That of the survival function and quantiles ``down`` (None, if it
        is no time at all)."""
        if down is None or not np.any(down[0](np.zeros(1)) > 0.0):
            return None
        return cls(*down, Time.of(*down))

    @classmethod
    def of_length(cls, time: float) -> "Down":
        """One that is always the same ``time``."""
        return cls(
            lambda y: np.where(y < time, 1.0, 0.0),
            np.array([time]),
            Time(time),
        )


class Start(NamedTuple):
    """How a new unit may come to be put in, from 0 on: once the ``times`` have
    passed, one after another, of which ``failed`` were lives that ended in a
    failure. So many do as ``weight`` says (below 0: those that another start
    has too many)."""

    weight: float
    failed: int
    times: List[Time]


class Way(NamedTuple):
    """A way to a failure, or (``kept``) to an age: from the ``start`` of that
    number on, so many ``failures``, that one too, of which ``past`` are of
    lives that would go on past their age. Or on to when the maintenance at
    that age is ``over``."""

    start: int
    failures: int
    past: int
    kept: bool
    over: bool = False


class Repeated(NamedTuple):
    """Repairs that all take the same ``time``, where the unit put in after
    one is ``dead`` on arrival by that chance, and is repaired in turn: one
    that is live is in after so many times it as there are dead ones, and one
    more."""

    time: float
    dead: float

    def chances(self, lives: int) -> Tuple[np.ndarray, np.ndarray]:
        """The chance that 0, 1, 2, ... dead ones come before that many live
        ones, all told; and how many more are in a repair once so many times
        ``time`` have passed since the last of those would have come without
        them, than were before."""
        if not self.time:
            return np.ones(1), np.zeros(1)
        live = 1.0 - self.dead
        most = int(nbinom.isf(_NONE, lives + 1, live)) if self.dead else 0
        number = np.arange(most + 2)
        # (Each dead one before the last live one, or put in after it.)
        begun = nbinom.pmf(number[:-1], lives + 1, live) / live
        more = np.diff(np.concatenate([[0.0], begun, [0.0]]))
        return nbinom.pmf(number, lives, live), more


class Unit(NamedTuple):
    """A unit: its ``starts``, the ``life`` of a new one, but for its ``age``,
    which it comes to with the chance ``reaches`` (None: it never does), and
    what of that life would come ``past`` it; the time it is down for a
    ``repair`` and, at an age, for its ``maintenance``, and then until a live
    one is in, ``again`` (None: no time); and how many that are dead on
    arrival, and replaced at once, come before each that is not, ``odds``."""

    starts: List[Start]
    life: Time
    repair: Optional[Down] = None
    maintenance: Optional[Down] = None
    again: Optional[Down] = None
    age: Optional[Time] = None
    past: Optional[Time] = None
    reaches: float = 0.0
    odds: float = 0.0

    @property
    def repaired(self) -> Time:
        """The time a repair takes."""
        return Time(0.0) if self.repair is None else self.repair.time

    @property
    def maintained(self) -> List[Time]:
        """From when one comes to its age to when the next is in."""
        lasting = (self.maintenance, self.again)
        return [each.time for each in lasting if each is not None]

    @property
    def cycle(self) -> List[Time]:
        """From when one is put in to that, by way of its age."""
        return [] if self.age is None else [self.age, *self.maintained]

    def ways(self, failures: int) -> Iterator[Way]:
        """The ways to the unit's failure of that number, and to an age after
        it."""
        kinds = (False,) if self.age is None else (False, True)
        for k, start in enumerate(self.starts):
            from_then = failures - start.failed
            most = from_then if self.past is not None else 0
            for past, kept in itertools.product(range(most + 1), kinds):
                yield Way(k, from_then, past, kept)

    def begins(self, way: Way, of: Callable) -> Tuple[float, float]:
        """When the ``way`` starts, if it comes to no age before, and how much
        later it does for each: every time taking ``of`` it."""
        lives = way.failures - way.past
        repairs = way.failures - (not way.kept)
        first = sum(of(time) for time in self.starts[way.start].times)
        first += lives * of(self.life) + repairs * of(self.repaired)
        if way.past:
            first += way.past * of(self.past)
        if way.kept:
            first += of(self.age)
        return first, sum(of(time) for time in self.cycle)

    def chances(self, way: Way, most: int) -> np.ndarray:
        """How many come by the ``way``, having come to 0, 1, ... ``most``
        ages before."""
        ages = np.arange(most + 1.0)
        spread = way.failures - (not way.kept)
        signed = comb(way.failures, way.past) * (-1.0) ** way.past
        out = signed * comb(spread + ages, spread)
        out *= self.reaches ** (ages + way.kept)
        return self.starts[way.start].weight * out


@dataclass(frozen=True)
class _Read:
    """Values at the points of a grid of ``h``, the first a step before its
    start, and how each cell bends (see ``_point_availability._read``)."""

    h: float
    values: np.ndarray
    bends: np.ndarray

    def _in(self, y: np.ndarray) -> Tuple[np.ndarray, ...]:
        """How far into its cell each time ``y`` after the start is, the value
        at the start of the cell, its rise and its bend, and which it is."""
        cells = y / self.h + 1.0
        k = np.clip(np.floor(cells).astype(int), 0, len(self.bends) - 1)
        s = np.clip(cells - k, 0.0, 1.0)
        start = self.values[k]
        return s, start, self.values[k + 1] - start, self.bends[k], k

    def at(self, y: np.ndarray) -> np.ndarray:
        """The value at each ``y``."""
        s, start, rise, bend, _ = self._in(y)
        return start + s * (rise + (1.0 - s) * bend)

    def rate(self, y: np.ndarray) -> np.ndarray:
        """How fast it changes: as its parabola does, and with what a
        parabola leaves out, by how the cells on either side bend."""
        s, _, rise, bend, k = self._in(y)
        last = len(self.bends) - 1
        more = self.bends[np.maximum(k - 1, 0)]
        more = more - self.bends[np.minimum(k + 1, last)]
        more *= (1.0 - 6.0 * s * (1.0 - s)) / 12.0
        return (rise + (1.0 - 2.0 * s) * bend + more) / self.h

    def bend(self, y: np.ndarray) -> np.ndarray:
        """How the cell that each ``y`` is in bends."""
        return self._in(y)[3]

    def rise(self, y: np.ndarray) -> np.ndarray:
        """How much it rises across that cell."""
        return self._in(y)[2]

    def after(self, y: np.ndarray) -> np.ndarray:
        """Its value at the end of that cell."""
        return self.values[self._in(y)[4] + 1]

    def integral(self, y: np.ndarray) -> np.ndarray:
        """Its integral to each ``y``."""
        s, start, rise, bend, k = self._in(y)
        within = s * (start + s * (0.5 * rise + (0.5 - s / 3.0) * bend))
        return self.h * (self._before[k] + within)

    @functools.cached_property
    def _before(self) -> np.ndarray:
        """Its integral to each point, in cells."""
        cells = self.values[:-1] + 0.5 * np.diff(self.values)
        return np.append(0.0, np.cumsum(cells + self.bends / 6.0))

    def later(self, by: np.ndarray, sum: Callable) -> "_Read":
        """It for what comes a time on the lattice ``by`` later (``sum``: how
        two are added up)."""
        values = np.append(0.0, sum(self.values[1:], by))
        return _Read(self.h, values, sum(self.bends, by))

    def plus(self, other: "_Read") -> "_Read":
        """The sum of the two."""
        values = self.values + other.values
        return _Read(self.h, values, self.bends + other.bends)


def _summed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The lattice of the sum of two times on lattices ``a`` and ``b``."""
    return convolved(a, b)[: len(a)]


class _Grid:
    """The ways of a ``unit`` on a grid of so many ``cells`` of ``h`` (its
    ``own``: see ``Time.on``), each from its start."""

    def __init__(self, unit: Unit, h: float, cells: int, own: bool):
        self.unit, self.h, self.own = unit, h, own
        self.nothing = np.zeros(cells + 1)
        self.nothing[0] = 1.0
        #: How two times are added up: by FFT, where that is faster.
        self.sum: Callable = _summed
        if cells > 2 * _STEPS:
            self.sum = _Spectra(cells + 1).convolve
        self.life = self._on(unit.life)
        self.repair = self._on(unit.repaired).each
        self.past = None if unit.past is None else self._on(unit.past)
        self.cycle = self._after(unit.cycle)
        #: Whether what comes after an age is other than before it, but later.
        self.spreads = not np.array_equal(self.cycle, self.nothing)
        self.put_in = functools.cache(self._put_in)
        self.lasts = functools.cache(self._lasts)
        self.come = functools.cache(self._come)
        self.ages = functools.cache(self._ages)
        self.read = functools.lru_cache(_KEPT)(self._read)

    def _on(self, time: Time) -> _On:
        return time.on(self.h, len(self.nothing) - 1, self.own)

    def _after(self, times: List[Time]) -> np.ndarray:
        """When all the ``times`` have passed, one after another."""
        each = (self._on(time).each for time in times)
        return functools.reduce(self.sum, each, self.nothing)

    def _put_in(self, start: int, failures: int, past: int) -> np.ndarray:
        """When one is put in after so many ``failures`` from the ``start`` of
        that number on, ``past`` of them of lives past their age."""
        if not failures:
            return self._after(self.unit.starts[start].times)
        life = self.life if past < failures else self.past
        assert life is not None
        before = self.put_in(start, failures - 1, past - (past == failures))
        return self.sum(self.sum(before, life.each), self.repair)

    def _lasts(self, kind: str) -> Tuple[np.ndarray, np.ndarray]:
        """How likely a down time of that ``kind`` is to be under way at each
        point, and over the cell before it, for one that starts at the first
        (spread over its hat)."""
        down = getattr(self.unit, kind)
        cells = len(self.nothing) - 1
        edges = self.h * np.arange(cells + 2)
        hat = _survival_weights(down.sf, edges[:-1], down.splits)[2]
        moments = _grid_moments(down.sf, edges, down.splits, 3)
        moments = np.append(np.zeros((3, 1)), moments, axis=1)
        return hat, _lag_kernels(moments)[0] / self.h

    def _down(self, starts: np.ndarray, kind: str) -> Optional[_Read]:
        """How many are down for a time of that ``kind`` after its
        ``starts`` (None: it is no time)."""
        if getattr(self.unit, kind) is None:
            return None
        hat, over = self.lasts(kind)
        down = np.append(0.0, self.sum(starts, hat))
        bends = 6.0 * self.sum(starts, over) - 3.0 * (down[:-1] + down[1:])
        return _Read(self.h, down, bends)

    def _ages(self, ages: int) -> np.ndarray:
        """How much later one starts after so many ``ages`` than after none,
        but for the least it can be."""
        if ages < 2:
            return self.cycle if ages else self.nothing
        half = ages // 2
        return self.sum(self.ages(half), self.ages(ages - half))

    def _lives(self, way: Way) -> Iterator[Tuple[np.ndarray, _On]]:
        """The last of the lives of a ``way`` to a failure, one that ends by
        its age or one that would go on past it: when it starts, and it."""
        before = way.failures - 1
        for past, life in ((0, self.life), (1, self.past)):
            share = comb(before, way.past - past)
            if share and life is not None:
                share /= comb(way.failures, way.past)
                put_in = self.put_in(way.start, before, way.past - past)
                yield share * put_in, life

    def _come(self, way: Way) -> np.ndarray:
        """How many come at each point by the ``way``, if they come to no age
        before."""
        if way.over:
            come = self.come(way._replace(over=False))
            if self.unit.maintenance is None:
                return come
            return self.sum(come, self._on(self.unit.maintenance.time).each)
        if way.kept:
            assert self.unit.age is not None
            put_in = self.put_in(way.start, way.failures, way.past)
            return self.sum(put_in, self._on(self.unit.age).each)
        each = (self.sum(at, life.each) for at, life in self._lives(way))
        return functools.reduce(np.add, each)

    def _read(self, way: Way, ages: int, what: str) -> Optional[_Read]:
        """``what`` there is of the ``way``, after so many ``ages``: how many
        have come (``"count"``), how fast they do (``"rate"``), and how many
        are down for it, all of them (``"down"``) and those that have failed,
        or wait for one that is live (``"failed"``). None: none is."""
        if ages:
            once = self.read(way, 0, what)
            if once is None:
                return None
            return once.later(self.ages(ages), self.sum)
        come = self.come(way)
        if what not in ("count", "rate"):
            if way.kept:
                return self._maintained(come, what)
            return self._down(come, "repair")
        # (Those dead on arrival come at once, each before one that is not.)
        odds = 0.0 if way.kept else self.unit.odds
        on = np.append(0.0, (1.0 + odds) * come)
        if what == "rate":
            curved = np.zeros(len(come))
            if not self.own:
                # (By the points either side of a cell, but of its start.)
                sides = on[1:-3] + on[4:]
                curved[2:-1] = 0.25 * (on[2:-2] + on[3:-1] - sides)
            return _Read(self.h, on / self.h, curved / self.h)
        by = _running(come)
        if self.own:
            # (There is something before the unit's own grid's point.)
            by[0] = 0.5 * come[0]
        if not way.kept:
            by *= odds
            for put_in, life in self._lives(way):
                by += self.sum(put_in, life.over)
        count = np.append(0.0, by)
        return _Read(self.h, count, _bends(count, on)[:-1])

    def _maintained(self, come: np.ndarray, what: str) -> Optional[_Read]:
        """How many are down after they ``come`` to an age, or
        (``"failed"``) only until one that is live is in."""
        kept = self._down(come, "maintenance") if what == "down" else None
        if self.unit.maintenance is not None:
            lasts = self.unit.maintenance.time.from_0()
            come = self.sum(come, self._on(lasts).each)
        waiting = self._down(come, "again")
        if kept is None or waiting is None:
            return kept if waiting is None else waiting
        return kept.plus(waiting)


class _Moments(NamedTuple):
    """When a ``way`` starts, after 0, 1, ... ages (``first``, and ``every``
    so much later), and when it does on the unit's own grid; and how many
    come by it for each (``chances``). It is followed from ``later`` than its
    start on, for so long as ``lasts``: most closely just after each of the
    times since its start that are ``sharp``."""

    way: Way
    first: float
    every: float
    own_first: float
    own_every: float
    chances: np.ndarray
    later: float
    lasts: float
    sharp: Tuple[float, ...] = ()

    def early(self, ages: Any) -> Any:
        """How much sooner it starts on the unit's own grid, after so many
        ``ages``: each time does on a point."""
        by = self.every - self.own_every
        return self.first - self.own_first + ages * by


class _Spans(NamedTuple):
    """The times over which the ways are followed, one after each number of
    ``ages`` that any of them has come to, which it does at its ``start``:
    each is read from as soon as ``since`` ``until`` then; those of a way
    together, from ``bounds`` of its number on."""

    ages: np.ndarray
    start: np.ndarray
    since: np.ndarray
    until: np.ndarray
    chances: np.ndarray
    bounds: np.ndarray

    @classmethod
    def of(cls, ways: List[_Moments], before: float) -> "_Spans":
        """Those of the ``ways``, each read from so long ``before`` it starts
        on a grid that has some of what comes just after a moment then."""
        rows, sizes = [np.empty((5, 0))], [0]
        for each in ways:
            ages = np.arange(len(each.chances))
            start = each.first + ages * each.every
            begun = start + each.later
            # (Only rounding may tell a time from the start, or the end.)
            since = begun * (1.0 - 1e-12)
            if before and not each.later:
                since = begun - before - each.early(ages[-1])
            until = (begun + each.lasts) * (1.0 - 1e-12)
            rows.append(np.array([ages, start, since, until, each.chances]))
            sizes.append(len(ages))
        ages, start, since, until, chances = np.concatenate(rows, axis=1)
        bounds = np.cumsum(sizes)
        return cls(ages.astype(int), start, since, until, chances, bounds)


def _alike(ages: np.ndarray, spread: bool) -> Iterator[Tuple[Any, int]]:
    """Those of the ``ages`` for which the same is to be read, and for how
    many: for all of them, if they do not ``spread`` it."""
    if not spread:
        yield np.arange(len(ages)), 0
        return
    for one in np.unique(ages):
        yield np.flatnonzero(ages == one), int(one)


class _Asked(NamedTuple):
    """What to read of the ways that are ``kept`` or not: ``what`` of a
    ``_Grid``, and ``how`` of its ``_Read``. ``line`` reads a rate of the
    unit's own grid between its points."""

    what: str
    how: str = "at"
    kept: Tuple[bool, ...] = (False, True)
    line: Optional[Callable] = None

    @property
    def adds_up(self) -> bool:
        """Whether it stays as it has come to be, once a way is followed no
        longer: a number of events, or an integral."""
        return (self.what, self.how) == ("count", "at") or (
            self.how == "integral"
        )


class Moments:
    """What to add, just after each moment of a ``unit``, to what its own grid
    of ``step`` has by each time: to its expected failures (``failed``) and
    how fast it fails (``failing``), to its maintenance (``maintained`` and
    ``maintaining``), and to its chance of being down (``down``, and
    ``repairs`` but for its maintenance: see ``Followed``).

    The ways of one number of failures take from one another, at an age: what
    is left just after it may be next to nothing beside each. So where one of
    them starts, the others are followed too, each for as long: what is left
    is then off by no more than a part of itself."""

    def __init__(
        self,
        unit: Unit,
        step: float,
        end: float,
        repeated: Optional[Repeated] = None,
        alone: Optional[Unit] = None,
    ):
        self.unit, self.step, self.end = unit, step, end
        #: Its repairs, if each takes the same time, and the unit ``alone``, as
        #: if none were dead on arrival after one.
        self.repeated, self.alone = repeated, alone or unit
        if repeated is not None:
            self.chances = functools.cache(repeated.chances)
        #: Whether more new units fail in the first half of a step than in
        #: the other.
        by_half, by = unit.life.cdf(step * np.array([0.5, 1.0]))
        self.soonest = by_half > _HALF * by
        #: For how long after a moment the finer grids are read.
        self.reach = _STEPS * step / _RATIO
        self.ways: List[_Moments] = []
        self.grid = functools.cache(self._grid)
        self.spans = functools.cache(self._spans)
        self.at_last = functools.cache(self._at_last)
        self.down = Followed(self, "down")
        self.repairs = Followed(self, "failed")

    def _grid(self, level: Optional[int], cells: int, alone: bool) -> _Grid:
        """The finer grid of that ``level`` (0: of the unit's own step), or
        (None) the unit's own; or that of the unit ``alone``. (A grid's last
        point has only half of what is about it, so that its last cell is not
        read.)"""
        h = self.step / float(_RATIO) ** (level or 0)
        unit = self.alone if alone else self.unit
        return _Grid(unit, h, cells + 2, own=level is None)

    def _grid_to(
        self, level: Optional[int], until: float, alone: bool = False
    ) -> _Grid:
        """That of a power of two of cells that goes on ``until`` then."""
        cells = until * float(_RATIO) ** (level or 0) / self.step
        cells = 2 ** math.ceil(math.log2(cells) - 1e-9)
        return self.grid(level, cells, alone and self.alone is not self.unit)

    def _own_grid(self, each: _Moments, ages: int) -> _Grid:
        """The unit's own grid from a way's start on, for as long as it is
        followed."""
        until = each.early(ages) + each.later + each.lasts
        return self._grid_to(None, until)

    def _starting(self, way: Way) -> Optional[_Moments]:
        """The ``way`` just after its starts (None: it has none by the end)."""
        unit = self.unit
        first, every = unit.begins(way, lambda time: time.least)
        own = unit.begins(way, lambda time: time.point(self.step))
        # (On the unit's own grid it may have begun a step before that point.)
        left = self.end - (own[0] - self.step)
        if not left > 0.0:
            return None
        most = int(left / own[1]) if every > 0.0 else 0
        chances = unit.chances(way, most)
        times = unit.starts[way.start].times + [unit.life]
        if not (way.past or way.kept or any(time.least for time in times)):
            # (The unit's early grids follow what those new at 0 do at first,
            # and once back from their repairs, but for lives that end most
            # often soonest.)
            if not (first > 0.0 and self.soonest):
                chances[0] = 0.0
        return _Moments(way, first, every, *own, chances, 0.0, self.reach)

    def _dead(self, way: Way, ages: int) -> Tuple[np.ndarray, np.ndarray]:
        """The chances of so many dead ones by a ``way``, after so many
        ``ages`` (see ``Repeated.chances``)."""
        # (One that is live is waited for at first, after each failure but the
        # last, unless that one is repaired too, and after each age.)
        return self.chances(way.failures + int(way.kept) + ages)

    def _sharp(self, way: Way, dead: int) -> List[float]:
        """The times after the start of a ``way`` at which the units that come
        by it do so, or are back from a repair or from their maintenance, all
        but at once, if so many are ``dead`` on arrival before at most."""
        out = np.zeros(1)
        if self.repeated is None:
            return [0.0]
        kept = self.unit.maintenance if way.kept else None
        if kept is not None and kept.time.fixed:
            out = np.array([0.0, kept.time.least])
        if self.repeated.time and (self.repeated.dead or not way.kept):
            number = np.arange(dead + 2.0)
            out = np.add.outer(out, self.repeated.time * number).ravel()
        return out.tolist()

    def follow(self, failures: np.ndarray) -> bool:
        """Find the ways whose starts matter on the unit's own grid, on each
        point of which so many ``failures`` come, these and all others, and
        after how many ages they do: whether any does."""
        least = np.maximum(_SHARE * failures, _LEAST)
        for number in itertools.count(2):
            found = map(self._starting, self.unit.ways(number))
            starting = [each for each in found if each is not None]
            ways, all_off = [], np.zeros(len(failures))
            for each in starting:
                most = dead = 0
                # (After the same dates for each, as those of one may make up
                # for another's: those of a life that does not age do.)
                ages = _LOOKED_AT - each.way.past - each.way.kept
                ages = ages[(ages >= 0) & (ages < len(each.chances))]
                until = np.append(ages[1:], len(each.chances))
                for one, then in zip(ages.tolist(), until.tolist()):
                    off, before = self._off(each, one, len(failures))
                    if not each.way.kept:
                        all_off += off
                    over = np.abs(off) > least
                    if over.any():
                        most = then
                        dead = max(dead, int(before[over].max()))
                if most:
                    ways.append((each, most, self._sharp(each.way, dead)))
            if not np.any(np.abs(all_off) > least):
                return bool(self.ways)
            for each in starting:
                self.ways += self._followed(each, ways)
        raise AssertionError("unreachable")

    def _followed(self, each: _Moments, ways: list) -> Iterator[_Moments]:
        """A way for as long as it is followed: about each of the times at
        which one of the ``ways`` that take from it, or it itself, is sharp,
        for as many numbers of ages as that one is."""
        abouts = []
        for other, many, sharp in ways:
            its = other.way == each.way
            alike = other.way.failures == each.way.failures
            if not (alike and other.way.kept == each.way.kept):
                continue
            for time in sharp:
                after = other.first + time - each.first
                near = _OFF * self.step**2 >= _CLOSE * after**2
                if (its and not time) or (
                    after > 1e-12 * self.end and (its or near)
                ):
                    abouts.append((max(after, 0.0), many, its))
        spans: List[Tuple[float, float, int, Tuple[float, ...]]] = []
        for after, many, its in sorted(abouts):
            since = max(after - _BEFORE * self.step, 0.0) if after else 0.0
            own = (after,) if its else ()
            if spans and since <= spans[-1][1]:
                since, _, before, sharp = spans.pop()
                many, own = max(many, before), sharp + own
            spans.append((since, after + self.reach, many, own))
        for since, until, many, sharp in spans:
            chances = self.unit.chances(each.way, many - 1)
            if until <= self.reach:
                chances = each.chances[:many]
            # (To the end of the unit's own grid at most.)
            until = min(until, self.end - each.first + self.step)
            if until > since:
                yield each._replace(
                    chances=chances,
                    later=since,
                    lasts=until - since,
                    sharp=sharp,
                )

    def _off(
        self, each: _Moments, ages: int, size: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """How far off the unit's own grid may be at each of its points for
        those that come by one of the ways just after its start, after so
        many ``ages``, and just after as many units are dead on arrival; and
        how many are, by each point."""
        again, before, apart = self.repeated, np.ones(1), 0.0
        if again is not None and again.dead:
            before, apart = self._dead(each.way, ages)[0], again.time
        grid = self._grid_to(
            None, each.early(ages) + each.lasts, alone=again is not None
        )
        rate = grid.read(each.way, ages if grid.spreads else 0, "rate")
        assert rate is not None
        these = self.step * rate.values[1:]
        smooth = np.inf
        if self.unit.age is not None:
            smooth = 0.5 * self.unit.age.least / self.step
        start = each.first + ages * each.every
        own = each.own_first + ages * each.own_every
        out, dead = np.zeros(size), np.zeros(size)
        for many, share in enumerate(before):
            first = round((own + many * apart) / self.step)
            at = np.arange(first, min(first + len(these), size))
            since = at - (start + many * apart) / self.step
            at = at[since < each.lasts / self.step]
            if not at.size:
                break
            off = np.minimum(np.maximum(since[: len(at)], 1.0), smooth)
            off = np.minimum(_OFF / off**2, 1.0)
            out[at] += each.chances[ages] * share * these[: len(at)] * off
            dead[at] = many
        return out, dead

    def _spans(self, own: bool) -> _Spans:
        """When the ways are followed: when what the unit's ``own`` grid has
        of them is read, or the finer ones."""
        return _Spans.of(self.ways, self.step if own else 0.0)

    def _at_last(self, asked: _Asked, own: bool) -> np.ndarray:
        """What there is of each way once it is followed no longer, of what
        ``adds_up``: after each number of ages (see ``_Spans``)."""
        spans = self.spans(own)
        out = np.empty(len(spans.ages))
        read = self._own if own else self._finer
        for n, each in enumerate(self.ways):
            its = slice(*spans.bounds[n : n + 2])
            ages = spans.ages[its]
            last = np.full(len(ages), each.later + each.lasts)
            out[its] = read(each, asked, last, ages, last)
        return out * spans.chances

    def _sum(self, x: np.ndarray, asked: _Asked, own: bool) -> np.ndarray:
        """What the unit's ``own`` grid, or the finer ones, have by each ``x``
        of what is ``asked`` for, by the ways followed then."""
        spans = self.spans(own)
        read = self._own if own else self._finer
        order = np.argsort(x, kind="stable")
        x = x[order]
        first = np.searchsorted(x, spans.since)
        over = np.maximum(np.searchsorted(x, spans.until), first)
        kept = np.array([each.way.kept in asked.kept for each in self.ways])
        kept = np.repeat(kept, np.diff(spans.bounds))
        by = np.zeros(len(x))
        if asked.adds_up and kept.any():
            every = asked._replace(kept=_Asked(asked.what).kept)
            ended = np.zeros(len(x) + 1)
            np.add.at(ended, over, self.at_last(every, own) * kept)
            by = np.cumsum(ended)[:-1]
        many = (over - first) * (kept & (spans.chances != 0.0))
        for n in np.flatnonzero(np.add.reduceat(many, spans.bounds[:-1])):
            its = slice(*spans.bounds[n : n + 2])
            # (The places of each span's times, one after another.)
            before = np.cumsum(many[its]) - many[its]
            span = np.repeat(np.arange(len(before)), many[its])
            on = np.arange(len(span)) + (first[its] - before)[span]
            since = since_dates(x[on], spans.start[its][span])
            has = read(self.ways[n], asked, x[on], span, since)
            np.add.at(by, on, spans.chances[its][span] * has)
        out = np.empty(len(x))
        out[order] = by
        return out

    def _own(self, each: _Moments, asked: _Asked, x, ages, since):
        """What the unit's own grid has of one way at each ``x``, after so
        many ``ages`` and so long after its start."""
        out = np.zeros(len(x))
        spreads = self._grid_to(None, self.reach).spreads
        for these, one in _alike(ages, spreads):
            grid = self._own_grid(each, one)
            values = grid.read(each.way, one, asked.what)
            if values is None:
                continue
            early = each.early(ages[these])
            y = early + since[these]
            if asked.line is not None:
                points = _points(values, x[these] - y)
                out[these] = asked.line(x[these], points)
                continue
            out[these] = getattr(values, asked.how)(y)
            if asked.adds_up and each.later:
                out[these] -= getattr(values, asked.how)(early + each.later)
        return out

    def _finer(self, each: _Moments, asked: _Asked, x, ages, since):
        """What the finer grids have of it there."""
        out = self._from_start(each, asked, ages, since)
        if asked.adds_up and each.later:
            start = np.full(len(ages), each.later)
            out -= self._from_start(each, asked, ages, start)
        return out

    def _from_start(
        self, each: _Moments, asked: _Asked, ages: np.ndarray, y: np.ndarray
    ) -> np.ndarray:
        """What they have of it so long as ``y`` after its start: where its
        repairs all take the same time, of each number of units dead on
        arrival by itself, for long enough."""
        if self.repeated is None:
            return self._finest(each, asked, ages, y)
        out = np.zeros(len(y))
        for these, one in _alike(ages, self.repeated.dead > 0.0):
            parts, until = self._parts(each.way, one, asked)
            far = these[y[these] >= until]
            if far.size:
                out[far] = self._finest(each, asked, ages[far], y[far])
            near = these[y[these] < until]
            for way, later, chances, what in parts if near.size else []:
                after = later + self.repeated.time * np.arange(len(chances))
                since = since_dates(y[near, None], after)
                k, dead = np.nonzero((since >= 0.0) & (chances != 0.0))
                part = each._replace(way=way)
                has = self._finest(
                    part, what, ages[near[k]], since[k, dead], alone=True
                )
                has = np.bincount(k, chances[dead] * has, minlength=len(near))
                out[near] += has
        return out

    def _parts(self, way: Way, ages: int, asked: _Asked) -> Tuple[list, float]:
        """What is ``asked`` for of a ``way`` after so many ``ages``, as the
        sum of what there is of some ways of the unit ``alone``: each, how
        much later, the ``chances`` of it as often a repair's time later yet
        as there are dead ones, and what to ask for. And until how long after
        the start they are to be told apart."""
        assert self.repeated is not None
        dead = self.repeated.dead
        before, more = self._dead(way, ages)
        if asked.what in ("count", "rate"):
            parts = [(way, 0.0, before, asked)] if dead else []
        else:
            # (As many are down as have come, less those that are back.)
            come = asked._replace(what="count")
            if asked.how == "rate":
                come = asked._replace(what="rate", how="at")
            kept, over = self.unit.maintenance, way._replace(over=True)
            lasts = 0.0 if kept is None else kept.time.least
            if not way.kept:
                parts = [(way, 0.0, more, come)]
            else:
                parts = [(over, lasts, dead * more, come)]
            if way.kept and kept is not None and asked.what == "down":
                if kept.time.fixed:
                    parts += [(way, 0.0, before, come)]
                    parts += [(over, lasts, -before, come)]
                else:
                    parts += [(way, 0.0, before, asked)]
        parts = [part for part in parts if part[2].any()]
        last = [
            part[1] + self.repeated.time * (len(part[2]) - 1) for part in parts
        ]
        return parts, _FAR * max(last, default=0.0)

    def _finest(
        self, each: _Moments, asked: _Asked, ages, y, alone: bool = False
    ) -> np.ndarray:
        """What the finest grid that goes on for so long as ``y`` after its
        start has of a way (of the unit ``alone``)."""
        out = np.zeros(len(y))
        # (Only rounding may tell it from the start itself.)
        after = y > 1e-12 * (each.first + ages * each.every)
        real, at_first = np.flatnonzero(after), ~after & (y >= 0.0)
        if "rate" in (asked.what, asked.how) and at_first.any():
            its = ages[at_first]
            out[at_first] = self._at_first(each, asked, its, alone)
        finest = np.log(self.reach / y[real]) / np.log(_RATIO)
        level = 1 + np.clip(finest.astype(int), 0, _GRIDS - 1)
        spreads = self._grid_to(0, self.reach, alone).spreads
        for its in np.unique(level).tolist():
            some = real[level == its]
            for these, one in _alike(ages[some], spreads):
                at = some[these]
                out[at] = self._read(each, asked, its, one, y[at], alone)
                if asked.how == "integral":
                    out[at] += self._sooner(each, asked, its, one, alone)
        return out

    def _at_first(self, each: _Moments, asked: _Asked, ages, alone: bool):
        """How fast that is as it starts, after so many ``ages``: as is the
        power of the time since that it goes as, as soon as rounding tells one
        well from the start."""
        out = np.empty(len(ages))
        for one in np.unique(ages).tolist():
            soon = 1e-10 * (each.first + one * each.every)
            soon = max(soon, self.reach / float(_RATIO) ** _GRIDS)
            y = soon * np.array([1.0, float(_RATIO) ** 4])
            first, later = self._finest(each, asked, np.full(2, one), y, alone)
            power = 1.0
            if first * later > 0.0:
                power += float(np.log(later / first) / np.log(y[1] / y[0]))
            if abs(power - 1.0) <= _AT_A_RATE:
                power = 1.0
            out[ages == one] = _starts(first, power)
        return out

    def _read(
        self, each: _Moments, asked: _Asked, level: int, ages: int, y, alone
    ):
        """What there is of a way so long as ``y`` after its start, after so
        many ``ages``, by the finer grid of that ``level`` and the one before
        it, which is off by the square of their ratio more."""
        until = self.reach / float(_RATIO) ** (level - 1)
        if level == 1:
            until = max(until, each.later + each.lasts)
        out = []
        for its in (level - 1, level):
            grid = self._grid_to(its, until, alone)
            values = grid.read(each.way, ages, asked.what)
            if values is None:
                return np.zeros(len(y))
            out.append(getattr(values, asked.how)(y))
        return out[1] + (out[1] - out[0]) / (_RATIO**2 - 1.0)

    def _sooner(
        self, each: _Moments, asked: _Asked, level: int, ages: int, alone
    ):
        """What to add to an integral by the finer grid of that ``level``, as
        the times soonest after a moment are read on the next ones. (Each has
        a 16th of the part of the one before.)"""
        out = 0.0
        for its in range(level, level + 4):
            until = np.array([self.reach / float(_RATIO) ** its])
            out += float(
                self._read(each, asked, its + 1, ages, until, alone)[0]
                - self._read(each, asked, its, ages, until, alone)[0]
            )
        return out

    def add(self, x: np.ndarray, asked: _Asked) -> np.ndarray:
        """What to add of what is ``asked`` for by each ``x``."""
        return self._sum(x, asked, False) - self._sum(x, asked, True)

    def _counted(self, x, counts, lattice, kept: bool) -> np.ndarray:
        """What to add to the ``counts`` of a ``lattice`` of its failures, or
        of its maintenance (``kept``), read by ``_bends`` at each ``x``.

        What this takes the place of bends by itself, and so does what is
        left (no part may fall): else those that come just after a moment
        would bend what came before it."""
        cells = x / self.step
        k = np.clip(np.floor(cells).astype(int), 0, len(counts) - 2)
        s = np.clip(cells - k, 0.0, 1.0)
        rise, at_end = counts[k + 1] - counts[k], lattice[k + 1]
        bends = -_curved(rise, at_end)
        rise = rise - self._sum(x, _Asked("count", "rise", (kept,)), True)
        come = self._sum(x, _Asked("rate", "after", (kept,)), True)
        bends += _curved(rise, at_end - self.step * come)
        bends += self._sum(x, _Asked("count", "bend", (kept,)), True)
        out = self.add(x, _Asked("count", kept=(kept,)))
        return out + s * (1.0 - s) * bends

    def failed(self, x: np.ndarray, counts, lattice) -> np.ndarray:
        """What to add to the expected failures by each ``x``, of which the
        unit's grid has so many ``counts`` of a ``lattice``."""
        return self._counted(x, counts, lattice, False)

    def failing(self, x: np.ndarray, line: Callable) -> np.ndarray:
        """What to add to how fast it fails at each ``x``, which the unit's
        grid reads as ``line`` does (see ``FailureIntensity.line``)."""
        return self.add(x, _Asked("rate", kept=(False,), line=line))

    def maintained(self, x: np.ndarray, counts, lattice) -> np.ndarray:
        """What to add to its expected maintenance by each ``x``, likewise."""
        return self._counted(x, counts, lattice, True)

    def maintaining(self, x: np.ndarray) -> np.ndarray:
        """What to add to how fast it comes to an age at each ``x``."""
        return self.add(x, _Asked("rate", kept=(True,)))

    def put_in(self, x: np.ndarray) -> np.ndarray:
        """What to add to how many live units are put in by each ``x`` that
        its grid has: one for each that has failed or come to its age, but
        for the last, if the next is not in yet."""
        return self.add(x, _Asked("count")) - self.add(x, _Asked("down"))

    def putting_in(self, x: np.ndarray) -> np.ndarray:
        """What to add to how fast they are put in at each ``x``."""
        come = self.add(x, _Asked("rate"))
        return come - self.add(x, _Asked("down", "rate"))

    @functools.cached_property
    def times(self) -> np.ndarray:
        """The moments."""
        return self._dates(lambda each: each.sharp)

    @functools.cached_property
    def begins(self) -> float:
        """When it first takes the grid's place."""
        return float(self.spans(True).since.min())

    @functools.cached_property
    def ends(self) -> np.ndarray:
        """When it stops to take the grid's place for one of the ways, or
        starts to other than at a moment."""

        def changes(each: _Moments) -> List[float]:
            until = each.later + each.lasts
            return [each.later, until] if each.later else [until]

        return self._dates(changes)

    def _dates(self, since: Callable) -> np.ndarray:
        """The times so long after each start of the ways as ``since`` has
        it."""
        every = [np.empty(0)]
        for each in self.ways:
            starts = each.first + np.flatnonzero(each.chances) * each.every
            every.append(np.add.outer(starts, since(each)).ravel())
        times = np.unique(np.concatenate(every))
        # (One is found in more ways than one, but for rounding.)
        return times[np.diff(times, prepend=-np.inf) > 1e-12 * self.end]


def _points(read: _Read, starts: np.ndarray) -> Callable:
    """A rate at each point of a unit's own grid, by its number: that of
    ``read``, from each of the ``starts`` on."""
    first = np.rint(starts / read.h).astype(int) - 1

    def value(point: np.ndarray) -> np.ndarray:
        at = point - first
        inside = (at >= 0) & (at < len(read.values))
        return np.where(inside, read.values[np.where(inside, at, 0)], 0.0)

    return value


class Followed(NamedTuple):
    """What ``moments`` add to a unit's chance of being down for what is
    ``down`` of them: it, its integral and how fast it changes (``at``,
    ``integral`` and ``rate``: a part of a curve followed by itself)."""

    moments: Moments
    what: str

    def at(self, x: np.ndarray) -> np.ndarray:
        """What to add to that chance at each ``x``."""
        return self.moments.add(x, _Asked(self.what))

    def on_grid(self, x: np.ndarray) -> np.ndarray:
        """What the unit's own grid has of it, for as long as this takes its
        place."""
        return self.moments._sum(x, _Asked(self.what), True)

    def integral(self, x: np.ndarray) -> np.ndarray:
        """The integral of ``at`` to each ``x``."""
        return self.moments.add(x, _Asked(self.what, "integral"))

    def rate(self, x: np.ndarray) -> np.ndarray:
        """How fast that chance changes at each ``x``, where this takes the
        place of what is ``on_grid``."""
        return self.moments._sum(x, _Asked(self.what, "rate"), False)

    @property
    def ends(self) -> np.ndarray:
        """When it starts or stops to take the grid's place."""
        return self.moments.ends

    def knots(self, start: float, stop: float) -> np.ndarray:
        """The times in ``[start, stop]`` between which it is smooth: the
        moments, and closing in on them, and its ``ends``."""
        after = self.moments.reach / float(_RATIO) ** np.arange(1, 6)
        near = np.add.outer(self.moments.times, np.append(0.0, after))
        times = np.append(near, self.ends)
        return times[(times >= start) & (times <= stop)]

    def may_jump(self, start: float, stop: float) -> np.ndarray:
        """None: it bends there, and does not jump."""
        return np.empty(0)


def _to_an_age(cdf: Callable, splits, age: float) -> Tuple[Callable, Any]:
    """The law ``cdf`` (quantiles ``splits``) as it is up to an ``age``, and
    soon at an end after it: what comes after is taken away again, so that it
    is best as little as goes on smoothly."""
    width = age / _WIDTH
    splits = np.asarray(splits, dtype=float)
    after = (splits > age) & (splits < age + width)
    later = age + width * np.arctanh((splits[after] - age) / width)

    def ended(x: np.ndarray) -> np.ndarray:
        past = np.maximum(x - age, 0.0)
        return cdf(np.minimum(x, age) + width * np.tanh(past / width))

    return ended, np.append(splits[splits <= age], later)


def _suddenly(sf: Callable, splits) -> bool:
    """Whether a time (``sf``, quantiles ``splits``) is never over before some
    least time, just after which many are."""
    least, _ = _time_range(sf, splits)
    splits = np.asarray(splits, dtype=float)
    soonest = np.min(splits[splits > 0.0], initial=np.inf)
    return bool(soonest <= least * (1.0 + 1e-12))


def moments(
    t: np.ndarray,
    life: Tuple[Callable, Any],
    repair: Tuple[Callable, Any],
    failures: np.ndarray,
    age: Optional[float] = None,
    maintenance: Optional[Tuple[Callable, Any]] = None,
    again: Optional[Tuple[Callable, Any]] = None,
    first: Optional[Tuple[Callable, Any, Optional[float]]] = None,
    left: Optional[Tuple[Callable, Any]] = None,
    repeated: Optional[Tuple[float, float]] = None,
) -> Optional[Moments]:
    """The ``Moments`` of a unit on the grid ``t``, which has so many
    ``failures`` of it at each point. New ones have the ``life``, its CDF and
    quantiles, and an ``age`` at which they are maintained (None: none is, on
    the grid). They are down for a ``repair``, and for the ``maintenance`` and
    until a live one is in ``again`` (None: in no time): the survival function
    and quantiles of each. It is up at 0 with the life ``first``, the CDF,
    quantiles, and when it is due (None: a new one is put in, once what is
    ``left`` of the time it is down for is over). Where some are dead on
    arrival, and repaired in the same time each, ``repeated`` is that time and
    how likely that is. None, if it has no moment that matters."""

    def by(cdf: Callable, time: float) -> float:
        return float(cdf(np.array([time]))[0])

    cdf, splits = life
    if age is not None:
        cdf, splits = _to_an_age(cdf, splits, age)
    dead = by(cdf, 0.0)
    if any(at > 0.0 for at, _ in _atoms(cdf, splits, float(t[-1]))):
        return None
    if age is not None and not by(cdf, age) > 0.0:
        return None

    def live(x: np.ndarray) -> np.ndarray:
        """That of the units that are not dead on arrival."""
        return np.maximum(cdf(x) - dead, 0.0) / (1.0 - dead)

    def lasts(cdf: Callable, splits) -> Time:
        return Time.past(cdf, splits, _guaranteed(cdf, splits, t))

    new = lasts(live if dead else cdf, splits)
    if age is None and first is None:
        if not (new.least > 0.0 or _suddenly(*repair)):
            # (All starts at 0, just after which the early grids follow it.)
            return None
    repaired = Down.of(repair)
    if dead > 0.0 and (repaired is not None or age is not None):
        return None
    unit = Unit(
        [],
        new,
        repaired,
        maintenance=Down.of(maintenance),
        again=Down.of(again),
        odds=dead / (1.0 - dead),
    )
    if age is not None:
        unit = unit._replace(
            age=Time(age),
            past=Time.past(cdf, splits, age),
            reaches=1.0 - by(cdf, age),
        )

    def started(unit: Unit) -> Unit:
        """The ``unit``, and how one is put in from 0 on."""
        if first is None:
            waits = [Down.of(left), unit.again]
            times = [each.time for each in waits if each is not None]
            return unit._replace(starts=[Start(1.0, 0, times)])
        cdf1, splits1, due = first
        if due:
            cdf1, splits1 = _to_an_age(cdf1, splits1, due)
        starts = []
        if due is None or by(cdf1, due) > 0.0:
            starts.append(Start(1.0, 1, [lasts(cdf1, splits1), unit.repaired]))
        if due is not None:
            if starts:
                on = Time.past(cdf1, splits1, due)
                starts.append(Start(-1.0, 1, [on, unit.repaired]))
            kept = [Time(due), *unit.maintained]
            starts.append(Start(1.0 - by(cdf1, due), 0, kept))
        return unit._replace(starts=starts)

    same, alone = None, None
    if repeated is not None:
        same = Repeated(*repeated)
        alone = unit._replace(repair=Down.of_length(same.time), again=None)
        alone = started(alone)
    elif unit.repaired.fixed:
        same = Repeated(unit.repaired.least, 0.0)
    soon = Moments(
        started(unit), float(t[1]), float(t[-1]), repeated=same, alone=alone
    )
    return soon if soon.follow(failures) else None
