"""What a unit does just after it can first have failed again, where its life
is guaranteed for a time.

A unit guaranteed for a time after it is put in cannot fail for the ``k``-th
time before the least that ``k`` lives and the repairs between them can take: a
*moment*. From then on it may, and a grid sized by the life puts some of those
failures a step too soon and some a step too late. That is next to nothing, but
so is all there is just after a moment, at times: once the units put in
together have failed and been repaired, next to none is down, or fails, until
they can fail again.

So long after a moment as ``y``, how many have failed so often takes nothing
but how each of those times goes on from the least it can be. It is worked out
from there on grids that each have a quarter of the step of the one before, and
takes the place of what the unit's own grid has of it, the same sums on that
grid's step (``Again``). A unit that has come to its age between its failures
is left to the grid: by then many others are down.
"""

import itertools
import math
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

from repyability.rbd._point_availability import (
    _EARLY_BEND,
    _atoms,
    _bend,
    _bends,
    _cells,
    _grid_moments,
    _guaranteed,
    _lag_kernels,
    _lasting,
    _lattice,
    _running,
    _survival_weights,
)
from repyability.utils.vectors import convolved

#: The finer grids: so many, each of a step so many times smaller, and of so
#: many steps.
_GRIDS, _RATIO, _STEPS = 24, 4, 1024
#: The most steps before a moment at which the unit's own grid may start to
#: have what comes after it: as each of the times before it starts on a point.
_BEFORE = 32
#: Failures of which the unit's own grid is off by less than this part of all
#: that come in the same step are left as they are, and so are any that next
#: to none has in a step. (That grid is off by about ``_OFF`` times what it has
#: of them, over the square of the steps since the moment.) What is down
#: follows from the failures before: its part is no larger.
_SHARE, _OFF, _LEAST = 1e-5, 10.0, 1e-15


class Time(NamedTuple):
    """A time that is at least ``least``: the CDF ``cdf`` of what it is past
    that, and its quantiles ``splits``."""

    least: float
    cdf: Callable
    splits: np.ndarray

    @classmethod
    def life(cls, cdf: Callable, splits, t: np.ndarray) -> "Time":
        """That of the CDF ``cdf`` (quantiles ``splits``), its least looked
        for on the grid ``t``."""
        least = _guaranteed(cdf, splits, t)
        splits = np.asarray(splits, dtype=float)
        return cls(
            least,
            lambda y: cdf(least + y),
            splits[np.isfinite(splits) & (splits > least)] - least,
        )

    @classmethod
    def of(cls, sf: Callable, splits) -> "Time":
        """That of survival function ``sf`` (quantiles ``splits``)."""
        least, more = _lasting(sf, splits)
        if more is None:
            return cls(least, lambda y: np.ones(len(y)), np.empty(0))
        return cls(least, lambda y: 1.0 - more.sf(y), more.splits)

    def on(self, h: float, cells: int, own: bool) -> Tuple[float, Any, Any]:
        """It on a grid of so many ``cells`` of ``h``, from its least on or,
        on a unit's ``own`` grid, from the point before: when that is, how
        much of it is on each point, and the chance that it is over by it."""
        start = self.least
        if own:
            start = h * math.floor(self.least / h + 1e-6)
        into = max(self.least - start, 0.0)

        def over(y: np.ndarray) -> np.ndarray:
            by = np.asarray(self.cdf(np.maximum(y - into, 0.0)), dtype=float)
            return np.where(y >= into, by, 0.0)

        t, splits = h * np.arange(cells + 1), into + self.splits
        if not own:
            # (Closing in on its least, from where it may rise with no bound:
            # the unit's own grid does not.)
            splits = np.append(splits, h * 0.5 ** np.arange(0, 45))
        lattice = _lattice(*_cells(over, t, np.unique(splits)))
        return start, lattice, over(t)


class Unit(NamedTuple):
    """A unit that fails again: one after another, the times ``first`` pass
    until the first has failed, and then, in turn, its repair ``back`` and the
    ``life`` of the next. ``repair`` is the survival function and quantiles of
    the time it is down for, and ``odds`` how many that are dead on arrival,
    and replaced at once, come before each of them that is not."""

    first: List[Time]
    back: Time
    life: Time
    repair: Tuple[Callable, Any]
    odds: float = 0.0


class _Read(NamedTuple):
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
        """How fast it changes."""
        s, _, rise, bend, _ = self._in(y)
        return (rise + (1.0 - 2.0 * s) * bend) / self.h

    def integral(self, y: np.ndarray) -> np.ndarray:
        """Its integral to each ``y``."""
        s, start, rise, bend, k = self._in(y)
        cells = self.values[:-1] + 0.5 * np.diff(self.values)
        before = np.append(0.0, np.cumsum(cells + self.bends / 6.0))[k]
        within = s * (start + s * (0.5 * rise + (0.5 - s / 3.0) * bend))
        return self.h * (before + within)


class _Order(NamedTuple):
    """What a grid has of one of a unit's failures, from ``start`` on: the
    chance of being ``down`` after it, and that it has come, ``failed``, and
    how fast it does, ``failing``."""

    start: float
    down: _Read
    failed: _Read
    failing: _Read


def _sum(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The lattice of the sum of two times on lattices ``a`` and ``b``."""
    return convolved(a, b)[: len(a)]


def _orders(unit: Unit, h: float, cells: int, own: bool) -> Iterator[_Order]:
    """The second, third, ... failure of the ``unit`` on a grid of so many
    ``cells`` of ``h`` (its ``own``: see ``Time.on``)."""
    start, come = 0.0, np.zeros(cells + 1)
    come[0] = 1.0
    for time in unit.first:
        least, on, _ = time.on(h, cells, own)
        start, come = start + least, _sum(come, on)
    least, back, _ = unit.back.on(h, cells, own)
    later, new, lived = unit.life.on(h, cells, own)
    edges = h * np.arange(cells + 2)
    sf, splits = unit.repair
    hat = _survival_weights(sf, edges[:-1], splits)[2]
    moments = _grid_moments(sf, edges, splits, 3)
    moments = np.append(np.zeros((3, 1)), moments, axis=1)
    over = _lag_kernels(moments)[0] / h
    every = 1.0 + unit.odds
    while True:
        put_in = _sum(come, back)
        by, come = _sum(put_in, lived), _sum(put_in, new)
        start += least + later
        down = np.append(0.0, _sum(come, hat))
        bends = 6.0 * _sum(come, over) - 3.0 * (down[:-1] + down[1:])
        failed = np.append(0.0, by + unit.odds * _running(come))
        on = np.append(0.0, every * come)
        yield _Order(
            start,
            _Read(h, down, bends),
            _Read(h, failed, _bends(failed, on)[:-1]),
            _Read(h, on / h, np.zeros(cells + 1)),
        )


class Again:
    """What to add, just after each moment of a ``unit``, to what its own grid
    of ``step`` has by each time: to its chance of being down, its integral and
    how fast it changes (``at``, ``integral`` and ``rate``), its expected
    failures (``failed``) and how fast it fails (``failing``)."""

    def __init__(self, unit: Unit, step: float):
        self.unit, self.step = unit, step
        #: For how long after a moment the finer grids are read.
        self.reach = _STEPS * step / _RATIO
        self.moments = np.empty(0)
        self._grids: Dict[int, Tuple[Iterator[_Order], List[_Order]]] = {}

    def order(self, grid: int, k: int) -> _Order:
        """The ``k + 2``-th failure on a finer grid, or (0) on the unit's
        own."""
        if grid not in self._grids:
            h = self.step / float(_RATIO) ** grid
            # (A grid's last point has only half of what is about it, so
            # that its last cell is not read.)
            cells = (_STEPS if grid else _STEPS // _RATIO + _BEFORE) + 2
            self._grids[grid] = _orders(self.unit, h, cells, grid == 0), []
        rest, known = self._grids[grid]
        known.extend(itertools.islice(rest, max(k + 1 - len(known), 0)))
        return known[k]

    def until(self, failures: np.ndarray) -> bool:
        """Whether any moment matters on its own grid, on each point of which
        so many ``failures`` come, these and all others."""
        unit, h = self.unit, self.step
        at = sum(time.least for time in unit.first)
        cycle = unit.back.least + unit.life.least
        steps = np.arange(1.0, _STEPS // _RATIO)
        off = np.minimum(_OFF / steps**2, 1.0)
        moments: List[float] = []
        while (moment := at + (len(moments) + 1) * cycle) < h * len(failures):
            own = self.order(0, len(moments))
            if moment - own.start > _BEFORE * h:
                break
            first = int(round(own.start / h)) + 1
            all_of_them = failures[first : first + len(steps)]
            these = h * own.failing.values[2:][: len(all_of_them)]
            least = np.maximum(_SHARE * all_of_them, _LEAST)
            if not (these * off[: len(these)] > least).any():
                break
            moments.append(moment)
        self.moments = np.array(moments)
        return bool(moments)

    def _own(self, x: np.ndarray, what: str, how: str) -> np.ndarray:
        """What the unit's own grid has just after the moments (and just
        before them)."""
        out = np.zeros(len(x))
        for k, moment in enumerate(self.moments):
            order = self.order(0, k)
            on = np.flatnonzero(
                (x > order.start - self.step) & (x < moment + self.reach)
            )
            read = getattr(getattr(order, what), how)
            if on.size:
                out[on] += read(x[on] - order.start)
        return out

    def _finer(self, x: np.ndarray, what: str, how: str) -> np.ndarray:
        """What the finer grids have there."""
        out = np.zeros(len(x))
        for k, moment in enumerate(self.moments):
            y = x - moment
            # (Only rounding tells it from the moment itself.)
            on = np.flatnonzero((y > 1e-12 * x) & (y < self.reach))
            if not on.size:
                continue
            finest = np.log(self.reach / y[on]) / np.log(_RATIO)
            grid = 1 + np.minimum(finest.astype(int), _GRIDS - 1)
            for one in np.unique(grid):
                its = on[grid == one]
                order = self.order(int(one), k)
                out[its] += getattr(getattr(order, what), how)(y[its])
        return out

    def at(self, x: np.ndarray) -> np.ndarray:
        """What to add to the chance of being down at each ``x``."""
        return self._finer(x, "down", "at") - self.on_grid(x)

    def on_grid(self, x: np.ndarray) -> np.ndarray:
        """What the unit's own grid has of that, for as long as this takes its
        place."""
        return self._own(x, "down", "at")

    def integral(self, x: np.ndarray) -> np.ndarray:
        """The integral of ``at`` to each ``x``. (From the last time that it
        takes the grid's place, the two are the same.)"""
        finer = self._finer(x, "down", "integral")
        return finer - self._own(x, "down", "integral")

    def rate(self, x: np.ndarray) -> np.ndarray:
        """How fast that chance changes at each ``x``, where this takes the
        place of what is ``on_grid``."""
        return self._finer(x, "down", "rate")

    def failed(self, x: np.ndarray) -> np.ndarray:
        """What to add to the expected failures by each ``x``."""
        finer = self._finer(x, "failed", "at")
        return finer - self._own(x, "failed", "at")

    def failing(self, x: np.ndarray) -> np.ndarray:
        """What to add to how fast it fails at each ``x``."""
        finer = self._finer(x, "failing", "at")
        return finer - self._own(x, "failing", "at")

    @property
    def ends(self) -> np.ndarray:
        """When it stops to take the grid's place."""
        return self.moments + self.reach

    def knots(self, start: float, stop: float) -> np.ndarray:
        """The times in ``[start, stop]`` between which it is smooth: the
        moments, and closing in on them."""
        after = self.reach / float(_RATIO) ** np.arange(6)
        times = np.add.outer(self.moments, np.append(0.0, after)).ravel()
        return times[(times >= start) & (times <= stop)]

    def may_jump(self, start: float, stop: float) -> np.ndarray:
        """None: it bends there, and does not jump."""
        return np.empty(0)


def soon_again(
    t: np.ndarray,
    first: Optional[Tuple[Callable, Any]],
    delays: List[Tuple[Callable, Any]],
    life: Tuple[Callable, Any],
    repair: Tuple[Callable, Any],
    failures: np.ndarray,
) -> Optional[Again]:
    """The ``Again`` of a unit on the grid ``t``, which has so many
    ``failures`` of it at each point. It is up at first with the life ``first``
    (None: a new one is in once the times ``delays`` are over, one after
    another), and new units have the ``life``: the CDF and quantiles of each.
    ``repair`` and ``delays`` have their survival functions and quantiles.
    None, if it has no guaranteed time, or no moment that matters."""
    cdf, splits = life
    dead = float(cdf(np.zeros(1))[0])
    instant = not float(repair[0](np.zeros(1))[0]) > 0.0
    if dead > 0.0 and not instant:
        return None
    step, end = float(t[1]), float(t[-1])

    def live(x: np.ndarray) -> np.ndarray:
        """That of the units that are not dead on arrival."""
        return np.maximum(cdf(x) - dead, 0.0) / (1.0 - dead)

    new = Time.life(live if dead else cdf, splits, t)
    if not new.least > 0.0 or _bend(new.cdf, step) <= _EARLY_BEND:
        return None
    if any(at > 0.0 for at, _ in _atoms(cdf, splits, end)):
        return None
    before = [Time.of(*time) for time in delays] + [new]
    if first is not None:
        before = [Time.life(*first, t)]
    unit = Unit(before, Time.of(*repair), new, repair, dead / (1.0 - dead))
    soon = Again(unit, step)
    return soon if soon.until(failures) else None
