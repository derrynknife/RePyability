"""A cold standby pair with general lives and repairs whose units are both
repaired at once, over time (UC-205): what happens within one of its
cycles. (With one repair at a time: ``_standby_cycle``, whose renewal
equation over time takes what is worked out here. The long run:
``_standby_both``.)

**The cycle.** It starts as a unit fails with the other ready and the
switch works: the *old* unit's repair starts and the other, ``B``,
operates, new. Until the old one is back, ``B`` is a unit on its own that
fails and is repaired in turn, from new: with ``M(s)`` its expected
failures and ``D(s)`` its probability of being down, ``s`` after it
started, the pair fails when ``B`` does and is down when ``B`` is. Once the
old one is back, after ``v``:

- ``B`` operates: the old one waits, and the cycle ends as ``B`` next
  fails;
- ``B`` is down, ``w`` from the end of its repair: the old one operates,
  new, with the other ``w`` from its end. That is the start of the cycle
  again, but for the time ``w`` in place of a whole repair.

So the pair is followed from one such start to the next, by one number:
the time the other unit has *left* of its repair. (By the time a repair has
run so far each start would weigh by the repair's survival, which is lost
for long repairs.) Two things are wanted of a cycle, by the time ``s`` since
it started: the probability that the pair is ``down`` in it, and how often
it has ``failed`` in it. The rest follows from them: a unit starts to
operate at the cycle's start and each time the pair comes back, which is
``failed`` less ``down``; each start ends in a failure, a life later; and
those that are not the pair's end the cycle.

**The first start** is exact: with ``G`` the repair's distribution, the pair
is down with probability ``(1 - G(s)) D(s)``, and has failed ``int_0^s (1 -
G) dM`` times (``_standby_cycle`` integrates both as it does for one repair
at a time). What is worked out here is the *later* starts, whose number is
of the order of the chance that a repair outlasts a life.

**The later starts.** Let ``N(s, dw)`` be the expected number of them by
``s`` that leave ``w`` to the other's repair. With ``rho(v, dw)`` the
probability that ``B`` is down at ``v`` with ``w`` left, ``int_0^v g(v - u +
w) dM(u) dw``,

    ``N(s, dw) = int_0^s dG(v) rho(v, dw) + int_0^s N(s - v, dv) rho(v, dw)``

a renewal equation in ``s``. The time left is taken in cells, each some
ratio wider than the one before (``_Cells``), what is in one spread evenly
over it, so that repairs from far shorter than a life to far longer cost the
same. ``s`` is followed step by step, ``N`` linear within a step
(``_follow``): the starts of a cell ``v`` before are then an exact mean of
``N`` over the cell, whether the cell is many steps wide or a small part of
one. Each value adds up amounts that are not negative. As for
``_standby_cycle``'s curve there are finer grids near 0, each of a quarter
of the step of the one before.

The error falls as the square of the ratio and of the step. Both are halved
together, and each two solutions extrapolated, until two such limits agree
to ``RTOL`` of the pair's own values.
"""

import math
import warnings
import weakref
from typing import List, NamedTuple, Optional, Tuple

import numpy as np

from repyability.rbd import _point_availability as _grid
from repyability.rbd._model_utils import never_fails
from repyability.rbd._standby_chain import StandbyLongRun
from repyability.rbd._standby_cycle import (
    Cycle,
    Pair,
    _values,
    in_repair,
    mean_time,
    switched,
    unswitched,
)
from repyability.utils.wrappers import outside_level

#: The agreement of two limits, relative to the pair's own values, that ends
#: the halving: the last is some ten times closer than the two are to each
#: other, and the accuracy standard allows 1e-3.
RTOL = 1.5e-3
#: The first solution's cells of the time left (see ``_edges``): the ratio of
#: each end to the one before, with more over the repairs, and over the
#: lives' width for as many typical lives.
RATIO = 3.0
REPAIR_CELLS = 6
WIDTH_CELLS, WAVES = 2, 4.0
REST_CELLS = 0.7
#: The first solution's steps of a grid, and of those over the lives' width
#: and the repairs' at least; and the most solutions.
STEPS = 96
WIDTH_STEPS = 6
SOLUTIONS = 5
#: The cells start at the time by which this share of the repairs is over,
#: and end at the time that this share outlasts. The finer grids go on until
#: one ends with this share of the repairs over: before that a cycle's first
#: start is all there is, to that share of it.
SOON, LATE = 1e-5, 1e-8
#: That is all that is wanted of a cycle that starts at a random time. One
#: starts at 0 if units may be dead on arrival, and its end then shows in the
#: pair's own values, which are followed to the least that counts.
LEAST = 1e-13
FIRST_ALONE = 1e-4
#: The times that a repair's survival function is tabled at.
TABLE = 2**14
#: The finer grids near 0, at most.
EARLY_GRIDS = 24
#: The steps between looks at whether anything still happens.
LOOK = 32

#: What was worked out for each life and repair, kept while the models live
#: (as ``_standby_both`` keeps its own).
_KEPT: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _edges(life, repair, top: float, k: int, rest: float = LATE) -> np.ndarray:
    """The ends of the cells of the time left, from 0 to ``top`` and one
    past it, for all that is longer: about ``RATIO`` apart, closer where the
    repairs are and, for as long as the units' failures come in waves, as
    the lives are spread; every cell halved ``k`` times. Where a ``rest``
    of the repairs under ``LATE`` matters, their last are followed too."""
    low, middle = _values(repair, [SOON, 0.5], "qf")
    low = min(max(low, 1e-15 * middle), 0.5 * top)
    times = np.union1d(np.geomspace(low, top, TABLE), _grid.knots(repair))
    times = times[(times >= low) & (times <= top)]
    typical, width = _spread(life)
    waves = np.minimum(times, WAVES * typical)
    cells = (
        np.log(times / low) / math.log(RATIO)
        + REPAIR_CELLS * _values(repair, times, "ff")
        + WIDTH_CELLS * waves / width
    )
    if rest < LATE:
        lasts = np.maximum(_values(repair, times, "sf"), rest)
        cells -= REST_CELLS * np.log(lasts)
    cells -= cells[0]
    ends = np.linspace(0.0, cells[-1], math.ceil(cells[-1]) * 2**k + 1)
    return np.concatenate([[0.0], np.interp(ends, cells, times), [2.0 * top]])


def _spread(life) -> Tuple[float, float]:
    """The median and the width (the middle 80%) of the lives that neither
    are over at once nor never end."""
    dead = float(_values(life, [0.0], "ff")[0])
    shares = dead + (1.0 - never_fails(life) - dead) * np.array(
        [0.1, 0.5, 0.9]
    )
    low, middle, high = _values(life, shares, "qf")
    return float(middle), float(high - low)


class _Unit(NamedTuple):
    """The unit that operates while the other is repaired, on its own from
    new: its ``curve``, and the share of units ``dead`` on arrival."""

    curve: "_grid.GridCurve"
    dead: float

    @property
    def rest(self) -> float:
        """The share of what happens in a cycle that is as good as none."""
        return LEAST if self.dead > 0.0 else LATE

    def failures(self, x: np.ndarray) -> np.ndarray:
        """Its expected failures by each time ``x``, those at 0 too."""
        x = np.asarray(x, dtype=float)
        counts = self.curve.events(x.ravel())["failures"].reshape(x.shape)
        return np.where(x > 0.0, counts, self.dead)

    def down(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return self.curve.down_at(x.ravel()).reshape(x.shape)


class _Cells:
    """The cells of the time left, and what a start in each leads to: the
    chance of a start in each other (``onto``, a row for the cell started
    in), by the starts spread evenly over the cell, and ``first`` by the
    repairs as they fall in it; the unit's ``failures`` and probability of
    being ``down`` at the cells' ends, and its failures by the time left,
    on average over each cell (``failed``)."""

    def __init__(self, unit: _Unit, life, repair, top: float, k: int):
        self.repair, self.rest = repair, unit.rest
        self.ends = ends = _edges(life, repair, top, k, unit.rest)
        width = np.diff(ends)
        cells = len(width)
        x, w = np.polynomial.legendre.leggauss(2)
        x, w = 0.5 * (x + 1.0), 0.5 * w
        points = ends[:-1, None] + width[:, None] * x
        # The repairs still on at each time, read between those of a table.
        times = np.append(0.0, np.geomspace(ends[1], 2.0 * ends[-1], TABLE))
        self.lasting = times, _values(repair, times, "sf")
        left = np.array([self._left(unit, v) for v in points.ravel()])
        onto = -np.diff(left, axis=1).reshape(cells, len(w), cells)
        self.over = _values(repair, ends, "ff")
        density = _values(repair, points.ravel(), "df").reshape(points.shape)
        weights = np.nan_to_num(density) * w
        total = weights.sum(axis=1, keepdims=True)
        weights = np.where(total > 0.0, weights / (total + (total == 0)), w)
        self.onto = np.einsum("jqi,q->ij", onto, w)
        self.first = np.einsum("jqi,jq->ij", onto, weights)
        self.failures, self.down = unit.failures(ends), unit.down(ends)
        self.failed = unit.failures(points) @ w

    def _left(self, unit: _Unit, v: float) -> np.ndarray:
        """The probability that the unit is down at ``v`` with more than
        each of the cells' ends left (the last cell's: all that is longer)."""
        before = self.ends[self.ends < v]
        cuts = np.union1d(before, v - before)
        # Those dead on arrival, and the failures between the cuts.
        fails = np.diff(unit.failures(cuts), prepend=0.0)
        since = v - np.append(0.0, 0.5 * (cuts[1:] + cuts[:-1]))
        lasts = np.interp(np.add.outer(since, self.ends[:-1]), *self.lasting)
        return np.append(fails @ lasts, 0.0)


class _Lag:
    """The mean of functions of time, linear within each step ``h`` of a
    grid from 0 (and 0 before it), at the times between ``low`` and ``high``
    before a point: an array of each, for as many functions. Over many
    steps it is the difference of two of their integrals; over a part of
    one, the function at the middle."""

    def __init__(self, low: np.ndarray, high: np.ndarray, h: float):
        self.h, self.width = h, high - low
        wide = self.width >= h
        self.wide, self.short = np.flatnonzero(wide), np.flatnonzero(~wide)
        self.middle = self._place(0.5 * (low + high)[self.short])
        self.ends = [self._place(end[self.wide]) for end in (low, high)]
        #: How much of the function's value at the point itself is in it.
        self.now = np.zeros(len(low))
        back, part = self.middle
        self.now[self.short] = np.where(back == 1, part, 0.0)
        from_low, from_high = (
            np.where(back == 1, 0.5 * h * part**2, 0.0)
            for back, part in self.ends
        )
        self.now[self.wide] = (from_low - from_high) / self.width[self.wide]

    def _place(self, lag: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Where a time ``lag`` before a point falls: how many points back
        the step it is in starts (1 for the last), and how far into it."""
        back = np.floor(lag / self.h) + 1.0
        return back.astype(int), back - lag / self.h

    def means(self, values, integral, i) -> np.ndarray:
        """The means before the point ``i`` (or each of a column of them) of
        the functions with ``values`` at each point, a row each, and
        ``integral`` up to it."""

        def read(rows, place):
            back, part = place
            k = np.maximum(i - back, 0)
            begins = values[rows, k]
            rises = part * (values[rows, k + 1] - begins)
            return i >= back, k, begins, rises, part

        out = np.zeros(np.shape(i - self.width))
        inside, _, begins, rises, _ = read(self.short, self.middle)
        out[..., self.short] = np.where(inside, begins + rises, 0.0)
        for sign, place in zip((1.0, -1.0), self.ends):
            inside, k, begins, rises, part = read(self.wide, place)
            total = integral[self.wide, k] + self.h * part * (
                begins + 0.5 * rises
            )
            out[..., self.wide] += np.where(inside, sign * total, 0.0)
        out[..., self.wide] /= self.width[self.wide]
        return out


def _follow(cells: _Cells, h: float, n: int) -> np.ndarray:
    """The later starts by each point of a grid of ``n`` steps of ``h``: a
    row for each cell of the time left."""
    ends, count = cells.ends, len(cells.ends) - 1
    lag = _Lag(ends[:-1], ends[1:], h)
    over = _values(cells.repair, h * np.arange(n + 1), "ff")
    repaired = np.clip(over, cells.over[:-1, None], cells.over[1:, None])
    first = cells.first @ (repaired - cells.over[:-1, None])
    solve = np.linalg.inv(np.eye(count) - cells.onto * lag.now)
    first, onto = solve @ first, solve @ cells.onto
    starts, integral = np.zeros((2, count, n + 1))
    for i in range(1, n + 1):
        # (Its own value, 0 as yet, is what ``solve`` stands for.)
        starts[:, i] = first[:, i] + onto @ lag.means(starts, integral, i)
        integral[:, i] = integral[:, i - 1] + 0.5 * h * (
            starts[:, i - 1] + starts[:, i]
        )
        if i % LOOK == 0 and over[i] >= 1.0 - cells.rest:
            total = starts[:, i].sum()
            if total - starts[:, i - LOOK].sum() <= cells.rest * total:
                starts[:, i:] = starts[:, i, None]
                break
    return starts


def _summed(cells: _Cells, starts: np.ndarray, h: float) -> np.ndarray:
    """The probability that the pair is down after a later start, and its
    failures by then, at each point of the grid of the ``starts``. A start
    with ``v`` left adds ``D`` and ``M`` at the time since, up to ``v``: how
    much they change within each cell, times the mean over the cell of the
    starts that long before."""
    lag = _Lag(cells.ends[:-1], cells.ends[1:], h)
    points = np.arange(starts.shape[1])[:, None]

    def means(values):
        steps = 0.5 * h * (values[:, 1:] + values[:, :-1])
        return lag.means(
            np.pad(values, ((0, 0), (0, 1))),
            np.pad(np.cumsum(steps, axis=1), ((0, 0), (1, 0))),
            points,
        )

    # The starts with more than each cell left, or as much.
    longer = np.cumsum(starts[::-1], axis=0)[::-1]
    within = means(starts)
    past = means(np.append(longer[1:], np.zeros_like(longer[:1]), axis=0))
    down, failures = cells.down, cells.failures
    return np.array(
        [
            down[0] * longer[0] + past @ np.diff(down) - within @ down[:-1],
            failures[0] * longer[0]
            + past @ np.diff(failures)
            + within @ (cells.failed - failures[:-1]),
        ]
    )


class _Later:
    """What the later starts of a cycle add: on each of the ``grids``, the
    finest first, its times and at them the probability that the pair is
    down after one and its failures by then. Whether they are ``over`` by
    the end of the last, and then their ``last`` failures and all their
    ``downtime``."""

    def __init__(self, grids: List[Tuple[np.ndarray, np.ndarray]], over):
        from scipy.interpolate import PchipInterpolator

        self.last = float(grids[-1][1][1, -1])
        # (It divides by slopes that may be as good as none.)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            self.parts = [
                (times[-1], PchipInterpolator(times, values, axis=1))
                for times, values in grids
            ]
        self.over = over
        begins, self.downtime = 0.0, 0.0
        for end, read in self.parts:
            self.downtime += float(read.integrate(begins, end)[0])
            begins = end

    def at(self, x: np.ndarray) -> np.ndarray:
        """Both at each time ``x``, each grid read up to its end."""
        out = np.zeros((2, len(x)))
        after = -np.inf
        for end, read in self.parts:
            here = (x > after) & (x <= end)
            if here.any():
                out[:, here] = read(x[here])
            after = end
        out[1, x > after] = self.last
        return out


def _grids(
    life, repair, horizon: float, rest: float = LATE
) -> List[Tuple[float, int]]:
    """The first solution's grids, the finest first: the step of each and
    its steps. Each ends a quarter as far as the one after it, which is read
    from there on, and follows the lives as they are spread and, while they
    come in waves, the repairs."""
    (_, width), (typical, narrow) = _spread(life), _spread(repair)
    soon = float(_values(repair, [FIRST_ALONE], "qf")[0])
    grids: List[Tuple[float, int]] = []
    end = horizon
    while not grids or (end > soon and len(grids) < EARLY_GRIDS):
        begins = end / _grid._EARLY_RATIO
        scale = width
        if begins < WAVES * typical:
            scale = min(width, narrow)
        lasts, density = (
            float(_values(repair, [begins], name)[0]) for name in ("sf", "df")
        )
        if LATE > rest and lasts > rest and density > 0.0:
            # The pace at which the last repairs end.
            scale = min(scale, lasts / density)
        steps = max(STEPS, math.ceil(WIDTH_STEPS * end / scale))
        steps += -steps % _grid._EARLY_RATIO  # one falls where it begins
        grids.insert(0, (end / steps, steps))
        end = begins
    return grids


def _solution(
    unit: _Unit, life, repair, grids, k: int, horizon: float
) -> list:
    """The later starts' values on each of the first solution's ``grids``,
    of cells and steps halved ``k`` times. The failures by where a grid
    begins to be read are the last one's, which followed them closer."""
    late = float(_values(repair, [1.0 - unit.rest], "qf")[0])
    cells = _Cells(unit, life, repair, min(late, horizon), k)
    out: List[np.ndarray] = []
    begins = 0.0
    for h, n in grids:
        starts = _follow(cells, h / 2**k, n * 2**k)
        values = _summed(cells, starts, h / 2**k)[:, :: 2**k]
        if out:
            values[1] += out[-1][1, -1] - values[1, round(begins / h)]
        out.append(values)
        begins = h * n
    return out


def _over(values: np.ndarray, rest: float) -> int:
    """The steps by which a cycle is over, to ``rest`` of it: the pair is
    down in it no more, and fails no more."""
    down, failed = values
    left = (down > rest * down.max()) | (
        failed[-1] - failed > rest * failed[-1]
    )
    return int(np.flatnonzero(left)[-1]) + 1 if left.any() else 1


def _kept_starts(life, repair, unit: _Unit, horizon: float) -> _Later:
    """``_later_starts``, once for each life, repair and horizon."""
    try:
        return _KEPT[life][repair][horizon]
    except (KeyError, TypeError):  # not kept yet, or not kept at all
        pass
    found = _later_starts(life, repair, unit, horizon)
    try:
        kept = _KEPT.setdefault(life, weakref.WeakKeyDictionary())
        kept.setdefault(repair, {})[horizon] = found
    except TypeError:  # a model that is not weakly referenced
        pass
    return found


def _later_starts(life, repair, unit: _Unit, horizon: float) -> _Later:
    """The later starts of a cycle of the pair of lives ``life`` and repairs
    ``repair`` up to ``horizon`` (see the module's notes)."""
    grids = _grids(life, repair, horizon, unit.rest)
    first = _solution(unit, life, repair, grids, 0, horizon)
    # What is past the end of a cycle takes no more work.
    steps = _over(first[-1], unit.rest)
    while len(grids) > 1 and steps * grids[-1][0] <= math.prod(grids[-2]):
        del grids[-1], first[-1]
        steps = _over(first[-1], unit.rest)
    over = steps < grids[-1][1]
    if over:
        grids[-1] = grids[-1][0], steps
        first[-1] = first[-1][:, : steps + 1]
    solutions = [first]
    times = [h * np.arange(n + 1) for h, n in grids]
    read = [times[0] > 0.0] + [
        after > before[-1] for before, after in zip(times, times[1:])
    ]
    sizes = _sizes(unit, life, repair, np.concatenate(_each(times, read)))
    limits: list = []
    apart = math.inf
    for k in range(1, SOLUTIONS):
        solutions.append(_solution(unit, life, repair, grids, k, horizon))
        limits.append(
            [
                np.maximum((4.0 * b - a) / 3.0, 0.0)
                for a, b in zip(*solutions[-2:])
            ]
        )
        if len(limits) < 2:
            continue
        before, last = (
            np.concatenate(_each(limit, read), axis=1) for limit in limits[-2:]
        )
        apart = float(np.max(np.abs(last - before) / (sizes + last)))
        if apart <= RTOL:
            break
    else:
        warnings.warn(
            "The values over time of a cold standby pair with both units "
            f"repaired at once did not settle to {RTOL:g}: the last two "
            f"solutions agree to {apart:.1e} (relative). Check them with a "
            "simulation (availability()).",
            stacklevel=outside_level(),
        )
    return _Later(list(zip(times, limits[-1])), over)


def _each(values: list, read: list) -> list:
    """Of the values on each grid, those at the points it is ``read`` at."""
    return [part[..., here] for part, here in zip(values, read)]


def _sizes(unit: _Unit, life, repair, times: np.ndarray) -> np.ndarray:
    """What the pair's values are at each of the ``times`` with no later
    start: the probability that it is down (the most that it has been by
    then, where cycles start at random times alone; or, if units may be
    dead on arrival, a tenth of the chance that one has been called on in
    the last half of the repairs, and was), and its failures."""
    lasts = _values(repair, times, "sf")
    down = lasts * unit.down(times)
    if unit.dead:
        half = _values(repair, [0.5], "qf")
        called = _values(life, times, "ff") - _values(
            life, np.maximum(times - half, 0.0), "ff"
        )
        down = np.maximum(down, 0.1 * unit.dead * called)
    else:
        down = np.maximum.accumulate(down)
    more = np.diff(unit.failures(times), prepend=0.0)
    failed = np.cumsum(0.5 * (lasts + np.append(1.0, lasts[:-1])) * more)
    # (Under this the rounding shows.)
    return np.maximum([down, failed], 1e-11)


class BothPair(Pair):
    """A cold standby pair with both units repaired at once, new at 0,
    followed up to ``horizon``: ``curve`` is that of one unit on its own,
    from new (see ``_standby_cycle.Pair``, whose cycle alone differs)."""

    close = 1e-4

    def __init__(self, life, repair, switching: float, curve, horizon: float):
        super().__init__(life, repair, switching)
        self.unit = _Unit(curve, self.dead)
        self.horizon = horizon
        self.later = _kept_starts(life, repair, self.unit, horizon)

    def down_in_cycle(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        first = _values(self.repair, x, "sf") * self.unit.down(x)
        return first + self.later.at(x)[0]

    def long_run(self) -> Optional[StandbyLongRun]:
        """The pair's long-run values, from its cycle (see
        ``_standby_both``, whose own are closer); None where a cycle may last
        past ``horizon``."""
        if never_fails(self.life) > 0.0:
            return StandbyLongRun(1.0, 0.0, 0.0, 0.0)
        if self.switching <= 0.0:
            return unswitched(self.life, self.repair)
        late, soon = _values(self.repair, [1.0 - self.unit.rest, SOON], "qf")
        if late > self.horizon or not self.later.over:
            return None
        t = np.geomspace(max(soon, 1e-15 * late), late, TABLE)
        t = np.append(0.0, t)

        def fails(x):  # in a first start, by parts
            return self.unit.failures(x) * _values(self.repair, x, "df")

        def down(x):
            return self.unit.down(x) * _values(self.repair, x, "sf")

        each = [
            _grid._cell_integrals(f, t, self.splits) for f in (fails, down)
        ]
        failures = float(each[0].sum()) + self.later.last
        hours = float(each[1].sum()) + self.later.downtime
        # A failure of the pair is a start more; and the cycle ends as a
        # switch is called on, which may fail.
        more = (1.0 - self.switching) * switched(self.repair, self.switching)
        units, hours, failures = more + [1.0 + failures, hours, failures]
        time = mean_time(self.life) * units + hours
        return StandbyLongRun(
            availability=1.0 - hours / time,
            failure_frequency=failures / time,
            unit_failure_frequency=units / time,
            unavailability=hours / time,
        )

    def cycle(self, t: np.ndarray, convolve, first: np.ndarray) -> Cycle:
        step = t[1]
        failing = in_repair(self.unit.failures, self.repair, t, self.splits)
        failing += _grid._lattice(
            *_grid._cells(lambda x: self.later.at(x)[1], t, self.splits)
        )
        # The pair comes back once for each failure but for what it is down:
        # that, on average over each cell, less what it was over the last.
        cells = _grid._cell_integrals(self.down_in_cycle, t, self.splits)
        back = failing - np.diff(np.append(cells, cells[-1]), prepend=0.0) / (
            step
        )
        units = first + convolve(back, first)
        # (Never clipped: every cycle ends once, however it is rounded.)
        ready = units - failing
        hat = _grid._survival_weights(self.down_in_cycle, t, self.splits)[2]
        return Cycle(ready, ready, failing, units, hat)
