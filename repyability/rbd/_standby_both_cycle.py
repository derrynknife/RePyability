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

**Repairs that take no time** (a share ``z = G(0)``) are over as soon as
what fails at the same instant has failed. The old unit's is then over at 0,
and that matters only if ``B`` is dead on arrival and its own repair goes on:
a later start at 0, the time left that of a whole repair.

The error falls as the square of the ratio and of the step. Both are halved
together, and each two solutions extrapolated, until two such limits agree
to ``_lagged.RTOL`` of the pair's own values, or closer (``DWINDLES``).
"""

import math
import warnings
import weakref
from typing import List, NamedTuple, Optional, Tuple

import numpy as np

from repyability.rbd import _lagged
from repyability.rbd import _point_availability as _grid
from repyability.rbd._model_utils import never_fails
from repyability.rbd._standby_chain import StandbyLongRun
from repyability.rbd._standby_cycle import (
    Cycle,
    Pair,
    Terms,
    Waits,
    _values,
    in_repair,
    mean_time,
    switched,
    total,
    unswitched,
)
from repyability.utils.wrappers import outside_level

#: The first solution's cells of the time left (see ``_edges``): the ratio of
#: each end to the one before, with more over the repairs, and over the
#: lives' width for as many typical lives.
RATIO = 3.0
REPAIR_CELLS = 6
WIDTH_CELLS, WAVES = 2, 4.0
REST_CELLS = 0.7
#: The first solution's steps of a grid, and of those over the lives' width
#: and the repairs' at least.
STEPS = 96
WIDTH_STEPS = 6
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
#: The first cell, which is never halved, is at most this share of a typical
#: repair (one that is soon over may have as little left, however long).
START = 1e-3
#: The finer grids near 0, at most.
EARLY_GRIDS = 24
#: How much closer the cycle is worked out where a share of the units never
#: fails: the pair then fails less from each cycle to the next, and after
#: ``n`` of them what is left is out by ``n`` times what a cycle is.
DWINDLES = 0.1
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
    low, middle = _by(repair, SOON), _by(repair, 0.5)
    low = min(max(low, 1e-15 * middle), START * middle, START * top)
    times = np.union1d(
        np.geomspace(low, top, _lagged.TABLE), _grid.knots(repair)
    )
    times = times[(times >= low) & (times <= top)]
    typical, width = _lagged.spread(life)
    waves = np.minimum(times, WAVES * typical)
    cells = (
        np.log(times / low) / math.log(RATIO)
        + REPAIR_CELLS * _values(repair, times, "ff")
        + WIDTH_CELLS * waves / width
    )
    if rest < LATE:
        lasts = np.maximum(_values(repair, times, "sf"), rest)
        cells -= REST_CELLS * np.log(lasts)
    ends = _lagged.shared_out(times, cells, k)
    return np.concatenate([[0.0], ends, [2.0 * top]])


def _by(repair, share: float) -> float:
    """The time by which a ``share`` is over of the repairs that take any."""
    no_time = float(_values(repair, [0.0], "ff")[0])
    return float(_values(repair, [no_time + (1 - no_time) * share], "qf")[0])


class _Unit(NamedTuple):
    """The unit that operates while the other is repaired, on its own from
    new: its ``curve``, the share of units ``dead`` on arrival, and that of
    the repairs that take ``no_time``."""

    curve: "_grid.GridCurve"
    dead: float
    no_time: float

    @property
    def at_once(self) -> float:
        """Its expected failures at 0: after a repair of no time it may be
        dead again."""
        return self.dead / (1.0 - self.dead * self.no_time)

    @property
    def rest(self) -> float:
        """The share of what happens in a cycle that is as good as none."""
        return LEAST if self.dead > 0.0 else LATE

    def failures(self, x: np.ndarray) -> np.ndarray:
        """Its expected failures by each time ``x``, those at 0 too."""
        x = np.asarray(x, dtype=float)
        counts = self.curve.events(x.ravel())["failures"].reshape(x.shape)
        return np.where(x > 0.0, counts, self.at_once)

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
        times = np.append(
            0.0, np.geomspace(ends[1], 2.0 * ends[-1], _lagged.TABLE)
        )
        self.lasting = times, _values(repair, times, "sf")
        left = self._left(unit, points.ravel())
        onto = -np.diff(left, axis=1).reshape(cells, len(w), cells)
        self.over = _values(repair, ends, "ff")
        # The starts at 0: the unit's own repair, which goes on.
        whole = np.append(self.over[:-1], 1.0)
        self.at_once = unit.no_time * unit.at_once * np.diff(whole)
        density = _values(repair, points.ravel(), "df").reshape(points.shape)
        weights = np.nan_to_num(density) * w
        total = weights.sum(axis=1, keepdims=True)
        weights = np.where(total > 0.0, weights / (total + (total == 0)), w)
        self.onto = np.einsum("jqi,q->ij", onto, w)
        self.first = np.einsum("jqi,jq->ij", onto, weights)
        self.failures, self.down = unit.failures(ends), unit.down(ends)
        self.failed = unit.failures(points) @ w

    def _left(self, unit: _Unit, times: np.ndarray) -> np.ndarray:
        """The probability that the unit is down at each of ``times`` (a row
        each) with more than each of the cells' ends left (the last cell's:
        all that is longer)."""
        cuts = _lagged.pieces(self.ends, times)
        out = np.zeros((len(times), len(self.ends)))
        for row, v, cut, failed in zip(
            out, times, cuts, _lagged.at_each(unit.failures, cuts)
        ):
            # Those dead on arrival, and the failures between the cuts.
            fails = np.diff(failed, prepend=0.0)
            since = v - np.append(0.0, 0.5 * (cut[1:] + cut[:-1]))
            row[:-1] = fails @ np.interp(
                np.add.outer(since, self.ends[:-1]), *self.lasting
            )
        return out


def _follow(cells: _Cells, h: float, n: int) -> np.ndarray:
    """The later starts by each point of a grid of ``n`` steps of ``h``: a
    row for each cell of the time left."""
    over = _values(cells.repair, h * np.arange(n + 1), "ff")
    repaired = np.clip(over, cells.over[:-1, None], cells.over[1:, None])

    def done(starts: np.ndarray, i: int) -> bool:
        if i % LOOK or over[i] < 1.0 - cells.rest:
            return False
        total = starts[:, i].sum()
        return total - starts[:, i - LOOK].sum() <= cells.rest * total

    return _lagged.follow(
        cells.first @ (repaired - cells.over[:-1, None])
        + cells.at_once[:, None],
        cells.onto,
        _lagged.Lag(cells.ends[:-1], cells.ends[1:], h),
        done,
    )


def _summed(cells: _Cells, starts: np.ndarray, h: float) -> np.ndarray:
    """The probability that the pair is down after a later start, and its
    failures by then, at each point of the grid of the ``starts``. A start
    with ``v`` left adds ``D`` and ``M`` at the time since, up to ``v``."""
    on = _lagged.While(starts, cells.ends, h)
    return np.array(
        [on.adds(cells.down), on.adds(cells.failures, cells.failed)]
    )


class _Later:
    """What the later starts of a cycle add: ``read`` gives the probability
    that the pair is down after one, and its failures by then. Whether they
    are ``over`` by the end, and then their ``last`` failures and all their
    ``downtime``."""

    def __init__(self, read: _lagged.Read, over: bool):
        self.read, self.over = read, over
        self.last = float(read.last[1])
        self.downtime = float(read.integral()[0])

    def at(self, x: np.ndarray) -> np.ndarray:
        """Both at each time ``x``."""
        down, failures = self.read.at(x)
        return np.array([down * (x <= self.read.end), failures])


def _grids(
    life, repair, horizon: float, rest: float = LATE
) -> List[Tuple[float, int]]:
    """The first solution's grids, the finest first: the step of each and
    its steps. Each ends a quarter as far as the one after it, which is read
    from there on, and follows the lives as they are spread and, while they
    come in waves, the repairs."""
    (_, width), (typical, narrow) = _lagged.spread(life), _lagged.spread(
        repair
    )
    soon = _by(repair, FIRST_ALONE)
    grids: List[Tuple[float, int]] = []
    end = horizon
    while not grids or (end > soon and len(grids) < EARLY_GRIDS):
        begins = end / _lagged.RATIO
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
        steps += -steps % _lagged.RATIO  # one falls where it begins
        grids.insert(0, (end / steps, steps))
        end = begins
    return grids


def _solution(
    unit: _Unit, life, repair, grids, k: int, horizon: float
) -> list:
    """The later starts' values on each of the first solution's ``grids``,
    the cells and the steps halved ``k`` times. The failures by where a grid
    begins to be read are the last one's, which followed them closer."""
    late = float(_values(repair, [1.0 - unit.rest], "qf")[0])
    cells = _Cells(unit, life, repair, min(late, horizon), k)
    out: List[np.ndarray] = []
    begins = 0.0
    for h, n in (_lagged.halved(grid, k) for grid in grids):
        values = _summed(cells, _follow(cells, h, n), h)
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


def _later_starts(life, repair, unit: _Unit, horizon: float) -> _Later:
    """The later starts of a cycle of the pair of lives ``life`` and repairs
    ``repair`` up to ``horizon`` (see the module's notes)."""
    grids = _grids(life, repair, horizon, unit.rest)

    def solution(k: int) -> List[np.ndarray]:
        return _solution(unit, life, repair, grids, k, horizon)

    first = solution(0)
    # What is past the end of a cycle takes no more work.
    over = _lagged.cut_short(grids, first, lambda v: _over(v, unit.rest))
    limit = _lagged.settled(
        solution,
        first,
        grids,
        lambda times: _sizes(unit, life, repair, times),
        "a cold standby pair with both units repaired at once",
        _lagged.RTOL * (DWINDLES if never_fails(life) > 0.0 else 1.0),
    )
    return _Later(_lagged.Read(*limit), over)


def _sizes(unit: _Unit, life, repair, times: np.ndarray) -> np.ndarray:
    """What the pair's values are at each of the ``times`` with no later
    start: the probability that it is down (the most that it has been by
    then, where cycles start at random times alone; or, if units may be
    dead on arrival, a tenth of the chance that one has been called on in
    the last half of the repairs, and was), and its failures."""
    lasts = _values(repair, times, "sf")
    down = lasts * unit.down(times)
    if unit.dead:
        half = _by(repair, 0.5)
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
        dead, no_time = (
            float(_values(model, [0.0], "ff")[0]) for model in (life, repair)
        )
        self.unit = _Unit(curve, dead, no_time)
        super().__init__(life, repair, switching)
        self.horizon = horizon
        self.later = _lagged.kept(
            _KEPT,
            life,
            repair,
            horizon,
            lambda: _later_starts(life, repair, self.unit, horizon),
        )

    def begins(self) -> Tuple[float, float]:
        # The unit that operates fails at 0, and so does the old one if it is
        # back at once as the other's repair goes on.
        unit = self.unit
        later = unit.no_time * (1.0 - unit.no_time) * unit.at_once**2
        return 0.0, unit.at_once + later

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
        late = float(_values(self.repair, [1.0 - self.unit.rest], "qf")[0])
        soon = _by(self.repair, SOON)
        if late > self.horizon or not self.later.over:
            return None
        t = np.geomspace(max(soon, 1e-15 * late), late, _lagged.TABLE)
        t = np.append(0.0, t)

        def fails(x):  # in a first start, by parts
            return self.unit.failures(x) * _values(self.repair, x, "df")

        def down(x):
            return self.unit.down(x) * _values(self.repair, x, "sf")

        each = [
            _grid._cell_integrals(f, t, self.splits) for f in (fails, down)
        ]
        failures = float(each[0].sum()) + self.later.last
        failures += self.unit.no_time * self.unit.at_once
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

    def waits(self, step: float, end: float) -> Tuple[float, float]:
        """Its lives' guaranteed time (see ``_standby_cycle.Pair``): its
        repairs end as others start, so none of theirs is told apart. With
        units dead on arrival its cycle does not tell that either, and it
        warns."""
        life = super().waits(step, end)[0]
        if self.dead > 0.0 and 0.0 < life < end:
            warnings.warn(
                "The values over time of a cold standby pair with both units "
                "repaired at once, of lives that have a guaranteed time and "
                "units dead on arrival, may be some percent out just after "
                f"each multiple of that time ({life:.6g}). Check them with a "
                "simulation (availability()), or give the group one repair "
                "crew.",
                stacklevel=outside_level(),
            )
            life = 0.0
        return life, 0.0

    def cycle(self, on: Waits, first: Terms) -> Cycle:
        alive, step, splits = on.key(1, 0), on.t[1], self.splits
        start = on.after(alive)
        failing = in_repair(
            self.unit.failures, self.repair, on.t, splits, start
        )
        later = on.measure(lambda x: self.later.at(x)[1], alive, splits)
        failing += later[alive]
        # (Those as the old unit's repair is over at once are the pair's too.)
        failing[0] += self.unit.no_time * self.unit.at_once
        # The pair comes back once for each failure but for what it is down:
        # that, on average over each cell, less what it was over the last.
        cells = _grid._cell_integrals(
            lambda x: self.down_in_cycle(start + x), on.t, splits - start
        )
        back = failing - np.diff(np.append(cells, cells[-1]), prepend=0.0) / (
            step
        )
        units = total(first, on.times({alive: back}, first))
        # (Never clipped: every cycle ends once, however it is rounded.)
        ready = total(units, {alive: -failing})
        hat = on.lasting(self.down_in_cycle, alive, splits)
        return Cycle(ready, ready, {alive: failing}, units, hat)
