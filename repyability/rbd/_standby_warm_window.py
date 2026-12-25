"""A warm standby pair with general lives and repairs, one repair at a time,
over time from new (UC-206): ``units=2``, ``k=1``, a spare that uses its
life at ``dormancy_factor`` ``d`` (above 0) while it waits, and a switch
that is sure. (Its long run: ``_standby_warm``. A spare that does not age:
``_standby_cycle``.)

**The runs.** Look at the pair each time a unit starts to operate as the
other's repair starts, with the life ``y`` it has used, and call it a *run*.
For as long as the unit operates, the other is on its own: repaired, waiting
until it fails or not, repaired again. That does not depend on ``y``. So
when the unit fails, after ``s``, all that matters of the other follows from
``s`` alone:

- it waits, and has used ``y' = d (s - v)`` of its life since its last
  repair ended at ``v``: it is switched in, and a run from ``y'`` begins;
- it is in repair, with ``w`` left: the pair is down for ``w``. Then a new
  unit begins a run (``y = 0``), if it is not dead on arrival. One that is
  has failed at once: the pair is down again, for the whole of the other's
  repair.

With ``r`` the expected number of the other's repairs that have ended ``v``
into a run (it starts in one), the first has the chance ``S(y') dr(v)``,
``S`` the life's survival function; and with ``n`` the expected number that
have started, the one at 0 with them, the second ``int dn(u) g(s - u + w)``.
Both come from the curve of one unit whose lives last ``1 / d`` times as
long, down at first.

**The kinds of start** (see ``_lagged``) are a run, by how long it will last,
and a time down, by how long that will; each in cells. A run that begins at
``y`` lasts a time in each cell with the chance ``S(y + s) / S(y)`` falls by
over it. What runs begin at, ``y'``, is shared between the nodes of a grid of
the life used, so that its mean is kept, and only stands between a run that
ends and the next.

**From new** both units have used nothing. Until one fails it is certain
where they are: the one that operates, at ``s``, and the other goes on
having used ``d s``; or the spare, at ``v``, and the one that operates goes
on from ``v``. Either way a run begins. What units dead on arrival do at 0
is apart (``WarmPair``).

The pair is down for as many times down as have begun and not ended; it
fails as each begins; and its units' failures are the ends of runs, the
spares' within runs, by how many repairs have started since each began, and
those of the units dead on arrival as they are put in.

**Repairs that take no time** (a share ``z``) are over as soon as what fails
at the same instant has failed. So a spare may wait from the very start of a
run; and a unit put in as the pair is down, dead with the chance ``d``, is
put in once more, dead again, for each such repair: it fails the pair ``a = d
/ (1 - d z)`` times on average, and leaves it down ``(1 - z) a`` of the time.
"""

import math
import weakref
from functools import cached_property
from typing import Any, List, NamedTuple, Optional, Tuple

import numpy as np

from repyability.rbd import _lagged
from repyability.rbd import _point_availability as _grid
from repyability.rbd._model_utils import model_mean, never_fails
from repyability.rbd._standby_chain import StandbyLongRun
from repyability.rbd._standby_cycle import AtZero, PairCurve, _values

#: The first solution's cells of a run's length and of a time down: the
#: ratio of each end to the one before, more over the repairs, and more over
#: the lives' width for as many typical lives. And the nodes of the life
#: used, which are closer.
RATIO = 2.5
REPAIR_CELLS = 6
WIDTH_CELLS, WAVES = 6, 4.0
LEFT_CELLS = 1
RISING_CELLS = 0.5
USED_RATIO = 1.2
#: The first solution's steps of a grid, and of those over the lives' width
#: and the repairs' at least.
STEPS = 96
WIDTH_STEPS = 8
PACE_STEPS = 6
#: The finer grids near 0 go on until one ends with this share of the lives
#: over: two in turn then are under what counts. The cells start where the
#: share ``LATE`` of the lives is over, or ``SOON`` of the repairs, and end
#: where ``LATE`` of either is left.
FIRST = 1e-9
SOON, LATE = 1e-5, 1e-10
#: The first cell is at most this share of a typical life or repair.
START = 1e-3
#: A count that is as good as none.
NONE = 1e-25
EARLY_GRIDS = 24
#: The Gauss points of each cell.
POINTS = 3
#: The curve's points for each step it is worked out on.
FINER = 16
#: How close the rates and the unavailability are to their last over the rest
#: of the first solution where the pair is taken to have settled; and the
#: shares of a solution's length they are averaged over.
CLOSE = 1e-5
#: The agreement of two limits that ends the halving: the last is some six
#: times closer at least.
RTOL = 4e-3

#: The grids and the values on them of each life and repair, kept while the
#: models live (as ``_standby_warm`` keeps its own).
_KEPT: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()

_GL_X, _GL_W = np.polynomial.legendre.leggauss(POINTS)
_GL_X, _GL_W = 0.5 * (_GL_X + 1.0), 0.5 * _GL_W


def _at(model, x, name: str) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return _values(model, x.ravel(), name).reshape(x.shape)


def _by(model, share: float) -> float:
    """The time by which a ``share`` is over of a model's times that neither
    are over at once nor never end."""
    dead = float(_values(model, [0.0], "ff")[0])
    ending = 1.0 - never_fails(model) - dead
    return float(_values(model, [dead + ending * share], "qf")[0])


class Slower:
    """A life used up at the pace ``d``: it lasts ``1 / d`` times as long."""

    def __init__(self, life, d: float):
        self.life, self.d = life, d
        self.never_fails = float(never_fails(life))

    def sf(self, x):
        return self.life.sf(self.d * np.asarray(x, dtype=float))

    def ff(self, x):
        return self.life.ff(self.d * np.asarray(x, dtype=float))

    def df(self, x):
        x = self.d * np.asarray(x, dtype=float)
        return self.d * np.asarray(self.life.df(x))

    def qf(self, p):
        return np.asarray(self.life.qf(p)) / self.d

    def mean(self):
        return model_mean(self.life) / self.d


def _nodes(y: np.ndarray, at: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """``mass`` at each of ``at`` (a row of them for each column of what is
    returned, or one) shared between the nodes ``y`` either side."""
    at, mass = np.minimum(np.atleast_2d(at), y[-1]), np.atleast_2d(mass)
    lower = np.clip(np.searchsorted(y, at, side="right") - 1, 0, len(y) - 2)
    share = (at - y[lower]) / (y[lower + 1] - y[lower])
    out = np.zeros((len(y), len(at)))
    column = np.broadcast_to(np.arange(len(at))[:, None], at.shape)
    np.add.at(out, (lower, column), mass * (1.0 - share))
    np.add.at(out, (lower + 1, column), mass * share)
    return out


def _shares(over: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """How much of what falls in each cell has fallen by each time: from the
    distribution at the times (``over``) and at the cells' ``ends``."""
    whole = np.diff(ends)[:, None]
    part = np.clip(over - ends[:-1, None], 0.0, whole)
    return np.divide(part, whole, out=np.zeros_like(part), where=whole > 0.0)


def _finer(t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The points of the grid ``t`` with its first steps cut finely, the
    first of all towards 0, where a life may fail at a rate without end; and
    which of them are the grid's."""
    begins = t[1] * np.geomspace(1e-12, 1.0, 97)
    steps = np.linspace(t[:-1][:32], t[1:][:32], 9)
    fine = np.unique(np.concatenate([t, begins, steps.ravel()]))
    return fine, np.searchsorted(fine, t)


def _summed(steps: np.ndarray) -> np.ndarray:
    """What the ``steps`` (along the last axis) come to by each point."""
    out = np.zeros((*steps.shape[:-1], steps.shape[-1] + 1))
    np.cumsum(steps, axis=-1, out=out[..., 1:])
    return out


class Alone(NamedTuple):
    """A unit on its own that uses its life at a ``pace``, failing and
    repaired in turn, by its ``curve``: from new, or down at first. At 0
    ``at_once`` repairs have started, but for the one it is down in."""

    curve: "_grid.GridCurve"
    pace: float
    new: bool
    at_once: float

    def repairs(self, x: np.ndarray) -> np.ndarray:
        """Its repairs started by each time, one at 0 too."""
        x = np.asarray(x, dtype=float)
        counts = self.curve.events(x.ravel())["failures"].reshape(x.shape)
        counts = np.where(x > 0.0, counts, self.at_once)
        return counts if self.new else 1.0 + counts

    def down(self, x: np.ndarray) -> np.ndarray:
        """The probability that it is in repair then."""
        x = np.asarray(x, dtype=float)
        return self.curve.down_at(x.ravel()).reshape(x.shape)


class Cells:
    """Cells halved ``k`` times, up to ``horizon``, for the starts of a
    ``pair``: the ends of those of a run's length (``runs``) and of a time in
    repair (``downs``); the nodes of the life ``used`` as a run begins, and
    the chance that one from each node ends in each cell (``ending``)."""

    def __init__(self, pair: "WarmPair", horizon: float, k: int):
        self.pair = pair
        life, repair = pair.life, pair.repair
        self.runs = runs = self._cells(min(pair.longest, horizon), k)
        self.downs = downs = self._cells(
            min(_by(repair, 1.0 - LATE), horizon), k, waves=False
        )
        used = self._used(k)
        # The chance that a run from each node ends in each cell (the last:
        # that it is longer).
        ends = used + runs[:, None]
        over, on = _at(life, ends, "ff"), _at(life, ends, "sf")
        ending = np.where(
            over[1:] < 0.5, np.diff(over, axis=0), -np.diff(on, axis=0)
        )
        ending[-1] = on[-2]
        ending = ending / np.maximum(on[0], _grid._LEAST)
        self.used, self.ending = used, ending
        times = np.append(
            0.0,
            np.geomspace(downs[1], 2.0 * runs[-1] + downs[-1], _lagged.TABLE),
        )
        self.lasting = times, _values(repair, times, "sf")

    def met(self, unit: Alone, ends: np.ndarray):
        """What a ``unit`` on its own has come to at the end of a time in each
        of the cells between ``ends``, but the last: working, having used
        about the life of each node; or in repair, with the time in each cell
        left. The chances of these (a row each) at ``POINTS`` times in each
        cell (the last two axes), and those times."""
        life, used, downs = self.pair.life, self.used, self.downs
        points = ends[:-1, None] + np.diff(ends)[:, None] * _GL_X
        works = np.zeros((len(used), *points.shape))
        repaired = np.zeros((len(downs) - 1, *points.shape))
        cuts = _lagged.pieces(ends, points[:-1].ravel())
        middles = [0.5 * (cut[1:] + cut[:-1]) for cut in cuts]
        since = [s - m for s, m in zip(points.ravel(), middles)]
        for at, s, started, fixing, unused, ago in zip(
            np.ndindex(points[:-1].shape),
            points.ravel(),
            _lagged.at_each(unit.repairs, cuts),
            _lagged.at_each(unit.down, cuts),
            _lagged.at_each(
                lambda x: _values(life, unit.pace * x, "sf"), since
            ),
            since,
        ):
            begun, ago_or_all = np.diff(started, prepend=0.0), np.append(
                s, ago
            )
            # (Those over at the start, of no time, wait from then.)
            unused = np.append(_values(life, [unit.pace * s], "sf"), unused)
            some = begun > NONE  # soon in a run, hardly a spare has failed
            left = begun[some] @ np.interp(
                np.add.outer(ago_or_all[some], downs[:-1]), *self.lasting
            )
            repaired[:, *at] = -np.diff(left, append=0.0)
            ended = np.maximum(np.diff(started - fixing, prepend=0.0), 0.0)
            works[:, *at] = _nodes(
                used, unit.pace * ago_or_all, ended * unused
            )[:, 0]
        if unit.new:
            # Or it has not failed yet.
            s = points[:-1].ravel()
            first = _values(life, unit.pace * s, "sf")
            works[:, :-1] += _nodes(
                used, unit.pace * s[:, None], first[:, None]
            ).reshape(works[:, :-1].shape)
        # One or the other: what is lost of that is lost of the pair, more
        # and more as time goes on.
        each = works.sum(axis=0) + repaired.sum(axis=0)
        each[-1] = 1.0
        return works / each, repaired / each, points

    def _cells(self, top: float, k: int, waves: bool = True) -> np.ndarray:
        """The ends of cells of time from 0 to ``top`` and one past it, for
        all that is longer."""
        life, repair = self.pair.life, self.pair.repair
        # The first cell is never halved: nothing much is to happen in it.
        low = min(_by(repair, SOON), START * _by(repair, 0.5))
        if waves:
            low = min(low, _by(life, LATE), START * _by(life, 0.5))
        low = min(max(low, 1e-12 * top), START * top)
        times = np.union1d(
            np.geomspace(low, top, _lagged.TABLE), _grid.knots(repair)
        )
        times = times[(times >= low) & (times <= top)]
        cells = np.log(times / low) / math.log(RATIO)
        cells += REPAIR_CELLS * _values(repair, times, "ff")
        typical, width = _lagged.spread(life)
        cells += WIDTH_CELLS * np.minimum(times, WAVES * typical) / width
        if waves:
            never = never_fails(life)
            left = (_values(life, times, "sf") - never) / (1.0 - never)
            cells -= LEFT_CELLS * np.log(np.maximum(left, LATE))
            cells += self._rising(times)
        ends = _lagged.shared_out(times, self.pair.closer * cells, k)
        return np.concatenate([[0.0], ends, [2.0 * top]])

    def _rising(self, times: np.ndarray) -> np.ndarray:
        """The cells there are to be by each time for the first failures,
        which come faster by as high a power of it as the lives wear."""
        failed = _values(self.pair.life, times, "ff")
        return RISING_CELLS * np.log(np.maximum(failed, FIRST) / FIRST)

    def _used(self, k: int) -> np.ndarray:
        """The nodes of the life that a unit has used, from 0 up."""
        life = self.pair.life
        top = _by(life, 1.0 - LATE)
        typical, width = _lagged.spread(life)
        low = min(max(_by(life, LATE), 1e-12 * top), 1e-3 * top)
        used = np.geomspace(low, top, _lagged.TABLE)
        cells = np.log(used / low) / math.log(USED_RATIO)
        cells += WIDTH_CELLS * np.minimum(used, WAVES * typical) / width
        cells += self._rising(used)
        nodes = _lagged.shared_out(used, self.pair.closer * cells, k)
        # The first stretch is halved too: early on, that is where all of what
        # a spare has used is.
        return np.append(np.linspace(0.0, low, 2**k + 1)[:-1], nodes)


class _Kinds(Cells):
    """The kinds of start (see the module's notes): ``onto``, the chance of
    each after each; and what the pair starts with."""

    def __init__(self, pair: "WarmPair", horizon: float, k: int):
        super().__init__(pair, horizon, k)
        runs, downs, ending = self.runs, self.downs, self.ending
        # What a run's end leads to: a run from each node, a time down.
        begins, falls, points = self.met(pair.spare, runs)
        self.over = _values(pair.repair, downs, "ff")
        self.over[-1] = 1.0
        new, fails = ending[:, :1], pair.at_once
        self.onto = np.block(
            [
                [
                    ending @ (begins @ _GL_W),
                    np.repeat(
                        (1.0 - (1.0 - pair.no_time) * fails) * new,
                        len(falls),
                        1,
                    ),
                ],
                [
                    falls @ _GL_W,
                    np.repeat(
                        fails * np.diff(self.over)[:, None], len(falls), 1
                    ),
                ],
            ]
        )
        # A run begun at a time that is known is followed at every time.
        self.points = points[:-1].ravel()
        self.after = np.vstack(
            [
                ending @ begins[:, :-1].reshape(len(self.used), -1),
                falls[:, :-1].reshape(len(falls), -1),
            ]
        )
        # The spare's failures by each time into a run, and by its end.
        self.spares = pair.spare.repairs(runs) - 1.0
        self.within = (pair.spare.repairs(points) - 1.0) @ _GL_W


class _Known(NamedTuple):
    """What units dead on arrival at 0 lead to: ``starts`` of each kind, by
    each time; and themselves the pair's ``values`` (see
    ``WarmPair._values_on``)."""

    starts: np.ndarray
    values: np.ndarray


class WarmPair(AtZero):
    """A warm standby pair new at 0, one repair at a time: lives ``life``,
    repairs ``repair``, a spare that uses its life at ``dormancy``. ``other``
    is the curve of a unit of its spares' lives (``Slower``) and its repairs
    alone, down at first (see the module's notes). Of the units dead on
    arrival, it says what they do at 0: ``failures`` of the pair, those of
    its ``units``, and the probability that it is ``down`` for both."""

    close = 1e-4
    #: How many times as many cells the first solution has, and the most
    #: solutions (as ``_lagged`` has it).
    closer: float = 1.0
    solutions: Optional[int] = None
    what = "a warm standby pair with one repair at a time"

    def __init__(self, life, repair, dormancy: float, other):
        self.life, self.repair, self.dormancy = life, repair, dormancy
        self.dead, self.no_time = (
            float(_values(model, [0.0], "ff")[0]) for model in (life, repair)
        )
        # The failures at once of a unit put in beside a repair that goes on.
        self.at_once = self.dead / (1.0 - self.dead * self.no_time)
        self.spare = Alone(
            other, dormancy, False, self.no_time * self.at_once
        )
        self.failures, self.units = self._at_zero()

    def _at_zero(self) -> Tuple[float, float]:
        """The expected failures at 0 of the pair, and of its units: of both,
        and then of each put in as a repair of no time is over; and of the
        spare in a run that begins then."""
        dead, no_time = self.dead, self.no_time
        again = dead * no_time * self.at_once  # of those, both dead at first
        runs = 1.0 - dead**2 * (1.0 - no_time) / (1.0 - dead * no_time)
        runs -= (1.0 - dead) ** 2  # begun with a repair at 0
        return (
            dead * (dead + again),
            2.0 * dead + dead * again + runs * no_time * self.at_once,
        )

    @cached_property
    def longest(self) -> float:
        """The longest run that is followed (all but nearly none end by it),
        without end if some units never fail."""
        if never_fails(self.life) > 0.0:
            return math.inf
        return _by(self.life, 1.0 - LATE)

    def down(self, x: np.ndarray) -> np.ndarray:
        return self.dead * self.at_once * _values(self.repair, x, "sf")

    def _from_new(self, kinds: Cells, t: np.ndarray):
        """Until one of two new units fails, the first or the spare: the runs
        that begin as it does, by their lengths, and its failures, by each
        time ``t``."""
        d, (fine, at) = self.dormancy, _finer(t)
        middle = 0.5 * (fine[1:] + fine[:-1])
        first = np.diff(_values(self.life, fine, "ff"))
        spare = np.diff(_values(self.life, d * fine, "ff"))
        first_fails = first * _values(self.life, d * middle, "sf")
        spare_fails = spare * _values(self.life, middle, "sf")
        runs = kinds.ending @ (
            _nodes(kinds.used, d * middle[:, None], first_fails[:, None])
            + _nodes(kinds.used, middle[:, None], spare_fails[:, None])
        )
        return _summed(runs)[:, at], _summed(first_fails + spare_fails)[at]

    def _kinds(self, horizon: float, k: int) -> Any:
        """Its kinds of start on cells halved ``k`` times."""
        return _Kinds(self, horizon, k)

    def _values_on(self, kinds: Any, h: float, n: int) -> np.ndarray:
        """The probability that the pair is down, its failures and its
        units', at each point of a grid of ``n`` steps of ``h``: but for
        what it does at 0."""
        t, runs, downs = h * np.arange(n + 1), kinds.runs, kinds.downs
        count = len(runs) - 1
        new, failed = self._from_new(kinds, t)
        starts = np.zeros((len(kinds.onto), n + 1))
        starts[:count] = new
        known = self._known(kinds, t) if self.dead > 0.0 else None
        if known is not None:
            starts += known.starts
        lag = _lagged.Lag(
            np.append(runs[:-1], downs[:-1]), np.append(runs[1:], downs[1:]), h
        )
        starts = _lagged.follow(starts, kinds.onto, lag)
        begun, down = starts[:count], starts[count:]
        # The spare fails, and is repaired, while a run lasts.
        run = _lagged.While(begun, runs, h)
        back = _lagged.before(down, downs, h)
        units = (
            run.over.sum(axis=0)
            + failed
            + self.at_once * back.sum(axis=0)
            + run.adds(kinds.spares, kinds.within)
        )
        # (Of the units dead as they are put in, the first is down.)
        again = self.no_time * self.at_once * back.sum(axis=0)
        out = [(down - back).sum(axis=0), down.sum(axis=0) + again, units]
        return np.array(out) + (0.0 if known is None else known.values)

    def _known(self, kinds: _Kinds, t: np.ndarray) -> "_Known":
        """What follows units dead on arrival at 0. If one is, a run of the
        other begins then. If both are, the pair is down until the first of
        them is back that is not dead again, and a run begins: soon, where
        repairs are short, so that these runs too are followed at every time
        rather than cell by cell."""
        dead, size = self.dead, len(t)
        convolve = _grid._Spectra(size).convolve
        splits = _grid.knots(self.repair)

        def lasts(x):
            return _values(self.repair, x, "sf")

        with np.errstate(divide="ignore", invalid="ignore"):
            repaired = _grid._lattice(
                *_grid._cells(
                    lambda x: _values(self.repair, x, "ff"), t, splits
                )
            )
            under = _grid._survival_weights(lasts, t, splits)[2]
        again = -dead * repaired
        again[0] += 1.0
        back = dead**2 * convolve(repaired, _grid._series_inverse(again, size))
        # What starts at 0 itself is apart (see ``_at_zero`` and ``down``).
        later = back.copy()
        later[0] -= dead * self.no_time * self.at_once
        spares_at_once = self.no_time * self.at_once * (1.0 - dead)
        runs = (1.0 - dead) * back
        runs[0] += 2.0 * dead * (1.0 - dead)
        # One such run: what it ends in, and the spare's failures in it.
        fine, at = _finer(t)
        middle = 0.5 * (fine[1:] + fine[:-1])
        ends = np.diff(_values(self.life, fine, "ff")) / (1.0 - dead)
        on = _values(self.life, middle, "sf") / (1.0 - dead)
        spares = np.diff(self.spare.repairs(fine)) * on
        after = kinds.after @ _nodes(
            kinds.points, middle[:, None], ends[:, None]
        )
        after, units = _summed(after)[:, at], _summed(ends + spares)[at]
        returned = dead * _grid._running(later)
        return _Known(
            np.array([convolve(runs, each) for each in after]),
            np.array(
                [
                    dead * convolve(later, under),
                    returned,
                    returned
                    + convolve(runs, units)
                    + spares_at_once * _grid._running(later),
                ]
            ),
        )

    def _grids(self, horizon: float) -> List[_lagged.Grid]:
        """The first solution's grids, the finest first (see
        ``_standby_both_cycle._grids``)."""
        (_, width), (typical, narrow) = (
            _lagged.spread(self.life),
            _lagged.spread(self.repair),
        )
        soon = _by(self.life, FIRST)
        if self.dead > 0.0:
            soon = min(soon, _by(self.repair, 1e-4))
        grids: List[_lagged.Grid] = []
        end = horizon
        while not grids or (end > soon and len(grids) < EARLY_GRIDS):
            begins = end / _lagged.RATIO
            scale = width
            if begins < WAVES * typical:
                scale = min(width, narrow)
            steps = max(STEPS, math.ceil(WIDTH_STEPS * end / scale))
            over, density = (
                float(_values(self.life, [begins], name)[0])
                for name in ("ff", "df")
            )
            if FIRST < over < 0.5:
                # As fast as the first failures come.
                pace = PACE_STEPS * end * density / over
                steps = max(steps, math.ceil(pace))
            steps += -steps % _lagged.RATIO
            grids.insert(0, (end / steps, steps))
            end = begins
        return grids

    def curve(self, horizon: float) -> PairCurve:
        """The pair over ``[0, horizon]``: once it has settled before then,
        as it was last."""
        grids, read, long_run = _lagged.kept(
            _KEPT,
            self.life,
            self.repair,
            (type(self), self.dormancy, horizon),
            lambda: self._followed(horizon),
        )
        curves: List[PairCurve] = []
        for h, n in grids:
            step = h / FINER
            down, failures, units = read.at(step * np.arange(FINER * n + 1))
            down[0] = failures[0] = units[0] = 0.0
            curve = PairCurve(step, down, failures, units, long_run, self)
            curve.early = curves[-1] if curves else None
            curves.append(curve)
        return curves[-1]

    def _followed(self, horizon: float):
        """The grids that the pair is followed on to ``horizon``, or until it
        has settled, its values on them (see ``_values_on``) and, if it has,
        those it settled at."""
        grids = self._grids(horizon)

        def solution(k: int) -> List[np.ndarray]:
            kinds = self._kinds(horizon, k)
            out: List[np.ndarray] = []
            begins = 0.0
            for h, n in (_lagged.halved(grid, k) for grid in grids):
                values = self._values_on(kinds, h, n)
                if out:
                    at = round(begins / h)
                    values[1:] += (out[-1][1:, -1] - values[1:, at])[:, None]
                out.append(values)
                begins = h * n
            return out

        first = solution(0)
        over = _lagged.cut_short(grids, first, _settles)
        grids, values = _lagged.settled(
            solution,
            first,
            grids,
            self._sizes,
            self.what,
            RTOL,
            self.solutions,
        )
        long_run = None
        if over:
            (h, n), (down, failures, units) = grids[-1], values[-1]
            since = n - n // 8
            long_run = StandbyLongRun(
                1.0 - float(down[-1]),
                float(failures[-1] - failures[since]) / (h * (n - since)),
                float(units[-1] - units[since]) / (h * (n - since)),
                float(down[-1]),
            )
        return grids, _lagged.Read(grids, values), long_run

    def _sizes(self, times: np.ndarray) -> np.ndarray:
        """The least that the pair's values count as (they are followed to a
        share of themselves above it)."""
        down = self.down(times)
        return np.array(
            [
                np.maximum(down, 1e-11),
                np.full(len(times), max(self.failures, 1e-11)),
                np.full(len(times), max(self.units, 1e-11)),
            ]
        )


def _settles(values: np.ndarray) -> int:
    """The steps by which the pair has settled, by the first solution's
    ``values``: from there on it is down as often as at the end, and the
    counts rise as they do there, to ``CLOSE``."""
    n = values.shape[1] - 1
    window = max(n // 16, 1)
    rates = np.diff(values[1:], axis=1)
    sums = np.cumsum(np.pad(rates, ((0, 0), (1, 0))), axis=1)
    means = (sums[:, window:] - sums[:, :-window]) / window
    down = values[0][window:]
    off = np.abs(means - means[:, -1:]) > CLOSE * means[:, -1:]
    off = off.any(axis=0) | (np.abs(down - down[-1]) > CLOSE * down[-1])
    last = np.flatnonzero(off)
    steps = (int(last[-1]) if last.size else 0) + window + 1
    return min(steps, n) if steps <= 0.75 * n else n
