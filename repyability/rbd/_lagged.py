"""Renewal equations whose starts are of many kinds, each a time apart.

What follows a repairable group of units over time (a standby pair: UC-205
and UC-206) can be told as a sequence of *starts*, each of a kind that says
all that matters of what comes next, and after how long. With the kinds taken
in cells -- of a repair's time left, of how long a unit runs until it fails
-- the expected number of starts of each kind by ``t`` solves

    ``N(t) = first(t) + onto @ (the mean of N over t - lag)``

``onto`` the chance of a start of each kind (a row) after one of each other
(a column), and ``lag`` how long that takes: a time spread evenly between two
ends, ``low`` and ``high``, one pair for each kind (``Lag``). It is followed
step by step on a grid (``follow``), ``N`` linear within a step, so that the
mean over a lag is exact whether that is many steps wide or a small part of
one. Everything summed is a chance, never negative.

The error falls as the square of the cells' and of the grid's step: both are
halved together, and each two solutions extrapolated, until two such limits
agree to ``RTOL`` (``settled``). The values are worked out on *grids*, each
read from where the one before it, of finer steps, ends (``Read``).
"""

import math
import warnings
import weakref
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np

from repyability.rbd._model_utils import never_fails
from repyability.rbd._standby_cycle import _values
from repyability.utils.wrappers import outside_level

#: The agreement of two limits, relative to the values' own sizes, that ends
#: the halving: the last is some ten times closer than the two are to each
#: other, and the accuracy standard allows 1e-3.
RTOL = 1.5e-3
#: The most solutions.
SOLUTIONS = 5
#: Where a table of times that is read between has its points, each some
#: thousandths past the one before.
TABLE = 2**14
#: The most values, of a row for each cell, that are read before each point at
#: once: a score of arrays as large are held while they are.
TOGETHER = 2**20
#: A grid's end over that of the finer one before it.
RATIO = 4
#: A value that is as good as none.
NONE = 1e-200

_GL_X, _GL_W = np.polynomial.legendre.leggauss(4)

#: A grid: its step, and its steps.
Grid = Tuple[float, int]


def spread(life) -> Tuple[float, float]:
    """The median and the width (the middle 80%) of the lives that neither
    are over at once nor never end."""
    dead = float(_values(life, [0.0], "ff")[0])
    shares = dead + (1.0 - never_fails(life) - dead) * np.array(
        [0.1, 0.5, 0.9]
    )
    low, middle, high = _values(life, shares, "qf")
    return float(middle), float(high - low)


def shared_out(times: np.ndarray, cells: np.ndarray, k: int) -> np.ndarray:
    """The ends of cells from the first of ``times`` to the last, ``cells``
    how many there are to be by each of them; every one halved ``k`` times."""
    cells = cells - cells[0]
    ends = np.linspace(0.0, cells[-1], math.ceil(cells[-1]) * 2**k + 1)
    return np.interp(ends, cells, times)


def pieces(ends: np.ndarray, times: np.ndarray) -> List[np.ndarray]:
    """For each of ``times``, the ends of pieces of the time from 0 to it:
    those of the cells ``ends``, and as far from it as those are from 0."""
    before = [ends[ends < time] for time in times]
    return [np.union1d(each, t - each) for t, each in zip(times, before)]


def at_each(function, arrays: List[np.ndarray]) -> List[np.ndarray]:
    """``function`` at each of the ``arrays`` of times, asked once."""
    at = np.cumsum([len(each) for each in arrays])[:-1]
    return np.split(function(np.concatenate(arrays)), at)


class Lag:
    """The mean of functions of time, linear within each step ``h`` of a
    grid from 0 (and 0 before it), at the times between ``low`` and ``high``
    before a point: an array of each, for as many functions. Over many
    steps it is the difference of two of their integrals; over a part of
    one, the function at the middle."""

    def __init__(self, low: np.ndarray, high: np.ndarray, h: float):
        self.h, self.low, self.high = h, low, high
        self.width = high - low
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

    def over(self, values: np.ndarray) -> np.ndarray:
        """The means before each point of functions with ``values`` at every
        one: a row for each."""
        steps = 0.5 * self.h * (values[:, 1:] + values[:, :-1])
        return self.means(
            np.pad(values, ((0, 0), (0, 1))),
            np.pad(np.cumsum(steps, axis=1), ((0, 0), (1, 0))),
            np.arange(values.shape[1])[:, None],
        ).T


def before(values: np.ndarray, ends: np.ndarray, h: float) -> np.ndarray:
    """The ``values`` (a row for each cell between ``ends``) before each point
    of their grid of steps of ``h``: on average over how long before the
    cell is (``Lag``), and at its middle where it is shorter than a step,
    followed there between the points. Each row is worked out by itself: so
    many at a time as keep to ``TOGETHER`` values."""
    count, points = values.shape
    rows = max(TOGETHER // points, 1)
    out = np.empty((count, points), order="F")
    for i in range(0, count, rows):
        some = slice(i, i + rows)
        out[some] = _before(values[some], ends[i : i + rows + 1], h)
    return out


def _before(values: np.ndarray, ends: np.ndarray, h: float) -> np.ndarray:
    """``before``, of all the rows at once."""
    from scipy.interpolate import CubicSpline

    out = Lag(ends[:-1], ends[1:], h).over(values)
    short = np.flatnonzero(np.diff(ends) < h)
    if not short.size:
        return out
    n = values.shape[1] - 1
    cubics = CubicSpline(np.arange(n + 1), values[short], axis=1).c
    ago = np.arange(n + 1) - 0.5 * (ends[short] + ends[short + 1])[:, None] / h
    step = np.clip(np.floor(ago), 0, n - 1).astype(int)
    of = cubics[:, step, np.arange(len(short))[:, None]]
    out[short] = np.where(ago >= 0.0, np.polyval(of, ago - step), 0.0)
    return out


class While:
    """What goes on while the ``starts`` of a kind last, at each point of a
    grid of steps of ``h``: a row of them for each cell, between ``ends``, of
    how long that is. ``over`` is how many of each have ended by then."""

    def __init__(self, starts: np.ndarray, ends: np.ndarray, h: float):
        self.over = before(starts, ends, h)
        # Those that last longer than each cell, or as long; and longer.
        longer = np.cumsum(starts[::-1], axis=0)[::-1]
        self._begun, longer = longer[0], np.roll(longer, -1, axis=0)
        longer[-1] = 0.0
        self._past = before(longer, ends, h)

    def adds(self, at: np.ndarray, left=0.0) -> np.ndarray:
        """What a value comes to over all of them that is ``at`` so much at
        each of the cells' ends, by the time since a start, and what is
        ``left`` of it once that is over: on average over each cell, or
        nothing. It changes, as each cell goes by, for those that go on."""
        return (
            at[0] * self._begun
            + np.diff(at) @ self._past
            + (left - at[:-1]) @ self.over
        )


def follow(
    first: np.ndarray,
    onto: np.ndarray,
    lag: Lag,
    done: Optional[Callable[[np.ndarray, int], bool]] = None,
) -> np.ndarray:
    """The expected starts of each kind (a row) by each point of a grid of
    steps ``lag.h`` from 0 (see the module's notes): until ``done(starts,
    i)``, if given, says at the point ``i`` that no more are to come."""
    ending = np.flatnonzero(lag.low < lag.h * (first.shape[1] - 1))
    if done is None and len(ending) < len(onto):
        # Those that last longer than the grid lead to nothing on it.
        within = Lag(lag.low[ending], lag.high[ending], lag.h)
        among = follow(first[ending], onto[np.ix_(ending, ending)], within)
        return first + onto[:, ending] @ within.over(among)
    solve = np.linalg.inv(np.eye(len(onto)) - onto * lag.now)
    first, onto = solve @ first, solve @ onto
    starts, integral = np.zeros(first.shape), np.zeros(first.shape)
    starts[:, 0] = first[:, 0]
    for i in range(1, first.shape[1]):
        # (Its own value, 0 as yet, is what ``solve`` stands for.)
        starts[:, i] = first[:, i] + onto @ lag.means(starts, integral, i)
        integral[:, i] = integral[:, i - 1] + 0.5 * lag.h * (
            starts[:, i - 1] + starts[:, i]
        )
        if done is not None and done(starts, i):
            starts[:, i:] = starts[:, i, None]
            break
    return starts


def cut_short(grids: List[Grid], first: List[np.ndarray], over) -> bool:
    """Leave out of the ``grids``, and of the ``first`` solution on them, what
    is past ``over(values)`` steps of the last (a grid with nothing before
    that goes too), and say whether there was any."""
    count, steps = len(grids), over(first[-1])
    while len(grids) > 1 and steps * grids[-1][0] <= math.prod(grids[-2]):
        del grids[-1], first[-1]
        steps = over(first[-1])
    if steps >= grids[-1][1]:
        return len(grids) < count
    grids[-1] = grids[-1][0], steps
    first[-1] = first[-1][:, : steps + 1]
    return True


def times_of(grids: Sequence[Grid]) -> List[np.ndarray]:
    """The times of each grid's points."""
    return [h * np.arange(n + 1) for h, n in grids]


def settled(
    solution: Callable[[int], List[np.ndarray]],
    first: List[np.ndarray],
    grids: Sequence[Grid],
    sizes: Callable[[np.ndarray], np.ndarray],
    what: str,
    rtol: Optional[float] = None,
    solutions: Optional[int] = None,
) -> Tuple[List[Grid], List[np.ndarray]]:
    """The limit of ``solution(k)``, the values on each of the ``grids`` with
    every step and cell halved ``k`` times (``first``, that for 0), relative
    to the ``sizes(times)`` of the values and to themselves (see the module's
    notes); and the grids it is on, those of the last solution but one. It
    warns if no two limits of ``what`` agree to ``rtol`` (``RTOL``) by so many
    ``solutions`` (``SOLUTIONS``)."""
    rtol = RTOL if rtol is None else rtol
    solutions = solutions or SOLUTIONS
    times = times_of(grids)
    read = [times[0] > 0.0] + [
        after > before[-1] for before, after in zip(times, times[1:])
    ]

    def joined(parts, every: int = 1) -> np.ndarray:
        """What is given on each grid, or at ``every`` so many points one of
        its, at the points it is read at."""
        return np.concatenate(
            [part[..., ::every][..., at] for part, at in zip(parts, read)],
            axis=-1,
        )

    size = sizes(joined(times))
    found, before = [first], None
    apart = math.inf
    for k in range(1, solutions):
        found.append(solution(k))
        limit = [
            np.maximum((4.0 * b[:, ::2] - a) / 3.0, 0.0)
            for a, b in zip(*found[-2:])
        ]
        last = joined(limit, 2 ** (k - 1))
        if before is not None:
            apart = float(np.max(np.abs(last - before) / (size + last)))
        if apart <= rtol:
            break
        before = last
    else:
        warnings.warn(
            f"The values over time of {what} did not settle to {rtol:g}: the "
            f"last two solutions agree to {apart:.1e} (relative). Check them "
            "with a simulation (availability()).",
            stacklevel=outside_level(),
        )
    return [halved(grid, k - 1) for grid in grids], limit


def halved(grid: Grid, k: int) -> Grid:
    """A grid with its steps halved ``k`` times."""
    step, steps = grid
    return step / 2**k, steps * 2**k


def kept(store, life, repair, key, work: Callable[[], Any]) -> Any:
    """What ``work()`` gives for a ``life``, a ``repair`` and a ``key``: once,
    in a ``store`` (a ``WeakKeyDictionary``) that keeps it while the models
    live, with what ``work`` warned of, which is said each time it is asked
    for. It must not refer to them."""
    found = None
    try:
        found = store[life][repair][key]
    except (KeyError, TypeError):  # not kept yet, or not kept at all
        pass
    if found is None:
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            value = work()
        found = value, [(one.message, one.category) for one in said]
        try:
            of_life = store.setdefault(life, weakref.WeakKeyDictionary())
            of_life.setdefault(repair, {})[key] = found
        except TypeError:  # a model that is not weakly referenced
            pass
    value, messages = found
    for message, category in messages:
        warnings.warn(message, category, stacklevel=outside_level())
    return value


class Read:
    """Values on ``grids``, the finest first, at any time: each grid is read
    from where the last one ends to its own end, between its points by cubics
    through the values' logarithms against the time's. Near 0 the values rise
    by as high a power of the time as the lives wear, a line there, which goes
    on before the first point (one that is not 0 at 0 is on a line in time
    there). Past the last grid's end, they are its last."""

    def __init__(self, grids: Sequence[Grid], values: Sequence[np.ndarray]):
        from scipy.interpolate import PchipInterpolator

        self.begins, self.last = values[0][:, 0], values[-1][:, -1]
        self.parts = [
            (
                times[1:],
                PchipInterpolator(
                    np.log(times[1:]),
                    np.log(np.maximum(each[:, 1:], NONE)),
                    axis=1,
                ),
            )
            for times, each in zip(times_of(grids), values)
        ]
        #: The first of the times after 0, the power of the time that each
        #: value rises as until then, and the time that the last grid ends.
        times, read = self.parts[0]
        self.first, self.end = times[0], self.parts[-1][0][-1]
        rises = np.maximum(read(np.log(self.first), 1), 0.0)
        self.power = np.where(self.begins > NONE, 1.0, rises)

    def at(self, x: np.ndarray) -> np.ndarray:
        """The values (a row each) at each time ``x``."""
        out = np.repeat(self.last[:, None], len(x), axis=1)
        after = 0.0
        for times, read in self.parts:
            here = (x > after) & (x <= times[-1])
            if here.any():
                on = np.maximum(x[here], self.first)
                out[:, here] = np.exp(read(np.log(on)))
            after = times[-1]
        soon = x < self.first
        if soon.any():
            begins = self.begins[:, None]
            rise = self.at(np.array([self.first])) - begins
            share = (x[soon] / self.first) ** self.power[:, None]
            out[:, soon] = begins + rise * share
        out[out <= 2.0 * NONE] = 0.0
        return out

    def integral(self) -> np.ndarray:
        """Each value's integral to the end of the last grid."""
        total, begins = np.zeros(len(self.last)), 0.0
        for times, _ in self.parts:
            end = times[-1]
            inside = times[(times > begins) & (times < end)]
            ends = np.concatenate([[begins], inside, [end]])
            middle, half = 0.5 * (ends[1:] + ends[:-1]), 0.5 * np.diff(ends)
            points = middle[:, None] + half[:, None] * _GL_X
            each = self.at(points.ravel()).reshape(-1, *points.shape)
            total += np.einsum("rpq,q,p->r", each, _GL_W, half)
            begins = end
        return total
