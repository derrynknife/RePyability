"""When a group of units fails, followed over time from its density, for
:mod:`._by_failures`."""

from typing import TYPE_CHECKING, List

import numpy as np
from numpy.polynomial import legendre

from ._by_failures_places import NONE, Points

if TYPE_CHECKING:
    from ._by_failures import ByFailuresSurvival

#: The chances of having failed, and of not, that the density is followed from
#: and to, and one so small that it may be off by as much.
_START, _STOP, _NOTHING = 1e-20, 1e-20, 1e-16
#: The points of a cell; by how many e-folds what is followed may change over
#: one at first; and how many times it may be halved.
_POINTS, _FOLDS, _HALVED = 8, 5.0, 5
#: Where a cell's points are, from -1 to 1 and these among them (Chebyshev's),
#: so that the polynomials of two that meet do too; and what the values there
#: make of a polynomial's coefficients, and of its Legendre terms.
_AT = -np.cos(np.pi * np.arange(_POINTS) / (_POINTS - 1.0))
_FIT = np.linalg.inv(np.vander(_AT, increasing=True)).T
_TERMS = np.linalg.inv(legendre.legvander(_AT, _POINTS - 1)).T
#: How close to nothing the last terms of a cell's polynomial are to come, and
#: how close the density's whole to 1.
_TURNS, _WHOLE = 5e-5, 1e-4
#: How far off the density may be, as a part of it, and the chances that it
#: adds up to.
_DENSITY, _CHANCE = 3e-3, 2e-3
#: How soon after a time that it bends at the density is followed, as a part of
#: that time: sooner, a float does not tell how long after it is.
_APART = 1e-9
#: Where it is first looked at in each stretch, however short, as parts of it.
_FIRST = np.array([1e-6, 1e-4, 1e-2, 0.1, 0.4, 0.7, 1.0 - 1e-6])
#: A cell with less than this in it need not be as close.
_LITTLE = 1e-12


class Curve:
    """A group's density over time, worked out where it is to be followed, as
    polynomials of its log, and added up from either end: of when it fails, or
    of when the last of its failures is, if it then lasts for ever.

    Attributes
    ----------
    whole : float
        What it adds up to.
    now, never : float
        The chances that it fails at 0, and that it never does (0 of the last
        that it survives).
    low, high : float
        The times that it is followed from and to.
    settled : bool
        Whether the density is close enough, everywhere, and adds up to 1.
    """

    def __init__(self, group: "ByFailuresSurvival", then: str = "fails"):
        self._then = then
        x, w = legendre.leggauss(_POINTS)
        self._x, self._w = (1.0 + x) / 2.0, w / 2.0
        cells = self._followed(group, self._first_cells(group))
        # When the stretch that each cell is in starts, and the logs of the
        # times since then that it goes from and to.
        self._begin, self._a, self._b = cells[:, :3].T
        self._fits, apart = cells[:, 3:-1] @ _FIT, cells[:, -1]
        self.low = self._begin[0] + np.exp(self._a[0])
        self.high = self._begin[-1] + np.exp(self._b[-1])
        # In each stretch, before the first of its cells it goes as a power of
        # the time since that starts.
        new = np.append(True, self._begin[1:] > self._begin[:-1])
        self._starts = self._begin + np.where(new, 0.0, np.exp(self._a))
        ends, since = (-1.0) ** np.arange(_POINTS), np.exp(self._a)
        rise = self._fits @ (np.arange(_POINTS) * -ends)
        rise = 2.0 * rise / (self._b - self._a)
        # (What is worked out is the density times the time, not the time
        # since: the one goes as this power less 1.)
        power = 1.0 + rise - since / (self._begin + since)
        self._power = np.maximum(power, 0.02)
        dense = np.exp(self._fits @ ends) / (self._begin + since)
        self._early = np.where(new, dense * since / self._power, 0.0)
        each = self._within(np.arange(len(cells)), self._b) + self._early
        self.whole = ever = float(each.sum())
        self.now = self.never = 0.0
        if then == "fails":
            self.now, self.never = group.dead_at_once, group.never_fails
            ever = 1.0 - self.now - self.never
        self._scale = ever / self.whole
        self._by = np.append(0.0, np.cumsum(each))
        self._later = np.append(np.cumsum(each[::-1])[::-1], 0.0)
        off = each * apart
        self.settled = bool(
            abs(self.whole - ever) <= _WHOLE
            and np.all(apart[each > _LITTLE] <= _DENSITY)
            and np.all(np.cumsum(off) <= _CHANCE * self._by[1:] + _NOTHING)
            and np.all(
                np.cumsum(off[::-1])[::-1]
                <= _CHANCE * self._later[:-1] + _NOTHING
            )
        )

    def _followed(self, group: "ByFailuresSurvival", cells) -> np.ndarray:
        """The cells, each halved until a polynomial follows the log of the
        density times the time: a row to each, of when its stretch starts,
        where it goes from and to, that log at its points and how far off that
        may be."""
        done: List[np.ndarray] = []
        for again in range(_HALVED + 1):
            begin, a, b = cells
            place = a[:, None] + (b - a)[:, None] * (1.0 + _AT) / 2.0
            at = begin[:, None] + np.exp(place)
            dense, off = group.settled(at, self._then)
            logs = np.log(np.maximum(dense * at, NONE))
            off = np.max(off / np.maximum(dense, NONE), axis=1)
            # How far the polynomial may be from it: its last terms. (Where
            # there is nothing, nothing.)
            bend = np.abs(logs @ _TERMS)[:, -2:].max(axis=1)
            bend[logs.max(axis=1) < np.log(NONE) / 2.0] = 0.0
            turns = bend > _TURNS
            off += np.where(turns, bend, 0.0)
            turns &= again < _HALVED
            rows = np.column_stack((begin, a, b, logs, off))
            done.append(rows[~turns])
            if not turns.any():
                break
            begin, a, b = cells[:, turns]
            middle = (a + b) / 2.0
            cells = np.concatenate(
                ([begin, a, middle], [begin, middle, b]), axis=1
            )
        out = np.concatenate(done)
        out = out[np.argsort(out[:, 0] + np.exp(out[:, 1]))]
        # Where two cells meet, what either came to is taken evenly.
        meet = np.flatnonzero(out[1:, 1] == out[:-1, 2])
        both = (out[meet, 2 + _POINTS] + out[meet + 1, 3]) / 2.0
        out[meet, 2 + _POINTS] = out[meet + 1, 3] = both
        return out

    def _first_cells(self, group: "ByFailuresSurvival") -> np.ndarray:
        """The cells to begin with: when the stretch that each is in starts,
        and the logs of the times since then of its ends (rows)."""
        starts, times = group.breaks(self._then), group.times
        t = np.unique(np.concatenate([times, *(x + times for x in starts)]))
        log = np.log(t[t > starts[0]])
        some = np.linspace(0.0, len(log) - 1.0, 400)
        t = np.exp(np.interp(some, np.arange(len(log)), log))
        after = starts[starts > 0.0] * (1.0 + _APART)
        within = starts[:-1, None] + np.diff(starts)[:, None] * _FIRST
        t = np.unique(np.concatenate((t, after, within.ravel())))
        # Roughly how much of it is before and after each.
        paced = group.dense(t, Points(0, True), self._then) * t
        parts = (paced[1:] + paced[:-1]) / 2.0 * np.diff(np.log(t))
        by = np.append(0.0, np.cumsum(parts)) + paced[0]
        later = np.append(np.cumsum(parts[::-1])[::-1], 0.0)
        whole = by[-1]
        some = (by > _START * whole) & (later > _STOP * whole)
        first, last = np.flatnonzero(some)[[0, -1]]
        kept = slice(max(first - 1, 0), last + 2)
        t = t[kept]
        logs = [np.log(x[kept] + NONE) for x in (by, later, paced)]
        logs = [np.maximum(x, x.max() - 40.0) for x in logs]
        out = []
        edges = [*starts[starts < t[-1]], np.inf]
        for start, stop in zip(edges[:-1], edges[1:]):
            # (Just before the next, what starts then has not.)
            stop = stop * (1.0 - _APART)
            mine = np.flatnonzero((t >= start * (1.0 + _APART)) & (t < stop))
            if len(mine) < 2:
                continue
            since = np.log(t[mine] - start)
            step = np.max([np.abs(np.diff(x[mine])) for x in logs], axis=0)
            step = np.maximum(step, np.diff(since) / 2.0) / _FOLDS
            along = np.append(0.0, np.cumsum(step))
            count = max(1, int(np.ceil(along[-1])))
            ends = np.interp(
                np.linspace(0.0, along[-1], count + 1), along, since
            )
            if stop <= t[-1]:
                ends[-1] = np.log(stop - start)
            out.append(np.stack((np.full(count, start), ends[:-1], ends[1:])))
        return np.concatenate(out, axis=1)

    def _paced(self, cell, place) -> np.ndarray:
        """The density times the time, at a ``place`` (a log) in each cell."""
        a, b = self._a[cell], self._b[cell]
        at, log = (2.0 * place - a - b) / (b - a), np.zeros(place.shape)
        for fit in self._fits[cell].T[::-1]:
            log = log * at + fit
        return np.exp(log)

    def _within(self, cell, to, start=None) -> np.ndarray:
        """The chance that it fails in a cell before a place in it (or after
        ``start`` too)."""
        start = self._a[cell] if start is None else start
        out = np.zeros(np.shape(to))
        for x, w in zip(self._x, self._w):
            place = start + (to - start) * x
            since = np.exp(place)
            part = since / (since + self._begin[cell])
            out = out + w * self._paced(cell, place) * part
        return out * (to - start)

    def chances(self, t) -> np.ndarray:
        """For :class:`~._tabulated.Tabulated`: the chances of its failing at
        0, after that by each time ``t`` and later, and its pace."""
        t = np.asarray(t, dtype=float)
        cell = np.searchsorted(self._starts, t, side="right") - 1
        none, late = cell < 0, t >= self.high
        cell = np.maximum(cell, 0)
        since = np.maximum(t - self._begin[cell], NONE)
        place = np.clip(np.log(since), self._a[cell], self._b[cell])
        # (Before the first cell of a stretch, how much of what is before that
        # cell has come.)
        early, power = self._early[cell], self._power[cell]
        begun = np.exp(np.minimum(np.log(since) - self._a[cell], 0.0) * power)
        by = self._by[cell] + early * begun + self._within(cell, place)
        later = self._within(cell, self._b[cell], place)
        later += early * (1.0 - begun) + self._later[cell + 1]
        pace = np.where(
            begun < 1.0,
            early * begun * power * t / since,
            self._paced(cell, place),
        )
        by, pace = (np.where(none, 0.0, row) for row in (by, pace))
        later, pace = (np.where(late, 0.0, row) for row in (later, pace))
        rows = np.stack((by, later, pace)) * self._scale
        return np.vstack((np.full(len(t), self.now), rows))
