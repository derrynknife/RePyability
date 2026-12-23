"""One time and then another, both varying (a test's and then that of the
repair it calls for): the distribution of their total.

``D`` then ``R`` is not over by ``x`` with probability ``P(D > x) +
integral_0^{F_D(x)} P(R > x - Q_D(p)) dp``, ``Q_D`` the first one's quantile
function, and over with ``integral_0^{F_D(x)} P(R <= x - Q_D(p)) dp``. Each
is worked out by Gauss-Legendre quadrature in the log-odds of ``p``, on
pieces that end wherever the log-odds of either time have changed by so
much, and at each decade of either: so a time far shorter than the other,
the far tail of either and a chance that rises as a small power of the time
are followed as closely as the rest.

They are worked out at the points of a table, and read between them from a
spline through the total's log-odds, whose spacing is halved until the
spline gives what is worked out half way between its points. The log-odds
keep the digits of a small chance on either side.
"""

import weakref
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import expit

from ._block_replacement import _values

#: The log-odds of either time that end a piece, from a chance of 5e-17 (what
#: is before it is left out) to one less 1e-13, and its shares of the total;
#: and the log-odds at which both are taken for the table's first points.
_PIECES = 2.5 * np.arange(-15, 13)
_DECADES = 10.0 ** -np.arange(1.0, 10.0)
_POINTS = 0.5 * np.arange(-75, 61)
_GAUSS = np.polynomial.legendre.leggauss(8)
#: How close the table comes to what is worked out between its points,
#: relative to the chance (its log-odds'), but for a chance's rounding; and
#: the most points it takes for it.
_CLOSE = 1e-5
_ROUNDING = 1e-13
_MOST_POINTS = 10_000


class TwoTimes:
    """``first`` and then ``second`` (surpyval models), with a model's
    functions: the chances that they are over by a time since the first
    started (``ff``), and not (``sf``), and their density (``df``)."""

    def __init__(self, first, second):
        p = expit(_POINTS)
        x = np.unique(_values(first.qf, p) + _values(second.qf, p))
        ends = _values(second.qf, expit(_PIECES))
        odds = _total_odds(first, second, ends, x)
        x, odds = x[np.isfinite(odds)], odds[np.isfinite(odds)]
        a, b = x[:-1], x[1:]
        while a.size and len(x) < _MOST_POINTS:
            middle = 0.5 * (a + b)
            found = _total_odds(first, second, ends, middle)
            kept = np.isfinite(found) & (middle > a) & (middle < b)
            a, middle, b, found = a[kept], middle[kept], b[kept], found[kept]
            apart = np.abs(CubicSpline(x, odds)(middle) - found)
            again = apart > _CLOSE + _ROUNDING * np.exp(np.abs(found))
            at = np.searchsorted(x, middle)
            x, odds = np.insert(x, at, middle), np.insert(odds, at, found)
            a, b = (
                np.concatenate([a[again], middle[again]]),
                np.concatenate([middle[again], b[again]]),
            )
        self._odds = CubicSpline(x, odds)
        self._first, self._last = float(x[0]), float(x[-1])

    def ff(self, x) -> np.ndarray:
        return self._read(x, 1.0)

    def sf(self, x) -> np.ndarray:
        return self._read(x, -1.0)

    def df(self, x) -> np.ndarray:
        """The slope of the log-odds, times the chance on each side."""
        x = np.asarray(x, dtype=float)
        inside = (x >= self._first) & (x <= self._last)
        slope = self._odds(np.where(inside, x, self._first), 1)
        return np.where(inside, self.ff(x) * self.sf(x) * slope, 0.0)

    def _read(self, x, side: float) -> np.ndarray:
        """The chance of the ``side`` of ``x``: 1 for over by it."""
        x = np.asarray(x, dtype=float)
        odds = self._odds(np.clip(x, self._first, self._last))
        odds = np.where(x < self._first, -np.inf, odds)
        return expit(side * np.where(x > self._last, np.inf, odds))


def _odds(model, x) -> np.ndarray:
    """The log-odds of the time ``model`` being over by each ``x``."""
    at = np.maximum(x, 0.0)
    with np.errstate(divide="ignore"):
        odds = np.log(_values(model.ff, at)) - np.log(_values(model.sf, at))
    return np.where(x >= 0.0, odds, -np.inf)


def _total_odds(first, second, ends, x) -> np.ndarray:
    """The log-odds of ``first`` and then ``second`` being over by each
    ``x``, by quadrature (``ends`` where ``second``'s are ``_PIECES``)."""
    # The pieces of each x, up to the first one's log-odds there.
    top = np.clip(_odds(first, x), _PIECES[0], 40.0)[:, None]
    total = x[:, None]
    times = [total * _DECADES, total - total * _DECADES, total - ends]
    edges = np.concatenate(
        [
            np.broadcast_to(_PIECES, (len(x), len(_PIECES))),
            _odds(first, np.concatenate(times, axis=1)),
            top,
        ],
        axis=1,
    )
    edges = np.sort(np.clip(edges, _PIECES[0], top), axis=1)
    half = 0.5 * np.diff(edges, axis=1)
    row, piece = np.nonzero(half)
    half = half[row, piece][:, None]
    points, weights = _GAUSS
    odds = edges[row, piece][:, None] + half * (1.0 + points)
    chance = half * weights * expit(odds) * expit(-odds)
    left = np.maximum(x[row][:, None] - _values(first.qf, expit(odds)), 0.0)

    def over(function) -> np.ndarray:
        inner = (chance * _values(function, left)).sum(axis=1)
        return np.bincount(row, inner, len(x))

    by, past = over(second.ff), _values(first.sf, x) + over(second.sf)
    with np.errstate(divide="ignore"):
        return np.log(by) - np.log(past)


#: Each pair's total, kept while both models live: a search over test
#: intervals asks for it at each.
_KEPT: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()


def two_times(first, second) -> TwoTimes:
    """``first`` and then ``second``, both surpyval models."""
    totals = _KEPT.setdefault(first, weakref.WeakKeyDictionary())
    if second not in totals:
        totals[second] = TwoTimes(first, second)
    return totals[second]
