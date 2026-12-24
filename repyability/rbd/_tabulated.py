"""When something happens, as a table, and one time after another.

A life made of other lives (a unit's and then its spare's, a part's stages)
has no closed form. It is worked out one life at a time: the chance that a
second time, which runs from the first, is over by ``t`` is the integral,
over the times at which the first may end, of the chance that the second
has ended in what is left (:func:`over`). What comes out is kept as a table
(:class:`Tabulated`), from which the next life is worked out in turn.

Both chances are wanted, that it has happened by ``t`` and that it has
not, each to its own digits: neither is ever one less the other, and
every sum is of positive terms. So:

- a table keeps the log of the odds that it has happened, which holds the
  digits of a small chance on either side;
- what happens at 0 (units dead on arrival) is kept, and worked out, apart
  from what happens after it, so that a small chance of its happening just
  after 0 keeps its digits too;
- how fast it happens (its density) is a sum of its own as well, kept beside
  the chances: between two ways of happening, one long over and the other
  yet to come, the chance all but stands still, and its slope is only what
  its last digits do;
- it keeps them against the log of the time since the last *break* (0, an
  offset, a fixed life, a sum of them), less that of the share of the time
  left to the next, in which a chance that rises as any power of the time,
  or falls to nothing at the end of its range, is as smooth as any other;
- a jump (units dead on arrival, a fixed life) comes at a break, and is
  taken as the jump it is, never spread over a cell.

Between its breaks a table is made of cells, each a polynomial, and a cell
is halved until its polynomial gives what is worked out at the points of
its halves (to ``_CLOSE``, and the halves are kept, which are closer
still). The integrals run over pieces that end wherever a cell of either
table does, each by the Gauss-Kronrod (7, 15) rule, halved until the two
rules agree. Nothing else is chosen: no step, grid or end of a range. A
table that would take more than ``_MOST`` cells says so (``settled``), as
does one whose two chances, each a sum of its own, do not add up (part of a
range was left out), or one worked out from such a table.
"""

import copy
import weakref
from typing import Any, Callable, Tuple

import numpy as np
from scipy.special import expit

from ._block_replacement import _values
from ._mean_lifetime import _G7_W, _GK_W, _GK_X, model_breaks
from ._measures import density as model_density
from ._measures import differenced
from ._model_utils import (
    distribution_name,
    failure_time_scale,
    has_none_of,
    never_fails,
)

#: The degree of a cell's polynomial, and the points it goes through, of
#: [-1, 1] (Chebyshev's, both ends among them).
_DEGREE = 8
_POINTS = -np.cos(np.pi * np.arange(_DEGREE + 1) / _DEGREE)
#: A cell's coefficients from its values at its points, and its values at
#: the points of its two halves from its coefficients.
_FIT = np.linalg.inv(np.vander(_POINTS, increasing=True)).T
_HALVES = np.vander(
    np.concatenate((_POINTS - 1.0, _POINTS + 1.0)) / 2.0,
    _DEGREE + 1,
    increasing=True,
).T
#: How close a cell's polynomial comes to what is worked out within it, in
#: log-odds (so relative to a small chance).
_CLOSE = 1e-5
#: How close the two quadrature rules come on each piece, relative to the
#: whole, and how close the two chances must come to adding up.
_AGREE, _ADDS_UP = 1e-6, 1e-4
#: A chance too small to follow: a table ends there, and what comes of its
#: end is off by a few of them.
LEAST = 1e-30
_LEFT_OUT = 1e-29
#: A chance beside which what a table leaves out is next to nothing.
TOLD = LEAST / _CLOSE
#: What stands for a chance of nothing, whose log is wanted.
_NOTHING = 1e-40
#: How much the log-odds must rise to an e-fold of the time since a break for
#: their slope to be told (they are known to ``_CLOSE``), and how many times
#: over what a table tells from nothing the chance must be.
_RISING, _SURE = 1e3 * _CLOSE, 1e5
#: A time nearer than this to a break, relative, is the break's own.
INSTANT = 1e-12
#: The cells each stretch between breaks starts from, and the most that a
#: table may take by halving them.
_CELLS = 8
_MOST = 1000
#: How far the pieces of an integral run towards an end of its range, in
#: the log of what is left of it (a number's last digit of the range).
_FAR = 37.0
#: The most integrals worked out together, for memory's sake.
_MANY = 1024
#: A float's last digit, and the last few of a time that is worked out.
_EPS = np.finfo(float).eps
_DIGITS = 16.0 * _EPS


def _since(place, bend):
    """The time since a break at a ``place`` of the stretch after it:
    ``place`` is the log of that time, less that of the share of the
    stretch left (``bend`` is one over its length, 0 for the last)."""
    return 1.0 / (np.exp(-place) + bend)


def _place(since, bend):
    """The place in its stretch of a time ``since`` its break."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(since) - np.log(np.maximum(1.0 - bend * since, 0.0))


def _chances(odds) -> np.ndarray:
    """The two chances of log-odds: that it has happened, and not."""
    return expit(np.stack((odds, -odds)))


def between(low, high):
    """The chance between two log-odds, to its own digits."""
    with np.errstate(invalid="ignore"):
        gap = np.where(low < high, low - high, 0.0)
    return expit(high) * expit(-low) * -np.expm1(gap)


class Tabulated:
    """When something happens, if it ever does (see the module's text).

    Parameters
    ----------
    chances : callable
        For an array of times, the chances that it happens at 0, that it
        happens after that by each (at the instant of a jump, just after
        it), and that it happens later, which add up to ``ever``; and its
        pace, how fast the second of them rises to an e-fold of the time, but
        for its jumps: the density times the time. (A row each; without the
        last, the density is the slope of the others.)
    breaks : array_like
        The times at which its distribution may jump or bend: the first is
        the earliest at which it may happen.
    low, high : float
        Times it is all but sure to happen between.
    ever : float, optional
        The chance that it ever does, by default 1.
    least : tuple of float, optional
        How far off the last two of ``chances`` may be, absolutely, by
        default 0: a smaller one is taken as this.
    settled : bool, optional
        Whether what ``chances`` rests on has settled, by default True. If
        not, the table takes a tenth of the cells: it cannot come to agree.

    Attributes
    ----------
    breaks, times : numpy.ndarray
        The breaks, and the ends of the cells (the breaks among them).
    where : numpy.ndarray
        The instants at which it may happen (``jumps``, the chances).
    now : float
        The chance of its happening at 0.
    given : bool
        Whether the pace was.
    settled : bool
        Whether every cell came to agree with what is worked out, and the
        two chances add up.
    """

    def __init__(
        self,
        chances: Callable,
        breaks,
        low: float,
        high: float,
        ever: float = 1.0,
        least: Tuple[float, float] = (0.0, 0.0),
        settled: bool = True,
    ):
        self.ever, self.least, self.settled = ever, least, settled
        now, _, later = chances(np.zeros(1))[:3, 0]
        self._at_once = now / max(now + later, _NOTHING)
        self.now = ever * self._at_once
        told = LEAST + 2.0 * np.array(least)

        def worked_out(cells):
            """The logs at each cell's points, of the odds and of the pace if
            it is given, how far off what they stand for may be read, and
            whether the cell is not to be halved: its time is over (or has
            not come), or it is a jump's at no known break."""
            a, b, left, bend, _ = (row[:, None] for row in cells)
            since = _since((a + b + (b - a) * _POINTS) / 2.0, bend)
            t = left + since
            parts = np.reshape(chances(t.ravel()), (-1, *t.shape))
            left_out = np.abs(parts[:3].sum(axis=0) - ever)
            if np.any(left_out > _ADDS_UP * ever + told.sum()):
                self.settled = False
            by, later = (
                np.maximum(chance, small + _NOTHING)
                for chance, small in zip(parts[1:3], least)
            )
            # The pace is kept to an e-fold of the place, not of the time.
            per = since * (1.0 - bend * since) / t
            pace = np.log(per * parts[3:] + _NOTHING)
            logs = np.stack((np.log(by) - np.log(later), *pace))
            # Where nothing is left that can be told a cell is flat.
            over = np.max(later, axis=1, keepdims=True) <= told[1]
            logs = np.where(over, logs[:, :, :1], logs)
            # A time is known to its last digit. (The odds are two chances.)
            steepest = np.abs(np.diff(logs)).max(axis=2, keepdims=True)
            digit = 4.0 * _DEGREE * steepest / np.maximum(b - a, _EPS)
            digit = digit[[0, *range(len(logs))]] * _EPS / per
            allowed = (_CLOSE + digit) * _kept(logs) + _LEFT_OUT
            # (The odds are of what ever happens after 0, however little.)
            allowed[:2] += 4.0 * np.reshape(least, (2, 1, 1)) / (by + later)
            idle = over[:, 0] | (by[:, -1] <= told[0])
            idle |= t[:, -1] - t[:, 0] <= INSTANT * t[:, -1]
            return logs, allowed, idle

        cells = _first_cells(np.asarray(breaks, dtype=float), low, high)
        logs = worked_out(cells)[0]
        done, kept = [], 0
        while cells.size:
            seen = (logs @ _FIT @ _HALVES).reshape(len(logs), -1, _DEGREE + 1)
            cells = _halved(cells)
            logs, allowed, idle = worked_out(cells)
            far = np.any(np.abs(_kept(seen) - _kept(logs)) > allowed, axis=0)
            again = far.any(axis=1).reshape(-1, 2).any(axis=1).repeat(2)
            again &= ~idle
            most = _MOST if settled else _MOST // 10
            if again.any() and kept + again.sum() * 2 + len(again) > most:
                # A straight line loses nothing, where a polynomial would.
                line = np.stack((1.0 - _POINTS, 1.0 + _POINTS)) / 2.0
                logs[:, again] = logs[:, again][..., [0, -1]] @ line
                self.settled, again = False, np.zeros_like(again)
            kept += int(np.sum(~again))
            done.append((cells[:, ~again], logs[:, ~again], idle[~again]))
            cells, logs = cells[:, again], logs[:, again]
        cells, logs, idle = (
            np.concatenate(x, axis=axis)
            for x, axis in zip(zip(*done), (1, 1, 0))
        )
        self._keep(cells, logs, idle, np.log(_SURE * told[0]))

    def _keep(self, cells, logs, idle, sure) -> None:
        """The cells in order, without those before it may happen, and with
        only the one of those after it is sure to have that a break
        opens. The odds are known from ``sure`` on."""
        a, b, left, bend, opens = cells
        opens, odds = opens > 0.0, logs[0]
        start, stop = left + _since(a, bend), left + _since(b, bend)
        # A cell narrower than an instant holds a jump at no known break.
        wide = stop - start > INSTANT * stop
        kept = wide & (~idle | (opens & (odds[:, -1] > 0.0)))
        # What happens at 0 has a cell from there, whatever comes after, and
        # what never happens has one with no chance in it.
        kept[np.argmin(start)] |= self._at_once > 0.0 or not kept.any()
        order = np.flatnonzero(kept)
        order = order[np.argsort(start[order])]
        cells = np.stack([a, b, left, bend])[:, order]
        # The odds, and the pace if it is given: like them, of what happens
        # after 0, if it ever does.
        self.given, logs = len(logs) > 1, logs[:, order]
        after_0 = max(self.ever * (1.0 - self._at_once), _NOTHING)
        logs[1:] -= np.log(after_0)
        self._fits = logs @ _FIT
        odds, left = odds[order], left[order]
        start, stop = start[order], stop[order]
        # Each cell starts where the one before it stops, but the first after
        # a break at the break: nothing happens before then. (Nor, at the
        # first break of all, before its own start, but for a jump there: at
        # 0 that is what happens at once.)
        opens = np.append(True, np.diff(left) > 0.0)
        self._starts = np.concatenate((start[:1], stop[:-1]))
        self._starts[opens] = left[opens] * (1.0 - INSTANT)
        if self._at_once == 0.0 and (left[0] == 0.0 or odds[0, 0] <= sure):
            self._starts[0] = start[0]
        self.breaks = left[opens]
        self.times = np.unique(np.concatenate((start, stop)))
        self._cells = np.concatenate((cells, [start, stop]))
        before = np.concatenate(([-np.inf], odds[:-1, -1]))
        jumps = between(before, odds[:, 0])
        some = opens | (self.ever * (1.0 - self._at_once) * jumps > 1e-14)
        self._jumps = jumps[some]
        self.where = np.where(opens, left, self._starts)[some]
        self._read_from = self._starts[some]
        # The first time in each stretch at which the density is known (from
        # the odds, once they rise enough), and the power of the time that it
        # goes as until then.
        a, b, left, bend = cells[:, :, None]
        since = _since(a + (b - a) * np.linspace(0.0, 1.0, 65), bend)
        t = left + since
        logs, rise, _ = self._logs(-1, t, np.arange(len(a)), True)
        if self.given:
            known = logs > np.log(_SURE * _LEFT_OUT / after_0)
        else:
            known = (logs > sure) & (rise > _RISING)
        first = np.where(known, t, np.inf)
        breaks, stretch = np.unique(left, return_inverse=True)
        soon = np.full(len(breaks), np.inf)
        np.minimum.at(soon, stretch.ravel(), first.min(axis=1))
        soon = np.where(np.isfinite(soon), soon, breaks)
        self._soon = soon[stretch.ravel()]
        at = np.reshape(soon[0], (1, 1))
        power = self._logs(-1, at, self.cell(at[0]), True)[1][0, 0] - 1.0
        self._power = power if abs(power) > 1e-4 else 0.0

    @property
    def jumps(self) -> np.ndarray:
        """The chances of its happening at each of the instants ``where``."""
        out = self.ever * (1.0 - self._at_once) * self._jumps
        out[0] += self.now
        return out

    def after_0(self) -> "Tabulated":
        """The same, given that it does not happen at 0 (unless it always
        does)."""
        if self.now in (0.0, 1.0):
            return self
        out, share = copy.copy(self), 1.0 - self.now
        out.now = out._at_once = 0.0
        out.ever = 1.0 - (1.0 - self.ever) / share
        out.least = (self.least[0] / share, self.least[1] / share)
        return out

    def cell(self, t) -> np.ndarray:
        """The cell that each of the times ``t`` is in."""
        at = np.searchsorted(self._starts, t, side="right") - 1
        return np.maximum(at, 0)

    def _logs(self, row: int, t, cell, slope: bool = False) -> tuple:
        """What a ``row`` of the cells' polynomials (0 the log-odds, -1 the
        log of the pace, if it is given) comes to at ``t`` (rows by columns,
        a row's all in its ``cell``); if asked for, how fast it rises with
        the place; and how fast the time does (without end where nothing
        happens, beyond the cell)."""
        a, b, left, bend, start, stop = self._cells[:, cell][:, :, None]
        since = np.clip(t - left, _since(a, bend), _since(b, bend))
        at = (2.0 * _place(since, bend) - a - b) / (b - a)
        at = np.clip(at, -1.0, 1.0)
        value, rise = np.zeros_like(at), np.zeros_like(at)
        for coefficients in self._fits[row][cell].T[::-1]:
            if slope:
                rise = rise * at + value
            value = value * at + coefficients[:, None]
        within = (t >= start * (1.0 - _DIGITS)) & (t <= stop * (1.0 + _DIGITS))
        per = np.where(within, since * (1.0 - bend * since), np.inf)
        return value, rise * 2.0 / (b - a), per

    def read(self, t, cell) -> np.ndarray:
        """The log-odds at ``t`` (rows by columns, a row's all in its
        ``cell``)."""
        return self._logs(0, t, cell)[0]

    def dense(self, t, cell) -> np.ndarray:
        """The density at ``t``, as :meth:`read` takes them, of what happens
        after 0, if it ever does."""
        logs, rise, per = self._logs(-1, t, cell, not self.given)
        if self.given:
            return np.exp(logs) / per
        return expit(logs) * expit(-logs) * np.maximum(rise, 0.0) / per

    def chances(self, odds) -> np.ndarray:
        """The chances that log-odds as they are kept stand for, if it ever
        happens: that it has since 0, and that it has not (a row each)."""
        return (1.0 - self._at_once) * _chances(odds)

    def at(self, t) -> np.ndarray:
        """The chances that it happens after 0 by ``t``, and that it happens
        later, if it ever does."""
        t = np.asarray(t, dtype=float)
        within = np.minimum(t, self.times[-1]).reshape(-1, 1)
        odds = self.read(within, self.cell(within[:, 0])).reshape(t.shape)
        out = self.chances(np.where(t > self.times[-1], np.inf, odds))
        none = np.reshape([0.0, 1.0], (2,) + (1,) * t.ndim)
        return np.where(t < self._starts[0], none, out)

    def parts(self, t) -> np.ndarray:
        """The chances that it happens at 0, that it does after that by
        ``t``, and that it happens later, and its pace (a row each)."""
        now = np.where(np.asarray(t) >= 0.0, self.now, 0.0)
        since, later = self.ever * self.at(t)
        return np.stack((now, since, later, paced(t, self.density(t))))

    def by(self, t) -> np.ndarray:
        """The chance that it has happened by ``t``."""
        now = np.where(np.asarray(t) >= 0.0, self.now, 0.0)
        return now + self.ever * self.at(t)[0]

    def later(self, t) -> np.ndarray:
        """The chance that it happens, later than ``t``."""
        return self.ever * self.at(t)[1]

    def told(self, t) -> np.ndarray:
        """Whether the density is known at each of the times ``t``: always,
        if the pace was given, and where the odds rise enough if not (or
        nothing happens any more)."""
        t = np.asarray(t, dtype=float)
        if self.given:
            return np.ones(t.shape, dtype=bool)
        within = np.minimum(t, self.times[-1]).reshape(-1, 1)
        cell = self.cell(within[:, 0])
        still = self._logs(-1, within, cell, True)[1] < _RISING
        still &= (within > self._soon[cell, None]) & (within < self.times[-1])
        return ~still.reshape(t.shape)

    def density(self, t) -> np.ndarray:
        """How fast the chance that it has happened by ``t`` rises, but for
        its jumps: at a break, just after it."""
        t = np.asarray(t, dtype=float)
        at, cell = t.ravel(), self.cell(t.ravel())
        left, soon = self._cells[2, cell], self._soon[cell]
        within = np.clip(at, soon, self.times[-1])
        cell = self.cell(within)
        # In the instant before a break it is as the cell that ends there.
        stop = self._cells[5, cell]
        near = within <= stop * (1.0 + 4.0 * INSTANT)
        within = np.where(near, np.minimum(within, stop), within)
        density = self.dense(within[:, None], cell)[:, 0]
        density *= self.ever * (1.0 - self._at_once)
        # Before it is known it goes as a power of the time at first, and
        # after any other break evenly.
        begins = self._cells[2, 0]
        early = (at < soon) & (at >= left) & (left == begins)
        with np.errstate(divide="ignore"):
            share = (at - left)[early] / (soon - left)[early]
            density[early] *= share**self._power
        idle = (at < begins) | (at >= self.times[-1])
        return np.where(idle, 0.0, density).reshape(t.shape)


def paced(t, density) -> np.ndarray:
    """The pace of a ``density``: that times the time, and nothing at 0 and
    in the end, however dense it is there."""
    with np.errstate(invalid="ignore"):
        pace = t * density
    return np.where(np.isnan(pace), 0.0, pace)


def _kept(logs) -> np.ndarray:
    """What cells' logs stand for: the two chances, and the pace."""
    return np.concatenate((_chances(logs[0]), np.exp(logs[1:])))


def _first_cells(breaks, low, high) -> np.ndarray:
    """The cells a table starts from: ``_CELLS`` in each stretch between
    ``breaks``, within ``low`` and ``high``, as five rows: the places of
    each one's ends, its break, one over its stretch's length, and whether
    it is the first after its break."""
    breaks = np.unique(breaks)
    apart = np.diff(breaks) > 8.0 * INSTANT * breaks[1:]
    breaks = breaks[np.concatenate(([True], apart))]
    ends = np.append(breaks[1:], np.inf)
    first = np.maximum(breaks * (1.0 + INSTANT), low)
    last = np.minimum(ends * (1.0 - 2.0 * INSTANT), high)
    some = first < last
    left, bend = breaks[some], 1.0 / (ends - breaks)[some]
    a, b = (_place(t[some] - left, bend) for t in (first, last))
    share = np.arange(_CELLS + 1.0)[:, None] / _CELLS
    places = a + (b - a) * share
    rows = (places[:-1], places[1:], left, bend, share[:-1] == 0.0)
    return np.stack([x.ravel() for x in np.broadcast_arrays(*rows)])


def _halved(cells) -> np.ndarray:
    """Each of the ``cells`` as its two halves, side by side."""
    a, b, left, bend, opens = cells
    middle = (a + b) / 2.0
    lower = np.stack([a, middle, left, bend, opens])
    upper = np.stack([middle, b, left, bend, np.zeros_like(opens)])
    return np.stack([lower, upper], axis=-1).reshape(5, -1)


def never_ends(model) -> float:
    """The chance that a model's life (or that of a table) never ends: what
    its survival function falls to."""
    if isinstance(model, Tabulated):
        return 1.0 - model.ever
    never = never_fails(model)
    if never == 0.0:
        with np.errstate(all="ignore"):
            left = np.ravel(model.sf(np.array([np.inf])))[0]
        never = float(left) if left > LEAST else 0.0
    return never


#: Each model's life as a table, kept while the model lives: units alike,
#: and the arrangements made of them, share it.
_LIVES: "weakref.WeakKeyDictionary[Any, Tabulated]"
_LIVES = weakref.WeakKeyDictionary()


def tabulated_life(model) -> Tabulated:
    """A model's life as a table, or the table that it is given as."""
    if isinstance(model, Tabulated):
        return model
    try:
        return _LIVES[model]
    except (KeyError, TypeError):  # not kept yet, or it cannot be
        life = _life(model)
    try:
        _LIVES[model] = life
    except TypeError:  # not weakly referenced
        pass
    return life


def dead_apart(model) -> Tuple[Any, float]:
    """A model of a model's units that are not dead on arrival, and the
    share that is: the model itself, and 0, where it has none, or the two
    cannot be told apart (a Bayesian fit has a share for each draw)."""
    if (
        distribution_name(model) is None
        or has_none_of(model, ("f0",))
        or not has_none_of(model, ("hr",))
    ):
        return model, 0.0
    dead, ever, given = float(model.f0), float(model.lfp_p), {}
    if ever < 1.0:
        given["lfp_p"] = (ever - dead) / (1.0 - dead)
    return model.with_params(model.params, f0=0.0, **given), dead


def _life(model) -> Tabulated:
    """See ``tabulated_life``."""
    model, dead = dead_apart(model)
    never = never_ends(model)
    ff = getattr(model, "ff", None)
    at_once = getattr(model, "_chances", None)

    def chances(t):
        if at_once is not None:  # both from one working out
            return at_once(t)
        works = _values(model.sf, t)
        return _values(ff, t) if callable(ff) else 1.0 - works, works

    now = float(chances(np.zeros(1))[0][0])
    given = not differenced({"life": model})

    def parts(t):
        fails, works = chances(t)
        rows = [np.full_like(fails, now), fails - now, works - never]
        if given:
            rows.append(paced(t, model_density(model, t)))
        out = np.stack(rows) * (1.0 - dead)
        out[0] += dead
        return out

    # What has happened since 0 is known to the last digit of the chance at
    # 0, times the hazard that this is the exponential of (a Normal life's,
    # of ending before 0).
    off = _EPS * now * (1.0 - np.log(max(now, _NOTHING)))
    scale = failure_time_scale(model)
    scale = scale if 0.0 < scale < np.inf else 1.0
    return Tabulated(
        parts,
        np.append(0.0, model_breaks(model)),
        scale * np.exp(-600.0),
        scale * np.exp(600.0),
        1.0 - (1.0 - dead) * never,
        (off if callable(ff) else off + _EPS, _EPS if never > 0.0 else 0.0),
    )


def over(
    first: Tabulated,
    second: Tabulated,
    low,
    high,
    at,
    rate: float,
    before: bool = False,
    pace: bool = False,
) -> np.ndarray:
    """The integrals over the times ``u`` in ``(low, high]`` at which
    ``first`` happens of the chances that ``second`` has happened by the
    time ``at + rate * u``, but not at 0, and that it happens later: a row
    each, and a column for each of ``low``, ``high`` and ``at``. What happens
    at given instants is a sum, and what happens between them is worked out
    to within ``_AGREE`` of itself, however small it is beside that sum.

    Parameters
    ----------
    low, high, at : array_like
        One value a column, or one for all.
    rate : float
        The same for all.
    before : bool, optional
        Whether ``second`` counts as later where it happens at that very
        time, by default False.
    pace : bool, optional
        Whether to add a row, of how fast the first rises to an e-fold of
        ``at``, but for its jumps, by default False.
    """
    low, high, at = np.broadcast_arrays(low, high, at)
    if len(at) > _MANY:
        some = [slice(i, i + _MANY) for i in range(0, len(at), _MANY)]
        parts = [
            over(first, second, low[i], high[i], at[i], rate, before, pace)
            for i in some
        ]
        return np.concatenate(parts, axis=1)
    if rate == 0.0:
        by, later = first.by(high), first.later(low)
        chance = np.where(
            by < 0.5, by - first.by(low), later - first.later(high)
        )
        return chance * second.parts(at)[1 : 4 if pace else 3]
    # What happens at an instant (from when a time is read as it).
    since = first._read_from
    then = (since > low[:, None]) & (since <= high[:, None])
    time = at[:, None] + rate * first.where
    if before:
        time = np.where(time > 0.0, time * (1.0 - 4.0 * INSTANT), -1.0)
    chance = np.where(then, second.ever * second.at(time), 0.0)
    out = chance @ first.jumps
    if pace:
        dense = np.where(then, second.density(time), 0.0) @ first.jumps
        # And where the second happens at an instant.
        some = second.where > 0.0
        since = (at[:, None] - second.where[some]) / -rate
        then = (since > low[:, None]) & (since <= high[:, None])
        first_dense = np.where(then, first.density(since), 0.0)
        dense += first_dense @ second.jumps[some] / -rate
        out = np.vstack((out, paced(at, dense)))
    # And between them.
    pieces = _Pieces(first, second, low, high, at, rate)
    found = np.zeros_like(out)
    while len(pieces.row):
        terms = pieces.terms(pace)
        kronrod, gauss = terms @ _GK_W, terms @ _G7_W
        whole = LEAST + found + pieces.summed(kronrod)
        apart = np.abs(kronrod - gauss) > _AGREE * whole[:, pieces.row]
        again = apart.any(axis=0) & pieces.wide
        found += pieces.summed(np.where(again, 0.0, kronrod))
        pieces.halve(again)
    return out + found


class _Pieces:
    """The pieces that the integrals of :func:`over` are worked out on.

    The range of each row is cut at every break of either table into
    stretches, and each stretch at the end of every cell of either: a piece
    is kept by the log-odds of its ends' places in its stretch, so that
    what is left to either end of it keeps its digits."""

    def __init__(self, first, second, low, high, at, rate):
        self._first, self._second, self._rows = first, second, len(at)
        self._at = at
        low, high = (
            np.clip(x, first._starts[0], first.times[-1]) for x in (low, high)
        )
        # The breaks, by the first's time and by the second's, each exact
        # where it is its own.
        at = at[:, None]
        u, s = first.breaks + 0.0 * at, second.breaks + 0.0 * at
        u, s = (
            np.column_stack((u, (s - at) / rate, low, high)),
            np.column_stack(
                (
                    at + rate * u,
                    s,
                    at[:, 0] + rate * low,
                    at[:, 0] + rate * high,
                )
            ),
        )
        within = (u >= low[:, None]) & (u <= high[:, None])
        u, s = (np.where(within, x, x[:, -2:-1]) for x in (u, s))
        order = np.argsort(u, axis=1)
        u, s = (np.take_along_axis(x, order, axis=1) for x in (u, s))
        self._row, k = np.nonzero(np.diff(u) > 4.0 * _EPS * u[:, 1:])
        self._ends = [
            x[self._row, j][:, None] for x in (u, s) for j in (k, k + 1)
        ]
        # The cells' ends, as places in each stretch: all those of the first,
        # and the second's from there to its own start, however close to it
        # (it may be as dense as can be there).
        ua, ub, sa, sb = self._ends
        with np.errstate(all="ignore"):
            ours = np.log((first.times - ua) / (ub - first.times))
            theirs = np.log((second.times - sa) / (sb - second.times))
        # A stretch that starts between two of the first's breaks may be far
        # longer than the first's time since the last of them.
        since = ua - first._cells[2, first.cell(ua[:, 0])][:, None]
        since = np.where(since > 0.0, np.minimum(since / (ub - ua), 1.0), 1.0)
        far = np.full((len(k), 1), _FAR)
        ours = np.column_stack((np.log(since) - far, ours, far))
        ours, theirs = (np.where(np.isfinite(x), x, 0) for x in (ours, theirs))
        low = np.min(ours, axis=1, keepdims=True)
        place = np.column_stack((ours, np.maximum(theirs, low)))
        place = np.sort(place, axis=1)
        self._stretch, k = np.nonzero(np.diff(place) > 1e-9)
        self._a = place[self._stretch, k]
        self._b = place[self._stretch, k + 1]
        # The cells that each piece is in: at its middle but, however near to
        # it, not past a break that its stretch ends at.
        u, s, _ = self._times((self._a + self._b)[:, None] / 2.0)
        ua, ub, sa, sb = (x[self._stretch] for x in self._ends)
        u = np.maximum(ua, np.minimum(u, ub * (1.0 - 2.0 * INSTANT)))
        low, high = np.minimum(sa, sb), np.maximum(sa, sb)
        s = np.maximum(low, np.minimum(s, high * (1.0 - 2.0 * INSTANT)))
        self._cells = np.stack((first.cell(u[:, 0]), second.cell(s[:, 0])))
        self._early = s[:, 0] < second._starts[0]

    @property
    def row(self) -> np.ndarray:
        """The row that each piece is of."""
        return self._row[self._stretch]

    @property
    def wide(self) -> np.ndarray:
        """Whether each piece may be halved."""
        return self._b - self._a > 1e-9

    def _times(self, place) -> tuple:
        """The first's time, the second's and the first's change for a
        change of the ``place``, at places in each piece's stretch,
        measured from its nearer end."""
        ua, ub, sa, sb = (x[self._stretch] for x in self._ends)
        up, down = expit(place), expit(-place)
        near = place < 0.0
        u = np.where(near, ua + (ub - ua) * up, ub - (ub - ua) * down)
        s = np.where(near, sa + (sb - sa) * up, sb - (sb - sa) * down)
        return u, s, (ub - ua) * up * down

    def terms(self, pace: bool) -> np.ndarray:
        """At each point of each piece, the chance that the first happens
        there (a density, times what a point stands for) and that the
        second has happened by its time, or happens later (and its density
        then, times the time asked about, for a ``pace``)."""
        half = (self._b - self._a)[:, None] / 2.0
        middle = (self._a + self._b)[:, None] / 2.0
        u, s, per = self._times(middle + half * _GK_X)
        first, second = self._first, self._second
        density = first.dense(u, self._cells[0]) * per * half
        density *= first.ever * (1.0 - first._at_once) * second.ever
        then = [*second.chances(second.read(s, self._cells[1]))]
        if pace:
            dense = second.dense(s, self._cells[1])
            dense *= (1.0 - second._at_once) * self._at[self.row][:, None]
            then.append(dense)
        early = np.reshape([0.0, 1.0, 0.0][: len(then)], (-1, 1, 1))
        early = np.where(self._early[:, None], early, np.stack(then))
        return density * early

    def summed(self, values) -> np.ndarray:
        """Each row's sum of its pieces' ``values`` (some rows of them)."""
        return np.stack([np.bincount(self.row, x, self._rows) for x in values])

    def halve(self, which) -> None:
        """Only the pieces ``which``, each as its two halves."""
        middle = (self._a + self._b)[which] / 2.0
        self._a, self._b = (
            np.concatenate((self._a[which], middle)),
            np.concatenate((middle, self._b[which])),
        )
        self._stretch = np.tile(self._stretch[which], 2)
        self._cells = np.tile(self._cells[:, which], 2)
        self._early = np.tile(self._early[which], 2)
