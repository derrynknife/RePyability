"""Standby with several units running and spares that differ, worked out from
each unit's life as a sum of exponentials.

What is to come depends on how old each of the running units is. That is as
many numbers as units run, whatever has happened before, but of an exponential
life ``exp(-r y)`` nothing need be known: from an age ``y`` it goes on as
``exp(-r y) exp(-r t)``, the same life times a number. So with each unit's
chance of lasting written as ``sum(a_i exp(-r_i y))``, the arrangement is
followed by a number for each way of taking one term from each of the units
that run: linear equations, one to a number, that hang together only through
the failures, each of which takes one unit out and puts the next spare in
(:class:`_March`). The rates and shares may be complex or negative, and are no
chances of anything: only what they add up to is.

The exponentials are found for each unit by itself (:class:`_Fit`), from its
own chances of having failed: their rates by the shifts of a Hankel matrix
(Kung 1978; Beylkin and Monzon 2005) or along a parabola (Weideman and
Trefethen 2007), and their shares by least squares. A few are enough, since
what is asked is only over the ages that matter: the times are followed a
stretch at a time (:class:`_Band`), and in each a unit's exponentials are close
to a small part of its own chances, or of the smallest that they matter to, so
that a tiny chance of having failed, or of still working, keeps its digits.

How far off that leaves the answer is seen by working each stretch out again,
with closer exponentials and more points in time (``_LEVELS``), until two
agree. That sums of exponentials as close to the lives as is wanted exist, and
that the answer is then as close, is proven in Lean (``docs/proofs/lean``,
``Formula``).
"""

import functools
import math
from typing import (
    Callable,
    Dict,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import numpy as np
from numpy.polynomial import legendre

from ._dependent_lifetimes import TabulatedLife
from ._exponentials import begun, radau
from ._measures import density
from ._tabulated import Tabulated, tabulated_life


class _Level(NamedTuple):
    """How closely a stretch is worked out: how far the exponentials may be
    from a life, how many points a step in time has, and how much of what
    fails by the stretch's start may fail in the first step."""

    off: float
    points: int
    first: float
    long: float


_LEVELS = (
    _Level(1e-3, 7, 1e-2, 1.0),
    _Level(1e-4, 9, 1e-3, 1.0),
    _Level(1e-5, 9, 1e-4, 0.6),
    _Level(1e-6, 9, 1e-5, 0.4),
)
#: How close two levels are to come, as a part of each chance (the later is
#: some ten times closer); and of a chance below ``_SMALL``, as a part of that.
_CLOSE, _SMALL = 5e-4, 1e-12
#: The chances of having failed and of working that are followed from and to
#: (where some never fail, to a pace that is such a part of what works); and
#: those, early and late, that no unit's own chance is asked to be closer to.
_START, _STOP, _RARE = 1e-17, 1e-16, 1e-10
_NIL = (1e-19, 1e-12)
#: The most by which the time, and the chance of having failed, change over a
#: stretch; how often one that does not settle is halved; and how often one
#: whose least chance was guessed wrong is worked out again.
_WIDE, _DROP = 1e3, 1e6
_SPLIT, _AGAIN = 3, 3
#: A step in time: how many times as long as what came before it (and in
#: e-folds of the chance of having failed, as it rises); the most e-folds of
#: what works; its length in times that the shortest life goes from one in ten
#: failed to nine in ten, or, once that is short, as one part in so many of
#: the time; and in e-folds of a term that grows, of which there may be so
#: many over a stretch.
_GROWS, _RISES = 3.0, 6.0
_FOLDS, _SPAN, _LATE = 3.0, 1.5, 3.0
_GAIN, _GREW = 5.0, 60.0
#: How close a unit's chances are to be, as a part of the smallest that they
#: matter to; and its chance of having failed, of what has by then.
_YOUNG, _LEAST = 1e-1, 1e-2
#: The most exponentials of a life; the smallest singular values that are told
#: from rounding, as parts of the largest; what a sum is rounded by; and the
#: most that the products of the shares of those that run together may come
#: to, all told, as what they add up to is rounded by a part of that (and no
#: more, early on, than leaves the rounding below the least that matters).
_MOST, _TOLD, _ROUND, _MUCH = 45, 1e-17, 1e-13, 1e11
#: How little is left of a life, as a part of how close it is to be, where it
#: is taken to be over; and how much further it is followed.
_SPENT, _PAST = 1e-4, 1.5
#: The narrowest life that is taken, and the narrowest of the others, as the
#: spread of the logs of the ages at which most of them fail (a lognormal's
#: sigma, one over a Weibull's shape): the narrower two that run together are,
#: the larger the shares whose products cancel. And the most sets of units
#: that may run.
_NARROW, _SETS = (0.2, 0.3), 1000


def _panels(edges: np.ndarray, count: int) -> Tuple[np.ndarray, np.ndarray]:
    """Gauss's points and weights between each two of the ``edges``."""
    x, w = legendre.leggauss(count)
    start, long = edges[:-1, None], np.diff(edges)[:, None]
    return (start + long * (1.0 + x) / 2.0).ravel(), (long * w / 2.0).ravel()


@functools.lru_cache(maxsize=None)
def _ages(deep: int) -> Tuple[np.ndarray, ...]:
    """The ages, as parts of the last, that a life's Hankel matrix is made at,
    from ``16 ** -deep`` of it on, and the roots of their weights; the sums of
    each two of them, and which is which; and the ages that a sum of
    exponentials is held to it at."""
    late = np.array([1.0, 2.0, 4.0, 8.0, 12.0, 16.0]) / 16.0
    early = 2.0 ** -np.arange(4.0 * deep, 4.0, -4.0)
    x, w = _panels(np.concatenate(([0.0], early, late)), 11)
    # (Where a life starts to end at once, each scale of ages counts alike.)
    w = w / (x + (1.0 if deep < 6 else 1e-6))
    twos, which = np.unique(x[:, None] + x, return_inverse=True)
    early = 2.0 ** -np.arange(4.0 * deep, 4.0, -2.0)
    late = np.arange(1.0, 17.0) / 16.0
    held = _panels(np.concatenate(([0.0], early, late)), 7)[0]
    return x, np.sqrt(w), twos, which, held


#: How close a unit's chances are to be, by its age.
Needs = Callable[[np.ndarray], np.ndarray]


class Sum(NamedTuple):
    """A chance of lasting, as ``sum(shares * exp(-rates * age))``, and how
    far ``off`` it is, as a part of what matters. (``others`` is where each
    term's conjugate is, which two rates all but the same can't tell.)"""

    rates: np.ndarray
    shares: np.ndarray
    others: np.ndarray
    off: float


def _never(off: float) -> Sum:
    """The sum of a unit that never fails."""
    return Sum(np.zeros(1), np.ones(1), np.zeros(1, dtype=int), off)


class Life:
    """A unit's life, of those that work as it is put in (``dead`` do not)."""

    def __init__(self, model):
        self.time, self.dead = begun(model)
        self._model, self.never = model, self.time.never
        self.half = self.by_then(0.5)
        self.wide = self.by_then(0.9) - self.by_then(0.1)
        # The power of its age that its chance of having failed starts as.
        soon = np.array([self.by_then(1e-3)])
        self.power = float((self.dense(soon) * soon / self.fails(soon))[0])

    def by_then(self, share: float) -> float:
        """The age by which so much of what ever fails has."""
        share *= 1.0 - self.never
        low, high, one = 0.0, self.time.typical, np.ones(1)
        while self.fails(high * one)[0] < share:
            low, high = high, 2.0 * high
        for _ in range(40):
            middle = 0.5 * (low + high)
            less = self.fails(middle * one)[0] < share
            low, high = (middle, high) if less else (low, middle)
        return high

    @property
    def spread(self) -> float:
        """How far apart the ages are at which most of them fail: the spread
        of their logs, about the narrowest peak that these have (a
        lognormal's sigma, one over a Weibull's shape)."""
        first, last = np.log([self.by_then(0.01), self.by_then(0.99)])
        place = np.linspace(first, last, 401)
        dense = np.exp(place) * self.dense(np.exp(place))
        mid, sides = dense[1:-1], dense[:-2] + dense[2:]
        peak = (mid > 0.0) & (mid >= dense[:-2]) & (mid >= dense[2:])
        bends = (2.0 - sides[peak] / mid[peak]) / (place[1] - place[0]) ** 2
        return 1.0 / math.sqrt(max(bends.max(initial=0.0), 1e-300))

    def fails(self, age) -> np.ndarray:
        return np.asarray(self.time.over(age), dtype=float)

    def works(self, age) -> np.ndarray:
        return np.asarray(self.time.left(age), dtype=float)

    def left(self, age) -> np.ndarray:
        """The chance that it works and is yet to fail."""
        return np.maximum(self.works(age) - self.never, 0.0)

    def dense(self, age) -> np.ndarray:
        dense = np.asarray(density(self._model, age), dtype=float)
        return dense / (1.0 - self.dead)


class _Fit:
    """A ``life`` as sums of exponentials, over the ages to ``end``: close, as
    a part of them, to its chances of having failed by an age, or ``late`` on
    to those of failing later, wherever they are more than what it ``needs``
    to be close to there. (Of a chance of having failed, what counts is what
    a ``share`` of the time from ``since`` on makes of it.)

    Where less than half of those that ever fail have by ``end``, what is
    written so is the chance of having failed, and one more term, which does
    not change, is what makes it one of lasting: a tiny chance is then a sum of
    tiny terms.
    """

    def __init__(
        self,
        life: Life,
        since: float,
        end: float,
        share: float,
        needs: Needs,
        late: bool,
    ):
        from scipy import linalg

        one = np.ones(1)
        self._life = life
        self._early = bool(life.fails(end * one)[0] < 0.5 * (1.0 - life.never))

        def close(age):
            # (What fails at an age matters from that time on.)
            own = life.left(age) if late else np.maximum(age, since)
            own = own if late else _LEAST * life.fails(share * own)
            return np.maximum(np.maximum(own, needs(age)), 1e-280)

        def over(age):
            # What is left at an age is next to nothing.
            much = _SPENT * (needs if late else close)(age * one)[0]
            return life.left(age * one)[0] < max(much, 1e-14 * life.never)

        last = end
        deep = min(max(math.ceil(6.0 / life.power), 4), 14)
        x, w, twos, which, held = _ages(deep)
        self._ends = bool(not self._early and over(end))
        if self._ends:
            # Past the age at which next to none is left there is no more to
            # it. (Some of that is looked at too, so that it dies out.)
            low = 0.0
            for _ in range(30):
                middle = 0.5 * (low + last)
                low, last = (low, middle) if over(middle) else (middle, last)
        # Tilted, so that it is as large at the last age as at the first, or
        # as halfway there if it starts from nothing.
        chance = (lambda y: -life.fails(y)) if self._early else life.left
        first = 0.5 * last if self._early else 0.0
        ends = chance(np.array([first, last]))
        self._tilt = 0.0
        if np.all(ends != 0.0):
            self._tilt = math.log(ends[1] / ends[0]) / (last - first)
        if self._ends:
            last *= _PAST
        self._last = last
        ages = twos * last / 2.0
        by = np.exp(-self._tilt * ages)
        value = chance(ages) * by
        slope = -life.dense(ages) * by - self._tilt * value

        def square(row):
            return row[which].reshape(len(x), -1) * w * w[:, None]

        left, self._sizes, right = linalg.svd(square(value))
        self._shifts = left.T @ square(slope) @ right.T
        # What it is held to, and how close.
        age = held * last
        if last < end:
            age = np.append(age, last * np.geomspace(1.01, end / last, 24))
        self._age, dense = age, life.dense(age)
        self._chance = life.fails(age) if self._early else life.left(age)
        self._close = close(age)
        self._close_dense = np.maximum(dense, self._close / age)
        self._dense = dense
        self._told = int(np.sum(self._sizes > _TOLD * self._sizes[0]))
        self._found: Dict[tuple, Optional[Sum]] = {}
        self._given: Set[tuple] = set()

    def sum(self, off: float, much: float) -> Sum:
        """The first, of more and more exponentials, to be so close with
        shares that come to no more than so ``much``; or, if there is none,
        the one that is off by the least, in either. (None is given twice.)"""
        best, least = _never(math.inf), math.inf
        which: Optional[tuple] = None
        for count in range(_MOST + 1):
            for way in (self._shifted, self._curved):
                key = (way.__name__, count)
                if key not in self._found:
                    self._found[key] = way(count)
                found = self._found[key]
                if found is None or key in self._given:
                    continue
                size = float(np.abs(found.shares).sum())
                worst = max((found.off / off) ** 2, size / much)
                if worst < least:
                    best, which, least = found, key, worst
                if worst <= 1.0:
                    break
            if least <= 1.0:
                break
        # (There is none where too short a stretch is asked for, or too close
        # a sum.)
        if which is not None:
            self._given.add(which)
        return best

    def _curved(self, count: int) -> Optional[Sum]:
        """That with ``count`` rates along a parabola, as the integral of a
        transform is worked out by (Weideman and Trefethen 2007): close, with
        small shares, to a life that goes evenly, such as a Gamma, whose own
        rates are all but one."""
        if count < 8 or count % 4:
            return None
        turn = np.arange(1.0, count, 2.0) * np.pi / count
        along = 1.4 * count * (0.1309 - 0.1194 * turn**2 + 0.25j * turn)
        return self._held(-along.conj() / self._last - self._tilt, 1e-8)

    def _shifted(self, count: int) -> Optional[Sum]:
        """That with the ``count`` rates that the Hankel matrix gives."""
        if count == 0:
            if not self._early:
                return None
            off = max(
                np.max(self._chance / self._close),
                np.max(self._dense / self._close_dense),
            )
            return _never(float(off))
        if count > self._told:
            return None
        root = np.sqrt(self._sizes[:count])
        shifts = self._shifts[:count, :count] / root / root[:, None]
        rates = -np.linalg.eigvals(shifts).astype(complex) - self._tilt
        # Of each pair of conjugates one is enough. (And nothing comes back
        # once it is all but over.)
        rates = rates[
            (rates.imag >= 0.0) & ~(self._ends & (rates.real <= 0.0))
        ]
        return self._held(rates, 0.0) if len(rates) else None

    def _held(self, rates: np.ndarray, least: float) -> Optional[Sum]:
        """The closest sum with these ``rates`` and the conjugates of the
        complex ones, whose shares each count, ``least`` of them."""
        age = self._age[:, None]
        if np.max(-rates.real) * age[-1, 0] > _GREW:
            return None
        lasts = np.exp(-age * rates)
        chance = -np.expm1(-age * rates) if self._early else lasts
        rows = [
            chance / self._close[:, None],
            lasts * rates / self._close_dense[:, None],
        ]
        told = [self._chance / self._close, self._dense / self._close_dense]
        if not self._early:
            # They add up to all that ever fail.
            much = 1e2 * max(np.abs(x).max() for x in told)
            rows.append(np.full((1, len(rates)), much, dtype=complex))
            told.append(np.array([much * (1.0 - self._life.never)]))
        row, given = np.concatenate(rows), np.concatenate(told)
        twice = rates.imag > 0.0
        parts = np.concatenate(
            (np.where(twice, 2.0, 1.0) * row.real, -2.0 * row.imag[:, twice]),
            axis=1,
        )
        # (And no share is much larger than a chance: what they make of one
        # another as they are multiplied has the more rounding in it.)
        parts = np.concatenate((parts, least * np.eye(parts.shape[1])))
        given = np.concatenate((given, np.zeros(parts.shape[1])))
        size = np.linalg.norm(parts, axis=0)
        size[size == 0.0] = 1.0
        found = np.linalg.lstsq(parts / size, given, rcond=_ROUND)[0]
        # How far off they are, with what rounding makes of them.
        away = np.abs(parts / size @ found - given)
        away += _ROUND * (np.abs(parts / size) @ np.abs(found))
        off = float(away[: 2 * len(age)].max())
        found = found / size
        shares = found[: len(rates)].astype(complex)
        shares[twice] += 1j * found[len(rates) :]
        others = np.arange(len(rates))
        others[twice] = len(rates) + np.arange(np.sum(twice))
        others = np.append(others, np.flatnonzero(twice))
        rates = np.append(rates, rates[twice].conj())
        shares = np.append(shares, shares[twice].conj())
        flat = 1.0 - shares.sum() if self._early else self._life.never
        if flat != 0.0:
            others = np.append(others, len(rates))
            rates, shares = np.append(rates, 0.0), np.append(shares, flat)
        return Sum(rates, shares, others, off)


class _Rule(NamedTuple):
    """A step in time by Radau's points (the last at its end): the
    ``points``, as parts of it; the ``whole`` of a rate from its start to
    each, by its values there; and that matrix by its own directions, in
    which each point's is a number of its own (its ``speeds``): from them
    ``out`` to the points and ``into`` them.

    Of two directions that are one another's conjugates one is kept, twice in
    ``out``: what is real is the real part of what comes out. The directions
    are all but alike, so ``into`` and ``out`` again rounding is a ``gain`` of
    times as large: a thousand of 7 points, and ten thousand of 9."""

    points: np.ndarray
    whole: np.ndarray
    speeds: np.ndarray
    out: np.ndarray
    into: np.ndarray
    gain: float


@functools.lru_cache(maxsize=None)
def _rule(count: int) -> _Rule:
    points = radau(count)[0]
    at = 2.0 * points - 1.0
    whole = np.stack(
        [
            legendre.legval(at, legendre.legint(row, lbnd=-1)) / 2.0
            for row in np.eye(count)
        ],
        axis=1,
    )
    whole = whole @ np.linalg.inv(legendre.legvander(at, count - 1))
    speeds, out = np.linalg.eig(whole)
    into, some = np.linalg.inv(out), speeds.imag >= 0.0
    out = np.where(speeds.imag > 0.0, 2.0, 1.0) * out
    out, into = out[:, some], into[some]
    gain = float((np.abs(out) @ np.abs(into)).sum(axis=1).max())
    return _Rule(points, whole, speeds[some], out, into, gain)


#: The units that run, by their lives' places in ``Spares.lives``, in order.
Units = Tuple[int, ...]


class Spares(NamedTuple):
    """The arrangement: its different ``lives``, which of them is each of the
    ``running`` units' and of the ``spares``', each spare's chances that its
    switch ``works`` and that it ``starts``, and how fast one ages as it
    waits."""

    lives: List[Life]
    running: Units
    spares: Units
    works: Sequence[float]
    starts: Sequence[float]
    dormancy: float

    def begins(self) -> Tuple[List[Dict[Units, float]], float]:
        """With how many spares called on, and what running, it is just after
        0, and the chance of each; and that it has failed."""
        up: Dict[Units, float] = {(): 1.0}
        for unit in self.running:
            dead = self.lives[unit].dead
            new: Dict[Units, float] = {}
            for some, chance in up.items():
                _add(new, some, chance * dead)
                _add(new, (*some, unit), chance * (1.0 - dead))
            up = new
        out, lost = [], 0.0
        for i in range(len(self.spares) + 1):
            whole = {
                s: x for s, x in up.items() if len(s) == len(self.running)
            }
            short = {s: x for s, x in up.items() if s not in whole and x > 0.0}
            out.append({s: x for s, x in whole.items() if x > 0.0})
            if i == len(self.spares):
                return out, lost + math.fsum(short.values())
            unit, up = self.spares[i], {}
            runs = self.works[i] * self.starts[i]
            runs *= 1.0 - self.lives[unit].dead
            for some, chance in short.items():
                lost += chance * (1.0 - self.works[i])
                _add(up, some, chance * (self.works[i] - runs))
                _add(up, tuple(sorted((*some, unit))), chance * runs)
        raise AssertionError


def _add(pool: dict, key, value) -> None:
    """``value`` more in the ``pool`` under ``key``."""
    pool[key] = pool[key] + value if key in pool else value


class _March:
    """An arrangement followed from new, a step in time after another.

    With so many spares called on and a set of units running, it is a number
    to each way of taking a term from each of them: a row for a time, whose
    units' axes are laid out one within another. Over a step such rows are
    kept in the rule's own directions, in which the equations of the numbers
    are divisions.
    """

    def __init__(self, given: Spares, sums: Sequence[Sum], points: int):
        self.given, self.sums, self.rule = given, sums, _rule(points)
        begins, self.lost = given.begins()
        self._new = begins[0].get(tuple(sorted(given.running)), 0.0)
        self._first = tuple(sorted(given.running))
        self._now: List[Dict[Units, np.ndarray]] = [
            {some: x * self._outer(some) for some, x in level.items()}
            for level in begins
        ]
        self._rates: Dict[Units, np.ndarray] = {}
        self._others: Dict[Units, np.ndarray] = {}

    def _outer(self, some: Units) -> np.ndarray:
        """The numbers of units that are all new."""
        out = np.ones(1, dtype=complex)
        for unit in some:
            out = np.multiply.outer(out, self.sums[unit].shares).ravel()
        return out

    def _rate(self, some: Units) -> np.ndarray:
        """How fast each of a set's numbers dies out."""
        if some not in self._rates:
            out = np.zeros(1, dtype=complex)
            for unit in some:
                out = np.add.outer(out, self.sums[unit].rates).ravel()
            self._rates[some] = out
        return self._rates[some]

    def _out(self, some: Units, out: np.ndarray, x: np.ndarray) -> np.ndarray:
        """A set's numbers, taken ``out`` of the rule's directions: with
        those of the directions left out, each the conjugate of the number
        that has its terms' conjugates."""
        if some not in self._others:
            place = np.zeros(1, dtype=int)
            for unit in some:
                others = self.sums[unit].others
                place = np.add.outer(place * len(others), others).ravel()
            self._others[some] = place
        x = out @ x
        return 0.5 * (x + x[..., self._others[some]].conj())

    def step(self, start: float, end: float) -> Tuple[np.ndarray, ...]:
        """The points of a step, the chance that it works at each, and how
        fast it fails there."""
        rule, lives = self.rule, self.given.lives
        t = start + (end - start) * rule.points
        t[-1] = end
        # The first units, of which no more is needed than their own chances.
        first, works = self._first, np.full(len(t), self._new)
        for unit in first:
            works = works * lives[unit].works(t)
        each = [
            self.sums[unit].shares
            * np.exp(-t[:, None] * self.sums[unit].rates)
            for unit in first
        ]
        ended: Dict[Units, np.ndarray] = {}
        for p, unit in enumerate(first):
            row = (self._new * lives[unit].dense(t))[:, None]
            for other in each[:p] + each[p + 1 :]:
                row = (row[:, :, None] * other[:, None]).reshape(len(t), -1)
            _add(ended, first[:p] + first[p + 1 :], rule.into @ row)
        # Then with one spare called on after another.
        lost = np.zeros(len(t))
        speeds = ((end - start) * rule.speeds)[:, None]
        begins = rule.into.sum(axis=1)[:, None]
        for i, unit in enumerate(self.given.spares):
            runs, passes, stuck = self._called(i, t)
            waits = len(runs) > 1
            before, ended, now = ended, {}, self._now[i + 1]
            up = np.zeros(len(speeds), dtype=complex)
            for some, x in before.items():
                if np.any(stuck > 0.0):
                    lost = lost + stuck * (rule.out @ x.sum(axis=1)).real
                if waits:
                    x = self._out(some, rule.out, x)
                if np.any(passes > 0.0):
                    rest = passes[:, None] * x
                    _add(ended, some, rule.into @ rest if waits else rest)
                some, x = self._joined(some, unit, x, runs)
                if waits:
                    x = rule.into @ x
                x *= speeds
                if some in now:
                    x += begins * now[some]
                x /= 1.0 + speeds * self._rate(some)
                now[some] = self._out(some, rule.out[-1], x)
                up += x.sum(axis=1)
                self._fail(some, x, ended)
            works = works + (rule.out @ up).real
        for x in ended.values():
            lost = lost + (rule.out @ x.sum(axis=1)).real
        return t, works, lost

    def _fail(self, some: Units, x: np.ndarray, ended: dict) -> None:
        """What fails of a set, added to what the others are then."""
        for p, unit in enumerate(some):
            rates = self.sums[unit].rates
            long = math.prod(len(self.sums[u].rates) for u in some[p + 1 :])
            fails = rates @ x.reshape(-1, len(rates), long)
            _add(ended, some[:p] + some[p + 1 :], fails.reshape(len(x), -1))

    def _called(self, i: int, t: np.ndarray) -> Tuple[np.ndarray, ...]:
        """What becomes of the ``i``-th spare as it is called on, at each time
        (one row for all, if it is as good as new until then): the numbers of
        its life if it runs, the chance that the next is called on, and that
        its switch has failed."""
        given = self.given
        unit, works, starts = given.spares[i], given.works[i], given.starts[i]
        life, mine = given.lives[unit], self.sums[unit]
        lives = 1.0 - life.dead
        if given.dormancy == 0.0:
            age = np.zeros(1)
            passes = np.full(1, works * (1.0 - starts * lives))
            stuck = np.full(1, 1.0 - works)
        else:
            # (One that is lost as it waits is passed over, and needs no
            # switch.)
            age = given.dormancy * t
            up = lives * life.works(age)
            passes = life.dead + lives * life.fails(age)
            passes = passes + up * works * (1.0 - starts)
            stuck = up * (1.0 - works)
        runs = mine.shares * np.exp(-age[:, None] * mine.rates)
        return works * starts * lives * runs, passes, stuck

    def _joined(
        self, some: Units, unit: int, x: np.ndarray, runs: np.ndarray
    ) -> Tuple[Units, np.ndarray]:
        """A set of units with one more, and its numbers."""
        # Its axis goes to its place among the others'.
        place = sum(other <= unit for other in some)
        within = math.prod(len(self.sums[u].rates) for u in some[place:])
        x = x.reshape(len(x), -1, 1, within) * runs[:, None, :, None]
        return (*some[:place], unit, *some[place:]), x.reshape(len(x), -1)


class _Read(NamedTuple):
    """Chances over a stretch of time, by the polynomials of their logs, by
    the log of the time, through each step's start and points: ``logs`` has a
    chance, a step and a point to each of its axes, and ``places`` is where
    they are."""

    places: np.ndarray
    weights: np.ndarray
    logs: np.ndarray

    @classmethod
    def of(cls, t: np.ndarray, chances: np.ndarray) -> "_Read":
        places = np.log(t)
        apart = places[:, :, None] - places[:, None]
        apart /= (places[:, -1:] - places[:, :1])[:, :, None]
        some = np.arange(places.shape[1])
        apart[:, some, some] = 1.0
        logs = np.log(np.maximum(chances, 1e-300))
        return cls(places, 1.0 / np.prod(apart, axis=2), logs)

    def __call__(self, t) -> np.ndarray:
        """The chances (rows) at some times."""
        place = np.log(t)
        step = np.searchsorted(self.places[:, -1], place)
        step = np.minimum(step, len(self.places) - 1)
        away = place[:, None] - self.places[step]
        at = away == 0.0
        weight = self.weights[step] / np.where(at, 1.0, away)
        weight = np.where(at.any(axis=1)[:, None], at, weight)
        total = np.sum(weight, axis=1)
        return np.exp(np.sum(self.logs[:, step] * weight, axis=2) / total)


class _Band:
    """A stretch of time, from ``since`` to ``end``: the chances of having
    failed by each time and after 0, and of working, and how fast it fails
    (the density times the time).

    Attributes
    ----------
    read : _Read
        Those, over the stretch.
    apart : float
        How far apart the last two levels were, as a part of each chance.
    whole : float
        How far the chances are from adding up to 1.
    """

    def __init__(
        self,
        given: Spares,
        since: float,
        end: float,
        rises: float,
        needs: Needs,
        late: bool = False,
    ):
        self.since, self.end = since, end
        self.floor = floor = float(needs(np.array([since, end])).min())
        share = len(given.running) / (len(given.running) + len(given.spares))
        told = max(floor, _SMALL) / float(np.finfo(float).eps)
        fits = [
            _Fit(life, since, end, share, needs, late) for life in given.lives
        ]
        # How many e-folds of the units that run may be lost by the end.
        folds = [
            -math.log(max(life.works(np.array([end]))[0], floor))
            for life in given.lives
        ]
        units = sorted(folds[i] for i in (*given.running, *given.spares))
        lost = min(sum(units[-len(given.running) :]), -math.log(floor))
        self._longest = end / max(lost / _FOLDS, 1.0)
        self._wide = _SPAN * min(life.wide for life in given.lives)
        self._power = min(life.power for life in given.lives)
        self._rises, self._lives = rises, given.lives
        self.apart, self.log = math.inf, []
        before: Optional[_Read] = None
        for level in _LEVELS:
            # (Late, the large ones are of what has died down by then.)
            much = told / _rule(level.points).gain
            much = _MUCH if late else min(_MUCH, much)
            much **= 1.0 / len(given.running)
            sums = [fit.sum(level.off, much) for fit in fits]
            march = _March(given, sums, level.points)
            grows = max(float(np.max(-x.rates.real)) for x in sums)
            self._gains = _GAIN / max(grows, 1e-300)
            t, chances = self._followed(march, level)
            self.read = _Read.of(t, chances)
            self.whole = float(
                np.abs(march.lost + chances[:2].sum(axis=0) - 1.0).max()
            )
            self.log.append(
                (
                    max(len(x.rates) for x in sums),
                    max(x.off for x in sums),
                    len(t),
                )
            )
            if before is not None:
                # (Once most have failed, how many have is what else has not.)
                by, works, pace = chances[:, -1, -1]
                some = slice(int(works < 0.1 or pace < 1e-3 * by), 3)
                new = chances.reshape(3, -1)
                apart = np.abs(before(t.ravel()) - new)
                apart /= np.maximum(new, _SMALL)
                self.apart = float(np.max(apart[some]))
                if self.apart <= _CLOSE:
                    break
            before = self.read
            # (No more than a few times what was seen of it later on.)
            most = float(np.max(chances[2, 0] / chances[0, 0]))
            self._rises = min(rises * _GROWS, most) if most > 0.0 else rises

    def _edges(self, first: float, long: float) -> List[float]:
        """The times between which each step goes."""
        soon = min(life.by_then(first) for life in self._lives)
        out = [0.0, min(self.since * first ** (1.0 / self._power), soon)]
        for stop in (self.since, self.end):
            while out[-1] < stop:
                wide = max(self._wide, out[-1] / _LATE)
                grows = min(math.exp(_RISES / max(self._rises, 1.0)), _GROWS)
                step = min(
                    out[-1] * (grows - 1.0), self._longest, wide, self._gains
                )
                step *= long
                last = (stop - out[-1]) / step <= 1.0 + 1e-9
                out.append(stop if last else out[-1] + step)
        return out

    def _followed(self, march: _March, level: _Level) -> tuple:
        """The times of each step's start and points (rows) of the stretch, and
        the chances at each."""
        told, edges = [], self._edges(level.first, level.long)
        last = np.zeros((4, 1))
        for start, end in zip(edges[:-1], edges[1:]):
            t, works, fails = march.step(start, end)
            failed = last[1] + (end - start) * (march.rule.whole @ fails)
            # (From where the last one ended, so that they meet.)
            step = np.hstack((last, (t, failed, works, fails * t)))
            last = step[:, -1:]
            if start >= self.since:
                told.append(step)
        t, *chances = np.stack(told, axis=1)
        return t, np.array(chances)


def _evenly(age) -> np.ndarray:
    """How close chances are to be where it fails or not, about evenly."""
    return np.full(age.shape, 1e-5)


def _rising(since: float, end: float, least: float, most: float, age):
    """How close they are to be where the chance of having failed goes from
    the ``least``, ``since`` some time, to the ``most`` at the ``end``: a unit
    that fails at an age counts from that time on."""
    along = np.log(np.maximum(age, since) / since) / math.log(end / since)
    return _YOUNG * least * (most / least) ** along


class _Curve:
    """When an arrangement fails, a stretch of time after another.

    Attributes
    ----------
    now, never : float
        The chances that it fails at 0, and that it never does.
    low, high : float
        The times that it is followed from and to.
    settled : bool
        Whether each stretch came to stand still, and all adds up to 1.
    """

    def __init__(self, given: Spares):
        self._given, self.now = given, given.begins()[1]
        first = self._middle()
        self.bands = [first]
        # (No further than where a stretch did not settle.)
        while self.bands[0].apart <= _CLOSE:
            if self._at(self.bands[0], self.bands[0].since)[0] < _START:
                break
            self.bands.insert(0, self._before(self.bands[0]))
        while self.bands[-1].apart <= _CLOSE:
            _, works, pace = self._at(self.bands[-1], self.bands[-1].end)
            if min(works, pace) < self._least(works):
                break
            self.bands.append(self._after(self.bands[-1]))
        self.low, self.high = self.bands[0].since, self.bands[-1].end
        self.settled = first.whole <= 10.0 * _CLOSE and all(
            band.apart <= _CLOSE for band in self.bands
        )
        self.settled &= self._join(first) <= _CLOSE

    @staticmethod
    def _least(works: float) -> float:
        """The pace, or the chance that it works, at which it is followed no
        further."""
        return max(_STOP, _RARE * works)

    @staticmethod
    def _at(band: _Band, t: float) -> np.ndarray:
        return band.read(np.array([t]))[:, 0]

    def _middle(self) -> _Band:
        """A stretch in which it fails or not, about evenly."""
        lives = self._given.lives
        units = (*self._given.running, *self._given.spares)
        end = sum(lives[i].half for i in units) / len(self._given.running)
        rises = sum(sorted(lives[i].power for i in units))
        grows = 2.0
        for _ in range(60):
            band = _Band(self._given, end / grows, end, rises, _evenly)
            by, works, _ = self._at(band, end)
            if by < 1e-2 * (1.0 - self.now):
                end *= 2.0
            elif works < 1e-2:
                end /= grows
            elif self._at(band, band.since)[0] < 1e-3 * (1.0 - self.now):
                # Few had failed by its start: it is to be a shorter one.
                grows = math.sqrt(grows)
            else:
                break
        return band

    def _before(self, band: _Band) -> _Band:
        """The stretch before a ``band``: as long as the chance of having
        failed is to fall so far, by its power of the time, which itself
        changes."""
        end = band.since
        later = min(1.5, math.sqrt(band.end / end))
        chances = band.read(end * np.array([1.0, later]))
        power, after = chances[2] / chances[0]
        bend = max((power - after) / math.log(later), 0.0)
        drop = math.log(min(_DROP, 10.0 * chances[0, 0] / _START))
        folds = 2.0 * drop / (power + math.sqrt(power**2 + 2.0 * bend * drop))
        folds = min(folds, math.log(_WIDE))
        for _ in range(_SPLIT):
            least = math.exp(-power * folds - 0.75 * bend * folds**2)
            least *= chances[0, 0]
            since, most = end * math.exp(-folds), chances[0, 0]
            for _ in range(_AGAIN):
                needs = functools.partial(_rising, since, end, least, most)
                band = _Band(self._given, since, end, power, needs)
                by = self._at(band, since)[0]
                if band.apart <= _CLOSE:
                    return band
                if by >= _YOUNG * least or least <= _NIL[0]:
                    break
                least = max(by, _NIL[0])
            folds /= 2.0
        return band

    def _after(self, band: _Band) -> _Band:
        """The stretch after a ``band``, as long as what works falls so far
        at the rate that it does."""
        since = band.end
        _, works, pace = self._at(band, since)
        # How fast the pace falls, by the log of the time.
        falls = math.log(self._at(band, 0.99 * since)[2] / pace)
        falls = max(falls / -math.log(0.99), 1.0)
        drop = math.log(10.0 * min(works, pace) / self._least(works))
        grows = min(_GROWS, 1.0 + min(drop, 12.0) / falls)
        for _ in range(_SPLIT):
            most = min(works, pace)
            least = math.exp(-1.2 * falls * (grows - 1.0)) * most
            least, end = max(least, _NIL[1]), since * grows
            for _ in range(_AGAIN):
                ends = max(most, least), least
                needs = functools.partial(self._falling, since, end, ends)
                band = _Band(self._given, since, end, 1.0, needs, True)
                last = self._at(band, end)[1:].min()
                if band.apart <= _CLOSE:
                    return band
                if last >= _YOUNG * least or least <= _NIL[1]:
                    break
                least = max(last, _NIL[1])
            grows = math.sqrt(grows)
        return band

    def _falling(self, since: float, end: float, ends: tuple, age):
        """How close a unit's chances are to be, late on: where what matters
        goes from the first of ``ends``, ``since`` some time, to the other at
        the ``end``, what is left of any time in between once the unit has
        reached an age is lasted by the others."""
        first = np.maximum(age, since)
        times = first + (end - first) * np.linspace(0.0, 1.0, 5)[:, None]
        along = (times - since) / (end - since)
        matters = ends[0] * (ends[1] / ends[0]) ** along
        left, out = times - age, np.ones(times.shape)
        for band in self.bands:
            here = (left > band.since) & (left <= band.end)
            if here.any():
                out[here] = band.read(left[here])[1:].min(axis=0)
        late = left > self.bands[-1].end
        out[late] = matters[late]
        return np.minimum(np.min(matters / out, axis=0), _YOUNG)

    def _join(self, first: _Band) -> float:
        """The chances of failing yet, added up from the last; those that are
        close to all that ever fail from the others; and the stretches made
        to meet. And how far all of it is from adding up."""
        i = self.bands.index(first)
        last = self.bands[-1]
        # Past the last the pace goes on falling as it does there.
        logs = np.log(self._at(last, last.end * (1.0 - 1e-3))[2])
        logs = (logs - np.log(self._at(last, last.end)[2])) / 1e-3
        _, works, pace = self._at(last, last.end)
        later = pace / max(logs, 1.0)
        # What works then and is not to fail later never does.
        self.never = works - later if later < 0.5 * works else 0.0
        rows = []
        for band in self.bands[::-1]:
            read = band.read
            t = np.exp(read.places)
            dense = np.exp(read.logs[2]) / t
            rule = _rule(t.shape[1] - 1)
            left = np.zeros(t.shape)
            for j in range(len(t) - 1, -1, -1):
                long = t[j, -1] - t[j, 0]
                upto = long * (rule.whole @ dense[j, 1:])
                left[j] = later + upto[-1] - np.append(0.0, upto)
                later += upto[-1]
            rows.append(left)
        lefts = rows[::-1]
        ever = 1.0 - self.now - self.never
        chances = []
        for j, (band, left) in enumerate(zip(self.bands, lefts)):
            by, _, pace = np.exp(band.read.logs)
            if j < i:
                left = ever - by
            if j > i:
                by = ever - left
            chances.append(np.log(np.maximum((by, left, pace), 1e-300)))
        gap = np.exp(first.read.logs[1]) - lefts[i] - self.never
        # What two stretches come to where they meet is taken evenly.
        reads = [
            band.read._replace(logs=logs)
            for band, logs in zip(self.bands, chances)
        ]
        ends = [np.zeros((3, 1))]
        for one, two, band in zip(reads, reads[1:], self.bands):
            both = [np.log(read(np.array([band.end]))) for read in (one, two)]
            ends.append((both[1] - both[0]) / 2.0)
        ends.append(np.zeros((3, 1)))
        self._reads = []
        for band, read, start, stop in zip(self.bands, reads, ends, ends[1:]):
            long = math.log(band.end / band.since)
            along = (read.places - math.log(band.since)) / long
            more = (
                -start[:, :, None] * (1.0 - along) + stop[:, :, None] * along
            )
            self._reads.append(read._replace(logs=read.logs + more))
        return float(np.abs(gap).max())

    def chances(self, t) -> np.ndarray:
        """For :class:`~._tabulated.Tabulated`: the chances of its failing at
        0, after that by each time ``t`` and later, and its pace."""
        t = np.asarray(t, dtype=float)
        out = np.zeros((4, len(t)))
        out[0] = self.now
        ends = np.array([band.end for band in self.bands])
        which = np.searchsorted(ends, t)
        for i, read in enumerate(self._reads):
            mine = (which == i) & (t >= self.low)
            if mine.any():
                out[1:, mine] = read(t[mine])
        # Before the first it goes as a power of the time.
        soon = t < self.low
        if soon.any():
            by, left, pace = self._reads[0](np.array([self.low]))[:, 0]
            some = (t[soon] / self.low) ** (pace / by)
            out[1:, soon] = by * some, left + by * (1.0 - some), pace * some
        out[1, which == len(ends)] = 1.0 - self.now - self.never
        return out


def _evenly_from_new(model) -> bool:
    """Whether a life goes evenly after 0, with no age at which it starts,
    stops or changes at once: a sum of exponentials has none."""
    life = tabulated_life(model)
    return bool(life.settled and np.all(life.breaks <= 0.0))


class ByExponentialsSurvival(TabulatedLife):
    """Numerical lifetime distribution of standby with several units running
    and spares that differ (see the module's text).

    Parameters
    ----------
    models : sequence of lifetime models
        The units, the ``k`` that start first.
    k : int
        How many run.
    switching, starting : sequence of float
        For each spare, the chances that its switch works and that it starts.
    dormancy : float, optional
        How fast a spare ages as it waits, by default 0.
    """

    how = "each unit's life written as a sum of exponentials"

    def __init__(
        self,
        models: Sequence,
        k: int,
        switching: Sequence[float],
        starting: Sequence[float],
        dormancy: float = 0.0,
    ):
        self.models, self._k = list(models), k
        self._works, self._starts = list(switching), list(starting)
        self._dormancy = float(dormancy)

    @classmethod
    def most(cls, k: int) -> int:
        """The most spares that it takes, with ``k`` units running."""
        spares = 0
        while math.comb(k + spares + 1, k) <= _SETS:
            spares += 1
        return spares

    @classmethod
    def takes(cls, models: Sequence, k: int) -> bool:
        """Whether it is for these units: two or three run, with more spares
        than that (it is no quicker than other ways with fewer), and each
        fails evenly from new on, for ever, and over a wide enough range of
        ages."""
        if not (2 <= k <= 3 and k < len(models) - k <= cls.most(k)):
            return False
        if not all(_evenly_from_new(model) for model in models):
            return False
        spreads = sorted(Life(model).spread for model in models)
        return spreads[0] >= _NARROW[0] and spreads[1] >= _NARROW[1]

    @functools.cached_property
    def _curve(self) -> _Curve:
        kinds = {id(model): model for model in self.models}
        place = {key: i for i, key in enumerate(kinds)}
        each = tuple(place[id(model)] for model in self.models)
        return _Curve(
            Spares(
                [Life(model) for model in kinds.values()],
                tuple(sorted(each[: self._k])),
                each[self._k :],
                self._works,
                self._starts,
                self._dormancy,
            )
        )

    @property
    def never_fails(self) -> float:  # type: ignore[override]
        return self._curve.never

    def _ends(self) -> Tabulated:
        curve = self._curve
        life = Tabulated(
            curve.chances,
            [0.0],
            curve.low,
            curve.high,
            1.0 - curve.never,
            (_START, _STOP),
        )
        life.settled &= curve.settled
        return life
