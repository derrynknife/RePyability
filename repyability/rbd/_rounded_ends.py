"""Standby with two units running and spares that differ, worked out by
rounding when each unit ends.

Nothing that is to come depends on anything but when each of the units now
running will end: the next spare is called on at the first of those ends,
``c``, and its own end follows from ``c`` and its life alone. So the ends, in
order, are a Markov chain, a step to a spare, and the arrangement fails at the
first of them once no spare is left.

On a grid of times the chain is a matrix product to a spare. Round every end
down to the grid and the arrangement fails no later than it does; round every
end up and it fails no sooner (each spare's end rises with when it is called
on: proven in Lean, ``docs/proofs/lean``, ``RoundedEnds``). So the two rounded
arrangements, which are worked out with no error but a float's, have the true
one between them, and what they need of a unit is the chance that its life
ends between two times: never a density.

The answer is closer than either. Each end is shared between the times either
side of it so that its mean stays as it was, which is off by the square of the
grid's step, and what that is off by is taken out by grids of every other time
and of every fourth (Richardson's extrapolation).
"""

import functools
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import make_interp_spline

from ._dependent_lifetimes import InTurnSurvival
from ._tabulated import Tabulated, never_ends, tabulated_life
from ._two_way_tables import (
    _FIRST,
    _LOW,
    _TINY,
    TwoWaySurvival,
    _between,
    _both,
    _hazard_of,
)

#: The chances of having failed, and of still working, that the lines are
#: placed from and to.
_START, _STOP = 1e-16, 1e-17
#: The most that the log of a chance changes by over a cell of the areas'
#: tables.
_CHANGE = 0.1
#: The most ends that are followed at once: of three, a grid that is close
#: enough takes gigabytes.
_MOST = 2


class RoundedEndsSurvival(TwoWaySurvival):
    """Numerical lifetime distribution of standby with several units
    running, whatever its spares (see the module's text).

    Parameters
    ----------
    models : sequence of lifetime models
        The units, the ``k`` that start first.
    k : int
        How many run.
    switching, starting : sequence of float
        For each spare, the chances that its switch works and that it
        starts.
    dormancy : float, optional
        How fast a spare ages as it waits, by default 0.
    """

    how = "the times at which its running units end, rounded to a grid"
    #: As the error falls with the fourth power of the step, this is some
    #: fifteen times as far off as the finer of two answers.
    _within = 1.5e-3
    _steps = (0.7, 0.35, 0.175, 0.0875)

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

    @staticmethod
    def takes(k: int, spares: int) -> bool:
        """Whether few enough ends are to be followed at once: only the first
        ``spares + 1`` of them can come to matter."""
        return min(k, spares + 1) <= _MOST

    @functools.cached_property
    def _lives(self) -> List[Tabulated]:
        return [tabulated_life(model) for model in self.models]

    @property
    def _rests_on(self) -> List[Tabulated]:
        return self._lives

    @functools.cached_property
    def _read(self) -> List["_Areas"]:
        """The areas under each unit's chances, once for each life."""
        seen = {id(life): _Areas(life) for life in self._lives}
        return [seen[id(life)] for life in self._lives]

    @functools.cached_property
    def _never(self) -> List[float]:
        """The chance that each unit never ends."""
        return [never_ends(model) for model in self.models]

    @functools.cached_property
    def never_fails(self) -> float:  # type: ignore[override]
        """The chance that as many units that never fail come to run."""
        if sum(never > 0.0 for never in self._never) < self._k:
            return 0.0
        return self._followed(self._spaced(self._steps[1]))[1]

    @functools.cached_property
    def _placing(self) -> Tuple[np.ndarray, np.ndarray, float]:
        """Where the grid's lines go: times, how many steps of 1 it is to
        each of them from 0, and the time ``soon`` by which the arrangement
        has next to no chance of having failed.

        From one line to the next neither the cumulative hazard nor its log
        rises by more than a step, for each of the units' lives and for the
        arrangement's own, which is found on lines placed by the units'
        alone at first. (The time, or that and ``soon``, is no more than four
        steps' e-folds longer.)"""
        lives = [life.after_0() for life in self._lives if life.ever > 0.0]
        ends = np.concatenate([life.times for life in lives])
        # As many units run as ever until it ends, so that all their lives,
        # one after another, are as many times as long at least.
        whole = InTurnSurvival(
            self.models, [1.0] * (self._k - 1) + self._works
        )
        several = 1.0 if any(self._never) else float(self._k)
        left = whole.life.later(several * ends)
        last = ends[left > _STOP + 1e-5 * whole.never_fails].max()
        soon = min(_reached(life.times, life.at(life.times)) for life in lives)
        t = np.geomspace(soon / 100.0, 1.1 * last, 6000)
        chances = [life.at(t) for life in lives]
        placing = _placed(t, chances, soon)
        for _ in range(2):
            found = _across(*self._followed(self._spaced(2.0, placing))[2:])
            own = found(t)
            soon = _reached(t, own)
            placing = _placed(t, [*chances, own], soon)
        return placing

    def _spaced(self, step: float, placing=None) -> np.ndarray:
        """Lines a ``step`` apart or less, from 0 to long after it has ended:
        every fourth of them, the last among them, are a grid too."""
        t, along, _ = placing or self._placing
        count = 4 * int(np.ceil(along[-1] / step / 4.0)) + 1
        return np.interp(np.linspace(0.0, along[-1], count), along, t)

    def _at_step(self, step: float) -> Tuple[Callable, np.ndarray]:
        now, _, times, hazard = self._followed(self._spaced(step))
        never, read = self.never_fails, _across(times, hazard)

        def chances(t):
            out = np.empty((3, len(t)))
            out[0], out[1:] = now, (1.0 - now - never) * read(t)
            out[2] += never
            return out

        return chances, times

    def _followed(self, lines) -> Tuple[float, float, np.ndarray, np.ndarray]:
        """The chance that it fails at 0, that it never does, and, if it
        fails later, its cumulative hazard at every fourth of the ``lines``:
        less what that is off by on them all, on every other and on every
        fourth (Richardson's extrapolation, twice)."""
        found = []
        for every in (4, 2, 1):
            now, never, both = self._rounded(lines[::every])
            both = both[:, 4 // every - 1 :: 4 // every]
            hazard = _hazard_of(both / both.sum(axis=0), _LOW)
            found.append(np.append(never, np.log(np.maximum(hazard, _TINY))))
        coarse, fair, fine = found
        fair, fine = fair + (fair - coarse) / 3.0, fine + (fine - fair) / 3.0
        never, *log = fine + (fine - fair) / 15.0
        return now, never, lines[::4], np.append(0.0, np.exp(log))

    def _rounded(
        self, lines, later: Optional[float] = None
    ) -> Tuple[float, float, np.ndarray]:
        """The chance that it fails at 0, that it never does, and that it has
        failed after 0 by each of the ``lines`` but the first, and that it
        fails later (rows), with every end shared between the lines either
        side of it (:meth:`_ending`)."""
        # Every place at which a unit may end: 0, just after it, each of the
        # lines, any time after the last, and never.
        edges = np.concatenate(([0.0], lines, [np.inf]))
        at, places = edges[:-1], len(edges) + 1
        spares, on = len(self._works), np.arange(len(at))
        state, failed = np.ones(()), np.zeros(places)
        for i in range(self._k):
            ends = np.zeros(places)
            ends[:-1] = self._ending(i, at[:1], edges, later)[0]
            ends[0] += self._lives[i].now
            ends[-1] = self._never[i]
            state = _joined(state, ends, spares + 1)
        for m, (s, p) in enumerate(zip(self._works, self._starts), 1):
            i = self._k + m - 1
            life, never = self._lives[i], self._never[i]
            alive, passed = np.ones(len(at)), np.zeros(len(at))
            at_once = np.full(len(at), life.now)
            if self._dormancy > 0.0:
                # (Called on after 0, one dead on arrival has died waiting.)
                by, left = life.ever * life.at(self._dormancy * at[1:])
                alive[1:], passed[1:] = left + never, life.now + by
                at_once[1:] = 0.0
            move = np.zeros((places, places))
            move[:-2, :-1] = s * p * self._ending(i, at, edges, later)
            # The next is called on at once.
            move[on, on] += passed + s * ((1.0 - p) * alive + p * at_once)
            move[:-1, -1] = s * p * never
            move[-2, -2], move[-1, -1] = 1.0 - s * p * never, 1.0
            failed[:-2] += _first_of(state)[:-2] * alive * (1.0 - s)
            state = _in_order(
                np.tensordot(state, move, (0, 0)), spares + 1 - m
            )
        failed += _first_of(state)
        # Of what is shared between two lines, half is before each: of the
        # chance at a line, that is as the cells either side of it are wide.
        some, wide = failed[1:-1], np.diff(lines)
        before = (
            np.append(wide[:-1] / (wide[:-1] + wide[1:]), 0.5)
            if later is None
            else later
        )
        by = np.cumsum(some)[:-2] + before * some[1:-1]
        after = np.cumsum(some[::-1])[::-1][2:] + (1.0 - before) * some[1:-1]
        return failed[0], failed[-1], np.stack((by, after))

    def _ending(self, i: int, called, edges, later) -> np.ndarray:
        """The chances that the ``i``-th unit, if it runs from each of the
        times ``called`` (rows), ends at each of the ``edges``, after that:
        one that ends between two of them is shared between the two, so that
        the mean time is as it was, or put at the later of them (``later`` is
        1) or the earlier (0)."""
        # (Only the upper triangle is asked for: none ends before.)
        rows, columns = np.triu_indices(len(called), 0, len(edges))
        read = np.zeros((4, len(called), len(edges)))
        ages = edges[columns] - (1.0 - self._dormancy) * called[rows]
        read[:, rows, columns] = self._read[i](ages)
        by, left, by_area, left_area = read
        early = by[:, 1:] < left[:, 1:]
        ends = np.where(early, np.diff(by), -np.diff(left))
        ends = np.triu(np.maximum(ends, 0.0))
        if later is None:
            # The mean chance, over the cell, that it has ended since the
            # cell began.
            with np.errstate(divide="ignore", invalid="ignore"):
                mean = np.where(
                    early,
                    np.diff(by_area) / np.diff(edges) - by[:, :-1],
                    left[:, :-1] + np.diff(left_area) / np.diff(edges),
                )
                later = 1.0 - np.clip(mean / ends, 0.0, 1.0)
            later = np.where(np.isfinite(later), later, 0.5)
            later[:, -1] = 1.0
        out = np.zeros((len(called), len(edges)))
        out[:, 1:] = later * ends
        out[:, :-1] += (1.0 - later) * ends
        return out


class _Areas:
    """The chances that a life ends after 0 by an age, and later, and the
    areas under the first up to that age and under the second from it on (so
    that each keeps its digits where it is small): read from a table close
    enough that a cubic through their values and slopes gives them."""

    def __init__(self, life: Tabulated):
        self._life = life
        u = _between(np.log(life.times[life.times > 0.0]))
        u = np.concatenate((u[0] - np.arange(80.0, 0.0, -0.25), u))
        u = u[np.append(True, np.diff(u) > 1e-9)]
        # Over a cell, neither chance is to change by much of itself.
        logs = np.log(np.maximum(self._chances(np.exp(u)), _STOP))
        cells = np.abs(np.diff(logs)).max(axis=0) / _CHANGE
        many = np.maximum(np.ceil(cells), 1.0)
        along = np.append(0.0, np.cumsum(many))
        u = np.interp(np.arange(along[-1] + 1.0), along, u)
        x = np.append(0.0, np.exp(u))
        points, weights = np.polynomial.legendre.leggauss(6)
        wide = np.diff(x)
        inner = x[:-1, None] + wide[:, None] * (1.0 + points) / 2.0
        parts = self._chances(inner) @ weights * wide / 2.0
        self._x, self._slopes = x, self._chances(x)
        self._slopes[1] *= -1.0
        self._areas = np.zeros((2, len(x)))
        self._areas[0, 1:] = np.cumsum(parts[0])
        self._areas[1, :-1] = np.cumsum(parts[1, ::-1])[::-1]

    def _chances(self, age) -> np.ndarray:
        return self._life.ever * self._life.at(age)

    def __call__(self, age) -> np.ndarray:
        x, areas, slopes = self._x, self._areas, self._slopes
        within = np.minimum(age, x[-1])
        i = np.searchsorted(x[1:-1], within, side="right")
        wide = x[i + 1] - x[i]
        z = (within - x[i]) / wide
        rise = areas[:, i + 1] - areas[:, i]
        first, last = wide * slopes[:, i], wide * slopes[:, i + 1]
        bend = 3.0 * rise - 2.0 * first - last
        curl = first + last - 2.0 * rise
        area = areas[:, i] + z * (first + z * (bend + z * curl))
        # (No more ends after the table's: that is all of them, or none.)
        with np.errstate(invalid="ignore"):  # (none, for ever)
            area[0] += slopes[0, -1] * (age - within)
        return np.concatenate((self._chances(age), area))


def _across(times, hazard, little=_FIRST) -> Callable:
    """Reads the chances of having failed, and not, that a cumulative
    ``hazard`` at some ``times`` makes: in the log of the time, or of a
    little more, that of the hazard, or of a ``little`` more, is smooth from
    0 on."""
    u = np.log(times + times[1])
    kept = make_interp_spline(u, np.log1p(hazard / little), k=5)

    def read(t):
        log = kept(np.minimum(np.log(t + times[1]), u[-1]))
        return _both(little * np.maximum(np.expm1(log), 0.0))

    return read


def _reached(t, chances) -> float:
    """The first of the times ``t`` by which something has any chance worth
    following of having happened."""
    by = chances[0] / chances.sum(axis=0)
    return t[np.argmax((by > _START) & (t > 0.0))]


def _placed(t, chances, soon, least=_START):
    """The times ``t`` that are not long before ``soon``, from 0, and how
    many steps it is to each from there (:meth:`RoundedEndsSurvival._placing`),
    given the ``chances`` at them that each of several things has happened,
    and that it has not; what is ``least`` of the cumulative hazard that each
    makes is not followed."""
    t = np.append(0.0, t[t > soon / 100.0])
    chances = [both[:, 1 - len(t) :] for both in chances]
    u = np.log(t + soon)
    steps = np.diff(u) / 4.0
    for both, none in zip(chances, np.broadcast_to(least, len(chances))):
        hazard = np.append(0.0, _hazard_of(both / both.sum(axis=0), _STOP))
        log = np.log(np.maximum(hazard, none))
        steps = np.maximum.reduce((steps, np.diff(log), np.diff(hazard)))
    # Nor is a step much longer than those either side of it.
    long = np.diff(u) / steps
    for way in (1, -1):
        far = way * u[1:] / 4.0
        long = np.minimum.accumulate((long - far)[::way])[::way] + far
    return t, np.append(0.0, np.cumsum(np.diff(u) / long)), soon


def _first_of(state) -> np.ndarray:
    """The chances of the first of several ends."""
    return state.sum(axis=tuple(range(1, state.ndim)))


def _joined(state, ends, most: int) -> np.ndarray:
    """The chances of the first ``most`` of several ends in order, given
    those of all but one, as many at most, and of that one on its own."""
    if state.ndim < most:
        return _in_order(np.multiply.outer(state, ends), most)
    # As many as are followed already: the new one comes after them all, and
    # is left out, or the last of them is, that it comes with or before.
    beyond = np.append(np.cumsum(ends[:0:-1])[::-1], 0.0)
    after = np.cumsum(state[..., ::-1], axis=-1)[..., ::-1]
    others = np.multiply.outer(state.sum(axis=-1), ends)
    return state * beyond + _in_order(others, most, after * ends)


def _in_order(state, most: int, last=None) -> np.ndarray:
    """The chances of the first ``most`` of several ends in order, given
    those of all but one in order and that one (the last axis): ``last``,
    where it is the last of them, if given."""
    axes, at = state.ndim, np.arange(state.shape[-1])
    out = np.zeros_like(state)
    for i in range(axes):
        if i == axes - 1 and last is not None:
            state = last
        # It comes after any before it, and with or before any after.
        ends = np.ix_(*[at] * axes)
        placed = np.ones((1,) * axes, dtype=bool)
        if i > 0:
            placed = placed & (ends[i - 1] < ends[i])
        if i < axes - 1:
            placed = placed & (ends[i] <= ends[i + 1])
        np.add(out, np.moveaxis(state, -1, i), out=out, where=placed)
    return out if axes <= most else out.sum(axis=-1)
