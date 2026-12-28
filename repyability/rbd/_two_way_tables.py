"""Lives that take tables in two times: units that share a load (#139), and
two units running with cold spares that differ (#135).

Between two failures the time alone does not say what comes next: an age does
too, or how much longer a unit still runs. So the chance that the arrangement
has failed, and the chance that it has not, are kept against two times, and
each table is worked out from that of one failure later, an integral at each
of its points. Every integral is a sum of positive terms, so that neither
chance is ever one less the other. What a table keeps is the log of the
cumulative hazard that the two chances make, which is smooth however small
either is, and splines read it between the points.

The points are spaced by the cumulative hazards of the units' own lives, on
which one kind of life looks much as another, and the step between them is
made smaller until the answers at two steps agree (:class:`TwoWaySurvival`).
An arrangement whose answers do not come to agree warns.
"""

import functools
from typing import Callable, List, Sequence, Tuple

import numpy as np
from scipy.interpolate import RectBivariateSpline, make_interp_spline
from scipy.special import expit
from scipy.stats import binom

from ._block_replacement import _values
from ._dependent_lifetimes import InTurnSurvival, TabulatedLife, _cdf
from ._mean_lifetime import model_breaks
from ._model_utils import dead_apart
from ._tabulated import Tabulated, never_ends, tabulated_life

#: How close the answers at two steps must come for the finer to be kept: it
#: is many times closer still, as the error falls with the sixth power of the
#: step.
_WITHIN = 3e-4
#: What is nothing beside a chance that is to be right to ``_WITHIN``.
_NOTHING = 5e-15
#: The least chance that a life has ended that is followed.
_FIRST = 1e-14
#: The least chance that a life lasts that is followed, one so small that
#: its log need only be smooth, and what stands for none.
_LEAST, _LOW, _TINY = 1e-20, 1e-30, 1e-300
#: The points of each cell of an integral (Gauss-Legendre).
_POINTS, _WEIGHTS = np.polynomial.legendre.leggauss(6)


class TwoWaySurvival(TabulatedLife):
    """A lifetime worked out through tables in two times, at one step after
    another until two agree.

    A subclass gives ``_steps``, and ``_at_step``, which works it out."""

    _steps: Tuple[float, ...]
    #: What the tables add to a cumulative hazard, so that its log is smooth
    #: where it is next to nothing.
    _little = 0.0
    #: How close the answers at two steps must come.
    _within = _WITHIN

    def _at_step(self, step: float) -> Tuple[Callable, np.ndarray]:
        """The chances, for an array of times, that it ends at 0, that it
        does after that by each and that it does not (a row each), and the
        times they were worked out at."""
        raise NotImplementedError

    @property
    def _breaks(self) -> np.ndarray:
        """The times at which its distribution may jump or bend."""
        return np.zeros(1)

    @property
    def _rests_on(self) -> List[Tabulated]:
        """The tables it is worked out from."""
        return []

    def _ends(self) -> Tabulated:
        never, agreed = self.never_fails, False
        kept, times = self._at_step(self._steps[0])
        for step in self._steps[1:]:
            before, (kept, times) = kept, self._at_step(step)
            new, old = kept(times), before(times)
            agreed = bool(
                np.all(np.abs(new - old) <= self._within * new + _NOTHING)
                and np.all(np.abs(new.sum(axis=0) - 1.0) <= _WITHIN)
                # Nothing that ends is left at the last of the times.
                and new[2, -1] - never <= _WITHIN * never + _NOTHING
            )
            if agreed:
                break
        life = Tabulated(
            lambda t: kept(t) - np.array([[0.0], [0.0], [never]]),
            self._breaks,
            times[times > 0.0][0],
            times[-1],
            1.0 - never,
            (_WITHIN * self._little, _WITHIN * never),
            agreed,
        )
        life.settled &= agreed and all(x.settled for x in self._rests_on)
        return life


def _hazard_of(chances, least: float = _TINY) -> np.ndarray:
    """The cumulative hazard that two ``chances`` make, that something has
    happened and that it has not, to the digits of the smaller; a chance
    that it has not under ``least`` is taken as that."""
    by, later = chances
    early = -np.log1p(-np.minimum(by, 0.5))
    return np.where(by < 0.5, early, -np.log(np.maximum(later, least)))


def _both(hazard) -> np.ndarray:
    """The two chances that a cumulative hazard makes."""
    return np.stack((-np.expm1(-hazard), np.exp(-hazard)))


def _count(length: float, step: float) -> int:
    """The ends of enough steps to cover a ``length``."""
    return int(np.ceil(length / step)) + 1


class LoadSharingSurvival(TwoWaySurvival):
    """Numerical lifetime distribution of ``n`` identical units sharing a
    load, ``k`` of which must survive.

    The survivors are all of one age on the clock of their life, and the
    clock runs at one rate while ``i`` of them have failed and at another
    once one more has. So the units fail in the order of their own lives.
    Say the ``i``-th failure came at the age ``v``, and that the others will
    be of age ``x`` by the time ``t`` if no more fail. The next failure
    comes at some age ``u`` between the two, the first of the survivors' of
    age ``v``; from there they age at another rate, and come to the age
    ``y`` by ``t``. So the chance that the group has failed by ``t``, given
    ``v`` and ``x``, is an integral over ``u`` of the same chance after one
    failure more, given ``u`` and ``y``. After the last failure the group
    can take, ``k`` units of age ``u`` must all come to the age ``y``.

    The two times are the ages ``v`` and ``x``, through the cumulative
    hazards ``a`` and ``b`` that a unit has come to at them: a table's lines
    are of the log of ``b``, and its places on them of the log of ``a / (b -
    a)``. The integrals along a line are worked out a cell at a time from
    ``x`` back to ``v``, one of them from the next.

    Parameters
    ----------
    life : surpyval model
        The life of a unit on the clock it ages by.
    rates : sequence of float
        The rate at which that clock runs once 0, 1, ... units have failed.
    n, k : int
        The units, and how many of them must survive.
    """

    how = "a numerical integral over the ages at which its units fail"
    never_fails = 0.0
    _steps = (0.5, 0.35, 0.25, 0.18, 0.125)
    #: The cumulative hazard of the last line, long before which no group of
    #: units that age faster has any chance left; how many times more it may
    #: be for units that age more slowly (its log); and the last place, where
    #: ``b - a`` is nothing beside ``a``.
    _last, _more, _near = 250.0, 60.0, 12.0

    def __init__(self, life, rates: Sequence[float], n: int, k: int):
        (self._unit, dead), self._n, self._k = dead_apart(life), n, k
        self._rates = np.asarray(rates, dtype=float)[: n - k + 1]
        # Of the units told apart from those, some may still end by 0.
        self._gone = float(_cdf(self._unit, np.zeros(1))[0])
        self._dead = dead + (1.0 - dead) * self._gone

    @property
    def _breaks(self) -> np.ndarray:
        return np.append(0.0, model_breaks(self._unit) / self._rates[0])

    def _at_step(self, step: float) -> Tuple[Callable, np.ndarray]:
        lines, ages = self._lines(step)
        stages = self._stages(step, lines, ages)
        # Over the number of units dead at once.
        dead = binom.pmf(np.arange(self._n + 1), self._n, self._dead)

        def chances(t):
            out = np.zeros((3, len(t)))
            out[0] = dead[len(stages) :].sum()
            for chance, rate, group in zip(dead, self._rates, stages):
                out[1:] += chance * _both(group(0.0, self._hazard(rate * t)))
            return out

        return chances, ages / self._rates[0]

    def _hazard(self, age) -> np.ndarray:
        """The cumulative hazard of a unit alive at 0 by an ``age``."""
        flat, gone = np.ravel(age), self._gone
        with np.errstate(all="ignore"):
            fails = (_cdf(self._unit, flat) - gone) / (1.0 - gone)
            late = _values(self._unit.Hf, flat) + np.log1p(-gone)
        early = -np.log1p(-np.minimum(fails, 0.5))
        return np.where(fails < 0.5, early, late).reshape(np.shape(age))

    def _aged(self, hazard) -> np.ndarray:
        """The age by which a unit alive at 0 comes to a ``hazard``."""
        flat, gone = np.ravel(hazard), self._gone
        age, early = np.empty(flat.shape), flat < 0.5
        fails = gone - (1.0 - gone) * np.expm1(-flat[early])
        lasts = (1.0 - gone) * np.exp(-flat[~early])
        with np.errstate(all="ignore"):
            age[early] = _values(self._unit.qf, fails)
            age[~early] = _values(self._unit.isf, lasts)
        return age.reshape(np.shape(hazard))

    def _lines(self, step: float) -> Tuple[np.ndarray, np.ndarray]:
        """The grid's lines, and the age ``x`` of each."""
        rates = self._rates
        # Were they all to age at the fastest rate, the group would not have
        # failed before the first line. (Nor, before a billionth of the
        # chance that a unit is dead at once, would more than those have.)
        # Nor would the first of its units to fail.
        first = max(_LEAST ** (1.0 / len(rates)), 1e-9 * self._dead)
        youngest = self._aged(np.array([first])) * rates[0] / rates.max()
        first = max(self._hazard(youngest)[0], _LEAST / self._n)
        first = np.log(first)
        last = np.log(self._last / self._k)
        oldest = float(self._aged(np.exp(last)))
        # Survivors that age more slowly outlive that age.
        slower = max(rate / rates[i:].min() for i, rate in enumerate(rates))
        if slower > 1.0:
            oldest *= slower
            last = min(np.log(self._hazard(oldest)), last + self._more)
        lines = np.linspace(first, last, _count(last - first, step))
        ages = self._aged(np.exp(lines))
        # A chance of lasting too small for a float has no quantile.
        far = np.exp(lines) > 500.0
        low, high = np.full((2, far.sum()), oldest)
        low = low / slower
        for _ in range(60):
            middle = np.sqrt(low * high)
            under = np.log(self._hazard(middle)) < lines[far]
            low = np.where(under, middle, low)
            high = np.where(under, high, middle)
        ages[far] = high
        return lines, ages

    def _stages(self, step: float, lines, ages) -> List[Callable]:
        """For each number of failures that the group can take, its own
        cumulative hazard from the age at which the last of them came to the
        age that the survivors come to, given the unit's at the two."""
        b, x = np.exp(lines)[:, None], ages[:, None]
        # Down to an age by which no unit fails, on every line.
        first = min(lines[0] - lines[-1], -25.0) - 1.0
        count = _count(self._near - first, step)
        places = np.linspace(first, self._near, count)
        ahead = b * expit(-places)
        # The points of each cell of ages, and how the chance that the next
        # failure is in the cell is shared among them (but for the survivors'
        # chance of coming to each from the first of them).
        width = places[1] - places[0]
        at = places[:-1, None] + width * (1.0 + _POINTS) / 2.0
        share = expit(at) * expit(-at) * _WEIGHTS
        a, left = b * expit(at.ravel()), b * expit(-at.ravel())
        cells = (len(lines), *at.shape)
        since = left.reshape(cells)[..., :1] - left.reshape(cells)
        u = np.minimum(self._aged(a), x)

        stages: List[Callable] = [
            lambda a, b: self._k * np.maximum(b - a, 0.0)
        ]
        near, last = float(self._k), len(self._rates) - 1
        for i in range(last - 1, -1, -1):
            alive, failures = self._n - i, last - i + 1
            faster = self._rates[i + 1] / self._rates[i]
            y = u + (x - u) * faster
            then = _both(stages[0](a, self._hazard(y)).reshape(cells))
            chance = share * np.exp(-alive * since)
            fails = -np.expm1(alive * np.diff(ahead))
            chance *= (fails / chance.sum(axis=2))[..., None]
            cell = (chance * then).sum(axis=3)
            # From the last place, where only the failures' order and the
            # rates count, back to each of the others.
            near *= alive * faster ** (failures - 1) / failures
            both = np.empty((2, *ahead.shape))
            both[0, :, -1] = np.minimum(near * ahead[:, -1] ** failures, 1.0)
            both[1, :, -1] = 1.0 - both[0, :, -1]
            for j in range(len(places) - 2, -1, -1):
                both[:, :, j] = cell[:, :, j]
                both[:, :, j] += (1.0 - fails[:, j]) * both[:, :, j + 1]
            kept = np.log(_hazard_of(both)) - failures * np.log(ahead)
            stages.insert(0, _Stage(lines, places, kept, failures))
        return stages


class _Stage:
    """A group's cumulative hazard from one age of its units to another, given
    a unit's at the two, ``failures`` from the second of which it ends: read
    from its log on a grid, less that of the unit's between the two for each
    of the failures (``kept``)."""

    def __init__(self, lines, places, kept, failures: int):
        self._read = RectBivariateSpline(lines, places, kept, kx=5, ky=5)
        self._lines, self._places = lines[[0, -1]], places[[0, -1]]
        self._failures = failures

    def __call__(self, a, b) -> np.ndarray:
        with np.errstate(divide="ignore"):
            line, ahead = np.log(b), np.log(np.maximum(b - a, _TINY))
            place = np.log(a) - ahead
        # Past the last line it rises as the unit's does.
        past = np.maximum(line - self._lines[1], 0.0)
        kept = self._read.ev(
            np.clip(line, *self._lines), np.clip(place, *self._places)
        )
        with np.errstate(over="ignore", invalid="ignore"):
            log = kept + self._failures * ahead - (self._failures - 1) * past
        return np.exp(np.where(np.isfinite(past), log, np.inf))


class ColdPairSurvival(TwoWaySurvival):
    """Numerical lifetime distribution of cold standby with two units
    running, whose spares differ.

    Which spare goes where depends on the order of the failures, so the two
    places cannot be taken one at a time. But when a spare is called on, all
    that matters of the unit still running is how much longer it runs, say
    ``r``. Ask whether the arrangement works at ``e`` after that. If the
    spare's own life ``x`` is under ``r``, it fails first: the next is called
    on with ``r - x`` left to the other, and ``e`` after that as before. If
    not, the other does: the next is called on with ``x - r`` left to the
    spare, and what is left of ``e`` after that. So each spare's chances are
    an integral over its life of the next one's, and those of the last are
    known. A spare that outlasts the time asked about leaves those after it
    to run one after another beside it (:class:`InTurnSurvival`). The second
    unit is called on at 0, with the whole life of the first left to the
    other.

    A unit that is dead on arrival comes to the same as one that does not
    start: the next is called on. So those that run from 0 on are the first
    two that begin, whichever they are, and what fails at 0, with fewer than
    two, is kept apart from what fails after it.

    Parameters
    ----------
    models : sequence of lifetime models
        The units, the two that start first.
    switching, starting : sequence of float
        For each spare, the chances that its switch works and that it
        starts.
    """

    how = "a numerical integral over its units' lives, two at a time"

    def __init__(
        self,
        models: Sequence,
        switching: Sequence[float],
        starting: Sequence[float],
    ):
        self.models = list(models)
        self._works = [1.0, 1.0, *switching]
        self._starting = [1.0, 1.0, *starting]

    @functools.cached_property
    def _begins(self) -> List[float]:
        """The chance that each unit starts and is not dead on arrival: one
        that is comes to the same as one that does not start."""
        lives = [tabulated_life(model) for model in self.models]
        return [p * (1.0 - x.now) for p, x in zip(self._starting, lives)]

    @functools.cached_property
    def _lives(self) -> List[Tabulated]:
        """The lives of the units that begin so."""
        return [tabulated_life(model).after_0() for model in self.models]

    @functools.cached_property
    def _never(self) -> List[float]:
        """The chance that each of those never ends."""
        return [never_ends(life) for life in self._lives]

    @functools.cached_property
    def _in_turn(self) -> List[InTurnSurvival]:
        """For each unit, how long it, once it has begun, and those after it
        last one after another."""
        return [
            InTurnSurvival(
                [life, *self.models[i:]], self._works[i:], self._starting[i:]
            )
            for i, life in enumerate(self._lives, 1)
        ]

    @property
    def _rests_on(self) -> List[Tabulated]:
        return [group._worked_out for group in self._in_turn]

    @functools.cached_property
    def _first_two(self) -> Tuple[float, List[Tuple[float, int, int]]]:
        """The chance that it fails at 0, and that of each two units being
        those that run from then on: the ones before the second of them did
        not begin."""
        failed, two = 0.0, []
        # The chances that no unit yet runs, and that one does.
        none, one = 1.0, [0.0] * len(self.models)
        for y, (s, p) in enumerate(zip(self._works, self._begins)):
            failed += (none + sum(one)) * (1.0 - s)
            two += [(chance * s * p, x, y) for x, chance in enumerate(one)]
            one = [chance * s * (1.0 - p) for chance in one]
            none, one[y] = none * s * (1.0 - p), none * s * p
        two = [some for some in two if some[0] > 0.0]
        return failed + none + sum(one), two

    @functools.cached_property
    def never_fails(self) -> float:  # type: ignore[override]
        """The chance that two units that never fail come to run."""
        none, one, two = 1.0, 0.0, 0.0
        for s, p, never in zip(self._works, self._begins, self._never):
            stays = p * never
            none, one, two = (
                none * s * (1.0 - stays),
                one * s * (1.0 - stays) + none * s * stays,
                two + one * s * stays,
            )
        return two

    @functools.cached_property
    def _smooth(self) -> bool:
        """Whether every life is smooth from 0 on. One that starts later, or
        is fixed, bends the tables along lines that no spline follows: they
        are then worked out once, less closely, for an answer good to about
        1e-3 where a chance is not small, and it warns."""
        return all(x.settled and not x.breaks.any() for x in self._lives)

    @property
    def _steps(self) -> Tuple[float, ...]:  # type: ignore[override]
        return (2.0, 1.4, 1.0, 0.7, 0.5) if self._smooth else (1.0,)

    @property
    def _little(self) -> float:  # type: ignore[override]
        return _FIRST if self._smooth else 1e-3

    def _lasts(self, i: int, t) -> np.ndarray:
        """The chance that the ``i``-th unit's life is over ``t``."""
        return self._lives[i].later(t) + self._never[i]

    def _alone(self, i: int, t) -> np.ndarray:
        """The chances that the units from the ``i``-th on, called on one
        after another from now, have failed by ``t``, and that they have
        not."""
        if i == len(self.models):
            return np.stack((np.ones_like(t), np.zeros_like(t)))
        s, p, group = self._works[i], self._begins[i], self._in_turn[i]
        out = s * p * np.stack((group.ff(t), group.sf(t)))
        if p < 1.0:
            out += s * (1.0 - p) * self._alone(i + 1, t)
        out[0] += 1.0 - s
        return out

    @functools.cached_property
    def _pace(self) -> Tuple[np.ndarray, np.ndarray, float]:
        """How closely the tables' lines must lie: times, how far it is to
        each of them from 0, in steps of 1, and the time ``soon`` that is
        nothing beside the units' lives.

        They follow the units' lives, and those of the units from any of
        them on one after another (:func:`_pace_of`), up to when the
        arrangement must have ended. No step is longer than 4 of
        ``log(t + soon)``, nor much longer than the one on either side:
        a spline would not follow lines that came suddenly closer."""
        lives = [*self._lives, *(group.life for group in self._in_turn[1:])]
        u = np.sort(np.concatenate([_between(np.log(x.times)) for x in lives]))
        u = np.concatenate((u[0] - np.arange(14.0, 0.0, -0.1), u))
        t = np.exp(u[np.append(True, np.diff(u) > 1e-6)])
        # Two units run until it ends: their lives together, and those of
        # the units before them, are twice as long at least.
        whole, both = self._in_turn[0], 1.0 if any(self._never) else 2.0
        left = whole.life.later(both * t)
        left = left > max(_LEAST, 1e-5 * whole.never_fails)
        t = t[: np.flatnonzero(left)[-1] + 2]
        paces = [_pace_of(life, t, self._smooth) for life in lives]
        rise = np.maximum.reduce([pace[0] for pace in paces])
        soon = min(pace[1] for pace in paces)
        some = t[1:] > soon / 100.0
        t, rise = np.append(0.0, t[1:][some]), rise[some]
        u = np.log(t + soon)
        long = np.diff(u) / np.maximum(rise * np.diff(t), np.diff(u) / 4.0)
        for way in (1, -1):
            far = way * u[1:] / 4.0
            long = np.minimum.accumulate((long - far)[::way])[::way] + far
        return t, np.append(0.0, np.cumsum(np.diff(u) / long)), soon

    def _spaced(self, step: float) -> np.ndarray:
        """Lines a ``step`` apart, from 0 to long after it has ended."""
        t, along, _ = self._pace
        even = np.linspace(0.0, along[-1], _count(along[-1], step))
        return np.interp(even, along, t)

    def _log(self, t) -> np.ndarray:
        """The log of a time, or a little more: in it the tables are smooth
        from 0 on."""
        return np.log(t + self._pace[2])

    def _at_step(self, step: float) -> Tuple[Callable, np.ndarray]:
        lines, after, begun = self._spaced(step), None, {}
        for i in range(len(self.models) - 2, 0, -1):
            both = self._called(i, after, lines)
            if any(y == i for _, _, y in self._first_two[1]):
                begun[i] = self._tables(lines, both)[1]
            if i > 1:
                both = self._switched(i, both, after, lines)
                after = self._tables(lines, both)
        # The whole is steeper than any one life may be: it is worked out at
        # more times wherever it is not read between two as it is there.
        times, both = lines, self._whole(begun, lines, lines)
        again = np.ones(len(lines) - 1, dtype=bool)
        while again.any() and len(times) < 4 * len(lines):
            u, read = self._log(times), self._across(times, both)
            middle = np.exp((u[1:] + u[:-1]) / 2.0)[again] - self._pace[2]
            new = self._whole(begun, middle, lines)
            off = np.abs(read(middle) - new) > _WITHIN / 10.0 * new + _NOTHING
            order = np.argsort(np.append(times, middle))
            times = np.append(times, middle)[order]
            both = np.append(both, new, axis=1)[:, order]
            # Next, in the halves of the cells where it was not, and in
            # those either side of them.
            far = np.zeros(len(again) + 2, dtype=bool)
            far[1:-1][again] = off.any(axis=0)
            again = np.repeat(far[:-2] | far[1:-1] | far[2:], 1 + again)
        read, failed = self._across(times, both), self._first_two[0]

        def chances(t):
            now = np.full((1, len(t)), failed)
            return np.concatenate((now, (1.0 - failed) * read(t)))

        return chances, times

    def _whole(self, begun, times, lines) -> np.ndarray:
        """The chances that the arrangement has failed by ``times``, and that
        it works, if it does not fail at 0. Those once the second unit has
        begun are read between ``lines`` by ``begun``, for each that may be
        the second."""
        out, two = np.zeros((2, len(times))), self._first_two[1]
        for chance, x, y in two:
            first, others = self._lives[x], self._in_turn[y]
            both = np.stack((others.ff(times), others.sf(times)))
            both *= self._lasts(x, times)
            read = begun.get(y)
            if read is None:  # no spare is left: it fails with the first
                both[0] += first.by(times)
                out += chance * both
                continue
            for at, then in zip(first.where, first.jumps):
                left = np.maximum(times - at, 0.0)
                then = then * read(np.full_like(times, at), left)
                both += np.where(at <= times, then, 0.0)
            for j, end in enumerate(times):
                if end > 0.0:
                    _, u, width = self._half(end, lines)
                    for u, left in ((u, end - u), (end - u, u)):
                        fails = self._density(x, u) * width
                        both[:, j] += read(u, left) @ fails
            out += chance * both
        # (Each integral is off by its own error: shared out so that the two
        # make up one, the hazard does not jump where one becomes the less.)
        return out / np.maximum(out.sum(axis=0), _TINY)

    def _across(self, lines, both) -> Callable:
        """Reads the two chances ``both``, worked out at times ``lines``, or
        at those by whatever else."""
        u, little = self._log(lines), self._little
        log = np.log1p(_hazard_of(both, _LOW) / little)
        kept = make_interp_spline(u, log, k=5 if self._smooth else 3)

        def read(t):
            log = kept(np.minimum(self._log(t), u[-1]))
            return _both(little * np.maximum(np.exp(log) - 1.0, 0.0))

        return read

    def _tables(self, lines, both) -> Tuple[Callable, Callable]:
        """What reads the two chances ``both``, worked out at ``lines`` by
        ``lines``: at times by every line, and at pairs of times."""
        u, little = self._log(lines), self._little
        log = np.log1p(_hazard_of(both, _LOW) / little)
        k = 5 if self._smooth else 3
        kept = RectBivariateSpline(u, u, log, kx=k, ky=k)

        def read(*times):
            r, e = (np.minimum(self._log(t), u[-1]) for t in times)
            log = kept(r, e, grid=False)
            return _both(little * np.maximum(np.exp(log) - 1.0, 0.0))

        return self._across(lines, both), read

    @functools.cached_property
    def _densities(self) -> Tuple[np.ndarray, List[np.ndarray]]:
        """The log of each unit's density, on lines closer than any
        table's."""
        lines = self._spaced(0.02)[1:]
        logs = [np.log(life.density(lines) + _TINY) for life in self._lives]
        return self._log(lines), logs

    def _density(self, i: int, t) -> np.ndarray:
        """The density of the ``i``-th unit's life at ``t``."""
        u, logs = self._densities
        return np.exp(np.interp(self._log(t), u, logs[i], right=-np.inf))

    def _cells(self, ends) -> Tuple[np.ndarray, np.ndarray]:
        """Points to integrate over in the cells between the times ``ends``,
        and what each stands for."""
        ends = self._log(ends)
        low, high = ends[:-1, None], ends[1:, None]
        after = np.exp(low + (high - low) * (1.0 + _POINTS) / 2.0)
        width = after * (high - low) * _WEIGHTS / 2.0
        return np.maximum(after - self._pace[2], 0.0).ravel(), width.ravel()

    def _half(self, end: float, lines) -> Tuple[int, np.ndarray, np.ndarray]:
        """Points of the first half of ``(0, end)`` to integrate over, and
        what each stands for; those of the second are as far from the end.
        They are of cells two lines wide, the same for every end but for the
        last cell of each: how many come before that is given first."""
        ends = lines[::2]
        ends = np.append(ends[ends < 0.49 * end], end / 2.0)
        return ((len(ends) - 2) * len(_POINTS), *self._cells(ends))

    def _called(self, i: int, after, lines) -> np.ndarray:
        """The chances that the arrangement has failed, and that it works, a
        time ``e`` after the unit still running fails (columns), ``r`` from
        when the ``i``-th unit begins (rows). ``after`` reads those of the
        next, from when that is called on (:meth:`_tables`), but for the
        last, after which it has failed."""
        r, e, life = lines[:, None], lines[None, :], self._lives[i]
        out = np.zeros((2, len(lines), len(lines)))
        if after is None:
            out[0] = life.by(r + e)
        else:
            for at, chance in zip(life.where, life.jumps):
                left = r - at
                rest = e + np.minimum(left, 0.0)
                then = after[1](np.abs(left) + 0.0 * e, np.maximum(rest, 0.0))
                out += np.where(rest >= 0.0, chance * then, 0.0)
            # At the points that every end has, once for them all.
            shared, _ = self._cells(lines[::2])
            next_at = after[0](shared)
            later_at = self._density(i, lines + shared[:, None])
            for j, end in enumerate(lines[1:], 1):
                some, near, width = self._half(end, lines)
                far, last = end - near, near[some:]
                # It fails first, x after it was called on, ...
                chance = self._density(i, near) * width
                out[:, j] += np.tensordot(chance, after[0](far), (0, 1))
                chance = self._density(i, far) * width
                for then, points in (
                    (next_at[:, :some], slice(some)),
                    (after[0](last), slice(some, None)),
                ):
                    out[:, j] += np.tensordot(chance[points], then, (0, 1))
                # ... or last, with x left to it when the other does.
                then = after[1](near, far) * width
                out[:, :, j] += then[:, :some] @ later_at[:some]
                density = self._density(i, lines + last[:, None])
                out[:, :, j] += then[:, some:] @ density
                then = after[1](far, near) * width
                out[:, :, j] += then @ self._density(i, lines + far[:, None])
        return out + self._lasts(i, r + e) * self._alone(i + 1, lines)[:, None]

    def _switched(self, i: int, begun, after, lines) -> np.ndarray:
        """The same from when the ``i``-th unit is called on, given those once
        it has ``begun``: its switch may fail, or the next be called on."""
        s, p = self._works[i], self._begins[i]
        lost = np.array([1.0, 0.0])[:, None, None]
        if after is not None and p < 1.0:
            lost = after[0](lines)
        out = s * p * begun + s * (1.0 - p) * lost
        out[0] += 1.0 - s
        return out


def _pace_of(life: Tabulated, t, smooth: bool) -> Tuple[np.ndarray, float]:
    """How many lines a table needs to an hour, before each of the times
    ``t`` but the first, to follow a ``life``, and a time by which it has
    next to no chance of having ended.

    From one line to the next neither the cumulative hazard nor its log
    rises by more than 1, nor by more than 4 of what the hazard rises by at
    any later time: what is left of the life of a unit that has been
    running may be as short as that. Nor is any line further from the next
    than when the life first has a chance of having ended."""
    none, some = (_FIRST, 1e-6) if smooth else (1e-5, 0.1)
    # Since it was seen to start, if it ever ends.
    at_once, never = life.by(np.zeros(1))[0], 1.0 - life.ever
    by, later = life.by(t) - at_once, life.later(t)
    followed = np.flatnonzero(
        (by > max(none, 1e-5 * at_once)) & (later > max(_LEAST, 1e-5 * never))
    )
    if len(followed) < 2:
        return np.zeros(len(t) - 1), np.inf
    first, last = followed[0], followed[-1]
    by, later = by / (by + later), later / (by + later)
    hazard = _hazard_of((by, later), _LEAST)
    rise = np.diff(hazard) / np.diff(t)
    log = np.diff(np.log(np.maximum(hazard, _TINY))) / np.diff(t)
    log[:first] = log[np.argmax(by > some)]
    rise[:first] = log[last:] = rise[last:] = 0.0
    ahead = np.where(later[1:] > 1e-12, rise, 0.0)
    ahead = np.maximum.accumulate(ahead[::-1])[::-1] / 4.0
    return np.maximum.reduce((log, rise, ahead)), min(t[first], 1.0 / log[0])


def _between(values) -> np.ndarray:
    """The ``values``, and 31 more evenly between each two of them."""
    count = len(values)
    at = np.arange(0.0, count - 1.0 + 1e-9, 1.0 / 32.0)
    return np.interp(at, np.arange(count), values)
