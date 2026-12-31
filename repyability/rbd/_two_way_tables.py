"""Lives that take tables in two times: alike units that share a load (#139).

Between two failures the time alone does not say what comes next: the units'
age does too. So the chance that the group has failed, and the chance that it
has not, are kept against two times, and each table is worked out from that of
one failure later, an integral at each of its points. Every integral is a sum
of positive terms, so that neither chance is ever one less the other. What a
table keeps is the log of the cumulative hazard that the two chances make,
which is smooth however small either is, and splines read it between the
points.

The points are spaced by the cumulative hazards of the units' own lives, on
which one kind of life looks much as another, and the step between them is
made smaller until the answers at two steps agree (:class:`TwoWaySurvival`).
An arrangement whose answers do not come to agree warns.
"""

from typing import Callable, List, Sequence, Tuple

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.special import expit
from scipy.stats import binom

from ._block_replacement import _values
from ._dependent_lifetimes import TabulatedLife, _cdf
from ._mean_lifetime import model_breaks
from ._model_utils import dead_apart
from ._tabulated import Tabulated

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

    _steps: tuple
    #: How close the answers at two steps must come.
    _within = _WITHIN
    #: A chance so small that they need not agree on it.
    _nothing = _NOTHING

    def _at_step(self, step) -> Tuple[Callable, np.ndarray]:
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
                np.all(np.abs(new - old) <= self._within * new + self._nothing)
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
            (0.0, _WITHIN * never),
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


def _between(values) -> np.ndarray:
    """The ``values``, and 31 more evenly between each two of them."""
    count = len(values)
    at = np.arange(0.0, count - 1.0 + 1e-9, 1.0 / 32.0)
    return np.interp(at, np.arange(count), values)
