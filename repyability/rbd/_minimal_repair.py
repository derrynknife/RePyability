"""A unit repaired minimally (Kijima's models with ``q = 1``) whose repairs
take time, over time from new.

Its failures come at its life's hazard at the time it has been up, which a
repair leaves as it is. ``_point_availability.minimal_repair_lattice`` gives
its expected failures ``N`` on a grid, right to the square of the step. The
probability that it is down is that of a failure whose repair goes on,

``down(t) = int_0^t (1 - G(u)) dN(t - u)``,

``G`` the repair's distribution. It is integrated as it stands
(``_going_on``), with ``N`` a cubic between two points: a repair may take a
small part of a step, and what matters then is how fast the unit fails just
before ``t``, not over the whole of the step before it.

The grids. A wearing life's failures rise from nothing as a high power of
the time, so that near the first of them no one step is small enough. Until
the life's guaranteed time (its offset) nothing happens; from then on the
unit is followed on grids each of a quarter of the step of the one before,
until one more says what the last does. Each is read up to its own end.

Repairs of a fixed length ``r`` need no grid. The unit has had its ``k +
1``-th failure by ``t`` if it has failed so often in ``t - k r`` of running,
and it is back from it ``r`` later: with ``P(n > k)`` a Poisson
probability at the life's cumulative hazard,

``N(t) = sum_k P(n > k by t - k r)``, and
``down(t) = sum_k P(n > k by t - k r) - P(n > k by t - (k + 1) r)``.
"""

from typing import Dict, List, NamedTuple, Tuple

import numpy as np

from repyability.rbd import _point_availability as _grid
from repyability.rbd._model_utils import has_density, model_mean
from repyability.rbd._standby_cycle import _between, _values, guaranteed

#: A finer grid ends the refining where it says what the last did to
#: ``RTOL`` of itself, or to ``ATOL``; and the most of them.
RTOL, ATOL = 1e-4, 1e-15
GRIDS = 16
#: The most failures of a unit with repairs of a fixed length that are
#: summed one by one: it is followed on grids if it may have more.
MOST_SUMMED = 200


def _fixed(repair) -> float:
    """How long every ``repair`` takes, or nan if they are not all as
    long."""
    if has_density(repair):
        return np.nan
    mean = model_mean(repair)
    about = mean * np.array([1.0 - 1e-12, 1.0 + 1e-12])
    return mean if _values(repair, about, "sf").tolist() == [1, 0] else np.nan


class _Level(NamedTuple):
    """The unit's probability of being ``down`` and its expected
    ``failures`` on a grid of steps of ``step`` from its guaranteed time."""

    step: float
    down: np.ndarray
    failures: np.ndarray

    @property
    def end(self) -> float:
        return self.step * (len(self.down) - 1)


def _going_on(
    failures: np.ndarray, lasts, splits, t: np.ndarray
) -> np.ndarray:
    """The probability that a repair goes on at each point of the grid ``t``
    (see the module's notes), of the expected ``failures`` by each and the
    repairs' survival function ``lasts``."""
    from scipy.interpolate import PchipInterpolator

    step, n = t[1], len(t) - 1

    def left(u):
        """How far into the step it fails in a unit is that failed ``u``
        before a point of the grid."""
        return 1.0 - np.mod(u / step, 1.0)

    # How fast it fails over each step, as a polynomial in that.
    cubics = PchipInterpolator(np.arange(n + 1), failures).c
    convolve = _grid._Spectra(n).convolve
    down = np.zeros(n + 1)
    for power in range(3):
        rate = (power + 1) * cubics[2 - power]
        weight = _grid._cell_integrals(
            lambda u: lasts(u) * left(u) ** power / step, t, splits
        )
        down[1:] += convolve(rate, weight)
    return np.clip(down, 0.0, 1.0)


class TimedMinimalRepair:
    """The unit over ``[0, horizon]`` (see the module's notes, and
    ``_point_availability`` for what a curve gives), its last grid of ``n``
    steps of ``step``. It never settles."""

    period = None
    settle = np.inf

    def __init__(self, life, repair, step: float, n: int):
        self.life, self.repair = life, repair
        self.step, self.horizon = float(step), step * n
        self.wait = min(guaranteed(life), self.horizon)
        self.fixed = _fixed(repair)
        self.splits = _grid.knots(repair)
        most = _grid.cumulative_hazard(life, np.array([self.horizon]))[0]
        # As good as none are more than this many.
        self.most = most + 10.0 * np.sqrt(most) + 20.0
        self.levels: List[_Level] = []  # the finest first
        if self.wait < self.horizon and not self.summed:
            self._follow(step, n)

    @property
    def summed(self) -> bool:
        """Whether its failures are summed one by one."""
        return bool(self.fixed > 0.0) and (
            min(self.most, self.horizon / self.fixed) <= MOST_SUMMED
        )

    def _follow(self, step: float, n: int) -> None:
        n = max(int(np.ceil((self.horizon - self.wait) / step)), 1)
        self.levels = [self._level(step, n)]
        for _ in range(GRIDS):
            step /= _grid._EARLY_RATIO
            n = min(_grid._EARLY_RATIO * n, _grid._EARLY_STEPS)
            x = self.wait + step * np.arange(1, n + 1)
            read = np.array(self._read(x))
            self.levels.insert(0, self._level(step, n))
            values = np.array(self._read(x))
            if np.all(abs(read - values) <= RTOL * values + ATOL):
                break

    def _level(self, step: float, n: int) -> _Level:
        t = step * np.arange(n + 1)
        hazard = _grid.cumulative_hazard(self.life, self.wait + t)
        repairs = _grid._lattice(
            *_grid._cells(
                lambda u: _values(self.repair, u, "ff"), t, self.splits
            )
        )
        _, failures = _grid.minimal_repair_lattice(hazard, repairs)
        down = _going_on(
            failures,
            lambda u: _values(self.repair, u, "sf"),
            self.splits,
            t,
        )
        return _Level(step, down, failures)

    def _read(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Its probability of being down, and its expected failures, at each
        time ``x``."""
        if self.summed:
            return self._sums(x)
        out = np.zeros((2, len(x)))
        since, after = x - self.wait, 0.0
        for k, level in enumerate(self.levels):
            here = since > after
            if k < len(self.levels) - 1:
                here &= since <= level.end
            for row, values in zip(out, level[1:]):
                row[here] = _between(since[here], level.step, values)
            after = level.end
        return out[0], out[1]

    def _sums(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """``_read``, by the sums for repairs of a fixed length."""
        from scipy.special import pdtrc

        down, failures = np.zeros((2, len(x)))
        ran, k = np.array(x, dtype=float), 0
        while k <= self.most and np.any(ran > self.wait):
            failed, back = (
                np.where(
                    at > self.wait,
                    pdtrc(
                        k,
                        _grid.cumulative_hazard(
                            self.life, np.maximum(at, 0.0)
                        ),
                    ),
                    0.0,
                )
                for at in (ran, ran - self.fixed)
            )
            failures += failed
            down += np.maximum(failed - back, 0.0)
            ran, k = ran - self.fixed, k + 1
        return np.minimum(down, 1.0), failures

    def at(self, x: np.ndarray) -> np.ndarray:
        return 1.0 - self.down_at(x)

    def down_at(self, x: np.ndarray) -> np.ndarray:
        """Its probability of being down (in a repair) at each ``x``."""
        x = np.asarray(x, dtype=float)
        return self._read(x.ravel())[0].reshape(x.shape)

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """Its expected failures before each time ``x``, each a repair."""
        x = np.asarray(x, dtype=float)
        return _grid._events(self._read(x.ravel())[1].reshape(x.shape))

    def atoms(self, stop: float) -> _grid.Atoms:
        return _grid.Atoms.none()

    def grids(self) -> list:
        """Its grids (see ``curve_grids``), each from its guaranteed time."""
        if self.wait >= self.horizon:
            return []
        if not self.levels:
            return [(self.step, self.horizon, self.wait)]
        return [
            (each.step, min(self.wait + each.end, self.horizon), self.wait)
            for each in self.levels
        ]

    def breaks(self, start: float, stop: float) -> np.ndarray:
        """Its guaranteed time, the ends of its grids and, as the first
        failures' repairs of a fixed length are over, that time (see
        ``curve_breaks``)."""
        ends = [0.0, self.wait, *(each[1] for each in self.grids())]
        if self.fixed > 0.0:
            ends += [self.wait + self.fixed, self.wait + 2.0 * self.fixed]
        times = np.unique(ends)
        return times[(times >= start) & (times <= stop)]

    def knots(self, start: float, stop: float) -> np.ndarray:
        """Its breaks, and its grids' points."""
        points = [
            np.arange(begins, end, step) for step, end, begins in self.grids()
        ]
        times = np.unique(np.concatenate([self.breaks(start, stop), *points]))
        return times[(times >= start) & (times <= stop)]
