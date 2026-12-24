"""The failures of a unit replaced in no time, just after they can first come
again, where its life is guaranteed for a time ``sure``: the ``k``-th cannot
come before ``begin + (k - 1) sure``, ``begin`` being when the first can, and
many may come at once then, faster than a grid sized by the life follows.

So long after that as ``y``, the chance that it has come is ``d_k(y) = (d_1 *
d * ... * d)(y)``, ``d_1`` and ``d`` how the first unit's life and a new one's
go on from where they are guaranteed to: it takes nothing but how those begin.
It is worked out on grids that each have a quarter of the step of the one
before, and takes the place of what the unit's own grid has for it, the same
sum on that grid's step (``AgainSoon``).
"""

from typing import Any, Callable, List, Optional, Tuple

import numpy as np

from repyability.rbd._point_availability import (
    _EARLY_BEND,
    _bend,
    _bends,
    _cells,
    _direct,
    _guaranteed,
    _lattice,
    _read,
    _running,
)

#: The finer grids: so many, each of a step so many times smaller, and of so
#: many steps.
_GRIDS, _RATIO, _STEPS = 24, 4, 1024
#: A ``k``-th failure less likely than this so soon is left as it is.
_LEAST = 1e-9

#: The values and bends (``_read``) of the first, second, ... failures.
_Orders = List[Tuple[np.ndarray, np.ndarray]]


class AgainSoon:
    """What to add to the expected failures that a grid of ``step`` has by
    each time up to ``end``, of a unit whose first failure has the CDF
    ``first`` and can come from ``begin`` on, and whose later units' lives
    have the CDF ``life``, guaranteed for ``sure``, which is on the grid:
    both of the units that are not dead on arrival, of which each comes after
    as many that are as ``odds`` says."""

    def __init__(
        self,
        first: Callable,
        life: Callable,
        begin: float,
        sure: float,
        step: float,
        end: float,
        odds: float,
    ):
        self.begin, self.sure, self.odds = begin, sure, odds
        self.reach = _STEPS * step / _RATIO
        self.most = int(max(end - begin, 0.0) // sure) + 1
        starts = (lambda y: first(begin + y)), (lambda y: life(sure + y))
        self.steps = step / float(_RATIO) ** np.arange(_GRIDS + 1)
        cells = _STEPS // _RATIO
        #: How far into a cell of the unit's own grid the first failures
        #: start (and so the others, a whole number of cells later).
        self.into = max(begin / step - np.floor(begin / step + 1e-6), 0.0)
        self.into *= step
        #: On the unit's own grid, and on each finer one.
        self.orders = [self._own(starts, cells)]
        for h in self.steps[1:]:
            self.orders.append(
                [
                    ((1.0 + odds) * by, (1.0 + odds) * _bends(by, come))
                    for by, come in self._orders(
                        starts, h, _STEPS, len(self.orders[0]) + 1
                    )
                ]
            )

    def _own(self, starts, cells: int) -> _Orders:
        """What the unit's own grid has of each, its dead ones' failures
        spread over its points' hats as ``_grid_curve`` has them."""
        found = []
        for by, come in self._orders(
            starts, self.steps[0], cells, self.most, self.into
        ):
            all_in = by + self.odds * _running(come)
            found.append((all_in, _bends(all_in, (1.0 + self.odds) * come)))
        return found

    @staticmethod
    def _orders(
        starts, h: float, cells: int, most: int, into: float = 0.0
    ) -> _Orders:
        """The second, third, ... failures' chances by each point of a grid
        of ``h``, and as put on them, the first point as long before they can
        come as ``into``."""
        t = h * np.arange(cells + 1)
        before = t - into
        # (Closing in on the start, where they may rise with no bound.)
        splits = h * 0.5 ** np.arange(1, 45)
        come = _lattice(*_cells(starts[0], before, splits))
        new = _lattice(*_cells(starts[1], t, splits))
        lived = np.array(starts[1](t), dtype=float)
        found: _Orders = []
        while len(found) + 1 < most:
            by = _direct(come, lived)
            come = _direct(come, new)
            if not found or by[-1] >= _LEAST:
                found.append((by, come))
            if by[-1] < _LEAST:
                break
        return found

    def _read(self, grid: int, order: int, y: np.ndarray) -> np.ndarray:
        """The chance that the failure ``order`` has come so soon, from one
        of the grids."""
        if order >= len(self.orders[grid]):
            return np.zeros(y.size)
        by, bends = self.orders[grid][order]
        return _read(self.steps[grid] * np.arange(by.size), by, bends, y)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        out = np.zeros(x.shape)
        for order in range(len(self.orders[0])):
            y = x - self.begin - (order + 1) * self.sure
            # (The unit's own grid has some a little before they can come.)
            soon = np.flatnonzero(
                (y > -self.steps[0]) & (y < self.reach - self.into)
            )
            if not soon.size:
                continue
            y = y[soon]
            out[soon] -= self._read(0, order, np.maximum(y + self.into, 0.0))
            # (Only rounding tells it from the time itself, at which none has.)
            can = y > 1e-12 * x[soon]
            soon, y = soon[can], y[can]
            finest = np.log(self.reach / y) / np.log(_RATIO)
            grid = 1 + np.minimum(finest.astype(int), _GRIDS - 1)
            fine = np.zeros(y.size)
            for one in np.unique(grid):
                its = grid == one
                fine[its] = self._read(one, order, y[its])
            out[soon] += fine
        return out


def again_soon(
    first: Any, up_cdf: Callable, up_splits, times: np.ndarray
) -> Optional[Callable]:
    """For a unit whose ``first`` life (``First``) and later ones (their CDF
    ``up_cdf``) go on with no time between them, what gives a grid's curve its
    ``AgainSoon``, ``(curve, start)``: the curve's own times start at
    ``start``. None for a
    life with no guaranteed time, or that begins to fail no faster than the
    grid ``times`` follows."""
    dead = float(up_cdf(np.zeros(1))[0])

    def life(x: np.ndarray) -> np.ndarray:
        """That of the units that are not dead on arrival."""
        return np.maximum(up_cdf(x) - dead, 0.0) / (1.0 - dead)

    sure = _guaranteed(life, up_splits, times)
    if not sure > 0.0:
        return None
    if _bend(lambda y: life(sure + y), float(times[1])) <= _EARLY_BEND:
        return None
    by_0 = float(first.cdf(np.zeros(1))[0])

    def come(x: np.ndarray) -> np.ndarray:
        return np.maximum(first.cdf(x) - by_0, 0.0)

    begin = _guaranteed(come, first.splits, times)

    def follow(curve: Any, start: float) -> None:
        step, end = float(curve.times[1]), float(curve.times[-1])
        apart = sure / step
        if end <= begin - start + sure or abs(apart - round(apart)) > 1e-6:
            return
        curve.unit_events.again_soon = AgainSoon(
            lambda x: come(start + x),
            life,
            begin - start,
            sure,
            step,
            end,
            dead / (1.0 - dead),
        )

    return follow
