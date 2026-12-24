"""The failures and planned replacements expected in each of many windows of
a part replaced at an age ``T``: the means alone of what ``_window_cycles``
gives the whole distributions of, for a present value, which asks for
hundreds of windows at once.

**Who is put in when.** The part in now, unless it fails first, is replaced
``tau`` from now, and those its planned replacements put in, one after
another, ``T`` apart: the ``n``-th is put in at ``tau + n T`` with chance
``m p^n`` (``p`` the chance that a new part gets to ``T``, ``m`` that this one
gets to ``tau``). The others are put in at a failure or after one: how many
are expected at each time is a renewal sum, ``U = f / (1 - c)``, of when the
first failure comes, ``f``, and of a new part's cycle, ``c``. That is taken on
a grid that has ``T`` on a point, each time shared between the points either
side so that its mean is kept.

**A window's failures** are those of each part that may be in during it: how
often it is put in, times the chance that it fails at an age it then has. Its
**planned replacements** but those from now are each ``T`` after a part was
put in at a failure, or ``2 T`` with one between, and so on: the failures of
the same window ``T``, ``2 T``, ... before, each times ``p`` as often. Both
are sums of positive terms, so that a window in which hardly any part can
fail has its own digits.

The step is halved until each window asked for at first settles
(``CLOSE``), each value taken from two grids by Richardson's step.
"""

import math
from typing import Dict, Tuple

import numpy as np

from repyability.maintenance._dead_on_arrival import dead_first, working
from repyability.maintenance._decisions import _failed_at, _survival_at
from repyability.maintenance._two_grids import extrapolated
from repyability.maintenance._window_cycles import _common_step, between

#: The step is halved until a window's values change by no more than this
#: share of themselves, or of ``SMALL``.
CLOSE = 1e-4
SMALL = 1e-11
#: The steps that a typical life, an interval or the span has at first, at
#: least, and the most the span has at last.
_STEPS, _MOST = 32, 2**18
#: Two times this share of a step apart are one.
_ONE = 1e-7
#: The ages worked out at once.
_BLOCK = 2_000_000


class AgeMeans:
    """The expected failures and planned replacements of ``part``, ``age``
    old now and replaced at the age ``every``, in the stretches that end at
    given times (``__call__``), those of parts dead on arrival among them but
    for one as it starts. Worked out as closely as the stretches that end at
    ``ends`` need; ``error`` is how far the failures, and the planned
    replacements, by any of those may be out."""

    def __init__(self, part, every: float, age: float, ends: np.ndarray):
        from repyability.rbd._measures import aged, guaranteed
        from repyability.rbd._model_utils import failure_time_scale
        from repyability.rbd._point_availability import knots

        model = part.reliability
        self.model, self._aged = working(model), aged(model)
        self.dead, self.splits = dead_first(model), knots(model)
        self.T, self.age, self.span = every, age, float(ends[-1])
        self.tau = max(every - age, 0.0)
        self.p = float(self.lasts(every))
        # The chances that this one gets to its planned replacement, and that
        # a new one gets to its age, which its own are divided by.
        self.told = float(self.lasts(age)) if self.tau else 1.0
        self.due = self.p / self.told if self.tau else 1.0
        self._grids: Dict[float, Tuple[np.ndarray, np.ndarray]] = {}
        scale = failure_time_scale(model)
        lengths = [x for x in (every, self.span, scale) if math.isfinite(x)]
        times = [self.tau, guaranteed(model)]
        self.step = _common_step(min(lengths) / _STEPS, every, times)
        self.step, last = 0.5 * self.step, self(ends)
        while True:
            self.step *= 0.5
            best = self(ends)
            off = np.abs(best - last)
            if np.all(off <= CLOSE * np.maximum(best, SMALL)):
                break
            if 2.0 * self.span > _MOST * self.step:
                break
            last = best
        self.error = np.abs(np.cumsum(off, axis=1)).max(axis=1)

    def lasts(self, x) -> np.ndarray:
        """The chance that a new part gets to the age ``x``."""
        return _survival_at(self.model, self._aged(x))

    def failed(self, x) -> np.ndarray:
        """The chance that a new part fails by the age ``x``."""
        return _failed_at(self.model, self._aged(x))

    def fails(self, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        """The chance that a new part fails between two ages."""
        return between(
            (self.failed(start), self.lasts(start)),
            (self.failed(end), self.lasts(end)),
        )

    def __call__(self, ends: np.ndarray) -> np.ndarray:
        """The expected failures (first row) and planned replacements in each
        stretch, from now, that ends at one of ``ends``, in order."""
        fine, coarse = (self._on(h, ends) for h in (self.step, 2 * self.step))
        failures, planned = np.maximum(extrapolated(fine, coarse), 0.0)
        # Each part put in follows its dead ones.
        return np.array([failures + self.dead * (failures + planned), planned])

    def _put_in(self, h: float) -> Tuple[np.ndarray, np.ndarray]:
        """How many parts are expected to be put in at each point of a grid
        of ``h``, at a failure or after one; and as many, each ``T``, ``2 T``,
        ... later with the chance that it and those after it get there."""
        from repyability.rbd._point_availability import (
            _cells,
            _convolve,
            _lattice,
            _series_inverse,
        )

        if h in self._grids:
            return self._grids[h]
        n = round(self.T / h)
        size = int(math.ceil(self.span / h)) + 2
        t = h * np.arange(size)

        def failing(age: float, until: float) -> np.ndarray:
            """When a part of ``age`` fails, if it does by ``until``."""
            by = np.append(self.splits - age, until)
            by = by[(by > 0.0) & (by <= until)]
            start = np.full(1, age)

            def cdf(x):
                return self.fails(start, age + np.minimum(x, until))

            return _lattice(*_cells(cdf, t, by))

        new = failing(0.0, self.T)
        first = np.zeros(size)
        if self.tau:
            first = failing(self.age, self.tau) / self.told
        at, weight = self.tau, self.due
        while at < self.span and weight > 0.0:
            low = int(at / h + _ONE)
            share = max(at / h - low, 0.0)
            for k, part in ((low, 1.0 - share), (low + 1, share)):
                first[k:] += weight * part * new[: max(size - k, 0)]
            at, weight = at + self.T, weight * self.p
        # A cycle left out of 1, whose own first term is what fails at once.
        rest = -new
        rest[0] += 1.0
        if n < size:
            rest[n] -= self.p
        put_in = np.maximum(
            _convolve(first, _series_inverse(rest, size), size), 0.0
        )
        later = np.zeros(size)
        for k in range(n, size, n):
            these = slice(k, min(k + n, size))
            before = slice(k - n, these.stop - n)
            later[these] = self.p * (put_in[before] + later[before])
        self._grids[h] = put_in, later
        return put_in, later

    def _on(self, h: float, ends: np.ndarray) -> np.ndarray:
        """The values in each stretch from the grid of ``h``, for parts that
        work as they are put in."""
        ends = np.asarray(ends, dtype=float)
        starts = np.append(0.0, ends[:-1])
        out = np.zeros((2, ends.size))
        near = _ONE * h
        # The part in now: its failures, and what follows from them.
        if self.tau:
            shifts = np.arange(int(self.span // self.T) + 1)
            weight = self.p**shifts / self.told
            lo, hi = (
                np.clip(x[:, None] - shifts * self.T, 0.0, self.tau)
                for x in (starts, ends)
            )
            its = np.where(
                hi > lo, self.fails(self.age + lo, self.age + hi), 0
            )
            out[0] += weight[0] * its[:, 0]
            out[1] += its[:, 1:] @ weight[1:]
        # Those its planned replacements put in.
        n = np.arange(int(max(self.span - self.tau, 0.0) // self.T) + 2)
        at, weight = self.tau + n * self.T, self.due * self.p**n
        lo, hi = (
            np.clip(x[:, None] - at, 0.0, self.T) for x in (starts, ends)
        )
        fails = np.where(hi - lo > near, self.fails(lo, hi), 0.0)
        inside = (at >= starts[:, None] - near) & (at < ends[:, None] - near)
        out[0] += fails @ weight
        out[1] += fails @ (n * weight) + inside @ weight
        # And those put in at a failure or after one.
        put_in, later = self._put_in(h)
        first = np.maximum(np.ceil((starts - self.T) / h - _ONE), 0).astype(
            int
        )
        last = np.minimum(np.ceil(ends / h - _ONE).astype(int), put_in.size)
        many = np.maximum(last - first, 0)
        by = np.append(0, np.cumsum(many))
        i = 0
        while i < ends.size:
            stop = max(
                int(np.searchsorted(by, by[i] + _BLOCK, "right")) - 1, i + 1
            )
            of = np.repeat(np.arange(i, stop), many[i:stop])
            k = np.arange(by[i], by[stop]) - by[of] + first[of]
            lo, hi = (
                np.clip(x[of] - k * h, 0.0, self.T) for x in (starts, ends)
            )
            lo[lo < near] = 0.0
            fails = self.fails(lo, hi)
            for row, weights in zip(out, (put_in, later)):
                row += np.bincount(of, weights[k] * fails, ends.size)
            i = stop
        return out
