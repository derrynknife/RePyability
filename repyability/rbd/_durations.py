"""Durations on a grid of time: the arithmetic of the counts of spares that
follow replacements one after another (``_on_dates``).

Time is split into steps of one length. What happens in it is given by how
much of it falls in each step, taken as spread evenly over the step, and a
duration that follows moves it on by whole steps: by as many as lie between 0
and the cell that the duration falls in, or by one more, in the shares that
keep the duration's mean. Nothing is taken from 1 on the way, so a small
chance keeps its digits. The error falls as the square of the step: halving it
takes three quarters of the error away, and a third of that change again most
of what is left (``refined``).
"""

from typing import Callable, NamedTuple, Optional, Tuple

import numpy as np

from repyability.rbd._common import _cdf
from repyability.rbd._point_availability import _cells, _lattice, knots

#: Next to no chance: replacements are followed one after another until that
#: of any more is below it.
LEAST = 1e-17
#: The most replacements followed.
MAX_COUNT = 2_000
TOO_MANY = (
    f"More than {MAX_COUNT} replacements are likely in the time: count them "
    "by simulation instead."
)
#: A grid is fine enough once no chance moves by more than this share of
#: itself (of ``SEEN``, for one below it) from the one before: what is left of
#: the error is several times less.
CLOSE = 3e-4
SEEN = 1e-11


class Time(NamedTuple):
    """A duration: its CDF, for arrays of times, and quantiles of it to split
    a grid's cells at."""

    cdf: Callable[[np.ndarray], np.ndarray]
    knots: np.ndarray

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.cdf(x)

    def cells(
        self, points: np.ndarray
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """The chance that it is 0; and between each two of ``points``, the
        chance that it falls there, and where its mean is then, from 0 at the
        one to 1 at the other."""
        return _cells(self.cdf, points, self.knots)

    def moves(self, points: np.ndarray) -> np.ndarray:
        """The chances that it moves what is spread evenly over a step of
        ``points`` on by 0, 1, 2, ... steps."""
        return _lattice(*self.cells(points))[:-1]


def time_of(model) -> Time:
    """The duration that ``model`` is a distribution of."""
    return Time(_cdf(model), knots(model))


def moved(rows: np.ndarray, by: np.ndarray) -> np.ndarray:
    """What falls in each step (the last axis of ``rows``) moved on ``by`` 0,
    1, 2, ... steps, each by its chance. What goes past the last step is left
    out."""
    from scipy import fft

    n = rows.shape[-1]
    size = fft.next_fast_len(2 * n - 1, real=True)
    both = fft.rfft(rows, size, axis=-1) * fft.rfft(by[:n], size)
    return fft.irfft(both, size, axis=-1)[..., :n]


def chances(tails: np.ndarray) -> np.ndarray:
    """The chances of 0, 1, 2, ... (along the first axis) from those of 1 or
    more, 2 or more, and so on."""
    one = np.ones((1, *tails.shape[1:]))
    return -np.diff(np.concatenate([one, tails, 0.0 * one]), axis=0)


def in_steps(time: float, every: float, steps: int) -> float:
    """``time`` in steps, ``steps`` of them to ``every``: a whole number where
    it is one but for rounding."""
    x = time * steps / every
    near = round(x)
    return float(near) if abs(x - near) <= 1e-9 * near else x


def fitting(least: int, time: float, every: float) -> int:
    """How many steps to split ``every`` into, so that the shorter of it and
    ``time`` has ``least`` or more, but fewer than twice as many: the number,
    of those, that puts ``time`` nearest to a grid point."""
    tries = np.arange(least, 2 * least) * max(every / time, 1.0)
    tries = np.unique(np.ceil(tries)).astype(int)
    x = np.array([in_steps(time, every, steps) for steps in tries])
    return int(tries[np.argmin(np.round(np.abs(x - np.round(x)), 9))])


def refined(
    on: Callable[[int], np.ndarray], steps: int, most: int
) -> np.ndarray:
    """The chances (along the last axis) that ``on`` gives from a grid, as its
    step goes to 0: from ``steps`` steps, and twice as many each time, until
    they are ``CLOSE`` or the next would be more than ``most``."""
    coarse = on(steps)
    best: Optional[np.ndarray] = None
    while True:
        steps *= 2
        fine = on(steps)
        coarse, fine = _alike(coarse, fine)
        now = np.maximum(fine + (fine - coarse) / 3.0, 0.0)
        if best is not None:
            best, now = _alike(best, now)
            off = np.abs(now - best) / np.maximum(now, SEEN)
            if off.max() <= CLOSE or 2 * steps > most:
                return now
        coarse, best = fine, now


def _alike(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``a`` and ``b`` with zeros after the shorter one's last."""
    size = max(a.shape[-1], b.shape[-1])
    before = [(0, 0)] * (a.ndim - 1)
    a, b = (np.pad(x, [*before, (0, size - x.shape[-1])]) for x in (a, b))
    return a, b
