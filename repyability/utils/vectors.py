"""Vector arithmetic: products that keep off threaded BLAS, matrices that
scipy can factorise after a fork, and running totals that keep their digits.

OpenBLAS splits a dot product of more than about 10,000 terms across its
threads, which costs milliseconds a call (thousands of times one thread's
microseconds) while the threads wake, the more so on a busy machine. A loop
of such products, as the renewal sums make, then runs hundreds of times
slower. ``dot`` sums the products in numpy's own loop instead, about as
fast as one thread of BLAS at any length. ``np.convolve`` is such a loop too,
which ``convolved`` keeps to shorter products."""

import numpy as np


def dot(a, b) -> float:
    """``a @ b`` for two vectors of one length, off BLAS (see the module
    docstring)."""
    return float(np.einsum("i,i->", a, b))


#: The longest products ``convolved`` makes, which one thread sums.
_PIECE = 8_192


def convolved(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``np.convolve(a, b)``, each term the sum of its own products, off
    threaded BLAS: ``b`` in pieces that it leaves to one thread."""
    out = np.zeros(len(a) + len(b) - 1)
    for first in range(0, len(b), _PIECE):
        part = np.convolve(a, b[first : first + _PIECE])
        out[first : first + len(part)] += part
    return out


def to_factorise(matrix: np.ndarray) -> np.ndarray:
    """``matrix``, for scipy to factorise it (``lu_factor``, ``inv``,
    ``solve``), with OpenBLAS's threads running, without which that may never
    come back.

    A fork stops them, in the process that forks and in the new one, and the
    next call to use them starts them again. In the OpenBLAS of scipy 1.16.2
    to 1.17.1 (the newest for Python 3.11), a factorisation that is that call
    waits for ever, for a lock that it holds itself (scipy/scipy#23686,
    OpenMathLib/OpenBLAS#5520). Any other call starts them as it should: a
    product large enough to be split goes first, before a matrix large enough
    to be."""
    from scipy.linalg import blas

    if matrix.size >= 40_000:
        block = np.ones((128, 128))
        blas.dgemm(1.0, block, block)
    return matrix


#: Running totals within this share of themselves (some 2,000 last bits) are
#: one: a week of 40 hours reaches 40 as it ends, however its hours round, and
#: not as the next one starts.
ROUNDED = 2.0**-41
#: Times up to ``t * WITHIN`` are at the instant ``t`` (a time ``t`` is at the
#: instant of any from ``t / WITHIN`` on).
WITHIN = 1.0 + ROUNDED


#: How far, as a share of itself, a window's end is taken before an instant
#: whose dates are not known, and a time on to a date just after it: past the
#: last digits that a date worked out in a few steps can be out by (some 60
#: last bits), and no further, as a value just after a unit can first fail, or
#: is tested, is small, and a longer step would take its digits.
_SHORT = 2.0**-47


def just_before(ends):
    """``ends``, of windows, just before the instants that they are at."""
    return ends * (1.0 - _SHORT)


def outside(ends: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """``ends``, of windows, as what falls before each is counted to: one a
    rounding after one of ``dates`` (the first, of several at an instant) is
    at it, so that what happens then is outside the window. Any other is as
    it is, to its last digit: nothing runs between it and what was asked."""
    dates = np.append(np.sort(dates), np.inf)
    first = dates[np.searchsorted(dates, ends / WITHIN, side="left")]
    return np.where(ends > 0.0, np.minimum(ends, first), ends)


def just_after(times):
    """``times``, of events, as each is placed among windows' ends: past
    the instant that it is at, so that one at a window's end is in the next,
    whichever side of it its own time rounds to."""
    return times * WITHIN


def on_dates(times: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """``times`` as the values there are read: one a rounding before one of
    ``dates`` is at it, once what happens then has. Any other is as it is,
    to its last digit. (A date worked out in two ways may be two of
    ``dates``, a few last bits apart: what happens then has at the later.)"""
    dates = np.append(np.sort(dates), np.inf)
    after = dates[np.searchsorted(dates, times, side="left")]
    again = np.searchsorted(dates, after * (1.0 + _SHORT), side="right") - 1
    return np.where(after <= times * (1.0 + _SHORT), dates[again], times)


def since_dates(times: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """How long after each of ``dates`` each of ``times`` is: no time, for one
    a rounding either side of it."""
    since = times - dates
    return np.where(np.abs(since) <= _SHORT * np.abs(times), 0.0, since)


def running(steps: np.ndarray) -> np.ndarray:
    """The running totals of ``steps`` (along their last axis), each to about
    its own rounding: a plain running sum drifts with the steps in it, so what
    each addition loses, which is known exactly, is added back."""
    total = np.cumsum(steps, axis=-1)
    before = np.zeros_like(total)
    before[..., 1:] = total[..., :-1]
    added = total - before
    lost = (before - (total - added)) + (steps - added)
    return total + np.cumsum(lost, axis=-1)
