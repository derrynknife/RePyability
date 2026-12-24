"""Vector arithmetic: products that keep off threaded BLAS, and running
totals that keep their digits.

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


#: Running totals within this share of themselves (some 2,000 last bits) are
#: one: a week of 40 hours reaches 40 as it ends, however its hours round, and
#: not as the next one starts.
ROUNDED = 2.0**-41
#: Times up to ``t * WITHIN`` are at the instant ``t`` (a time ``t`` is at the
#: instant of any from ``t / WITHIN`` on).
WITHIN = 1.0 + ROUNDED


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
