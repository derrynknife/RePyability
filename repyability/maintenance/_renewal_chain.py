"""A part renewed at one event after another, which what it meets makes no
renewal process: the chance of every pair of numbers of failures and of
planned renewals in each of a run of windows, and in all of them. A part
inspected at given times (``_inspection_counts``) and one serviced at given
times (``_serviced_counts``) are both one.

**The chain.** The events are in the order they come: each cell of a grid of
time, in which the part in then can fail, and, where there are any, each time
at which it can be renewed as planned. A part put in at event ``d`` is next
renewed at event ``e`` with chance ``links[d, e]``, a later one, or the same
cell (a failure soon after another), and the part in at the start is first
renewed at ``e`` with chance ``first[e]``. The expected number of renewals at
each event is ``w = first + w links``.

**A window's counts.** A window is a run of events. Its first renewal is at
``e`` with chance ``first[e] + sum of w[d] links[d, e]`` over the events
``d`` before the window: a failure if ``e`` is a cell, a planned renewal if
not. From there the chain is followed inside the window with both numbers
kept. With ``v_j[e]`` the chance that its ``n``-th renewal is at ``e`` with
``j`` of the ``n`` planned, the window ends there, with ``n - j`` failures
and ``j`` planned renewals, with chance ``sum of v_j[e] (1 - sum of links[e,
e'])``, ``e'`` the events of the window; and the rest, ``v_j links``, is the
``(n + 1)``-th renewal. It stops when the chance of more is below ``LEAST``.
The whole span is a window of every event. A window's own first renewal
carries all that came before it, so its counts are worked out through every
earlier window, not from a part started afresh.

**Numerically.** Every link is exact but for where in a cell its new parts
are taken, the middle: right to the square of the step. All the windows are
worked out on one grid and on one twice as fine, every chance taken from the
two by Richardson's step, the grid halved until no chance differs between the
two by more than ``TOLERANCE`` (``_two_grids``), or until the next would take
too much work: the links are a number for each pair of events (at most
``WORK`` of ``_two_grids``, some 6,300 events), and the counts take a
multiplication a pair for each number of renewals and each way to split it
(at most ``MOST_WORK``). The precision given says how close the last grid is;
where the first two would pass either, the windows are refused.

**A fleet's parts** of other ages differ in ``first`` alone: they share the
links.
"""

from typing import Callable, Iterator, List, Tuple

import numpy as np

from repyability.maintenance._two_grids import (
    TOLERANCE,
    WORK,
    extrapolated,
    refined,
)
from repyability.maintenance._window_cost import _Counted, windows

#: The most multiplications the counts may take on the last grid, some
#: half a minute's.
MOST_WORK = 1.0e11
#: The numbers of renewals stop when the chance of more is below this: a part
#: that hardly ever fails is expected to fail so seldom, to its own digits.
LEAST = 1e-20


class Chain:
    """The renewals of a part, one in at the start for each row of
    ``first``: a failure at each of the events ``failed`` marks, a planned
    renewal at the others."""

    def __init__(
        self, first: np.ndarray, links: np.ndarray, failed: np.ndarray
    ):
        from scipy.linalg import solve_triangular

        self.first, self.links, self.failed = first, links, failed
        # The expected renewals at each event: w = first + w links.
        rest = -links
        rest[np.diag_indices(failed.size)] += 1.0
        self.expected = solve_triangular(rest, first.T, trans="T").T

    def counts(self, start: int, low: int, high: int) -> np.ndarray:
        """``P[i, j]``: the chance of ``i`` failures and ``j`` planned
        renewals at the events from ``low`` to ``high``, for the
        ``start``-th part in at the start."""
        before = self.expected[start, :low] @ self.links[:low, low:high]
        at = self.first[start, low:high] + before
        links = self.links[low:high, low:high]
        ends = 1.0 - links.sum(axis=1)
        failed = self.failed[low:high]
        # (n, the least j, the chance of each j from it): n renewals.
        rows = [(0, 0, np.array([1.0 - at.sum()]))]
        n, first, v = 1, 0, np.stack([at * failed, at * ~failed])
        while True:
            likely = np.flatnonzero(v.sum(axis=1) >= LEAST)
            if likely.size == 0:
                break
            v = v[likely[0] : likely[-1] + 1]
            first += int(likely[0])
            rows.append((n, first, v @ ends))
            on = v @ links
            v = np.zeros((on.shape[0] + 1, high - low))
            v[:-1] = on * failed
            v[1:] += on * ~failed
            n += 1
        P = np.zeros(
            (
                1 + max(n - j for n, j, _ in rows),
                max(j + chance.size for _, j, chance in rows),
            )
        )
        for n, j, chance in rows:
            P[
                n - np.arange(j, j + chance.size), j + np.arange(chance.size)
            ] = chance
        return P


def counted_chain(
    chain: Callable[[np.ndarray], Tuple[Chain, np.ndarray]],
    steps: np.ndarray,
    times: int,
    renewals: float,
    whole: bool,
    what: str,
) -> Iterator[List[_Counted]]:
    """The counts in each window (and, with ``whole``, in all of them,
    last), for each part in at the start: as ``_window_cost.counted``.

    ``chain(steps)`` is the chain on the grid of ``steps`` cells a piece,
    and how many of its events come before each of the windows' edges;
    ``times`` are the planned renewals there can be, and ``renewals`` the
    most expected of any part. ``what`` names what takes the work, for a
    refusal."""
    # The links are a number for each pair of events; the counts take every
    # number of renewals there can be, and the ways to split it there can
    # be, a multiplication a pair for each.
    each = renewals + 8.0 * renewals**0.5 + 8.0
    if times:
        each **= 1.5

    def work(steps: np.ndarray) -> float:
        pairs = (float(steps.sum()) + times) ** 2
        return pairs * max(1.0, each * WORK / MOST_WORK)

    if work(2 * steps) > WORK:
        raise NotImplementedError(
            f"The chance of each number of failures takes too much work: "
            f"{what}, over which the part is renewed some {renewals:,.3g} "
            "times. Give fewer or shorter windows, a shorter span, or the "
            "task less often; or, in model time, method='simulate'."
        )

    def solve(steps: np.ndarray) -> List[List[np.ndarray]]:
        found, ends = chain(steps)
        return [
            [found.counts(k, low, high) for k in range(len(found.first))]
            for low, high in windows(ends, whole)
        ]

    def close(fine, coarse) -> bool:
        return all(
            _Counted(f, c).precision <= TOLERANCE
            for one, other in zip(fine, coarse)
            for f, c in zip(one, other)
        )

    fine, coarse = refined(solve, steps, close, work)
    for one, other in zip(fine, coarse):
        yield [_richardson(f, c) for f, c in zip(one, other)]


def _richardson(fine: np.ndarray, coarse: np.ndarray) -> _Counted:
    """Each chance by Richardson's step from the two grids. It can go below
    0, by no more than the grids are apart, where a chance is next to none:
    a chance lies in [0, 1], and 0 is then nearer it."""
    fine, coarse = _Counted(fine, coarse).on_both_grids()
    return _Counted(np.maximum(extrapolated(fine, coarse), 0.0), coarse)
