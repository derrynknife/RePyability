"""The long run of a Markov chain of many states, by sweeps over them.

In the long run as much probability flows into each state of a chain as out
of it: with ``Q`` its generator, the distribution ``p`` has ``p Q = 0``. A
factorisation of ``Q`` solves that in one go, but fills in: that of 110,000
states would hold some billions of numbers. Here the states are put in an
order (the repair crews' chain by how many components are down), and a
*sweep* goes through them, giving each what flows in, over the rate at which
it is left, first from the last state to the first and then back, always
with the newest value of every other state (Gauss and Seidel's method, made
symmetric). Each way is a triangular system, which is solved as it stands,
with nothing filled in, so a sweep costs about what reading the transitions
does.

Every step adds, multiplies and divides numbers that are not negative, and
takes none from another. So each probability comes to the digits that it has
of its own, however small it is, as by elimination without subtractions
(``_markov_chain``), where a factorisation loses digits of a chain that
seldom comes back to the state the others are measured by.

What a sweep leaves of the error is a fixed share of it in the end, the
chain's own: a tenth for crews that are seldom busy, and the more the longer
a job waits, as what is mixed up by a sweep is the order of the queue. That
share is read off how far the sweeps move the values in a run of them, and in
the run before, half as long; the sweeps end once what is left of the error is
less than ``SETTLED`` of every probability (``_left``).

The same sweeps, the other way round, give how much the long run of a reward
owes to each state (``Sweeps.worth``), and so how that long run moves with
every rate of the chain at once.
"""

import math
from typing import Callable

import numpy as np

#: The sweeps have settled once what is left of the error is less than this
#: share of each probability (of the whole, for what the states are worth).
SETTLED = 1e-12
#: How many sweeps the first run has: each later one has twice as many.
_FIRST_RUN = 3
#: The most work that the sweeps may take, some ten seconds: a sweep reads
#: every transition, and takes as long as reading ``_ONE_SWEEP`` of them
#: however few there are.
MAX_WORK, _ONE_SWEEP = 3e9, 1e4


class Unsettled(NotImplementedError):
    """The sweeps have not settled within ``MAX_WORK``."""

    def __init__(self, size: int, sweeps: int) -> None:
        super().__init__(
            f"The long run of a Markov chain of {size:,} states has not "
            f"settled after {sweeps:,} sweeps over them: repairs take so long "
            "beside the lives that what waits hardly ever changes its order. "
            "Simulate the system, with availability() or cost()."
        )


def _left(moved: float, before: float) -> float:
    """What a run of sweeps leaves of the error, as a share of how far it
    ``moved`` the values, where the run before it, of half as many, moved
    them by ``before``.

    If each run of that half leaves the share ``x`` of an error ``e``, the
    run before moved them by ``(1 - x) e`` and this one, twice as long, by
    ``x (1 - x^2) e``: the ratio of the two is ``x (1 + x)``, and what is
    left ``x^3 e``. Values that only their rounding still moves, as much in
    the one run as in the other, so count as settled, and those that still go
    the same way, a little in each sweep, do not."""
    ratio = moved / before if before else 0.0
    x = 0.5 * (math.sqrt(1.0 + 4.0 * ratio) - 1.0)
    return x * x / (1.0 - x * x) if x < 1.0 else math.inf


class Sweeps:
    """The sweeps over the states of a chain with this ``generator`` (a
    sparse matrix, ``[s, t]`` the rate from ``s`` to ``t``), taken in the
    ``order`` given. Every state that the first comes to must come back to
    it."""

    def __init__(self, generator, order: np.ndarray):
        from scipy import sparse
        from scipy.sparse.csgraph import breadth_first_order
        from scipy.sparse.linalg import splu

        self.order = order
        size = len(order)
        place = np.empty(size, dtype=np.intp)
        place[order] = np.arange(size)
        moves = sparse.coo_matrix(generator)
        source, target = place[moves.row], place[moves.col]
        apart = (source != target) & (moves.data > 0.0)
        into, out_of, rate = target[apart], source[apart], moves.data[apart]
        #: The rate at which each state is left: any does for the first, where
        #: that is none, as the chain then stays in it.
        self.leaving = np.bincount(out_of, weights=rate, minlength=size)
        self.leaving[0] = self.leaving[0] or 1.0
        every = np.arange(size)

        def part(rows, cols, values):
            shape = (size, size)
            return sparse.csc_matrix((values, (rows, cols)), shape=shape)

        #: The states that the first comes to.
        self._reached = breadth_first_order(
            part(out_of, into, rate).tocsr(), 0, return_predecessors=False
        )

        def solver(rows, cols, values):
            # The states' own rates and one side's flows: triangular.
            return splu(
                part(
                    np.append(every, rows),
                    np.append(every, cols),
                    np.append(self.leaving, -values),
                ),
                permc_spec="NATURAL",
                diag_pivot_thresh=0.0,
                options={"Equil": False, "SymmetricMode": False},
            )

        # What flows in from the states before, and from those after.
        before, after = out_of < into, out_of > into
        sides = [(into[s], out_of[s], rate[s]) for s in (before, after)]
        self._before, self._after = (part(*side).tocsr() for side in sides)
        self._onward, self._back = (solver(*side) for side in sides)
        self._work = 2.0 * (len(rate) + size) + _ONE_SWEEP

    def _settled(
        self,
        sweep: Callable[[np.ndarray], np.ndarray],
        values: np.ndarray,
        change: Callable[[np.ndarray, np.ndarray], float],
    ) -> np.ndarray:
        """The ``values`` after as many sweeps as it takes, ``change`` how
        far one run of them moves them."""
        made, run = 0, _FIRST_RUN
        moves, left = [math.inf], [math.inf]
        while (made + run) * self._work <= MAX_WORK:
            was = values
            for _ in range(run):
                values = sweep(values)
            moves.append(change(values, was))
            if made:
                left.append(_left(moves[-1], moves[-2]))
            # (By the worse of two runs: the first may move the values by
            # what goes away fast.)
            if moves[-1] * max(left[-2:]) <= SETTLED:
                return values
            made, run = made + run, 2 * run
        raise Unsettled(len(self.order), made)

    def long_run(self) -> np.ndarray:
        """The long-run probability of each state."""
        size = len(self.order)
        start = np.zeros(size)
        start[self._reached] = 1.0
        found = np.empty(size)
        if len(self._reached) == 1:
            found[self.order] = start
            return found

        def sweep(p: np.ndarray) -> np.ndarray:
            p = self._back.solve(self._before @ p)
            p = self._onward.solve(self._after @ p)
            return p / p.sum()

        def change(p: np.ndarray, was: np.ndarray) -> float:
            # (A probability too small for a number has none to settle.)
            some = p > 0.0
            return float((np.abs(p[some] - was[some]) / p[some]).max())

        found[self.order] = self._settled(sweep, start, change)
        return found

    def worth(self, reward: np.ndarray, shares: np.ndarray) -> np.ndarray:
        """How much more of a ``reward`` (its rate in each state) is still to
        come from each state than from the first of the order, the chain's
        long-run probabilities being ``shares``: ``v`` with ``-Q v = reward -
        shares @ reward``. The long run of the reward, ``g``, then moves
        with the chain's rates as ``dg = shares @ dQ @ v``."""
        size = len(self.order)
        more = np.asarray(reward, dtype=float) - float(shares @ reward)
        if size == 1 or not more.any():
            return np.zeros(size)
        more = more[self.order]
        # How much the value of each state counts in what it is for.
        flows = shares[self.order] * self.leaving

        def sweep(v: np.ndarray) -> np.ndarray:
            v = self._back.solve(more + self._before.T @ v, trans="T")
            v = self._onward.solve(more + self._after.T @ v, trans="T")
            return v - v[0]

        def change(v: np.ndarray, was: np.ndarray) -> float:
            whole = flows @ np.abs(v)
            return float(flows @ np.abs(v - was) / whole) if whole else 0.0

        found = np.empty(size)
        found[self.order] = self._settled(sweep, np.zeros(size), change)
        return found
