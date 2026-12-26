"""A system followed from state to state: the standard's own answers.

When every time in a system (a life, a repair, a task) is exponential, or
is made of exponential stages, the system moves between a finite number of
states at constant rates, and whatever is asked of it is a sum over the
states. A ``Chain`` is given the system's rules, finds its states and
follows them. Each step only multiplies and adds numbers that are not
negative, so nothing cancels: a probability of 1e-12 has as many right
digits as one of a half.

Stages make lives of any shape. A life of several stages in turn (an
Erlang life) wears out; one route or another by chance (a mixture) gives
early failures or a long tail.

Nothing here uses repyability. A problem's rules are written for the
chain from the guide's words, so a mistake in the package is not made
again in its check.
"""

import math
from collections import deque
from typing import Any, Callable, Dict, Hashable, Iterable, List, Tuple

import numpy as np
from scipy.sparse.csgraph import connected_components

#: What a change of state adds to, by name: ``{"failures": 1.0}``.
Counts = Dict[Hashable, float]
#: One change of state: its rate (or, at a set time, its probability), the
#: state after it, and what it counts.
Move = Tuple[float, Hashable, Counts]


def exponential(rates: np.ndarray, time: float) -> np.ndarray:
    """``exp(rates * time)``, for a matrix with nothing negative off its
    diagonal: by the Poisson series over a short step, in which every term
    is positive, and the step then doubled up to the time."""
    fastest = 2.0 * float(-rates.diagonal().min()) or 1.0 / time
    doublings = max(0, math.ceil(math.log2(fastest * time)))
    x = fastest * time / 2**doublings
    step = rates / fastest
    step[np.diag_indices_from(step)] += 1.0
    term = math.exp(-x) * np.eye(len(rates))
    total = term.copy()
    for j in range(1, 80):
        term = term @ step * (x / j)
        total += term
        if j > 9 and np.all(term <= 1e-18 * total):
            break
    for _ in range(doublings):
        total = total @ total
    return total


def averages(rates: np.ndarray, gains: np.ndarray) -> np.ndarray:
    """What each column of ``gains`` (a rate in each state) comes to per
    unit of time in the long run, for a chain that moves at ``rates``.

    The states are taken away one at a time (Grassmann, Taksar and
    Heyman's elimination): what is left goes where the state removed
    would have sent it, and gains what it would have gained there.
    Nothing is subtracted. States the chain leaves for good are left out
    first, and moves next to none ever make, whose products would be 0."""
    rates = np.where(rates > 1e-100 * rates.max(), rates, 0.0)
    count, label = connected_components(rates > 0, connection="strong")
    leaves = {
        label[i] for i, j in zip(*np.nonzero(rates)) if label[i] != label[j]
    }
    (kept,) = set(range(count)) - leaves
    here = np.flatnonzero(label == kept)
    left = rates[np.ix_(here, here)].copy()
    total = np.column_stack([gains[here], np.ones(len(here))])
    for k in range(len(here) - 1, 0, -1):
        share = left[:k, k] / left[k, :k].sum()
        left[:k, :k] += np.outer(share, left[k, :k])
        total[:k] += np.outer(share, total[k])
    return total[0, :-1] / total[0, -1]


class Chain:
    """A system of states.

    Parameters
    ----------
    start : dict
        The probability of each state at 0. What the start itself counts
        (a unit dead on arrival) goes in ``begun``, its average by name.
    moves : callable
        ``moves(state)`` gives the changes from a state: ``(rate, state
        after, counts)`` for each.
    gains : callable, optional
        ``gains(state)`` gives what a state adds up as time passes, per
        unit of time: ``{"downtime": 1.0}`` for one that is down.
    tasks : dict, optional
        What happens at set times, by name: ``tasks[name](state)`` gives
        ``(probability, state after, counts)`` for each outcome.
    """

    def __init__(
        self,
        start: Dict[Hashable, float],
        moves: Callable[[Any], Iterable[Move]],
        gains: Callable[[Any], Counts] = lambda state: {},
        tasks: Dict[Hashable, Callable[[Any], Iterable[Move]]] = {},
        begun: Counts = {},
    ):
        self.states: List[Hashable] = []
        self.index: Dict[Hashable, int] = {}
        self.names: Dict[Hashable, int] = {}
        found: Dict[Any, list] = {None: [], **{name: [] for name in tasks}}
        ahead = deque(start)
        while ahead:
            state = ahead.popleft()
            if state in self.index:
                continue
            self.index[state] = len(self.states)
            self.states.append(state)
            for name, rule in {None: moves, **tasks}.items():
                for size, after, counts in rule(state):
                    if size > 0:
                        found[name].append((state, size, after, counts))
                        ahead.append(after)
                        for count in counts:
                            self.names.setdefault(count, len(self.names))
            for count in gains(state):
                self.names.setdefault(count, len(self.names))
        for count in begun:
            self.names.setdefault(count, len(self.names))
        n, m = len(self.states), len(self.names)

        def filled(listed) -> np.ndarray:
            matrix = np.zeros((n + m, n + m))
            for state, size, after, counts in listed:
                i, j = self.index[state], self.index[after]
                matrix[i, j] += size
                for count, amount in counts.items():
                    matrix[i, n + self.names[count]] += size * amount
            return matrix

        self.start = np.zeros(n + m)
        for state, share in start.items():
            self.start[self.index[state]] = share
        for count, amount in begun.items():
            self.start[n + self.names[count]] = amount
        self.rates = filled(found.pop(None))
        for state, i in self.index.items():
            self.rates[i, i] = 0.0
            self.rates[i, i] = -self.rates[i, :n].sum()
            for count, amount in gains(state).items():
                self.rates[i, n + self.names[count]] += amount
        self.tasks = {name: filled(listed) for name, listed in found.items()}
        for matrix in self.tasks.values():
            matrix[n:, n:] = np.eye(m)
        self._powers: List[np.ndarray] = []

    def _doubled(self, time: float) -> np.ndarray:
        """The last of the steps doubled, to one of a length ``time``. Each
        doubling doubles what the last rounded off too, which over a
        hundred million steps would leave but half of the digits. All of it
        that is not forgotten as the states mix is in what each row adds up
        to, which is known (1, or what is left of 1 once discounted), and in
        what has been counted, which stays as it is."""
        n = len(self.states)
        found = self._powers[-1] @ self._powers[-1]
        rates = self.rates[:n, :n]
        lost, fast = -rates.sum(axis=1), -rates.diagonal()
        lost = np.where(abs(lost) > 1e-12 * fast, lost, 0.0)
        if np.ptp(lost) <= 1e-12 * fast.max():
            whole = math.exp(-float(lost.mean()) * time)
            here = found[:n, :n].sum(axis=1, keepdims=True)
            if whole > 0 and np.all(here > 0):
                found[:n, :n] *= whole / here
        found[n:] = np.eye(len(found))[n:]
        return found

    def _passed(self, row: np.ndarray, steps: int, step: float) -> np.ndarray:
        """``row`` after ``steps`` steps of a length ``step``."""
        if not self._powers:
            self._powers.append(exponential(self.rates, step))
        for bit in range(int(steps).bit_length()):
            if len(self._powers) <= bit:
                self._powers.append(self._doubled(step * 2**bit))
            if steps >> bit & 1:
                row = row @ self._powers[bit]
        return row

    def follow(self, times, step: float = 1.0, schedule=()) -> "Followed":
        """The chain at each of ``times``, whole numbers of a ``step``:
        the probability of each state, just after what happens at the time
        itself, and what each count has come to on average before it.
        ``schedule`` lists what happens at set times, ``(time, task)``, in
        order."""
        n = len(self.states)
        asked = sorted(set(int(t) for t in times))
        events = sorted(schedule, key=lambda event: event[0])
        row, now, at = self.start, 0, {0: np.zeros(len(self.names))}
        for t in asked:
            while events and events[0][0] <= t:
                due, task = events.pop(0)
                row = self._passed(row, due - now, step)
                now = due
                if t == due:
                    at.setdefault(t, row[n:])
                row = row @ self.tasks[task]
            row = self._passed(row, t - now, step)
            now = t
            at[t] = np.r_[row[:n], at.get(t, row[n:])]
        return Followed(self, np.array([at[int(t)] for t in times]))

    def long_run(self, step: float = 1.0, period=None, schedule=()) -> Counts:
        """Each count per unit of time in the long run, and each state's
        share of the time under its own name. ``schedule`` repeats every
        ``period`` steps (its times from above 0 up to the period)."""
        n, m = len(self.states), len(self.names)
        if period is None:
            gains = np.c_[self.rates[:n, n:], np.eye(n)]
            values = averages(self.rates[:n, :n], gains)
        else:
            timed = _with_time(self)
            row, now = np.eye(n + m + n), 0
            for due, task in sorted(schedule, key=lambda event: event[0]):
                row = timed._passed(row, due - now, step)
                row, now = row @ timed.tasks[task], due
            row = timed._passed(row, period - now, step)
            values = averages(row[:n, :n], row[:n, n:]) / (period * step)
        return {
            **{name: values[i] for name, i in self.names.items()},
            **{state: values[m + i] for state, i in self.index.items()},
        }


def as_events(chain: Chain, name: Hashable, time: float) -> float:
    """How many events, all alike and at random, would make a total as
    uncertain as that of ``name``, which only the ``gains`` add to, over a
    ``time``: its mean squared over its variance. (Of outages of a minute and
    one in a thousand of a week, next to none, however many there are.)

    From each state, the mean and the mean square of what is still to come
    are followed back from the end together."""
    n = len(chain.states)
    rates = chain.rates[:n, :n]
    gains = chain.rates[:n, n + chain.names[name]]
    back = np.zeros((2 * n + 1, 2 * n + 1))
    back[:n, :n] = back[n:-1, n:-1] = rates
    back[:n, n:-1] = np.diag(2 * gains)
    back[n:-1, -1] = gains
    come = exponential(back, time)[:, -1]
    square, mean = chain.start[:n] @ come[:n], chain.start[:n] @ come[n:-1]
    apart = square - mean**2
    return mean**2 / apart if apart > 0 else math.inf


def _with_time(chain: Chain) -> Chain:
    """``chain`` counting the time in each state too."""
    n, m = len(chain.states), len(chain.names)
    timed = object.__new__(Chain)
    timed.states, timed._powers = chain.states, []

    def wider(matrix, corner):
        wide = np.zeros((n + m + n, n + m + n))
        wide[: n + m, : n + m] = matrix
        wide[:n, n + m :] = corner
        return wide

    timed.rates = wider(chain.rates, np.eye(n))
    timed.tasks = {}
    for name, matrix in chain.tasks.items():
        timed.tasks[name] = wider(matrix, np.zeros((n, n)))
        timed.tasks[name][n + m :, n + m :] = np.eye(n)
    return timed


class Followed:
    """A chain at each of the times asked for (``Chain.follow``)."""

    def __init__(self, chain: Chain, rows: np.ndarray):
        self.chain, self.rows = chain, rows

    def probability(self, holds: Callable[[Any], float]) -> np.ndarray:
        """The probability that ``holds`` is true at each time (or, where
        it gives a number, that number's mean)."""
        n = len(self.chain.states)
        value = np.array([float(holds(s)) for s in self.chain.states])
        return self.rows[:, :n] @ value

    def count(self, name: Hashable) -> np.ndarray:
        """What ``name`` has come to, on average, before each time."""
        if name not in self.chain.names:
            return np.zeros(len(self.rows))
        return self.rows[:, len(self.chain.states) + self.chain.names[name]]
