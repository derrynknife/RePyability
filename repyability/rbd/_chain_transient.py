"""Markov chains over time (#146): a system whose components wait for repair
crews, and a standby group, from their state at 0.

Both have exact long-run values from a continuous-time Markov chain of the
components' (or the units') states (``_crew_chain``, ``_standby_chain``).
Started in a known distribution ``p(0)``, the chain is in each state at
``t`` with probability ``p(t) = p(0) exp(Q t)``, ``Q`` its generator. What
the analyses ask of it is ``p(t) v``, for a few vectors ``v`` over the
states (1 in the states the system is up in, say, or the rate of its
failures in each), and its integral from 0. Both come by uniformization:
with ``L`` a little more than the fastest rate out of any state, ``P = I +
Q / L`` is a discrete chain that steps at the events of a Poisson process
of rate ``L``, so that

    p(t) v = E[s_N],    s_k = p(0) P^k v,    N ~ Poisson(L t),

and, as the time that process spends with ``k`` events from 0 to ``t`` has
mean ``P(N > k) / L``,

    integral from 0 to t of p(u) v du = E[S_N] / L,
    S_j = s_0 + ... + s_(j-1).

The steps are taken until ``p(0) P^k`` is within ``SETTLED`` (in total
variation) of the long-run distribution, after which it stays as close (a
stochastic matrix contracts it), and until each ``s_k``, which may be far
smaller, is within ``CLOSE`` of its long-run value, relative to it: from
there it is taken as that value. (Rounding in the steps of a chain whose
rates are far apart can hold it a little further away, up to ``FLOOR``: it
is then taken to have settled once it no longer comes closer.) Each time's
Poisson sum runs over the steps within 12 standard deviations and 20 of
its mean, which leaves out less than 1e-30; past the time at which no step
before the last one is left, the values are their long-run ones and the
integrals grow at those rates, exactly. Every ``s_k`` is an average over
the states, and every sum adds up what there is from the start, never what
is still to come to the long run taken from it, so that a value is
accurate to about ``CLOSE`` of itself, however small, whatever the rates
(for a vector ``v`` that is nowhere negative).

The cost is the number of steps, about 30 times ``L`` over the rate at
which the chain settles: the ratio of the fastest repairs, say, to the
slowest. A chain whose rates are too far apart for its steps to be taken
within ``MAX_WORK`` is refused.

A small chain needs no such steps (``Doubled``). Its transition
probabilities over twice a time are those over the time, multiplied by
themselves, so some fifty products reach from a fraction of its shortest
stay to when it has settled, whatever its rates. ``followed`` takes
whichever of the two suits a chain's size.
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._point_availability import (
    Atoms,
    _events,
    curve_breaks,
    curve_grids,
    curve_jumps,
)

#: How close (in total variation) the chain must come to its long run to be
#: taken to have reached it; or, if rounding in its steps keeps it further
#: away, how close it must have come when it no longer comes closer. And
#: how close each value must come to its long-run one, relative to it.
SETTLED = 1e-13
FLOOR = 1e-10
CLOSE = 1e-9
#: Each time's Poisson sum runs over the steps within this many standard
#: deviations of its mean, and this many more.
_SPREAD, _MARGIN = 12.0, 20.0
#: The most work taken to follow a chain until it settles: its steps times
#: the transitions and states each step touches.
MAX_WORK = 5e9
#: How many steps are taken before looking at whether the chain has settled.
_BLOCK = 64
#: A chain with at most this many states is followed by doubling: its
#: products of whole matrices then cost less than its steps.
_DOUBLED_STATES = 64


def _poisson(mean: float) -> Tuple[int, np.ndarray]:
    """The numbers of events a Poisson process has that has ``mean`` of
    them on average, all but 1e-30: the least, and the probability of each
    from it on. Each comes from the likeliest's by the ratios of
    neighbours, and they are made to add up to 1, so that none loses its
    digits to a large mean's logarithms."""
    spread = _SPREAD * math.sqrt(mean) + _MARGIN
    low = max(math.floor(mean - spread), 0)
    j = np.arange(low, math.ceil(mean + spread) + 1, dtype=float)
    mode = int(mean) - low
    fewer = np.cumprod(j[mode:0:-1] / mean)[::-1]
    more = np.cumprod(mean / j[mode + 1 :])  # noqa: E203
    chances = np.concatenate([fewer, [1.0], more])
    return low, chances / chances.sum()


def _past(steps: int) -> float:
    """The mean number of events from which a Poisson process has at least
    ``steps`` of them, as far as ``_poisson`` tells: 12 standard deviations
    and 20 more than ``steps``."""
    root = 0.5 * (_SPREAD + math.sqrt(_SPREAD**2 + 4.0 * (steps + _MARGIN)))
    return root * root


class Uniformized:
    """``p(t) v`` and its integral from 0 for the columns ``v`` of
    ``vectors``, for a chain with generator ``generator`` (``Q[i, j]`` the
    rate from state ``i`` to ``j``, dense or sparse) started in ``start``,
    whose long-run distribution is ``steady`` (see the module docstring).

    Raises
    ------
    NotImplementedError
        If its rates are too far apart for its steps to be taken until it
        settles (see ``MAX_WORK``).
    """

    def __init__(self, generator, start, steady, vectors):
        from scipy import sparse

        matrix = sparse.csr_matrix(generator, dtype=float)
        size = matrix.shape[0]
        columns = np.asarray(vectors, dtype=float).reshape(size, -1)
        self.steady = np.asarray(steady, dtype=float)
        #: The long-run value of each ``p(t) v``.
        self.limits = self.steady @ columns
        top = float(np.max(-matrix.diagonal())) if size else 0.0
        #: The uniformizing rate: a step at each event of a Poisson
        #: process of this rate, and every state keeps some probability at
        #: each, so the steps settle steadily.
        self.rate = 1.02 * top if top > 0.0 else 1.0
        if top > 0.0:
            jump = sparse.identity(size, format="csr") + matrix / self.rate
            terms = self._follow(jump, np.asarray(start, dtype=float), columns)
        else:
            terms = np.empty((0, columns.shape[1]))
        #: ``s_k`` for each step ``k`` before the chain settles, and their
        #: running sums ``S_0 = 0`` to ``S_K``.
        self.terms = terms
        self.sums = np.vstack(
            [np.zeros((1, columns.shape[1])), np.cumsum(terms, axis=0)]
        )
        #: The time from which no step before the last one is left in the
        #: Poisson sums.
        self.settle = _past(len(terms)) / self.rate if len(terms) else 0.0

    def _follow(self, jump, start: np.ndarray, columns: np.ndarray):
        """``s_k`` for each step ``k`` until ``start P^k`` has settled at
        the long run (see the module docstring)."""
        size = jump.shape[0]
        budget = MAX_WORK / (jump.nnz + 3 * size + size * columns.shape[1])
        rows: List[np.ndarray] = []
        v = start.copy()
        steps = 0
        #: Each value's size in the long run (its limit, but for a vector
        #: with terms of either sign, whose own rounding is of theirs).
        sizes = self.steady @ np.abs(columns)
        sizes[sizes == 0.0] = np.inf

        def distances(chunk, values):
            """How far each step is from the long run, in all; and the same
            with its values', in units of ``SETTLED`` for ``CLOSE``."""
            total = np.abs(chunk - self.steady).sum(axis=1)
            each = np.abs(values - self.limits) / sizes
            worst = each.max(axis=1, initial=0.0)
            return total, np.maximum(total, worst * (SETTLED / CLOSE))

        history = [(0, float(distances(v[None], v[None] @ columns)[1][0]))]
        transposed = jump.T.tocsr()
        while True:
            chunk = np.empty((_BLOCK, size))
            for j in range(_BLOCK):
                chunk[j] = v
                v = transposed @ v
            values = chunk @ columns
            total, distance = distances(chunk, values)
            settled = np.flatnonzero(distance <= SETTLED)
            stop = int(settled[0]) if settled.size else _BLOCK
            rows.append(values[:stop])
            steps += stop
            if settled.size:
                break
            # Rounding in the steps can leave the chain a little further
            # from the long run than SETTLED (the more, the further apart
            # its rates): once it is within FLOOR and no longer coming
            # closer, by a tenth over the last hundredth of its steps
            # (which, settling steadily, it would), it has settled.
            history.append((steps, float(distance[-1])))
            back = steps - max(_BLOCK, steps // 100)
            earlier = next(d for s, d in reversed(history) if s <= back)
            if total[-1] <= FLOOR and distance[-1] > 0.9 * earlier:
                break
            if steps > budget:
                raise NotImplementedError(
                    "its rates are too far apart for a chain of "
                    f"{size:,} states: following it from its state at 0 "
                    f"until it settles takes more than {steps:,} steps"
                )
            # Keep it a distribution, against rounding over many steps.
            v = np.maximum(v, 0.0)
            v /= v.sum()
        return np.vstack(rows)

    def _mean(self, x, terms: np.ndarray, settled, each) -> np.ndarray:
        """The mean, over the steps taken by each time ``x``, of the row of
        ``terms`` for their number; from the last step before the chain
        settles on, of ``settled`` and ``each`` more for every one after
        it."""
        steps = len(terms)
        mean = self.rate * np.asarray(x, dtype=float).ravel()
        out = settled + np.outer(mean - steps, each)
        for i in np.flatnonzero(mean < self.rate * self.settle):
            low, chances = _poisson(float(mean[i]))
            before = chances[: max(steps - low, 0)]
            after = chances[len(before) :]  # noqa: E203
            out[i] = (
                before @ terms[low : low + len(before)]  # noqa: E203
                + after.sum() * settled
                + (after @ np.arange(len(after))) * each
            )
        return out

    def values(self, x) -> np.ndarray:
        """``p(t) v`` at each time of ``x`` (rows) for each vector
        (columns)."""
        return self._mean(x, self.terms, self.limits, 0.0 * self.limits)

    def paces(self, x) -> np.ndarray:
        """``values``, for a sum over time (see ``_worn_chain.Columns``)."""
        return self.values(x)

    def integrals(self, x) -> np.ndarray:
        """The integral of ``p(t) v`` from 0 to each time of ``x`` (rows)
        for each vector (columns)."""
        sums = self.sums
        return self._mean(x, sums[:-1], sums[-1], self.limits) / self.rate

    def knots(self, start: float, stop: float) -> np.ndarray:
        """Times from 0 to ``settle`` between which the values are smooth
        enough for quadrature (see ``_knots``)."""
        return _knots(self.rate, self.settle, start, stop)


def _knots(rate: float, settle: float, start: float, stop: float):
    """Times in ``[start, stop]`` from 0 to ``settle`` between which the
    values of a chain whose fastest rate is ``rate`` are smooth enough for
    quadrature: from a twentieth of its fastest time scale, ``1 / rate``,
    each a fifth (in the log) further on."""
    if settle == 0.0:
        return np.empty(0)
    first = 0.05 / rate
    count = int(math.ceil(math.log(max(settle / first, 1.0)) / 0.2))
    times = np.concatenate(
        [[0.0], first * np.exp(0.2 * np.arange(count)), [settle]]
    )
    times = times[times <= settle]
    return times[(times >= start) & (times <= stop)]


#: The Poisson terms a first step of ``Doubled`` takes: with a mean of at
#: most a half, those left out are less than 1e-40.
_FIRST_TERMS = 26
#: The rounding of a product of ``Doubled``'s matrices, for each state it
#: sums over, relative to it; and the least number that keeps its digits
#: (nearly) through one. Once every probability changes by no more than
#: this over a time twice as long, the chain has settled.
_ROUNDING = 4.0 * np.finfo(float).eps
_LEAST = 1e-290


def few_events(mean: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """The probability of 0, 1, 2, ... events of a Poisson process that has
    ``mean`` of them, at most a half, and of more than 0, 1, 2, ...,
    summed from the least."""
    chances = [np.exp(-mean)]
    for k in range(1, _FIRST_TERMS + 1):
        chances.append(chances[-1] * mean / k)
    more = [np.zeros_like(chances[0])]
    for chance in reversed(chances[1:]):
        more.append(more[-1] + chance)
    return chances, more[::-1]


class Doubled:
    """What ``Uniformized`` gives, for a small chain, by doubling (see the
    module docstring).

    With ``h`` half the shortest mean stay in a state, the transition
    probabilities ``P(h)`` and the mean time in each state over ``h``,
    ``H(h)``, are the first terms of their Poisson sums, and

        P(2 t) = P(t) P(t),    H(2 t) = H(t) + P(t) H(t).

    A time is a sum of such spans and what is left of ``h``. Every number
    is a sum of products of numbers that are not negative, and the rows are
    made to add up to 1 (``H``'s to the span) after each product, so each
    probability is good to about 1e-15 of itself, however small, and
    however far apart the rates are. The doubling stops once no probability
    changes any more, relative to itself: from there the chain has settled,
    in whichever states it cannot leave, and its times in them grow
    steadily."""

    def __init__(self, generator, start, vectors):
        from scipy import sparse

        matrix = (
            generator.toarray()
            if sparse.issparse(generator)
            else np.asarray(generator, dtype=float)
        )
        self.start = np.asarray(start, dtype=float)
        self.vectors = np.asarray(vectors, dtype=float).reshape(
            len(matrix), -1
        )
        #: The fastest rate out of any state (1 where nothing moves).
        self.rate = float(np.max(-np.diag(matrix), initial=0.0)) or 1.0
        self.span = 0.5 / self.rate
        self._jump = np.identity(len(matrix)) + matrix / self.rate
        np.fill_diagonal(self._jump, np.maximum(np.diag(self._jump), 0.0))
        #: ``P`` and ``H`` over ``span``, over twice it, over four times...
        self._levels: List[Tuple[np.ndarray, np.ndarray]] = [
            self._first(np.identity(len(matrix)), np.array([[0.5]]))
        ]
        self._settled = False
        self._settle: Optional[float] = None

    def _first(self, rows: np.ndarray, events: np.ndarray):
        """The probability of each state after a time of ``events`` mean
        steps (at most a half; one for all the ``rows``, or one a row),
        from the distributions ``rows``, and the mean time in each until
        then: the Poisson sums."""
        there, time = np.zeros_like(rows), np.zeros_like(rows)
        for chance, more in zip(*few_events(events)):
            there = there + chance * rows
            time = time + more * rows
            rows = rows @ self._jump
        return there, time / self.rate

    def _double(self) -> None:
        """One level more, unless the chain has settled by the last."""
        there, time = self._levels[-1]
        twice = there @ there
        twice /= twice.sum(axis=1, keepdims=True)
        longer = time + there @ time
        length = self.span * 2.0 ** len(self._levels)
        longer *= length / longer.sum(axis=1, keepdims=True)
        rounding = _ROUNDING * max(len(there), 10)
        self._settled = bool(
            np.all(np.abs(twice - there) <= rounding * twice + _LEAST)
        )
        self._levels.append((twice, longer))

    def states(self, x) -> Tuple[np.ndarray, np.ndarray]:
        """The probability of each state (columns) at each time of ``x``
        (rows), and the mean time in it by then."""
        x = np.asarray(x, dtype=float).ravel()
        spans = np.floor(x / self.span)
        left = np.clip(x - spans * self.span, 0.0, self.span)
        there, time = self._first(
            np.tile(self.start, (len(x), 1)), (left * self.rate)[:, None]
        )
        level = 0
        while spans.any():
            while level >= len(self._levels) and not self._settled:
                self._double()
            if level >= len(self._levels):
                # Over the longest level it settles; the rest it spends in
                # the states it has settled in.
                over, within = self._levels[-1]
                late = spans > 0.0
                time[late] += there[late] @ within
                there[late] = there[late] @ over
                rest = spans[late] * 2.0**level - 2.0 ** (level - 1)
                time[late] += (rest * self.span)[:, None] * there[late]
                break
            odd = np.mod(spans, 2.0) == 1.0
            if odd.any():
                over, within = self._levels[level]
                time[odd] += there[odd] @ within
                there[odd] = there[odd] @ over
            spans = np.floor(spans / 2.0)
            level += 1
        return there, time

    @property
    def limits(self) -> np.ndarray:
        """The long-run value of each ``p(t) v``."""
        while not self._settled:
            self._double()
        return self.start @ self._levels[-1][0] @ self.vectors

    @property
    def settle(self) -> float:
        """The time from which every value is its long-run one, to within
        ``CLOSE`` of it, and the chain's distribution to within
        ``SETTLED``."""
        if self._settle is None:
            limits = self.limits
            last = self.start @ self._levels[-1][0]
            sizes = last @ np.abs(self.vectors)
            sizes[sizes == 0.0] = np.inf

            def settled(there: np.ndarray) -> bool:
                away = np.abs(there @ self.vectors - limits) / sizes
                return bool(
                    np.abs(there - last).sum() <= SETTLED
                    and away.max(initial=0.0) <= CLOSE
                )

            # The longest time, in spans, at which it has not settled yet:
            # from the longest level down, each taken if it has not after
            # it.
            there, spans = self.start, 0.0
            for level in range(len(self._levels) - 1, -1, -1):
                ahead = there @ self._levels[level][0]
                if not settled(ahead):
                    there, spans = ahead, spans + 2.0**level
            self._settle = (
                0.0 if settled(self.start) else (spans + 1.0) * self.span
            )
        return self._settle

    def values(self, x) -> np.ndarray:
        """``p(t) v`` at each time of ``x`` (rows) for each vector
        (columns)."""
        return self.states(x)[0] @ self.vectors

    def paces(self, x) -> np.ndarray:
        """As ``Uniformized.paces``."""
        return self.values(x)

    def integrals(self, x) -> np.ndarray:
        """The integral of ``p(t) v`` from 0 to each time of ``x`` (rows)
        for each vector (columns)."""
        return self.states(x)[1] @ self.vectors

    def knots(self, start: float, stop: float) -> np.ndarray:
        """As ``Uniformized.knots``."""
        return _knots(self.rate, self.settle, start, stop)


def followed(generator, start, steady, vectors):
    """``p(t) v`` and its integral from 0 for the columns ``v`` of
    ``vectors`` (see the module docstring): by doubling (``Doubled``) for a
    chain of at most ``_DOUBLED_STATES`` states, by its steps
    (``Uniformized``) for a larger one."""
    if np.shape(generator)[0] <= _DOUBLED_STATES:
        return Doubled(generator, start, vectors)
    return Uniformized(generator, start, steady, vectors)


class ChainCurve:
    """A standby group over time (see ``_point_availability`` for what a
    curve gives): its point availability, and its expected failures and
    the repairs it pays for (its units' failures) before each time, from
    a ``Uniformized`` chain whose vectors are, in each state, whether the
    group is up, the rate of its failures, that of its units' and whether
    it is down (its unavailability worked out as itself, #237); then, for
    a Markov component with capacities, whether it is in each state it
    works in."""

    period = None

    def __init__(self, chain: Uniformized):
        self.chain = chain
        self.settle = chain.settle

    def stages_at(self, x: np.ndarray) -> np.ndarray:
        """A Markov component with capacities: the probability of each
        state it works in (rows) at the times ``x``, from the chain's
        vectors after the fourth (one a working state)."""
        x = np.asarray(x, dtype=float).ravel()
        return np.clip(self.chain.values(x)[:, 4:], 0.0, 1.0).T

    def down_at(self, x: np.ndarray) -> np.ndarray:
        """The probability of being down at each time ``x``, summed over
        the down states."""
        x = np.asarray(x, dtype=float)
        down = self.chain.values(x)[:, 3]
        return np.clip(down, 0.0, 1.0).reshape(x.shape)

    def at(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        up = self.chain.values(x)[:, 0]
        return np.clip(up, 0.0, 1.0).reshape(x.shape)

    def intensity(self, x: np.ndarray) -> np.ndarray:
        """The group's failures per unit of time at each time ``x``."""
        x = np.asarray(x, dtype=float)
        rate = self.chain.values(x)[:, 1]
        return np.maximum(rate, 0.0).reshape(x.shape)

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """The group's expected failures before each time ``x``, and the
        repairs it pays for (its corrective actions)."""
        x = np.asarray(x, dtype=float)
        totals = np.maximum(self.chain.integrals(x), 0.0)
        return _events(
            totals[:, 1].reshape(x.shape),
            corrective=totals[:, 2].reshape(x.shape),
        )

    def atoms(self, stop: float) -> Atoms:
        """None: the chain moves only at random times."""
        return Atoms.none()

    def knots(self, start: float, stop: float) -> np.ndarray:
        return self.chain.knots(start, stop)


def pattern_weights(
    availabilities: Sequence[np.ndarray],
    failures: Optional[Sequence[np.ndarray]] = None,
) -> np.ndarray:
    """For independent nodes up with these probabilities at each time
    (and down with ``failures``, where they are known more precisely than
    one less), the probability of each pattern of them up (bit ``j`` of
    the pattern's number: node ``j`` up), one row per time."""
    count = len(availabilities)
    patterns = np.arange(2**count)
    size = len(availabilities[0]) if count else 1
    weights = np.ones((size, len(patterns)))
    for j in range(count):
        up = np.asarray(availabilities[j], dtype=float)
        down = 1.0 - up if failures is None else np.asarray(failures[j])
        weights *= np.where((patterns >> j) & 1, up[:, None], down[:, None])
    return weights


def pattern_importances(
    ups: np.ndarray, available: Sequence[np.ndarray]
) -> List[np.ndarray]:
    """For independent nodes up with the probabilities ``available`` (one
    array over the rows of ``ups`` each), and ``ups[:, m]`` the system's
    availability with them in pattern ``m`` (see ``pattern_weights``):
    each node's Birnbaum importance, the difference that it being up
    makes, over the patterns of the others."""
    count = len(available)
    rest = np.arange(2 ** max(count - 1, 0))
    out = []
    for j in range(count):
        others = list(available[:j]) + list(available[j + 1 :])  # noqa
        # Each pattern of the others, with node j down and up.
        down = ((rest >> j) << (j + 1)) | (rest & ((1 << j) - 1))
        out.append(
            np.sum(
                pattern_weights(others)
                * (ups[:, down | (1 << j)] - ups[:, down]),
                axis=1,
            )
        )
    return out


class CrewSystem:
    """A system whose components wait for repair crews, as the analyses
    over a window evaluate it at given times (see
    ``RepairableRBD._window_counts``, #162). Its crews' ``Uniformized``
    chain has, for each pattern of its nested RBDs up and down (``2 **
    len(nested)`` of them, see ``pattern_weights``), whether it is up in
    each state, then for each pattern whether it is down, then for each
    the rate of its failures by the chain's components in each state,
    then (from the ``own``-th on) whether each of the chain's ``served``
    components is down; with ``causes`` (their keys), then for each
    pattern the rate of its failures by each of them. The nested RBDs
    have crews of their own, so they are independent of the chain: at a
    time, the system is up with probability ``sum_m p(t) u_m w_m(t)``,
    ``w_m`` the pattern's probability from their availabilities then, and
    a nested RBD's Birnbaum importance is the difference that it being up
    makes."""

    def __init__(
        self, chain: Uniformized, nested: Sequence, served=(), causes=()
    ):
        self.chain = chain
        self.nested = list(nested)
        self.served = list(served)
        self.patterns = 2 ** len(self.nested)
        self.own = 3 * self.patterns
        #: Whose failures are counted apart (``causes``): the chain's
        #: components, and its common-cause groups' shared causes.
        self.cause_keys = list(causes)
        #: For the pieces of the integrals: the chain's knots and settling.
        self.curve = ChainCurve(chain)

    def jump_times(self, stop: float) -> np.ndarray:
        """The times in ``(0, stop)`` at which the chain's states jump
        down at exact times: none, as its components fail and are
        repaired at rates (a common-cause group's chain jumps at its
        members' tests, see ``_ccf_chain.GroupsSystem.jump_times``)."""
        return np.empty(0)

    def staged(self, times, just, back) -> "CrewSystem":
        """The system partway through what happens at ``times``: the same,
        as nothing happens in the chain at exact times (see
        ``_ccf_chain.GroupsSystem.staged``)."""
        return self

    def _patterns_at(
        self, values: dict, failures: Optional[dict], x: np.ndarray
    ) -> Tuple[List[np.ndarray], np.ndarray]:
        """The nested RBDs' availabilities ``values`` as arrays over
        ``x``, and the probability of each pattern of them (see
        ``pattern_weights``)."""

        def arrays(by_node: dict) -> List[np.ndarray]:
            return [
                np.broadcast_to(np.asarray(by_node[node], float), x.shape)
                for node in self.nested
            ]

        available = arrays(values)
        down = None if failures is None else arrays(failures)
        return available, pattern_weights(available, down)

    def evaluate(
        self,
        values: dict,
        x: np.ndarray,
        failures: Optional[dict] = None,
        summed: bool = False,
    ):
        """At the times ``x``, with each nested RBD up with the probability
        ``values[node]`` (an array over ``x``), and down with
        ``failures[node]`` (one less, by default): each nested RBD's
        Birnbaum importance (a dict), the system's availability and
        unavailability, the rate of its failures by the chain's components
        (as close as what it is ``summed`` to over time needs, or at each
        time), and each of those components' unavailability (a dict)."""
        x = np.asarray(x, dtype=float).ravel()
        columns = self.chain.paces(x) if summed else self.chain.values(x)
        available, weights = self._patterns_at(values, failures, x)
        ups, downs, rates = np.split(
            columns[:, : self.own], 3, axis=1  # noqa: E203
        )
        up, down, rate = (
            np.sum(part * weights, axis=1) for part in (ups, downs, rates)
        )
        importance = dict(
            zip(self.nested, pattern_importances(ups, available))
        )
        own = {
            node: np.clip(columns[:, self.own + k], 0.0, 1.0)
            for k, node in enumerate(self.served)
        }
        up, down = np.clip(up, 0.0, 1.0), np.clip(down, 0.0, 1.0)
        return importance, up, down, np.maximum(rate, 0.0), own

    def probabilities(
        self, values: dict, x: np.ndarray, failures: Optional[dict] = None
    ):
        """The system's availability and unavailability at the times ``x``
        (see ``evaluate``)."""
        return self.evaluate(values, x, failures)[1:3]

    def importance(
        self, values: dict, x: np.ndarray, failures: Optional[dict] = None
    ) -> dict:
        """Each nested RBD's Birnbaum importance at the times ``x`` (see
        ``evaluate``)."""
        return self.evaluate(values, x, failures)[0]

    def caused(
        self,
        values: dict,
        x: np.ndarray,
        failures: Optional[dict] = None,
        summed: bool = False,
    ) -> dict:
        """The rate of the system's failures by each of the chain's
        components at the times ``x`` (with ``causes``; else none), the
        nested RBDs up and down, and ``summed``, as in ``evaluate``."""
        if not self.cause_keys:
            return {}
        x = np.asarray(x, dtype=float).ravel()
        columns = self.chain.paces(x) if summed else self.chain.values(x)
        weights = self._patterns_at(values, failures, x)[1]
        base = self.own + len(self.served)
        count = len(self.cause_keys)
        return {
            node: np.maximum(
                np.sum(
                    columns[:, base + k + count * np.arange(self.patterns)]
                    * weights,
                    axis=1,
                ),
                0.0,
            )
            for k, node in enumerate(self.cause_keys)
        }


class CrewCurve:
    """A system whose components wait for repair crews, over time, from the
    crews' ``Uniformized`` chain: its point availability is ``sum_m p(t)
    u_m w_m(t)``, ``u_m`` (the chain's ``m``-th vector) whether it is up in
    each state with its nested RBDs in pattern ``m`` (see
    ``pattern_weights``), and ``w_m(t)`` the probability of that pattern at
    ``t``, from their own curves (``nested``): they have crews of their
    own, so they are independent of the chain. Its point unavailability
    (``down_at``) is the same sum over the chain's next vectors, whether
    it is down in each state. It is constant after ``settle``, or repeats
    with ``period`` with the nested RBDs'.

    The chain's vectors after those are the rates of the system's failures
    by its components, a pattern at a time (see ``CrewSystem``). With no
    nested RBDs, its integrals give the system's time up and down and its
    failures from 0 exactly (``integral``, ``events``); with them, its
    events are counted as another RBD counts its nodes', with the nested
    RBDs' importance taken over the chain."""

    def __init__(self, rbd, chain: Uniformized, nested: dict):
        from ._curves import _settling

        self.rbd = rbd
        self.chain = chain
        self.nested = nested
        self.patterns = 2 ** len(nested)
        self.system = CrewSystem(chain, list(nested))
        #: As a node with capacities of another RBD, its capacity over time
        #: (``_repairable_capacity._CrewCapacity``, set by ``_nested_curve``).
        self.capacity: Any = None
        self.settle, self.period = _settling(
            [ChainCurve(chain), *nested.values()]
        )

    def _summed(self, x: np.ndarray, first: int) -> np.ndarray:
        """The chain's vectors from the ``first`` on, one for each pattern
        of the nested RBDs, summed over the patterns' probabilities at each
        time ``x``."""
        x = np.asarray(x, dtype=float)
        flat = x.ravel()
        values = self.chain.values(flat)[
            :, first : first + self.patterns  # noqa: E203
        ]
        if self.nested:
            curves = self.nested.values()
            values = values * pattern_weights(
                [curve.at(flat) for curve in curves],
                [curve.down_at(flat) for curve in curves],
            )
        return np.clip(values.sum(axis=1), 0.0, 1.0).reshape(x.shape)

    def at(self, x: np.ndarray) -> np.ndarray:
        return self._summed(x, 0)

    def down_at(self, x: np.ndarray) -> np.ndarray:
        """The probability of being down at each time ``x``, summed over
        the states it is down in."""
        return self._summed(x, self.patterns)

    def integral(self, x: np.ndarray, down: bool = False) -> np.ndarray:
        """The integral of the point availability (with ``down``, of the
        unavailability) from 0 to each time ``x``: with no nested RBDs,
        the chain's."""
        assert not self.nested, "the nested RBDs' curves need quadrature"
        return np.maximum(self.chain.integrals(x)[:, int(down)], 0.0)

    def intensity(self, x: np.ndarray) -> np.ndarray:
        """The system's failures per unit of time at each time ``x`` (see
        ``_windows._failing``)."""
        from . import _windows

        return _windows._failing(self.rbd, self.nested, x, crew=self.system)

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """The system's expected failures before each time ``x``, and its
        planned outages: the chain's components have no scheduled
        maintenance, but its nested RBDs may."""
        from . import _windows

        x = np.asarray(x, dtype=float)
        if self.nested:
            counts = _windows._window_counts(
                self.rbd,
                self.nested,
                x.ravel(),
                set(),
                set(),
                crew=self.system,
                down=False,
            )
            return _events(
                counts["failures"].reshape(x.shape),
                counts["planned"].reshape(x.shape),
            )
        failures = np.maximum(self.chain.integrals(x.ravel())[:, 2], 0.0)
        failures = failures.reshape(x.shape)
        return _events(failures, np.zeros_like(failures))

    def atoms(self, stop: float) -> Atoms:
        """The system's failures and planned outages at exact times before
        ``stop``: its nested RBDs', which the chain's do not share (it
        moves only at random times)."""
        from . import _windows

        if not self.nested:
            return Atoms.none()
        return _windows._system_atoms(
            self.rbd, self.nested, stop, crew=self.system
        )

    def knots(self, start: float, stop: float) -> np.ndarray:
        parts = [self.chain.knots(start, stop)]
        parts += [curve.knots(start, stop) for curve in self.nested.values()]
        return np.concatenate(parts)

    def breaks(self, start: float, stop: float, of=curve_breaks) -> np.ndarray:
        parts = [self.chain.knots(start, stop)]
        parts += [of(curve, start, stop) for curve in self.nested.values()]
        return np.concatenate(parts)

    def may_jump(self, start: float, stop: float) -> np.ndarray:
        return self.breaks(start, stop, curve_jumps)

    def grids(self) -> list:
        return [
            g for curve in self.nested.values() for g in curve_grids(curve)
        ]


class CrewNodeEvents:
    """A component that waits for repair crews, as the expected events over
    a window count it: its failures, each a repair, are the integral of the
    ``column``-th vector of a ``Uniformized`` chain (the rate at which it
    fails, in each state)."""

    def __init__(self, chain: Uniformized, column: int):
        self.chain = chain
        self.column = column

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        x = np.asarray(x, dtype=float)
        failures = self.chain.integrals(x)[:, self.column].reshape(x.shape)
        return _events(np.maximum(failures, 0.0))
