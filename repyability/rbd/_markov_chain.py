"""A Markov chain given by its states and the rates between them: what one
component of a diagram (``MarkovComponent``) and a whole system
(``MarkovModel``) share.

Here are the checks of what is given (``MarkovChain``), where the chain is
over time and how long it has spent in each state (``_chain_transient``),
and its long run and its mean times, by eliminating a state at a time
(``stays``). None of these subtracts, so a probability, a frequency or a
mean time is good to about 1e-14 of itself, however small, and however
far apart the rates.

``slopes``, ``slopes_before`` and ``slopes_over`` are how far such a value
moves with each rate: its derivative, worked out as itself and not as a
difference of two values.
"""

import math
from typing import Any, Dict, Hashable, List, NamedTuple, Optional, Tuple

import numpy as np

from repyability.utils.checks import is_number, real_array

from . import _chain_transient

#: The most states followed over time by doubling, whose cost is of their
#: number cubed: some seconds at the most.
DOUBLED_STATES = 500


def names(states) -> str:
    """The states' names, for a message."""
    return ", ".join(repr(state) for state in states)


# -- the arithmetic ----------------------------------------------------------


class Endless(NotImplementedError):
    """A mean time too long for a number: of a chain that leaves some
    states at a rate below the smallest one."""

    def __init__(self) -> None:
        super().__init__(
            "This Markov chain takes a mean time past 1e308, the largest "
            "number, to go from some of its states to others, so its long "
            "run cannot be worked out. Ask for its values over time, or "
            "leave out the states it all but never reaches."
        )


def _eliminated(rates: np.ndarray, leaving: np.ndarray):
    """The states of a chain taken away one at a time, each time the one it
    leaves fastest: what enters it goes on, at once, to where it would have
    gone. ``rates`` are those between the states (the diagonal is not read)
    and ``leaving`` the rate, from each, out of them all.

    Each step adds and multiplies numbers that are not negative (Grassmann,
    Taksar and Heyman, Operations Research 33(5), 1985), and the fastest
    taken first leaves no small rate to divide by until all are.

    Returns the states in the order ``kept`` (the last the first taken), the
    rates ``between`` them in that order, each state's row and column as
    they were when it was taken, and the whole rate ``out`` of each then."""
    between = np.array(rates, dtype=float)
    leaving = np.array(leaving, dtype=float)
    size = len(between)
    kept, out = np.arange(size), np.empty(size)
    for k in range(size - 1, -1, -1):
        left = between[: k + 1, : k + 1]
        np.fill_diagonal(left, 0.0)
        whole = left.sum(axis=1) + leaving[: k + 1]
        fastest = int(np.argmax(whole))
        here, there = [k, fastest], [fastest, k]
        between[here] = between[there]
        between[:, here] = between[:, there]
        leaving[here], kept[here] = leaving[there], kept[there]
        out[k] = whole[fastest]
        if k and not out[k] > 0.0:
            raise Endless
        share = between[:k, k] / out[k]
        between[:k, :k] += np.outer(share, between[k, :k])
        leaving[:k] += share * leaving[k]
    return kept, between, out


def stays(rates: np.ndarray, leaving: np.ndarray) -> np.ndarray:
    """The mean time a chain spends in each state (columns), from each
    (rows), before it leaves them all: ``rates`` between them (its diagonal
    is not read) and, from each, the rate ``leaving`` them, which every
    state must have a way to. ``Endless`` if one is too long for a number.

    It solves ``(diag(out) - rates) times = 1``, ``out`` the whole rate
    out of each state, by ``_eliminated``."""
    size = len(rates)
    if size == 0:
        return np.zeros((0, 0))
    kept, between, out = _eliminated(rates, leaving)
    if not out[0] > 0.0:
        raise Endless
    times = np.identity(size)[kept]
    for k in range(size - 1, 0, -1):
        times[:k] += np.outer(between[:k, k] / out[k], times[k])
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(size):
            times[k] = (times[k] + between[k, :k] @ times[:k]) / out[k]
    if not np.isfinite(times).all():
        raise Endless
    found = np.empty((size, size))
    found[kept] = times
    return found


def _stationary(rates: np.ndarray) -> np.ndarray:
    """The long-run distribution of a chain whose states all reach each
    other. A state too unlikely for a number (below 1e-308) has 0."""
    kept, between, out = _eliminated(rates, np.zeros(len(rates)))
    share = np.zeros(len(rates))
    share[0] = 1.0
    for k in range(1, len(rates)):
        share[k] = share[:k] @ between[:k, k] / out[k]
        share[: k + 1] /= share[: k + 1].sum()
    found = np.empty(len(rates))
    found[kept] = share
    return found


def reached(moves: np.ndarray, start: np.ndarray) -> np.ndarray:
    """The states a chain can be in, from those of ``start`` (a mask):
    ``moves`` says whether it goes from one (row) to another (column)."""
    found = np.array(start, dtype=bool)
    ahead = found
    while ahead.any():
        ahead = moves[ahead].any(axis=0) & ~found
        found = found | ahead
    return found


class LongRun(NamedTuple):
    """Where a chain goes in the end: the long-run share of time in each
    state (``steady``); the mean time in each that it leaves for good
    (``spent``, 0 in the others); and the sets of states it cannot leave
    (``sets``, each its states' places)."""

    steady: np.ndarray
    spent: np.ndarray
    sets: List[np.ndarray]


def long_run(rates: np.ndarray, start: np.ndarray) -> LongRun:
    """The long run of the chain with these ``rates`` between its states
    (0 on the diagonal), from the distribution ``start``: the chance that
    it ends in each set of states that it cannot leave, spread over the
    set's own long-run distribution. ``Endless`` if it takes too long for a
    number to leave the others."""
    from scipy.sparse.csgraph import connected_components

    count, label = connected_components(
        rates > 0.0, directed=True, connection="strong"
    )
    source, target = np.nonzero(rates)
    left = np.zeros(count, dtype=bool)
    left[label[source[label[source] != label[target]]]] = True
    passing = left[label]
    spent = np.zeros(len(rates))
    if passing.any():
        spent[passing] = start[passing] @ _passing_stays(rates, passing)
    arrived = start + spent @ rates
    steady = np.zeros(len(rates))
    sets = sorted(
        (np.flatnonzero(label == c) for c in np.flatnonzero(~left)),
        key=lambda members: int(members[0]),
    )
    for members in sets:
        own = rates[np.ix_(members, members)]
        steady[members] = arrived[members].sum() * _stationary(own)
    return LongRun(steady / steady.sum(), spent, sets)


def _passing_stays(rates: np.ndarray, passing: np.ndarray) -> np.ndarray:
    """``stays`` in the states the chain leaves for good (a mask)."""
    out = rates[passing]
    return stays(out[:, passing], out[:, ~passing].sum(axis=1))


def before_leaving(
    rates: np.ndarray, start: np.ndarray, inside: np.ndarray
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """How long a chain stays in the states ``inside`` (a mask) before it
    first leaves them: the mean time in each from ``start``, and from each
    state it can be in till then, the mean time until it leaves (0 in the
    others). None if it may never leave, or takes too long for a number."""
    within = (rates > 0.0) & np.outer(inside, inside)
    can = reached(within, inside & (start > 0.0))
    ends = can & (rates[:, ~inside] > 0.0).any(axis=1)
    if (can & ~reached(within.T, ends)).any():
        return None
    spent, until = np.zeros(len(rates)), np.zeros(len(rates))
    if can.any():
        out = rates[can]
        try:
            times = stays(out[:, can], out[:, ~inside].sum(axis=1))
        except Endless:
            return None
        spent[can] = start[can] @ times
        until[can] = times.sum(axis=1)
    return spent, until


def followed_from(rates: np.ndarray, start: np.ndarray):
    """The chain with these ``rates`` followed over time from the
    distribution ``start``: every state's probability."""
    return _chain_transient.Doubled(
        _generator(rates), start, np.identity(len(rates))
    )


#: A number of moves less likely than this is left out of ``counts``.
_UNLIKELY = 1e-20


def counts(
    rates: np.ndarray,
    counted: np.ndarray,
    start: np.ndarray,
    time: float,
    most: int,
) -> Optional[np.ndarray]:
    """The chances of 0, 1, 2, ... moves of a kind over ``time``: of the
    chain with these ``rates`` between its states (0 on the diagonal), from
    the distribution ``start``, the moves at the rates ``counted`` (a part
    of ``rates``). None if more than ``most`` are likely.

    The chances of each number, from each state to each other, over a span
    short beside every stay are the first terms of their Poisson sums; two
    spans end to end give those over twice it, up to ``time``
    (``_chain_transient.Doubled``, with the number beside the state). Only
    numbers that are not negative are added and multiplied, so a small
    chance keeps its digits."""
    out = rates.sum(axis=1)
    fastest = float(out.max())
    mean = fastest * time
    doublings = math.ceil(math.log2(2.0 * mean)) if mean > 0.5 else 0
    chances, _ = _chain_transient.few_events(np.array(mean / 2.0**doublings))
    stays_put = (rates - counted + np.diag(fastest - out)) / fastest
    moves = counted / fastest

    def first(rows: np.ndarray) -> np.ndarray:
        """Over the shortest span, by the number, from each of ``rows``."""
        now = np.zeros((len(chances), *rows.shape))
        now[0] = rows
        there = np.zeros_like(now)
        for chance in chances:
            there += chance * now
            one_more = now[:-1] @ moves
            now = now @ stays_put
            now[1:] += one_more
        return _likely(there)

    begun = np.asarray(start, dtype=float)[None, :]
    if not doublings:
        return first(begun)[:, 0].sum(axis=1)
    span = first(np.identity(len(rates)))
    for _ in range(doublings - 1):
        span = _end_to_end(span, span)
        if len(span) > most:
            return None
    # (The last doubling from the start alone.)
    found = _end_to_end(_end_to_end(begun[None], span), span)
    return None if len(found) > most else found[:, 0].sum(axis=1)


def _end_to_end(first: np.ndarray, then: np.ndarray) -> np.ndarray:
    """The chances of each number over two spans, one after the other, from
    those over each, by the number, the state before and the state after."""
    out = np.zeros((len(first) + len(then) - 1, *first.shape[1:]))
    for number, there in enumerate(first):
        out[number : number + len(then)] += there @ then
    return _likely(out)


def _likely(chances: np.ndarray) -> np.ndarray:
    """``chances`` (see ``_end_to_end``) up to the last number that is not
    ``_UNLIKELY``, from each state adding up to 1."""
    beyond = np.cumsum(chances.sum(axis=2).max(axis=1)[::-1])[::-1]
    kept = chances[: max(np.count_nonzero(beyond > _UNLIKELY), 1)]
    return kept / kept.sum(axis=(0, 2))[:, None]


def _generator(rates: np.ndarray) -> np.ndarray:
    """``rates`` with what leaves each state on the diagonal."""
    return rates - np.diag(rates.sum(axis=1))


# -- its derivatives ---------------------------------------------------------


def _between(values: np.ndarray) -> np.ndarray:
    """What a move from each state (rows) to each other (columns) adds to
    ``values``."""
    return values[None, :] - values[:, None]


class Gains(NamedTuple):
    """What is counted along a chain: so much per unit of time in each
    state (``time``), and so much at each move from one (row) to another
    (column) (``moves``)."""

    time: np.ndarray
    moves: np.ndarray

    def rate(self, rates: np.ndarray) -> np.ndarray:
        """What each state gains per unit of time in it, its moves' share
        included."""
        return self.time + (rates * self.moves).sum(axis=1)


def slopes(rates: np.ndarray, start: np.ndarray, counted: Gains) -> np.ndarray:
    """The derivative, in each rate (from the row's state to the
    column's), of the long-run mean of what is ``counted``, per unit of
    time.

    For a state the chain comes back to, it is its long-run share of time,
    times how much more is gained from the state moved to than from it, in
    all, over the long-run mean (Poisson's equation). For one it leaves for
    good, the mean time in it, times how much more the long run is worth
    from the state moved to. What is gained in every state alike moves with
    no rate, so gains are counted from that of the state it is most in: a
    tiny difference keeps its digits."""
    run = long_run(rates, start)
    gains = counted.rate(rates)
    ahead = np.zeros(len(rates))
    worth = np.zeros(len(rates))
    for members in run.sets:
        own = rates[np.ix_(members, members)]
        share = _stationary(own)
        main = int(np.argmax(share))
        more = gains[members] - gains[members[main]]
        mean = share @ more
        worth[members] = gains[members[main]] + mean
        # Counted until the state it is most in, where every path meets.
        rest = np.delete(np.arange(len(members)), main)
        times = stays(own[np.ix_(rest, rest)], own[rest, main])
        ahead[members[rest]] = times @ more[rest] - mean * times.sum(axis=1)
    worth -= worth[np.argmax(run.steady)]
    passing = run.spent > 0.0
    left = ~np.isin(np.arange(len(rates)), np.concatenate(run.sets))
    if left.any():
        worth[left] = 0.0
        worth[left] = _passing_stays(rates, left) @ (rates[left] @ worth)
    # (A move from a state left for good counts once, which is nothing a
    # unit of time in the long run.)
    return np.where(
        passing[:, None],
        run.spent[:, None] * _between(worth),
        run.steady[:, None] * (_between(ahead) + counted.moves),
    )


def slopes_before(spent: np.ndarray, until: np.ndarray) -> np.ndarray:
    """The derivative, in each rate, of the mean time until the chain
    first leaves some states, from what ``before_leaving`` gave: the mean
    time in the state moved from, times how much longer it lasts from the
    state moved to."""
    return spent[:, None] * _between(until)


def slopes_over(
    rates: np.ndarray,
    start: np.ndarray,
    counted: Gains,
    time: float,
    window: bool,
) -> np.ndarray:
    """The derivative, in each rate, of the mean of what is ``counted``, per
    unit of time, at ``time`` (or, with ``window``, over all the time until
    then).

    A little more of the rate from ``i`` to ``j`` moves the chain, while it
    is in ``i`` at ``s``, to what is gained from ``j`` in the time left
    rather than from ``i``: ``integral of p_i(s) (w_j(time - s) - w_i(time
    - s)) ds``, ``w(u) = P(u) gains``. The products ``X(t) = integral of
    P(u) gains start P(t - u) du``, and their integral ``Y``, double with
    the time as the chain does (``_chain_transient.Doubled``)::

        X(2 t) = P X + X P,    Y(2 t) = Y + P Y + X H.
    """
    size = len(rates)
    gains = counted.rate(rates)
    chain = followed_from(rates, start)
    window = window and time > 0.0
    there, spent = chain.states(time)
    where = spent[0] / time if window else there[0]
    gains = gains - gains[np.argmax(where)]
    doublings = math.ceil(math.log2(max(time / chain.span, 1.0)))
    events = np.array([[time * chain.rate / 2.0**doublings]])
    chances, more = _chain_transient.few_events(events)
    there, within = chain._first(np.identity(size), events)
    # The first terms of X and Y: the sum of J^a gains start J^b over
    # the a + b of each number of steps.
    row = np.asarray(start, dtype=float)
    products = np.outer(gains, row)
    x, y = np.zeros((size, size)), np.zeros((size, size))
    for chance, tail in zip(chances[1:], more[1:]):
        x += chance * products / chain.rate
        y += tail * products / chain.rate**2
        row = row @ chain._jump
        products = chain._jump @ products + np.outer(gains, row)
    for _ in range(doublings):
        y = y + there @ y + x @ within
        x = there @ x + x @ there
        within = within + there @ within
        there = there @ there
        there /= there.sum(axis=1, keepdims=True)
    moved = (y / time if window else x).T
    return moved - np.diag(moved)[:, None] + where[:, None] * counted.moves


# -- the states, the rates and what they are ---------------------------------


class MarkovChain:
    """The states, the rates between them, those it works in (or each one's
    capacity) and where it starts, checked; and what a component and a
    whole system both read from them."""

    #: What a message calls it.
    _kind = "A Markov chain"

    def __init__(self, states, rates, up, capacity, start):
        if isinstance(states, (str, bytes)) or not hasattr(states, "__iter__"):
            raise TypeError(
                "states must be a sequence of the states' names, got "
                f"{states!r}."
            )
        self.states: Tuple[Hashable, ...] = tuple(states)
        if len(self.states) < 2:
            raise ValueError(
                f"{self._kind} needs at least two states, got {states!r}."
            )
        twice = sorted(
            {s for s in self.states if self.states.count(s) > 1}, key=str
        )
        if twice:
            raise ValueError(
                f"states names {names(twice)} more than once: give each "
                "state once."
            )
        self._check_size()
        self._index = {state: i for i, state in enumerate(self.states)}
        self._set_rates(rates)
        self._set_working(up, capacity)
        self._set_start(self.states[0] if start is None else start)

    def _check_size(self) -> None:
        """Refuse more states than can be worked with (a component's are
        its diagram's to refuse)."""

    def _known(self, state, what: str):
        """``state``, if it is one of the states."""
        try:
            found = state in self._index
        except TypeError:
            found = False
        if not found:
            raise ValueError(
                f"{what} names the state {state!r}, which is not in "
                f"states ({names(self.states)})."
            )
        return state

    def _move(self, move) -> Tuple[Hashable, Hashable]:
        """``move``, if it is a ``(from, to)`` pair of two states."""
        if not isinstance(move, tuple) or len(move) != 2:
            raise TypeError(
                "rates takes each transition as a (from, to) pair of "
                f"states, got {move!r}."
            )
        source = self._known(move[0], f"The transition {move!r}")
        target = self._known(move[1], f"The transition {move!r}")
        if source == target:
            raise ValueError(
                f"The transition {move!r} is from a state to itself: "
                "leave it out."
            )
        return source, target

    def _set_rates(self, rates) -> None:
        if not isinstance(rates, dict) or not rates:
            raise TypeError(
                "rates must be a dict of each transition's rate, "
                f"{{(from, to): rate}}, got {rates!r}."
            )
        self.rates: Dict[Tuple[Hashable, Hashable], float] = {}
        size = len(self.states)
        #: The rates between the states, 0 on the diagonal.
        self._between = np.zeros((size, size))
        for move, rate in rates.items():
            source, target = self._move(move)
            if not is_number(rate):
                raise TypeError(
                    f"The rate of the transition {move!r} must be a "
                    f"number, got {rate!r}."
                )
            rate = float(rate)
            if not (math.isfinite(rate) and rate > 0.0):
                raise ValueError(
                    f"The rate of the transition {move!r} must be "
                    f"positive and finite, got {rate!r}: leave out a "
                    "transition that never happens."
                )
            self.rates[(source, target)] = rate
            self._between[self._index[source], self._index[target]] = rate
        self._generator = _generator(self._between)

    def _set_working(self, up, capacity) -> None:
        if (up is None) == (capacity is None):
            raise ValueError(
                "Give up, the states it works in, or capacity, each state's "
                "capacity (it works in those above 0): one of them."
            )
        self.capacity: Optional[Dict[Hashable, float]] = None
        if capacity is not None:
            if not isinstance(capacity, dict):
                raise TypeError(
                    "capacity must be a dict of each state's capacity, "
                    f"{{state: level}}, got {capacity!r}."
                )
            levels = {}
            for state, level in capacity.items():
                self._known(state, "capacity")
                if not is_number(level):
                    raise TypeError(
                        f"The capacity of state {state!r} must be a "
                        f"number, got {level!r}."
                    )
                if not float(level) >= 0.0:
                    raise ValueError(
                        f"The capacity of state {state!r} must be at "
                        f"least 0, got {level!r}."
                    )
                levels[state] = float(level)
            missing = [s for s in self.states if s not in levels]
            if missing:
                raise ValueError(
                    f"capacity gives no level for {names(missing)}: "
                    "give every state's (0 for a failed state)."
                )
            self.capacity = {s: levels[s] for s in self.states}
            working = {s for s in self.states if levels[s] > 0.0}
        else:
            if isinstance(up, (str, bytes)) or not hasattr(up, "__iter__"):
                raise TypeError(
                    "up must be a collection of the states it works in, "
                    f"got {up!r}."
                )
            working = {self._known(state, "up") for state in up}
        self.up: Tuple[Hashable, ...] = tuple(
            s for s in self.states if s in working
        )
        self._up = np.array([s in working for s in self.states], dtype=float)

    def _set_start(self, start) -> None:
        if isinstance(start, dict):
            given = {}
            for state, p in start.items():
                self._known(state, "start")
                if not is_number(p):
                    raise TypeError(
                        f"The probability of starting in {state!r} must "
                        f"be a number, got {p!r}."
                    )
                if not 0.0 <= float(p) <= 1.0:
                    raise ValueError(
                        f"The probability of starting in {state!r} must "
                        f"be from 0 to 1, got {p!r}."
                    )
                given[state] = float(p)
            total = math.fsum(given.values())
            if abs(total - 1.0) > 1e-9:
                raise ValueError(
                    "start's probabilities must sum to 1, got a sum of "
                    f"{total!r}."
                )
            self.start = {
                s: given[s] / total
                for s in self.states
                if given.get(s, 0.0) > 0.0
            }
        else:
            self.start = {self._known(start, "start"): 1.0}
        self._start = np.array([self.start.get(s, 0.0) for s in self.states])

    def _named(self, which) -> str:
        """The names of the states at the places ``which`` (a mask of
        them, or their numbers), for a message."""
        places = np.arange(len(self.states))[which]
        return names(self.states[i] for i in places)

    # The chain's vectors, each a value per state.

    @property
    def _down(self) -> np.ndarray:
        return 1.0 - self._up

    @property
    def _failures(self) -> np.ndarray:
        """In each state, the rate of its failures: of its moves from a
        working state to a failed one."""
        return self._up * (self._between @ self._down)

    @property
    def _restorations(self) -> np.ndarray:
        """In each state, the rate of its moves from a failed state to a
        working one."""
        return self._down * (self._between @ self._up)

    @property
    def _levels(self) -> np.ndarray:
        """Each state's capacity (1 and 0 without ``capacity``)."""
        if self.capacity is None:
            return self._up.copy()
        return np.array([self.capacity[s] for s in self.states])

    # Where it is over time and in the long run.

    def _set_chain(self, rates: np.ndarray) -> None:
        """Follow the chain with these ``rates`` between its states."""
        self._moving = rates
        self._settled: Optional[LongRun] = None
        self._followed: Any = None

    @property
    def _run(self) -> LongRun:
        """Its long run."""
        if self._settled is None:
            self._settled = long_run(self._moving, self._start)
        return self._settled

    @property
    def _steady(self) -> np.ndarray:
        """The long-run probability of each state."""
        return self._run.steady

    def _follow(self):
        """The chain followed over time from its start: every state's
        probability (``_chain_transient``'s vectors the identity)."""
        if self._followed is None:
            self._followed = (
                followed_from(self._moving, self._start)
                if len(self.states) <= DOUBLED_STATES
                else _chain_transient.Uniformized(
                    _generator(self._moving),
                    self._start,
                    self._steady,
                    np.identity(len(self.states)),
                )
            )
        return self._followed

    def _probabilities(self, x) -> np.ndarray:
        """Each state's probability (columns) at each time (rows); its
        long run at an infinite one."""
        x = real_array(x, "x").ravel()
        if np.any(x < 0.0) or np.any(np.isnan(x)):
            raise ValueError("x must be times of at least 0.")
        out = np.empty((len(x), len(self.states)))
        before = np.isfinite(x)
        if before.any():
            out[before] = self._follow().values(x[before])
        if not before.all():
            out[~before] = self._steady
        return np.clip(out, 0.0, 1.0)

    # A copy with other rates, and saving.

    @property
    def _init_args(self) -> Dict[str, Any]:
        """What its constructor is given to build it again."""
        return {
            "states": self.states,
            "rates": self.rates,
            "up": None if self.capacity is not None else self.up,
            "capacity": self.capacity,
            "start": self.start,
        }

    def with_rates(self, rates: dict):
        """A copy with some transitions' rates changed, ``rates``
        (``{(from, to): rate}``) replacing or adding to its own.

        Parameters
        ----------
        rates : dict
            The rates to change or add, ``{(from, to): rate}``.
        """
        if not isinstance(rates, dict):
            raise TypeError(
                "rates must be a dict of transitions' rates, "
                f"{{(from, to): rate}}, got {rates!r}."
            )
        return type(self)(
            **{**self._init_args, "rates": {**self.rates, **rates}}
        )

    def _as_data(self) -> Dict[str, Any]:
        """Its states, rates and the rest as plain data, which
        ``_from_data`` reads."""
        out: Dict[str, Any] = {
            "states": list(self.states),
            "rates": [
                [source, target, rate]
                for (source, target), rate in self.rates.items()
            ],
            "start": [[state, p] for state, p in self.start.items()],
        }
        if self.capacity is not None:
            out["capacity"] = [
                [state, level] for state, level in self.capacity.items()
            ]
        else:
            out["up"] = list(self.up)
        return out

    @staticmethod
    def _from_data(data: dict) -> Dict[str, Any]:
        """What a constructor takes, from what ``_as_data`` gave (as read
        back from JSON, too)."""
        from .serialisation import _node_name as name

        capacity = data.get("capacity")
        return {
            "states": [name(s) for s in data["states"]],
            "rates": {
                (name(a), name(b)): rate for a, b, rate in data["rates"]
            },
            "up": (
                None if capacity is not None else [name(s) for s in data["up"]]
            ),
            "capacity": (
                None
                if capacity is None
                else {name(s): level for s, level in capacity}
            ),
            "start": {name(s): p for s, p in data["start"]},
        }
