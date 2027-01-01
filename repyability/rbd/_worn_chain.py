"""The repair crews' chain of components whose lives or repairs are of any
kind, over time and in the long run.

The crews' chain of exponential components (``_crew_chain``) says which are
up, which are in repair and which wait, in the order the crews take them,
and its moves come at rates that its states give. Where a life wears, or a
repair is not over at a constant rate, how soon a move comes depends on how
far each life and each repair has gone too, and that is followed beside the
state, as the first failure follows it (``_any_lives``, whose notes say
how), but on through the failures of the system, which here are moves like
any other (``Carried``).

What an analysis takes from the chain is always one of two sums: of the
chances of its states, each times what the state counts for (whether the
system is down in it, say), and of how often its moves are made, each times
what the move counts for (whether it fails the system). So both are kept,
for every state and every move, and an analysis says what they count for, as
it does of an exponential chain. In the long run the moves of a state come
at a constant rate, that of how often each is made over the chance of its
state: with these, the chain is one of exponential components to all that
asks only for its long-run values.

Components that are alike (of the same life, repair, priority and start) are
counted, and what an analysis counts for a state or a move is then its mean
over those that changing them round would make of it, which are all as
likely.

Each value is worked out at one of ``_any_lives.LEVELS`` after another, until
two agree on it to ``RTOL`` of itself.
"""

import functools
import math
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from repyability.rbd import _any_lives, _crews, _first_failure
from repyability.rbd._any_lives import (
    Followed,
    Level,
    Move,
    Places,
    Told,
    Unit,
    counted,
    moved,
    places,
)
from repyability.rbd._crew_chain import CrewChain, Moved, State
from repyability.rbd._exponentials import gauss, lagrange, radau
from repyability.rbd._model_utils import never_fails
from repyability.rbd._phase_type import NotSettled, Unaffordable

#: How close two levels have to come, as a share of each value: the value is
#: the second's, which is several times closer than they are to each other.
RTOL = 1e-3
#: The least chance (and count) that the levels have to agree on.
_LEAST = 1e-12
#: The step that what begins is taken to the long run by, as a multiple of
#: the shortest typical run, at first and at last, and how much longer each
#: is than the one before; and how close the chances are to have settled.
_SOON, _LATE, _LONGER, _SAME = 1.0, 1e14, 100.0, 1e-9
#: Lives that others change are followed by exponentials from the start, a
#: small share of them ended only as closely as all: so up to when they are
#: all but over (``_any_lives.longest``), a span of time is followed by
#: itself, each so many times as long as the one before, from the first.
_SPAN, _SPANS = 4.0, 8
#: The most steps of the last length.
_REPEATS = 20


class Carried(Followed):
    """The chances of the places of ``units``, carried on through the
    system's failures, and how often each of their moves is made."""

    def __init__(
        self,
        units: Sequence[Unit],
        found: Places,
        level: Level,
        last: float = math.inf,
    ):
        self.counts = len(found.moves)
        super().__init__(units, found, level, last)
        #: Which place each row that is kept is of.
        self.order = np.argsort(self.offset)
        self._spent: List[np.ndarray] = [np.zeros(len(found.runs))]

    def _counted_as(self, number: int) -> Optional[int]:
        return number

    def _kept(self, chance: np.ndarray) -> np.ndarray:
        """The chance of each place, in the order of their states, given that
        the runs known in it go on."""
        return np.add.reduceat(chance * self.mass, self.first)

    # -- in the long run

    def for_ever(self) -> Tuple[np.ndarray, np.ndarray]:
        """In the long run, the chance of each place and how often each move
        is made in a unit of time: of units none of whose runs is known from
        the start. The chances are taken on by steps longer and longer, each
        of the first order, which hardly says where they come from."""
        long, last, repeats = _SOON * self.short, _LATE * self.short, 0
        while True:
            before = self._kept(self.chance)
            self.chance = self._solved(0, 1.0, long, self.chance)
            self.chance = self.chance / (self.chance @ self.mass)
            after = self._kept(self.chance)
            if long < last:
                long *= _LONGER
                continue
            repeats += 1
            if np.all(np.abs(after - before) <= _SAME * np.abs(after)):
                break
            if repeats == _REPEATS:
                raise Unaffordable(
                    "The long run of its states does not settle"
                )
        out = np.zeros(len(self.order))
        out[self.order] = np.real(after)
        often = np.zeros(self.counts)
        np.add.at(often, self.comes[:, 0], np.real(self.coming @ self.chance))
        return out, often

    # -- over time

    def follow(self, until: float) -> np.ndarray:
        """When the steps to ``until`` begin."""
        self._follow(until)
        return self.edges()

    def _shares(
        self, k: int, x: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Of the ``k``-th step, the chances at the times ``x`` in it of the
        rows that are kept, and how fast each of the counted comes but for
        the densities of known runs; and the chances of those runs."""
        step = self.steps[k]
        points = np.append(0.0, radau(_any_lives._POINTS)[0])
        s = np.minimum((x - step.begins) / step.long, 1.0)
        shapes = lagrange(points, s)
        known = self._known_at(x)
        going = self._going(self.knows, known[1])[self.group]
        return (
            (step.lasts @ shapes) * going,
            (step.comes @ shapes) * self._going(self.others, known[1]),
            known,
        )

    def at(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The chance of each place (columns) at each of the times ``x``, just
        after what happens then, and how often each move is made there in a
        unit of time."""
        self._follow(float(x.max(initial=0.0)))
        begins = self.edges()
        which = np.searchsorted(begins, x, side="right") - 1
        chances = np.zeros((len(x), len(self.order)))
        often = np.zeros((len(x), self.counts))
        for k in np.unique(which):
            on = np.flatnonzero(which == k)
            kept, comes, _ = self._shares(k, x[on])
            chances[np.ix_(on, self.order)] = kept.T
            dense = np.ones((1 + len(self.clocks), len(on)))
            for i, time in enumerate(self.clocks):
                assert time.dense is not None
                dense[i + 1] = time.dense(x[on])
            comes = comes * dense[self.comes[:, 2] + 1]
            for what, each in zip(self.comes[:, 0], comes):
                often[on, what] += each
        return chances, often

    def until(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The time spent in each place (columns) before each of the times
        ``x``, and how often each move has been made by then."""
        self._follow(float(x.max(initial=0.0)))
        nodes, weights, _ = gauss()
        for k in range(len(self._spent) - 1, len(self.steps)):
            step = self.steps[k]
            kept, _, _ = self._shares(k, step.begins + step.long * nodes)
            self._spent.append(self._spent[-1] + step.long * (kept @ weights))
        begins = self.edges()
        # (What happens at a time is not before it.)
        which = np.searchsorted(begins, x, side="left") - 1
        spent = np.zeros((len(x), len(self.order)))
        made = np.zeros((len(x), self.counts))
        for k in np.unique(which[which >= 0]):
            on = np.flatnonzero(which == k)
            spent[np.ix_(on, self.order)], made[on] = self._within(k, x[on])
        return spent, made

    def _within(self, k: int, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """``until`` for times in the ``k``-th step."""
        step = self.steps[k]
        nodes, weights, _ = gauss()
        # From the step's start to each time, and to its end.
        long = np.append(np.minimum(x - step.begins, step.long), step.long)
        ages = np.concatenate(
            [
                np.zeros((len(long), 1)),
                np.multiply.outer(long, nodes),
                long[:, None],
            ],
            axis=1,
        )
        at = step.begins + ages
        at[:, -1] = np.maximum(np.nextafter(at[:, -1], 0.0), at[:, 0])
        inside = at[:, 1:-1]
        kept, comes, _ = self._shares(k, inside.ravel())
        spent = kept.reshape(-1, *inside.shape) @ weights * long
        known = self._known_at(at.ravel()).reshape(2, -1, *at.shape)
        ends = np.array(
            [np.multiply.outer(long, weights)]
            + [self._ending(known[:, i]) for i in range(len(self.known))]
        )
        by = np.sum(
            comes.reshape(-1, *inside.shape) * ends[self.comes[:, 2] + 1],
            axis=2,
        )
        each = np.zeros((self.counts, len(long)))
        np.add.at(each, self.comes[:, 0], by)
        before, after = step.gone
        with np.errstate(divide="ignore", invalid="ignore"):
            share = each[:, :-1] / each[:, -1:]
        share = np.where(each[:, -1:] > 0.0, share, 0.0)
        return (
            (self._spent[k][:, None] + spent[:, :-1]).T,
            (before[:, None] + (after - before)[:, None] * share).T,
        )


class _Shares(NamedTuple):
    """How the chances of places and how often their moves are made are those
    of the chain's states and its moves with every component told apart."""

    states: Any
    moves: Any


def _served(told: Told, state: int) -> State:
    """Who is in repair in a state, and who waits."""
    queue = tuple(told.queues[state])
    down = np.flatnonzero(~told.up[state])
    return tuple(int(i) for i in down if i not in queue), queue


class Runs(NamedTuple):
    """The components' runs from a start: the ``units``, the chain of them
    all told apart, its places with those ``alike`` counted, and how the one
    is made of the other."""

    units: List[Unit]
    told: Told
    found: Places
    shares: _Shares


class WornChain:
    """The chain of the ``units`` with every component told apart
    (``_first_failure.told_apart``, ``for_ever``), for the ``nodes`` they
    are, whose common-cause groups are ``groups`` many, those ``alike`` to an
    earlier one counted with it. ``crews`` is how many there are without the
    one called out."""

    def __init__(
        self,
        nodes: tuple,
        units: List[Unit],
        told: Told,
        alike: Sequence[int],
        group_of: Sequence[int],
        crews: int,
        broken: frozenset,
    ):
        self.nodes, self.crews, self.broken = nodes, crews, broken
        self.told, self.units = told, units
        #: The common-cause group of each shared cause.
        self.group_of = list(group_of)
        self.groups = 1 + max(group_of, default=-1)
        self.causes = tuple(told.causes)
        self.index: Dict[State, int] = {}
        self.moves: Dict[tuple, int] = {}
        for state in range(len(told.kinds)):
            self.index.setdefault(_served(told, state), len(self.index))
        for key in self._keys(told):
            self.moves.setdefault(key, len(self.moves))
        self.late = OverTime(self.followed(units, told, alike))
        #: The last start it was followed from.
        self.start: Optional[Tuple[list, OverTime]] = None
        self._chain: Optional[CrewChain] = None

    def _keys(self, told: Told) -> List[tuple]:
        """Each move with every component told apart, as the chain's own: from
        and to which of its states, whose it is (see
        ``CrewChain.transitions``), which fail together in it (None: it is no
        failure) and how many times it calls the call-out crew. Raise
        ``KeyError`` if it comes to a state that the chain does not."""
        of = [self.index[_served(told, s)] for s in range(len(told.kinds))]
        count = len(self.nodes)

        def label(own: int, cause: int) -> int:
            if own < 0 and len(told.causes[cause]) == 1:
                return told.causes[cause][0]  # a shock that fails it alone
            return own if own >= 0 else count + self.group_of[cause - count]

        return [
            (
                of[a],
                of[b],
                label(int(own), cause),
                told.causes[cause] if cause >= 0 else None,
                float(calls),
            )
            for a, b, own, cause, calls in zip(
                told.source, told.target, told.whose, told.strikes, told.calls
            )
        ]

    def followed(
        self, units: List[Unit], told: Told, alike: Sequence[int]
    ) -> Runs:
        """The runs of the ``units`` from a start. Raise ``KeyError`` if it
        is in a state that the chain does not come to."""
        from scipy import sparse

        found = places(told, alike, lambda up: np.ones(len(up), dtype=bool))
        of = [
            found.index[counted(told, alike, state)]
            for state in range(len(told.kinds))
        ]
        many = np.bincount(of, minlength=len(found.runs))
        states = sparse.csr_matrix(
            (
                1.0 / many[of],
                (
                    of,
                    [
                        self.index[_served(told, s)]
                        for s in range(len(told.kinds))
                    ],
                ),
            ),
            (len(found.runs), len(self.index)),
        )

        def same(move: Move) -> tuple:
            return move.source, move.target, move.own, move.struck

        # The moves that changing alike components round makes of each.
        which: Dict[tuple, List[int]] = {}
        for m, move in enumerate(found.moves):
            which.setdefault(same(move), []).append(m)
        every = [
            which[same(moved(told, alike, k, of[a], of[b]))]
            for k, (a, b) in enumerate(zip(told.source, told.target))
        ]
        first = np.array([each[0] for each in every], dtype=np.intp)
        rates = np.bincount(
            first, weights=told.rate, minlength=len(found.moves)
        )
        own = [self.moves[key] for key in self._keys(told)]
        rows = [(m, k) for k, each in enumerate(every) for m in each]
        row, k = np.array(rows, dtype=np.intp).reshape(-1, 2).T
        moves = sparse.csr_matrix(
            (told.rate[k] / rates[first[k]], (row, np.array(own)[k])),
            (len(found.moves), len(self.moves)),
        )
        return Runs(units, told, found, _Shares(states, moves))

    def for_ever(self) -> "OverTime":
        """The chain over time from its long run, in which it stays."""
        return Settled(self.late.runs)

    def chain(self) -> CrewChain:
        """The chain in the long run: its states' chances, and its moves at
        the rates they have then."""
        if self._chain is not None:
            return self._chain
        short = 1.0

        def value(level: Level) -> Tuple[np.ndarray, np.ndarray]:
            nonlocal short
            carried = self.late.at(level)
            short = carried.short
            chances, often = carried.for_ever()
            states, moves = self.late.runs.shares
            out = np.concatenate([chances @ states, often @ moves])
            return out, np.zeros(out.shape)

        count = len(self.index)

        def size(got: np.ndarray) -> np.ndarray:
            least = np.full(len(got), _LEAST / RTOL)
            least[count:] /= short
            return np.maximum(np.abs(got), least)

        got = _any_lives.settled(value, RTOL, size)
        probabilities, often = got[:count], got[count:]
        probabilities = np.maximum(probabilities, 0.0)
        probabilities /= probabilities.sum()
        source, target, whose, causes, called = zip(*self.moves)
        source, target, whose, calls = map(
            np.array, (source, target, whose, called)
        )
        # (Those that fail on their own come first among the causes.)
        place = {cause: k for k, cause in reversed([*enumerate(self.causes)])}
        strikes = np.array([place.get(cause, -1) for cause in causes])
        with np.errstate(divide="ignore", invalid="ignore"):
            rates = np.maximum(often, 0.0) / probabilities[source]
        rates = np.where(np.isfinite(rates), rates, 0.0)
        states = tuple(self.index)
        up = np.ones((count, len(self.nodes)), dtype=bool)
        for s, (serving, queue) in enumerate(states):
            up[s, list(serving + queue)] = False
        self._chain = CrewChain(
            self.nodes,
            up,
            probabilities,
            states,
            None,
            (source, target, rates, whose),
            np.bincount(source, weights=rates * calls, minlength=count),
            np.array([len(serving) > self.crews for serving, _ in states]),
            self.groups,
            up.astype(np.intp),
            strikes,
            self.causes,
            ((0,) * len(self.nodes),) * count,
            calls,
            self,
        )
        return self._chain


class OverTime:
    """The chain of the ``worn`` components over time from a start, whose
    ``runs`` are followed: what its states and its moves count for is given
    with each question (``Columns``)."""

    def __init__(self, runs: Runs):
        self.runs = runs
        self._kept: Dict[tuple, Any] = {}

    def spans(self, x: np.ndarray) -> np.ndarray:
        """The end of the span that each of the times ``x`` is in."""
        longest = _any_lives.longest(self.runs.units)
        if not longest:
            return np.full(len(x), math.inf)
        with np.errstate(divide="ignore"):
            before = np.floor(np.log(longest / x) / math.log(_SPAN) + 1e-9)
        ends = longest * _SPAN ** -np.clip(before, 0.0, _SPANS)
        return np.where(before < 0.0, math.inf, ends)

    def at(self, level: Level, last: float = math.inf) -> Any:
        """The chances of its places as they are followed at a ``level``,
        for the times up to the ``last``."""
        if (level, last) not in self._kept:
            self._kept[level, last] = self._followed(level, last)
        return self._kept[level, last]

    def _followed(self, level: Level, last: float) -> Any:
        return Carried(self.runs.units, self.runs.found, level, last)


class _Constant:
    """What ``Carried`` gives, of chances that stay as they are."""

    def __init__(self, carried: Carried):
        self.short = carried.short
        self.chances, self.often = carried.for_ever()

    def at(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ones = np.ones(len(x))
        return np.outer(ones, self.chances), np.outer(ones, self.often)

    def until(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return np.outer(x, self.chances), np.outer(x, self.often)

    def follow(self, until: float) -> np.ndarray:
        return np.empty(0)


class Settled(OverTime):
    """The same from the long run, in which it stays."""

    def spans(self, x: np.ndarray) -> np.ndarray:
        return np.full(len(x), math.inf)

    def _followed(self, level: Level, last: float) -> Any:
        return _Constant(super()._followed(level, last))


class Columns:
    """What ``_chain_transient.Uniformized`` gives, of a chain followed over
    time (``OverTime``): the sums, over the chances of its states and over
    how often its moves are made, of what each counts for, a column for each
    of ``columns``: an array of a value for each state, or ``Moved``, of one
    for each move."""

    def __init__(self, over: OverTime, columns: Sequence[Any]):
        self.over = over
        states, moves = [], []
        shares = over.runs.shares
        for column in columns:
            made = isinstance(column, Moved)
            values = np.asarray(column.weights if made else column, float)
            values = values.reshape(len(values), -1)
            other = np.zeros(
                (shares[0 if made else 1].shape[1], values.shape[1])
            )
            if made and column.states is not None:
                other = np.reshape(column.states, other.shape)
            states.append(other if made else values)
            moves.append(values if made else other)
        self.states = shares.states @ np.hstack(states)
        self.moves = shares.moves @ np.hstack(moves)

    def _summed(self, x, read, least) -> np.ndarray:
        """The sums, ``read`` of each level's chain at the times ``x``, once
        two levels agree to ``RTOL`` of what they add up, or ``least``."""
        x = np.asarray(x, dtype=float).ravel()
        out = np.empty((len(x), self.states.shape[1]))
        spans = self.over.spans(x)
        for last in np.unique(spans):
            on, sizes = spans == last, np.empty(0)

            def value(level: Level) -> Tuple[np.ndarray, np.ndarray]:
                nonlocal sizes
                carried = self.over.at(level, last)
                chances, often = getattr(carried, read)(x[on])
                sizes = np.abs(chances) @ np.abs(self.states)
                sizes += np.abs(often) @ np.abs(self.moves)
                sizes = np.maximum(sizes, least(carried, x[on]) / RTOL)
                got = chances @ self.states + often @ self.moves
                return got, np.zeros(got.shape)

            out[on] = _any_lives.settled(value, RTOL, lambda got: sizes)
        return out

    def values(self, x) -> np.ndarray:
        """Each column's sum at each of the times ``x`` (rows)."""
        made = np.any(self.moves, axis=0)
        return self._summed(
            x,
            "at",
            lambda carried, x: np.where(made, _LEAST / carried.short, _LEAST),
        )

    def integrals(self, x) -> np.ndarray:
        """Each column's integral from 0 to each of the times ``x`` (rows):
        of what moves count for, their expected count before it."""
        made = np.any(self.moves, axis=0)
        return self._summed(
            x,
            "until",
            lambda carried, x: np.where(made, _LEAST, _LEAST * x[:, None]),
        )

    @functools.cached_property
    def settle(self) -> float:
        """When its chances are as they will be: never, as far as is told."""
        return math.inf

    def knots(self, start: float, stop: float) -> np.ndarray:
        """Times between which the sums are smooth."""
        at = self.over.at(_any_lives.LEVELS[0]).follow(stop)
        return at[(at > start) & (at < stop)]


# -- a diagram's -------------------------------------------------------------


def _built(rbd, nodes: list, broken) -> WornChain:
    """The chain of the ``nodes``, with those ``broken`` held down. Raise
    ``Unaffordable`` if they come to too many states."""
    units, told = _first_failure.told_apart(
        rbd, nodes, {}, broken, for_ever=True
    )
    _, shared = _first_failure.causes(rbd, nodes)
    return WornChain(
        tuple(nodes),
        units,
        told,
        _first_failure.alike_to(rbd, nodes, {}, anywhere=True),
        [group for _, _, group in shared],
        rbd.repair_crews,
        frozenset(broken),
    )


def _kept(rbd, working, broken) -> WornChain:
    """``_built``, of the components that the crews work on but for those
    held ``working`` or ``broken``: once, and kept."""
    forced = {*working, *broken}
    nodes = [n for n in _crews._crew_chain_nodes(rbd) if n not in forced]
    key = (rbd.repair_crews, tuple(nodes), frozenset(broken))
    cache = rbd._cache.kept("worn_chains")
    if key not in cache:
        cache[key] = _built(rbd, nodes, broken)
    return cache[key]


def require(rbd) -> None:
    """Raise if the crews' chain does not follow the lives and repairs: a
    time with no distribution function, a share of lives that are over as
    they begin or of repairs that never end, a common-cause group that splits
    the failures of members that wear, or too many states at the second of
    the levels, as two have to agree."""
    refuse = _crews._no_crew_chain
    for delay in _crews._delays(rbd):
        if delay is not None and not callable(getattr(delay, "ff", None)):
            refuse(
                rbd,
                "it follows repairs that are not exponential over time, and "
                "how long the crews take to come has no distribution function "
                "(ff) to take it from",
            )
    for node in _crews._crew_chain_nodes(rbd):
        component = rbd.components[node]
        for what, model in (
            ("life", component.reliability),
            ("repair times", component.time_to_replace),
        ):
            if not callable(getattr(model, "ff", None)):
                refuse(
                    rbd,
                    "it follows lives and repairs that are not exponential "
                    f"over time, and the {what} of component {node!r} have no "
                    "distribution function (ff) to take them from",
                )
        if float(np.ravel(component.reliability.ff(np.zeros(1)))[0]) > 0.0:
            refuse(
                rbd,
                "beside lives or repairs that are not exponential, it has no "
                "place for a life with a share of units dead on arrival, as "
                f"component {node!r} has",
            )
        if never_fails(component.time_to_replace) > 0.0:
            refuse(
                rbd,
                "beside lives or repairs that are not exponential, it has no "
                "place for repairs that may never end, as those of component "
                f"{node!r} may not",
            )
    _first_failure.causes(rbd, _crews._crew_chain_nodes(rbd))
    try:
        _kept(rbd, (), ()).late.at(_any_lives.LEVELS[1])
    except Unaffordable as error:
        refuse(rbd, f"{error}, with lives or repairs that are not exponential")


def of(rbd, working, broken) -> CrewChain:
    """The crews' chain of a diagram whose lives or repairs are not all
    exponential (``require``), in the long run, leaving out the nodes held
    ``working`` or ``broken`` (see ``_crews._crew_chain``)."""
    try:
        return _kept(rbd, working, broken).chain()
    except (Unaffordable, NotSettled) as error:
        raise NotSettled(
            f"{_crews._can_wait(rbd)}, and its long run could not be worked "
            f"out: {error} Simulate the system with availability() or "
            "cost()."
        ) from None


def started(rbd, chain: CrewChain, states: dict) -> OverTime:
    """The ``chain`` over time, from its components' ``states``. Raise
    ``KeyError`` if it never comes to them."""
    worn, nodes = chain.worn, list(chain.nodes)
    starts = [states.get(node) for node in nodes]
    if worn.start is None or worn.start[0] != starts:
        units, told = _first_failure.told_apart(
            rbd, nodes, states, worn.broken
        )
        alike = _first_failure.alike_to(rbd, nodes, states, anywhere=True)
        worn.start = starts, OverTime(worn.followed(units, told, alike))
    return worn.start[1]
