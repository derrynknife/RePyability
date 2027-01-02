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
two agree on it to ``RTOL`` of itself. Of the long run, which is kept whole,
these are the chances that components are down together and how often that
comes about (``WornChain.chain``).
"""

import math
from collections import Counter
from functools import cached_property
from itertools import product
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from repyability.rbd import _any_lives, _crews, _first_failure
from repyability.rbd._any_lives import (
    Followed,
    Level,
    Move,
    Paces,
    Places,
    Told,
    Unit,
    counted,
    moved,
    places,
)
from repyability.rbd._crew_chain import CrewChain, Moved, State
from repyability.rbd._exponentials import gauss, lagrange, radau
from repyability.rbd._model_utils import is_nudging, never_fails
from repyability.rbd._phase_type import NotSettled, Unaffordable

#: How close two levels have to come, as a share of each value. The value is
#: the second's, and each level is some five times as close as the one before,
#: or more (``test_each_level_is_closer``), so that it is then right to some
#: 6e-4 of itself at worst, and mostly to 1e-4.
RTOL = 3e-3
#: The level that the values of a slope are worked out at. A slope may be what
#: is left of much larger parts of it, which the steps above all have to keep;
#: and the exponentials of a closer one have some that rounding makes.
_SLOPED = Level(1e-5, 1e-4, 8, 3)
#: The least chance (and count) that the levels have to agree on a share of.
_LEAST = 1e-12
#: The step that what begins is taken to the long run by, as a multiple of
#: the shortest typical run, at first and at last, and how much longer each
#: is than the one before. At the last, nothing that changes at all is still
#: on its way, and what one step more changes is how closely a step's
#: equations can be solved: at most so much of each chance (``_SAME``).
_SOON, _LATE, _LONGER, _SAME = 1.0, 1e18, 100.0, 1e-4
#: Of a life that is followed for ever, a small share is ended only as closely
#: as all are. So up to the longest typical one (``OverTime.longest``) a span
#: of time is followed by itself, by the lives' ages up to its end, each so
#: many times as long as the one before: so many of them, and as many more as
#: there are from the shortest typical life to the longest. So the first ends
#: some millionths into the shortest life.
_SPAN, _SPANS = 8.0, 6
#: At how many times of a span two levels have to agree, and how long before
#: the shortest typical run the first of them is with no spans.
_TRIED, _EARLY = 5, 16.0
#: The most states that the long run is worked out for, in some fifteen
#: seconds and half a GB: over time there are many steps, and fewer states
#: (``_any_lives.MOST_STATES``).
_MOST_FOR_EVER = 200_000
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
        most: int = _any_lives.MOST_STATES,
        paced: Optional[Paces] = None,
    ):
        self.counts = len(found.moves)
        super().__init__(units, found, level, last, most, paced)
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
        of the first order, which hardly says where they come from; from
        states that it does not leave for good."""
        kept = self._kept_for_good()
        if not kept.all():
            self.chance = np.where(kept, 1.0 / self.mass, 0.0) / kept.sum()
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
            size = np.maximum(np.abs(after), _LEAST)
            if np.all(np.abs(after - before) <= _SAME * size):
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

    def _kept_for_good(self) -> np.ndarray:
        """Which states are of the one set that it never leaves once there
        (or all, if there are more such sets): where a part may never fail,
        say, those with such a one in."""
        from scipy import sparse
        from scipy.sparse.csgraph import connected_components

        if self.within[0] is None:
            return np.ones(self.size, dtype=bool)
        # Each move is from a state to what is left of it, and on to another.
        taken, put = (sparse.csr_matrix(each != 0) for each in self.within[0])
        ways = sparse.block_array([[None, taken.T], [put.T, None]]).tocoo()
        count, among = connected_components(
            sparse.csr_matrix(ways, dtype=float), connection="strong"
        )
        kept = np.ones(count, dtype=bool)
        leaves = among[ways.row] != among[ways.col]
        kept[among[ways.row[leaves]]] = False
        states = among[: self.size]
        if len(np.unique(states[kept[states]])) != 1:
            return np.ones(self.size, dtype=bool)
        return kept[states]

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
        begins, later = self.edges(), x > 0.0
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
                dense[i + 1, later[on]] = time.dense(x[on][later[on]])
            comes = comes * dense[self.comes[:, 2] + 1]
            for what, each in zip(self.comes[:, 0], comes):
                often[on, what] += each
        often[~later] = self._at_first()
        return chances, often

    def _at_first(self) -> np.ndarray:
        """How often each move is made just after the start: every run then
        goes on as its time says it does from its own start, which its
        exponentials follow only to a share of what ends later."""
        often = np.zeros(self.counts)
        for number, move in enumerate(self.places.moves):
            rate = move.rate * self.places.starts.get(move.source, 0.0)
            if rate and move.own is not None:
                unit, kind = move.own
                time = self.units[unit].times[kind]
                assert time.dense is not None
                many = dict(self.places.runs[move.source])[move.own]
                rate *= many * float(time.dense(np.zeros(1))[0])
            often[number] = rate
        return often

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
    all told apart, its places with those ``alike`` counted, how the one is
    made of the other; and of the chain as it is asked about, the ``keys``
    of its moves (``WornChain._keys``) and which components are ``down`` in
    its states (rows)."""

    units: List[Unit]
    told: Told
    found: Places
    shares: _Shares
    keys: Tuple[tuple, ...]
    down: np.ndarray


class Ways:
    """How the chains of some components, from one start, are followed while
    a slope is taken: the level that each question is answered at, and the
    steps. The first of its values says, and the others, with a lever moved a
    little, are followed in the same way (their diagrams share what is
    ``kept``): each in one of its own, what it is off by would change from one
    to the next, and pass for a slope."""

    def __init__(self, rbd, nodes, broken: frozenset, starts=()):
        self.kept = rbd._cache.kept("worn_ways")
        self.key = (
            rbd.repair_crews,
            tuple(nodes),
            broken,
            tuple(map(repr, starts)),
        )

    def given(self, *what) -> Any:
        """That of ``what`` (None: it has none yet, or no slope is taken)."""
        return self.kept.get((self.key, what)) if is_nudging() else None

    def take(self, way, *what) -> Any:
        """``way``, which is that of ``what`` from now on."""
        if is_nudging():
            self.kept.setdefault((self.key, what), way)
        return way

    def level(self, reached: Level, *what) -> Level:
        """The level that ``what`` is answered at, where its values settled
        at the one ``reached``: that, or while a slope is taken a level of its
        own."""
        if not is_nudging():
            return reached
        return self.take(_SLOPED, "level", *what)


class WornChain:
    """The chain of the ``units`` with every component told apart
    (``_first_failure.told_apart``, ``for_ever``), for the ``nodes`` they
    are, whose common-cause groups are ``groups`` many, those ``alike`` to an
    earlier one counted with it. ``crews`` is how many there are without the
    one called out, and ``vital`` the nodes (their places) that have to be
    down together for anything to come of it: the system's minimal cut sets,
    say; None where that may be any of them."""

    def __init__(
        self,
        nodes: tuple,
        units: List[Unit],
        told: Told,
        alike: Sequence[int],
        group_of: Sequence[int],
        crews: int,
        broken: frozenset,
        ways: Ways,
        vital: Optional[Sequence[Collection[int]]] = None,
    ):
        self.nodes, self.crews, self.broken = nodes, crews, broken
        self.told, self.units, self.alike = told, units, alike
        self.vital = vital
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
        #: The chain in its long run, in which it stays.
        self.ways = ways
        self.late = Settled(self.followed(units, told, alike), ways)
        #: The last start it was followed from.
        self.start: Optional[Tuple[list, OverTime]] = None
        self._chains: Dict[bool, CrewChain] = {}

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
            found.place[counted(told, alike, state)]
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
        shares = _Shares(states, moves)
        return Runs(units, told, found, shares, tuple(self.moves), ~self.up())

    def up(self) -> np.ndarray:
        """Which components (columns) work in each state."""
        up = np.ones((len(self.index), len(self.nodes)), dtype=bool)
        for s, (serving, queue) in enumerate(self.index):
            up[s, list(serving + queue)] = False
        return up

    def _together(self, each: bool) -> List[List[int]]:
        """The components (places) that may be down together in all that is
        asked of the long run: those of a ``vital`` set and of its parts, or
        any of them (``each``). Of those that are alike, which ones is no
        matter, and it is the first."""
        kinds: Dict[int, List[int]] = {}
        for place, kind in enumerate(self.alike):
            kinds.setdefault(kind, []).append(place)
        every = [range(len(self.nodes))]
        found = {
            many
            for places in (every if each or self.vital is None else self.vital)
            for many in product(
                *(
                    [(kind, n) for n in range(number + 1)]
                    for kind, number in sorted(
                        Counter(self.alike[i] for i in places).items()
                    )
                )
            )
        }
        return [
            [i for kind, n in many for i in kinds[kind][:n]]
            for many in sorted(found)
            if any(n for _, n in many)
        ]

    def _asked(self, each: bool) -> Tuple[np.ndarray, np.ndarray]:
        """What the long run is asked for, by what each of its states, and
        each of its moves, counts for in it (rows; and a column for each value
        of the one and of the other): the chance that components are down
        ``_together``, and how often each component, or shared cause, makes
        that so; that the call-out crew is there, and how often it is called;
        and the chance of ``each`` state."""
        source, target, whose, calls = self._made()
        down = ~self.up()
        # (Of no moves, where what is held down keeps all that there is down.)
        fails = np.array(
            [move[3] is not None for move in self.moves], dtype=bool
        )
        states = [
            np.array([len(serving) > self.crews for serving, _ in self.index])
        ]
        moves = [calls]
        for these in self._together(each):
            within: np.ndarray = np.all(down[:, these], axis=1)
            states.append(within)
            made = fails & within[target] & ~within[source]
            moves += [made & (whose == by) for by in np.unique(whose[made])]
        if each:
            states += list(np.eye(len(self.index)))
        return (
            np.stack(states, axis=1).astype(float),
            np.stack(moves, axis=1).astype(float),
        )

    def _made(self) -> Tuple[np.ndarray, ...]:
        """Of each move, from and to which state it is, whose it is and how
        many times it calls the call-out crew (see ``_keys``)."""
        source, target, whose, calls = (
            np.array([move[k] for move in self.moves], dtype=kind)
            for k, kind in ((0, int), (1, int), (2, int), (4, float))
        )
        return source, target, whose, calls

    def chain(self, each: bool = False) -> CrewChain:
        """The chain in the long run: its states' chances, and its moves at
        the rates they have then, of a level which the one before agrees with
        on all that the system turns on, or on ``each`` of the chances."""
        each = each or self.vital is None
        if each not in self._chains:
            self._chains[each] = self._settled(each)
        return self._chains[each]

    def _settled(self, each: bool) -> CrewChain:
        """See ``chain``."""
        of_states, of_moves = self._asked(each)
        probabilities = often = sizes = np.empty(0)
        reached = _any_lives.LEVELS[0]

        def value(level: Level) -> Tuple[np.ndarray, np.ndarray]:
            nonlocal probabilities, often, sizes, reached
            carried, reached = self.late.at(level), level
            states, moves = self.late.runs.shares
            probabilities = carried.chances @ states
            often = carried.often @ moves
            sums = probabilities @ of_states, often @ of_moves
            sizes = np.concatenate(
                [
                    np.maximum(np.abs(sums[0]), _LEAST),
                    np.maximum(np.abs(sums[1]), _LEAST / carried.short),
                ]
            )
            out = np.concatenate(sums)
            return out, np.zeros(out.shape)

        given = self.ways.given("level", each)
        if given is None:
            _any_lives.settled(value, RTOL, lambda got: sizes)
            given = self.ways.level(reached, each)
        if given != reached or not sizes.size:
            value(given)
        count = len(self.index)
        probabilities = np.maximum(probabilities, 0.0)
        probabilities /= probabilities.sum()
        source, target, whose, calls = self._made()
        causes = [move[3] for move in self.moves]
        # (Those that fail on their own come first among the causes.)
        place = {cause: k for k, cause in reversed([*enumerate(self.causes)])}
        strikes = np.array([place.get(cause, -1) for cause in causes])
        with np.errstate(divide="ignore", invalid="ignore"):
            rates = np.maximum(often, 0.0) / probabilities[source]
        rates = np.where(np.isfinite(rates), rates, 0.0)
        states = tuple(self.index)
        up = self.up()
        return CrewChain(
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
            worn=self,
        )


class OverTime:
    """The chain of the ``worn`` components over time from a start, whose
    ``runs`` are followed: what its states and its moves count for is given
    with each question (``Columns``)."""

    #: When its chances are as they will be: never, as far as is told.
    settle = math.inf

    def __init__(self, runs: Runs, ways: Ways, why: str = ""):
        self.runs, self.ways = runs, ways
        #: Why the components have a chain, for what cannot be worked out.
        self.why = why
        #: How long the longest of the lives that wear takes, typically (0
        #: with none).
        # (As it was, of one that a slope moves: the spans are the same.)
        times = [
            time
            for unit in runs.units
            for time in unit.times[: unit.lives]
            if not time.rate
        ]
        lives = [
            long
            for long in ((time.was or time).typical for time in times)
            if long < math.inf
        ]
        self.longest = max(lives, default=0.0)
        #: How many spans there are before it.
        self.before = _SPANS
        if lives:
            self.before += math.ceil(
                math.log(self.longest / min(lives)) / math.log(_SPAN)
            )
        self._kept: Dict[tuple, Any] = {}

    def ends(self) -> np.ndarray:
        """Where the spans end, but for the last, which does not."""
        if not self.longest:
            return np.empty(0)
        return self.longest * _SPAN ** -np.arange(self.before, -0.5, -1.0)

    def spans(self, x: np.ndarray) -> np.ndarray:
        """The end of the span that each of the times ``x`` is in."""
        ends = np.append(self.ends(), math.inf)
        return ends[np.searchsorted(ends * (1 + 1e-9), x)]

    def tried(self, last: float) -> np.ndarray:
        """The times of the span up to ``last`` at which two levels have to
        agree."""
        if last < math.inf:
            return last * np.geomspace(1.0 / _SPAN, 1.0, _TRIED)
        times = [time for unit in self.runs.units for time in unit.times]
        typical = [t.typical for t in times if 0.0 < t.typical < math.inf]
        if not typical:
            return np.ones(1)  # (Nothing happens, with every unit held.)
        start = self.longest or min(typical) / _EARLY
        return np.geomspace(start, _SPAN * max(start, *typical), 2 * _TRIED)

    def at(self, level: Level, last: float = math.inf) -> Any:
        """The chances of its places as they are followed at a ``level``,
        for the times up to the ``last``."""
        if (level, last) not in self._kept:
            self._kept[level, last] = self._followed(level, last)
        return self._kept[level, last]

    def _followed(self, level: Level, last: float) -> Any:
        paced = self.ways.given("steps", level, last)
        out = Carried(
            self.runs.units, self.runs.found, level, last, paced=paced
        )
        if self.runs.found.runs:
            self.ways.take(out.paces, "steps", level, last)
        return out


class _Constant:
    """What ``Carried`` gives, of chances that stay as they are in its long
    run (worked out when they are asked for)."""

    def __init__(self, carried: Carried):
        self.short = carried.short
        self._carried = carried

    @cached_property
    def _for_ever(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._carried.for_ever()

    @property
    def chances(self) -> np.ndarray:
        return self._for_ever[0]

    @property
    def often(self) -> np.ndarray:
        return self._for_ever[1]

    def at(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ones = np.ones(len(x))
        return np.outer(ones, self.chances), np.outer(ones, self.often)

    def until(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return np.outer(x, self.chances), np.outer(x, self.often)

    def follow(self, until: float) -> np.ndarray:
        return np.empty(0)


class Settled(OverTime):
    """The same from the long run, in which it stays."""

    settle = 0.0

    def tried(self, last: float) -> np.ndarray:
        return np.ones(1)

    def ends(self) -> np.ndarray:
        return np.empty(0)

    def _followed(self, level: Level, last: float) -> Any:
        units, found = self.runs.units, self.runs.found
        return _Constant(Carried(units, found, level, last, _MOST_FOR_EVER))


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
            if values.ndim == 1:
                values = values[:, None]
            other = np.zeros(
                (shares[0 if made else 1].shape[1], values.shape[1])
            )
            if made and column.states is not None:
                other = np.reshape(column.states, other.shape)
            states.append(other if made else values)
            moves.append(values if made else other)
        self.states = shares.states @ np.hstack(states)
        self.moves = shares.moves @ np.hstack(moves)
        #: Which columns count moves.
        self.made = np.any(self.moves, axis=0)
        self._levels: Dict[Tuple[str, float], Level] = {}

    def _told(self) -> tuple:
        """What tells these sums from others."""
        return self.states.tobytes(), self.moves.tobytes()

    def _sizes(self, chances: np.ndarray, often: np.ndarray) -> np.ndarray:
        """What the sums are worked out as a share of: what they add up."""
        out = np.abs(chances) @ np.abs(self.states)
        return out + np.abs(often) @ np.abs(self.moves)

    def _level(self, read: str, last: float) -> Level:
        """The level that the sums, ``read`` of its chain (``at`` a time or
        ``until`` it), are taken of up to the time ``last`` of a span: the
        second of two that agree to ``RTOL`` of what they add up at times of
        the chain's own, so that no value turns on which others are asked for,
        and those of a span run on smoothly from one time to the next."""
        if (read, last) not in self._levels:
            x = self.over.tried(last)
            sizes, reached = np.empty(0), _any_lives.LEVELS[0]

            def value(level: Level) -> Tuple[np.ndarray, np.ndarray]:
                nonlocal sizes, reached
                carried = self.over.at(level, last)
                chances, often = getattr(carried, read)(x)
                sizes = np.maximum(
                    self._sizes(chances, often),
                    self._least(read, x, carried.short),
                )
                reached = level
                sums = self._sums(chances, often)
                return sums, np.zeros(sums.shape)

            asked = read, last, *self._told()
            given = self.over.ways.given("level", *asked)
            try:
                if given is None:
                    _any_lives.settled(value, RTOL, lambda got: sizes)
                    given = self.over.ways.level(reached, *asked)
                self.over.at(given, last)
            except (Unaffordable, NotSettled) as error:
                raise _unsettled(
                    self.over.why, "states over time", error
                ) from None
            self._levels[read, last] = given
        return self._levels[read, last]

    def _least(self, read: str, x: np.ndarray, short: float) -> np.ndarray:
        """The least of each sum (columns) that the levels have to agree on
        at each of the times ``x`` (rows): ``_LEAST`` of a chance or a count,
        and of how often a move is made what comes to it by then, or in the
        ``short``est run."""
        if read == "until":
            return np.where(self.made, _LEAST, _LEAST * x[:, None])
        rate = _LEAST / np.minimum(x, short)
        return np.where(self.made, rate[:, None], _LEAST)

    def _summed(self, x, read: str, settled: str) -> np.ndarray:
        """The sums ``read`` at the times ``x``, of the levels at which those
        ``settled`` are (see ``_level``)."""
        x = np.asarray(x, dtype=float).ravel()
        out = np.empty((len(x), self.states.shape[1]))
        spans = self.over.spans(x)
        for last in np.unique(spans):
            carried = self.over.at(self._level(settled, last), last)
            chances, often = getattr(carried, read)(x[spans == last])
            out[spans == last] = self._sums(chances, often)
        return out

    def _sums(self, chances: np.ndarray, often: np.ndarray) -> np.ndarray:
        """The sums of what the states and the moves count for, given the
        chances and how often (rows). A move may come without bound at 0, of
        a life whose density has none there, and adds nothing to what it does
        not count for."""
        endless = np.isinf(often)
        sums = chances @ self.states
        if not endless.any():
            return sums + often @ self.moves
        sums = sums + np.where(endless, 0.0, often) @ self.moves
        for sign in (1.0, -1.0):
            any_such = endless.astype(float) @ (sign * self.moves > 0.0)
            sums[any_such > 0.0] += sign * math.inf
        return sums

    def values(self, x) -> np.ndarray:
        """Each column's sum at each of the times ``x`` (rows)."""
        return self._summed(x, "at", "at")

    def paces(self, x) -> np.ndarray:
        """``values``, for a sum over time: as close as the integrals need,
        by which two levels' rates of a move may not agree yet."""
        return self._summed(x, "at", "until")

    def integrals(self, x) -> np.ndarray:
        """Each column's integral from 0 to each of the times ``x`` (rows):
        of what moves count for, their expected count before it."""
        return self._summed(x, "until", "until")

    @property
    def settle(self) -> float:
        return self.over.settle

    def knots(self, start: float, stop: float) -> np.ndarray:
        """Times between which the sums are smooth: where the steps begin,
        and the spans."""
        at = self.over.at(_any_lives.LEVELS[0]).follow(stop)
        at = np.union1d(at, self.over.ends())
        return at[(at > start) & (at < stop)]


class Every(Columns):
    """The same with a column for the chance of each of its states, or
    (``made``) for how often each of its moves is made.

    A state is as close as a share of the chance of it or any worse, in which
    more is down: whatever fails in it fails in them. So is a failure, as a
    share of how often it is made from there. The repairs of a component that
    are soon over are as close as a share of all its moves, as whatever counts
    them counts its failures too."""

    def __init__(self, over: OverTime, made: bool = False):
        from scipy import sparse

        self.over = over
        self._levels = {}
        states, moves = over.runs.shares
        self.made = np.full((moves if made else states).shape[1], made)
        down = over.runs.down
        # A row for each state, of those as bad or worse.
        self._worse = np.all(down[None] >= down[:, None], axis=2).T.astype(
            float
        )
        self.states, self.moves = states, moves
        if not made:
            self.moves = sparse.csr_matrix((moves.shape[0], states.shape[1]))
            return
        self.states = sparse.csr_matrix((states.shape[0], moves.shape[1]))
        keys = over.runs.keys
        self._source = np.array([key[0] for key in keys], dtype=int)
        by = np.array([key[2] for key in keys], dtype=int)
        repairs = np.array([key[3] is None for key in keys], dtype=bool)
        self._beside = ((by[:, None] == by) & repairs).astype(float)

    def _told(self) -> tuple:
        return "every", bool(self.made.any())

    def _sizes(self, chances: np.ndarray, often: np.ndarray) -> np.ndarray:
        within = np.abs(chances) @ np.abs(self.over.runs.shares.states)
        worse = within @ self._worse
        if not self.made.any():
            return worse
        made = np.abs(often) @ np.abs(self.moves)
        more = np.ones(worse.shape)
        np.divide(worse, within, out=more, where=within > 0.0)
        return np.maximum(more[:, self._source] * made, made @ self._beside)


# -- a diagram's -------------------------------------------------------------


def _built(rbd, nodes: list, broken: frozenset) -> WornChain:
    """The chain of the ``nodes``, with those ``broken`` held down. Raise
    ``Unaffordable`` if they come to too many states."""
    units, told = _first_failure.told_apart(
        rbd, nodes, {}, broken, for_ever=True
    )
    _, shared = _first_failure.causes(rbd, nodes)
    cuts = _crews._cut_sets(rbd, nodes)
    place = {node: k for k, node in enumerate(nodes)}
    return WornChain(
        tuple(nodes),
        units,
        told,
        _first_failure.alike_to(rbd, nodes, {}, anywhere=True),
        [group for _, _, group in shared],
        rbd.repair_crews if rbd._crews_couple() else len(nodes),
        broken,
        Ways(rbd, nodes, broken),
        (
            None
            if cuts is None
            else [[place[n] for n in cut if n in place] for cut in cuts]
        ),
    )


def _kept(rbd, nodes: list, broken: frozenset) -> WornChain:
    """``_built``, once, and kept."""
    key = (rbd.repair_crews, tuple(nodes), broken)
    cache = rbd._cache.kept("worn_chains")
    if key not in cache:
        cache[key] = _built(rbd, nodes, broken)
    return cache[key]


def require(rbd, nodes: list, refuse: Callable[[str], None]) -> None:
    """Have ``refuse`` raise, given why, if the chain of the ``nodes`` does
    not follow their lives and repairs: a time with no distribution function,
    a share of lives that are over as they begin or of repairs that never
    end, a common-cause group that splits the failures of members that wear,
    or too many states at the second of the levels, as two have to agree."""
    _crews.require_comes(rbd, refuse)
    for node in nodes:
        component = rbd.components[node]
        for what, model in (
            ("life", component.reliability),
            ("repair times", component.time_to_replace),
        ):
            if not callable(getattr(model, "ff", None)):
                refuse(
                    "it follows lives and repairs that are not exponential "
                    f"over time, and the {what} of component {node!r} have no "
                    "distribution function (ff) to take them from"
                )
        if float(np.ravel(component.reliability.ff(np.zeros(1)))[0]) > 0.0:
            refuse(
                "beside lives or repairs that are not exponential, it has no "
                "place for a life with a share of units dead on arrival, as "
                f"component {node!r} has"
            )
        if never_fails(component.time_to_replace) > 0.0:
            refuse(
                "beside lives or repairs that are not exponential, it has no "
                "place for repairs that may never end, as those of component "
                f"{node!r} may not"
            )
    _first_failure.causes(rbd, nodes, refuse)
    try:
        _kept(rbd, nodes, frozenset()).late.at(_any_lives.LEVELS[1])
    except Unaffordable as error:
        said = str(error)
        refuse(
            f"{said[0].lower()}{said[1:]}, as how far each has gone is "
            "followed where they are not all exponential"
        )


def of(
    rbd,
    nodes: list,
    why: str,
    broken: Collection[Any] = (),
    each: bool = False,
) -> CrewChain:
    """The chain of the ``nodes``, whose lives or repairs are not all
    exponential (``require``), in the long run, with those ``broken`` held
    down (and left out), close on ``each`` of its states' chances or on what
    the system turns on (``WornChain.chain``). Raise ``NotSettled``, saying
    ``why`` they have a chain, if it cannot be worked out."""
    left = [node for node in nodes if node not in broken]
    try:
        worn = _kept(rbd, left, frozenset(broken))
        worn.late.why = why
        return worn.chain(each)
    except (Unaffordable, NotSettled) as error:
        raise _unsettled(why, "long run", error) from None


def _unsettled(why: str, what: str, error: Exception) -> NotSettled:
    """That ``what`` of a chain, there as ``why`` says, could not be worked
    out, for the ``error``."""
    said = str(error).rstrip(".")
    return NotSettled(
        f"{why}, and the {what} of their chain could not be worked out: "
        f"{said[0].lower()}{said[1:]}. Simulate the system with "
        "availability() or cost()."
    )


def started(rbd, chain: CrewChain, states: dict) -> OverTime:
    """The ``chain`` over time, from its components' ``states``. Raise
    ``KeyError`` if it never comes to them, and ``NotSettled`` if it cannot be
    followed."""
    worn, nodes = chain.worn, list(chain.nodes)
    why = worn.late.why
    starts = [states.get(node) for node in nodes]
    if worn.start is None or worn.start[0] != starts:
        try:
            units, told = _first_failure.told_apart(
                rbd, nodes, states, worn.broken
            )
        except Unaffordable as error:
            raise _unsettled(why, "states over time", error) from None
        alike = _first_failure.alike_to(rbd, nodes, states, anywhere=True)
        runs = worn.followed(units, told, alike)
        ways = Ways(rbd, nodes, worn.broken, starts)
        worn.start = starts, OverTime(runs, ways, why)
    return worn.start[1]
