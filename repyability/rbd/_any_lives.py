"""The first failure of a system whose components' lives and repairs are of
any kind.

Its states are those of the crews' chain (``_crew_chain._enumerate``), up to
the system's first failure: which components are up, which are in repair and
which wait, in the order the crews take them. Beside them a state says how
far each life and each repair under way, a *run*, has gone:

- **A run whose start is known**, the life or the repair that a component
  has under way at the start, is over by any time with a chance that is
  known: its own distribution's, from its age then. A state says only that
  it goes on, and what is followed is the chance of the state *given that*
  the runs known in it go on. As one ends, or another ends it, its own
  distribution says how likely that is, and so the chance of a failure
  within hours of the start keeps its digits, however small.
- **A run that begins later**, the next life of a component repaired, is a
  sum of a few exponentials (``_exponentials``): a state says which of them
  it is in, and it ends at that one's rate. So is the first life of a
  component whose speed others change (``dependencies.Ties``), whose age is
  then not known by the clock.
- **Components that are alike** are counted: a state says how many of them
  are in each kind of run and in each of its terms, not which. For four of
  them that is a few thousand states, where told apart there are a hundred
  thousand.

A state's chance therefore follows linear equations, with constant rates
between the states that know the same runs, and what comes in from those
that know more. They are solved a step at a time, the states that know the
most first (as a known run never comes back): on each step their chances are
polynomials, by the discontinuous Galerkin method with Radau's points (which
loses nothing in a step far longer than a repair), and what the known runs
bring is integrated against their distributions, whatever their densities.
The matrix of rates is never formed: a run's end takes its terms together,
and the next one's beginning shares them out, so each is a small matrix for
one component beside the identity for the rest. The equations of a step are
solved by GMRES, from the states' shares of the chance as they are: a system
that seldom fails comes to shares that do not change, and its later steps,
each as long as it lasts, then take next to no work. A step is taken as long
as no place's chance, nor that the system has failed, is off by more than a
share of itself (``Level.step``), anywhere in it: such a polynomial is off
most where the step begins, by the jump there, and what a state is off by
fades as fast as that state is left.

``Level``s say how close the exponentials and the steps are, and in how many
pieces at least the ages before a jump are taken (a fixed repair's, say): the
values are worked out at one after another until two agree (``settled``).
"""

import functools
import math
from collections import Counter
from itertools import combinations_with_replacement
from typing import (
    Any,
    Callable,
    Dict,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from repyability.rbd import _crew_chain as crew_chain
from repyability.rbd._exponentials import (
    Exponentials,
    Time,
    at_rate,
    exponentials,
    gauss,
    lagrange,
    radau,
)
from repyability.rbd._phase_type import NotSettled, Phases, Unaffordable

#: The most states of the crews' chain that are looked through, and the most
#: states, each with its runs' terms, whose chances are followed.
MOST_PLACES = 20_000
MOST_STATES = 60_000
#: The most work done to follow them: in each round of the equations of a
#: step, their states, and so many more for the round itself.
_WORK, _ROUND = 2_000_000_000, 10_000
#: The points of a step, and where in it how far off it is is looked at.
_POINTS = 4
_WITHIN = np.array([0.0, 0.25, 0.6, 0.9])
#: The least step, always taken: at the start as a share of the shortest
#: typical run (and of the level's step, so that no two levels take the same
#: ones: they would agree in an error of theirs), and later on of the time
#: gone.
_FIRST, _NEXT = 1e-13, 1e-12
#: The most rounds that a step's equations are solved in, how close to, and
#: how far off they may be left where rounding allows no closer (as shares
#: of the chances).
_SOLVES, _CLOSE, _SETTLED = 200, 1e-12, 1e-8
#: The least that the tolerance of a life that others may hurry is made.
_HURRIED = 1e-4
#: How many of the shortest typical run is as good as for ever.
_FOR_EVER = 1e250
#: A state of a chance below this (of a chance of 1, or of its group's) is
#: not followed closely; a system that lasts with a chance below ``_ENDED``
#: has ended; and one below ``_NOTHING`` is as good as none.
_FAINT, _ENDED, _NOTHING = 1e-14, 1e-18, 1e-200

#: Which component, and which of its kinds of run.
Kind = Tuple[int, int]


class Level(NamedTuple):
    """How closely runs are followed: the exponentials to within ``tol``,
    written on pieces of so many ``points``, so many ``parts`` before a jump,
    and each ``step`` to within that share of every place's chance, and of
    that of a failure."""

    tol: float
    step: float
    points: int
    parts: int


#: The levels the values are worked out at, one after another.
LEVELS = (
    Level(1e-3, 1e-2, 6, 1),
    Level(1e-4, 3e-3, 7, 2),
    Level(1e-5, 1e-3, 8, 3),
    Level(1e-6, 3e-4, 9, 4),
)


class Unit(NamedTuple):
    """A component as it is followed: the times of its kinds of run, its
    ``lives`` first and then its repairs; which of them, if any, are
    ``known`` from the start; how much faster than the clock its lives may
    run where others change their speed (``fastest``; 0 where they do not);
    and what the crews' chain is told of it, each kind a phase of its own
    (``life`` and ``job``)."""

    times: List[Time]
    lives: int
    known: Tuple[int, ...]
    fastest: float
    life: Phases
    job: crew_chain.Job


def longest(units: Sequence[Unit]) -> float:
    """Up to which time the lives of the ``units`` that others change are all
    but over (0 with none)."""
    return max(
        (
            time.typical / unit.fastest
            for unit in units
            if unit.fastest
            for time in unit.times[: unit.lives]
            if not time.rate and time.typical < math.inf
        ),
        default=0.0,
    )


def kinds(count: int) -> Phases:
    """So many kinds of run as the crews' chain takes them: the last is the
    one that begins anew."""
    return Phases((1.0,) * count, (1.0,) * count, fresh=count - 1)


# -- the moves ---------------------------------------------------------------


class Told(NamedTuple):
    """The crews' chain with every component told apart: the kind of run
    that each (columns) is in in each state (-1: it waits), and whether that
    is a life; who waits, in order; the chances of starting in the first
    states; and the moves: from, to, their rate for a run that ends, whose
    run it is (-1: a shared cause strikes), which of the ``causes`` (the
    components that fail together) it is, if a failure, and how many times
    it ``calls`` a call-out crew."""

    kinds: np.ndarray
    up: np.ndarray
    queues: List[Tuple[int, ...]]
    starts: np.ndarray
    source: np.ndarray
    target: np.ndarray
    rate: np.ndarray
    whose: np.ndarray
    strikes: np.ndarray
    causes: List[Tuple[int, ...]]
    calls: np.ndarray


def told_apart(
    units: Sequence[Unit],
    priorities: Sequence[float],
    crews: int,
    call_when: int,
    shared: Sequence[tuple],
    starts: Sequence[Tuple[float, Tuple[int, ...]]],
    ties,
) -> Told:
    """The crews' chain of the ``units``, from the ``starts``: each a chance
    and those down then."""
    chances, down = zip(*starts)
    lives, jobs = [unit.life for unit in units], [unit.job for unit in units]
    moves = crew_chain._enumerate(
        lives,
        jobs,
        priorities,
        crews,
        call_when,
        MOST_PLACES,
        shared,
        starts=[(places, ()) for places in down],
        ties=ties,
    )
    states = moves.states
    if len(states) >= MOST_PLACES:
        raise Unaffordable(
            "Its components may be up, in repair or waiting in more than "
            f"{MOST_PLACES:,} ways"
        )
    runs = np.array(moves.phases, dtype=np.intp).reshape(
        len(states), len(units)
    )
    up = np.ones(runs.shape, dtype=bool)
    for s, (serving, queue) in enumerate(states):
        for i in serving:
            runs[s, i] += units[i].lives
        runs[s, list(queue)] = -1
        up[s, list(serving + queue)] = False
    owner = moves.components
    return Told(
        runs,
        up,
        [queue for _, queue in states],
        np.array(chances),
        moves.sources,
        moves.targets,
        moves.rates(crew_chain.driving(lives, jobs, shared)),
        np.where(owner < len(units), owner, -1),
        moves.strikes,
        moves.causes,
        moves.calls,
    )


def beside(told: Told, chain, first: np.ndarray) -> Tuple[Told, Unit]:
    """``told`` with a standby group's own ``chain`` beside it (or a Markov
    component's), which starts in its states with the chances ``first``: one
    component more, each state of whose chain is a kind of run."""
    from scipy import sparse

    rates = sparse.csr_matrix(chain.generator).toarray()
    np.fill_diagonal(rates, 0.0)
    count, size, unit = len(rates), len(told.kinds), told.kinds.shape[1]
    leaves, every = rates.sum(axis=1), np.arange(count)
    a, b = np.nonzero(rates)
    at = np.arange(size)[:, None] * count
    more = size * len(a)
    after = Told(
        np.column_stack([told.kinds.repeat(count, 0), np.tile(every, size)]),
        np.column_stack(
            [told.up.repeat(count, 0), np.tile(chain.up.astype(bool), size)]
        ),
        [queue for queue in told.queues for _ in every],
        np.multiply.outer(told.starts, first).ravel(),
        np.append(told.source[:, None] * count + every, at + a),
        np.append(told.target[:, None] * count + every, at + b),
        np.append(
            told.rate.repeat(count), np.tile(rates[a, b] / leaves[a], size)
        ),
        np.append(told.whose.repeat(count), np.full(more, unit)),
        np.append(told.strikes.repeat(count), np.full(more, -1)),
        told.causes,
        np.append(told.calls.repeat(count), np.zeros(more)),
    )
    return after, Unit(
        [at_rate(rate) for rate in leaves],
        count,
        (),
        0.0,
        kinds(1),
        crew_chain.as_job(math.inf),
    )


class Move(NamedTuple):
    """A run's end (or a shared cause's strike), so many times as fast as
    the run ends (``rate``): from which place to which (None: the system has
    failed), the run that ends of itself (``own``), those that are struck
    with it, and those that begin."""

    source: int
    target: Optional[int]
    rate: float
    own: Optional[Kind]
    struck: Tuple[Kind, ...]
    begun: Tuple[Kind, ...]


class Places(NamedTuple):
    """The states the system is up in, alike components counted: how many
    there are in each kind of run, the moves between them, and the chances
    of starting in them; and the place of each of them as it is
    ``counted``."""

    runs: List[Tuple[Tuple[Kind, int], ...]]
    moves: List[Move]
    starts: Dict[int, float]
    place: Dict[tuple, int]


def counted(told: Told, alike: Sequence[int], state: int) -> tuple:
    """A state with every component told apart as its place is known: how
    many of those ``alike`` are in each kind of run, and who waits."""
    runs = Counter(
        (alike[i], int(kind))
        for i, kind in enumerate(told.kinds[state])
        if kind >= 0
    )
    return tuple(sorted(runs.items())), tuple(
        alike[i] for i in told.queues[state]
    )


def moved(
    told: Told,
    alike: Sequence[int],
    k: int,
    source: int,
    target: Optional[int],
) -> Move:
    """The ``k``-th move with every component told apart, as one from the
    place ``source`` to the place ``target``."""
    before, after = (
        told.kinds[each[k]] for each in (told.source, told.target)
    )
    own = int(told.whose[k])
    struck = {own}
    if told.strikes[k] >= 0:
        up = told.up[told.source[k]]
        struck = {i for i in told.causes[told.strikes[k]] if up[i]}
    return Move(
        source,
        target,
        float(told.rate[k]),
        None if own < 0 else (alike[own], int(before[own])),
        tuple(sorted((alike[i], int(before[i])) for i in struck - {own})),
        tuple(
            (alike[i], int(after[i]))
            for i in range(len(after))
            if after[i] >= 0 and (i in struck or before[i] < 0)
        ),
    )


def places(told: Told, alike: Sequence[int], works: Callable) -> Places:
    """The states reached before the system fails, ``alike`` the first
    component that each is alike to, and ``works`` whether the system does
    for rows of which components are up."""
    fails = ~works(told.up)[told.target]
    for cause, members in enumerate(told.causes):
        # A repair in no time brings the system back at the instant that it
        # fails, which no state shows.
        at = np.flatnonzero(told.strikes == cause)
        up = told.up[told.source[at]]
        up[:, list(members)] = False
        fails[at] |= ~works(up)
    order = np.argsort(told.source, kind="stable")
    ends = np.searchsorted(told.source[order], np.arange(len(told.kinds) + 1))
    index: Dict[tuple, int] = {}
    first: List[int] = []

    def place(state: int) -> int:
        """Of a state with every component told apart."""
        found = counted(told, alike, state)
        if found not in index:
            index[found] = len(first)
            first.append(state)
        return index[found]

    starts: Dict[int, float] = {}
    for state in np.flatnonzero(works(told.up[: len(told.starts)])).tolist():
        if told.starts[state] > 0.0:
            start = place(state)
            starts[start] = starts.get(start, 0.0) + float(told.starts[state])
    moves: List[Move] = []
    here = 0
    while here < len(first):
        before = told.kinds[first[here]]
        for k in order[ends[first[here]] : ends[first[here] + 1]]:
            own = int(told.whose[k])
            if any(
                alike[i] == alike[own] and before[i] == before[own]
                for i in range(own)
            ):
                continue  # One that is alike stands for them all.
            target = None if fails[k] else place(told.target[k])
            moves.append(moved(told, alike, k, here, target))
        here += 1
    return Places([runs for runs, _ in index], moves, starts, index)


# -- the runs' terms ----------------------------------------------------------


class Run(NamedTuple):
    """A kind of run in its terms: their ``rates``, the share of a run that
    ``begins`` in each, and what each counts for in what is ``left`` of it
    and in how fast it ``ends``. One known from the start has one term, which
    does not end of itself."""

    rates: np.ndarray
    begins: np.ndarray
    left: np.ndarray
    ends: np.ndarray

    def lasting(self, ages: np.ndarray) -> np.ndarray:
        """The chance that one is still under way at each of the ages."""
        going = np.exp(-np.multiply.outer(ages, self.rates))
        return np.real(going @ (self.begins * self.left))


def _in_terms(terms: Exponentials) -> Run:
    # Each share halved between where a run begins and what it counts for,
    # so that neither is large.
    root = np.sqrt(terms.shares.astype(complex))
    return Run(terms.rates.astype(complex), root, root, root * terms.rates)


_ONE = np.ones(1, dtype=complex)
_KNOWN = Run(np.zeros(1, dtype=complex), _ONE, _ONE, _ONE)


@functools.lru_cache(maxsize=None)
def _ways(terms: int, units: int) -> np.ndarray:
    """The ways that so many alike ``units`` may be in so many ``terms``,
    counted (rows: the units' terms, in order)."""
    ways = list(combinations_with_replacement(range(terms), units))
    return np.array(ways, dtype=np.intp).reshape(len(ways), units)


@functools.lru_cache(maxsize=None)
def _one_fewer(terms: int, units: int) -> Tuple[np.ndarray, ...]:
    """For each way that so many alike units may be in the terms, and each
    term that one of them is in: the way, that of the others, the term, and
    how many are in it."""
    others = {tuple(way): k for k, way in enumerate(_ways(terms, units - 1))}
    found = [
        (k, others[(*way[:at], *way[at + 1 :])], way[at], way.count(way[at]))
        for k, way in enumerate(map(tuple, _ways(terms, units)))
        for at in range(units)
        if at == 0 or way[at] != way[at - 1]
    ]
    return tuple(np.array(column, dtype=np.intp) for column in zip(*found))


class _Matrix(NamedTuple):
    """A small matrix's entries, and its shape."""

    row: np.ndarray
    col: np.ndarray
    value: np.ndarray
    shape: Tuple[int, int]


def _kept(size: int) -> _Matrix:
    every = np.arange(size)
    return _Matrix(every, every, np.ones(size), (size, size))


def _beside(parts: Sequence[_Matrix]) -> _Matrix:
    """The Kronecker product of the ``parts``."""
    row = col = np.zeros(1, dtype=np.intp)
    value, rows, cols = _ONE, 1, 1
    for part in parts:
        row = np.add.outer(row * part.shape[0], part.row).ravel()
        col = np.add.outer(col * part.shape[1], part.col).ravel()
        value = np.multiply.outer(value, part.value).ravel()
        rows, cols = rows * part.shape[0], cols * part.shape[1]
    return _Matrix(row, col, value, (rows, cols))


# -- the chances -------------------------------------------------------------


class _Moves:
    """Moves that end the same runs known from the start, to places that
    know the same number of them: the entries of the matrix that takes the
    runs that end out of the states, to what is ``left`` of them, and of the
    one that puts in those that begin."""

    def __init__(self):
        self.out: List[tuple] = []
        self.into: List[tuple] = []
        self.left: Dict[tuple, int] = {}
        self.size = 0

    def matrices(self, states: int) -> tuple:
        """The two, transposed: what they do to the chances."""
        from scipy import sparse

        def matrix(entries, rows: int, cols: int):
            row, col, value = map(np.concatenate, zip(*entries))
            return sparse.csr_matrix((value, (row, col)), (rows, cols))

        return (
            matrix(self.out, self.size, states),
            matrix(self.into, states, self.size),
        )


class _Step(NamedTuple):
    """A step taken: when it ``begins`` and how ``long`` it is; what has been
    counted (``Followed.gone``) at its start and its end; and, at its start
    and its points, what is kept of the chances (``Followed._kept``) and how
    fast what is counted comes (``Followed.coming``)."""

    begins: float
    long: float
    gone: Tuple[np.ndarray, np.ndarray]
    lasts: np.ndarray
    comes: np.ndarray


def _unhurried(time: Time, last: float, by: float) -> float:
    """Which share of the lives that are over by the age ``by``, to which
    others may hurry them, are so by ``last``: as much closer are they
    followed, to be as close where nothing hurries them."""
    alone, hurried = time.over(np.array([last, by]))
    return max(alone / hurried, _HURRIED) if hurried else 1.0


class Paces(NamedTuple):
    """When the steps that a chain is followed by end, and the times at which
    one does whatever their lengths. With a lever moved a little for a slope,
    it is followed by the same ones, as with its own what each value is off
    by would change from one move to the next."""

    stops: List[float]
    ends: List[float]

    def moved(self, stops: List[float]) -> List[float]:
        """When they end with the ``stops`` at other times."""
        if stops == self.stops or len(stops) != len(self.stops):
            return self.ends if stops == self.stops else []
        far = 1.0 + max(self.ends + self.stops)
        old, new = [*self.stops, far], [*stops, far]
        new[-1] += stops[-1] - self.stops[-1]
        return np.interp(self.ends, old, new).tolist()


class Followed:
    """The chances of the ``found`` places of ``units``, whose runs are
    followed at a ``level``; those by a ``last`` time alone, if given, for
    components whose lives others make run faster or slower. What is made of
    them says which moves it counts (``_counted_as``) and what it keeps of
    the chances (``_kept``). Raise ``Unaffordable`` if they are too many."""

    #: How many different things its moves are counted as.
    counts = 1

    def __init__(
        self,
        units: Sequence[Unit],
        found: Places,
        level: Level,
        last: float = math.inf,
        most: int = MOST_STATES,
        paced: Optional[Paces] = None,
    ):
        self.units, self.places, self.level = units, found, level
        #: The most states it takes.
        self.most = most
        self.now, self.over = 0.0, not found.runs
        self.gone = np.zeros(self.counts)
        self.steps: List[_Step] = []
        self.work = 0
        if found.runs:  # (none where it is down at the start)
            self._runs(last)
            self._lay_out()
            self._matrices()
            self._begin()
            #: When its steps end, and have to (those that are given).
            self.paces = Paces([*self.stops], [])
            self.paced = paced.moved(self.stops) if paced else []

    def _counted_as(self, number: int) -> Optional[int]:
        """What the move of this ``number`` is counted as (None: it is
        not)."""
        raise NotImplementedError

    def _kept(self, chance: np.ndarray) -> np.ndarray:
        """What is kept of the states' chances, given that the runs known in
        each group of places go on: a row, or more, of a value for each
        group."""
        raise NotImplementedError

    def _runs(self, last: float) -> None:
        """Each kind of run in its terms, and those known from the start in
        the order in which their ends are taken at one instant: lives, then
        repairs."""
        used = sorted({kind for runs in self.places.runs for kind, _ in runs})
        times = {(i, k): self.units[i].times[k] for i, k in used}
        short = min([time.typical for time in times.values()], default=1.0)
        self.short = short if short < math.inf else 1.0
        self.known = sorted(
            (kind for kind in used if kind[1] in self.units[kind[0]].known),
            key=lambda kind: (kind[1] >= self.units[kind[0]].lives, kind),
        )
        self.clocks = [times[kind] for kind in self.known]
        self.runs: Dict[Kind, Run] = dict.fromkeys(self.known, _KNOWN)
        told: Dict[tuple, Run] = {}
        for kind in used:
            if kind in self.runs:
                continue
            unit, time = self.units[kind[0]], times[kind]
            life, by, tol = kind[1] < unit.lives, math.inf, self.level.tol
            if last < math.inf:
                by = last
                if unit.fastest and life:
                    by = last * max(unit.fastest, 1.0)
                    tol *= _unhurried(time, last, by)
            if (id(time), by, life) not in told:
                told[id(time), by, life] = _in_terms(
                    exponentials(
                        time,
                        tol,
                        self.level.tol * self.short,
                        self.level.points,
                        self.level.parts,
                        by,
                        life,
                    )
                )
            self.runs[kind] = told[id(time), by, life]

    def _size(self, kind: Kind, units: int) -> int:
        return math.comb(len(self.runs[kind].rates) + units - 1, units)

    def _lay_out(self) -> None:
        """Where the chances of each place's states are: the places that
        know the most runs first (a layer), and those that know the same
        ones together (a group)."""
        runs = self.places.runs
        sizes = [
            math.prod(self._size(kind, m) for kind, m in each) for each in runs
        ]
        self.size = sum(sizes)
        if self.size > self.most:
            raise Unaffordable(
                "Its components' lives and repairs are followed over "
                f"{self.size:,} states, more than the {self.most:,} it "
                "takes"
            )
        known = np.array(
            [[dict(each).get(kind, 0) for kind in self.known] for each in runs]
        ).reshape(len(runs), len(self.known))
        order = np.lexsort((*known.T, -known.sum(axis=1)))
        self.offset = np.empty(len(runs), dtype=np.intp)
        ends = np.cumsum(np.array(sizes)[order])
        self.offset[order] = ends - np.array(sizes)[order]
        #: The first state of each place, in their order, and its group; the
        #: first place of each group, how many of each known run it has, and
        #: its first state; and the slice of the states of each layer.
        self.first = self.offset[order]
        changes = np.any(np.diff(known[order], axis=0) != 0, axis=1)
        self.group = np.concatenate([[0], np.cumsum(changes)])
        self.starts = np.concatenate([[0], np.flatnonzero(changes) + 1])
        self.knows = known[order][self.starts]
        self.group_first = self.first[self.starts]
        self.group_of = np.empty(len(runs), dtype=np.intp)
        self.group_of[order] = self.group
        count = self.knows.sum(axis=1)
        layers = np.flatnonzero(np.diff(count)) + 1
        self.layer_of = np.concatenate([[0], np.cumsum(np.diff(count) != 0)])
        edges = [0, *self.group_first[layers], self.size]
        self.layers = [slice(a, b) for a, b in zip(edges[:-1], edges[1:])]
        #: The first states of each layer's groups, and of its places, in it.
        self.parts = [
            [
                first[np.searchsorted(first, a) : np.searchsorted(first, b)]
                - a
                for first in (self.group_first, self.first)
            ]
            for a, b in zip(edges[:-1], edges[1:])
        ]

    def _own(self, place: int) -> slice:
        at = self.offset[place]
        size = math.prod(
            self._size(kind, m) for kind, m in self.places.runs[place]
        )
        return slice(at, at + size)

    def _mass(self, runs) -> np.ndarray:
        """What each state of so many units in each kind of run counts for
        in the chance of them all."""
        out = _ONE
        for kind, m in runs:
            run = self.runs[kind]
            ways = _ways(len(run.rates), m)
            out = np.multiply.outer(out, run.left[ways].prod(axis=1)).ravel()
        return out

    def _taken(self, kind: Kind, m: int, own: int, struck: int) -> _Matrix:
        """What takes out of a kind's ``m`` units any one that ends of itself
        (``own``) and then so many that are struck, each a given one."""
        run = self.runs[kind]
        if not own + struck:
            return _kept(self._size(kind, m))
        from scipy import sparse

        out = None
        for units in range(m, m - own - struck, -1):
            way, other, term, count = _one_fewer(len(run.rates), units)
            any_one = own and units == m
            weights = run.ends if any_one else run.left / units
            shape = self._size(kind, units), self._size(kind, units - 1)
            one = sparse.csr_matrix(
                (count * weights[term], (way, other)), shape
            )
            out = one if out is None else out @ one
        entries = sparse.coo_matrix(out)
        return _Matrix(entries.row, entries.col, entries.data, entries.shape)

    def _put(self, kind: Kind, m: int, begun: int) -> _Matrix:
        """What puts so many units more in a kind of run, to make ``m``."""
        run = self.runs[kind]
        if not begun:
            return _kept(self._size(kind, m))
        from scipy import sparse

        out = None
        for units in range(m - begun + 1, m + 1):
            way, other, term, _ = _one_fewer(len(run.rates), units)
            shape = self._size(kind, units - 1), self._size(kind, units)
            one = sparse.csr_matrix((run.begins[term], (other, way)), shape)
            out = one if out is None else out @ one
        entries = sparse.coo_matrix(out)
        return _Matrix(entries.row, entries.col, entries.data, entries.shape)

    def _matrices(self) -> None:
        """How the chances move (see the module's notes)."""
        from scipy import sparse

        runs = self.places.runs
        self.mass = np.concatenate(
            [self._mass(runs[p]) for p in np.argsort(self.offset)]
        )
        self.decay = np.zeros(self.size, dtype=complex)
        #: How fast each state's chance leaves its group, but by the ends of
        #: runs known from the start.
        self.leaves = np.zeros(self.size, dtype=complex)
        number = {kind: i for i, kind in enumerate(self.known)}
        flows: Dict[tuple, _Moves] = {}
        comes: Dict[tuple, list] = {}
        speeds: Dict[tuple, float] = {}
        for k, move in enumerate(self.places.moves):
            source, here = self._own(move.source), runs[move.source]
            struck = Counter(move.struck)
            left = Counter(dict(here))
            left.subtract(struck)
            if move.own is None:
                self.decay[source] += move.rate
            else:
                left[move.own] -= 1
                at = move.source, move.own
                speeds[at] = speeds.get(at, 0.0) + move.rate
            rest = tuple((kind, left[kind]) for kind, _ in here if left[kind])
            taken = _beside(
                [
                    self._taken(kind, m, kind == move.own, struck[kind])
                    for kind, m in here
                ]
            )
            rows, value = source.start + taken.row, move.rate * taken.value
            own = number.get(move.own, -1) if move.own else -1
            hit = tuple(sorted(number[i] for i in move.struck if i in number))
            what = self._counted_as(k)
            leaves = own < 0 and (move.target is None or bool(hit))
            if leaves or what is not None:
                gone = value * self._mass(rest)[taken.col]
                if leaves:
                    np.add.at(self.leaves, rows, gone)
                if what is not None:
                    key = what, self.group_of[move.source], own
                    comes.setdefault(key, []).append((rows, gone))
            if move.target is None:
                continue
            layer = self.layer_of[self.group_of[move.target]]
            flow = flows.setdefault((layer, own, hit), _Moves())
            begun = Counter(move.begun)
            there = move.target, tuple(sorted(begun.items()))
            if there not in flow.left:
                flow.left[there] = flow.size
                put = _beside(
                    [
                        self._put(kind, m, begun[kind])
                        for kind, m in runs[move.target]
                    ]
                )
                flow.into.append(
                    (
                        self.offset[move.target] + put.col,
                        flow.size + put.row,
                        put.value,
                    )
                )
                flow.size += put.shape[0]
            flow.out.append((flow.left[there] + taken.col, rows, value))
        for place, each in enumerate(runs):
            going = np.zeros(1, dtype=complex)
            for kind, m in each:
                rates = self.runs[kind].rates
                going = np.add.outer(
                    going,
                    speeds.get((place, kind), 0.0)
                    * rates[_ways(len(rates), m)].sum(axis=1),
                ).ravel()
            self.decay[self._own(place)] += going
        self.within: List[Optional[tuple]] = [None] * len(self.layers)
        self.into: List[list] = [[] for _ in self.layers]
        for (layer, own, hit), flow in flows.items():
            out, into = flow.matrices(self.size)
            into = into[self.layers[layer]]
            if own < 0 and not hit:
                self.within[layer] = out[:, self.layers[layer]], into
            else:
                self.into[layer].append((own, hit, out, into))
        #: How fast what is counted comes from each state, a row for each
        #: thing counted, group of places and known run whose end it is by
        #: (-1: another's).
        self.comes = np.array(list(comes), dtype=np.intp).reshape(-1, 3)
        self.coming = sparse.csr_matrix((len(comes), self.size), dtype=complex)
        if comes:
            row = np.concatenate(
                [
                    np.full(len(rows), i)
                    for i, each in enumerate(comes.values())
                    for rows, _ in each
                ]
            )
            cols, values = (
                np.concatenate(
                    [part[k] for each in comes.values() for part in each]
                )
                for k in (0, 1)
            )
            self.coming = sparse.csr_matrix(
                (values, (row, cols)), self.coming.shape
            )
        #: The known runs that go on in each (but for the one that ends).
        self.others = self.knows[self.comes[:, 1]].copy()
        ended = np.flatnonzero(self.comes[:, 2] >= 0)
        self.others[ended, self.comes[ended, 2]] -= 1

    # -- in time

    def _begin(self) -> None:
        # (Of a shorter one, too much may be how an age is rounded.)
        rounded = max((time.least for time in self.clocks), default=0.0)
        self.long = self.least = max(
            _FIRST * self.level.step * self.short, rounded / self.level.step
        )
        self.chance = np.zeros(self.size, dtype=complex)
        for place, chance in self.places.starts.items():
            put = _beside(
                [self._put(kind, m, m) for kind, m in self.places.runs[place]]
            )
            self.chance[self.offset[place] + put.col] = chance * put.value
        breaks = [time.breaks for time in self.clocks]
        self.stops = np.unique(np.concatenate([[0.0], *breaks])).tolist()

    def _known_at(self, t: np.ndarray) -> np.ndarray:
        """The chances that each known run (rows) is over at each time, and
        that it goes on."""
        both = [
            [np.asarray(f(t), dtype=float) for f in (time.over, time.left)]
            for time in self.clocks
        ]
        shape = 2, len(self.clocks), len(t)
        return np.swapaxes(np.reshape(both, (shape[1], 2, shape[2])), 0, 1)

    def _advance(self) -> None:
        """Take a step (and first what happens at the very instant that it
        begins)."""
        points, weights, against = gauss()
        if self.stops and self.now == self.stops[0]:
            self.stops.pop(0)
            before = max(np.nextafter(self.now, -1.0), 0.0)
            known = self._known_at(np.array([before]))
            if self.now == 0.0:
                known[0], known[1] = 0.0, 1.0
            after = self._known_at(np.array([self.now]))
            share = np.concatenate([[0.0], points, [1.0]])
            for i in np.flatnonzero(after[0] > known[0]):
                # So many of the runs end now, one after another.
                ending = np.repeat(known, len(share), axis=2)
                ending[:, i] += (after - known)[:, i] * share
                self._take(*self._stepped(0.0, ending))
                known[:, i] = after[:, i]
        least = max(self.least, _NEXT * self.now)
        taken = len(self.steps)
        given = self.paced[taken] if taken < len(self.paced) else None
        while True:
            if self.work > _WORK:
                raise Unaffordable(
                    "Its lives are of so wide a spread, or its first failure "
                    "is so far off, that it takes too many steps to follow"
                )
            long, end = self.long, self.now + self.long
            stop = self.stops[0] if self.stops else math.inf
            if given is not None:
                long, end = given - self.now, given
            elif end >= stop or end + least >= stop:
                long, end = stop - self.now, stop
            at = np.concatenate(
                [[self.now], self.now + long * points, [np.nextafter(end, 0)]]
            )
            known = self._known_at(at)
            chances, gone = self._stepped(long, known)
            off = max(
                self._off(chances, long, known[1, :, :1]),
                self._off_counted(chances, gone, long, known),
            )
            room = self.level.step / max(off, 1e-300)
            if off <= self.level.step or long <= 2.0 * least or given:
                break
            # At most half as long, so that a step to a stop is one no more.
            less = min(0.5, max(0.1, 0.8 * room ** (1.0 / _POINTS)))
            self.long = max(less * long, least)
        grown = long * min(4.0, 0.9 * room ** (1.0 / _POINTS))
        self.long = max(grown, self.long if end == stop else least)
        rates = [self.coming @ y for y in (self.chance, *chances)]
        lasts = [self._kept(y) for y in (self.chance, *chances)]
        self.steps.append(
            _Step(
                self.now,
                long,
                (self.gone, gone[-1]),
                np.moveaxis(np.real(lasts), 0, -1),
                np.real(rates).T,
            )
        )
        self.paces.ends.append(end)
        self._take(chances, gone)
        self.now = end
        # (Before what happens at the very end of the step.)
        self.over = self._ended(
            self._going(self.knows, known[1, :, -1:])[:, 0]
        )

    def _take(self, chances: np.ndarray, gone: np.ndarray) -> None:
        self.chance, self.gone = chances[-1], gone[-1]

    def _ended(self, going: np.ndarray) -> bool:
        """Whether there is nothing more to follow after the last step,
        ``going`` the chance that the known runs of each group go on."""
        return False

    @staticmethod
    def _going(counts: np.ndarray, left: np.ndarray) -> np.ndarray:
        """The chance that so many of each known run (columns) go on, each
        with the chance ``left`` (rows; at any number of times)."""
        return np.prod(left ** counts[:, :, None], axis=1)

    @staticmethod
    def _ending(known: np.ndarray) -> np.ndarray:
        """The weights, at Gauss's points, of integrals over the ends of the
        known runs (rows), from the chances (``_known_at``) at a step's
        start, at those points and at its end: from those that each is over,
        or that it goes on, whichever is less."""
        over, left = known
        less = np.where(over[:, -1:] <= 0.5, over, -left)
        return less @ gauss()[2].T

    def _stepped(self, long: float, known: np.ndarray) -> tuple:
        """The chances of the states at the points of a step from now, and
        what has been counted by them (columns); ``known`` gives the chances
        of the known runs (``_known_at``) at its start, at Gauss's points and
        at its end."""
        points, weights, _, begins = radau(_POINTS)
        passing, rates, into, out = _stages()
        x, share, _ = gauss()
        shapes = lagrange(points, x)
        ends = np.vstack([long * share, self._ending(known)])
        left = known[1, :, 1:-1]
        out_of = np.empty((_POINTS, self.size), dtype=complex)
        out_of[:] = 0.0
        for layer, at in enumerate(self.layers):
            given = np.multiply.outer(begins, self.chance[at])
            for own, hit, taken, put in self.into[layer]:
                by = ends[own + 1] * np.prod(left[list(hit)], axis=0)
                flow = put @ (taken @ out_of.T)
                given = given + (shapes * by) @ shapes.T @ flow.T
            given = into @ (given / weights[:, None])
            solved = [
                self._solved(layer, rate, long, one)
                for rate, one in zip(rates, given)
            ]
            out_of[:, at] = out @ np.array(solved)
        coming = np.real(self.coming @ out_of.T) @ shapes
        coming *= ends[self.comes[:, 2] + 1] * self._going(self.others, left)
        counted = np.zeros((self.counts, len(x)))
        np.add.at(counted, self.comes[:, 0], coming)
        gained = shapes @ counted.T
        before = np.multiply.outer(begins, self.gone)
        return out_of, np.linalg.solve(passing, before + gained)

    def _solved(
        self, layer: int, rate: complex, long: float, given: np.ndarray
    ) -> np.ndarray:
        """The chances ``y`` of a layer's states for which ``y (rate + long
        (decay - moves)) = given``."""
        from scipy.sparse.linalg import LinearOperator, gmres

        at = self.layers[layer]
        by = 1.0 / (rate + long * self.decay[at])
        found = given * by
        self.work += _ROUND + len(found)
        within = self.within[layer]
        if within is None or long == 0.0 or not found.any():
            return found
        taken, put = within
        groups, own = self.parts[layer]
        came = np.add.reduceat(given * self.mass[at], groups)
        leaves = rate * self.mass[at] + long * self.leaves[at]

        def every(values: np.ndarray, first: np.ndarray) -> np.ndarray:
            """A value for each part of the states, at them all."""
            return np.repeat(values, np.diff(np.append(first, len(found))))

        def balanced(y: np.ndarray) -> np.ndarray:
            """``y`` with as much in each group, whose equations are its own,
            as came to it less what left: over a step far longer than a
            repair the others hardly say how much."""
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                share = came / np.add.reduceat(y * leaves, groups)
            return y * every(np.where(np.isfinite(share), share, 1), groups)

        def moved(y: np.ndarray) -> np.ndarray:
            self.work += _ROUND + len(y)
            return by * (long * (put @ (taken @ y)))

        # From the shares of the states now, which in the long run do not
        # change: first each group to its scale, and then each place to its
        # own, as the chance of one that takes several failures is tiny.
        solved = balanced(self.chance[at])
        scales = [np.full(len(found), _NOTHING)]
        for first in (groups, own):
            after = found + moved(solved)
            size = np.maximum(np.abs(solved), np.abs(after))
            size = every(np.maximum.reduceat(size, first), first)
            scale = np.maximum(size, _FAINT * scales[-1])
            scales.append(scale)
            more, _ = gmres(
                LinearOperator(
                    (len(found),) * 2,
                    lambda y: y - moved(y * scale) / scale,
                    dtype=complex,
                ),
                (after - solved) / scale,
                rtol=0.0,
                atol=_CLOSE,
                restart=_SOLVES,
                maxiter=1,
            )
            solved = solved + more * scale
        off = np.linalg.norm((found + moved(solved) - solved) / scales[1])
        if not off <= _SETTLED:
            raise Unaffordable("The equations of its states do not settle")
        return balanced(solved)

    def _off(self, chances, long: float, left: np.ndarray) -> float:
        """How far off a step is, as the most of any place's chance at the
        time, but for what the equations are not solved to. A step is off
        where it begins, in each state by itself: what is off fades as fast
        as that state is left, so that what cancels out in a place where the
        step begins may not do so within it."""
        points, _, _, begins = radau(_POINTS)
        states = np.vstack([self.chance, chances])
        jump = (begins @ chances - self.chance) * self.mass
        fading = np.exp(-long * np.multiply.outer(_WITHIN, self.decay))
        off = np.abs(np.add.reduceat(fading * jump, self.first, axis=1))
        through = lagrange(np.append(0.0, points), _WITHIN)
        there = np.abs(
            np.add.reduceat(through.T @ states * self.mass, self.first, axis=1)
        )
        size = there.max(axis=0)
        going = self._going(self.knows, left)[:, 0]
        live = size * going[self.group] > _FAINT
        whole = np.maximum.reduceat(size, self.starts)[self.group]
        off = np.maximum(off - _CLOSE * whole, 0.0)[:, live]
        with np.errstate(divide="ignore", invalid="ignore"):
            share = off / there[:, live]
        return float(np.where(off > 0.0, share, 0.0).max(initial=0.0))

    def _off_counted(self, chances, gone, long: float, known) -> float:
        """The same of what is counted, where it is to be held to it."""
        return 0.0

    # -- the answers

    def _follow(self, until: float) -> None:
        while not self.over and self.now <= min(until, _FOR_EVER * self.short):
            self._advance()

    def edges(self) -> np.ndarray:
        """The times that its steps so far begin at."""
        return np.array([step.begins for step in self.steps])


class AnyLives(Followed):
    """The chances of the places up to the system's first failure."""

    exact = False

    def __init__(
        self,
        units: Sequence[Unit],
        found: Places,
        level: Level,
        last: float = math.inf,
    ):
        super().__init__(units, found, level, last)
        self.at_start = float(sum(found.starts.values()))
        if found.runs:
            self._count()

    def _counted_as(self, number: int) -> Optional[int]:
        return 0 if self.places.moves[number].target is None else None

    def _kept(self, chance: np.ndarray) -> np.ndarray:
        """The chance of each group of places, given that the runs known in
        it go on, and what else is ``counted`` in it (rows)."""
        counted = self.counted * (chance * self.mass)
        return np.add.reduceat(counted, self.group_first, axis=1)

    def _ended(self, going: np.ndarray) -> bool:
        return bool(self.steps[-1].lasts[0, :, -1] @ going < _ENDED)

    def _count(self) -> None:
        """What is counted of the states beside their chances (``tail``)."""
        #: The lives that their terms alone follow.
        self.later = [
            (i, k)
            for (i, k), run in self.runs.items()
            if run is not _KNOWN
            and k < self.units[i].lives
            and not self.units[i].times[k].rate
        ]
        up, under = np.zeros((2, len(self.later), len(self.places.runs)))
        for place, each in enumerate(self.places.runs):
            for (i, k), m in each:
                for row, (unit, life) in enumerate(self.later):
                    if unit == i and k < self.units[i].lives:
                        up[row, place] += m
                        under[row, place] += m * (k == life)
        down = up.max(axis=1, keepdims=True, initial=0.0) - up
        # (Mended at once, a unit is never down, and may begin at any time.)
        down[~down.any(axis=1)] = 1.0
        #: Rows, for each state: one; how many units are in each of those
        #: lives; and how many are down that may begin it.
        rows = np.vstack([np.ones((1, up.shape[1])), under, down])
        order = np.argsort(self.offset)
        sizes = np.diff([*self.offset[order], self.size])
        self.counted = np.repeat(rows[:, order], sizes, axis=1)

    def _off_counted(self, chances, gone, long: float, known) -> float:
        """How far off the chance is that the system has failed by each time
        in the step: at first that is far less than any place's, and as large
        a share of theirs would be many times it."""
        points, _, _, begins = radau(_POINTS)
        x, share, _ = gauss()
        ends = np.vstack([long * share, self._ending(known)])
        ends = ends[self.comes[:, 2] + 1] * self._going(
            self.others, known[1, :, 1:-1]
        )
        jump = begins @ chances - self.chance
        fading = np.exp(-long * np.multiply.outer(x, self.decay)) * jump
        off = np.sum(np.real(self.coming @ fading.T) * ends, axis=0)
        close = _CLOSE * (abs(self.coming) @ np.abs(chances).max(axis=0))
        off = np.maximum(
            np.cumsum(np.abs(off)) - np.cumsum(close @ np.abs(ends)), 0.0
        )
        through = lagrange(np.append(0.0, points), x)
        failed = np.append(self.gone, gone) @ through
        return float((off / np.maximum(failed, _FAINT)).max())

    # -- the answers

    def chances(self, x: np.ndarray, to_end: bool = False) -> np.ndarray:
        """The chance of no failure by each time, and that of one, each
        worked out as itself."""
        flat = np.ravel(np.asarray(x, dtype=float))
        left, gone = np.zeros(flat.shape), np.full(flat.shape, self.at_start)
        self._follow(float(flat.max(initial=0.0)))
        begins = np.array([step.begins for step in self.steps])
        which = np.searchsorted(begins, flat, side="right") - 1
        inside = (flat < self.now) | (not self.over)
        for k in np.unique(which[inside]):
            at = np.flatnonzero(inside & (which == k))
            left[at] = self._counts(self.steps[k], flat[at])[0]
            gone[at] = self._gone(self.steps[k], flat[at])
        few = gone < left
        left = np.where(few, self.at_start - gone, left)
        gone = np.where(few, gone, self.at_start - left)
        out = np.stack([left, 1.0 - self.at_start + gone])
        return out.reshape(2, *np.shape(x))

    def tail(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The chance of no failure by each time, as far as it is followed,
        and about how far off a small one is. The terms of a later life
        follow it to a share of all lives, and a tiny chance of lasting may
        be that of a few, far longer than the rest: so what the terms are off
        by at the time is taken as a share of what they leave of the lives
        under way, by when those may have begun: the part of those lives in
        which there has been no failure."""
        there = np.flatnonzero(self.over | (x <= self.now))
        lasts, off = np.ones(x.shape), np.zeros(x.shape)
        lasts[there] = self.chances(x[there])[0]
        # (Of a life's, fewer than 1e-2 of the tolerance outlast its terms.)
        small = np.flatnonzero(lasts < 1e-2)
        if not small.size or not self.steps:
            return lasts, off
        nodes, weights, _ = gauss()
        at = np.array([s.begins + s.long * nodes for s in self.steps])
        long = np.array([s.long * weights for s in self.steps]).ravel()
        begins = np.concatenate(
            [self._counts(*each) for each in zip(self.steps, at)], axis=1
        )[1 + len(self.later) :]
        # (Once it is over, as its last step began.)
        then = np.minimum(x, self.edges()[-1]) if self.over else x
        which = np.searchsorted(self.edges(), then, side="right") - 1
        for j in small:
            before = at.ravel()[at.ravel() < then[j]]
            under = self._counts(self.steps[which[j]], then[[j]])[1:, 0]
            for (i, k), many, down in zip(self.later, under, begins):
                run, left = self.runs[i, k], self.units[i].times[k].left
                began = (down * long)[: len(before)]
                lives = run.lasting(then[j] - before) @ began
                wrong = left(x[j] - before) - run.lasting(x[j] - before)
                # (All of them at most, as where only rounding is left.)
                part = min(abs(many) / lives, 1.0) if lives > 0.0 else 1.0
                off[j] += part * (np.abs(wrong) @ began)
        return lasts, off

    def _counts(self, step: _Step, x: np.ndarray) -> np.ndarray:
        """The chance of no failure by times in a step, before it is taken
        from that of one, and what else is ``counted``, without one
        (rows)."""
        points = np.append(0.0, radau(_POINTS)[0])
        s = np.minimum((x - step.begins) / step.long, 1.0)
        going = self._going(self.knows, self._known_at(x)[1])
        return np.sum(step.lasts @ lagrange(points, s) * going, axis=1)

    def _gone(self, step: _Step, x: np.ndarray) -> np.ndarray:
        """The chance of a failure by times in a step, before it is taken
        from that of none."""
        points = np.append(0.0, radau(_POINTS)[0])
        nodes, weights, _ = gauss()
        s = np.minimum((x - step.begins) / step.long, 1.0)
        # What fails from the step's start to each time, and to its end.
        s = np.append(s, 1.0)[:, None]
        ages = np.concatenate([np.zeros_like(s), s * nodes, s], axis=1)
        at = step.begins + step.long * ages
        at[:, -1] = np.maximum(np.nextafter(at[:, -1], 0.0), at[:, 0])
        known = self._known_at(at.ravel()).reshape(2, -1, *at.shape)
        ends = [s * step.long * weights]
        ends += [self._ending(known[:, i]) for i in range(len(self.known))]
        rates = step.comes @ lagrange(points, ages[:, 1:-1].ravel())
        left_then = known[1, :, :, 1:-1].reshape(-1, rates.shape[1])
        failing = (
            rates
            * np.array(ends)[self.comes[:, 2] + 1].reshape(rates.shape)
            * self._going(self.others, left_then)
        )
        by = failing.sum(axis=0).reshape(len(s), -1).sum(axis=1)
        before, after = (float(gone[0]) for gone in step.gone)
        share = by[:-1] / by[-1] if by[-1] > 0.0 else np.zeros(len(x))
        return before + (after - before) * share

    def ends(self) -> bool:
        """Whether the system is sure to fail. It may last for ever if it can
        come to places that it neither fails in nor leaves while the runs
        that may never end go on: but not if such runs begin in them again
        and again, as one that does end is then sure to come."""
        from scipy import sparse
        from scipy.sparse.csgraph import connected_components

        if not self.places.runs:
            return True

        def never(kind: Kind) -> float:
            return self.units[kind[0]].times[kind[1]].never

        leave: Dict[int, List[Move]] = {}
        for move in self.places.moves:
            if move.own is None or never(move.own) < 1.0:
                leave.setdefault(move.source, []).append(move)
        reached = list(self.places.starts)
        there = set(reached)
        for place in reached:
            for move in leave.get(place, []):
                if move.target is not None and move.target not in there:
                    there.add(move.target)
                    reached.append(move.target)
        going = [
            move
            for place in reached
            for move in leave.get(place, [])
            if move.own is None or never(move.own) == 0.0
        ]
        # (Each once: scipy 1.13.0 never ends on one given twice.)
        ways = {(m.source, m.target) for m in going if m.target is not None}
        source, target = np.reshape(sorted(ways), (-1, 2)).astype(int).T
        size = len(self.places.runs)
        _, among = connected_components(
            sparse.csr_matrix(
                (np.ones(len(ways)), (source, target)), (size,) * 2
            ),
            connection="strong",
        )
        left = {
            among[move.source]
            for move in going
            if move.target is None
            or among[move.target] != among[move.source]
            or any(0.0 < never(kind) < 1.0 for kind in move.begun)
        }
        return all(among[place] in left for place in reached)

    def mean(self) -> float:
        """The mean time to the failure: inf if it may never come."""
        if self.at_start == 0.0:
            return 0.0
        if not self.ends():
            return math.inf
        self._follow(math.inf)
        if not self.over:
            return math.inf  # (as good as)
        x, weights, _ = gauss()
        begins, long = (
            np.array([getattr(step, name) for step in self.steps])
            for name in ("begins", "long")
        )
        left = self.chances(begins[:, None] + long[:, None] * x)[0]
        return float(long @ left @ weights)


@functools.lru_cache(maxsize=None)
def _stages() -> Tuple[np.ndarray, ...]:
    """How what is at a step's points comes from its start: the matrix of
    passing on, and its eigenvalues and vectors (over the points' weights),
    and these inverted."""
    _, weights, slopes, _ = radau(_POINTS)
    passing = -(slopes * weights[:, None]).T
    passing[-1, -1] += 1.0
    rates, vectors = np.linalg.eig(passing / weights[:, None])
    return passing, rates, np.linalg.inv(vectors), vectors


def settled(
    value: Callable[[Any], Tuple[np.ndarray, np.ndarray]],
    rtol: float,
    size: Callable[[np.ndarray], np.ndarray],
    levels: Sequence[Any] = LEVELS,
    advice: str = "",
) -> np.ndarray:
    """The values that ``value`` gives at one of the ``levels`` after
    another, with about how far off each is known to be: each from the first
    at which that is within half of ``rtol * size(values)`` and that agrees
    on it with the level before to within the whole, but for what that one is
    known to be off by. Raise ``NotSettled`` where none does, or a level is
    too large to work out, with what its caller may do (``advice``)."""
    out = before = known = np.empty(0)
    left = np.empty(0, dtype=bool)
    short, reached = "", "it could take none"
    for level in levels:
        try:
            got, off = value(level)
        except Unaffordable as error:
            short = f"{error}: "
            break
        if not left.size:
            out, left = got.copy(), np.ones(got.shape, dtype=bool)
            reached = "it could take only one"
        else:
            with np.errstate(invalid="ignore"):
                apart = np.abs(got - before) / size(got)
            apart[got == before] = 0.0
            told = off <= 0.5 * rtol * size(got)
            out[left] = got[left]
            left &= ~(told & (apart <= rtol + known / size(got)))
            if not left.any():
                return out
            reached = (
                f"the last two it could take agree to {apart[left].max():.1e} "
                f"of their size, not to {rtol:g}{advice}"
                if told[left].all()
                else "so small a chance of lasting so long comes of a few "
                "long lives, which they do not follow closely enough"
            )
        before, known = got, off
    raise NotSettled(
        f"{short}Lives and repairs that are not exponential are followed "
        "closer and closer, until two levels in a row agree, and "
        f"{reached}."
    )
