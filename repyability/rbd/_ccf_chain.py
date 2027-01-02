"""Common-cause groups in a ``RepairableRBD`` (#136): which of a group's
members are down together, in the long run.

A group's members are identical units with a constant failure rate. Its
model (a ``BetaFactor``, ``MGL`` or ``AlphaFactor``, see ``ccf.py``)
splits that rate
between causes: each member's own, and shared ones, each a set of members
that one cause fails at once, with a share of the rate (``_causes``). Each
cause strikes as a Poisson process, and fails the members it names that
are up (those already down stay down). So each member on its own still
fails at its rate while it is up, and its own long-run values are as
without the group: what the group changes is which members are down
together.

- Members whose failures are revealed, each repaired at a constant rate,
  form a continuous-time Markov chain over which of them are down. Its
  long-run distribution is found by the GTH algorithm (Grassmann, Taksar
  and Heyman), which only adds, multiplies and divides positive numbers,
  so a small probability keeps its precision.
- Members whose failures are hidden are found by their tests, at their
  own offsets and intervals: a test finds a failure with the group's
  coverage (all the failures one cause makes are found alike, or missed
  alike), and a full test finds every one. A member is up, down until
  its next test, or down until its next full test (missed). Between tests
  the members only go down, and at a test the member tested is repaired
  if its failure is found; the state at any time is worked out by
  uniformization, a sum of positive terms again. Once every member has
  had a full test, the state no longer depends on where it started (each
  member is up after its full test, and from then on its state depends
  only on the causes and its own tests), so one period of the tests from
  all up reaches the long run, and a second gives the state at each time.
  A member whose tests or repairs take time (#220) has more levels: off
  line for a test while working (where it neither ages nor is struck),
  under a test while failed, and under repair. A test or repair of a fixed
  length ends at a fixed time after its test, as a test does; one of an
  exponential length at a rate, as a cause strikes. The share of them that
  take no time are over as they start: the member goes on at once to what
  comes next, its repair or its work. A test that falls in
  a member's own test or repair is not done. With those a repair can run
  on past a period's end, and past any number of tests, so the group
  settles only as fast as its repairs end: it is followed period after
  period until one ends in the states it began in, which is the long
  run's (``OverTime._until_it_repeats``).

The causes treat the members alike, so those with the same rates and the
same tests, started alike, need not be told apart: the chain counts how many
of each kind of them are at each level (see ``_ccf_states.Kinds``).

In the redundancy allocation (#158) a member may have copies, which join
its group (a ``BetaFactor`` model's ``beta`` holding at any size: its
shared cause fails every copy of every member). A member's copies are a kind
of their own, and the member's node is down while all of them are.
"""

import bisect
import copy
import math
from itertools import groupby
from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np
import surpyval as surv
from scipy import sparse

from repyability.utils.vectors import ROUNDED, just_after

from ._ccf_states import (
    FOUND,
    MISSED,
    OTHER,
    UP,
    Arrows,
    Kinds,
    Rates,
    States,
    Ways,
    rate_of,
)
from ._point_availability import chain_due, last_test, nearest
from ._two_times import two_times

#: A member's levels when its tests or repairs take time (#220): off line
#: for a test while working, under a test while failed, under repair.
OFF, TESTING, REPAIR = 3, 4, 5

#: A member's level when it starts in a repair under way (#106) whose end
#: is not at a rate: the repair it is in at the start, on its own clock.
LEFT = 6

#: What happens at a ``ProofTest``'s time: the member's test, or the end of
#: one of its tests (``TESTED``) or repairs (``REPAIRED``) of a fixed length,
#: or of the repair of a fixed length under way at the start (``ENDED``).
TEST, TESTED, REPAIRED, ENDED = 0, 1, 2, 3


def causes(model, members: Sequence[Hashable], rate: Rates) -> List[tuple]:
    """The group's causes: ``(member positions, rate)``, each member's own
    first, then the shared ones. ``rate`` is the members' failure rate,
    which the group's model splits between them (see
    ``ccf._Model._causes``), or, for a ``Shocks`` group, a sequence of each
    member's own: a member's own cause is then its life's and the shocks'
    that fail it alone, and the shared ones are the shocks' that fail more
    than one, each at its own rate (see ``ccf.Shocks.causes``)."""
    position = {member: i for i, member in enumerate(members)}
    if not isinstance(rate, (int, float)):
        own_rates = [float(value) for value in rate]
        shocks: List[Tuple[Tuple[int, ...], float]] = []
        for struck, strikes in model.causes(tuple(members)):
            places = tuple(sorted(position[m] for m in struck))
            if len(places) == 1:
                own_rates[places[0]] += strikes
            else:
                shocks.append((places, strikes))
        return [((i,), value) for i, value in enumerate(own_rates)] + shocks
    own, shared = model._causes(tuple(members))
    out: List[Tuple[Tuple[int, ...], float]] = [
        ((i,), own * rate) for i in range(len(members))
    ]
    out += [
        (tuple(sorted(position[m] for m in struck)), fraction * rate)
        for struck, fraction in shared
        if fraction > 0.0
    ]
    return out


class Moves(NamedTuple):
    """The moves of a group's chain: ``whose`` each is (a member's position,
    for its own cause and its repairs, or ``SHARED`` for a cause that strikes
    more than one), the states that it goes from and to, which members
    (columns) fail in it, one whose repair takes no time being up again in the
    state after, and how ``often`` each (columns) is made in a unit of time at
    given times (rows), whether they are for a sum over time (as close as that
    needs) or for themselves."""

    whose: np.ndarray
    source: np.ndarray
    target: np.ndarray
    struck: np.ndarray
    often: Callable[[np.ndarray, bool], np.ndarray]

    def key(self, whose: int, members: tuple) -> Hashable:
        """What a move of ``whose`` is counted under: the member, or the
        group, by its ``members``."""
        return members if whose == SHARED else members[whose]


SHARED = -1


def _revealed_flow(
    space: Kinds, model, rate: Rates, repair: Rates
) -> np.ndarray:
    """The rates between the states ``space`` of a group whose members'
    failures are revealed, each repaired at rate ``repair`` (independently: as
    many repairs at once as are needed; a sequence of each member's for a
    ``Shocks`` group, see ``causes``)."""
    moves = [
        (space.struck(hit, rates, FOUND), 1.0)
        for hit, rates in space.strikes(model, rate)
    ]
    moves += [
        (space.one(kind, FOUND, UP), rate_of(repair, member))
        for member, kind in space.first.items()
    ]
    return _matrix(space.size, moves).toarray()


def _matrix(size: int, moves: Sequence[Tuple[Arrows, float]]):
    """How fast each of ``size`` states goes to each (a row for each) by
    ``moves``, each at its rate."""
    source = np.concatenate([gone.source for gone, _ in moves])
    target = np.concatenate([gone.target for gone, _ in moves])
    share = np.concatenate([rate * gone.share for gone, rate in moves])
    return sparse.csr_array((share, (source, target)), shape=(size, size))


def revealed(
    model,
    members: Sequence[Hashable],
    rate: Rates,
    repair: Rates,
    counts: Optional[Sequence[int]] = None,
    kinds: Optional[Sequence[Sequence[int]]] = None,
) -> States:
    """The long-run states of a group whose members' failures are
    revealed, each repaired at rate ``repair`` (independently: as many
    repairs at once as are needed), with ``counts`` copies of each member, or
    the ``kinds`` of them that are alike (see ``_ccf_states.Kinds``)."""
    space = Kinds(members, kinds, [FOUND], counts)
    return space.read(gth(_revealed_flow(space, model, rate, repair))[None])


def gth(flow: np.ndarray) -> np.ndarray:
    """The long-run distribution of the continuous-time Markov chain with
    the rates ``flow[i, j]`` from state ``i`` to state ``j`` (its diagonal
    ignored), by the GTH algorithm: states are folded into those before
    them, one at a time from the last, and the distribution unfolded."""
    rates = np.array(flow, dtype=float)
    np.fill_diagonal(rates, 0.0)
    size = len(rates)
    for last in range(size - 1, 0, -1):
        out = rates[last, :last].sum()
        if out <= 0.0:
            raise ValueError("The chain does not leave one of its states.")
        rates[:last, last] /= out
        rates[:last, :last] += np.outer(rates[:last, last], rates[last, :last])
    weights = np.zeros(size)
    weights[0] = 1.0
    for j in range(1, size):
        weights[j] = weights[:j] @ rates[:j, j]
    return weights / weights.sum()


class ProofTest(NamedTuple):
    """A member's test: when, which member, and whether it is a full test
    (one that finds a failure it would otherwise miss). With ``kind``, the
    end of one of its tests or repairs of a fixed length instead. The
    member's tests are at ``first`` and one ``every`` so long after it (0:
    this one alone, once a period; see ``_Calendar``)."""

    time: float
    member: int
    full: bool
    kind: int = TEST
    first: float = 0.0
    every: float = 0.0


class Duration(NamedTuple):
    """How long a member's tests, or its repairs, take: a fixed
    time (``fixed``, 0 for none), an exponential one (at ``rate``), or
    one of any other length (``model``, a surpyval model, #106). Of those
    drawn, a share may take no time at all (``at_once``): the others are at
    the ``rate``, while a ``model`` is of them all."""

    fixed: float = 0.0
    rate: Optional[float] = None
    model: Any = None
    at_once: float = 0.0

    @property
    def takes_time(self) -> bool:
        return self.fixed > 0.0 or self.rate is not None or self.general

    @property
    def general(self) -> bool:
        """Whether it is of a length neither fixed nor exponential."""
        return self.model is not None

    @property
    def random(self) -> bool:
        """Whether its length is drawn (exponential, or general)."""
        return self.rate is not None or self.general

    def leads(self, level: int, then: "Ways") -> "Ways":
        """Where one leads a member as it starts: to its own ``level``, or,
        where it takes no time, to what comes ``then``."""
        if not self.takes_time:
            return then
        if not self.at_once:
            return [(1.0, level)]
        after = [(self.at_once * chance, goes) for chance, goes in then]
        return [(1.0 - self.at_once, level), *after]

    def sf(self, s) -> np.ndarray:
        """``P(length > s)``, 1 before 0."""
        s = np.asarray(s, dtype=float)
        if self.general:
            with np.errstate(divide="ignore", invalid="ignore"):
                values = np.asarray(
                    self.model.sf(np.maximum(s, 0.0).ravel()), dtype=float
                ).reshape(s.shape)
            return np.where(s < 0.0, 1.0, np.clip(values, 0.0, 1.0))
        if self.rate is not None:
            left = np.exp(-self.rate * np.maximum(s, 0.0))
            return np.where(s < 0.0, 1.0, (1.0 - self.at_once) * left)
        return (s < self.fixed).astype(float)

    def df(self, s) -> np.ndarray:
        """The density of the lengths drawn at ``s``."""
        s = np.asarray(s, dtype=float)
        if self.general:
            with np.errstate(divide="ignore", invalid="ignore"):
                values = np.asarray(
                    self.model.df(np.maximum(s, 0.0).ravel()), dtype=float
                ).reshape(s.shape)
            return np.where(s < 0.0, 0.0, values)
        assert self.rate is not None  # (A fixed one has none.)
        return np.where(s < 0.0, 0.0, self.rate * self.sf(s))

    def quantiles(self, p) -> np.ndarray:
        """The lengths below which it is with the probabilities ``p``."""
        p = np.asarray(p, dtype=float)
        if self.general:
            return np.asarray(self.model.qf(p.ravel()), dtype=float).reshape(
                p.shape
            )
        if self.rate is not None:
            past = np.log1p(-self.at_once) - np.log1p(-p)
            return np.maximum(past, 0.0) / self.rate
        return np.full(p.shape, self.fixed)

    def tail(self) -> float:
        """A length it is all but surely over by (but for a chance of
        ``TAIL``)."""
        return float(self.quantiles(np.array([1.0 - TAIL]))[0])

    def _with(self, other: "Duration"):
        """This and then the ``other``, both drawn, as one."""
        first, second = (
            each.model
            or surv.Exponential.from_params([each.rate], f0=each.at_once)
            for each in (self, other)
        )
        return two_times(first, second)

    def then(self, other: "Duration"):
        """``P(this and then other > s)``, a function of the times
        ``s``."""
        if not self.random:
            return lambda s: other.sf(s - self.fixed)
        if not other.random:
            return lambda s: self.sf(s - other.fixed)
        return self._with(other).sf

    def ending(self, other: "Duration"):
        """The density of the time that this and then the ``other`` take,
        where the other takes any: a function of the times ``s``."""
        if not self.random:
            return lambda s: other.df(s - self.fixed)
        if not other.random:
            return lambda s: self.df(s - other.fixed)
        both = self._with(other)
        return lambda s: np.maximum(
            both.df(s) - other.at_once * self.df(s), 0.0
        )


#: The chance a test or repair of a random length may still run, past
#: its ``tail``: what the chain leaves out where it takes their ends from
#: the time since the test that started them (#106).
TAIL = 1e-12


#: A member as it goes back to work.
BACK: Ways = [(1.0, UP)]


class Timing(NamedTuple):
    """How long a member's tests and repairs take (see ``Duration``)."""

    test: Duration = Duration()
    repair: Duration = Duration()

    @property
    def takes_time(self) -> bool:
        return self.test.takes_time or self.repair.takes_time

    @property
    def after_test(self) -> Dict[int, Ways]:
        """Where a member goes from each of the levels that it is at in its
        test, once that is over: back to work, or on to its repair."""
        return {OFF: BACK, TESTING: self.repair.leads(REPAIR, BACK)}

    @property
    def repair_jumps(self) -> bool:
        """Whether its repair ends a fixed time after its test: a repair
        of a fixed length after a test of none or a fixed one."""
        return self.repair.fixed > 0.0 and not self.test.random

    @property
    def varies(self) -> Tuple[bool, bool]:
        """Whether its test, and its repair, end at a rate that varies
        with the time since the test (#106): a test of a general length;
        a repair of a general length, or of a fixed one after a test of a
        random length (whose end is then no fixed time after the test)."""
        repair = self.repair.general or (
            self.repair.fixed > 0.0 and self.test.random
        )
        return self.test.general, repair

    def test_rate(self, s: np.ndarray) -> np.ndarray:
        """How fast its test ends, ``s`` after it began, if it is not over."""
        return _rate_at(self.test.df(s), self.test.sf(s))

    def repair_rate(self, s: np.ndarray) -> np.ndarray:
        """How fast its repair ends, ``s`` after the test that it follows
        began, if it is not over and the test is."""
        under_way = self.test.then(self.repair)(s) - self.test.sf(s)
        return _rate_at(self.test.ending(self.repair)(s), under_way)


def _rate_at(density: np.ndarray, left: np.ndarray) -> np.ndarray:
    """How fast what ends with the ``density`` does where the chance that it
    has not is ``left`` (0 where there is none left)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(left > 0.0, density / left, 0.0)


#: The chances at which a member's test and repair of a general length are
#: cut into pieces of a constant rate (#106), and the evenly spaced pieces
#: laid over them.
_PIECE_CHANCES = np.unique(
    np.concatenate(
        [
            10.0 ** -np.arange(12.0, 1.0, -1.0),
            np.linspace(0.0, 1.0, 25)[1:-1],
            1.0 - 10.0 ** -np.arange(2.0, 13.0),
        ]
    )
)
_EVEN_PIECES = 16


def _pieces(knots: np.ndarray, end: float) -> np.ndarray:
    """``knots`` from 0 to ``end``, with ``_EVEN_PIECES`` even pieces
    laid over them."""
    knots = np.concatenate(
        [[0.0, end], knots, np.linspace(0.0, end, _EVEN_PIECES + 1)]
    )
    knots = knots[np.isfinite(knots) & (knots >= 0.0) & (knots <= end)]
    knots = np.unique(knots)
    # Pieces too short for their rates to keep their precision (a
    # difference of logarithms over them) are merged into the next.
    keep = np.concatenate([[True], np.diff(knots) > 1e-7 * end])
    keep[-1] = True
    knots = knots[keep]
    if len(knots) > 2 and knots[-1] - knots[-2] <= 1e-7 * end:
        knots = np.delete(knots, -2)
    return knots


#: How far a rate held constant on a piece may put a length's chance of
#: running within it, relative to the chance (see ``_refined``).
_PIECE_ERROR = 1e-4


def _refined(knots: np.ndarray, sf, end: float, over=False) -> np.ndarray:
    """``knots`` with each piece halved, again and again, until a rate
    held constant on it (see ``_hazard_rates``) follows a length of
    survival function ``sf`` within it, as the values at times between the
    knots come from the rates held constant. At the piece's middle that
    puts the chance of running off by itself times a quarter of the
    piece's width times the difference of its halves' rates: at most
    ``_PIECE_ERROR`` of the chance, or of a tenth where it is more, and
    where ``over``, of the chance that the length is over (chances under
    ``TAIL`` aside)."""
    while True:
        a, b = knots[:-1], knots[1:]
        m = 0.5 * (a + b)
        with np.errstate(divide="ignore", invalid="ignore"):
            Sa, Sm, Sb = (np.clip(sf(x), 0.0, 1.0) for x in (a, m, b))
            Ha, Hm, Hb = (-np.log(x) for x in (Sa, Sm, Sb))
            left, right = (Hm - Ha) / (m - a), (Hb - Hm) / (b - m)
            off = Sm * np.abs(left - right) * (b - a) / 4.0
        least = np.minimum(Sm, 1.0 - Sm) if over else Sm
        chance = np.clip(least, TAIL, 0.1)
        split = (off > _PIECE_ERROR * chance) & np.isfinite(off)
        split &= b - a > 1e-7 * end
        if not split.any():
            return knots
        knots = np.sort(np.concatenate([knots, m[split]]))


def _hazard_rates(sf, knots: np.ndarray) -> np.ndarray:
    """The constant rate on each piece between ``knots`` that ends a
    length of survival function ``sf`` on its own: ``(H(b) - H(a)) / (b
    - a)``, ``H = -log sf``, so that its chance of running is exact at the
    knots. Where ``sf`` has reached 0, the last finite rate before."""
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -np.log(np.clip(sf(knots), 0.0, 1.0))
        rates = np.diff(H) / np.diff(knots)
    last = 0.0
    out = np.empty_like(rates)
    for k, rate in enumerate(rates):
        if np.isfinite(rate):
            last = max(float(rate), 0.0)
        out[k] = last
    return out


def _repair_rate(testing, repair, r1, dt, target) -> float:
    """The constant rate on a piece of length ``dt`` at which a repair
    ends so that a member alone, in a test that its repair is to follow
    with the chance ``testing`` (which ends at the rate ``r1``) and in its
    repair with the chance ``repair`` at the piece's start, is in its repair
    with the chance ``target`` at its end."""
    if repair <= 0.0 and testing * r1 <= 0.0:
        return 0.0
    if target <= 0.0:
        return 50.0 / dt
    if testing * r1 <= 0.0:
        return max(math.log(repair / target) / dt, 0.0)
    e1 = math.exp(-r1 * dt)

    def left(r2: float) -> float:
        e2 = math.exp(-r2 * dt)
        gap = (r1 - r2) * dt
        if abs(gap) > 1e-6:
            moved = (e2 - e1) / (r1 - r2)
        else:
            moved = dt * math.exp(-0.5 * (r1 + r2) * dt)
        return repair * e2 + testing * r1 * moved - target

    if left(0.0) <= 0.0:
        return 0.0
    hi = 1.0 / dt
    while left(hi) > 0.0:
        hi *= 4.0
        if hi * dt > 50.0:
            return hi
    from scipy.optimize import brentq

    return float(brentq(left, 0.0, hi, xtol=1e-300, rtol=1e-13))


class _Episode:
    """A member's test and repair after its test, where one ends at a
    rate that varies with the time ``s`` since the test (#106, see
    ``Timing.varies``): followed on pieces of ``s`` (``knots``), each with
    a constant rate for the test's end (``test``) and the repair's
    (``repair``). The member is apart from the causes then, so its own
    path through them is that of the member alone: each test rate keeps
    the chance that its test is running exact at the knots, and each
    repair rate the chance that a member found failed is in its repair.
    Past the last knot (where either runs with a chance below ``TAIL``),
    the last piece's rates."""

    def __init__(self, timing: Timing):
        test, repair = timing.test, timing.repair
        test_varies, repair_varies = timing.varies
        chances = _PIECE_CHANCES
        parts = [np.array([test.fixed])]
        shift = test.fixed
        if test.random:
            parts.append(test.quantiles(chances))
            shift = float(test.quantiles(np.array([0.5]))[0])
        if repair.random:
            parts.append(shift + repair.quantiles(chances))
        elif repair.fixed > 0.0 and test.random:
            parts.append(repair.fixed + test.quantiles(chances))
        end = test.tail() + (repair.tail() if repair_varies else 0.0)
        knots = _pieces(np.concatenate(parts), end)
        both = test.then(repair)
        if test.random:
            knots = _refined(knots, test.sf, end)
        if repair_varies:
            knots = _refined(knots, both, end)
        self.knots = knots
        widths = np.diff(knots)
        pieces = len(widths)
        self.test = np.zeros(pieces)
        if test_varies:
            self.test = _hazard_rates(test.sf, knots)
        self.repair = np.zeros(pieces)
        if repair_varies:
            testing = test.sf(knots)
            running = np.clip(both(knots), testing, 1)
            in_repair = running - testing
            r1 = self.test if test_varies else np.full(pieces, test.rate or 0)
            # (A repair that takes no time is over as its test ends.)
            followed = (1.0 - repair.at_once) * testing
            self.repair = np.array(
                [
                    _repair_rate(
                        float(followed[k]),
                        float(in_repair[k]),
                        float(r1[k]),
                        float(widths[k]),
                        float(in_repair[k + 1]),
                    )
                    for k in range(pieces)
                ]
            )

    def rates(self, s: float) -> Tuple[float, float]:
        """The test's and the repair's rate at ``s`` after the test."""
        k = int(np.searchsorted(self.knots, s, side="right")) - 1
        k = min(max(k, 0), len(self.test) - 1)
        return float(self.test[k]), float(self.repair[k])


#: The most states of a chain that is followed by whole matrices of its steps
#: (and of many of them at once); a larger one is followed by the moves that it
#: has alone (a sparse matrix).
SMALL = 256

#: About the most memory that a chain's steps at rates that vary may hold.
_KEPT_BYTES = 1 << 26


class Tested:
    """The states of a group whose members' failures are hidden (``space``, a
    ``Kinds``), and where what happens to them at known times takes them
    (``ProofTest``): their tests, the ends of the tests and repairs of a fixed
    length after them (``timings``, each member's), and those of the repairs
    under way at the start (``lefts``). Tests miss a failure where ``partial``.
    What happens to a kind's first member happens to them all."""

    def __init__(self, space: Kinds, partial: bool, timings, lefts):
        self.space, self.partial = space, partial
        self.timings, self.lefts = timings, lefts
        #: Where each takes the states: by member, what it is, and whether the
        #: test is a full one.
        self.jumps: Dict[Tuple[int, int, bool], Arrows] = {}
        #: Where each member's test takes them if it takes any time at all.
        self.stops: Dict[Tuple[int, bool], Arrows] = {}
        for i, kind in space.first.items():
            timing = timings[i]
            for what, ends in (
                (TESTED, timing.test.fixed > 0.0),
                (REPAIRED, timing.repair_jumps),
                (ENDED, i in lefts),
            ):
                if ends:
                    rules = self.rules(i, what, True)
                    self.jumps[(i, what, True)] = space.every(kind, rules)
            for full in {True, not partial}:
                rules = self.rules(i, TEST, full)
                self.jumps[(i, TEST, full)] = space.every(kind, rules)
                if timing.test.takes_time:
                    off = dict.fromkeys(rules, [(1.0, TESTING)])
                    off[UP] = [(1.0, OFF)]
                    self.stops[(i, full)] = space.every(kind, off)

    def rules(self, i: int, what: int, full: bool) -> Dict[int, Ways]:
        """Where member ``i``'s test, or the end of its test or repair
        (``what``, see ``ProofTest``), takes it from each level that it moves:
        a test takes one off line if it takes time, and a failure found into
        its test or repair; one in its own test or repair is not done."""
        timing = self.timings[i]
        if what == TESTED:
            return timing.after_test
        if what != TEST:
            return {REPAIR if what == REPAIRED else LEFT: BACK}
        mended = timing.test.leads(TESTING, timing.after_test[TESTING])
        found = [FOUND, MISSED] if full or not self.partial else [FOUND]
        return {
            **dict.fromkeys(found, mended),
            UP: timing.test.leads(OFF, BACK),
        }

    def leading(self, i: int) -> Dict[int, Ways]:
        """Where member ``i`` goes from each of the levels that a test or a
        repair has it at, once that is over."""
        rules = {**self.timings[i].after_test, REPAIR: BACK}
        if i in self.lefts:
            rules[LEFT] = BACK
        return {old: w for old, w in rules.items() if old in self.space.code}

    def pace(self, i: int, level: int) -> Optional[float]:
        """The rate at which the test or repair that has member ``i`` at
        ``level`` ends: 0 for one that does at a known time alone, and None
        for one whose rate varies with the time."""
        if level == LEFT:
            return 0.0 if self.lefts[i].end is not None else None
        timing, repair = self.timings[i], level == REPAIR
        if timing.varies[repair]:
            return None
        return (timing.repair if repair else timing.test).rate or 0.0

    def tested_at(self, v: np.ndarray, test: "ProofTest") -> np.ndarray:
        """``v``, the states' chances, after the member's test, or the end of
        its test or repair, ``test``."""
        full = test.full or not self.partial or test.kind != TEST
        ways = self.jumps.get((test.member, test.kind, full))
        return v if ways is None else ways.moved(v)

    def taken_off(self, v: np.ndarray, test: "ProofTest") -> np.ndarray:
        """``v`` as the member's ``test``, one that takes time, starts:
        off line, for however short a time."""
        ways = self.stops.get((test.member, test.full or not self.partial))
        return v if ways is None else ways.moved(v)

    def read(self, states: np.ndarray) -> States:
        """The members' joint states at each time (a row of ``states``)."""
        return self.space.read(states)

    def parted(self, states: np.ndarray, sets) -> Tuple["Tested", np.ndarray]:
        """The same with the members (by their positions) in each of
        ``sets`` told apart from the others, and each row of ``states`` as
        theirs."""
        finer = self.space.parted(sets)
        out = Tested(finer, self.partial, self.timings, self.lefts)
        return out, self.space.split(states, finer)


class _Hidden:
    """The chain of a group whose members' failures are hidden, found by
    their tests (see ``hidden``): its states and where they go at known times
    (``tested``), and a step of the uniformized chain between these.

    Each member's level is ``UP``, ``FOUND`` (failed, which its next test
    finds), ``MISSED`` where tests can miss a failure, ``OFF`` and ``TESTING``
    where tests take time (#220, see the module's notes), ``REPAIR`` where
    repairs do, or ``LEFT`` for a repair under way at the start. Causes strike
    the members that are up; a test or repair of an exponential length ends at
    its rate; one of a fixed length at a ``ProofTest`` of its ``kind``, a
    fixed time after the test; and one of any other length (#106) at a rate
    that varies with the time since the member's last test (``_Episode``): the
    chain is then followed piece by piece (``advance_many``), at constant rates
    on each. A member in ``lefts`` may start in a repair under way
    (``Left``): one of a fixed length ends at an ``ENDED`` event, one of a
    general length at a rate that varies with the time from 0."""

    def __init__(
        self,
        model,
        members,
        rate: Rates,
        coverage: float,
        counts: Optional[Sequence[int]] = None,
        kinds: Optional[Sequence[Sequence[int]]] = None,
        timings: Optional[Sequence[Timing]] = None,
        lefts: Optional[Dict[int, "Left"]] = None,
    ):
        timings = [Timing()] * len(members) if timings is None else timings
        lefts = {
            member: left
            for member, left in (lefts or {}).items()
            if left.level == LEFT
        }
        partial = coverage < 1.0
        ladder = [FOUND] + ([MISSED] if partial else [])
        if any(timing.test.takes_time for timing in timings):
            ladder += [OFF, TESTING]
        if any(timing.repair.takes_time for timing in timings):
            ladder.append(REPAIR)
        if lefts:
            ladder.append(LEFT)
        self.members = tuple(members)
        self.space = space = Kinds(members, kinds, ladder, counts)
        self.size = size = space.size
        self.tested = Tested(space, partial, timings, lefts)
        #: Where each member's place is among the states' (that of the first
        #: of a kind, for it all).
        self.place = space.first
        #: How fast each state goes to each, by the causes and by the ends
        #: of the tests and repairs at constant rates.
        self.moves: List[Tuple[Arrows, float]] = []
        for hit, rates in space.strikes(model, rate):
            for level, share in ((FOUND, coverage), (MISSED, 1.0 - coverage)):
                if share > 0.0 and level in space.code:
                    gone = space.struck(hit, rates, level)
                    self.moves.append((gone, share))
        #: The moves at rates that vary (#106): whose, the level of a test or
        #: repair that they leave, and where they take the states, with how
        #: many of the kind's members do.
        self.varying: List[Tuple[int, int, Arrows]] = []
        #: Each member's test and repair where one varies (see
        #: ``_Episode``), and the pieces of a general repair under way at
        #: the start.
        self.episodes: Dict[int, _Episode] = {}
        self.left_pieces: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        for i, kind in space.first.items():
            if any(timings[i].varies):
                self.episodes[i] = _Episode(timings[i])
            if i in lefts and lefts[i].end is None:
                self.left_pieces[i] = lefts[i].pieces()
            for old, ways in self.tested.leading(i).items():
                pace = self.tested.pace(i, old)
                if pace == 0.0:
                    continue
                for share, new in ways:
                    gone = space.one(kind, old, new)
                    if pace is not None:
                        self.moves.append((gone, pace * share))
                    else:
                        gone = gone._replace(share=gone.share * share)
                        self.varying.append((i, old, gone))
        #: Each member's tests' times in a period of the calendar, and the
        #: period (see ``set_calendar``): where the time since a member's last
        #: test comes from.
        self.calendar: Optional[Tuple[List[np.ndarray], float]] = None
        #: How many steps of the uniformized chain are taken by one series: a
        #: few are squared sooner, and many take fewer terms each.
        self.at_once = 8.0 if size <= SMALL else 100.0
        #: A step, and the matrices of many, by the rates that vary (see
        #: ``_step``, ``_on``).
        self._steps: Dict[tuple, tuple] = {}
        self._powers: Dict[tuple, List[np.ndarray]] = {}

    def start(self) -> np.ndarray:
        """Every member up."""
        v = np.zeros(self.size)
        v[0] = 1.0
        return v

    def started(
        self, pasts: Sequence["Past"], own: Optional[Sequence[float]] = None
    ) -> np.ndarray:
        """The states at 0 from what is known of each member before then
        (#106): every member up at the earliest time that one was last known
        to be up, the causes followed from there, and at each time at which
        something became known of a member, only the states that agree with
        it kept: up where it was still found working, and failed where it was
        found so. So what was found of one member says how likely a cause has
        struck the others. One put into service on the way is up then,
        whatever its place held before.

        ``own`` is for a chain of the shared causes alone: how likely each
        member is to have failed by its own between when it was last known up
        and when it was found failed (by position). Raise if the causes give
        what is known no chance."""
        known = [
            (time, step, member)
            for member in self.place
            for step, time in enumerate(pasts[member])
            if time is not None
        ]
        v = self.start()
        now = max(pasts[member].known for member in self.place)
        for time, step, member in sorted(known, key=lambda k: (-k[0], k[1])):
            if time > now:
                continue
            v = self._spread(v, np.array([now - time]), ())[0]
            now = time
            up = self.space.up[:, self.place[member]]
            if step == 0:
                v = self.space.put(self.place[member], UP).moved(v)
            elif step == 1:
                v = np.where(up == self.space.counts[self.place[member]], v, 0)
            else:
                v = v * (0.0 if own is None else own[member]) ** up
            if not v.sum() > 0.0:
                raise ValueError(
                    f"The states of common-cause group {list(self.members)} "
                    "cannot all be right: its causes give no chance to what "
                    "they say together (one member found failed, by a cause "
                    "that fails another too, which has worked since before "
                    "then). Check each member's age, since_scheduled and "
                    "down_for."
                )
            v = v / v.sum()
        return self._spread(v, np.array([now]), ())[0]

    def down_at_start(
        self, v: np.ndarray, member: int, level: int, up: float
    ) -> np.ndarray:
        """``v`` with ``member`` at ``level``, unless it is up, which it is
        with the chance ``up`` (0 where others are alike, and go with it)."""
        kind = self.place.get(member)
        if kind is None:
            return v
        return up * v + (1.0 - up) * self.space.put(kind, level).moved(v)

    def set_calendar(self, tests, period: float) -> None:
        """Take each member's tests' times from ``tests`` (``ProofTest``,
        one period of the calendar, repeating every ``period``)."""
        times: List[list] = [[] for _ in self.members]
        for test in tests:
            if test.kind == TEST:
                times[test.member].append(float(test.time))
        self.calendar = ([np.array(sorted(t)) for t in times], float(period))

    def _last_tests(self, t: float) -> np.ndarray:
        """Each member's last test at or before ``t`` (-inf for none)."""
        assert self.calendar is not None, "the chain needs its calendar"
        times, period = self.calendar
        out = np.full(len(times), -np.inf)
        at = t + 1e-9 * period
        cycle = math.floor(at / period)
        within = at - cycle * period
        for i, mine in enumerate(times):
            if len(mine):
                k = bisect.bisect_right(mine.tolist(), within)
                if k:
                    out[i] = float(mine[k - 1]) + cycle * period
                else:
                    out[i] = float(mine[-1]) + (cycle - 1) * period
        return out

    def advance(self, v: np.ndarray, start: float, stop: float):
        """``v`` followed from ``start`` to ``stop``, with no test
        between."""
        return self.advance_many(v, start, np.array([stop]))[0]

    def advance_many(self, v: np.ndarray, start: float, times: np.ndarray):
        """``v`` followed from ``start`` to each of ``times`` (rows;
        increasing, none before ``start``), with no test between: at once
        where every rate is constant; otherwise piece by piece where a rate
        varies (#106), at the knots of each member's test and repair after
        its last test, and of a repair under way from 0."""
        out = np.empty((len(times), self.size))
        if not len(times):
            return out
        last, edges = self._edges(start, float(times[-1]))
        row = 0
        for a, b in zip(edges[:-1], edges[1:]):
            end = int(np.searchsorted(times, b, side="right"))
            gaps = np.append(times[row:end], b) - a
            values = self._spread(v, gaps, self._rates(last, a, b))
            out[row:end], v, row = values[:-1], values[-1], end
        out[row:] = v  # at ``start`` itself
        return out

    def _edges(self, start: float, stop: float):
        """Each member's last test at ``start``, and the edges of the
        pieces from ``start`` to ``stop``: the knots of each member's
        test and repair after its last test, and of a repair under way
        from 0."""
        last = self._last_tests(start)
        cuts = [np.array([start, stop])]
        for i, episode in self.episodes.items():
            if np.isfinite(last[i]):
                cuts.append(last[i] + episode.knots)
        for knots, _ in self.left_pieces.values():
            cuts.append(knots)
        edges = np.unique(np.concatenate(cuts))
        return last, edges[(edges >= start) & (edges <= stop)]

    def _rates(self, last: np.ndarray, a: float, b: float) -> List[float]:
        """The varying moves' rates on the piece from ``a`` to ``b``."""
        middle = 0.5 * (a + b)
        rates = []
        for i, level, _ in self.varying:
            if level == LEFT:
                knots, values = self.left_pieces[i]
                k = int(np.searchsorted(knots, middle, side="right")) - 1
                rates.append(float(values[min(max(k, 0), len(values) - 1)]))
            elif np.isfinite(last[i]):
                test, repair = self.episodes[i].rates(middle - last[i])
                rates.append(repair if level == REPAIR else test)
            else:
                rates.append(0.0)
        return rates

    def _spread(self, v: np.ndarray, gaps: np.ndarray, rates) -> np.ndarray:
        """``v exp(G gap)`` for each of the ``gaps`` (rows; increasing), by
        uniformization, ``G`` the chain's moves, the varying ones at
        ``rates``: the gaps within ``self.at_once`` steps of the chain from
        one place by one series, and on to the next by as many at once."""
        step, pace = self._step(tuple(rates))
        x = pace * gaps
        out = np.empty((len(x), self.size))
        done, row = 0.0, 0
        while row < len(x):
            whole = int((x[row] - done) // self.at_once)
            v = self._on(v, whole, step, rates)
            done += self.at_once * whole
            end = int(np.searchsorted(x, done + self.at_once, side="right"))
            out[row:end] = _series(v, step, x[row:end] - done)
            row = end
        return out

    def _on(self, v: np.ndarray, whole: int, step, rates) -> np.ndarray:
        """``v`` after so many ``whole`` times ``self.at_once`` steps: through
        the matrices for 1, 2, 4, ... of them, kept by rates (each the square
        of the one before: sums of positive terms), where the chain is small
        (``SMALL``), and else one after another. The chain keeps all of its
        states, so each column of a matrix adds up to 1: it is made to, as
        each square would double what rounding leaves it short of that."""
        once = np.array([self.at_once])
        if self.size > SMALL:
            for _ in range(whole):
                v = _series(v, step, once)[0]
            return v
        if whole:
            self._make_room(self._powers)
        powers = self._powers.setdefault(tuple(rates), [])
        k = 0
        while whole:
            if k == len(powers):
                more = (
                    powers[-1] @ powers[-1]
                    if powers
                    else _series(np.eye(self.size), step, once)[0]
                )
                powers.append(_shares(more.T).T)
            if whole & 1:
                v = powers[k] @ v
            whole >>= 1
            k += 1
        return v

    def _step(self, rates: tuple):
        """A step of the chain uniformized at its fastest outflow, ``G``
        the constant moves' rates and the varying moves' at ``rates``: the
        chance of each move in a time ``1 / pace`` (to each state, a row, from
        each), and the pace."""
        if rates not in self._steps:
            self._make_room(self._steps)
            varying = [gone for _, _, gone in self.varying]
            moves = self.moves + list(zip(varying, rates))
            outflow = np.zeros(self.size)
            for gone, rate in moves:
                np.add.at(outflow, gone.source, rate * gone.share)
            pace = float(outflow.max()) or 1.0  # (or any, if nothing moves)
            state = np.arange(self.size)
            stays = Arrows(state, state, 1.0 - outflow / pace)
            moves = [(gone, rate / pace) for gone, rate in moves]
            step = _matrix(self.size, [*moves, (stays, 1.0)]).T.tocsr()
            if self.size <= SMALL:
                step = step.toarray()
            self._steps[rates] = step, pace
        return self._steps[rates]

    def _make_room(self, kept: dict) -> None:
        """Empty ``kept`` (by rates) of what it has if it is of many."""
        if len(kept) * 8 * min(self.size, SMALL) * self.size >= _KEPT_BYTES:
            kept.clear()

    def returning(
        self, values: np.ndarray, x: np.ndarray
    ) -> Iterator[Tuple[Tuple[int, ...], np.ndarray]]:
        """How the members go back to work at random (not at a known time) at
        each time ``x``, from the states' chances then (``values``, a row for
        each time). For each kind of them, its members, and the chance of each
        state times how fast each of the kind that is down in it goes back, on
        average over those that are."""
        last = np.array([self._last_tests(t) for t in x.tolist()])
        for i, kind in self.space.first.items():
            number = self.space.at[:, :, kind]
            down = np.maximum(self.space.counts[kind] - number[0], 1)
            pace = np.zeros(values.shape)
            for old, ways in self.tested.leading(i).items():
                back = math.fsum(chance for chance, new in ways if new == UP)
                if not back or self.tested.pace(i, old) == 0.0:
                    continue
                since = np.maximum(x - last[:, i], 0.0)
                leaves = np.reshape(self._leaving(i, old, x, since), (-1, 1))
                pace += back * leaves * number[self.space.code[old]] / down
            yield self.space.kinds[kind], values * pace

    def _leaving(self, i: int, level: int, x: np.ndarray, since: np.ndarray):
        """How fast the test or repair that has member ``i`` at ``level`` ends
        at the times ``x``, ``since`` its last test began."""
        pace = self.tested.pace(i, level)
        if pace is not None:
            return np.full(len(x), pace)
        if level == LEFT:
            return self.tested.lefts[i].rate(x)
        timing = self.tested.timings[i]
        return (
            timing.repair_rate(since)
            if level == REPAIR
            else timing.test_rate(since)
        )


class Left(NamedTuple):
    """A repair under way at the start (#106): how long the member's
    repairs take (``repair``), and how long this one has run
    (``down_for``)."""

    repair: Duration
    down_for: float

    def sf(self, s) -> np.ndarray:
        """``P(what is left of it > s)``."""
        s = np.asarray(s, dtype=float)
        known = float(self.repair.sf(np.array([self.down_for]))[0])
        return np.clip(self.repair.sf(self.down_for + s) / known, 0.0, 1.0)

    def rate(self, s: np.ndarray) -> np.ndarray:
        """How fast it ends at the times ``s``, if it is not over."""
        s = self.down_for + np.asarray(s, dtype=float)
        return _rate_at(self.repair.df(s), self.repair.sf(s))

    @property
    def level(self) -> int:
        """The member's level at the start: under repair, where it ends
        at a rate (``REPAIR``); otherwise in the repair under way
        (``LEFT``)."""
        return REPAIR if self.repair.rate is not None else LEFT

    @property
    def end(self) -> Optional[float]:
        """When a repair of a fixed length ends; None for another."""
        if self.repair.random:
            return None
        return self.repair.fixed - self.down_for

    @property
    def over(self) -> float:
        """By when it is over: at its end for one of a fixed length; for
        another, but for a chance of ``TAIL``."""
        if self.end is not None:
            return self.end
        return float(self._quantiles(np.array([1.0 - TAIL]))[0])

    def _quantiles(self, chances: np.ndarray) -> np.ndarray:
        """The times from the start by which it is over with each of the
        ``chances``."""
        known = float(self.repair.sf(np.array([self.down_for]))[0])
        of_all = 1.0 - (1.0 - chances) * known
        return self.repair.quantiles(of_all) - self.down_for

    def pieces(self) -> Tuple[np.ndarray, np.ndarray]:
        """For a repair of a general length: the knots of the time from
        the start, and the rate on each piece between them, that keep its
        chance of running exact at the knots (see ``_hazard_rates``), and
        that and the chance that it is over close between them (the
        member is known to be down at the start, so how likely it is to be
        back up shows)."""
        knots = _pieces(self._quantiles(_PIECE_CHANCES), self.over)
        knots = _refined(knots, self.sf, self.over, over=True)
        return knots, _hazard_rates(self.sf, knots)


def _series(v: np.ndarray, step, x: np.ndarray) -> np.ndarray:
    """``v`` (a vector, or a matrix's columns) after each number ``x`` of steps
    of the uniformized chain ``step``, on average (few enough for ``exp(-x)``
    to keep its digits): the sum of its terms, which they share, down to one
    below 1e-34."""
    top = float(x.max())
    weights, terms, peak = [np.exp(-x)], [v], math.exp(-top)
    while len(terms) <= top or peak >= 1e-34:
        k = len(terms)
        peak *= top / k
        weights.append(weights[-1] * x / k)
        terms.append(step @ terms[-1])
    return np.tensordot(np.array(weights), np.array(terms), axes=(0, 0))


def timed_events(
    tests, timings, period: float, lefts: Optional[Dict[int, Left]] = None
) -> List[ProofTest]:
    """``tests`` (each member's, in ``(0, period]``) with the ends of the
    tests and repairs of a fixed length after each (see ``Timing``), each
    in ``(0, period]`` as the schedule repeats: an end past the period is
    the previous period's test's, at the start of this one (where, from
    all up at 0, it ends nothing)."""
    out = [test._replace(kind=TEST) for test in tests]
    for test in tests:
        timing = timings[test.member]
        ends = []
        if not timing.test.random and timing.test.fixed > 0.0:
            ends.append((timing.test.fixed, TESTED))
        if timing.repair_jumps:
            ends.append((timing.test.fixed + timing.repair.fixed, REPAIRED))
        for length, kind in ends:
            time = test.time + length
            time = time - period * math.floor((time - 1e-12 * period) / period)
            out.append(test._replace(time=time, full=True, kind=kind))
    return sorted(out)


def started_ends(lefts: Optional[Dict[int, Left]]) -> List[ProofTest]:
    """The ends of the repairs under way at the start (#106) that end at
    no constant rate: once each, not every period. One of a general length
    ends at its varying rate, and at the last what is left of it does (see
    ``Left.over``)."""
    return sorted(
        ProofTest(left.over, member, True, ENDED)
        for member, left in (lefts or {}).items()
        if left.level == LEFT
    )


def _by_time(events) -> List[Tuple[float, List[ProofTest]]]:
    """``events``, in order, those at one time together."""
    return [
        (time, list(same))
        for time, same in groupby(events, key=lambda event: event.time)
    ]


class _Schedule(NamedTuple):
    """One member's tests, at ``first`` and one ``every`` so long after it,
    or the ends of one kind of theirs, each the ``lengths`` after its test;
    and at which of the ``marks`` of its group's period each test of one is
    (see ``_Calendar``)."""

    first: float
    every: float
    lengths: Tuple[float, ...]
    marks: np.ndarray

    def falls(self, n) -> np.ndarray:
        """When the ``n``-th falls."""
        at = chain_due(self.first, self.every, n)
        for length in self.lengths:
            at = at + length
        return at


class _Calendar:
    """When the events of a group's period (its members' tests, and the ends
    of those of a fixed length, see ``timed_events``) fall, period after
    period: each at the time that its member's own calendar gives its test
    (see ``chain_due``), and its length after it, to the last bit."""

    def __init__(self, events, timings, period: float):
        #: The period's marks: its events, those at one time together.
        self.marks = _by_time(events)
        own: Dict[tuple, Dict[int, int]] = {}
        for mark, (time, same) in enumerate(self.marks, 1):
            for event in same:
                lengths: Tuple[float, ...] = ()
                if event.kind != TEST:
                    test, repair = timings[event.member]
                    lengths = (test.fixed, repair.fixed)[: event.kind]
                at = time - sum(lengths)
                first, every = event.first, event.every
                if not every:
                    first, every = at, period
                # (An end may be that of a test of the period before: it is
                # then among the next one's marks, for its test.)
                n = round((at - first) / every)
                cycle, k = divmod(n, round(period / every))
                key = (event.member, first, every, lengths)
                own.setdefault(key, {})[k] = mark - cycle * len(self.marks)
        self.schedules = [
            _Schedule(
                first, every, after, np.array([at[k] for k in range(len(at))])
            )
            for (_, first, every, after), at in own.items()
        ]

    def dates(self, cycle: int) -> List[float]:
        """When each mark falls in the period ``cycle``, from 0: where
        rounding tells its events apart, when the first of them does."""
        out = np.full(len(self.marks), np.inf)
        for schedule in self.schedules:
            tests = len(schedule.marks)
            later, place = np.divmod(schedule.marks - 1, len(self.marks))
            n = np.arange(tests) + (cycle - later) * tests
            np.minimum.at(out, place, schedule.falls(n))
        return out.tolist()

    def last(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """How many marks have been by each time ``x`` (one at ``x`` among
        them), and the time since the last (with none, since 0)."""
        count, since = np.zeros(len(x), dtype=int), np.array(x)
        for schedule in self.schedules:
            n = last_test(x, schedule.first, schedule.every)[0] - 1.0
            # (That test's end may be to come: the one before's is not.)
            n = np.where(x < schedule.falls(n), n - 1.0, n)
            # (A test before the first may end after 0, in the long run.)
            cycle, k = np.divmod(n.astype(int), len(schedule.marks))
            mark = cycle * len(self.marks) + schedule.marks[k]
            since = np.where(mark > count, x - schedule.falls(n), since)
            count = np.maximum(mark, count)
        return count, since


def _shares(values: np.ndarray) -> np.ndarray:
    """Each row of ``values`` as shares of its sum, none below 0."""
    values = np.maximum(values, 0.0)
    total = values.sum(axis=1, keepdims=True)
    return values / np.where(total > 0.0, total, 1.0)


def _timed(timings) -> bool:
    return timings is not None and any(t.takes_time for t in timings)


def _shifted(tests, by: float) -> List[ProofTest]:
    return [test._replace(time=test.time + by) for test in tests]


def hidden(
    model,
    members: Sequence[Hashable],
    rate: Rates,
    coverage: float,
    tests: Sequence[ProofTest],
    period: float,
    times: np.ndarray,
    counts: Optional[Sequence[int]] = None,
    timings: Optional[Sequence[Timing]] = None,
    kinds: Optional[Sequence[Sequence[int]]] = None,
) -> States:
    """The long-run states, at each of ``times`` (in ``[0, period)``), of a
    group whose members' failures are hidden, found by ``tests`` (each
    member's, in ``(0, period]``, the schedule repeating every
    ``period``), with ``coverage`` the chance that a test finds a cause's
    failures (a full test finds all), and ``counts`` copies of each member,
    tested together, or the ``kinds`` of them that are alike (see
    ``_ccf_states.Kinds``); or, with ``timings`` that take time, its tests and
    repairs taking them (see ``Tested``)."""
    group = OverTime.hidden(
        model,
        members,
        rate,
        coverage,
        tests,
        period,
        timings,
        Start(stationary=True),
        counts,
        kinds,
    )
    return group.long_run(times)


class Past(NamedTuple):
    """What is known before 0 of a member of a group (#106), each as how long
    before 0: when it was put into service, when it was last known to be up
    (its last test found it working, or it was put in then), and, where it
    is down, when it was found failed: some time since it was last known to be
    up, it failed. None for one that is up, but for a failure since it was last
    known to be, unseen."""

    put_in: float = 0.0
    known: float = 0.0
    found: Optional[float] = None


class Start(NamedTuple):
    """Where a group's members start (#106), for its chain over time:
    in its long run (``stationary``), or each member ``i`` up with chance
    ``up[i]`` (1 or 0, but for one that may fail to start, see
    ``_starts``), independently of the others, and otherwise down at 0, in
    a repair. ``pasts`` says what is known of each before 0 (see ``Past``),
    where one may have failed unseen. One down is in a repair at a rate where
    its failures are revealed, and in the repair under way ``lefts[i]`` where
    they are hidden."""

    pasts: Tuple[Past, ...] = ()
    up: Tuple[float, ...] = ()
    lefts: Dict[int, Left] = {}
    stationary: bool = False


class OverTime:
    """A group's members' joint states over time from every member up at
    0, or from their states (``Start``, #106) (see ``probabilities``):
    from its chain followed by uniformization (``revealed`` failures), or
    (``hidden``) through its tests' first periods, until the states repeat
    the long run's every period. ``read`` gives the members' joint states
    from the chain's (each time's a row)."""

    def __init__(
        self,
        members,
        read: Callable[[np.ndarray], States],
        settle: float,
        period,
    ):
        self.members = tuple(members)
        self._read = read
        self.settle = settle
        self.period = period
        self._chain: Any = None
        self._tests: Optional[list] = None
        self._calendar: Optional[_Calendar] = None
        self._timings: Optional[Sequence[Timing]] = None
        #: The events that happen once (the ends of repairs of a fixed
        #: length under way at 0).
        self._once: List[ProofTest] = []
        #: The states just after each event up to ``settle``, at the time it
        #: falls at, and in the period that repeats from then on, in its own
        #: time (see ``_until_it_repeats``).
        self._early: Any = None
        self._late: Any = None
        #: The moves of a chain that ``_tied_chain`` builds, where the causes
        #: and the members' repairs do not say how they fail and go back to
        #: work, and the members down in each of its states.
        self.moves: Optional[Moves] = None
        self.down = np.empty((0, len(self.members)), dtype=bool)

    @classmethod
    def revealed(
        cls,
        model,
        members,
        rate: Rates,
        repair: Rates,
        uniformized,
        start: Optional[Start] = None,
        kinds: Optional[Sequence[Sequence[int]]] = None,
    ) -> "OverTime":
        """A group whose failures are revealed (see ``revealed``), its
        chain followed by ``uniformized(generator, start, steady,
        vectors)`` (a ``_chain_transient.Uniformized``): from every
        member up, or from ``start`` (its long run, or each member up or
        in a repair by its chance)."""
        space = Kinds(members, kinds, [FOUND])
        generator = _revealed_flow(space, model, rate, repair)
        steady = gth(generator)
        np.fill_diagonal(generator, -generator.sum(axis=1))
        if start is not None and start.stationary:
            initial = steady
        else:
            initial = space.started(
                [1.0] * len(members) if start is None else start.up
            )
        chain = uniformized(
            generator, initial, steady, np.identity(space.size)
        )
        out = cls(members, space.read, chain.settle, None)
        out._chain = chain
        return out

    @classmethod
    def hidden(
        cls,
        model,
        members,
        rate: Rates,
        coverage: float,
        tests,
        period,
        timings: Optional[Sequence[Timing]] = None,
        start: Optional[Start] = None,
        counts: Optional[Sequence[int]] = None,
        kinds: Optional[Sequence[Sequence[int]]] = None,
    ) -> "OverTime":
        """A group whose failures are hidden (see ``hidden``): with
        ``timings`` that take time, its tests' and repairs' ends
        among its tests. From every member up at 0, or from ``start``: its
        long run at 0 (on the calendar of ``tests``), or the states its
        members' give (see ``_Hidden.started``)."""
        lefts = {} if start is None else start.lefts
        if not _timed(timings):
            timings = None
        if timings is not None:
            tests = timed_events(tests, timings, period)
        chain = _Hidden(
            model, members, rate, coverage, counts, kinds, timings, lefts
        )
        chain.set_calendar(tests, period)
        out = cls(members, chain.tested.read, 0.0, float(period))
        out._chain = chain
        out._tests = sorted(tests)
        out._calendar = _Calendar(out._tests, timings, out.period)
        out._timings = timings
        v = chain.start()
        if start is not None and start.stationary:
            v = out._until_it_repeats(v, early=False)
        elif start is not None and start.pasts:
            v = chain.started(start.pasts)
        for member, left in lefts.items():
            up = start.up[member]  # type: ignore[union-attr]
            v = chain.down_at_start(v, member, left.level, up)
        once = started_ends(lefts)
        out._once = [e for e in once if lefts[e.member].end is not None]
        out._until_it_repeats(v, once)
        return out

    def _until_it_repeats(self, v, once=(), early=True) -> np.ndarray:
        """Follow the chain from its states ``v`` at 0, period after
        period, past the events that happen ``once``, to the first that
        ends in the states it began in, each to 1e-12 of itself: from
        there on it repeats, in the long run. Its states there. The states
        on the way are kept too, but where ``early`` is False.

        What a state has grown by over a period is an average of what those
        it comes from grew by over the one before. So the share of itself
        that a period changes a state by, at the most, never grows from one
        period to the next: once it falls no further, it is rounding."""
        assert self._tests is not None and self._calendar is not None
        times, states = [0.0], [v]
        cycle, least, still = 0, math.inf, 0
        while True:
            now = cycle * self.period
            due = [event for event in once if event.time <= now + self.period]
            # In the first period's own time where nothing happens once any
            # more, so that every period's steps are the same to the bit.
            at = now if once else 0.0
            events = sorted(_shifted(self._tests, at) + due)
            marks, vectors = self._marked(events, v, at)
            end = self._chain.advance(vectors[-1], marks[-1], at + self.period)
            # (Below a chance of 1e-18, to 1e-30: a state of next to none may
            # go on moving by its rounding alone.)
            moved = float(np.max(np.abs(end - v) / np.maximum(v, 1e-18)))
            if not once:
                still = 0 if moved < least else still + 1
                least = min(least, moved)
                if moved <= 1e-12 or (still and moved <= 1e-9):
                    break
                # (A state reached only by way of others follows them.)
                if still > len(v):
                    raise NotImplementedError(
                        f"The common-cause group of {list(self.members)} does "
                        "not settle into its long run: each of its tests' "
                        f"periods ({self.period:g}) still changes its "
                        f"members' states by {moved:.1e} of themselves, and "
                        "rounding hides the rest. Estimate the values by "
                        "simulation, with availability() or cost()."
                    )
            if early:
                falls = {
                    time + now: date
                    for (time, _), date in zip(
                        self._calendar.marks, self._calendar.dates(cycle)
                    )
                }
                # (What happens once does so at its own time.)
                for time in (marks[1:] + (now - at)).tolist():
                    times.append(falls.get(time, time))
                states += vectors[1:]
            v, once = end, once[len(due) :]
            cycle += 1
        self.settle = now
        self._early = np.array(times), states
        self._late = marks, vectors
        return v

    def _marked(self, events, v, now: float):
        """The chain's states just after each time ``events`` happen at,
        from ``v`` at ``now``: its times and states, ``now``'s first. The
        states at any time come from the last mark before it, as there is
        no event between (see ``_from_marks``), so that each call need
        not follow the chain from the start again."""
        chain = self._chain
        times, vectors = [now], [v]
        for time, same in _by_time(events):
            v = chain.advance(v, now, time)
            for event in same:
                v = chain.tested.tested_at(v, event)
            now = time
            times.append(time)
            vectors.append(v)
        return np.array(times), vectors

    def _from_marks(self, x: np.ndarray, times: np.ndarray, vectors):
        """The chain's states at the times ``x``, each followed from the
        last mark at or before it (see ``_marked``)."""
        marks = np.maximum(np.searchsorted(times, x, side="right") - 1, 0)
        return self._followed(marks, x - times[marks], times, vectors)

    def _followed(self, marks, since, times: np.ndarray, vectors):
        """The chain's states a time ``since`` after each of ``marks``, with
        no event between, each followed from the time before it after the
        same mark."""
        chain = self._chain
        out = np.empty((len(marks), chain.size))
        order = np.argsort(since, kind="stable")
        for mark in np.unique(marks):
            rows = order[marks[order] == mark]
            start = float(times[mark])
            out[rows] = chain.advance_many(
                vectors[mark], start, start + since[rows]
            )
        return out

    def raw(self, x, summed: bool = False) -> np.ndarray:
        """Each of the chain's states' probability (columns) at each time
        ``x`` (rows), ``summed`` over time or not (see ``Moves``): at a
        test's time, after it."""
        x = np.asarray(x, dtype=float).ravel()
        if self._calendar is None:
            chain = self._chain
            return _shares(chain.paces(x) if summed else chain.values(x))
        values = np.empty((len(x), self._chain.size))
        early = x < self.settle
        values[early] = self._from_marks(x[early], *self._early)
        count, since = self._calendar.last(x[~early])
        marks = np.where(
            count > 0, (count - 1) % len(self._calendar.marks) + 1, 0
        )
        values[~early] = self._followed(marks, since, *self._late)
        return _shares(values)

    def long_run(self, times) -> States:
        """The members' joint states at each of ``times`` of a period in the
        long run, for a group whose failures are hidden: at a test's time,
        after it."""
        times = np.asarray(times, dtype=float).ravel()
        return self._read(_shares(self._from_marks(times, *self._late)))

    def states(self, x, summed: bool = False) -> States:
        """The members' joint states at each time ``x``, ``summed`` over
        time or not (see ``Moves``): at a test's time, after it."""
        return self._read(self.raw(x, summed))

    def returning(self, x) -> Iterator[Tuple[list, np.ndarray, States]]:
        """How the members of a group whose failures are hidden go back to
        work at random at each time ``x``: for each kind of them, its members,
        how fast each of those down does, on average, and the members' joint
        states just before one has (any, where none does): any of those down
        is as likely as another to be the one."""
        values = self.raw(x)
        for kind, going in self._chain.returning(values, x):
            pace = going.sum(axis=1)
            if pace.any():
                never = (pace <= 0.0)[:, None]
                before = _shares(np.where(never, values, going))
                names = [self.members[i] for i in kind]
                yield names, pace, self._read(before)

    def parted(self, x, sets) -> Tuple[Any, np.ndarray]:
        """For a group whose failures are hidden, the chain's states at the
        times ``x``, with the members in ``sets`` told apart (see
        ``_Hidden.parted``)."""
        return self._chain.tested.parted(self.raw(x), sets)

    @property
    def kinds(self) -> List[Tuple[int, ...]]:
        """The members (by their positions) that are alike, in what happens to
        them too, for a group whose failures are hidden."""
        return self._chain.space.kinds

    def partly_tested(
        self,
        time: float,
        done: Sequence[Sequence[ProofTest]],
        given: Optional[Tuple[int, bool]] = None,
    ) -> Tuple[States, float]:
        """The members' joint states at a ``time``, for a group whose failures
        are hidden, once those of its tests in ``done`` are: in each of these,
        so many alike members', whichever they are. With ``given``, a member
        and whether it is up: the states that have its kind's members so, each
        as likely as another to be the one, and the chance that it is."""
        tested, tests = self._chain.tested, [t for some in done for t in some]
        rules = [tested.rules(t.member, t.kind, t.full) for t in tests]
        space, values = tested.space.lumped(
            self.raw([time]), {old for each in rules for old in each}
        )
        sets = [[test.member for test in some] for some in done]
        if given is not None:
            sets.append([given[0]])
        finer = space.parted(sets)
        values = space.split(values, finer)
        for test, each in zip(tests, rules):
            # (What befalls a kind's first member befalls them all.)
            if test.member in finer.first:
                each = {
                    old: [
                        (p, n if n in finer.code else OTHER) for p, n in ways
                    ]
                    for old, ways in each.items()
                }
                moved = finer.every(finer.first[test.member], each)
                values = moved.moved(values[0])[None]
        if given is None:
            return space.read(space.joined(values, finer)), 1.0
        member, up = given
        works = finer.up[:, finer.first[member]] == 1
        values = space.joined(np.where(works == up, values, 0.0), finer)
        chance = float(values.sum())
        kind = next(
            k for k, those in enumerate(space.kinds) if member in those
        )
        number = space.up[:, kind]
        if not up:
            number = space.counts[kind] - number
        if not chance:
            # (Any states with it so, as they count for nothing.)
            values = np.where(number == space.counts[kind], 1.0, 0.0)[None]
        return space.read(_shares(values / np.maximum(number, 1))), chance

    def staged(self, times, just, back) -> "_Staged":
        """The members' joint states at each of ``times`` partway through
        what happens to them then, in the guide's order: from their states
        ``just`` before, with the tests due that take a working member off
        line (planned stops, however short) started, and of the restorations
        (the tests in no time, and the ends of tests and repairs) only those
        of the members ``back``."""
        times, just = np.asarray(times), np.asarray(just)
        due = []
        stops = [t.test.takes_time for t in self._timings or ()]
        for event in sorted((self._tests or []) + self._once):
            ends = self.members[event.member] in back
            if ends or (event.kind == TEST and stops and stops[event.member]):
                ago = times - event.time
                if event.kind != ENDED:
                    ago = ago - self.period * np.round(ago / self.period)
                now = (np.abs(ago) <= times - just) & (times > 0.0)
                due += [(row, event, ends) for row in np.flatnonzero(now)]
        if not due:
            return _Staged(self.states(just))
        own = [i for i, member in enumerate(self.members) if member in back]
        chain, values = self.parted(just, [own])
        for row, event, ends in due:
            move = chain.tested_at if ends else chain.taken_off
            values[row] = move(values[row], event)
        return _Staged(chain.read(values))

    def tests(self, stop: float) -> dict:
        """The tests in ``(0, stop]``: each time's, as a list of
        ``ProofTest`` (with their times in the first period's, where the
        schedule repeats from)."""
        out: dict = {}
        if self._calendar is None:
            return out
        for cycle in range(int(np.floor(stop / self.period)) + 1):
            for time, (_, tests) in zip(
                self._calendar.dates(cycle), self._calendar.marks
            ):
                if 0.0 < time <= stop:
                    out.setdefault(time, []).extend(tests)
        return out

    def jump_times(self, stop: float) -> np.ndarray:
        """The times in ``(0, stop)`` at which a member's test that takes
        time starts (#220), taking it off line while it works: where the
        states jump down, as a node's planned outage does."""
        if self._timings is None:
            return np.empty(0)
        timings = self._timings
        return np.array(
            sorted(
                time
                for time, tests in self.tests(stop).items()
                if time < stop
                and any(
                    test.kind == TEST and timings[test.member].test.takes_time
                    for test in tests
                )
            )
        )

    def _bends(self) -> np.ndarray:
        """Where its states bend or jump within a period (times in ``(0,
        period]``): the tests and the ends of their fixed lengths, and
        after a test of a member whose test or repair takes a random time,
        the transient it starts: of a general length (#106) at its pieces'
        ends (``_Episode.knots``), where its rates change, and of an
        exponential one (#220) at geometric offsets at the length's scale
        (the test's, and the test's and repair's together), closing in on
        the test as a tested unit's breaks close in on 0."""
        assert self._tests is not None
        period = self.period
        episodes = getattr(self._chain, "episodes", {})
        times = [np.array([test.time for test in self._tests])]
        for test in self._tests:
            if test.kind != TEST or self._timings is None:
                continue
            timing = self._timings[test.member]
            offsets = []
            if test.member in episodes:
                offsets.append(episodes[test.member].knots)
            else:
                scale = 0.0
                for length in (timing.test, timing.repair):
                    if length.rate is not None:
                        scale += 1.0 / length.rate
                        stop = math.ceil(math.log2(period / scale))
                        powers = 2.0 ** np.arange(-3.0, stop + 1.0)
                        offsets.append(timing.test.fixed + scale * powers)
            for after in offsets:
                at = test.time + after[after < period]
                at -= period * np.floor((at - 1e-12 * period) / period)
                times.append(at)
        return np.unique(np.concatenate(times))

    def knots(self, start: float, stop: float) -> np.ndarray:
        """Where its states bend or jump: the tests and the transients
        they start (every period, see ``_bends``), or the chain's
        times."""
        if self._tests is None:
            return self._chain.knots(start, stop)
        times = self._bends()
        first = int(np.floor(start / self.period))
        last = int(np.ceil(stop / self.period))
        every = (
            times[None, :] + self.period * np.arange(first, last + 1)[:, None]
        ).ravel()
        # The ends of the repairs under way at 0, and of the pieces of one of
        # a general length (#106).
        once = [np.array([test.time for test in self._once])]
        left = getattr(self._chain, "left_pieces", {})
        once += [knots for knots, _ in left.values()]
        every = np.concatenate([every, *once])
        dates = np.array(sorted(self.tests(just_after(stop))))
        if dates.size:
            # A test is on its member's own date (see ``_Calendar``).
            date = dates[nearest(dates, every)]
            same = np.isclose(every, date, rtol=ROUNDED, atol=0.0)
            every = np.where(same, date, every)
        return np.concatenate(
            [[start], every[(every >= start) & (every <= stop)]]
        )

    breaks = knots


class _Staged(NamedTuple):
    """A group's members' joint states at given times partway through what
    happens to them then (see ``OverTime.staged``), read as an
    ``OverTime`` is at those times."""

    table: States

    def states(self, x, summed: bool = False) -> States:
        assert len(x) == len(self.table.probabilities)
        return self.table


#: The most values (a probability for each node, or two, at each point)
#: the points of every combination of every group's states may take,
#: where an analysis splits each time by them (#218).
SPLIT_VALUES = 1 << 27


def check_split(times: int, counts, values: int, what: str, groups) -> None:
    """Refuse, before anything is built, to split each of ``times`` times
    by every combination of the states of ``groups`` (each one's members, and
    ``counts``, how many states it has) where the points would take more than
    ``SPLIT_VALUES`` values (``values`` at each point): ``what`` is the
    analysis that would."""
    points = times * math.prod(counts)
    if points * max(values, 1) <= SPLIT_VALUES:
        return
    raise NotImplementedError(
        f"{what} takes every combination of the states of the components "
        f"in {[list(members) for members in groups]} at once: "
        f"{math.prod(counts):,} of them, at each of "
        f"{times:,} times, too many to work out exactly (more than "
        f"{SPLIT_VALUES:,} values). The long-run values, the importance "
        "measures and the values over time condition on each group within "
        "its own module instead. Simulate the system with availability() "
        "or cost(), which take the groups in."
    )


class _GroupsCurve:
    """The groups' states over time, as the analyses over a window follow
    them: when they settle into a constant or a period, and where they
    bend."""

    def __init__(self, groups: Sequence[OverTime]):
        from ._curves import _settling

        self.groups = list(groups)
        self.settle, self.period = _settling(self.groups)

    def knots(self, start: float, stop: float) -> np.ndarray:
        parts = [group.knots(start, stop) for group in self.groups]
        return np.concatenate(parts) if parts else np.array([start])

    breaks = knots

    def jump_times(self, stop: float) -> np.ndarray:
        """The times in ``(0, stop)`` at which a group's states jump
        down (see ``OverTime.jump_times``)."""
        parts = [group.jump_times(stop) for group in self.groups]
        return np.unique(np.concatenate(parts)) if parts else np.empty(0)


class GroupsSystem:
    """A system with common-cause groups over time, as the analyses
    over a window evaluate it at given times (the hook
    ``RepairableRBD._window_counts`` takes as ``crew``, as for repair
    crews' ``_chain_transient.CrewSystem``). Its nodes outside the groups
    are independent of the groups and of each other, and given by their
    availabilities at each time; each group's members' joint states come
    from its chain over time (``groups``, see ``OverTime``). At a time,
    each combination of each group's members up or down has its
    probability, and the system is worked out with those members up or
    down for certain and the other nodes at their availabilities then: its
    availability, and each other node's Birnbaum importance, are the
    averages over the combinations, as in the long run (see
    ``RepairableRBD._with_ccf_groups``). Each cause strikes at its rate
    (``causes``, by group, see ``_ccf_states.cause_rates``) and fails the
    members it names that are up: the system's failures by the groups' members
    are each cause's rate times the rise in its unavailability that the cause
    makes then. Where a group's chain says how often each of its moves is made
    (``moves``: components that dependencies tie together, or lives and
    repairs that are not exponential), each counts by the rise that it makes
    from the combination it is made in."""

    def __init__(self, rbd, groups, causes, working, broken, method: str):
        self.rbd = rbd
        self.groups = list(groups)
        self.causes = list(causes)
        self.working, self.broken = set(working), set(broken)
        self.method = method
        self.served = [m for group in self.groups for m in group.members]
        #: What the system's failures by the groups' causes are counted
        #: under (see ``caused``): each member, for its own, and the group,
        #: for those that strike more than one.
        self.cause_keys: List[Hashable] = []
        for group, (_, shared) in zip(self.groups, self.causes):
            self.cause_keys += group.members
            if np.any(shared):
                self.cause_keys.append(group.members)
        #: For the pieces of the integrals: the groups' knots and settling.
        self.curve = _GroupsCurve(self.groups)

    def jump_times(self, stop: float) -> np.ndarray:
        """The times in ``(0, stop)`` at which the groups' states jump
        down, a member's test that takes time starting (#220): the
        system's planned outages there are counted from its values
        just before and at them, as a node's at its exact times (see
        ``_windows._atom_groups``)."""
        return self.curve.jump_times(stop)

    def staged(self, times, just, back) -> "GroupsSystem":
        """The system at ``times`` with its groups partway through what
        happens to them then (see ``OverTime.staged``)."""
        out = copy.copy(self)
        out.groups = [group.staged(times, just, back) for group in self.groups]
        return out

    def at(
        self,
        values: dict,
        x: np.ndarray,
        tables=None,
        failures=None,
        summed: bool = False,
    ):
        """The system at the times ``x`` (see
        ``RepairableRBD._ccf_tabled``): each node outside the groups up
        with the probability ``values[node]`` then, and down with
        ``failures[node]`` (one less, by default), and each group's
        members in their joint states then (``tables``, where given, in place
        of their chains', ``summed`` over time or not, see ``Moves``)."""
        from . import _ccf_groups, _windows

        size = len(x)

        def over(by_node: dict) -> dict:
            return {
                node: np.broadcast_to(np.asarray(v, dtype=float), (size,))
                for node, v in by_node.items()
            }

        p = _windows._filled(
            self.rbd, over(values), size, self.working, self.broken
        )
        q = {node: 1.0 - value for node, value in p.items()}
        q.update(over(failures or {}))
        if tables is None:
            tables = [group.states(x, summed) for group in self.groups]
        for states in tables:
            up, down = states.each()
            p.update(zip(states.members, up.T))
            q.update(zip(states.members, down.T))
        return _ccf_groups._ccf_tabled(self.rbd, p, q, tables)

    def probabilities(
        self, values: dict, x: np.ndarray, failures: Optional[dict] = None
    ):
        """The system's availability and unavailability at the times
        ``x``, each node outside the groups up with the probability
        ``values[node]`` and down with ``failures[node]`` (see
        ``evaluate``)."""
        x = np.asarray(x, dtype=float).ravel()
        up, down = self.at(values, x, failures=failures).system()
        return self._clipped(up, down)

    def _clipped(self, up, down) -> Tuple[np.ndarray, np.ndarray]:
        up = up if self.method == "p" else 1.0 - down
        return np.clip(up, 0.0, 1.0), np.clip(down, 0.0, 1.0)

    def importance(
        self, values: dict, x: np.ndarray, failures: Optional[dict] = None
    ) -> dict:
        """Each node outside the groups' Birnbaum importance at the times
        ``x`` (see ``evaluate``)."""
        x = np.asarray(x, dtype=float).ravel()
        evaluation = self.at(values, x, failures=failures)
        return self._importance(evaluation, values, *evaluation.system())

    @staticmethod
    def _importance(evaluation, values: dict, up, down) -> dict:
        """Each node of ``values``' Birnbaum importance: the difference
        the node held working or failed makes to the system, from
        whichever end keeps its precision (its unavailability, where the
        system is more often up)."""
        out = {}
        for node in values:
            up_1, down_1 = evaluation.system(hold={node: True})
            up_0, down_0 = evaluation.system(hold={node: False})
            out[node] = np.where(down <= up, down_0 - down_1, up_1 - up_0)
        return out

    def availability(self, values: dict, tables: list) -> np.ndarray:
        """The system's availability at each row, with each node outside
        the groups up with the probability ``values[node]`` and each
        group's members in their joint states ``tables`` (one row each)."""
        rows = len(tables[0].probabilities) if tables else 1
        evaluation = self.at(values, np.zeros(rows), tables)
        return 1.0 - evaluation.system()[1]

    def _causes(self, evaluation, x: np.ndarray, summed: bool) -> dict:
        """The rate of the system's failures by each cause at the times ``x``
        of the ``evaluation`` (see ``caused``), ``summed`` over time or not
        (see ``Moves``), and not clipped at 0."""
        out: dict = {}
        for number, group in enumerate(self.groups):
            if group.moves is None:
                out.update(evaluation.caused(number, *self.causes[number]))
                continue
            made = evaluation.moved(number, group.down, group.moves, x, summed)
            out.update({key: by[0] for key, by in made.items()})
        return out

    def caused(
        self,
        values: dict,
        x: np.ndarray,
        failures: Optional[dict] = None,
        summed: bool = False,
    ) -> dict:
        """The rate of the system's failures by each cause at the times
        ``x`` (see ``evaluate``): a member's own causes under its name, and
        each group's causes that strike more than one member under the
        tuple of its members."""
        x = np.asarray(x, dtype=float).ravel()
        evaluation = self.at(values, x, failures=failures, summed=summed)
        return {
            key: np.maximum(v, 0.0)
            for key, v in self._causes(evaluation, x, summed).items()
        }

    def evaluate(
        self,
        values: dict,
        x: np.ndarray,
        failures: Optional[dict] = None,
        summed: bool = False,
    ):
        """At the times ``x``, with each node outside the groups up with the
        probability ``values[node]`` (an array over ``x``), and down with
        ``failures[node]`` (one less, by default): each such node's
        Birnbaum importance (a dict), the system's availability and
        unavailability, the rate of its failures by the groups' causes
        (``summed`` over time or not, see ``Moves``), and each member's
        unavailability (a dict). Each group is
        conditioned on within the smallest module holding its members (see
        ``RepairableRBD._ccf_tabled``, #218)."""
        x = np.asarray(x, dtype=float).ravel()
        evaluation = self.at(values, x, failures=failures, summed=summed)
        up, down = evaluation.system()
        importance = self._importance(evaluation, values, up, down)
        rate: Any = np.zeros(len(x))
        for value in self._causes(evaluation, x, summed).values():
            rate = rate + value
        own = {member: evaluation.failing(member) for member in self.served}
        up, down = self._clipped(up, down)
        return importance, up, down, np.maximum(rate, 0.0), own


class GroupsCurve:
    """A system with common-cause groups over time, from its nodes
    outside the groups (``curves``, as another RBD's) and its groups'
    states (``system``, a ``GroupsSystem``): its point availability, and
    its events counted as another RBD counts its nodes', the groups'
    members' failures by their causes (see ``GroupsSystem``)."""

    def __init__(self, rbd, curves: dict, system: GroupsSystem):
        from ._curves import _settling

        self.rbd = rbd
        self.curves = curves
        self.system = system
        #: As a node with capacities of another RBD: refused, as yet.
        self.capacity = None
        self.settle, self.period = _settling([*curves.values(), system.curve])

    def _probabilities(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The system's availability and unavailability at the times
        ``x``, from its nodes' own probabilities of being down."""
        from ._curves import _nodes_down_at

        x = np.asarray(x, dtype=float)
        flat = x.ravel()
        failures = _nodes_down_at(self.curves, flat)
        values = {node: 1.0 - q for node, q in failures.items()}
        up, down = self.system.probabilities(values, flat, failures)
        return up.reshape(x.shape), down.reshape(x.shape)

    def at(self, x: np.ndarray) -> np.ndarray:
        return self._probabilities(x)[0]

    def down_at(self, x: np.ndarray) -> np.ndarray:
        """The system's point unavailability at the times ``x``, worked
        out in its own right."""
        return self._probabilities(x)[1]

    def intensity(self, x: np.ndarray) -> np.ndarray:
        """The system's failures per unit of time at each time ``x`` (see
        ``_windows._failing``)."""
        from . import _windows

        return _windows._failing(self.rbd, self.curves, x, crew=self.system)

    def events(self, x: np.ndarray):
        """The system's expected failures and planned outages before each
        time ``x`` (see ``RepairableRBD._window_counts``)."""
        from . import _windows
        from ._point_availability import _events

        x = np.asarray(x, dtype=float)
        counts = _windows._window_counts(
            self.rbd,
            self.curves,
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

    def atoms(self, stop: float):
        """The system's failures and planned outages at exact times before
        ``stop``: its nodes outside the groups', and the planned outages
        where a group's members' tests that take time start (the groups'
        members fail only at random times)."""
        from . import _windows

        return _windows._system_atoms(
            self.rbd, self.curves, stop, crew=self.system
        )

    def knots(self, start: float, stop: float) -> np.ndarray:
        parts = [self.system.curve.knots(start, stop)]
        parts += [curve.knots(start, stop) for curve in self.curves.values()]
        return np.concatenate(parts)

    def breaks(self, start: float, stop: float) -> np.ndarray:
        from ._point_availability import curve_breaks

        return self._theirs(start, stop, curve_breaks)

    def may_jump(self, start: float, stop: float) -> np.ndarray:
        from ._point_availability import curve_jumps

        return self._theirs(start, stop, curve_jumps)

    def _theirs(self, start: float, stop: float, times_of) -> np.ndarray:
        """The times of the groups' chains, and ``times_of(curve, start,
        stop)`` of each other node's curve."""
        parts = [self.system.curve.breaks(start, stop)]
        parts += [times_of(c, start, stop) for c in self.curves.values()]
        return np.concatenate(parts)

    def grids(self) -> list:
        from ._point_availability import curve_grids

        return [g for c in self.curves.values() for g in curve_grids(c)]
