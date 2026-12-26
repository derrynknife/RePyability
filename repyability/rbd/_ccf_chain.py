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

In the redundancy allocation (#158) a member may have copies, which join
its group (a ``BetaFactor`` model's ``beta`` holding at any size: its
shared cause fails every copy of every member). A member's copies are
alike, with the same rates, causes and tests, so the chain need only count
how many of each member's copies are at each level (``_Counted``), and the
member's node is down while all of them are. With one copy each, the
counts are the members' own levels, in the same order, and the chain is
the group's own.
"""

import bisect
import copy
import math
from itertools import groupby, product
from typing import (
    Any,
    Dict,
    Hashable,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import surpyval as surv

from repyability.rbd._measures import gained
from repyability.utils.vectors import ROUNDED, just_after

from ._point_availability import chain_due, last_test, nearest
from ._two_times import two_times

#: The most states a group's chain may have.
MAX_STATES = 20_000

UP, FOUND, MISSED = 0, 1, 2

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


class GroupStates(NamedTuple):
    """Which of a group's ``members`` are down in each combination
    (``down``, one row per combination, every combination of the members
    up or down), and each combination's probability at each time
    (``probabilities``, one row per time, adding up to 1)."""

    members: Tuple[Hashable, ...]
    down: np.ndarray
    probabilities: np.ndarray


#: The members' failure rate (one, which a group's model splits), or each
#: member's own (a sequence, to which a ``Shocks`` group's shocks add).
Rates = Union[float, Sequence[float]]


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


def _states(n: int, levels: int) -> np.ndarray:
    """Every state of ``n`` members with ``levels`` levels each, one row
    per state (its index read in base ``levels``, the first member
    last)."""
    return np.array(list(product(range(levels), repeat=n)), dtype=np.int8)[
        :, ::-1
    ]


def _index(states: np.ndarray, levels: int) -> np.ndarray:
    """Each state's index (see ``_states``)."""
    return states.astype(np.int64) @ (levels ** np.arange(states.shape[1]))


class _Counted:
    """The states of a group's members, ``counts[i]`` alike copies of
    member ``i`` (see the module's notes), each copy up or down at one of
    the levels below ``levels`` (``FOUND``, and with three ``MISSED``): a
    state counts how many of each member's copies are ``found`` and
    ``missed`` (one row per state, one column per member), the others
    ``up``. Each member's counts are a digit of the state's index, the
    first member's the lowest, its (found, missed) counts in the order
    (0, 0), (1, 0), ... (counts, 0), (0, 1), (1, 1), ...: with one copy
    each, the states are those of ``_states(n, levels)``, in its order."""

    def __init__(self, members, counts, levels: int):
        self.counts = counts = np.asarray(counts, dtype=np.int64)
        options = [
            [
                (f, m)
                for m in (range(c + 1) if levels == 3 else (0,))
                for f in range(c + 1 - m)
            ]
            for c in counts.tolist()
        ]
        self.size = size = math.prod(len(o) for o in options)
        _check_size(size, members)
        radices = np.array([len(o) for o in options], dtype=np.int64)
        self.strides = np.concatenate([[1], np.cumprod(radices)[:-1]]).astype(
            np.int64
        )
        state = np.arange(size, dtype=np.int64)
        n = len(counts)
        self.found = np.empty((size, n), dtype=np.int64)
        self.missed = np.empty((size, n), dtype=np.int64)
        self.place = []
        for i, (c, pairs) in enumerate(zip(counts.tolist(), options)):
            place = np.full((c + 1, c + 1), -1, dtype=np.int64)
            for k, (f, m) in enumerate(pairs):
                place[f, m] = k
            self.place.append(place)
            digit = (state // self.strides[i]) % radices[i]
            self.found[:, i] = np.array([f for f, _ in pairs])[digit]
            self.missed[:, i] = np.array([m for _, m in pairs])[digit]
        self.up = counts[None, :] - self.found - self.missed

    def index(self, found: np.ndarray, missed: np.ndarray) -> np.ndarray:
        """The index of the states with these counts."""
        out = np.zeros(len(found), dtype=np.int64)
        for i, place in enumerate(self.place):
            out += place[found[:, i], missed[:, i]] * self.strides[i]
        return out

    def strike(
        self, struck: Tuple[int, ...], level: int, own: bool
    ) -> Tuple[np.ndarray, np.ndarray]:
        """The state each state goes to when a cause strikes the members
        ``struck``, to ``level``: a member's ``own`` cause one of its up
        copies (each at the cause's rate, so the rate is as many times the
        cause's as it has up), a shared one every up copy of each. Also
        that multiple of the cause's rate (1 for a shared cause)."""
        found, missed = self.found.copy(), self.missed.copy()
        hit = found if level == FOUND else missed
        times = np.ones(self.size)
        for i in struck:
            if own:
                hit[:, i] += np.minimum(self.up[:, i], 1)
                times = self.up[:, i].astype(float)
            else:
                hit[:, i] += self.up[:, i]
        return self.index(found, missed), times

    def combinations(self) -> Tuple[np.ndarray, np.ndarray]:
        """Every combination of the members up or down (``down``, in the
        order of ``_states(n, 2)``), a member down while every copy of it
        is, and the combination of each state."""
        n = len(self.counts)
        down = _states(n, 2).astype(bool)
        return down, _index((self.up == 0).astype(np.int8), 2)


#: A move of a group's chain: whose it is (a member's position, for its
#: own cause and its repairs, or ``SHARED`` for a cause that strikes more
#: than one), and its sources, targets and rates.
Move = Tuple[int, np.ndarray, np.ndarray, np.ndarray]
SHARED = -1


def _revealed_moves(
    model,
    members: Sequence[Hashable],
    rate: Rates,
    repair: Rates,
    counts: Optional[Sequence[int]] = None,
) -> Tuple[int, List[Move]]:
    """The moves between the states of a group whose members' failures
    are revealed, each repaired at rate ``repair`` (independently: as many
    repairs at once as are needed; for a ``Shocks`` group, a sequence of
    each member's, see ``causes``), its states those of ``_Counted``
    (with ``counts`` copies of each member, by default one: each state
    then its own combination of the members up or down), and how many
    states it has. Each move is labelled with whose it is (see
    ``Move``)."""
    n = len(members)
    space = _Counted(members, [1] * n if counts is None else counts, 2)
    source = np.arange(space.size)
    out: List[Move] = []
    for number, (struck, cause) in enumerate(causes(model, members, rate)):
        target, times = space.strike(struck, FOUND, own=number < n)
        moves = target != source
        out.append(
            (
                number if number < n else SHARED,
                source[moves],
                target[moves],
                cause * times[moves],
            )
        )
    for i in range(n):
        down = space.found[:, i] > 0
        fixed = space.found.copy()
        fixed[:, i] -= down.astype(np.int64)
        out.append(
            (
                i,
                source[down],
                space.index(fixed, space.missed)[down],
                _of(repair, i) * space.found[down, i].astype(float),
            )
        )
    return space.size, out


def _of(rates: Rates, i: int) -> float:
    """Member ``i``'s rate: the members' one, or its own of a
    sequence."""
    return rates if isinstance(rates, (int, float)) else float(rates[i])


def _revealed_flow(
    model,
    members: Sequence[Hashable],
    rate: Rates,
    repair: Rates,
    counts: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """The rates between the states of a group whose members' failures
    are revealed (see ``_revealed_moves``)."""
    size, moves = _revealed_moves(model, members, rate, repair, counts)
    flow = np.zeros((size, size))
    for _, begin, end, value in moves:
        np.add.at(flow, (begin, end), value)
    return flow


def revealed(
    model,
    members: Sequence[Hashable],
    rate: Rates,
    repair: Rates,
    counts: Optional[Sequence[int]] = None,
) -> GroupStates:
    """The long-run states of a group whose members' failures are
    revealed, each repaired at rate ``repair`` (independently: as many
    repairs at once as are needed), with ``counts`` copies of each member
    (see ``_Counted``)."""
    n = len(members)
    stationary = gth(_revealed_flow(model, members, rate, repair, counts))
    space = _Counted(members, [1] * n if counts is None else counts, 2)
    combinations, combination = space.combinations()
    grouped = np.bincount(
        combination, weights=stationary, minlength=len(combinations)
    )
    return GroupStates(tuple(members), combinations, grouped[None, :])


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


#: The levels a member may go to, each with its chance.
Ways = List[Tuple[float, int]]

#: Where a chain's states go: for each way, the share of each state that
#: takes it, and the state it goes to.
Moving = List[Tuple[np.ndarray, np.ndarray]]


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

    def then(self, other: "Duration"):
        """``P(this and then other > s)``, a function of the times
        ``s``."""
        if not self.random:
            return lambda s: other.sf(s - self.fixed)
        if not other.random:
            return lambda s: self.sf(s - other.fixed)
        first, second = (
            each.model
            or surv.Exponential.from_params([each.rate], f0=each.at_once)
            for each in (self, other)
        )
        return two_times(first, second).sf


#: The chance a test or repair of a random length may still run, past
#: its ``tail``: what the chain leaves out where it takes their ends from
#: the time since the test that started them (#106).
TAIL = 1e-12


class Timing(NamedTuple):
    """How long a member's tests and repairs take (see ``Duration``)."""

    test: Duration = Duration()
    repair: Duration = Duration()

    @property
    def takes_time(self) -> bool:
        return self.test.takes_time or self.repair.takes_time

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


#: The most memory a chain's transitions over the steps it has taken more
#: than once may hold (see ``_Hidden.evolve``).
_TRANSITION_BYTES = 1 << 26


class _Hidden:
    """The chain of a group whose members' failures are hidden, found by
    their tests (see ``hidden``): its states, a step of the uniformized
    chain between tests, and where each member's test takes each state."""

    def __init__(
        self,
        model,
        members,
        rate: Rates,
        coverage: float,
        counts: Optional[Sequence[int]] = None,
    ):
        n = len(members)
        self.partial = partial = coverage < 1.0
        self.levels = levels = 3 if partial else 2
        space = _Counted(
            members, [1] * n if counts is None else counts, levels
        )
        self.size = size = space.size
        # The uniformized chain: a step of it is the chance of each move in
        # a time 1 / pace.
        source = np.arange(size)
        #: The causes' moves, labelled (see ``Move``).
        self.moves: List[Move] = []
        for number, (struck, cause) in enumerate(causes(model, members, rate)):
            for level, share in ((FOUND, coverage), (MISSED, 1.0 - coverage)):
                if share <= 0.0 or (level == MISSED and not partial):
                    continue
                target, times = space.strike(struck, level, own=number < n)
                moved = target != source
                self.moves.append(
                    (
                        number if number < n else SHARED,
                        source[moved],
                        target[moved],
                        cause * share * times[moved],
                    )
                )
        outflow = np.zeros(size)
        for _, begin, _, value in self.moves:
            np.add.at(outflow, begin, value)
        self.pace = pace = float(outflow.max()) if self.moves else 0.0
        step = np.zeros((size, size))
        if pace > 0.0:
            for _, begin, end, value in self.moves:
                np.add.at(step, (begin, end), value / pace)
        np.fill_diagonal(step, 1.0 - outflow / pace if pace > 0.0 else 1.0)
        self.step = step
        # Each member's tests (of all its copies): where each state goes.
        self.found = []
        for i in range(n):
            after = {}
            for full in (False, True):
                found, missed = space.found.copy(), space.missed.copy()
                found[:, i] = 0
                if full:
                    missed[:, i] = 0
                after[full] = space.index(found, missed)
            self.found.append(after)
        self.combinations, self.combination = space.combinations()
        self.space = space

    def evolve(self, v: np.ndarray, dt: float, rates=()) -> np.ndarray:
        """``v exp(G dt)`` (see ``_uniformized``): ``exp(G dt)`` worked out
        as a matrix and kept once the same comes again (#229), as the steps
        between tests and times repeat, period after period."""
        if not dt > 0.0:
            return v
        key = (float(dt), tuple(rates))
        kept = self.__dict__.setdefault("_transitions", {})
        found = kept.get(key)
        if found is None:
            # The first time, the vector alone.
            if len(kept) * 8 * self.size**2 >= _TRANSITION_BYTES:
                kept.clear()
            kept[key] = False
            return self._uniformized(v, dt, rates)
        if found is False:
            found = kept[key] = _shares(
                self._uniformized(np.eye(self.size), dt, rates)
            )
        return v @ found

    def _step(self, rates) -> Tuple[np.ndarray, float]:
        """A step of the uniformized chain, and how many there are per unit
        time (``rates``: see ``_Timed``)."""
        return self.step, self.pace

    def _uniformized(self, v: np.ndarray, dt: float, rates=()) -> np.ndarray:
        """``v exp(G dt)`` (``v`` a vector, or a matrix's rows), by
        uniformization, ``G`` the chain's moves (the varying ones at
        ``rates``, see ``_Timed``): the whole steps of ``8 / pace`` (short
        enough for ``exp(-x)`` not to underflow) through their matrices for
        1, 2, 4, ... of them, kept by rates (each the square of the one
        before: sums of positive terms), and what is left by the series.
        The chain keeps all of its states, so each row of a matrix adds up
        to 1: it is made to, as each square would double what rounding
        leaves it short of that."""
        step, pace = self._step(rates)
        if not pace > 0.0:
            return v
        whole = 8.0 / pace
        count = int(dt // whole)
        left = dt - whole * count
        kept = self.__dict__.setdefault("_powers", {})
        if sum(map(len, kept.values())) * 8 * self.size**2 >= (
            _TRANSITION_BYTES
        ):
            kept.clear()
        powers = kept.setdefault(tuple(rates), [])
        k = 0
        while count:
            if k == len(powers):
                powers.append(
                    _shares(
                        powers[-1] @ powers[-1]
                        if powers
                        else _series(np.eye(self.size), step, 8.0)
                    )
                )
            if count & 1:
                v = v @ powers[k]
            count >>= 1
            k += 1
        return _series(v, step, pace * left) if left > 0.0 else v

    def tested_at(self, v: np.ndarray, test: "ProofTest") -> np.ndarray:
        """``v`` after the member's test ``test``."""
        target = self.found[test.member][test.full or not self.partial]
        return np.bincount(target, weights=v, minlength=self.size)

    def start(self) -> np.ndarray:
        """Every member up."""
        v = np.zeros(self.size)
        v[0] = 1.0
        return v

    def _placed(self, member: int, level: int) -> np.ndarray:
        """The state each state goes to with ``member`` put at
        ``level``."""
        space = self.space
        found, missed = space.found.copy(), space.missed.copy()
        found[:, member] = int(level == FOUND)
        missed[:, member] = int(level == MISSED)
        return space.index(found, missed)

    def placed(self, v: np.ndarray, member: int, level: int) -> np.ndarray:
        """``v`` with ``member`` put at ``level``, whatever its level
        was."""
        target = self._placed(member, level)
        return np.bincount(target, weights=v, minlength=self.size)

    def started(self, known: Sequence[float], levels: dict) -> np.ndarray:
        """The states at 0 from the members' states (#106): each member
        ``i`` known to be up ``known[i]`` before 0 (when it was last
        tested and found working, or put into service), but those in
        ``levels``, ``(level, up)``, at that level at 0 unless they are up
        (with chance ``up``, 0 for one that is down). Each cause strikes
        the members up since they were known up, alike, as from 0 on: from
        every member up at the earliest, the members are put up as they
        come to be known up, the causes followed between (what a member's
        level was before it was known up does not change the others': a
        cause strikes each up member whatever the others' levels are)."""
        v = self.start()
        now = -max(list(known) + [0.0])
        for member in sorted(range(len(known)), key=lambda i: -known[i]):
            v = self._uniformized(v, -known[member] - now)
            now = -known[member]
            v = self.placed(v, member, UP)
        v = self._uniformized(v, -now)
        for member, (level, up) in levels.items():
            v = up * v + (1.0 - up) * self.placed(v, member, level)
        return v

    def _advance(self, v: np.ndarray, start: float, stop: float):
        """``v`` followed from ``start`` to ``stop``, with no test
        between."""
        return self.evolve(v, stop - start)

    def _advance_many(self, v: np.ndarray, start: float, times: np.ndarray):
        """``v`` followed from ``start`` to each of ``times`` (rows;
        increasing, none before ``start``), with no test between."""
        out = np.empty((len(times), self.size))
        now = start
        for row, t in enumerate(times):
            v = self._advance(v, now, float(t))
            now = float(t)
            out[row] = v
        return out

    def grouped(self, states: np.ndarray) -> np.ndarray:
        """Each row of ``states`` summed over each combination of the
        members up or down."""
        out = np.zeros((len(states), len(self.combinations)))
        for j in range(len(self.combinations)):
            out[:, j] = states[:, self.combination == j].sum(axis=1)
        return out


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


class _Timed(_Hidden):
    """``_Hidden`` for members whose tests or repairs take time (#220,
    see the module's notes), one copy of each member: each member's level
    is one of ``levels`` (``UP``, ``FOUND``, ``MISSED`` where tests can
    miss a failure, ``OFF`` and ``TESTING`` where tests take time,
    ``REPAIR`` where repairs do, ``LEFT`` for a repair under way at the
    start), a state one level for each member (see ``_states``). Causes
    strike the members that are up; a test or repair of an exponential
    length ends at its rate; one of a fixed length ends at a
    ``ProofTest`` of its ``kind``, a fixed time after the test; and one
    of any other length (#106) at a rate that varies with the time since
    the member's last test (``_Episode``): the chain is then followed
    piece by piece (``_advance``), each piece's rates constant. A
    member in ``lefts`` may start in a repair under way (``Left``): one
    of a fixed length ends at an ``ENDED`` event, one of a general length
    at a rate that varies with the time from 0."""

    def __init__(
        self,
        model,
        members,
        rate: Rates,
        coverage: float,
        timings,
        lefts: Optional[Dict[int, "Left"]] = None,
    ):
        n = len(members)
        lefts = {} if lefts is None else dict(lefts)
        self.partial = partial = coverage < 1.0
        tests_take = any(t.test.takes_time for t in timings)
        repairs_take = any(t.repair.takes_time for t in timings)
        ladder = [UP, FOUND] + ([MISSED] if partial else [])
        ladder += [OFF, TESTING] if tests_take else []
        ladder += [REPAIR] if repairs_take else []
        ladder += (
            [LEFT]
            if any(left.level == LEFT for left in lefts.values())
            else []
        )
        #: The levels a member may be at.
        self.ladder = ladder
        self.levels = count = len(ladder)
        self.code = code = {level: k for k, level in enumerate(ladder)}
        self.states = states = _states(n, count)
        self.size = size = len(states)
        _check_size(size, members)
        source = np.arange(size)

        def index(target: np.ndarray) -> np.ndarray:
            return _index(target, count)

        def moving(member: int, rules: Dict[int, Ways]) -> Moving:
            """Where each state goes with ``member`` moved by ``rules``
            (``{level: ways}``), the others as they are."""
            column = states[:, member]
            found = []
            for k in range(max(map(len, rules.values()))):
                share, target = np.full(size, float(k == 0)), states.copy()
                for old, ways in rules.items():
                    if old in code:
                        at = column == code[old]
                        chance, new = ways[k] if k < len(ways) else (0.0, old)
                        share[at], target[at, member] = chance, code[new]
                found.append((share, index(target)))
            return found

        #: The continuous moves at constant rates, labelled (see ``Move``).
        self.moves: List[Move] = []
        #: The moves at rates that vary (#106): whose, which end (of the
        #: ``"test"``, the ``"repair"``, or the repair under way at the
        #: start, ``"left"``), and their sources and targets, with the share
        #: of the rate that each takes.
        self.varying: List[
            Tuple[int, str, np.ndarray, np.ndarray, np.ndarray]
        ] = []
        for number, (struck, cause) in enumerate(causes(model, members, rate)):
            for level, share in ((FOUND, coverage), (MISSED, 1.0 - coverage)):
                if share <= 0.0 or (level == MISSED and not partial):
                    continue
                target = states.copy()
                for i in struck:
                    target[:, i] = np.where(
                        states[:, i] == code[UP], code[level], states[:, i]
                    )
                struck_to = index(target)
                moved = struck_to != source
                self.moves.append(
                    (
                        number if number < n else SHARED,
                        source[moved],
                        struck_to[moved],
                        np.full(int(moved.sum()), cause * share),
                    )
                )
        self.jumps: Dict[Tuple[int, int, bool], Moving] = {}
        #: Where each member's test takes it if it takes any time at all.
        self.stops: Dict[Tuple[int, bool], Moving] = {}
        #: Each member's test and repair where one varies (see
        #: ``_Episode``), and the pieces of a general repair under way at
        #: the start.
        self.episodes: Dict[int, _Episode] = {}
        self.left_pieces: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        back: Ways = [(1.0, UP)]
        for i, timing in enumerate(timings):
            mended = timing.repair.leads(REPAIR, back)
            ends = {
                "test": {OFF: back, TESTING: mended},
                "repair": {REPAIR: back},
            }
            varies = dict(zip(("test", "repair"), timing.varies))
            if any(varies.values()):
                self.episodes[i] = _Episode(timing)
            for which, duration in (
                ("test", timing.test),
                ("repair", timing.repair),
            ):
                if duration.rate is not None or varies[which]:
                    for old, ways in ends[which].items():
                        for part, into in moving(i, {old: ways}):
                            hit = (into != source) & (part > 0.0)
                            if not hit.any():
                                continue
                            go = source[hit], into[hit]
                            if duration.rate is None:
                                self.varying.append((i, which, *go, part[hit]))
                            else:
                                rates = duration.rate * part[hit]
                                self.moves.append((i, *go, rates))
                elif duration.fixed > 0.0:
                    kind = TESTED if which == "test" else REPAIRED
                    over = moving(i, ends[which])
                    self.jumps[(i, kind, False)] = over
                    self.jumps[(i, kind, True)] = over
            # Its test: off line if it takes time, a failure found into its
            # test or repair; one in its own test or repair is not done.
            for full in (False, True):
                tested = [FOUND, MISSED] if partial and full else [FOUND]
                rules = dict.fromkeys(
                    tested, timing.test.leads(TESTING, mended)
                )
                rules[UP] = timing.test.leads(OFF, back)
                self.jumps[(i, TEST, full)] = moving(i, rules)
                if timing.test.takes_time:
                    rules = dict.fromkeys(tested, [(1.0, TESTING)])
                    rules[UP] = [(1.0, OFF)]
                    self.stops[(i, full)] = moving(i, rules)
            left = lefts.get(i)
            if left is not None and left.level == LEFT:
                ended = moving(i, {LEFT: back})
                self.jumps[(i, ENDED, False)] = ended
                self.jumps[(i, ENDED, True)] = ended
                if left.end is None:
                    self.left_pieces[i] = left.pieces()
                    ((part, into),) = ended
                    hit = into != source
                    self.varying.append(
                        (i, "left", source[hit], into[hit], part[hit])
                    )
        outflow = np.zeros(size)
        for _, sources, _, value in self.moves:
            np.add.at(outflow, sources, value)
        self.pace = pace = float(outflow.max()) if self.moves else 0.0
        step = np.zeros((size, size))
        if pace > 0.0:
            for _, sources, targets, value in self.moves:
                np.add.at(step, (sources, targets), value / pace)
        np.fill_diagonal(step, 1.0 - outflow / pace if pace > 0.0 else 1.0)
        self.step = step
        self._outflow = outflow
        self.combinations = _states(n, 2).astype(bool)
        self.combination = _index((states != code[UP]).astype(np.int8), 2)
        #: Each member's tests' times in a period of the calendar, and the
        #: period (see ``calendar``): where the time since a member's last
        #: test comes from.
        self.calendar: Optional[Tuple[List[np.ndarray], float]] = None

    def tested_at(self, v: np.ndarray, test: "ProofTest") -> np.ndarray:
        """``v`` after the member's test, or the end of its test or repair,
        ``test``."""
        full = test.full or not self.partial or test.kind != TEST
        return self._moved(v, self.jumps.get((test.member, test.kind, full)))

    def taken_off(self, v: np.ndarray, test: "ProofTest") -> np.ndarray:
        """``v`` as the member's ``test``, one that takes time, starts:
        off line, for however short a time."""
        full = test.full or not self.partial
        return self._moved(v, self.stops[(test.member, full)])

    def _moved(self, v: np.ndarray, ways: Optional[Moving]) -> np.ndarray:
        """``v`` with each state's chance shared between the states that
        ``ways`` lead to (None: as it is)."""
        if ways is None:
            return v
        out = np.zeros(self.size)
        for share, target in ways:
            out += np.bincount(target, weights=share * v, minlength=self.size)
        return out

    def _placed(self, member: int, level: int) -> np.ndarray:
        target = self.states.copy()
        target[:, member] = self.code[level]
        return _index(target, self.levels)

    def set_calendar(self, tests, period: float) -> None:
        """Take each member's tests' times from ``tests`` (``ProofTest``,
        one period of the calendar, repeating every ``period``)."""
        members = len(self.states[0]) if self.size else 0
        times: List[list] = [[] for _ in range(members)]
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

    def _advance(self, v: np.ndarray, start: float, stop: float):
        """``v`` followed from ``start`` to ``stop``, with no test
        between: at once where every rate is constant (see ``evolve``);
        otherwise piece by piece where a rate varies (#106), at the
        knots of each member's test and repair after its last test, and
        of a repair under way from 0, each piece by uniformization with
        its rates."""
        if not self.varying:
            return self.evolve(v, stop - start)
        if not stop > start:
            return v
        last, edges = self._edges(start, stop)
        for a, b in zip(edges[:-1], edges[1:]):
            v = self.evolve(v, float(b - a), self._rates(last, a, b))
        return v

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
        for i, which, *_ in self.varying:
            if which == "left":
                knots, values = self.left_pieces[i]
                k = int(np.searchsorted(knots, middle, side="right")) - 1
                rates.append(float(values[min(max(k, 0), len(values) - 1)]))
            elif np.isfinite(last[i]):
                test, repair = self.episodes[i].rates(middle - last[i])
                rates.append(test if which == "test" else repair)
            else:
                rates.append(0.0)
        return rates

    def _advance_many(self, v: np.ndarray, start: float, times: np.ndarray):
        """``v`` followed from ``start`` to each of ``times`` (see
        ``_Hidden._advance_many``): where rates vary, piece by piece, the
        times within a piece all from its start by uniformization, whose
        terms (the start's state times the step's powers) they share, each
        with its own Poisson weights."""
        if not self.varying or not len(times):
            return super()._advance_many(v, start, times)
        out = np.empty((len(times), self.size))
        last, edges = self._edges(start, float(times[-1]))
        now, row = start, 0
        for b in list(edges[1:]):
            inside = int(np.searchsorted(times, b, side="right"))
            rates = self._rates(last, now, b)
            if inside > row:
                out[row:inside] = self._spread(
                    v, times[row:inside] - now, rates
                )
                row = inside
            v = self.evolve(v, float(b - now), rates)
            now = b
        while row < len(times):  # at ``start`` itself
            out[row] = v
            row += 1
        return out

    def _spread(self, v: np.ndarray, gaps: np.ndarray, rates) -> np.ndarray:
        """``v exp(G gap)`` for each of ``gaps`` (rows; ``G`` as for
        ``_uniformized``), by uniformization sharing its terms: where the
        longest gap is short next to the uniformization's rate, else one
        by one."""
        step, pace = self._step(rates)
        if not pace > 0.0:
            return np.repeat(v[None, :], len(gaps), axis=0)
        x = pace * gaps
        if float(x.max()) > 8.0:
            return np.array([self.evolve(v, float(g), rates) for g in gaps])
        top = float(x.max())
        weight = np.exp(-x)
        out = weight[:, None] * v[None, :]
        term, k, peak = v, 0, math.exp(-top)
        while True:
            k += 1
            term = term @ step
            weight = weight * x / k
            peak *= top / k
            out += weight[:, None] * term[None, :]
            if k > top and peak < 1e-34:
                break
        return out

    def _step(self, rates) -> Tuple[np.ndarray, float]:
        """A step of the chain uniformized at its fastest outflow, ``G``
        the constant moves' rates and the varying moves' at ``rates``:
        the step, and that rate."""
        key = tuple(rates)
        kept = self.__dict__.setdefault("_steps", {})
        found = kept.get(key)
        if found is not None:
            return found
        outflow = self._outflow.copy()
        for (_, _, sources, _, share), value in zip(self.varying, rates):
            if value > 0.0:
                np.add.at(outflow, sources, value * share)
        pace = float(outflow.max()) if self.size else 0.0
        step = self.step * (self.pace / pace) if pace > 0.0 else self.step
        if pace > 0.0:
            step = step.copy()
            for move, value in zip(self.varying, rates):
                _, _, sources, targets, share = move
                if value > 0.0:
                    np.add.at(step, (sources, targets), value * share / pace)
            np.fill_diagonal(step, 1.0 - outflow / pace)
        if len(kept) * 8 * self.size**2 >= _TRANSITION_BYTES:
            kept.clear()
        kept[key] = (step, pace)
        return step, pace


def _series(v: np.ndarray, step: np.ndarray, x: float) -> np.ndarray:
    """``v`` times uniformization's series for a time of ``x`` steps of
    the uniformized chain ``step`` (``x`` at most 8, so that ``exp(-x)``
    does not underflow), to a term below 1e-34."""
    weight = math.exp(-x)
    term = v
    out = weight * term
    k = 0
    while True:
        k += 1
        term = term @ step
        weight *= x / k
        out = out + weight * term
        if k > x and weight < 1e-34:
            break
    return out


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
) -> GroupStates:
    """The long-run states, at each of ``times`` (in ``[0, period)``), of a
    group whose members' failures are hidden, found by ``tests`` (each
    member's, in ``(0, period]``, the schedule repeating every
    ``period``), with ``coverage`` the chance that a test finds a cause's
    failures (a full test finds all), and ``counts`` copies of each member
    (see ``_Counted``), tested together; or, with ``timings`` that take
    time, one copy of each, its tests and repairs taking them (see
    ``_Timed``)."""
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
    )
    return GroupStates(group.members, group.down, group.long_run(times))


class Start(NamedTuple):
    """Where a group's members start (#106), for its chain over time:
    in its long run (``stationary``), or each member ``i`` up with chance
    ``up[i]`` (1 or 0, but for one that may fail to start, see
    ``_starts``), independently of the others, and otherwise down at 0, in
    a repair. One up was known to be ``known[i]`` before 0 (when last
    tested and found working, or put into service: it may have failed
    since, unseen). One down is in a repair at a rate where its failures
    are revealed, and in the repair under way ``lefts[i]`` where they are
    hidden."""

    known: Tuple[float, ...] = ()
    up: Tuple[float, ...] = ()
    lefts: Dict[int, Left] = {}
    stationary: bool = False


class OverTime:
    """A group's members' joint states over time from every member up at
    0, or from their states (``Start``, #106) (see ``probabilities``):
    from its chain followed by uniformization (``revealed`` failures), or
    (``hidden``) through its tests' first periods, until the states repeat
    the long run's every period."""

    def __init__(self, members, combinations, settle: float, period):
        self.members = tuple(members)
        #: Which members are down in each combination (see GroupStates).
        self.down = combinations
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
        #: The chain's moves, labelled (see ``Move``), and the combination
        #: of the members up or down of each of its states (#199).
        self.moves: List[Move] = []
        self.combination = np.arange(len(combinations))
        #: The rate at which each member (columns) fails in each
        #: combination, where the others' states set it (see
        #: ``_tied_chain``) and no causes strike.
        self.failing: Optional[np.ndarray] = None

    @classmethod
    def revealed(
        cls,
        model,
        members,
        rate: Rates,
        repair: Rates,
        uniformized,
        start: Optional[Start] = None,
    ) -> "OverTime":
        """A group whose failures are revealed (see ``revealed``), its
        chain followed by ``uniformized(generator, start, steady,
        vectors)`` (a ``_chain_transient.Uniformized``): from every
        member up, or from ``start`` (its long run, or each member up or
        in a repair by its chance)."""
        size, moves = _revealed_moves(model, members, rate, repair)
        flow = np.zeros((size, size))
        for _, begin, end, value in moves:
            np.add.at(flow, (begin, end), value)
        steady = gth(flow)
        generator = flow.copy()
        np.fill_diagonal(generator, 0.0)
        np.fill_diagonal(generator, -generator.sum(axis=1))
        if start is not None and start.stationary:
            initial = steady
        else:
            up = np.ones(len(members)) if start is None else np.array(start.up)
            down = _states(len(members), 2)
            initial = np.where(down, 1.0 - up, up).prod(axis=1)
        chain = uniformized(generator, initial, steady, np.identity(size))
        out = cls(
            members, _states(len(members), 2).astype(bool), chain.settle, None
        )
        out._chain = chain
        out._tests = None
        out.moves = moves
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
    ) -> "OverTime":
        """A group whose failures are hidden (see ``hidden``): with
        ``timings`` that take time, its tests' and repairs' ends
        among its tests. From every member up at 0, or from ``start``: its
        long run at 0 (on the calendar of ``tests``), or the states its
        members' give (see ``_Hidden.started``)."""
        chain: _Hidden
        lefts = {} if start is None else start.lefts
        if _timed(timings) or lefts:
            chain = _Timed(model, members, rate, coverage, timings, lefts)
            tests = timed_events(tests, timings, period)
            chain.set_calendar(tests, period)
        else:
            chain = _Hidden(model, members, rate, coverage, counts)
            timings = None
        out = cls(members, chain.combinations, 0.0, float(period))
        out._chain = chain
        out._tests = sorted(tests)
        out._calendar = _Calendar(out._tests, timings, out.period)
        out._timings = timings
        out.moves = chain.moves
        out.combination = chain.combination
        v, once = chain.start(), []
        if start is not None and start.stationary:
            v = out._until_it_repeats(v, early=False)
        elif start is not None:
            v = chain.started(
                start.known,
                {
                    member: (left.level, start.up[member])
                    for member, left in lefts.items()
                },
            )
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
            end = self._chain._advance(
                vectors[-1], marks[-1], at + self.period
            )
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
            v = chain._advance(v, now, time)
            for event in same:
                v = chain.tested_at(v, event)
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
            out[rows] = chain._advance_many(
                vectors[mark], start, start + since[rows]
            )
        return out

    def raw(self, x) -> np.ndarray:
        """Each of the chain's states' probability (columns) at each time
        ``x`` (rows): at a test's time, after it."""
        x = np.asarray(x, dtype=float).ravel()
        if self._calendar is None:
            return _shares(self._chain.values(x))
        values = np.empty((len(x), self._chain.size))
        early = x < self.settle
        values[early] = self._from_marks(x[early], *self._early)
        count, since = self._calendar.last(x[~early])
        marks = np.where(
            count > 0, (count - 1) % len(self._calendar.marks) + 1, 0
        )
        values[~early] = self._followed(marks, since, *self._late)
        return _shares(values)

    def long_run(self, times) -> np.ndarray:
        """Each combination's probability (columns) at each of ``times``
        (rows) of a period in the long run, for a group whose failures are
        hidden: at a test's time, after it."""
        times = np.asarray(times, dtype=float).ravel()
        return self.grouped(_shares(self._from_marks(times, *self._late)))

    def probabilities(self, x) -> np.ndarray:
        """Each combination's probability (columns) at each time ``x``
        (rows): at a test's time, after it."""
        values = self.raw(x)
        if self._tests is not None:
            values = self._chain.grouped(values)
        return values

    def staged(self, times, just, back) -> "_Staged":
        """The members' joint states at each of ``times`` partway through
        what happens to them then, in the guide's order: from their states
        ``just`` before, with the tests due that take a working member off
        line (planned stops, however short) started, and of the restorations
        (the tests in no time, and the ends of tests and repairs) only those
        of the members ``back``."""
        times, just = np.asarray(times), np.asarray(just)
        values = self.raw(just)
        stops = [t.test.takes_time for t in self._timings or ()]
        for event in sorted((self._tests or []) + self._once):
            starts = event.kind == TEST and stops and stops[event.member]
            if self.members[event.member] in back:
                move = self._chain.tested_at
            elif starts:
                move = self._chain.taken_off
            else:
                continue
            ago = times - event.time
            if event.kind != ENDED:
                ago = ago - self.period * np.round(ago / self.period)
            due = (np.abs(ago) <= times - just) & (times > 0.0)
            for row in np.flatnonzero(due):
                values[row] = move(values[row], event)
        return _Staged(self.members, self.down, self.grouped(values))

    def grouped(self, values: np.ndarray) -> np.ndarray:
        """The chain's states' probabilities (rows of ``values``) summed
        over each combination of the members up or down."""
        if self._tests is None:
            return values
        return self._chain.grouped(values)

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

    def tested(self, values: np.ndarray, tests) -> np.ndarray:
        """The chain's states' probabilities (rows of ``values``) after
        ``tests``."""
        out = np.array(values, dtype=float)
        for test in tests:
            out = np.vstack([self._chain.tested_at(row, test) for row in out])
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

    members: tuple
    down: np.ndarray
    table: np.ndarray

    def probabilities(self, x) -> np.ndarray:
        assert len(x) == len(self.table)
        return self.table


#: The most values (a probability for each node, or two, at each point)
#: the points of every combination of every group's states may take,
#: where an analysis splits each time by them (#218).
SPLIT_VALUES = 1 << 27


def check_split(times: int, counts, values: int, what: str, groups) -> None:
    """Refuse, before anything is built, to split each of ``times`` times
    by every combination of the groups' states (``counts``, each group's
    number of combinations) where the points would take more than
    ``SPLIT_VALUES`` values (``values`` at each point): ``what`` is the
    analysis that would."""
    points = times * math.prod(counts)
    if points * max(values, 1) <= SPLIT_VALUES:
        return
    raise NotImplementedError(
        f"{what} takes every combination of the states of the components "
        f"in {[list(group.members) for group in groups]} at once: "
        f"{math.prod(counts):,} of them, at each of "
        f"{times:,} times, too many to work out exactly (more than "
        f"{SPLIT_VALUES:,} values). The long-run values, the importance "
        "measures and the values over time condition on each group within "
        "its own module instead. Simulate the system with availability() "
        "or cost(), which take the groups in."
    )


def _check_size(size: int, members) -> None:
    if size > MAX_STATES:
        raise NotImplementedError(
            f"The common-cause group of {list(members)} has {size} joint "
            f"states, more than the {MAX_STATES} worked out exactly: split "
            "it, or leave it out."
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
    (``causes``, by group, see ``causes``) and fails the members it names
    that are up: the system's failures by the groups' members are each
    cause's rate times the rise in its unavailability that the cause makes
    then. Components that dependencies tie together fail each at the rate
    it has in each combination (``OverTime.failing``), by the rise it makes
    there."""

    def __init__(self, rbd, groups, causes, working, broken, method: str):
        self.rbd = rbd
        self.groups = list(groups)
        self.causes = list(causes)
        self.working, self.broken = set(working), set(broken)
        self.method = method
        self.served = [m for group in self.groups for m in group.members]
        #: What the system's failures by the groups' causes are counted
        #: under (see ``caused``).
        self.cause_keys = list(
            dict.fromkeys(
                key
                for group, by in zip(self.groups, self.causes)
                for key in (
                    [self._key(group, struck) for struck, _ in by]
                    if group.failing is None
                    else group.members
                )
            )
        )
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

    def _split(self, values: dict, x: np.ndarray, chances=None):
        """The points at the times ``x`` split by the groups' combinations:
        each node's probability at each point, each point's probability,
        its time's position in ``x``, and each group's combination there.
        ``chances`` gives a group's combinations' probabilities at the
        times (rows), where not None, in place of its own. For the
        capacity over time, which takes the nodes' joint states: it
        refuses where the points would be too many (see
        ``check_split``)."""
        from . import _windows

        size = len(x)
        probabilities = _windows._filled(
            self.rbd, values, size, self.working, self.broken
        )
        check_split(
            size,
            [len(group.down) for group in self.groups],
            len(probabilities),
            "The capacity over time",
            self.groups,
        )
        index, weights = np.arange(size), np.ones(size)
        combinations: List[np.ndarray] = []
        for number, group in enumerate(self.groups):
            given = None if chances is None else chances[number]
            table = group.probabilities(x) if given is None else given
            count = table.shape[1]
            mass = (weights[:, None] * table[index, :]).ravel()
            keep = mass > 0.0
            weights = mass[keep]
            points = len(index)
            probabilities = {
                node: np.repeat(
                    np.broadcast_to(np.asarray(v, dtype=float), (points,)),
                    count,
                )[keep]
                for node, v in probabilities.items()
            }
            combinations = [np.repeat(c, count)[keep] for c in combinations]
            combinations.append(np.tile(np.arange(count), points)[keep])
            for k, member in enumerate(group.members):
                down = np.tile(group.down[:, k], points)[keep]
                probabilities[member] = np.where(down, 0.0, 1.0)
            index = np.repeat(index, count)[keep]
        return probabilities, weights, index, combinations

    def _evaluation(
        self, values: dict, x: np.ndarray, chances=None, failures=None
    ):
        """The system at the times ``x`` (see
        ``RepairableRBD._ccf_tabled``): each node outside the groups up
        with the probability ``values[node]`` then, and down with
        ``failures[node]`` (one less, by default), and each group's
        members in each of their combinations with its probability then
        (``chances[number]``, where given, in place of its chain's)."""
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
        tables = []
        for number, group in enumerate(self.groups):
            given = None if chances is None else chances[number]
            table = np.asarray(
                group.probabilities(x) if given is None else given,
                dtype=float,
            )
            tables.append(GroupStates(group.members, group.down, table))
            for k, member in enumerate(group.members):
                p[member] = table @ np.where(group.down[:, k], 0.0, 1.0)
                q[member] = table @ np.where(group.down[:, k], 1.0, 0.0)
        return _ccf_groups._ccf_tabled(self.rbd, p, q, tables)

    def probabilities(
        self, values: dict, x: np.ndarray, failures: Optional[dict] = None
    ):
        """The system's availability and unavailability at the times
        ``x``, each node outside the groups up with the probability
        ``values[node]`` and down with ``failures[node]`` (see
        ``evaluate``)."""
        x = np.asarray(x, dtype=float).ravel()
        up, down = self._evaluation(values, x, failures=failures).system()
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
        evaluation = self._evaluation(values, x, failures=failures)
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

    def availability(self, values: dict, chances: list) -> np.ndarray:
        """The system's availability at each row, with each node outside
        the groups up with the probability ``values[node]`` and each
        group's members in each combination with the probabilities
        ``chances[number]`` (one row each)."""
        rows = len(chances[0]) if chances else 1
        evaluation = self._evaluation(values, np.zeros(rows), chances)
        return 1.0 - evaluation.system()[1]

    def given(self, values: dict, x: np.ndarray, number: int) -> np.ndarray:
        """The system's unavailability at the times ``x`` (rows) with the
        group ``number``'s members in each of their combinations (columns),
        the other groups' as at the times, and each node outside the groups
        up with the probability ``values[node]``."""
        x = np.asarray(x, dtype=float).ravel()
        evaluation = self._evaluation(values, x)
        return evaluation.combinations(number, self.groups[number].down)[1]

    @staticmethod
    def _key(group, struck: Sequence[int]):
        """What a cause that strikes the members at ``struck`` is counted
        under."""
        members = tuple(group.members)
        return members[struck[0]] if len(struck) == 1 else members

    def _causes(self, evaluation, now) -> dict:
        """The rate of the system's failures by each cause (see
        ``caused``), not clipped at 0, from its probabilities of being up
        and down ``now``."""
        out: dict = {}
        for number, group in enumerate(self.groups):
            if group.failing is not None:
                rates = evaluation.failures(number, group.failing)
                out.update(zip(group.members, rates.T))
            for struck, cause in self.causes[number]:
                hit = {group.members[position]: False for position in struck}
                rise = gained(now, evaluation.system(hold=hit))
                key = self._key(group, struck)
                out[key] = out.get(key, 0.0) + cause * rise
        return out

    def caused(
        self, values: dict, x: np.ndarray, failures: Optional[dict] = None
    ) -> dict:
        """The rate of the system's failures by each cause at the times
        ``x`` (see ``evaluate``): a member's own causes under its name, and
        each group's causes that strike more than one member under the
        tuple of its members."""
        x = np.asarray(x, dtype=float).ravel()
        evaluation = self._evaluation(values, x, failures=failures)
        now = evaluation.system()
        return {
            key: np.maximum(v, 0.0)
            for key, v in self._causes(evaluation, now).items()
        }

    def evaluate(
        self, values: dict, x: np.ndarray, failures: Optional[dict] = None
    ):
        """At the times ``x``, with each node outside the groups up with the
        probability ``values[node]`` (an array over ``x``), and down with
        ``failures[node]`` (one less, by default): each such node's
        Birnbaum importance (a dict), the system's availability and
        unavailability, the rate of its failures by the groups' causes,
        and each member's unavailability (a dict). Each group is
        conditioned on within the smallest module holding its members (see
        ``RepairableRBD._ccf_tabled``, #218)."""
        x = np.asarray(x, dtype=float).ravel()
        evaluation = self._evaluation(values, x, failures=failures)
        up, down = evaluation.system()
        importance = self._importance(evaluation, values, up, down)
        rate: Any = np.zeros(len(x))
        for value in self._causes(evaluation, (up, down)).values():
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
