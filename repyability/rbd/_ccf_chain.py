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
of each kind of them are at each level (see ``_ccf_states.Kinds``). The
members whose tests or repairs take time each have levels of their own.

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
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np
import surpyval as surv

from repyability.utils.vectors import ROUNDED, just_after

from ._ccf_states import (
    FOUND,
    MISSED,
    UP,
    GroupStates,
    Kinds,
    Rates,
    States,
    check_size,
    index_of,
    rate_of,
    states_of,
    summed,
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


#: A move of a group's chain: whose it is (a member's position, for its
#: own cause and its repairs, or ``SHARED`` for a cause that strikes more
#: than one), and its sources, targets and rates.
Move = Tuple[int, np.ndarray, np.ndarray, np.ndarray]
SHARED = -1


def _revealed_flow(
    space: Kinds, model, rate: Rates, repair: Rates
) -> np.ndarray:
    """The rates between the states ``space`` of a group whose members'
    failures are revealed, each repaired at rate ``repair`` (independently: as
    many repairs at once as are needed; a sequence of each member's for a
    ``Shocks`` group, see ``causes``)."""
    flow = np.zeros((space.size, space.size))
    for hit, rates in space.strikes(model, rate):
        begin, end, value = space.struck(hit, rates, FOUND)
        np.add.at(flow, (begin, end), value)
    for member, kind in space.first.items():
        down = space.found[:, kind]
        some = np.flatnonzero(down)
        one_up = space.put(kind, np.maximum(down - 1, 0), 0)
        np.add.at(
            flow, (some, one_up[some]), rate_of(repair, member) * down[some]
        )
    return flow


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
    space = Kinds(members, kinds, 2, counts)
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
    their tests (see ``hidden``): its states (``space``), a step of the
    uniformized chain between tests, and where each member's test takes each
    state."""

    def __init__(
        self,
        model,
        members,
        rate: Rates,
        coverage: float,
        counts: Optional[Sequence[int]] = None,
        kinds: Optional[Sequence[Sequence[int]]] = None,
    ):
        self.partial = partial = coverage < 1.0
        self.space = space = Kinds(members, kinds, 3 if partial else 2, counts)
        self.size = size = space.size
        #: Where each member's place is among the states' (that of the first
        #: of a kind, for it all).
        self.place = space.first
        # The uniformized chain: a step of it is the chance of each move in
        # a time 1 / pace.
        flow = np.zeros((size, size))
        for hit, rates in space.strikes(model, rate):
            for level, share in ((FOUND, coverage), (MISSED, 1.0 - coverage)):
                if share > 0.0 and (level == FOUND or partial):
                    begin, end, value = space.struck(hit, rates, level)
                    np.add.at(flow, (begin, end), value * share)
        outflow = flow.sum(axis=1)
        self.pace = pace = float(outflow.max())
        self.step = step = flow / pace if pace > 0.0 else flow
        np.fill_diagonal(step, 1.0 - outflow / pace if pace > 0.0 else 1.0)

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
        return self.space.tested_at(v, test)

    def start(self) -> np.ndarray:
        """Every member up."""
        v = np.zeros(self.size)
        v[0] = 1.0
        return v

    def _put_up(self, member: int) -> np.ndarray:
        """The state each state goes to with ``member``, and those alike, put
        up."""
        return self.space.put(self.place[member], 0, 0)

    def started(self, known: Sequence[float]) -> np.ndarray:
        """The states at 0 from the members' states (#106): each member
        ``i`` known to be up ``known[i]`` before 0 (when it was last
        tested and found working, or put into service). Each cause strikes
        the members up since they were known up, alike, as from 0 on: from
        every member up at the earliest, the members are put up as they
        come to be known up, the causes followed between (what a member's
        level was before it was known up does not change the others': a
        cause strikes each up member whatever the others' levels are)."""
        v = self.start()
        now = -max(list(known) + [0.0])
        for member in sorted(self.place, key=lambda i: -known[i]):
            v = self._uniformized(v, -known[member] - now)
            now = -known[member]
            v = np.bincount(
                self._put_up(member), weights=v, minlength=self.size
            )
        return self._uniformized(v, -now)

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

    def read(self, states: np.ndarray) -> States:
        """The members' joint states at each time (a row of ``states``)."""
        return self.space.read(states)

    def parted(self, states: np.ndarray, sets) -> Tuple[Any, np.ndarray]:
        """The states with the members (by their positions) in each of
        ``sets`` told apart from the others, as what tests and reads them, and
        each row of ``states`` as theirs."""
        kinds: List[List[int]] = []
        for kind in self.space.kinds:
            parts: Dict[tuple, List[int]] = {}
            for i in kind:
                parts.setdefault(tuple(i in s for s in sets), []).append(i)
            kinds += parts.values()
        finer = Kinds(self.space.members, kinds, self.space.levels)
        return finer, self.space.split(states, finer)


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
        self.size = size = count**n
        check_size(size, members)
        self.states = states = states_of(n, count)
        self.place = {i: i for i in range(n)}
        source = np.arange(size)

        def index(target: np.ndarray) -> np.ndarray:
            return index_of(target, count)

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
        self.members = tuple(members)
        #: Every combination of the members up or down, and each state's.
        self.down = states_of(n, 2).astype(bool)
        self.combination = index_of((states != code[UP]).astype(np.int8), 2)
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

    def _put_up(self, member: int) -> np.ndarray:
        return self._placed(member, UP)

    def _placed(self, member: int, level: int) -> np.ndarray:
        """The state each state goes to with ``member`` put at ``level``."""
        target = self.states.copy()
        target[:, member] = self.code[level]
        return index_of(target, self.levels)

    def down_at_start(
        self, v: np.ndarray, member: int, level: int, up: float
    ) -> np.ndarray:
        """``v`` with ``member`` at ``level``, unless it is up, which it is
        with the chance ``up``."""
        down = np.bincount(
            self._placed(member, level), weights=v, minlength=self.size
        )
        return up * v + (1.0 - up) * down

    def read(self, states: np.ndarray) -> States:
        return GroupStates(
            self.members,
            self.down,
            summed(states, self.combination, len(self.down)),
        )

    def parted(self, states: np.ndarray, sets) -> Tuple[Any, np.ndarray]:
        return self, states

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
    kinds: Optional[Sequence[Sequence[int]]] = None,
) -> States:
    """The long-run states, at each of ``times`` (in ``[0, period)``), of a
    group whose members' failures are hidden, found by ``tests`` (each
    member's, in ``(0, period]``, the schedule repeating every
    ``period``), with ``coverage`` the chance that a test finds a cause's
    failures (a full test finds all), and ``counts`` copies of each member,
    tested together, or the ``kinds`` of them that are alike (see
    ``_ccf_states.Kinds``); or, with ``timings`` that take time, its tests and
    repairs taking them (see ``_Timed``)."""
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
        #: The chain's moves, labelled (see ``Move``), where the causes and
        #: the members' repairs are not all there is to them (#199): with the
        #: members down in each combination that it has of them, and that of
        #: each of its states.
        self.moves: Optional[List[Move]] = None
        self.down = np.empty((0, len(self.members)), dtype=bool)
        self.combination = np.empty(0, dtype=np.int64)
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
        kinds: Optional[Sequence[Sequence[int]]] = None,
    ) -> "OverTime":
        """A group whose failures are revealed (see ``revealed``), its
        chain followed by ``uniformized(generator, start, steady,
        vectors)`` (a ``_chain_transient.Uniformized``): from every
        member up, or from ``start`` (its long run, or each member up or
        in a repair by its chance)."""
        space = Kinds(members, kinds, 2)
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
        timed = None
        if _timed(timings) or lefts:
            timed = _Timed(model, members, rate, coverage, timings, lefts)
            tests = timed_events(tests, timings, period)
            timed.set_calendar(tests, period)
        else:
            timings = None
        chain = timed or _Hidden(model, members, rate, coverage, counts, kinds)
        out = cls(members, chain.read, 0.0, float(period))
        out._chain = chain
        out._tests = sorted(tests)
        out._calendar = _Calendar(out._tests, timings, out.period)
        out._timings = timings
        v, once = chain.start(), []
        if start is not None and start.stationary:
            v = out._until_it_repeats(v, early=False)
        elif start is not None:
            v = chain.started(start.known)
        if timed is not None:
            out.moves, out.down = timed.moves, timed.down
            out.combination = timed.combination
            for member, left in lefts.items():
                up = start.up[member]  # type: ignore[union-attr]
                v = timed.down_at_start(v, member, left.level, up)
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

    def long_run(self, times) -> States:
        """The members' joint states at each of ``times`` of a period in the
        long run, for a group whose failures are hidden: at a test's time,
        after it."""
        times = np.asarray(times, dtype=float).ravel()
        return self._read(_shares(self._from_marks(times, *self._late)))

    def states(self, x) -> States:
        """The members' joint states at each time ``x``: at a test's time,
        after it."""
        return self._read(self.raw(x))

    def parted(self, x, sets) -> Tuple[Any, np.ndarray]:
        """For a group whose failures are hidden, the chain's states at the
        times ``x``, with the members in ``sets`` told apart (see
        ``_Hidden.parted``)."""
        return self._chain.parted(self.raw(x), sets)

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

    def states(self, x) -> States:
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
    makes then. Components that dependencies tie together fail each at the rate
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

    def at(self, values: dict, x: np.ndarray, tables=None, failures=None):
        """The system at the times ``x`` (see
        ``RepairableRBD._ccf_tabled``): each node outside the groups up
        with the probability ``values[node]`` then, and down with
        ``failures[node]`` (one less, by default), and each group's
        members in their joint states then (``tables``, where given, in place
        of their chains')."""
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
            tables = [group.states(x) for group in self.groups]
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

    def _causes(self, evaluation) -> dict:
        """The rate of the system's failures by each cause (see
        ``caused``), not clipped at 0."""
        out: dict = {}
        for number, group in enumerate(self.groups):
            if group.failing is not None:
                rates = evaluation.failures(number, group.failing)
                out.update(zip(group.members, rates.T))
                continue
            out.update(evaluation.caused(number, *self.causes[number]))
        return out

    def caused(
        self, values: dict, x: np.ndarray, failures: Optional[dict] = None
    ) -> dict:
        """The rate of the system's failures by each cause at the times
        ``x`` (see ``evaluate``): a member's own causes under its name, and
        each group's causes that strike more than one member under the
        tuple of its members."""
        x = np.asarray(x, dtype=float).ravel()
        evaluation = self.at(values, x, failures=failures)
        return {
            key: np.maximum(v, 0.0)
            for key, v in self._causes(evaluation).items()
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
        evaluation = self.at(values, x, failures=failures)
        up, down = evaluation.system()
        importance = self._importance(evaluation, values, up, down)
        rate: Any = np.zeros(len(x))
        for value in self._causes(evaluation).values():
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
