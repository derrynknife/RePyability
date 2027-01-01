"""The joint states of a common-cause group's members in a
``RepairableRBD``: which of them are down together.

A group's causes treat its members alike: the chance, or the rate, of one that
strikes just ``k`` given ones is the same whichever they are
(``cause_rates``). So members that are alike in all else (their own failure
rate, their repairs, their tests, and where they start) need not be told
apart: the group's states are how many of each *kind* of them are at each
level (``Kinds``), 17 for 16 alike members with revealed failures, where
telling each up or down would take 65,536. Members that are alike in nothing
else are a kind each, and the states are then each member's own.

What the system's probabilities need is which members are down. Where a group
is of one kind, the chance of each number of them down says it
(``NumbersDown``), as any so many of them are as likely as any other; else the
chance of each combination does (``GroupStates``). Every step between them is
a sum of positive terms, so that a small probability keeps its precision.
"""

import functools
import math
from itertools import product
from typing import (
    Any,
    Hashable,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np

#: The most states a group's chain may have.
MAX_STATES = 20_000

UP, FOUND, MISSED = 0, 1, 2

#: The members' failure rate (one, which a group's model splits), or each
#: member's own (a sequence, to which a ``Shocks`` group's shocks add).
Rates = Union[float, Sequence[float]]

#: How many values ``GroupStates.struck`` works out at once.
_CHUNK = 1 << 22


def check_size(size: int, members) -> None:
    if size > MAX_STATES:
        raise NotImplementedError(
            f"The common-cause group of {list(members)} has {size} joint "
            f"states, more than the {MAX_STATES} worked out exactly: split "
            "it, or leave it out."
        )


def rate_of(rates: Rates, i: int) -> float:
    """Member ``i``'s rate: the members' one, or its own of a
    sequence."""
    return rates if isinstance(rates, (int, float)) else float(rates[i])


def cause_rates(
    model, members: int, rate: Rates
) -> Tuple[List[float], np.ndarray]:
    """The rates of the causes of a group of so many ``members``: of each
    member's own, and of the shared one of each given set of ``k`` of them (by
    ``k``, 0 for none and for one). ``rate`` is the members' failure rate,
    which the group's model splits between them, or, for a ``Shocks`` group, a
    sequence of each member's own, to which those of the shocks that fail it
    alone are added."""
    if not isinstance(rate, (int, float)):
        shared = np.array(model._rates(members))
        own = [float(value) + shared[1] for value in rate]
    else:
        # (One member alone fails at its rate, whatever its causes are.)
        shares = model._shares(members) if members > 1 else [0.0, 1.0]
        shared = np.array(shares) * rate
        own = [float(shared[1])] * members
    shared[:2] = 0.0
    return own, shared


def states_of(n: int, levels: int) -> np.ndarray:
    """Every state of ``n`` members with ``levels`` levels each, one row
    per state (its index read in base ``levels``, the first member
    last)."""
    return np.array(list(product(range(levels), repeat=n)), dtype=np.int8)[
        :, ::-1
    ]


def index_of(states: np.ndarray, levels: int) -> np.ndarray:
    """Each state's index (see ``states_of``)."""
    return states.astype(np.int64) @ (levels ** np.arange(states.shape[1]))


def summed(values: np.ndarray, to: np.ndarray, size: int) -> np.ndarray:
    """Each row of ``values`` summed over the columns that go ``to`` each of
    ``size`` new ones."""
    out = np.zeros((len(values), size))
    for j in range(size):
        out[:, j] = values[:, to == j].sum(axis=1)
    return out


def _chosen(n: np.ndarray, k: np.ndarray) -> np.ndarray:
    """How many sets of ``k`` of ``n`` there are, for arrays of whole
    numbers."""
    n, k = np.broadcast_arrays(n, k)
    most = int(n.max(initial=0))
    table = np.array(
        [
            [float(math.comb(a, b)) for b in range(most + 1)]
            for a in range(most + 1)
        ]
    )
    return np.where((k >= 0) & (k <= n), table[n, np.clip(k, 0, most)], 0.0)


class GroupStates(NamedTuple):
    """Which of a group's ``members`` are down in each combination
    (``down``, one row per combination, every combination of the members
    up or down), and each combination's probability at each time
    (``probabilities``, one row per time, adding up to 1)."""

    members: Tuple[Hashable, ...]
    down: np.ndarray
    probabilities: np.ndarray

    def told_apart(self) -> "GroupStates":
        return self

    def each(self) -> Tuple[np.ndarray, np.ndarray]:
        """Each member's probabilities of being up and of being down (columns)
        at each time (rows)."""
        down = self.down.astype(float)
        return self.probabilities @ (1.0 - down), self.probabilities @ down

    def struck(self, shared: np.ndarray) -> Tuple[float, "GroupStates"]:
        """How fast the shared causes strike in all, where that of each given
        set of ``k`` members does at the rate ``shared[k]``; and the states
        just after one has, whichever it is."""
        n = len(self.members)
        total = math.fsum(math.comb(n, k) * r for k, r in enumerate(shared))
        out = np.empty_like(self.probabilities)
        step = max(1, _CHUNK // ((n + 1) * 2**n))
        for start in range(0, len(out), step):
            at = slice(start, start + step)
            # Of the members taken so far, the cause has struck k (the first
            # axis), and those down now are the combination's; of the others,
            # those that were down.
            some = np.zeros((n + 1, *self.probabilities[at].shape))
            some[0] = self.probabilities[at]
            for i in range(n):
                sides = some.reshape(n + 1, -1, 2, 2**i)
                struck = sides.sum(axis=2)
                sides[1:, :, 1] += struck[:-1]
            out[at] = np.tensordot(shared, some, axes=1)
        return total, self._replace(probabilities=out / total)


class NumbersDown(NamedTuple):
    """How many of a group's ``members`` are down, which are alike, so that
    any so many of them are as likely as any other: the probability of each
    number (``probabilities``, a column each, from none to all) at each time (a
    row each)."""

    members: Tuple[Hashable, ...]
    probabilities: np.ndarray

    def told_apart(self) -> GroupStates:
        """Each combination of the members up or down."""
        return told_apart(
            self.members, [range(len(self.members))], self.probabilities
        )

    def each(self) -> Tuple[np.ndarray, np.ndarray]:
        """Each member's probabilities of being up and of being down (columns)
        at each time (rows)."""
        m = len(self.members)
        down = self.probabilities @ (np.arange(m + 1) / m)
        up = self.probabilities @ (np.arange(m, -1, -1) / m)
        return tuple(  # type: ignore[return-value]
            np.repeat(x[:, None], m, axis=1) for x in (up, down)
        )

    def struck(self, shared: np.ndarray) -> Tuple[float, "NumbersDown"]:
        """How fast the shared causes strike in all, where that of each given
        set of ``k`` members does at the rate ``shared[k]``; and the numbers
        down just after one has, whichever it is."""
        m = len(self.members)
        total = math.fsum(math.comb(m, k) * r for k, r in enumerate(shared))
        # It fails ``more`` that were up, and the rest of its set were down.
        moves = np.zeros((m + 1, m + 1))
        for k in np.flatnonzero(shared).tolist():
            for down in range(m + 1):
                for more in range(max(k - down, 0), min(k, m - down) + 1):
                    ways = math.comb(m - down, more) * math.comb(
                        down, k - more
                    )
                    moves[down, down + more] += ways * shared[k]
        return total, self._replace(
            probabilities=self.probabilities @ (moves / total)
        )


#: A group's members' joint states at given times.
States = Union[GroupStates, NumbersDown]


@functools.lru_cache(maxsize=64)
def _apart(kinds: Tuple[tuple, ...]) -> Tuple[np.ndarray, ...]:
    """Every combination of the members of ``kinds`` up or down (see
    ``told_apart``), the place among the numbers of each kind down of that
    combination's, and in how many ways these may be down."""
    n = sum(map(len, kinds))
    down = states_of(n, 2).astype(bool)
    at, ways, stride = np.zeros(2**n, dtype=np.int64), np.ones(2**n), 1
    for kind in kinds:
        number = down[:, list(kind)].sum(axis=1)
        at += number * stride
        ways *= _chosen(np.full(2**n, len(kind)), number)
        stride *= len(kind) + 1
    return down, at, ways


def told_apart(members, kinds, probabilities: np.ndarray) -> GroupStates:
    """Each combination of the ``members`` up or down, from the
    ``probabilities`` (columns) of how many of each of ``kinds`` of alike ones
    (each the positions of its members) are down, in the order of the states
    of ``Kinds`` with two levels: any so many of a kind are as likely as any
    other."""
    check_size(2 ** len(members), members)
    down, at, ways = _apart(tuple(map(tuple, kinds)))
    return GroupStates(tuple(members), down, probabilities[:, at] / ways)


class Kinds:
    """The states of a group whose ``members`` are sorted into ``kinds`` of
    alike ones (each the positions of its members; by default each member is a
    kind of its own), each member up or down at one of the levels below
    ``levels`` (``FOUND``, and with three ``MISSED``): a state counts how many
    of each kind are ``found`` and ``missed`` (one row per state, one column
    per kind), the others ``up``. Each kind's counts are a digit of the
    state's index, the first kind's the lowest, its (found, missed) counts in
    the order (0, 0), (1, 0), ... (size, 0), (0, 1), (1, 1), ...: with a kind
    for each member, the states are those of ``states_of(n, levels)``, in its
    order.

    With ``copies``, a ``member`` is a node of so many alike units instead,
    each of them a member of the group, and the kinds are the nodes'."""

    def __init__(
        self,
        members: Sequence[Hashable],
        kinds: Optional[Sequence[Sequence[int]]],
        levels: int,
        copies: Optional[Sequence[int]] = None,
    ):
        self.members, self.levels, self.copies = tuple(members), levels, copies
        if copies is not None:
            ends = np.cumsum([0, *copies]).tolist()
            kinds = [range(a, b) for a, b in zip(ends, ends[1:])]
        elif kinds is None:
            kinds = [(i,) for i in range(len(self.members))]
        self.kinds = [tuple(kind) for kind in kinds]
        self.counts = counts = np.array([len(k) for k in self.kinds])
        #: The kind that the first member of each is in: what happens to all of
        #: a kind's members at one time, as a test does, is read from that
        #: member's.
        self.first = {
            (i if copies is not None else kind[0]): i
            for i, kind in enumerate(self.kinds)
        }
        options = [
            [
                (f, m)
                for m in (range(c + 1) if levels == 3 else (0,))
                for f in range(c + 1 - m)
            ]
            for c in counts.tolist()
        ]
        self.size = size = math.prod(len(o) for o in options)
        check_size(size, members)
        radices = np.array([len(o) for o in options], dtype=np.int64)
        self.strides = np.concatenate([[1], np.cumprod(radices)[:-1]]).astype(
            np.int64
        )
        state = np.arange(size, dtype=np.int64)
        self.found = np.empty((size, len(counts)), dtype=np.int64)
        self.missed = np.empty((size, len(counts)), dtype=np.int64)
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

    # -- where its states go -------------------------------------------------

    def strikes(
        self, model, rate: Rates
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """The ways in which a cause strikes: how many members of each kind
        fail, and how fast that happens in each state (see ``cause_rates``). A
        member's own cause fails it alone. Just ``h`` given members that are up
        fail together by the cause of every set that holds them and no other
        that is up, of whichever of those down."""
        m = int(self.counts.sum())
        own, shared = cause_rates(
            model,
            m,
            (
                rate
                if isinstance(rate, (int, float))
                else [rate[i] for i in self.first]
            ),
        )
        for i in range(len(self.kinds)):
            alone = np.zeros(len(self.kinds), dtype=np.int64)
            alone[i] = 1
            yield alone, own[i] * self.up[:, i]
        sizes = np.flatnonzero(shared)
        if not sizes.size:
            return
        down = m - self.up.sum(axis=1)
        together = np.zeros((m + 1, m + 1))
        for h, d in product(range(1, m + 1), range(m)):
            together[h, d] = math.fsum(
                shared[k] * math.comb(d, k - h)
                for k in sizes.tolist()
                if h <= k <= h + d
            )
        choices = [
            _chosen(self.up[:, [i]], np.arange(c + 1))
            for i, c in enumerate(self.counts.tolist())
        ]
        for hit in product(*(range(c + 1) for c in self.counts.tolist())):
            if any(hit):
                ways = together[sum(hit), down]
                for of_kind, h in zip(choices, hit):
                    ways = ways * of_kind[:, h]
                yield np.array(hit), ways

    def struck(self, hit: np.ndarray, rate, level: int):
        """The moves that ``strikes`` gives to ``level``: their sources,
        targets and rates."""
        some = np.flatnonzero(rate)
        found, missed = self.found[some], self.missed[some]
        if level == FOUND:
            found = found + hit
        else:
            missed = missed + hit
        return some, self.index(found, missed), rate[some]

    def put(self, kind: int, found: Any, missed: Any) -> np.ndarray:
        """The state that each state goes to with so many members of ``kind``
        ``found`` and ``missed``, the others up."""
        to = self.found.copy(), self.missed.copy()
        to[0][:, kind], to[1][:, kind] = found, missed
        return self.index(*to)

    @functools.cached_property
    def _tests(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Where a test of each kind's members, and a full one, takes each
        state."""
        return [
            (self.put(i, 0, self.missed[:, i]), self.put(i, 0, 0))
            for i in range(len(self.kinds))
        ]

    def tested_at(self, v: np.ndarray, test) -> np.ndarray:
        """``v``, the states' chances, after a member's ``test``
        (``_ccf_chain.ProofTest``), which finds the failures that are to be
        ``found``, and the others too if it is a full one. That of a kind's
        first member is that of them all."""
        if test.member not in self.first:
            return v
        to = self._tests[self.first[test.member]][bool(test.full)]
        return np.bincount(to, weights=v, minlength=self.size)

    def started(self, up: Sequence[float]) -> np.ndarray:
        """Each state's chance where each member ``i`` is up with the chance
        ``up[i]``, and found down otherwise, independently of the others."""
        out = np.where(self.missed.any(axis=1), 0.0, 1.0)
        for member, kind in self.first.items():
            down = self.found[:, kind]
            size = self.counts[kind]
            out *= _chosen(np.full(len(down), size), down)
            out *= (1.0 - up[member]) ** down * up[member] ** (size - down)
        return out

    # -- what they say -------------------------------------------------------

    def split(self, values: np.ndarray, finer: "Kinds") -> np.ndarray:
        """The probabilities ``values`` (rows) of the states, as those of
        ``finer`` kinds, each of some members of one of these: any so many of a
        kind at a level are as likely as any other."""
        of = {i: k for k, kind in enumerate(self.kinds) for i in kind}
        owner = [of[kind[0]] for kind in finer.kinds]
        found, missed = np.zeros((2, finer.size, len(self.kinds)), np.int64)
        share = np.ones(finer.size)
        for j, k in enumerate(owner):
            found[:, k] += finer.found[:, j]
            missed[:, k] += finer.missed[:, j]
            share *= _ways(
                finer.counts[j], finer.found[:, j], finer.missed[:, j]
            )
        for k, count in enumerate(self.counts):
            share /= _ways(count, found[:, k], missed[:, k])
        return values[:, self.index(found, missed)] * share

    @functools.cached_property
    def _down(self) -> Tuple[np.ndarray, int]:
        """How many of each kind are down in each state, as an index (see
        ``told_apart``), and how many of these there are."""
        sizes = self.counts + 1
        strides = np.concatenate([[1], np.cumprod(sizes)[:-1]])
        return (self.found + self.missed) @ strides, int(np.prod(sizes))

    def read(self, values: np.ndarray) -> States:
        """The members' joint states at each time (rows), from the
        probabilities ``values`` of these."""
        if self.copies is not None:
            return self._nodes(values)
        if self.levels > 2:
            values = summed(values, *self._down)
        if len(self.kinds) == 1 < len(self.members):
            return NumbersDown(self.members, values)
        return told_apart(self.members, self.kinds, values)

    def _nodes(self, values: np.ndarray) -> GroupStates:
        """The joint states of nodes of alike units, each down while all of
        its units are."""
        n = len(self.members)
        all_down = index_of((self.up == 0).astype(np.int8), 2)
        return GroupStates(
            self.members,
            states_of(n, 2).astype(bool),
            summed(values, all_down, 2**n),
        )


def _ways(count, found: np.ndarray, missed: np.ndarray) -> np.ndarray:
    """In how many ways so many of ``count`` members are at each level."""
    return _chosen(np.full(len(found), count), found) * _chosen(
        count - found, missed
    )
