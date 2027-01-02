"""Common-cause groups worked out module by module (#219).

Given the outcome of a common-cause group's shocks, its members are
independent, of each other and of every other node (see ``ccf.py``). So a
group need only be conditioned on within the smallest module of the
decomposition (see ``modular.py``) that holds its members, its *owner*:
the sum over the group's outcomes of the owner's probabilities given each
is the owner's probability, and everything above it sees the owner as one
independent node. A group whose members only the core joins is owned by
the system. Groups in separate modules then cost a sum each, where
conditioning on every combination of every group's outcomes doubled the
time per group.

Groups owned by one module are conditioned on together, which multiplies
their outcomes, and a group of ``m`` members may have ``2^m`` of its own. Where
the groups of one module have more than ``COMBINATIONS`` outcomes between
them, their members are *counted* instead (see ``_ccf_counted``): the causes of
a group treat its members alike, so how many of them are struck is all there is
to know. Where that is too large, as in a module too meshed for it, they are
conditioned on after all, up to ``MOST_COMBINATIONS`` (``Plan.require_few``).

``Evaluation`` works out, for given node probabilities, every term's
probabilities once (each owner's summed over its groups' outcomes), and
then the system's, also with nodes held working or failed, or a group's
outcome given: only the terms above them are worked out again, and the
owners among those summed over their outcomes again. ``states`` gives
the system with one node, or a pair, in each combination of their states
(what the importance measures need, the joint importance's pairs among
them, #317), ``given`` the system given those states, ``slopes`` how fast its
probability of failing rises with each node's, and with that of each
group's members (what its failure density is made of), and
``failed_cut_sets`` each node's probability of failing with some minimal
cut set containing it, the numerator of its Fussell-Vesely importance.
Every value is a sum of products, so a small probability keeps its precision.
"""

import copy
import functools
import math
from itertools import product
from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    List,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from repyability.rbd._ccf_counted import (
    HELD,
    Cause,
    Counted,
    Leaf,
    Member,
    Numbers,
    OneCause,
    Seen,
    Tally,
    of_one_cause,
)
from repyability.rbd._ccf_states import NumbersDown
from repyability.rbd._measures import gained
from repyability.rbd.ccf import _alike, _rows
from repyability.rbd.modular import (
    KOON,
    NODE,
    PARALLEL,
    SERIES,
    Decomposition,
    _koon_cut_shares,
    _products_of_others,
)

#: The owner of a group whose members only the core joins: the system.
SYSTEM = -1

#: The most combinations of their outcomes that the groups of one module may
#: have between them before their members are counted (see ``Plan``).
COMBINATIONS = 64

#: The most combinations of groups' outcomes that a value is summed over: past
#: it, groups whose members cannot be counted either are refused. A million
#: take about a second at each time, so that a curve of some hundreds of times
#: takes minutes.
MOST_COMBINATIONS = 1 << 20

#: The most points (each a base point and a combination of the states of
#: the groups conditioned on together there) a ``Tabled`` evaluation works
#: out in one pass of an owner (#218): past it, it refuses.
POINTS = 1 << 25

#: How many such points are worked out at once.
CHUNK = 1 << 17


def _first_member(group, p, q) -> Tuple[np.ndarray, np.ndarray]:
    """A group's members' probabilities of working and of failing (its
    first member's: the members of a group are alike)."""
    first = group.members[0]
    R = np.atleast_1d(np.asarray(p[first], dtype=float))
    Q = (
        1.0 - R
        if q is None
        else np.atleast_1d(np.asarray(q[first], dtype=float))
    )
    return R, Q


def members_states(groups, p, q=None, check=None) -> List[Any]:
    """What ``expected_product`` needs of each common-cause group at the nodes'
    probabilities of working ``p`` and of failing ``q`` (each node's own
    ``ff``, so that a small one keeps its precision; else one less ``p``).
    ``check(index, group, Q)`` sees each group's members' probability of
    failing (the diagrams warn past ``ccf.VALIDITY``)."""
    out = []
    for index, group in enumerate(groups):
        R, Q = _first_member(group, p, q)
        if check is not None:
            check(index, group, Q)
        make = _Table.of if of_one_cause(group) else Tally
        out.append(make(group, Q, R))
    return out


def expected_product(
    nodes, failing: Dict[Hashable, Any], groups: Sequence[Any]
) -> Any:
    """The probability that every node of ``nodes`` has failed, the members of
    ``groups`` (each a ``Tally`` or a ``_Table``) as these have them, and the
    others from ``failing``: the groups are independent, so a product over
    them."""
    nodes = set(nodes)
    value: Any = 1.0
    for group in groups:
        members = nodes.intersection(group.members)
        if members:
            value = value * group.all_failed(members)
            nodes -= members
    for node in nodes:
        value = value * failing[node]
    return value


def struck_gains(speeds, chances, before, after) -> Any:
    """How fast the system's probability of failing rises as the shared causes
    of a group strike: the sum over the sets of members ``V`` and the sets
    ``U`` in them of the chance that the causes have failed ``U``, times how
    fast one strikes that makes it ``V``, times what the probability gains
    from the one to the other (``_measures.gained``).

    Each set of members is a row (see ``ccf._rows``) of ``speeds`` (a cause's
    that fails it), of ``chances``, and of the system's probabilities of
    working and of failing, given that it has failed (``before`` and
    ``after``, the same to begin with), at each point (columns). The members
    are taken in turn, each in neither set, in ``V`` alone (the cause fails
    it) or in both (whether or not the cause does): so ``m`` of them make
    ``3^m`` cases, one part of them after another where they are many, and
    those that cannot happen are left out as they come up."""
    members = len(speeds).bit_length() - 1
    if members and speeds.size * 1.5**members > CHUNK:
        (s0, s1), (c0, c1) = (np.split(x, 2) for x in (speeds, chances))
        (b0, b1), (a0, a1) = (np.split(x, 2, 1) for x in (before, after))
        return (
            struck_gains(s0, c0, b0, a0)
            + struck_gains(s1, c0, b0, a1)
            + struck_gains(s0 + s1, c1, b1, a1)
        )
    speeds, chances = speeds[None], chances[None]
    before, after = before[:, None], after[:, None]
    for _ in range(members):
        s0, s1 = np.split(speeds, 2, axis=1)
        c0, c1 = np.split(chances, 2, axis=1)
        b0, b1 = np.split(before, 2, axis=2)
        a0, a1 = np.split(after, 2, axis=2)
        cases = (s0, c0, b0, a0), (s1, c0, b0, a1), (s0 + s1, c1, b1, a1)
        speeds, chances, before, after = (
            np.concatenate(of, axis=axis)
            for of, axis in zip(zip(*cases), (0, 0, 1, 1))
        )
        some = speeds.any(axis=(1, 2)) & chances.any(axis=(1, 2))
        speeds, chances = speeds[some], chances[some]
        before, after = before[:, some], after[:, some]
    gain = gained(tuple(before[:, :, 0]), tuple(after[:, :, 0]))
    return (speeds[:, 0] * chances[:, 0] * gain).sum(axis=0)


def outcome_count(group) -> int:
    """How many outcomes a group's shocks have: the sets of members that they
    fail between them, and none."""
    shares = group.model._shares(len(group.members))
    some = [k for k in range(2, len(shares)) if shares[k]]
    if group.model.shocks != "exclusive" and some:
        # Any set is of so many, or of more, is some of their union.
        some = list(range(min(some), len(shares)))
    return 1 + sum(math.comb(len(group.members), k) for k in some)


def surely_few(groups) -> bool:
    """Whether the groups have no more than ``MOST_COMBINATIONS`` outcomes
    between them, whatever the structure, as they have so few members."""
    members = sum(len(group.members) for group in groups)
    return 2**members <= MOST_COMBINATIONS


def combined(kind: int, R: list, Q: list, k: int = 0) -> Tuple[Any, Any]:
    """A module's probabilities of working and of failing from its
    members', in the order ``Decomposition._forward`` sums them."""
    if kind == SERIES:
        # Fails at the first failed member: q1 + r1 q2 + r1 r2 q3...
        works, fails = R[0], Q[0]
        for r, q in zip(R[1:], Q[1:]):
            fails = fails + works * q
            works = works * r
        return works, fails
    if kind == PARALLEL:
        # Works at the first working member: r1 + q1 r2 + q1 q2 r3...
        works, fails = R[0], Q[0]
        for r, q in zip(R[1:], Q[1:]):
            works = works + fails * r
            fails = fails * q
        return works, fails
    # below[j]: the probability that exactly j of the members so far work
    # (j < k); above: that at least k do.
    below: list = [1.0] + [0.0] * (k - 1)
    above: Any = 0.0
    for r, q in zip(R, Q):
        above = above + below[k - 1] * r
        for j in range(k - 1, 0, -1):
            below[j] = below[j] * q + below[j - 1] * r
        below[0] = below[0] * q
    return above, sum(below)


class Conditioned:
    """A decomposition's terms with each common-cause group's owner: the
    smallest term holding its members (``SYSTEM`` where only the core joins
    them). ``groups`` are the groups' members. Built once per structure and
    set of groups."""

    def __init__(
        self, decomposition: Decomposition, groups: Sequence[Sequence]
    ):
        self.decomposition = decomposition
        terms = decomposition.terms
        self.terms = terms
        self.position = {
            term[1]: i for i, term in enumerate(terms) if term[0] == NODE
        }
        parent: List[Optional[int]] = [None] * len(terms)
        below: List[frozenset] = []
        for i, term in enumerate(terms):
            if term[0] == NODE:
                below.append(frozenset([term[1]]))
                continue
            for c in term[1]:
                parent[c] = i
            below.append(frozenset().union(*(below[c] for c in term[1])))
        self.parent = parent
        #: The nodes under each term.
        self.below = below
        #: The core's terms (none without a core).
        self.core_terms = (
            []
            if decomposition.root is not None
            else [i for i, up in enumerate(parent) if up is None]
        )
        #: Each owner's groups (by their index).
        self.owned: Dict[int, List[int]] = {}
        for g, members in enumerate(groups):
            positions = [
                self.position[m] for m in members if m in self.position
            ]
            if not positions:
                continue  # in no minimal path set: it never matters
            self.owned.setdefault(self._smallest(positions), []).append(g)
        #: Each group's members.
        self.groups = [tuple(members) for members in groups]
        self.members = [frozenset(members) for members in groups]
        #: The owners whose groups' members are counted, and the groups that
        #: may be.
        self.counted: Dict[int, Counted] = {}
        self.countable = frozenset(range(len(self.groups)))

    def count(self, owner: int, one_cause, cut_sets: bool) -> None:
        """Count the members of ``owner``'s groups (see ``Counted``), and, with
        ``cut_sets``, those of its failed cut sets: refused where that is too
        large."""
        groups = {g: self.groups[g] for g in self.owned[owner]}
        counted = Counted(self, owner, groups, one_cause, cut_sets)
        for i in counted.terms:
            if i != owner:  # its groups are counted with the owner's
                self.owned.pop(i, None)
        self.owned[owner] = counted.groups
        self.counted[owner] = counted
        if owner != SYSTEM:
            # A member in no path set says what has struck the others, so the
            # owner's values rest on its state too.
            members = frozenset().union(
                *(self.members[g] for g in counted.groups)
            )
            for i in self._ancestors(owner):
                self.below[i] |= members

    @functools.cached_property
    def conditioned(self) -> frozenset:
        """The groups that are conditioned on."""
        return frozenset(
            g
            for owner, owned in self.owned.items()
            if owner not in self.counted
            for g in owned
        )

    @functools.cached_property
    def around(self) -> Dict[int, Optional[int]]:
        """The next owner around each (None around the outermost)."""
        return {owner: self._next_out(owner) for owner in self.owned}

    def most(self, count: Callable[[int], int]) -> Tuple[int, List[int]]:
        """The most combinations of the groups' outcomes (group ``g``'s are
        ``count(g)``) that some owner's values are summed over, its own at
        each of those of every owner around it (whose groups' members may lie
        in it, so that it is worked out again for each of theirs), but for
        groups that are counted; and the groups that they are of."""
        worst, groups = 1, []
        for owner in self.owned:
            at: Optional[int] = owner
            within: List[int] = []
            while at is not None:
                if at not in self.counted:
                    within.extend(self.owned[at])
                at = self.around[at]
            combinations = math.prod(count(g) for g in within)
            if combinations > worst:
                worst, groups = combinations, sorted(within)
        return worst, groups

    def _next_out(self, owner: int) -> Optional[int]:
        if owner == SYSTEM:
            return None
        for i in self._ancestors(owner)[1:]:
            if i in self.owned:
                return i
        return SYSTEM if SYSTEM in self.owned else None

    def _ancestors(self, i: int) -> List[int]:
        chain = [i]
        while self.parent[chain[-1]] is not None:
            chain.append(self.parent[chain[-1]])  # type: ignore[arg-type]
        return chain

    def _smallest(self, positions: Sequence[int]) -> int:
        """The smallest term holding every one of ``positions``, or
        ``SYSTEM`` if none does."""
        common = self._ancestors(positions[0])
        for i in positions[1:]:
            others = set(self._ancestors(i))
            common = [a for a in common if a in others]
            if not common:
                return SYSTEM
        return common[0]


class Plan:
    """How a structure's common-cause groups are worked out: each conditioned
    on within its owner (see ``Conditioned``), but where an owner's groups have
    more than ``COMBINATIONS`` outcomes between them, by counting their
    members, if that is not too large (with ``cut_sets``, nor is it for the
    failed cut sets).

    With ``alike``, the groups are given by their members' joint states (see
    ``Tabled``), so that each combination of these up or down is an outcome,
    and only the groups that it marks may be counted: those whose members are
    alike, so that any so many of them are as likely to be down as any
    other."""

    def __init__(
        self,
        decomposition: Decomposition,
        groups: Sequence[Any],
        cut_sets: bool = False,
        alike: Optional[Sequence[bool]] = None,
    ):
        self.groups = list(groups)
        c = self.conditioned = Conditioned(
            decomposition, [tuple(group.members) for group in groups]
        )
        if alike is None:
            self.counts = [outcome_count(group) for group in groups]
            one_cause = frozenset(
                g for g, group in enumerate(groups) if of_one_cause(group)
            )
        else:
            self.counts = [2 ** len(group.members) for group in groups]
            one_cause = frozenset()
            c.countable = frozenset(g for g, one in enumerate(alike) if one)
        # The outermost first: what it counts may hold the others'.
        for owner in sorted(c.owned, key=lambda i: (i != SYSTEM, -i)):
            owned = c.owned.get(owner, ())
            if owned and self._together(owned) > COMBINATIONS:
                try:
                    c.count(owner, one_cause, cut_sets)
                except NotImplementedError:
                    pass

    def _together(self, groups: Sequence[int]) -> int:
        """How many combinations of their outcomes ``groups`` have."""
        return math.prod(self.counts[g] for g in groups)

    def require_few(self) -> None:
        """Refuse the structure if its values are summed over more than
        ``MOST_COMBINATIONS`` combinations of the outcomes of the groups
        conditioned on in it."""
        worst, owned = self.conditioned.most(self.counts.__getitem__)
        if worst > MOST_COMBINATIONS:
            raise NotImplementedError(
                "The common-cause groups "
                f"{[list(self.groups[g].members) for g in owned]} meet in "
                "one part of the structure, which is too meshed to count "
                "their failed members in, and whose values are else summed "
                f"over {worst:,} combinations of what the groups' causes "
                f"fail: more than the {MOST_COMBINATIONS:,} that are worked "
                "out. Use a BetaFactor, whose one shared cause fails its "
                "whole group, for some of them, or raise the limit of the "
                "values that counting them may keep for each time "
                "(repyability.rbd._ccf_counted.MOST_VALUES)."
            )

    @staticmethod
    def key(groups) -> tuple:
        """What a plan depends on of the groups: their members, and the
        numbers of them that their causes fail."""
        return tuple(
            (
                tuple(group.members),
                group.model.shocks,
                tuple(map(bool, group.model._shares(len(group.members)))),
            )
            for group in groups
        )


class _Table:
    """The mutually exclusive outcomes of a group, as ``Evaluation`` takes
    them: the members down for certain in each (``down``, a row each), and its
    probability at each point (``probabilities``, a column each). The other
    members work for certain, or, with ``alone``, at the probabilities of
    working and of failing it gives for each point, independently of each
    other."""

    def __init__(self, members, down, probabilities, alone=None):
        self.members = tuple(members)
        self.fails = np.asarray(down, dtype=float)
        self.works = 1.0 - self.fails
        self.probabilities = np.ascontiguousarray(probabilities)
        self.alone = alone

    @classmethod
    def of(cls, group, Q, R) -> "_Table":
        """A group's outcomes at its members' probabilities of failing ``Q``
        and of working ``R``: each set of them that its shocks fail together,
        and, last, none, every member failing on its own."""
        fails, works, shocks = group.model._split(group.members, Q, R)
        none = group.model._no_shock(group.members, Q, R)
        return cls(
            group.members,
            [[m in of for m in group.members] for of, _ in shocks]
            + [[False] * len(group.members)],
            np.stack(
                [
                    np.broadcast_to(x, Q.shape)
                    for x in [*(chance for _, chance in shocks), none]
                ],
                axis=-1,
            ),
            tuple(np.broadcast_to(x, Q.shape) for x in (works, fails)),
        )

    def member(self, k: int, rows, points: tuple) -> Tuple[Any, Any]:
        """The ``k``-th member's probabilities of working and of failing in
        the outcomes ``rows``, along a last axis, after the axes ``points``
        (the points themselves, and those its state does not vary over)."""
        along = (1,) * len(points) + (-1,)
        up, down = (
            x[rows, k].reshape(along) for x in (self.works, self.fails)
        )
        if self.alone is None:
            return up, down
        works, fails = (x.reshape(points + (1,)) for x in self.alone)
        return up * works, down + up * fails

    def failing(self, k: int) -> np.ndarray:
        """The ``k``-th member's probability of failing at each point."""
        return self.probabilities @ self.fails[:, k]

    def all_failed(self, nodes) -> Any:
        """The chance that the members ``nodes`` have all failed."""
        total: Any = 0.0
        points = (len(self.probabilities),)
        for start in range(0, len(self.fails), CHUNK):
            rows = np.arange(start, min(start + CHUNK, len(self.fails)))
            chance = self.probabilities[:, rows]
            for k, member in enumerate(self.members):
                if member in nodes:
                    chance = chance * self.member(k, rows, points)[1]
            total = total + chance.sum(axis=1)
        return total


class Evaluation:
    """The system's probabilities at given node probabilities, with the
    common-cause groups as ``plan`` works them out (see ``Plan``)."""

    def __init__(self, plan: Plan, groups, p, q, shape, check=None):
        """``p`` and ``q``: the nodes' probabilities of working and of
        failing (1-d arrays of length ``shape``); ``check(index, group,
        Q)`` sees each group's members' probability of failing."""
        self.shape = shape
        #: Each group's outcomes, where its values are summed over them, or
        #: those of its members' states are (None where they are counted).
        self.tables: List[Any] = []
        #: The groups whose members are counted, and those in no owner.
        self.tallies: Dict[int, Numbers] = {}
        #: The groups of one cause whose owners count their others' members.
        self.causes: Dict[int, OneCause] = {}
        #: Each node's group, by its index.
        self.group_of: Dict[Hashable, int] = {
            member: g
            for g, group in enumerate(groups)
            for member in group.members
        }
        plan.require_few()
        self.plan, self.c = plan, plan.conditioned
        self.groups = list(groups)
        self.p, self.q = dict(p), dict(q)
        #: Each group's members' probabilities of working and of failing.
        self.members = [
            tuple(np.broadcast_to(x, (shape,)) for x in _first_member(g, p, q))
            for g in groups
        ]
        for g, group in enumerate(groups):
            R, Q = self.members[g]
            if check is not None:
                check(g, group, Q)
            alone = of_one_cause(group)
            if alone or g in self.c.conditioned:
                self.tables.append(_Table.of(group, Q, R))
            else:
                self.tables.append(None)
                self.tallies[g] = Tally(group, Q, R)
            if alone and g not in self.c.conditioned:
                self.causes[g] = OneCause(group, Q, R)
        self.R: list = []
        self.Q: list = []
        self._settle()

    def _settle(self, changed: Optional[frozenset] = None) -> None:
        """Every term's probabilities with nothing held: again, where the
        states of the nodes ``changed`` have, those of the terms over them."""
        c = self.c
        terms = c.terms
        # Every term's probabilities with nothing held, each owner's summed
        # over its groups' outcomes. A term between a member and its owner
        # takes the member as if alone, which is never used: its owner is
        # always worked out over the outcomes, which hold every member.
        R_: list = [None] * len(terms) if changed is None else list(self.R)
        Q_: list = [None] * len(terms) if changed is None else list(self.Q)
        self.R, self.Q = R_, Q_
        for i, term in enumerate(terms):
            if changed is not None and not c.below[i] & changed:
                continue
            if i in c.owned:
                R_[i], Q_[i] = self._mix(i, {}, {})
            elif term[0] == NODE:
                R_[i], Q_[i] = self.p[term[1]], self.q[term[1]]
            else:
                R_[i], Q_[i] = self._combine(i, R_, Q_)
        self._fv: Optional[list] = None
        self._under: Dict[int, dict] = {}

    @property
    def joint(self) -> List[Any]:
        """What ``expected_product`` needs of each group."""
        return [
            self.tallies[g] if table is None else table
            for g, table in enumerate(self.tables)
        ]

    # -- frames --------------------------------------------------------------

    def _shape(self, frame):
        """The shape of a frame's values: the evaluation's own points
        (``frame`` None), or with an axis for each set of combinations
        laid out after them (see ``Tabled``)."""
        return self.shape if frame is None else frame

    @staticmethod
    def _lift(value, frame):
        """A value from the evaluation's points (or a frame around
        ``frame``) in ``frame``: with an axis of length 1 for each set of
        combinations it does not vary over."""
        if frame is None:
            return value
        value = np.asarray(value)
        if value.ndim == 0:
            return value
        return value.reshape(value.shape + (1,) * (len(frame) - value.ndim))

    # -- the terms' probabilities ------------------------------------------

    def _combine(self, i: int, R, Q) -> Tuple[Any, Any]:
        term = self.c.terms[i]
        children = term[1]
        return combined(
            term[0],
            [R[c] for c in children],
            [Q[c] for c in children],
            term[2] if term[0] == KOON else 0,
        )

    def _combinations(
        self, groups, fixed: dict, frame=None, split=(), room: int = 1
    ):
        """The combinations of the outcomes of the groups ``groups``
        (conditioned on) as a new last axis of ``frame``, ``CHUNK`` values at
        a time, or fewer by ``room`` where each is to be laid out so many
        times again: for each chunk, the combinations' probabilities at each
        point, ``fixed`` with the groups' members' probabilities in each, and
        the chunk's frame. With no group, ``fixed`` and the frame itself,
        under no weight. With ``split``, nodes of those groups, each
        combination is split by their states too: each node up or down for
        certain, the chance of that in the probability (where the outcomes
        alone do not make it certain)."""
        if not groups:
            yield None, fixed, frame
            return
        outer = (self.shape,) if frame is None else tuple(frame)
        tables = [self.tables[g] for g in groups]
        counts = [len(table.works) for table in tables]
        total = math.prod(counts)
        step = max(1, CHUNK // (math.prod(outer) * room))
        # A point's probability varies only along the first axis (the
        # points themselves) and the new one.
        spread = (self.shape,) + (1,) * (len(outer) - 1)
        split = [
            node
            for node in split
            if self.tables[self.group_of[node]].alone is not None
        ]
        for start in range(0, total, step):
            columns = np.arange(start, min(start + step, total))
            inner = outer + (len(columns),)
            # Each group's combination at each column (the last group's
            # changing fastest), then their probabilities in group order.
            digits = np.unravel_index(columns, counts)
            weights: Any = 1.0
            given = {
                member: (self._lift(w, inner), self._lift(f, inner))
                for member, (w, f) in fixed.items()
            }
            for table, digit in zip(tables, digits):
                weights = weights * table.probabilities[:, digit].reshape(
                    spread + (-1,)
                )
                for k, member in enumerate(table.members):
                    given[member] = table.member(k, digit, spread)
            one = np.ones((1,) * len(inner))
            for states in product((True, False), repeat=len(split)):
                share, held = weights, dict(given)
                for node, up in zip(split, states):
                    share = share * given[node][0 if up else 1]
                    held[node] = (one, 0.0 * one) if up else (0.0 * one, one)
                yield share, held, inner

    def _total(self, weight, value):
        """The value summed back over the chunk's combinations (the last
        axis), weighted; the value itself under no weight."""
        if weight is None:
            return value
        return (weight * value).sum(axis=-1)

    def _owned(self, owner: int, fixed: dict, frame=None):
        """The combinations (see ``_combinations``) of the groups ``owner``
        owns, but those whose outcome ``fixed`` gives, holding their
        members."""
        groups = [
            g
            for g in self.c.owned[owner]
            if not self.c.members[g] <= fixed.keys()
        ]
        return self._combinations(groups, fixed, frame)

    def _order(self, top: int, keys) -> List[int]:
        """The terms under ``top`` (with it) whose probabilities change with
        the nodes ``keys``, children before parents; an owner under ``top``
        is one of them as a whole (see ``_mix``)."""
        order: List[int] = []
        stack: List[Tuple[int, bool]] = [(top, False)]
        while stack:
            i, ready = stack.pop()
            if ready:
                order.append(i)
                continue
            stack.append((i, True))
            term = self.c.terms[i]
            if term[0] == NODE or (i != top and i in self.c.owned):
                continue
            for c in term[1]:
                if self.c.below[c] & keys:
                    stack.append((c, False))
        return order

    def _pass(
        self, top: int, fixed: dict, hold: dict, frame=None
    ) -> Dict[int, Tuple[Any, Any]]:
        """The probabilities of ``top``, and of every term under it that
        changes, with the nodes ``fixed`` at the given probabilities and
        those in ``hold`` working (True) or failed, at the points of
        ``frame``; ``top`` itself is not summed over its own groups'
        outcomes."""
        keys = fixed.keys() | hold.keys()
        R: Dict[int, Any] = {}
        Q: Dict[int, Any] = {}
        lift = self._lift
        for i in self._order(top, keys):
            term = self.c.terms[i]
            if i != top and i in self.c.owned:
                R[i], Q[i] = self._mix(i, fixed, hold, frame)
            elif term[0] == NODE:
                R[i], Q[i] = self._node(term[1], fixed, hold, frame)
            else:
                children = term[1]
                R[i], Q[i] = combined(
                    term[0],
                    [
                        R[c] if c in R else lift(self.R[c], frame)
                        for c in children
                    ],
                    [
                        Q[c] if c in Q else lift(self.Q[c], frame)
                        for c in children
                    ],
                    term[2] if term[0] == KOON else 0,
                )
        return {i: (R[i], Q[i]) for i in R}

    def _node(self, node, fixed: dict, hold: dict, frame=None):
        if node in fixed:
            works, fails = fixed[node]
        else:
            works = self._lift(self.p[node], frame)
            fails = self._lift(self.q[node], frame)
        if node not in hold:
            return works, fails
        ones = np.ones(self._shape(frame))
        return (ones, ones * 0.0) if hold[node] else (ones * 0.0, ones)

    def _mix(
        self, owner: int, fixed: dict, hold: dict, frame=None
    ) -> Tuple[Any, Any]:
        """``owner``'s probabilities, summed over its groups' outcomes."""
        works: Any
        fails: Any
        if owner in self.c.counted:
            leaves, groups, points = self._laid_out(owner, fixed, hold, frame)
            layers = self.c.counted[owner].layers
            works, fails = layers.back(leaves, groups, points)[:, 0]
            # Given what is seen of the groups' members, whose chance
            # ``states`` has.
            seen: Dict[int, list] = {}
            for node, state in hold.items():
                if isinstance(state, Seen) and self.group_of[node] in groups:
                    seen.setdefault(self.group_of[node], []).append(state.up)
            for g, states in seen.items():
                up = sum(states)
                chance = groups[g].chance(up, len(states) - up)
                works, fails = (
                    np.divide(x, chance, np.zeros(points), where=chance > 0.0)
                    for x in (works, fails)
                )
            size = self._shape(frame)
            return works.reshape(size), fails.reshape(size)
        works, fails = 0.0, 0.0
        for weight, given, inner in self._owned(owner, fixed, frame):
            r, q = self._unmixed(owner, given, hold, inner)
            works = works + self._total(weight, r)
            fails = fails + self._total(weight, q)
        return works, fails

    def _unmixed(
        self, owner: int, fixed: dict, hold: dict, frame=None
    ) -> Tuple[Any, Any]:
        """``owner``'s probabilities with ``fixed`` and ``hold``, not summed
        over its own groups' outcomes: the core's for ``SYSTEM``."""
        if owner != SYSTEM:
            return self._pass(owner, fixed, hold, frame)[owner]
        d = self.c.decomposition
        size = self._shape(frame)
        R, Q = self._terms_at(self.c.core_terms, fixed, hold, frame)
        return (
            d._core_value(R, Q, False, size),
            d._core_value(R, Q, True, size),
        )

    # -- the system --------------------------------------------------------

    def system(self, fixed=None, hold=None, frame=None) -> Tuple[Any, Any]:
        """The probabilities that the system works and that it fails: given
        the outcomes of the groups whose members ``fixed`` holds (each
        member's probabilities of working and of failing in it), and the
        nodes of ``hold`` working (True) or failed (False); at the points
        of ``frame`` (see ``_shape``)."""
        fixed = {} if fixed is None else fixed
        hold = {} if hold is None else hold
        d = self.c.decomposition
        if d.always_works:
            one = np.ones(self._shape(frame))
            return one, one * 0.0
        top = SYSTEM if d.root is None else d.root
        if top != SYSTEM and not hold and not fixed:
            return self._lift(self.R[top], frame), self._lift(
                self.Q[top], frame
            )
        if top in self.c.owned:
            return self._mix(top, fixed, hold, frame)
        return self._unmixed(top, fixed, hold, frame)

    def _terms_at(self, tops: Sequence[int], fixed: dict, hold: dict, frame):
        """Every term's probabilities at the frame's points, those of ``tops``
        and of the terms under them as ``fixed`` and ``hold`` change them."""
        R, Q = ([self._lift(x, frame) for x in of] for of in (self.R, self.Q))
        keys = fixed.keys() | hold.keys()
        for t in tops:
            if self.c.below[t] & keys:
                if t in self.c.owned:
                    R[t], Q[t] = self._mix(t, fixed, hold, frame)
                else:
                    for i, pair in self._pass(t, fixed, hold, frame).items():
                        R[i], Q[i] = pair
        return R, Q

    def _laid_out(self, owner: int, fixed: dict, hold: dict, frame=None):
        """What ``Layers`` needs to work out ``owner``, whose groups are
        counted, as the members of other groups are in ``fixed`` and the
        nodes of ``hold`` are: its leaves, its groups, and how many points,
        the frame's one after another."""
        counted = self.c.counted[owner]
        R, Q = self._terms_at(counted.parts, fixed, hold, frame)
        size = (self.shape,) if frame is None else tuple(frame)
        points = math.prod(size)
        groups: Dict[int, Any] = {
            g: self.causes[g] if g in self.causes else self.tallies[g]
            for g in counted.groups
        }
        if frame is not None:
            at = np.repeat(np.arange(self.shape), points // self.shape)
            groups = {g: group.at(at) for g, group in groups.items()}

        def flat(x):
            return x if np.ndim(x) == 0 else np.broadcast_to(x, size).ravel()

        leaves = []
        for leaf in counted.leaves:
            if isinstance(leaf, Cause):
                # Members given as they are have been struck, or not.
                struck = self.c.members[leaf.group] <= fixed.keys()
                leaves.append(
                    HELD[True] if struck else groups[leaf.group].cause
                )
                continue
            if not isinstance(leaf, Member):
                leaves.append(Leaf(flat(R[leaf]), flat(Q[leaf])))
                continue
            node = leaf.node
            state = hold.get(node)
            if node in fixed:
                works, fails = map(flat, fixed[node])
                one = Leaf(works, fails, works, fails)
            else:
                one = groups[self.group_of[node]].leaf
            if isinstance(state, Seen):
                one = one.seen(state.up)
            elif state is not None:
                one = HELD[state]
            leaves.append(one)
        return leaves, groups, points

    # -- how fast the failures come on -------------------------------------

    def _at(self, points: slice) -> "Evaluation":
        """The evaluation at some of its points."""
        p, q = (
            {
                n: np.broadcast_to(x, (self.shape,))[points]
                for n, x in of.items()
            }
            for of in (self.p, self.q)
        )
        size = points.stop - points.start
        return Evaluation(self.plan, self.groups, p, q, size)

    def slopes(self) -> Tuple[Any, Any, Dict[Hashable, Any]]:
        """The probabilities that the system works and that it fails, and how
        fast the second rises with that of each node outside the groups (its
        Birnbaum importance), and with that of each group's members, which
        are alike and rise together, under their names.

        They come from one pass down from the system to the nodes for each
        combination of outcomes that its probabilities are summed over (see
        ``_slopes``), and are sums of products as those are: no difference
        is taken over a step, so a small one keeps its precision."""
        d = self.c.decomposition
        most, _ = self.c.most(self._count)
        step = max(1, POINTS // (16 * most))
        if self.shape > step:
            parts = [
                self._at(slice(i, min(i + step, self.shape))).slopes()
                for i in range(0, self.shape, step)
            ]
            works, fails = (
                np.concatenate([part[k] for part in parts]) for k in (0, 1)
            )
            return (
                works,
                fails,
                {
                    key: np.concatenate([part[2][key] for part in parts])
                    for key in parts[0][2]
                },
            )
        none = np.zeros(self.shape)
        works, fails = none + 1.0, none
        found: Dict[Any, Any] = {}
        if not d.always_works:
            top = SYSTEM if d.root is None else d.root
            works, fails, found = self._slopes(top, {})
        out: Dict[Hashable, Any] = {
            node: none + found.get(node, 0.0)
            for node in self.p
            if node not in self.group_of
        }
        for g, group in enumerate(self.groups):
            out[tuple(group.members)] = none + found.get(group, 0.0)
        return works, fails, out

    def _slopes(
        self, top: int, fixed: dict, frame=None
    ) -> Tuple[Any, Any, dict]:
        """``top``'s probabilities of working and of failing with the nodes
        ``fixed`` at the given ones, and how fast the second rises with that
        of each node under it, and with that of the members of each group
        that it owns, or a term under it does (under the group)."""
        if top not in self.c.owned:
            return self._slopes_given(top, fixed, frame)
        if top in self.c.counted:
            return self._slopes_counted(top, fixed, frame)
        owned = self.c.owned[top]
        counts = [self._count(g) for g in owned]
        outer = (self.shape,) if frame is None else tuple(frame)
        lift = self._lift
        # The probabilities at each combination of the groups' outcomes.
        up, down = np.empty((2, *outer, math.prod(counts)))
        works: Any = 0.0
        fails: Any = 0.0
        out: Dict[Any, Any] = {}

        def add(key, part) -> None:
            out[key] = out.get(key, 0.0) + part

        done = 0
        for weight, given, inner in self._combinations(
            owned, fixed, frame, room=self._beneath(top)
        ):
            r, q, found = self._slopes_given(top, given, inner)
            here = slice(done, done + inner[-1])
            done = here.stop
            up[..., here], down[..., here] = r, q
            works = works + self._total(weight, r)
            fails = fails + self._total(weight, q)
            for g in owned:
                # A member that no shared cause has failed may on its own.
                alone = lift(
                    self.groups[g].model._own_strikes(*self._given(g)), inner
                )
                for member in self.groups[g].members:
                    speed = alone * given[member][0] * found.pop(member, 0.0)
                    add(self.groups[g], self._total(weight, speed))
            for key, slope in found.items():
                add(key, self._total(weight, slope))
        # Or a shared cause turns one outcome into another.
        along = (self.shape,) + (1,) * (len(outer) - 1) + (-1,)
        for j, g in enumerate(owned):
            r, q = (
                np.moveaxis(
                    of.reshape(*outer, math.prod(counts[:j]), counts[j], -1),
                    -2,
                    0,
                ).reshape(counts[j], *outer, -1)
                for of in (up, down)
            )
            others = np.ones((self.shape, 1))
            for other in owned[:j] + owned[j + 1 :]:
                chances = self.tables[other].probabilities
                others = others[:, :, None] * chances[:, None, :]
                others = others.reshape(self.shape, -1)
            rows, chances, speeds = self._turns(g)
            sets = np.zeros((2, len(chances), *r.shape[1:]))
            sets[:, rows] = r, q
            chances, speeds = (
                np.broadcast_to(
                    x.reshape(len(x), *along[:-1], 1), sets.shape[1:]
                ).reshape(len(x), -1)
                for x in (chances, speeds)
            )
            sets = sets.reshape(*sets.shape[:2], -1)
            gain = struck_gains(speeds, chances, sets, sets)
            part = others.reshape(along) * gain.reshape(*outer, -1)
            add(self.groups[g], part.sum(axis=-1))
        return works, fails, out

    def _slopes_counted(
        self, top: int, fixed: dict, frame=None
    ) -> Tuple[Any, Any, dict]:
        """``_slopes`` of a term whose groups are counted."""
        counted, size = self.c.counted[top], self._shape(frame)
        leaves, groups, points = self._laid_out(top, fixed, {}, frame)
        pair, rises, given = counted.layers.slopes(leaves, groups, points)
        slopes: Dict[int, Any] = {}
        own: Dict[int, Any] = dict.fromkeys(groups, 0.0)
        for leaf, rise in zip(counted.leaves, rises):
            if isinstance(leaf, Member):
                g = self.group_of[leaf.node]
                own[g] = own[g] + rise
            elif isinstance(leaf, Cause):
                given[leaf.group] = rise
            else:
                slopes[leaf] = rise.reshape(size)
        R, Q = self._terms_at(counted.parts, fixed, {}, frame)
        out = self._slopes_within(top, slopes, R, Q, fixed, frame)
        for g, group in groups.items():
            out[self.groups[g]] = group.slope(given[g], own[g]).reshape(size)
        works, fails = (x.reshape(size) for x in pair)
        return works, fails, out

    def _count(self, g: int) -> int:
        """How many outcomes of group ``g`` are summed over."""
        return len(self.tables[g].works) if g in self.c.conditioned else 1

    def _beneath(self, top: int) -> int:
        """How many combinations of outcomes may be laid out again for each
        of ``top``'s own: those of the owners in it, one in another."""
        most = 1
        for owner in self.c.owned:
            count, at = 1, owner  # type: int, Optional[int]
            while at is not None and at != top:
                count *= math.prod(map(self._count, self.c.owned[at]))
                at = self.c.around[at]
            if at == top:
                most = max(most, count)
        return most

    def _slopes_given(
        self, top: int, fixed: dict, frame=None
    ) -> Tuple[Any, Any, dict]:
        """``_slopes``, not summed over the outcomes of ``top``'s own
        groups."""
        d = self.c.decomposition
        size = self._shape(frame)
        if top == SYSTEM:
            R, Q = self._terms_at(self.c.core_terms, fixed, {}, frame)
            for t in self.c.core_terms:  # whose shares are added in place
                R[t], Q[t] = (np.broadcast_to(x[t], size) for x in (R, Q))
            works, fails, slopes = d.from_the_top(R, Q, size)
        else:
            R, Q = (
                [self._lift(x, frame) for x in of] for of in (self.R, self.Q)
            )
            for i, pair in self._pass(top, fixed, {}, frame).items():
                R[i], Q[i] = pair
            works, fails, slopes = R[top], Q[top], {top: 1.0}
        return (
            works,
            fails,
            self._slopes_within(top, slopes, R, Q, fixed, frame),
        )

    def _slopes_within(
        self, top: int, slopes: dict, R, Q, fixed: dict, frame
    ) -> dict:
        """How fast ``top``'s probability of failing rises with that of each
        node (and group) under its terms ``slopes``, from how fast it does with
        theirs."""
        out, owners = self.c.decomposition.slopes_under(
            slopes, R, Q, self.c.owned.keys() - {top}
        )
        for i, slope in owners.items():
            if self.c.below[i] & fixed.keys():
                _, _, under = self._slopes(i, fixed, frame)
            else:
                if i not in self._under:
                    _, _, self._under[i] = self._slopes(i, {})
                under = {
                    key: self._lift(part, frame)
                    for key, part in self._under[i].items()
                }
            out.update((key, slope * part) for key, part in under.items())
        return out

    def _given(self, g: int) -> tuple:
        """The members of group ``g``, and their probabilities of failing
        and of working."""
        R, Q = self.members[g]
        return self.groups[g].members, Q, R

    def _turns(self, g: int) -> Tuple[List[int], Any, Any]:
        """How the outcomes of group ``g`` turn into each other as its
        members' probability of failing rises: the set of members that the
        shared causes have failed in each outcome, and for each set the
        chance that they have failed it and how fast a cause that fails it
        strikes (each set by its row, see ``ccf._rows``)."""
        group, table = self.groups[g], self.tables[g]
        members = table.members
        _, causes = group.model._causes(members)
        sets = [struck for struck, _ in causes]
        alike = _alike(members, sets)
        chances, speeds = np.zeros((2, 2 ** len(alike), self.shape))
        at = _rows(alike, sets)
        rows = _rows(
            alike,
            (
                [members[k] for k in np.flatnonzero(fails)]
                for fails in table.fails
            ),
        )
        if group.model.shocks == "exclusive":
            # Only where none has struck, whose chance each share is of.
            chances[0] = 1.0
            speeds[at] = np.array([share for _, share in causes])[:, None]
        else:
            chances[rows] = table.probabilities.T
            speeds[at] = self.groups[g].model._shared_strikes(*self._given(g))
        return rows, chances, speeds

    # -- the importance measures -------------------------------------------

    def _kinds(self, nodes) -> Tuple[list, list, Dict[int, list], list]:
        """``nodes`` sorted by how their states are given: the members of
        groups conditioned on, those groups, the members of each group that is
        counted (or in no owner), and the nodes outside the groups (held)."""
        conditioned, counted, free = [], {}, []  # type: list, dict, list
        for node in nodes:
            g = self.group_of.get(node)
            if g is None:
                free.append(node)
            elif g in self.tallies:
                counted.setdefault(g, []).append(node)
            else:
                conditioned.append(node)
        groups = sorted({self.group_of[node] for node in conditioned})
        return conditioned, groups, counted, free

    def states(self, nodes) -> Dict[tuple, Tuple[Any, Any, Any]]:
        """What the importance measures need of ``nodes`` (one, or a pair
        for the joint importance): for each combination of their states
        (True for working, in their order), the probability that the
        group members among them are in those states, and that the system
        works and that it fails with them so, jointly for the members and
        given the nodes outside the groups, which are held (the chance is
        1 with no member). A member's state says something of its group's
        shocks, so its joint probabilities are sums over its group's
        outcomes, each weighed by the chance of the state in it, the other
        groups conditioned on within their modules (#219); or, where its
        group is counted, the chance that the group's ``Tally`` gives, times
        the system's given that the member is ``Seen`` so. Every term is a
        product of probabilities, so a small one keeps its precision."""
        nodes = tuple(nodes)
        conditioned, groups, counted, free = self._kinds(nodes)
        rest = [node for node in nodes if node not in conditioned]
        out: Dict[tuple, Tuple[Any, Any, Any]] = {
            combo: (0.0, 0.0, 0.0)
            for combo in product((True, False), repeat=len(nodes))
        }
        for weight, given, frame in self._combinations(
            groups, {}, None, conditioned
        ):
            done: Dict[tuple, Tuple[Any, Any]] = {}
            for combo in out:
                state = dict(zip(nodes, combo))
                key = tuple(state[node] for node in rest)
                if key not in done:
                    hold: Dict[Hashable, Any] = {
                        node: (
                            state[node] if node in free else Seen(state[node])
                        )
                        for node in rest
                    }
                    done[key] = self.system(given, hold, frame)
                r, q = done[key]
                share: Any = 1.0
                for node in conditioned:
                    share = share * given[node][0 if state[node] else 1]
                for g, some in counted.items():
                    up = sum(state[node] for node in some)
                    chance = self.tallies[g].chance(up, len(some) - up)
                    share = share * self._lift(chance, frame)
                chance, up, down = out[combo]
                out[combo] = (
                    chance + self._total(weight, share),
                    up + self._total(weight, share * r),
                    down + self._total(weight, share * q),
                )
        return out

    def held(self, nodes) -> Dict[tuple, Tuple[Any, Any]]:
        """The system's probabilities of working and of failing with
        ``nodes`` held in each combination of their states (as ``states``
        lays them out), the rest as they are (their groups' other members
        included): what the system given the nodes' states comes to where
        those states have no chance (see ``given``), as for nodes outside
        the groups."""
        nodes = tuple(nodes)
        groups = self._kinds(nodes)[1]
        out: Dict[tuple, Tuple[Any, Any]] = {}
        for combo in product((True, False), repeat=len(nodes)):
            hold = dict(zip(nodes, combo))
            up: Any = 0.0
            down: Any = 0.0
            for weight, given, frame in self._combinations(groups, {}, None):
                r, q = self.system(given, hold, frame)
                up = up + self._total(weight, r)
                down = down + self._total(weight, q)
            out[combo] = (up, down)
        return out

    def given(self, nodes) -> Dict[tuple, Tuple[Any, Any, Any]]:
        """The system given ``nodes`` in each combination of their states
        (as ``states`` lays them out): the combination's probability (1
        for nodes outside the groups, held), and the system's
        probabilities of working and of failing given it, the joint
        probabilities over the combination's. Where a combination has no
        chance at some point (a member off line for its test, say), the
        system with the nodes held so there (see ``held``), as for nodes
        outside the groups."""
        nodes = tuple(nodes)
        states = self.states(nodes)
        held = None
        out: Dict[tuple, Tuple[Any, Any, Any]] = {}
        with np.errstate(divide="ignore", invalid="ignore"):
            for combo, (chance, up, down) in states.items():
                if np.any(np.asarray(chance) <= 0.0):
                    if held is None:
                        held = self.held(nodes)
                    some = np.asarray(chance) > 0.0
                    up = np.where(some, up / chance, held[combo][0])
                    down = np.where(some, down / chance, held[combo][1])
                else:
                    up, down = up / chance, down / chance
                out[combo] = (chance, up, down)
        return out

    # -- Fussell-Vesely ----------------------------------------------------

    def failed_cut_sets(self) -> Dict[Hashable, Any]:
        """For each node, the probability that it has failed with some
        minimal cut set containing it (every node of the set failed), as
        ``Decomposition.failed_cut_sets`` gives it, the groups conditioned
        on, or counted, within their owners.
        Within a term, the probability for a node of a member is the
        member's times the probability that the term's other members have
        failed as the term needs (see ``Decomposition.failed_cut_sets``),
        the members being independent given the outcomes of the groups the
        term or one above it owns."""
        d = self.c.decomposition
        if d.always_works:
            return {}
        fv = self._fv_terms()
        if d.root is not None:
            return dict(fv[d.root])
        if SYSTEM not in self.c.owned:
            return self._core_shares(self.R, self.Q, fv)
        return self._fv_mix(SYSTEM, {})

    def _fv_unmixed(self, owner: int, fixed: dict, frame=None) -> dict:
        """``owner``'s probabilities for its nodes (see ``failed_cut_sets``)
        with ``fixed``, not summed over its own groups' outcomes."""
        if owner != SYSTEM:
            return self._fv_pass(owner, fixed, False, frame)[2]
        R, Q, shares = self._fv_at(self.c.core_terms, fixed, frame)
        return self._core_shares(R, Q, shares, frame)

    def _fv_at(self, tops: Sequence[int], fixed: dict, frame=None):
        """The probabilities of working and of failing of the terms ``tops``,
        and for their nodes (see ``failed_cut_sets``), as ``fixed`` changes
        them: lists over every term, as ``self.R`` is."""
        R, Q = list(self.R), list(self.Q)
        shares = list(self._fv_terms())
        for t in tops:
            if self.c.below[t] & fixed.keys():
                R[t], Q[t], shares[t] = self._fv_pass(t, fixed, True, frame)
            elif frame is not None:
                R[t], Q[t] = self._lift(R[t], frame), self._lift(Q[t], frame)
                shares[t] = self._lift_shares(shares[t], frame)
        return R, Q, shares

    def _lift_shares(self, shares: dict, frame) -> dict:
        if frame is None:
            return shares
        return {node: self._lift(v, frame) for node, v in shares.items()}

    def _core_shares(self, R, Q, fv, frame=None) -> Dict[Hashable, Any]:
        """Each node's probability through the core's minimal cut sets:
        its term's, times the probability that for some cut set of the
        core containing the term every other term in it has failed."""
        d = self.c.decomposition
        terms, steps, roots = d._core_cut_plan()
        shape = self._shape(frame)
        values: list = [np.zeros(shape), np.ones(shape)]
        for pivot, failed, works in steps:
            values.append(Q[pivot] * values[failed] + R[pivot] * values[works])
        out: Dict[Hashable, Any] = {}
        for t, root in zip(terms, roots):
            for node, value in fv[t].items():
                out[node] = value * values[root]
        return out

    def _fv_terms(self) -> list:
        """Each term's probabilities for its nodes (see ``failed_cut_sets``)
        with nothing held, each owner's summed over its outcomes."""
        if self._fv is not None:
            return self._fv
        fv: list = [None] * len(self.c.terms)
        self._fv = fv
        for i, term in enumerate(self.c.terms):
            if i in self.c.owned:
                fv[i] = self._fv_mix(i, {})
            elif term[0] == NODE:
                fv[i] = {term[1]: self.Q[i]}
            else:
                fv[i] = self._fv_combine(i, self.R, self.Q, fv)
        return fv

    def _fv_combine(self, i: int, R, Q, fv) -> Dict[Hashable, Any]:
        term = self.c.terms[i]
        children = term[1]
        if term[0] == SERIES:
            shares: list = [1.0] * len(children)
        elif term[0] == PARALLEL:
            shares = _products_of_others([Q[c] for c in children])
        else:
            shares = _koon_cut_shares(
                [R[c] for c in children], [Q[c] for c in children], term[2]
            )
        out: Dict[Hashable, Any] = {}
        for c, share in zip(children, shares):
            for node, value in fv[c].items():
                out[node] = value * share
        return out

    def _fv_mix(
        self, owner: int, fixed: dict, frame=None
    ) -> Dict[Hashable, Any]:
        out: Dict[Hashable, Any] = {}
        if owner in self.c.counted:
            counted, size = self.c.counted[owner], self._shape(frame)
            _, _, shares = self._fv_at(counted.parts, fixed, frame)
            (_, *failed), _ = counted.layers.back(
                *self._laid_out(owner, fixed, {}, frame)
            )
            for leaf, value in zip(counted.critical, failed):
                value = value.reshape(size)
                if isinstance(leaf, Member):
                    out[leaf.node] = value
                    continue
                for node, share in shares[leaf].items():
                    out[node] = share * value
            return out
        for weight, given, inner in self._owned(owner, fixed, frame):
            for node, value in self._fv_unmixed(owner, given, inner).items():
                out[node] = out.get(node, 0.0) + self._total(weight, value)
        return out

    def _fv_pass(self, top: int, fixed: dict, mix_top: bool, frame=None):
        """``top``'s probabilities of working and of failing, and for its
        nodes (see ``failed_cut_sets``), with ``fixed``; summed over its
        own groups' outcomes with ``mix_top``."""
        if mix_top and top in self.c.owned:
            works, fails = self._mix(top, fixed, {}, frame)
            return works, fails, self._fv_mix(top, fixed, frame)
        R: Dict[int, Any] = {}
        Q: Dict[int, Any] = {}
        fv: Dict[int, Any] = {}
        base = self._fv_terms()
        lift = self._lift
        for i in self._order(top, fixed.keys()):
            term = self.c.terms[i]
            if i != top and i in self.c.owned:
                R[i], Q[i] = self._mix(i, fixed, {}, frame)
                fv[i] = self._fv_mix(i, fixed, frame)
            elif term[0] == NODE:
                R[i], Q[i] = self._node(term[1], fixed, {}, frame)
                fv[i] = {term[1]: Q[i]}
            else:
                children = term[1]
                Rc = {
                    c: R[c] if c in R else lift(self.R[c], frame)
                    for c in children
                }
                Qc = {
                    c: Q[c] if c in Q else lift(self.Q[c], frame)
                    for c in children
                }
                fvc = {
                    c: fv[c] if c in fv else self._lift_shares(base[c], frame)
                    for c in children
                }
                R[i], Q[i] = combined(
                    term[0],
                    [Rc[c] for c in children],
                    [Qc[c] for c in children],
                    term[2] if term[0] == KOON else 0,
                )
                fv[i] = self._fv_combine(i, Rc, Qc, fvc)
        return R[top], Q[top], fv[top]


class Tabled(Evaluation):
    """``Evaluation`` with each common-cause group's members' joint states
    given (a repairable system's, from its groups' chains), not from its
    model's outcomes: ``tables``, each group's ``_ccf_states.States`` at the
    points. Given which of its members are down, they are independent of every
    other node, so each group is conditioned on within its owner as before
    (see ``Conditioned``), each combination of its members up or down with a
    probability somewhere an outcome. The combinations are points of their own
    (``_combinations``): each point of the owner's repeated for each
    combination of its groups' states, worked out together, ``CHUNK`` at a
    time, and summed back (``_total``). So the memory taken stays bounded, and
    the time is that of the points: a sum over the owners where the groups'
    states are in separate modules, a product only where they meet. Before
    anything is worked out, the most points an owner can need is checked
    against ``POINTS`` (see ``_check``). Where the combinations are many, and
    the members of each group alike, how many of them are down is all there is
    to know, and they are counted (see ``Plan``)."""

    def __init__(self, plan: Plan, groups, p, q, shape, tables):
        self.shape = shape
        self.plan, self.c = plan, plan.conditioned
        self.tallies, self.causes = {}, {}
        self.groups = list(groups)
        self.tables = [None] * len(self.groups)
        self.joint_states = list(tables)
        #: Each group's states with a probability at some point, of those that
        #: are told apart.
        self.kept: Dict[int, np.ndarray] = {}
        for g in range(len(self.groups)):
            self._take(g)
        self.group_of = {
            member: g
            for g, states in enumerate(tables)
            for member in states.members
        }
        self.p, self.q = dict(p), dict(q)
        self._check()
        self._settle()

    def _take(self, g: int) -> None:
        """Lay out the joint states of group ``g``'s members."""
        states = self.joint_states[g]
        if isinstance(states, NumbersDown) and g not in self.c.conditioned:
            up = states.probabilities[:, ::-1].T
            self.tallies[g] = Numbers(states.members, up)
            return
        states = states.told_apart()
        probabilities = np.asarray(states.probabilities, dtype=float)
        kept = np.flatnonzero(np.any(probabilities > 0.0, axis=0))
        down = np.asarray(states.down, dtype=bool)[kept]
        self.kept[g] = kept
        self.tables[g] = _Table(states.members, down, probabilities[:, kept])

    # -- the size ----------------------------------------------------------

    def _check(self) -> None:
        """Refuse before anything is worked out if an owner could need
        more than ``POINTS`` points at once: its own combinations, at each
        point of every owner above it (whose groups' members may lie in
        it, so that it is worked out again for each of theirs)."""
        worst, owned = self.c.most(self._count)
        if self.shape * worst <= POINTS:
            return
        members = [list(self.groups[g].members) for g in owned]
        raise NotImplementedError(
            f"The common-cause groups {members} meet in one part of the "
            "structure, whose exact values sum over every combination of "
            f"their members' states: {worst:,} of them at each of "
            f"{self.shape:,} times, more than the {POINTS:,} worked out "
            "exactly. Simulate the system with availability() or cost(), "
            "which take the groups in."
        )

    # -- what the measures need --------------------------------------------

    def failing(self, member) -> np.ndarray:
        """A group member's probability of failing at each point."""
        g = self.group_of[member]
        if g in self.tallies:
            return self.tallies[g].chance(0, 1)
        table = self.tables[g]
        return table.failing(table.members.index(member))

    def caused(self, g: int, own: Sequence[float], shared: np.ndarray) -> dict:
        """The rate of the system's failures at each point by each cause of
        group ``g``, whose rates are ``own`` and ``shared`` (see
        ``_ccf_states.cause_rates``): a member's own under its name, and those
        that strike more than one under the tuple of the members. A cause
        fails those of its members that are up, so what it adds to the system's
        probability of failing is how much of it fails then."""
        members, now = tuple(self.groups[g].members), self.system()
        out = {
            member: rate * gained(now, self.system(hold={member: False}))
            for member, rate in zip(members, own)
        }
        if np.any(shared):
            total, struck = self.joint_states[g].struck(shared)
            after = copy.copy(self)
            after.tables, after.kept = list(self.tables), dict(self.kept)
            after.tallies = dict(self.tallies)
            after.joint_states = list(self.joint_states)
            after.joint_states[g] = struck
            after._take(g)
            after._check()
            after._settle(frozenset(members))
            out[members] = total * gained(now, after.system())
        return out

    def combinations(self, g: int, down: np.ndarray) -> Tuple[Any, Any]:
        """The system's probabilities of working and of failing at each
        point (rows) with group ``g``'s members in each combination of
        ``down`` (columns: for each, whether each member is down), the
        other groups' as their tables have them."""
        down = np.asarray(down, dtype=bool)
        count = len(down)
        frame = (self.shape, count)
        given = {
            member: (
                np.where(down[:, k], 0.0, 1.0).reshape(1, count),
                np.where(down[:, k], 1.0, 0.0).reshape(1, count),
            )
            for k, member in enumerate(self.tables[g].members)
        }
        up, fails = self.system(given, {}, frame)
        return (
            np.array(np.broadcast_to(up, frame)),
            np.array(np.broadcast_to(fails, frame)),
        )

    def moved(
        self,
        g: int,
        down: np.ndarray,
        moves,
        x: np.ndarray,
        summed: bool = False,
    ) -> Dict[Hashable, Tuple[np.ndarray, np.ndarray]]:
        """How fast the system's probability of having failed rises at each
        point, the times ``x``, by the ``moves`` of group ``g``'s chain
        (``_ccf_chain.Moves``), whose states have the members ``down`` (rows):
        by each member's own and by the shared causes', as members fail in
        them, and as others are back (a fall), at once where a repair takes no
        time. ``summed`` over time or not, see there."""
        members = tuple(self.groups[g].members)
        often = np.broadcast_to(
            moves.often(x, summed), (self.shape, len(moves.whose))
        )
        # The members down before each move, as some fail in it, and after.
        before = down[moves.source]
        ways = [before, before | moves.struck, down[moves.target]]
        every, at = np.unique(
            np.concatenate(ways), axis=0, return_inverse=True
        )
        works, fails = self.combinations(g, every)
        at = at.reshape(3, -1)
        out = {}
        for whose in np.unique(moves.whose):
            on = np.flatnonzero(moves.whose == whose)
            a, b, c = ((works[:, i], fails[:, i]) for i in at[:, on])
            failing, back = (
                np.sum(often[:, on] * gained(*ends), axis=1)
                for ends in ((a, b), (b, c))
            )
            out[moves.key(whose, members)] = failing, back
        return out


def joint_importance(evaluation: Evaluation, i, j) -> np.ndarray:
    """The joint (second-order) importance of nodes ``i`` and ``j`` at each
    of the evaluation's points (#317): ``R(1_i, 1_j) - R(1_i, 0_j) -
    R(0_i, 1_j) + R(0_i, 0_j)``, with ``R(1_i, 0_j)`` the system's
    probability of working given node ``i`` working and node ``j``
    failed (see ``Evaluation.given``: a group member's state conditioned
    on, two members of one group on their joint state; a node outside the
    groups held); from whichever end keeps its precision, the system's
    probability of failing where that is the smaller."""
    works, fails = evaluation.system()
    given = evaluation.given((i, j))

    def second(k: int) -> Any:
        return (
            given[True, True][k]
            - given[True, False][k]
            - given[False, True][k]
            + given[False, False][k]
        )

    with np.errstate(invalid="ignore"):
        return np.where(
            np.asarray(fails) <= np.asarray(works), -second(2), second(1)
        )
