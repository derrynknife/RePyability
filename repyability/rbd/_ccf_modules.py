"""Common-cause groups worked out module by module, or as shock events
(#219).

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
their outcomes: redundant trains, with a group of each kind of component
across them, would double the time per group again. Where the groups of one
module (two or more) have more than ``COMBINATIONS`` outcomes between them,
they are written out instead (see ``Plan``): each shared cause is an event of
its own, a ``Shock``, which every member it strikes needs not to have fired,
and the structure is worked out again with the shocks as repeated nodes,
which its decision diagram takes in its stride. Causes that exclude each
other (``shocks="exclusive"``) are taken as independent ones that fail the
same sets of members as often, where there are such (see
``ccf._as_independent``); where there are not, at the probabilities
evaluated, the groups are conditioned on instead, as they are where the
structure with the causes written out is too meshed to work out. That is
refused past ``MOST_COMBINATIONS`` (``Plan.require_few``). A group alone in
its module is always conditioned on: its outcomes are only added up, however
many, while each of its causes written out is one more event.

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
cut set containing it, the numerator of its Fussell-Vesely importance
(for a structure without shocks). Every value is a sum of products, so a
small probability keeps its precision.
"""

import functools
import math
from dataclasses import dataclass
from itertools import compress, product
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

from repyability.rbd._measures import gained
from repyability.rbd.ccf import _alike, _reached, _rows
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

#: The most combinations of their outcomes that several groups of one module
#: may have before those whose causes are independent are written out as shock
#: events (see ``Plan``).
COMBINATIONS = 64

#: The most combinations of groups' outcomes that a value is summed over: past
#: it, groups that cannot be written out as shock events either are refused.
#: A million take about a second at each time, so that a curve of some
#: hundreds of times takes minutes: two groups of ten members, or three of
#: six, each member of every group told apart.
MOST_COMBINATIONS = 1 << 20

#: The most points (each a base point and a combination of the states of
#: the groups conditioned on together there) a ``Tabled`` evaluation works
#: out in one pass of an owner (#218): past it, it refuses.
POINTS = 1 << 25

#: How many such points are worked out at once.
CHUNK = 1 << 17


class Outcome(NamedTuple):
    """A group's outcome: its probability, its members' probabilities of
    working and of failing given it, and the members its shared causes have
    failed in it."""

    chance: Any
    works: Dict[Hashable, Any]
    fails: Dict[Hashable, Any]
    struck: frozenset


@dataclass(frozen=True)
class Shock:
    """A common-cause group's shared cause as an event of its own: the
    ``index``-th of group ``group``'s causes. It "works" while it has not
    fired."""

    group: int
    index: int

    def __repr__(self) -> str:
        return f"<common cause {self.index} of group {self.group}>"


@dataclass(frozen=True)
class Struck:
    """An appearance of ``shock`` after ``node`` (a member, or a repeat of
    one), in a diagram's structure with the shocks: a repeated node."""

    shock: Shock
    node: Hashable


@dataclass(frozen=True)
class Failed:
    """A member's failure from any of its causes, in a fault tree's
    structure with the shocks: an OR gate of its own failure and its
    shocks."""

    member: Hashable


def _outcomes_of(group, Q, R) -> List[Outcome]:
    """A group's mutually exclusive shock outcomes at its members'
    probabilities of failing ``Q`` and of working ``R``: each subset of
    members a shock fails together, then no shock, every member failing on
    its own."""
    q_independent, r_independent, shocks = group.model._split(
        group.members, Q, R
    )
    zeros, ones = np.zeros_like(Q), np.ones_like(Q)
    outcomes = [
        Outcome(
            prob,
            {
                member: zeros if member in subset else r_independent
                for member in group.members
            },
            {
                member: ones if member in subset else q_independent
                for member in group.members
            },
            subset,
        )
        for subset, prob in shocks
    ]
    # No common-cause shock: every member fails only independently.
    outcomes.append(
        Outcome(
            group.model._no_shock(group.members, Q, R),
            {member: r_independent for member in group.members},
            {member: q_independent for member in group.members},
            frozenset(),
        )
    )
    return outcomes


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


def group_outcomes(groups, p, q=None, check=None) -> List[List[Outcome]]:
    """Each common-cause group's outcomes (see ``_outcomes_of``) at the
    nodes' probabilities of working ``p`` and of failing ``q`` (each
    node's own ``ff``, so that a small one keeps its precision; else one
    less ``p``). ``check(index, group, Q)`` sees each group's members'
    probability of failing (the diagrams warn past ``ccf.VALIDITY``)."""
    out = []
    for index, group in enumerate(groups):
        R, Q = _first_member(group, p, q)
        if check is not None:
            check(index, group, Q)
        out.append(_outcomes_of(group, Q, R))
    return out


def expected_product(
    nodes, failing: Dict[Hashable, Any], outcomes: Sequence[List[Outcome]]
) -> Any:
    """The probability that every node of ``nodes`` has failed, the groups'
    members as their groups' outcomes have them, and the others from
    ``failing``: a product over the groups (they are independent) of each
    one's sum over its outcomes."""
    nodes = set(nodes)
    value: Any = 1.0
    for group in outcomes:
        members = nodes.intersection(group[0].fails)
        if not members:
            continue
        total: Any = 0.0
        for outcome in group:
            term = outcome.chance
            for member in members:
                term = term * outcome.fails[member]
            total = total + term
        value = value * total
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
    """How many outcomes a group's shocks have (see ``_outcomes_of``)."""
    sets = group.model._cause_sets(group.members)
    if group.model._exclusive(group.members):  # one at most fires
        return len(sets) + 1
    alike = _alike(group.members, sets)
    return int(np.count_nonzero(_reached(alike, sets)))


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
    them). ``groups`` are the groups' members (none for a group written
    out as shocks). Built once per structure and set of groups."""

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
        self.members = [frozenset(members) for members in groups]
        #: The next owner around each (None around the outermost).
        self.around: Dict[int, Optional[int]] = {
            owner: self._next_out(owner) for owner in self.owned
        }

    def most(self, count: Callable[[int], int]) -> Tuple[int, List[int]]:
        """The most combinations of the groups' outcomes (group ``g``'s are
        ``count(g)``) that some owner's values are summed over, its own at
        each of those of every owner around it (whose groups' members may lie
        in it, so that it is worked out again for each of theirs); and the
        groups that they are of."""
        worst, groups = 1, []
        for owner in self.owned:
            at: Optional[int] = owner
            within: List[int] = []
            while at is not None:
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
    """How a structure's common-cause groups are worked out: each group
    conditioned on within its owner (see ``Conditioned``), but where an
    owner's groups have more than ``COMBINATIONS`` outcomes between them,
    written out as shock events (``expanded``: each such group's causes,
    as the members each fails), in the structure ``expand`` builds with
    them (None where it cannot be worked out: the groups are then
    conditioned on). One group alone is conditioned on however large it is:
    its outcomes are then only added up, where a structure with an event for
    each of its causes may be far larger. ``conditioned`` is over the
    structure the groups are evaluated on, and ``base`` over the original
    one, every group conditioned on (for probabilities at which exclusive
    causes have no independent equivalent)."""

    def __init__(
        self,
        decomposition: Decomposition,
        groups: Sequence[Any],
        expand: Optional[Callable[[dict], Optional[Decomposition]]] = None,
    ):
        self.groups = list(groups)
        members = [tuple(group.members) for group in groups]
        self.base = self.conditioned = Conditioned(decomposition, members)
        self.expanded: Dict[int, List[frozenset]] = {}
        if expand is None:
            return
        chosen = {
            g: groups[g].model._cause_sets(groups[g].members)
            for owned in self.conditioned.owned.values()
            if len(owned) > 1
            and math.prod(self.counts[g] for g in owned) > COMBINATIONS
            for g in owned
        }
        if not chosen:
            return
        structure = expand(chosen)
        if structure is None:
            return
        self.expanded = chosen
        self.conditioned = Conditioned(
            structure,
            [() if g in chosen else m for g, m in enumerate(members)],
        )

    @functools.cached_property
    def counts(self) -> List[int]:
        """How many outcomes each group has."""
        return [outcome_count(group) for group in self.groups]

    def require_few(self, conditioned: Optional[Conditioned] = None) -> None:
        """Refuse the structure the groups are evaluated on (or
        ``conditioned``, such as ``base``) if its values are summed over more
        than ``MOST_COMBINATIONS`` combinations of the outcomes of the groups
        conditioned on in it."""
        if surely_few(self.groups):
            return
        if conditioned is None:
            conditioned = self.conditioned
        worst, owned = conditioned.most(self.counts.__getitem__)
        if worst > MOST_COMBINATIONS:
            raise NotImplementedError(
                "The common-cause groups "
                f"{[list(self.groups[g].members) for g in owned]} meet in "
                "one part of the structure, whose values are summed over "
                f"{worst:,} combinations of what the groups' causes fail: "
                f"more than the {MOST_COMBINATIONS:,} that are worked out. "
                "Use a BetaFactor, whose one shared cause fails its whole "
                "group, for some of them, or raise the limit "
                "(repyability.rbd._ccf_modules.MOST_COMBINATIONS: a million "
                "take about a second at each time)."
            )

    @staticmethod
    def key(groups) -> tuple:
        """What a plan depends on of the groups: their members, and the
        members their causes fail."""
        return tuple(
            (
                tuple(group.members),
                tuple(group.model._cause_sets(group.members)),
                group.model._exclusive(group.members),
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
        """A group's outcomes (see ``_outcomes_of``) at its members'
        probabilities of failing ``Q`` and of working ``R``."""
        outcomes = _outcomes_of(group, Q, R)
        return cls(
            group.members,
            [[m in of.struck for m in group.members] for of in outcomes],
            np.stack(
                [np.broadcast_to(of.chance, Q.shape) for of in outcomes],
                axis=-1,
            ),
            # The last outcome's: no shared cause has struck.
            tuple(
                np.broadcast_to(given[group.members[0]], Q.shape)
                for given in (outcomes[-1].works, outcomes[-1].fails)
            ),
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


class Evaluation:
    """The system's probabilities at given node probabilities, with the
    common-cause groups as ``plan`` works them out (see ``Plan``)."""

    def __init__(self, plan: Plan, groups, p, q, shape, check=None):
        """``p`` and ``q``: the nodes' probabilities of working and of
        failing (1-d arrays of length ``shape``); ``check(index, group,
        Q)`` sees each group's members' probability of failing."""
        self.shape = shape
        #: Each group's outcomes, conditioned on (None for one written out).
        self.tables: List[Any] = []
        #: Each written-out group's split into causes (see ``ccf.Causes``).
        self.causes: Dict[int, Any] = {}
        #: Each node's group, by its index.
        self.group_of: Dict[Hashable, int] = {
            member: g
            for g, group in enumerate(groups)
            for member in group.members
        }
        self.plan = plan
        self.groups = list(groups)
        #: ``p`` and ``q`` as given.
        self.given_pairs = (p, q)
        #: Each group's members' probabilities of working and of failing.
        self.members = [
            tuple(np.broadcast_to(x, (shape,)) for x in _first_member(g, p, q))
            for g in groups
        ]
        self._from_models(plan, groups, p, q, check)
        self._settle()

    def _from_models(self, plan: Plan, groups, p, q, check) -> None:
        """The groups' outcomes, or their causes written out, from their
        models (see ``Plan``)."""
        splits: Dict[int, Any] = {}
        for g, group in enumerate(groups):
            R, Q = self.members[g]
            if check is not None:
                check(g, group, Q)
            if g in plan.expanded:
                splits[g] = group.model._fired(group.members, Q, R)
        # Exclusive causes with no independent equivalent at these
        # probabilities: every group is conditioned on.
        written = all(split is not None for split in splits.values())
        self.c = plan.conditioned if written else plan.base
        plan.require_few(self.c)
        p, q = dict(p), dict(q)
        for g, group in enumerate(groups):
            if not written or g not in splits:
                R, Q = self.members[g]
                self.tables.append(_Table.of(group, Q, R))
                continue
            self.tables.append(None)
            self.causes[g] = splits[g]
            q_independent, r_independent, fired = splits[g]
            for member in group.members:
                p[member], q[member] = r_independent, q_independent
            for k, (_, fires, holds) in enumerate(fired):
                p[Shock(g, k)], q[Shock(g, k)] = holds, fires
        self.p, self.q = p, q

    def _settle(self) -> None:
        """Every term's probabilities with nothing held."""
        c = self.c
        terms = c.terms
        # Every term's probabilities with nothing held, each owner's summed
        # over its groups' outcomes. A term between a member and its owner
        # takes the member as if alone, which is never used: its owner is
        # always worked out over the outcomes, which hold every member.
        R_: list = [None] * len(terms)
        Q_: list = [None] * len(terms)
        self.R, self.Q = R_, Q_
        for i, term in enumerate(terms):
            if i in c.owned:
                R_[i], Q_[i] = self._mix(i, {}, {})
            elif term[0] == NODE:
                R_[i], Q_[i] = self.p[term[1]], self.q[term[1]]
            else:
                R_[i], Q_[i] = self._combine(i, R_, Q_)
        self._fv: Optional[list] = None
        self._under: Dict[int, dict] = {}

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
        works: Any = 0.0
        fails: Any = 0.0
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
        R, Q = self._top_terms(fixed, hold, frame)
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

    def _top_terms(self, fixed: dict, hold: dict, frame=None):
        """Every term's probabilities, those that change with ``fixed`` and
        ``hold`` with them (and the core's terms' at the frame's points)."""
        R, Q = ([self._lift(x, frame) for x in of] for of in (self.R, self.Q))
        keys = fixed.keys() | hold.keys()
        for t in self.c.core_terms:
            if self.c.below[t] & keys:
                if t in self.c.owned:
                    R[t], Q[t] = self._mix(t, fixed, hold, frame)
                else:
                    for i, pair in self._pass(t, fixed, hold, frame).items():
                        R[i], Q[i] = pair
        return R, Q

    # -- how fast the failures come on -------------------------------------

    def _at(self, points: slice) -> "Evaluation":
        """The evaluation at some of its points."""
        p, q = (
            {
                n: np.broadcast_to(x, (self.shape,))[points]
                for n, x in of.items()
            }
            for of in self.given_pairs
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
        most, _ = self.c.most(lambda g: len(self.tables[g].works))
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
            if node not in self.group_of and not isinstance(node, Shock)
        }
        for g, group in enumerate(self.groups):
            if g in self.causes:
                found[group] = self._written_slope(g, found)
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
        owned = self.c.owned[top]
        counts = [len(self.tables[g].works) for g in owned]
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

    def _count(self, owner: int) -> int:
        """How many combinations of its groups' outcomes ``owner`` sums
        over."""
        return math.prod(
            len(self.tables[g].works) for g in self.c.owned[owner]
        )

    def _beneath(self, top: int) -> int:
        """How many combinations of outcomes may be laid out again for each
        of ``top``'s own: those of the owners in it, one in another."""
        most = 1
        for owner in self.c.owned:
            count, at = 1, owner  # type: int, Optional[int]
            while at is not None and at != top:
                count, at = count * self._count(at), self.c.around[at]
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
            R, Q = self._top_terms(fixed, {}, frame)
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
        out, owners = d.slopes_under(slopes, R, Q, self.c.owned.keys() - {top})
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
        return works, fails, out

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
            alike, (compress(members, fails) for fails in table.fails)
        )
        if group.model._exclusive(members):
            # Only where none has struck, whose chance each share is of.
            chances[0] = 1.0
            speeds[at] = np.array([share for _, share in causes])[:, None]
        else:
            chances[rows] = table.probabilities.T
            speeds[at] = self.groups[g].model._shared_strikes(*self._given(g))
        return rows, chances, speeds

    def _written_slope(self, g: int, found: dict) -> Any:
        """How fast the system's probability of failing rises with that of
        the members of group ``g``, written out as shock events, from how
        fast it does with that of each of its causes (``found``)."""
        _, working, fired = self.causes[g]
        own = self.groups[g].model._own_strikes(*self._given(g))
        shared = self.groups[g].model._shared_strikes(*self._given(g))
        slope: Any = 0.0
        for member in self.groups[g].members:
            slope = slope + own * working * found.get(member, 0.0)
        for k, (speed, (_, _, holds)) in enumerate(zip(shared, fired)):
            slope = slope + speed * holds * found.get(Shock(g, k), 0.0)
        return slope

    # -- the importance measures -------------------------------------------

    def _kinds(self, nodes) -> Tuple[list, list, list, list]:
        """``nodes`` sorted by how their states are given: the members of
        groups conditioned on, those groups, the members of groups written
        out as shocks, and the nodes outside the groups (held)."""
        conditioned = [
            node
            for node in nodes
            if node in self.group_of and self.group_of[node] not in self.causes
        ]
        groups = sorted({self.group_of[node] for node in conditioned})
        written = [
            node
            for node in nodes
            if node in self.group_of and self.group_of[node] in self.causes
        ]
        free = [node for node in nodes if node not in self.group_of]
        return conditioned, groups, written, free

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
        groups conditioned on within their modules (#219); the members of
        a group written out as shock events are held through their causes
        (see ``_fired``). Every term is a product of probabilities, so a
        small one keeps its precision."""
        nodes = tuple(nodes)
        conditioned, groups, written, free = self._kinds(nodes)
        rest = written + free
        out: Dict[tuple, Tuple[Any, Any, Any]] = {
            combo: (0.0, 0.0, 0.0)
            for combo in product((True, False), repeat=len(nodes))
        }
        for weight, given, frame in self._combinations(
            groups, {}, None, conditioned
        ):
            done: Dict[tuple, list] = {}
            for combo in out:
                state = dict(zip(nodes, combo))
                key = tuple(state[node] for node in rest)
                if key not in done:
                    done[key] = [
                        (factor, *self.system(given, held, frame))
                        for factor, held in self._fired(
                            [(node, state[node]) for node in written],
                            {node: state[node] for node in free},
                        )
                    ]
                chance, up, down = out[combo]
                for factor, r, q in done[key]:
                    share = factor
                    for node in conditioned:
                        share = share * given[node][0 if state[node] else 1]
                    chance = chance + self._total(weight, share)
                    up = up + self._total(weight, share * r)
                    down = down + self._total(weight, share * q)
                out[combo] = (chance, up, down)
        return out

    def _fired(self, targets, hold: dict):
        """Each way the members of groups written out as shocks
        (``targets``: each with the state wanted) come to be so, with
        ``hold`` (the nodes held working or failed): its probability, and
        ``hold`` with the members' causes held. A member works when
        neither its own causes nor any shock striking it has fired, which
        are held off; it has failed through the first of them that has
        (its own, then the shocks in turn), with those before held off,
        and the rest free, so that each probability is a product."""
        hold = dict(hold)
        factor: Any = 1.0
        pending = []
        for node, up in targets:
            g = self.group_of[node]
            q_own, r_own, fired = self.causes[g]
            causes = [(node, q_own, r_own)] + [
                (Shock(g, k), fires, holds)
                for k, (struck, fires, holds) in enumerate(fired)
                if node in struck
            ]
            if not up:
                pending.append(causes)
                continue
            for cause, _, holds in causes:
                if cause not in hold:
                    hold[cause] = True
                    factor = factor * holds
        yield from self._first_fired(pending, hold, factor)

    def _first_fired(self, pending: list, hold: dict, factor):
        """``_fired`` for the members still to fail, each through the
        first of its causes (``pending``) not held off that fires: a cause
        already fired has failed it."""
        if not pending:
            yield factor, hold
            return
        causes, rest = pending[0], pending[1:]
        if any(hold.get(cause) is False for cause, _, _ in causes):
            yield from self._first_fired(rest, hold, factor)
            return
        before, held = factor, dict(hold)
        for cause, fires, holds in causes:
            if cause in held:
                continue  # held off: it has not fired
            yield from self._first_fired(
                rest, {**held, cause: False}, before * fires
            )
            held[cause] = True
            before = before * holds

    def held(self, nodes) -> Dict[tuple, Tuple[Any, Any]]:
        """The system's probabilities of working and of failing with
        ``nodes`` held in each combination of their states (as ``states``
        lays them out), the rest as they are (their groups' other members
        included): what the system given the nodes' states comes to where
        those states have no chance (see ``given``), as for nodes outside
        the groups."""
        nodes = tuple(nodes)
        _, groups, _, _ = self._kinds(nodes)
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
        on within their owners (for a plan with no group written out).
        Within a term, the probability for a node of a member is the
        member's times the probability that the term's other members have
        failed as the term needs (see ``Decomposition.failed_cut_sets``),
        the members being independent given the outcomes of the groups the
        term or one above it owns."""
        assert not self.causes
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
        keys = fixed.keys()
        R, Q = list(self.R), list(self.Q)
        shares = list(self._fv_terms())
        for t in self.c.core_terms:
            if self.c.below[t] & keys:
                R[t], Q[t], shares[t] = self._fv_pass(t, fixed, True, frame)
            elif frame is not None:
                R[t], Q[t] = self._lift(R[t], frame), self._lift(Q[t], frame)
                shares[t] = self._lift_shares(shares[t], frame)
        return self._core_shares(R, Q, shares, frame)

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
    given as tables (a repairable system's, from its groups' chains),
    not from its model's outcomes: each combination of the members up or
    down, and its probability at each point (``tables``, each group's
    ``_ccf_chain.GroupStates``). Given its combination the members are up
    or down for certain, and independent of every other node, so each
    group is conditioned on within its owner as before (see
    ``Conditioned``). The combinations are points of their own
    (``_combinations``): each point of the owner's repeated for each
    combination of its groups' states with a probability there, worked
    out together, ``CHUNK`` at a time, and summed back (``_total``). So
    the memory taken stays bounded, and the time is that of the points: a
    sum over the owners where the groups' states are in separate modules,
    a product only where they meet. Before anything is worked out, the
    most points an owner can need is checked against ``POINTS`` (see
    ``_check``)."""

    def __init__(self, plan: Plan, groups, p, q, shape, tables):
        self.shape = shape
        self.plan = plan
        self.c = plan.base
        self.causes: Dict[int, Any] = {}
        self.groups = list(groups)
        self.tables = []
        #: Each group's states with a probability at some point.
        self.kept: List[np.ndarray] = []
        for states in tables:
            probabilities = np.asarray(states.probabilities, dtype=float)
            kept = np.flatnonzero(np.any(probabilities > 0.0, axis=0))
            down = np.asarray(states.down, dtype=bool)[kept]
            self.kept.append(kept)
            self.tables.append(
                _Table(states.members, down, probabilities[:, kept])
            )
        self.group_of = {
            member: g
            for g, table in enumerate(self.tables)
            for member in table.members
        }
        self.p, self.q = dict(p), dict(q)
        self._check()
        self._settle()

    # -- the size ----------------------------------------------------------

    def _check(self) -> None:
        """Refuse before anything is worked out if an owner could need
        more than ``POINTS`` points at once: its own combinations, at each
        point of every owner above it (whose groups' members may lie in
        it, so that it is worked out again for each of theirs)."""
        worst, owned = self.c.most(lambda g: len(self.tables[g].works))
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
        table = self.tables[self.group_of[member]]
        return table.failing(table.members.index(member))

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

    def failures(self, g: int, failing: np.ndarray) -> np.ndarray:
        """The rate of the system's failures at each point (rows) by each
        member of group ``g`` (columns), which fails on its own at the rate
        ``failing`` has for it (a column) in each combination of the group's
        states (a row): that rate by the rise in the system's probability of
        failing as the member goes down there."""
        table = self.tables[g]
        rates = np.asarray(failing, dtype=float)[self.kept[g]]
        out = np.zeros((self.shape, len(table.members)))
        step = max(1, CHUNK // max(self.shape, 1))
        for start in range(0, len(rates), step):
            some = slice(start, start + step)
            down, chance = (
                table.fails[some] > 0.0,
                table.probabilities[:, some],
            )
            works, fails = self.combinations(g, down)
            for k, rate in enumerate(rates[some].T):
                at = np.flatnonzero(rate)
                if at.size:
                    hit = down[at]
                    hit[:, k] = True
                    rise = gained(
                        (works[:, at], fails[:, at]), self.combinations(g, hit)
                    )
                    out[:, k] += (chance[:, at] * rise) @ rate[at]
        return out

    def outcomes_of_tables(self) -> List[List[Outcome]]:
        """Each group's combinations as outcomes (see
        ``expected_product``)."""
        return [
            [
                Outcome(
                    table.probabilities[:, c],
                    dict(zip(table.members, table.works[c])),
                    dict(zip(table.members, table.fails[c])),
                    frozenset(compress(table.members, table.fails[c])),
                )
                for c in range(len(table.works))
            ]
            for table in self.tables
        ]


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
