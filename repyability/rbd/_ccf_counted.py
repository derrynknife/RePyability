"""Common-cause groups worked out by how many of their members are struck.

A group's shared causes treat its members alike: the chance that they strike
just ``u`` given ones of ``m`` is the same whichever they are. So what a
structure's probability needs of a group of 16 is how likely each number
struck is (``struck_counts``), 17 chances, not those of each of its 65,536
sets of members.

The structure is laid out as a decision diagram whose members are decided in
turn (``Layers``): a *state* after the first ``i`` of them is all that the
rest of the decision rests on. Going back from the last, each state has the
probability that the system works, and that it fails, given how many of a
group's members still to be decided are not struck. One of ``r`` of them is
itself not struck with chance ``n / r`` where ``n`` are, and leaves ``n - 1``
of ``r - 1``; else it leaves ``n``. Once every member of a group is among
them, the chances of each number are known, and their sum is taken: so the
numbers are kept apart only from a group's first member to its last, and the
order the members are decided in is chosen to keep the groups open at once
few (``orders``). Every value is a sum of products, and nothing is
subtracted, so a small probability keeps its precision.

A group with one shared cause, that of all of it (a ``BetaFactor``'s), needs
no count: the cause is a leaf of its own (``Cause``), without which none of the
members works.

``Layers.back`` gives the system's probabilities, with any of the members in
given states; ``Layers.slopes`` how fast its probability of failing rises
with that of each leaf and as each group's causes strike, by the same steps
taken the other way.
"""

import copy
import functools
from dataclasses import dataclass
from math import comb, prod
from typing import (
    Any,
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
from repyability.rbd._ordered_bdd import (
    FALSE,
    TRUE,
    OrderedBDD,
    critical_closures,
)
from repyability.rbd.modular import NODE, PARALLEL, SERIES, pivots_in_turn

#: The most values (a state's, at each number of each open group's members
#: not struck) a structure may keep for each time. So many take a quarter of a
#: second or so at each time, and under half a gigabyte; the next size up, one
#: more large group through the same members, takes some tens of times more.
MOST_VALUES = 1 << 23

#: The most nodes of a decision diagram built while an order is looked for.
MOST_NODES = 1 << 18

#: How many values are worked out at once, over the times.
CHUNK = 1 << 22


class Leaf(NamedTuple):
    """What a leaf is taken to do: its probability of working and of failing
    where no shared cause has struck it (``works``, ``fails``), and where one
    has (``works_struck``, ``fails_struck``). They need not add up to 1: a
    member seen to work has no probability of failing."""

    works: Any
    fails: Any
    works_struck: Any = 0.0
    fails_struck: Any = 1.0

    def seen(self, up: bool) -> "Leaf":
        """The leaf where it is found to work (``up``) or to have failed."""
        if up:
            return Leaf(self.works, 0.0, self.works_struck, 0.0)
        return Leaf(0.0, self.fails, 0.0, self.fails_struck)


#: A leaf held working (True) or failed, whatever strikes it.
HELD = {True: Leaf(1.0, 0.0, 1.0, 0.0), False: Leaf(0.0, 1.0, 0.0, 1.0)}


# -- how many members the causes strike ------------------------------------


@functools.lru_cache(maxsize=None)
def _covers(n: int) -> np.ndarray:
    """How many pairs of sets, of ``a`` and of ``b`` of ``n`` members (rows
    and columns), hold all of them between them."""
    return np.array(
        [
            [
                float(comb(n, a) * comb(a, a + b - n)) if a + b >= n else 0.0
                for b in range(n + 1)
            ]
            for a in range(n + 1)
        ]
    )


def struck_counts(clear: np.ndarray) -> np.ndarray:
    """The chance that independent causes, one for each set of a group's
    ``m`` members, strike just 0, 1, ..., ``m`` of them between them (rows),
    at each point (columns), from the logarithm ``clear[k]`` of the chance
    that a given set of ``k``'s has not struck (``clear[0]`` is not used).

    The members are taken in turn. ``just[v, u]`` is the chance that the
    causes of ``v`` given members still to come, and of any of the ``n``
    taken, strike ``u`` given ones of these and no other. A next member is
    spared if none of the causes that hold it strikes; else what those strike
    and what the others do are all of the ones taken (``_covers``), or the
    chance is that of fewer members, already known. Nothing is subtracted."""
    m = len(clear) - 1
    just = np.ones((m + 1, 1, clear.shape[1]))
    for n in range(m):
        without, among = just[:-1], just[1:].copy()
        ways = np.array([float(comb(n, j)) for j in range(n + 1)])
        # No cause of the v, the next member and any of those taken strikes.
        spared = np.exp(
            [ways @ clear[v + 1 : v + n + 2] for v in range(m - n)]
        )
        # Of those that hold the next member, one strikes it at least.
        among[:, 0] *= -np.expm1(clear[1 : m - n + 1])
        every = (without * (_covers(n) @ among)).sum(axis=1)
        just = np.concatenate(
            [without * spared[:, None], every[:, None]], axis=1
        )
    ways = np.array([float(comb(m, u)) for u in range(m + 1)])
    return just[0] * ways[:, None]


class Numbers:
    """A group's ``members`` at given points, as ``Layers`` takes them: the
    chances of each number of them that no shared cause has struck
    (``chances``, a row each, a column each point), any so many of them as
    likely as any other, and what each does where none has (``leaf``). Where
    that is to work for certain, as of members whose states are given, one is
    struck while it is down."""

    def __init__(self, members, chances: np.ndarray, leaf=Leaf(1.0, 0.0)):
        self.members, self.size = tuple(members), len(members)
        self.chances, self.leaf = chances, leaf

    def at(self, points) -> Any:
        """The group at some of its points (an index of them)."""
        out = copy.copy(self)
        out.leaf = _at(self.leaf, points)
        out.chances = self.chances[:, points]
        return out

    def chance(self, up: int, down: int) -> Any:
        """The chance that ``up`` given members work and ``down`` others have
        failed."""
        works, fails = self.leaf[:2]
        m, total = self.size, np.zeros(self.chances.shape[1])
        for spared, chance in enumerate(self.chances):
            # Of those that have failed, so many were not struck.
            for alone in range(min(down, spared - up) + 1):
                if down - alone > m - spared:
                    continue
                ways = comb(down, alone) * comb(
                    m - up - down, spared - up - alone
                )
                total = total + chance * (ways / comb(m, spared)) * (
                    works**up * fails**alone
                )
        return total

    def all_failed(self, nodes) -> Any:
        """The chance that the members ``nodes`` have all failed."""
        return self.chance(0, len(nodes))


class Tally(Numbers):
    """A group's members (see ``Numbers``) at their probabilities of failing
    ``Q`` and of working ``R``, and how fast its causes strike. Where the
    shared causes are independent, each member's own is counted with them, and
    where they exclude each other, it is not."""

    def __init__(self, group, Q, R):
        model, m = group.model, len(group.members)
        shares = model._shares(m)
        self.exclusive = model.shocks == "exclusive"
        #: How fast a given set of each size's cause strikes as the members'
        #: probability of failing rises, where it has not.
        self.speeds = np.array([model._rate_of(c, Q, R) for c in shares])
        self.own_speed = np.zeros_like(Q)
        if not self.exclusive:
            clear = np.array([model._clear(c, Q, R) for c in shares])
            super().__init__(group.members, struck_counts(clear)[::-1])
            return
        leaf = _strikes(model._clear(shares[1], Q, R))
        self.own_speed = self.speeds[1] * leaf.works
        sets = np.array([float(comb(m, k)) for k in range(m + 1)])
        struck = (sets * shares)[:, None] * Q
        struck[0], struck[1] = model._no_shock(group.members, Q, R), 0.0
        super().__init__(group.members, struck[::-1], leaf)
        # A cause strikes only where none has: its share is of the whole.
        self.speeds = np.tile(np.array(shares)[:, None], len(Q))
        self.speeds[1] = 0.0

    def at(self, points) -> "Tally":
        out = super().at(points)
        out.own_speed = self.own_speed[points]
        out.speeds = self.speeds[:, points]
        return out

    def slope(self, given: np.ndarray, own: Any) -> Any:
        """How fast the system's probability of failing rises with that of
        the members, from its probabilities of working and of failing given
        each number of them not struck (``given``), and how fast it rises as
        members fail on their own (``own``)."""
        total, m = own * self.own_speed, self.size
        for n in range(m if self.exclusive else 1, m + 1):
            # So many are not struck, and a cause strikes ``more`` of them.
            chance = 1.0 if self.exclusive else self.chances[n]
            for more in range(1, n + 1):
                # It fails ``others`` too, that were struck before.
                sets = [
                    float(comb(n, more) * comb(m - n, others))
                    for others in range(m - n + 1)
                ]
                speed = sets @ self.speeds[more : more + m - n + 1]
                total = total + chance * speed * gained(
                    tuple(given[:, n]), tuple(given[:, n - more])
                )
        return total


def spared(group, Q, R) -> Numbers:
    """A group's members (see ``Numbers``) at their probabilities of failing
    ``Q`` and of working ``R``."""
    if not of_one_cause(group):
        return Tally(group, Q, R)
    fails, works, shocks = group.model._split(group.members, Q, R)
    chances = np.zeros((len(group.members) + 1, len(Q)))
    chances[-1] = group.model._no_shock(group.members, Q, R)
    for struck, chance in shocks:
        chances[len(group.members) - len(struck)] += chance
    return Numbers(group.members, chances, Leaf(works, fails))


class OneCause:
    """A group with one shared cause at most, that of all of it, at given
    points: what the cause (``cause``) and each member on its own (``leaf``)
    do."""

    def __init__(self, group, Q, R):
        model, shares = group.model, group.model._shares(len(group.members))
        self.cause, self.leaf = (
            _strikes(model._clear(shares[k], Q, R)) for k in (-1, 1)
        )
        #: How fast the cause strikes, and a member fails on its own, as the
        #: members' probability of failing rises.
        self.cause_speed, self.own_speed = (
            model._rate_of(shares[k], Q, R) * leaf.works
            for k, leaf in ((-1, self.cause), (1, self.leaf))
        )

    def at(self, points) -> "OneCause":
        """The group at some of its points (an index of them)."""
        out = copy.copy(self)
        out.cause, out.leaf = _at(self.cause, points), _at(self.leaf, points)
        out.cause_speed = self.cause_speed[points]
        out.own_speed = self.own_speed[points]
        return out

    def slope(self, given: Any, own: Any) -> Any:
        """How fast the system's probability of failing rises with that of
        the members, from how fast it does as the cause strikes (``given``) and
        as members fail on their own (``own``)."""
        return given * self.cause_speed + own * self.own_speed


def of_one_cause(group) -> bool:
    """Whether a group has one shared cause at most, that of all of it."""
    return not any(group.model._shares(len(group.members))[2:-1])


def _strikes(clear: np.ndarray) -> Leaf:
    """What a cause does, from the logarithm of the chance that it has not
    struck."""
    return Leaf(np.exp(clear), -np.expm1(clear))


def _at(leaf: Leaf, at) -> Leaf:
    """A leaf at some of its points."""
    return Leaf(*(x if np.ndim(x) == 0 else x[at] for x in leaf))


@dataclass(frozen=True)
class Seen:
    """A member found to work (``up``) or to have failed, where a node that is
    held so is given as True or False: what struck it, or did not, is then
    what its group's others go by."""

    up: bool


# -- the structure, its leaves decided in turn -----------------------------


class Layers:
    """The functions ``roots`` of ``diagrams`` (an ``OrderedBDD`` whose
    variable ``i`` is the ``i``-th leaf decided, true where it works), every
    leaf decided in turn on every path. ``group_of`` gives the group that each
    leaf is counted in (None for one in none)."""

    def __init__(
        self,
        diagrams: OrderedBDD,
        roots: Sequence[int],
        group_of: Sequence[Optional[int]],
        most: float = float("inf"),
    ):
        self.group_of = list(group_of)
        # The groups open at each leaf (from it on), and how many of the
        # group's members are still to be decided there.
        self.left: List[int] = []
        self.open: List[Tuple[int, ...]] = [()]
        left: Dict[int, int] = {}
        for g in reversed(self.group_of):
            if g is not None:
                left[g] = left.get(g, 0) + 1
            self.left.append(0 if g is None else left[g])
            self.open.append(
                tuple(sorted(h for h, n in left.items() if n < self.size[h]))
            )
        self.left.reverse()
        self.open.reverse()
        #: For each leaf, the state each state goes to where it works, and
        #: where it has failed.
        self.turns: List[Tuple[np.ndarray, np.ndarray]] = []
        #: How many values there are at each point, and the most at one leaf.
        self.values = self.widest = 0
        states = list(roots)
        left = dict(self.size)
        for i, g in enumerate(self.group_of):
            here = {*self.open[i]} if g is None else {*self.open[i], g}
            rows = prod(left[h] + 1 for h in here)
            self.widest = max(self.widest, len(states) * rows)
            self.values += len(states) * rows
            if self.values > most:
                raise NotImplementedError(_TOO_LARGE)
            place: Dict[int, int] = {}
            turn = []
            for branch in (diagrams.high, diagrams.low):
                to = (branch[s] if diagrams.var[s] == i else s for s in states)
                turn.append([place.setdefault(s, len(place)) for s in to])
            self.turns.append((np.array(turn[0]), np.array(turn[1])))
            states = list(place)
            if g is not None:
                left[g] -= 1
        #: Whether the system works, in each state where all are decided.
        self.ends = np.array(states, dtype=float)

    @functools.cached_property
    def size(self) -> Dict[int, int]:
        """How many members each group has."""
        size: Dict[int, int] = {}
        for g in self.group_of:
            if g is not None:
                size[g] = size.get(g, 0) + 1
        return size

    def _split(self, i: int) -> Tuple[int, tuple]:
        """For a member decided ``i``-th: which axis its group's is, and along
        it, for each number of the members still to be decided that are not
        struck, the chance that this is one of them, and the row after it
        where it is and where it is not."""
        g, left = self.group_of[i], self.left[i]
        assert g is not None
        axis = sorted({*self.open[i + 1], g}).index(g)
        spared = [n / left for n in range(left + 1)]
        one = [max(n - 1, 0) for n in range(left + 1)]
        other = [min(n, left - 1) for n in range(left + 1)]
        return axis, (np.array(spared), one, other)

    def _first(self, i: int) -> bool:
        """Whether leaf ``i`` is the first of its group to be decided."""
        g = self.group_of[i]
        return g is not None and self.left[i] == self.size[g]

    def _after(self, i: int, values: np.ndarray) -> np.ndarray:
        """The values after leaf ``i`` with an axis for its group."""
        g = self.group_of[i]
        if g is None or g in self.open[i + 1]:
            return values
        return np.expand_dims(values, 2 + self._split(i)[0])

    def _branches(self, i: int, after: np.ndarray) -> list:
        """What becomes of each state (along the second axis) and each number
        of members not struck as leaf ``i`` is decided: for each way, its
        chance's place in ``Leaf``, the chance that a cause has not struck it,
        or has, and the values there."""
        up, down = self.turns[i]
        if self.group_of[i] is None:
            return [(0, 1.0, after[:, up]), (1, 1.0, after[:, down])]
        axis, (spared, one, other) = self._split(i)
        along = (-1,) + (1,) * (after.ndim - 3 - axis)
        out = []
        for struck, rows in enumerate((one, other)):
            share = (1.0 - spared if struck else spared).reshape(along)
            for j, states in enumerate((up, down)):
                values = np.take(after[:, states], rows, axis=2 + axis)
                out.append((2 * struck + j, share, values))
        return out

    def _settled(self, i: int, values, tallies) -> np.ndarray:
        """The values summed over the numbers of leaf ``i``'s group not
        struck, where it is the first of it."""
        if not self._first(i):
            return values
        axis = 2 + self._split(i)[0]
        chances = tallies[self.group_of[i]].chances
        shape = (len(chances),) + (1,) * (values.ndim - axis - 2) + (-1,)
        return (values * chances.reshape(shape)).sum(axis=axis)

    def _steps(self, leaves: Sequence[Leaf], tallies: dict):
        """The values after each leaf (see ``back``), the last first, each
        with what they are before the sum over its group's numbers."""
        values = np.array([self.ends, 1.0 - self.ends])[:, :, None]
        for i in range(len(self.turns) - 1, -1, -1):
            after, before = self._after(i, values), None
            for j, share, there in self._branches(i, after):
                chance = leaves[i][j]
                if np.ndim(chance) == 0 and chance == 0.0:
                    continue
                part = share * chance * there
                before = part if before is None else before + part
            if before is None:
                before = np.zeros((2, len(self.turns[i][0]), 1))
            yield i, after, before
            values = self._settled(i, before, tallies)
        yield -1, values, values

    def back(
        self, leaves: Sequence[Leaf], tallies: Dict[int, Tally], points: int
    ) -> np.ndarray:
        """The probabilities of working and of failing (rows) of each root, at
        each of ``points`` points: ``leaves`` in the order they are decided,
        and each group's ``Tally``."""
        step = max(1, CHUNK // max(1, self.widest))
        out = np.empty((2, len(self.turns[0][0]), points))
        for start in range(0, points, step):
            at = slice(start, start + step)
            for _, values, _ in self._steps(
                [_at(leaf, at) for leaf in leaves],
                {g: t.at(at) for g, t in tallies.items()},
            ):
                pass
            out[:, :, at] = values
        return out

    def slopes(
        self, leaves: Sequence[Leaf], tallies: Dict[int, Tally], points: int
    ) -> Tuple[np.ndarray, List[Any], Dict[int, np.ndarray]]:
        """The first root's probabilities of working and of failing; how fast
        the second rises with the probability of failing of each leaf (where
        no cause has struck it); and the two probabilities given each number
        of each group's members not struck.

        The steps of ``back`` are linear in the values after them: taken the
        other way, they give how much each value counts for in the result,
        the chance of coming to it."""
        step = max(1, CHUNK // max(1, 4 * self.values))
        if points > step:
            parts = [
                self.slopes(
                    [_at(leaf, at) for leaf in leaves],
                    {g: t.at(at) for g, t in tallies.items()},
                    min(points, at.stop) - at.start,
                )
                for at in (
                    slice(start, start + step)
                    for start in range(0, points, step)
                )
            ]
            return (
                np.concatenate([p[0] for p in parts], axis=-1),
                [
                    np.concatenate([p[1][i] for p in parts])
                    for i in range(len(leaves))
                ],
                {
                    g: np.concatenate([p[2][g] for p in parts], axis=-1)
                    for g in tallies
                },
            )
        kept = list(self._steps(leaves, tallies))
        works_and_fails = np.broadcast_to(kept.pop()[1][:, 0], (2, points))
        reach = np.zeros((1, len(self.turns[0][0]), 1))
        reach[0, 0] = 1.0
        rises: List[Any] = []
        given: Dict[int, np.ndarray] = {}
        for i, after, before in reversed(kept):
            g = self.group_of[i]
            if self._first(i):
                axis = 2 + self._split(i)[0]
                chances = tallies[g].chances
                reach = np.expand_dims(reach, axis)
                over = tuple(a for a in range(1, before.ndim - 1) if a != axis)
                given[g] = np.broadcast_to(
                    (before * reach).sum(axis=over),
                    (2, len(chances), points),
                )
                reach = reach * chances.reshape(
                    (len(chances),) + (1,) * (before.ndim - axis - 2) + (-1,)
                )
            branches = self._branches(i, after)
            (_, share, up), (_, _, down) = branches[:2]
            rise = reach[0] * share * gained(tuple(up), tuple(down))
            rises.append(
                np.broadcast_to(
                    rise.sum(axis=tuple(range(rise.ndim - 1))), (points,)
                )
            )
            reach = self._onward(i, reach, leaves[i], after.shape)
        return works_and_fails, rises, given

    def _onward(self, i: int, reach, leaf: Leaf, shape) -> np.ndarray:
        """The chance of coming to each state, and number of members still to
        be decided that are not struck, after leaf ``i``, from that of each
        before it: the steps of ``_steps`` the other way."""
        states = self.turns[i]
        rows: tuple = (None, None)
        shares: tuple = (1.0, 1.0)
        if self.group_of[i] is not None:
            axis, (spared, one, other) = self._split(i)
            rows = (one, other)
            along = (-1,) + (1,) * (len(shape) - 3 - axis)
            shares = tuple(x.reshape(along) for x in (spared, 1.0 - spared))
        points = max(reach.shape[-1], *(np.size(chance) for chance in leaf))
        out = np.zeros((1, *shape[1:-1], points))
        for struck, (to, share) in enumerate(zip(rows, shares)):
            for j in (0, 1):
                chance = leaf[2 * struck + j]
                if to is None and struck:
                    continue
                if np.ndim(chance) == 0 and chance == 0.0:
                    continue
                part = np.broadcast_to(
                    reach * share * chance, (*reach.shape[:-1], points)
                )
                if to is None:
                    np.add.at(out[0], states[j], part[0])
                    continue
                # Each row of the group's axis goes to one of the next's.
                moved = np.zeros(
                    (len(part[0]), *shape[2:-1], points), dtype=float
                )
                np.add.at(
                    np.moveaxis(moved, 1 + axis, 0),
                    to,
                    np.moveaxis(part[0], 1 + axis, 0),
                )
                np.add.at(out[0], states[j], moved)
        if self.group_of[i] is not None and i + 1 <= len(self.turns):
            g = self.group_of[i]
            if g not in self.open[i + 1]:
                out = out.sum(axis=2 + axis)
        return out


# -- an owner's groups, counted --------------------------------------------


@dataclass(frozen=True)
class Member:
    """A leaf: a member of a common-cause group."""

    node: Hashable


@dataclass(frozen=True)
class Cause:
    """A leaf: the one shared cause of a group, which works where it has not
    struck."""

    group: int


class Counted:
    """A part of a structure (``owner``, a term of ``conditioned``, or its
    core) whose common-cause groups ``groups`` are counted: its ``leaves`` in
    the order they are decided, and the ``layers`` that decide them. A leaf is
    a ``Member``, the ``Cause`` of a group of ``one_cause``, or the position
    of a largest term that holds no member. A group of an owner within the
    part, whose members the part's own may be among, is one of them too.
    Refused (``NotImplementedError``) where that takes more than ``MOST_NODES``
    or ``MOST_VALUES``, or a group is not to be (``conditioned.countable``).

    The layers' first root is whether the part works. With ``cut_sets``, those
    after it are, for each of the leaves ``critical`` (a member, or a term),
    whether every other leaf of some minimal cut set of the part that holds it
    has failed: and it too, where it is a member."""

    def __init__(
        self,
        conditioned,
        owner: int,
        groups: Dict[int, tuple],
        one_cause: frozenset,
        cut_sets: bool = False,
    ):
        self.conditioned, self.owner = conditioned, owner
        self.terms = self._opened(groups)
        #: The groups counted.
        self.groups = sorted(groups)
        if not conditioned.countable.issuperset(self.groups):
            raise NotImplementedError(_TOLD_APART)
        group_of = {Member(m): g for g in self.groups for m in groups[g]}
        leaves = self._in_order(group_of)
        # A member in no path set still tells of what has struck its group.
        leaves += [x for x in group_of if x not in set(leaves)]
        most = MOST_VALUES
        for order in orders(leaves, group_of, one_cause):
            try:
                roots, critical, layers = self._laid(
                    order, group_of, one_cause, cut_sets, most
                )
            except NotImplementedError:
                continue
            most = layers.values - 1
            self.leaves, self.critical, self.layers = order, critical, layers
        if most == MOST_VALUES:
            raise NotImplementedError(_TOO_LARGE)
        #: The leaves that are terms.
        self.parts = [x for x in self.leaves if isinstance(x, int)]

    def _laid(self, order, group_of, one_cause, cut_sets: bool, most: int):
        """The part's layers (see ``Counted``) with its leaves in ``order``,
        and the leaves with failed cut sets among their roots."""
        d = OrderedBDD(MOST_NODES, _TOO_LARGE)
        place = {leaf: i for i, leaf in enumerate(order)}
        roots, critical = [self._built(d, order)], []
        if cut_sets:
            variables, closures = critical_closures(d, roots[0])
            critical = [order[i] for i in variables]
            for i, f in zip(variables, closures):
                if isinstance(order[i], Member):
                    f = d.ite(d.node(i, FALSE, TRUE), FALSE, f)
                roots.append(f)
        for g in one_cause.intersection(self.groups):
            # Where its cause strikes, every member of the group has failed.
            cause = d.node(place[Cause(g)], FALSE, TRUE)
            members = {place[x] for x, of in group_of.items() if of == g}
            failed = d.restricted(roots, members, False)
            roots = [d.ite(cause, f, h) for f, h in zip(roots, failed)]
        counted = [
            None if g in one_cause else g for g in map(group_of.get, order)
        ]
        return roots, critical, Layers(d, roots, counted, most)

    def _opened(self, groups: Dict[int, tuple]) -> List[int]:
        """The terms under the owner that hold members of ``groups``, children
        first, with the groups of the owners among them added to those."""
        c = self.conditioned
        while True:
            members = frozenset().union(*groups.values())
            opened = [
                i
                for i in self._within()
                if c.terms[i][0] != NODE and c.below[i] & members
            ]
            more = {
                g: c.groups[g]
                for i in opened
                for g in c.owned.get(i, ())
                if g not in groups
            }
            if not more:
                return opened
            groups.update(more)

    def _within(self) -> List[int]:
        """The terms of the part, children first."""
        c = self.conditioned
        if self.owner < 0:
            return list(range(len(c.terms)))
        inside, left = [], [self.owner]
        while left:
            i = left.pop()
            inside.append(i)
            if c.terms[i][0] != NODE:
                left.extend(c.terms[i][1])
        return sorted(inside)

    def _in_order(self, group_of) -> List[Any]:
        """The leaves as they come in the structure."""
        c, opened = self.conditioned, set(self.terms)
        if self.owner >= 0:
            left = [self.owner]
        else:
            left = pivots_in_turn(c.decomposition.core_plan())[::-1]
        out: List[Any] = []
        while left:
            i = left.pop()
            member = Member(c.terms[i][1]) if c.terms[i][0] == NODE else None
            if i in opened:
                left.extend(reversed(c.terms[i][1]))
            else:
                out.append(member if member in group_of else i)
        return out

    def _built(self, d: OrderedBDD, order: Sequence[Any]) -> int:
        """The part's diagram in ``d``, the ``i``-th leaf of ``order`` its
        variable ``i``."""
        c = self.conditioned
        made = {
            (
                c.position.get(leaf.node) if isinstance(leaf, Member) else leaf
            ): d.node(i, FALSE, TRUE)
            for i, leaf in enumerate(order)
        }
        for i in self.terms:
            kind, children, *k = c.terms[i]
            # The last decided first: so each joins what it comes before.
            parts = sorted(
                (made[j] for j in children),
                key=d.var.__getitem__,
                reverse=True,
            )
            if kind == SERIES:
                made[i] = d.conjunction(parts)
            elif kind == PARALLEL:
                made[i] = d.disjunction(parts)
            else:
                made[i] = d.at_least(parts[::-1], k[0])
        if self.owner >= 0:
            return made[self.owner]
        steps, root = c.decomposition.core_plan()
        slots = [FALSE, TRUE]
        for pivot, active, inactive in steps:
            slots.append(d.ite(made[pivot], slots[active], slots[inactive]))
        return slots[root]


_TOO_LARGE = "Too large to count the members of its common-cause groups."
_TOLD_APART = "The members of a common-cause group are to be told apart."


def orders(
    leaves: Sequence[Any], group_of: Dict[Any, int], one_cause: frozenset
) -> list:
    """Orders to decide the leaves in, given as they come in the structure:
    so; and with each member followed by the others of its group, where that
    has so many members at most, for each size there is. The ``Cause`` of each
    group of ``one_cause`` comes before its first member."""
    groups: Dict[int, list] = {}
    for leaf in leaves:
        if leaf in group_of:
            groups.setdefault(group_of[leaf], []).append(leaf)
    out: list = []
    for most in [0, *sorted({len(members) for members in groups.values()})]:
        order: Dict[Any, None] = {}
        for leaf in leaves:
            g = group_of.get(leaf)
            if g is not None and g in one_cause:
                order.setdefault(Cause(g))
            if g is not None and len(groups[g]) <= most:
                order.update(dict.fromkeys(groups[g]))
            order.setdefault(leaf)
        if list(order) not in out:
            out.append(list(order))
    return out
