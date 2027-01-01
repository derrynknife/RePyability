"""The exact distribution of a system's capacity: how much it can deliver.

Each component has a capacity, the throughput it passes while it works; a
failed component passes nothing, and a component given no capacity limits
nothing (it passes whatever reaches it while it works). The system's
capacity is the most that can flow from the input to the output through
the working components, each passing at most its capacity: the diagram's
maximum flow. The edges carry any amount, so a series chain passes the
least of its members' capacities, and a parallel group the sum of theirs.
A k-out-of-n node keeps its meaning: it passes flow only while at least k
of its inputs are reached, as in the reliability analysis. So the system's
capacity is positive exactly when the system works.

The distribution is worked out on the diagram as the exact engine reduces
it (``modular.py``). A module's distribution has a closed form in its
members' -- the least of independent capacities for a series chain, their
sum for a parallel group, their sum while at least k work for a k-out-of-n
group -- which is the universal generating function of multi-state
systems. What is left (the core, e.g. a bridge) is worked out by
conditioning on its terms' capacities one at a time, in topological order.
By the max-flow min-cut theorem the flow there is the least total capacity
of a cut, so all that need be carried from one term to the next is the
running total of each cut not yet complete, the least complete total, and
whether each term still feeding one to come was reached. States that agree
on those are merged, so each distinct sub-problem is solved once.

The members of a common-cause group are not independent, but how many of them
its shared causes have spared is all there is to know (``Spared``): any so many
are as likely as any other. So each level is carried with the number of each
group's members that it was reached with spared, and takes the chance of that
number once every member of the group is in (``_Counting``): in the smallest
module that holds them, or in the core.

A distribution is a pair of arrays: its levels, distinct and increasing,
and their probabilities, one row per level and one column per evaluation
(e.g. per time). Every probability is a sum of products of the components'
probabilities of working and of failing, with no differences, so each is
as precise as those it is built from, however close to 0 or 1. Levels are
rounded to 12 significant digits, so that totals that differ only by
rounding (``0.1 + 0.2`` and ``0.3``) are one level.
"""

import functools
import math
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    Hashable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from repyability.rbd.modular import (
    _SOURCE,
    KOON,
    NODE,
    PARALLEL,
    SERIES,
    FlowGraph,
)
from repyability.utils.checks import is_number

Distribution = Tuple[np.ndarray, np.ndarray]


class Part(NamedTuple):
    """A term's distribution, and with each level how many of the members of
    each common-cause group not yet all in are spared (``codes``, see
    ``_Counting``): a level is there once for each."""

    levels: np.ndarray
    codes: np.ndarray
    probabilities: np.ndarray


#: The state of the conditioning once some cut is known to carry nothing:
#: the capacity is then 0 whatever the rest.
_NOTHING = ("nothing",)


@functools.lru_cache(maxsize=1 << 16)
def tidy(value: float) -> float:
    """``value`` rounded to 12 significant digits (0 and infinity as
    they are), as a plain float: one of numpy's that is asked first would be
    given for every equal one after it."""
    value = float(value)
    if value == 0.0 or not math.isfinite(value):
        return value
    return round(value, 11 - math.floor(math.log10(abs(value))))


def is_distribution(model) -> bool:
    """Whether a component's model is the probability of each level it can
    be at, ``{level: probability}`` (a component's spec is a dict too, by
    names)."""
    return (
        isinstance(model, Mapping)
        and bool(model)
        and all(is_number(level) for level in model)
    )


def checked_distribution(what: str, model: Mapping) -> Dict[float, float]:
    """The probability of each level of ``what`` (a component, as a message
    names it), checked: levels of at least 0, failed, the highest first, and
    probabilities that add up to 1."""
    out: Dict[float, float] = {}
    for level, chance in model.items():
        if not float(level) >= 0.0:
            raise ValueError(
                f"{what}: a level must be 0 (failed) or more, got {level!r}."
            )
        if not is_number(chance) or not 0.0 <= float(chance) <= 1.0:
            raise ValueError(
                f"{what}: the probability of level {level!r} must be a "
                f"number in [0, 1], got {chance!r}."
            )
        out[float(level)] = float(chance)
    total = math.fsum(out.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(
            f"{what}: the probabilities of its levels must add up to 1 (they "
            f"are all the levels it can be at), got {total!r}."
        )
    return {level: out[level] / total for level in sorted(out, reverse=True)}


def merged(levels: np.ndarray, probabilities: np.ndarray) -> Distribution:
    """The distribution that puts ``probabilities`` (one row per entry of
    ``levels``) on ``levels``: equal levels (once tidied) merged, in
    increasing order, and levels that no evaluation can reach left out."""
    levels = np.ravel(levels)
    out = _gathered(levels, np.zeros(len(levels), np.int64), probabilities)
    return out.levels, out.probabilities


def _gathered(
    levels: np.ndarray, codes: np.ndarray, probabilities: np.ndarray
) -> Part:
    """``merged``, of levels each with its code: those equal in both."""
    levels, which = np.unique(np.ravel(levels), return_inverse=True)
    tidied = np.array([tidy(v) for v in levels], dtype=float)[which]
    codes = np.ravel(codes)
    # Each level's rows summed together after one stable sort (#246), as
    # ``np.add.at`` sums them but faster: equal to it up to rounding (a
    # level's later rows are added up before its first), and none when no
    # level is given.
    order = np.lexsort((tidied, codes))
    tidied, codes = tidied[order], codes[order]
    new = (tidied[1:] != tidied[:-1]) | (codes[1:] != codes[:-1])
    first = np.flatnonzero(np.append(len(order) > 0, new))
    out = np.add.reduceat(probabilities[order], first, axis=0)
    reachable = np.any(out != 0.0, axis=1)
    if not reachable.all():
        first, out = first[reachable], out[reachable]
    return Part(tidied[first], codes[first], out)


def binary(
    capacity: float, works: np.ndarray, fails: np.ndarray
) -> Distribution:
    """A component that carries ``capacity`` while it works (with
    probabilities ``works``) and nothing once it has failed (``fails``)."""
    return merged(
        np.array([0.0, capacity]),
        np.vstack([np.ravel(fails), np.ravel(works)]),
    )


def node_distribution(
    capacity, works: np.ndarray, fails: np.ndarray
) -> Distribution:
    """A node's distribution from its capacity entry: a number, which it
    carries while it works, or a dict of the levels it works at and their
    probabilities given that it works."""
    if not isinstance(capacity, dict):
        return binary(capacity, works, fails)
    works = np.ravel(works)
    shares = np.array(list(capacity.values()), dtype=float)
    return merged(
        np.array([0.0] + list(capacity), dtype=float),
        np.vstack([np.ravel(fails), shares[:, None] * works[None, :]]),
    )


def working(distribution: Distribution) -> Distribution:
    """``distribution`` given that the node works: its levels above 0, in
    proportion. Where it cannot work at all, its highest level."""
    levels, probabilities = distribution
    up = levels > 0.0
    if not up.any():
        raise ValueError("A node that can never work cannot be forced to.")
    levels, probabilities = levels[up], probabilities[up]
    total = probabilities.sum(axis=0)
    top = np.zeros_like(probabilities)
    top[-1] = 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        given = np.where(total > 0.0, probabilities / total, top)
    return levels, given


def combine(a: Part, b: Part, how: Callable, shared: int = 0) -> Part:
    """The distribution of ``how(x, y)`` for ``x`` and ``y`` distributed as
    ``a`` and ``b``, independent given how many of each common-cause group's
    members are spared. ``shared`` are the bits of the codes that the two must
    have alike (``_Counting.shared``)."""
    # Each of a's with those of b's that have these bits, which come one after
    # another once b's are put in order of them.
    bits = b.codes & shared
    order = np.argsort(bits, kind="stable")
    first, end = (
        np.searchsorted(bits[order], a.codes & shared, side)
        for side in ("left", "right")
    )
    count = end - first
    i = np.repeat(np.arange(len(a.codes)), count)
    j = order[np.arange(len(i)) - np.repeat(np.cumsum(count) - end, count)]
    return _gathered(
        how(a.levels[i], b.levels[j]),
        a.codes[i] + (b.codes[j] & ~shared),
        a.probabilities[i] * b.probabilities[j],
    )


def _koon(members: List[Part], k: int, shared: Sequence[int]) -> Part:
    """A k-out-of-n group's distribution: the sum of its members'
    capacities while at least ``k`` of them work, and 0 otherwise. ``shared``
    is ``combine``'s for each member after those before it."""
    size = members[0].probabilities.shape[1]
    nothing = Part(np.zeros(1), np.zeros(1, np.int64), np.ones((1, size)))
    # How many members work so far (up to k), and the distribution of
    # their total.
    totals: Dict[int, Part] = {0: nothing}
    for member, alike in zip(members, shared):
        up = member.levels > 0.0
        ways = [
            (works, Part(*(of[chosen] for of in member)))
            for works, chosen in enumerate((~up, up))
            if chosen.any()
        ]
        updated: Dict[int, List[Part]] = {}
        for count, total in totals.items():
            for works, its in ways:
                updated.setdefault(min(count + works, k), []).append(
                    combine(total, its, np.add, alike)
                )
        totals = {at: _together(parts) for at, parts in updated.items()}
    return _together(
        [
            (
                part
                if count == k
                else part._replace(levels=np.zeros_like(part.levels))
            )
            for count, part in sorted(totals.items())
        ]
    )


def _together(parts: Sequence[Part]) -> Part:
    """The distribution of whichever of ``parts`` holds."""
    if len(parts) == 1:
        return parts[0]
    return _gathered(*(np.concatenate(of) for of in zip(*parts)))


class Spared:
    """A common-cause group: its ``members``, and ``chances``, the chance that
    its shared causes strike all but just 0, 1, ... of them (a row each, a
    column each evaluation), any so many as likely as any other. A member
    struck carries nothing; one spared has its own distribution, independent
    of the others'. ``together`` says that they strike all or none."""

    def __init__(
        self,
        members: Collection[Hashable],
        chances: np.ndarray,
        together: bool = False,
    ):
        self.members = tuple(members)
        self.together = together
        size = len(self.members)
        each = np.array(
            [row / math.comb(size, n) for n, row in enumerate(chances)]
        )
        #: By how many members are in, a row for each number ``n`` of them:
        #: the chance that ``n`` given ones of these are spared and the others
        #: struck, whatever becomes of those that are not in.
        self.given = [each]
        for _ in self.members:
            self.given.insert(0, self.given[0][:-1] + self.given[0][1:])


#: The most combinations of how many members of each common-cause group are
#: spared that the capacity is worked out for, all its steps together: past it
#: a diagram is refused (``_Counting``).
MOST_NUMBERS = 1 << 23


class _Counting:
    """How many of the members of each common-cause group are spared, carried
    with a level as one number, its *code*: some of its bits are each group's
    (from ``low``, as many as ``ones`` has), groups in modules apart sharing
    theirs. A group's are cleared once all of its members that are drawn are
    in, for its chance (``after``). Of a group whose causes strike all or none
    (``Spared.together``), the one bit says whether they are spared."""

    def __init__(self, flow: FlowGraph, groups: Sequence[Spared]):
        self.groups = list(groups)
        self.group_of = {
            member: g
            for g, group in enumerate(self.groups)
            for member in group.members
        }
        self.terms = _terms_of(flow)
        drawn: Dict[int, set] = {}
        for i in self.terms:
            kind, of = flow.terms[i][:2]
            if kind == NODE and of in self.group_of:
                drawn.setdefault(self.group_of[of], set()).add(of)
        self.drawn = {g: len(members) for g, members in drawn.items()}
        # How many members of each group are in each term, but for a group
        # that is all in a smaller one; and the term, if any, that is the
        # smallest to hold all of each.
        self.seen: Dict[int, Dict[int, int]] = {}
        places: Dict[int, int] = {}
        work = 0
        for i in self.terms:
            term = flow.terms[i]
            kind, of = term[:2]
            if kind != NODE:
                self.seen[i] = added(self.still_open(c) for c in of)
                work += self._combinations(of, term[2] if kind == KOON else 1)
            elif of in self.group_of:
                self.seen[i] = {self.group_of[of]: 1}
            else:
                self.seen[i] = {}
            for g, count in self.seen[i].items():
                if count == self.drawn[g]:
                    places.setdefault(g, i)
        work += self._combinations(flow.vertices, 1)
        if work > MOST_NUMBERS:
            among = [
                list(group.members)
                for g, group in enumerate(self.groups)
                if self.drawn.get(g, 0) > 1
            ]
            raise NotImplementedError(
                f"The common-cause groups {among} are too large together for "
                "the capacity to be worked out: it takes how many members of "
                f"each are spared, {work:,} combinations, more than "
                f"{MOST_NUMBERS:,} (repyability.rbd.capacity.MOST_NUMBERS). "
                "Leave out the groups that matter least, or work out the "
                "capacity of the diagram's parts."
            )
        self.ones = {
            g: 1 if self.groups[g].together else (1 << n.bit_length()) - 1
            for g, n in self.drawn.items()
        }
        self.low: Dict[int, int] = {}
        above = self._laid([g for g in self.drawn if g not in places], 0)
        start = dict.fromkeys(flow.vertices, above)
        for i in reversed(self.terms):
            here = [g for g, place in places.items() if place == i]
            within = self._laid(here, start[i])
            if flow.terms[i][0] != NODE:
                start.update(dict.fromkeys(flow.terms[i][1], within))

    def still_open(self, i: int) -> Dict[int, int]:
        """How many members are in a term of each group that is not all in."""
        return {g: n for g, n in self.seen[i].items() if n < self.drawn[g]}

    def _laid(self, groups: Collection[int], low: int) -> int:
        """Give ``groups`` their bits from ``low`` on: where the next are."""
        for g in groups:
            self.low[g] = low
            low += self.ones[g].bit_length()
        return low

    def _before(self, terms: Sequence[int]) -> List[Dict[int, int]]:
        """How many members of each group are in by each of ``terms``, taken
        one after another (``still_open`` ones alone)."""
        out: List[Dict[int, int]] = [{}]
        for i in terms:
            out.append(added([out[-1], self.still_open(i)]))
        return out[:-1]

    def _combinations(self, terms: Sequence[int], k: int) -> int:
        """How many combinations of numbers spared meet as ``terms`` are taken
        one after another, ``k`` of them counted at most."""
        total = 0
        for place, (before, i) in enumerate(zip(self._before(terms), terms)):
            its, each = self.still_open(i), min(place + 1, k)
            for g in {**before, **its}:
                each *= (
                    2
                    if self.groups[g].together
                    else (before.get(g, 0) + 1) * (its.get(g, 0) + 1)
                )
            total += each
        return total

    def shared(self, terms: Sequence[int]) -> List[int]:
        """For each of ``terms``, taken one after another, the bits that its
        codes have alike with those before it: of the groups spared together
        that both have members of."""
        return [
            sum(
                1 << self.low[g]
                for g in self.still_open(i)
                if g in before and self.groups[g].together
            )
            for before, i in zip(self._before(terms), terms)
        ]

    def member(self, name: Hashable, distribution: Distribution) -> Part:
        """A component's distribution: where it is in a group, its own while
        it is spared, and nothing once it is struck."""
        levels, rows = distribution
        g = self.group_of.get(name)
        if g is None:
            return Part(levels, np.zeros(len(levels), np.int64), rows)
        return _gathered(
            np.append(levels, 0.0),
            np.append(np.full(len(levels), 1 << self.low[g]), 0),
            np.vstack([rows, np.ones((1, rows.shape[1]))]),
        )

    def after(
        self, codes: np.ndarray, seen: Mapping[int, int], all_in: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
        """``codes`` once ``seen`` members of each group are in, less the
        groups that are then all in (or every one, ``all_in``: what comes no
        longer matters); the chances to take for these, if there are any; and
        which of the codes can be."""
        chances = None
        can_be = np.ones(len(codes), bool)
        for g, count in seen.items():
            spared = codes >> self.low[g] & self.ones[g]
            if self.groups[g].together:
                spared = spared * count
            given = self.groups[g].given[count][spared]
            can_be &= given.any(axis=1)
            if all_in or count == self.drawn[g]:
                codes = codes & ~(self.ones[g] << self.low[g])
                chances = given if chances is None else chances * given
        return codes, chances, can_be

    def after_one(
        self, code: int, seen: Mapping[int, int], all_in: bool = False
    ) -> Tuple[int, Any]:
        """``after`` of one code: what is left of it, and the chance to take
        (0 where it cannot be, None for nothing to take)."""
        codes, chances, (can_be,) = self.after(np.array([code]), seen, all_in)
        if not can_be:
            return code, np.zeros(1)
        return int(codes[0]), None if chances is None else chances[0]

    def settled(self, part: Part, seen: Mapping[int, int]) -> Part:
        """``part`` with the chances of the groups that are all in taken."""
        if not seen:
            return part
        codes, chances, can_be = self.after(part.codes, seen)
        rows = part.probabilities
        if chances is not None:
            rows = rows * chances
        return _gathered(part.levels[can_be], codes[can_be], rows[can_be])


def require_few(flow: FlowGraph, groups) -> None:
    """Refuse a diagram whose common-cause ``groups`` (each one's members, and
    whether its causes strike all or none of them) are too large together for
    its capacity."""
    _Counting(
        flow,
        [
            Spared(members, np.ones((len(members) + 1, 1)), together)
            for members, together in groups
        ],
    )


def added(counts) -> Dict[int, int]:
    """The sum of ``counts`` by their keys."""
    out: Dict[int, int] = {}
    for each in counts:
        for key, value in each.items():
            out[key] = out.get(key, 0) + value
    return out


def _terms_of(flow: FlowGraph) -> List[int]:
    """The terms that the reduced diagram's vertices are built from, members
    before modules."""
    needed = set()
    stack = list(flow.vertices)
    while stack:
        i = stack.pop()
        if i not in needed:
            needed.add(i)
            if flow.terms[i][0] != NODE:
                stack.extend(flow.terms[i][1])
    # Each module comes after its members in the reduction's list.
    return sorted(needed)


def _term_distributions(
    flow: FlowGraph,
    component: Callable[[Hashable], Distribution],
    counting: _Counting,
) -> Dict[int, Part]:
    """The distribution of every term the reduced diagram's vertices are
    built from."""
    out: Dict[int, Part] = {}
    for i in counting.terms:
        term = flow.terms[i]
        kind = term[0]
        if kind == NODE:
            value = counting.member(term[1], component(term[1]))
        elif kind == KOON:
            value = _koon(
                [out[c] for c in term[1]], term[2], counting.shared(term[1])
            )
        else:
            assert kind in (SERIES, PARALLEL)
            how = np.minimum if kind == SERIES else np.add
            value = out[term[1][0]]
            alike = counting.shared(term[1])
            for member, shared in zip(term[1][1:], alike[1:]):
                value = combine(value, out[member], how, shared)
        out[i] = counting.settled(value, counting.seen[i])
    return out


class _Step:
    """What conditioning on one vertex of the reduced diagram does to the
    carried state, worked out once from the structure alone."""

    def __init__(self):
        self.variable: Hashable = None
        # Where the capacity of the vertex's component is carried, if
        # another appearance of it came first (a repeated node); and for
        # each capacity carried on, where it was carried before (None for
        # this vertex's own).
        self.known: Optional[int] = None
        self.pending: tuple = ()
        # Whether the input feeds the vertex, where its other
        # predecessors' reach is carried, and its k; where each reach
        # carried on was carried before (the vertex's own is added last),
        # and whose they are.
        self.from_input = False
        self.pred_slots: tuple = ()
        self.k = 1
        self.reach_kept: tuple = ()
        self.reach: tuple = ()
        # The cuts: each open one after the step, as (where its total was
        # carried, or None if it opens here; whether the vertex is in it),
        # and where the totals of the cuts it completes were carried.
        self.carry: tuple = ()
        self.complete: tuple = ()


def _plan(flow: FlowGraph, gated: bool) -> List[_Step]:
    """The steps of the conditioning over the reduced diagram's vertices."""
    vertices = flow.vertices
    position = {v: i for i, v in enumerate(vertices)}
    end = len(vertices)
    variables = [
        ("node", flow.terms[v][1]) if flow.terms[v][0] == NODE else ("term", v)
        for v in vertices
    ]
    last_appearance: Dict[Hashable, int] = {}
    for i, variable in enumerate(variables):
        last_appearance[variable] = i
    # A vertex's reach is needed until its last successor.
    last_use = {v: -1 for v in vertices}
    for v, preds in zip(vertices, flow.preds):
        for u in preds:
            if u != _SOURCE:
                last_use[u] = max(last_use[u], position[v])
    for u in flow.sink_preds:
        if u != _SOURCE:
            last_use[u] = end
    cuts = flow.cuts()
    first = [position[cut[0]] for cut in cuts]
    last = [position[cut[-1]] for cut in cuts]
    containing: Dict[int, list] = {i: [] for i in range(end)}
    for c, cut in enumerate(cuts):
        for v in cut:
            containing[position[v]].append(c)

    steps = []
    pending: tuple = ()
    reach: tuple = ()
    open_cuts: tuple = ()
    for i, v in enumerate(vertices):
        step = _Step()
        variable = step.variable = variables[i]
        if variable in pending:
            step.known = pending.index(variable)
        after = [p for p in pending if last_appearance[p] > i]
        if variable not in pending and last_appearance[variable] > i:
            after.append(variable)
        step.pending = tuple(
            pending.index(p) if p in pending else None for p in after
        )
        pending = tuple(after)
        if gated:
            preds = flow.preds[i]
            step.from_input = _SOURCE in preds
            step.pred_slots = tuple(
                reach.index(u) for u in preds if u != _SOURCE
            )
            step.k = flow.k[i]
            kept = [u for u in reach if last_use[u] > i]
            step.reach_kept = tuple(reach.index(u) for u in kept)
            reach = step.reach = tuple(kept) + (v,)
        mine = set(containing[i])
        slot = {c: j for j, c in enumerate(open_cuts)}
        stays = [c for c in open_cuts if last[c] > i] + [
            c for c in sorted(mine) if first[c] == i and last[c] > i
        ]
        step.carry = tuple((slot.get(c), c in mine) for c in stays)
        step.complete = tuple(
            slot.get(c) for c in sorted(mine) if last[c] == i
        )
        open_cuts = tuple(stays)
        steps.append(step)
    return steps


def system_distribution(
    flow: FlowGraph,
    component: Callable[[Hashable], Distribution],
    size: int,
    groups: Sequence[Spared] = (),
) -> Distribution:
    """The exact distribution of the capacity of the system whose reduced
    diagram is ``flow``, given each component's distribution (see the
    module docstring), that of a member of one of the common-cause ``groups``
    given that it is spared. ``size`` is the number of evaluations
    (columns)."""
    counting = _Counting(flow, groups)
    terms = _term_distributions(flow, component, counting)
    gated = flow.sink_k > 1 or any(k > 1 for k in flow.k)
    steps = _plan(flow, gated)
    # A state: whether each vertex still feeding one to come was reached,
    # the capacities of the components still to appear again, each open
    # cut's running total, the least complete total, and how many of each
    # common-cause group's members are spared, as one number.
    states: Dict[tuple, np.ndarray] = {
        ((), (), (), math.inf, 0): np.ones(size)
    }
    seen: Dict[int, int] = {}
    alike = counting.shared(flow.vertices)
    for step, v, shared in zip(steps, flow.vertices, alike):
        levels, codes, chances = terms[v]
        entries = list(zip(levels.tolist(), codes.tolist(), chances))
        if step.known is None:
            seen = added([seen, counting.still_open(v)])
        after = functools.lru_cache(maxsize=None)(
            functools.partial(counting.after_one, seen=seen)
        )
        updated: Dict[tuple, np.ndarray] = {}
        for state, probability in states.items():
            if state is _NOTHING:
                _add(updated, _NOTHING, probability)
                continue
            reach, known, totals, least, code = state
            if step.known is None:
                choices = [
                    (level, code + (its & ~shared), probability * chance)
                    for level, its, chance in entries
                    if not (code ^ its) & shared
                ]
            else:
                choices = [(known[step.known], code, probability)]
            for level, spared, p in choices:
                reached = level > 0.0
                if gated and reached:
                    fed = step.from_input + sum(
                        reach[j] for j in step.pred_slots
                    )
                    reached = fed >= step.k
                flowing = level if reached else 0.0
                new_least = least
                for j in step.complete:
                    total = tidy((0.0 if j is None else totals[j]) + flowing)
                    if total < new_least:
                        new_least = total
                if new_least == 0.0:
                    chance = after(spared, all_in=True)[1]
                    _add(
                        updated, _NOTHING, p if chance is None else p * chance
                    )
                    continue
                spared, chance = after(spared)
                if chance is not None:
                    p = p * chance
                    if not p.any():
                        continue
                new_totals = []
                for j, inside in step.carry:
                    total = 0.0 if j is None else totals[j]
                    if inside:
                        total = tidy(total + flowing)
                    # A cut already carrying at least the least complete
                    # total can no longer lower it.
                    new_totals.append(
                        math.inf if total >= new_least else total
                    )
                key = (
                    (
                        tuple(reach[j] for j in step.reach_kept) + (reached,)
                        if gated
                        else ()
                    ),
                    tuple(
                        level if j is None else known[j] for j in step.pending
                    ),
                    tuple(new_totals),
                    new_least,
                    spared,
                )
                _add(updated, key, p)
        states = updated
        seen = {g: n for g, n in seen.items() if n < counting.drawn[g]}

    final_reach = steps[-1].reach if steps else ()
    outcomes: list = []
    rows: list = []
    for state, probability in states.items():
        capacity = 0.0
        if state is not _NOTHING:
            reach, _, _, capacity, _ = state
            if gated:
                fed = (_SOURCE in flow.sink_preds) + sum(
                    reach[final_reach.index(u)]
                    for u in flow.sink_preds
                    if u != _SOURCE
                )
                if fed < flow.sink_k:
                    capacity = 0.0
        outcomes.append(capacity)
        rows.append(probability)
    return merged(np.array(outcomes, dtype=float), np.array(rows))


def _add(states: Dict[tuple, np.ndarray], key: tuple, p: np.ndarray) -> None:
    if key in states:
        states[key] = states[key] + p
    else:
        states[key] = p
