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
    tidied = np.array([tidy(v) for v in np.ravel(levels)], dtype=float)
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


def combine(a: Part, b: Part, how: Callable) -> Part:
    """The distribution of ``how(x, y)`` for ``x`` and ``y`` distributed as
    ``a`` and ``b``, independent given how many of each common-cause group's
    members are spared."""
    levels = how(a.levels[:, None], b.levels[None, :])
    codes = a.codes[:, None] + b.codes[None, :]
    probabilities = (
        a.probabilities[:, None, :] * b.probabilities[None, :, :]
    ).reshape(-1, a.probabilities.shape[1])
    return _gathered(levels, codes, probabilities)


def _koon(members: List[Part], k: int) -> Part:
    """A k-out-of-n group's distribution: the sum of its members'
    capacities while at least ``k`` of them work, and 0 otherwise."""
    size = members[0].probabilities.shape[1]
    nothing = Part(np.zeros(1), np.zeros(1, np.int64), np.ones((1, size)))
    # How many members work so far (up to k), and the distribution of
    # their total.
    totals: Dict[int, Part] = {0: nothing}
    for member in members:
        updated: Dict[int, Part] = {}
        for count, total in totals.items():
            for works in (False, True):
                chosen = (member.levels > 0.0) == works
                if not chosen.any():
                    continue
                part = combine(
                    total, Part(*(of[chosen] for of in member)), np.add
                )
                at = min(count + works, k)
                if at in updated:
                    part = _together([updated[at], part])
                updated[at] = part
        totals = updated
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
    return _gathered(*(np.concatenate(of) for of in zip(*parts)))


class Spared:
    """A common-cause group: its ``members``, and ``chances``, the chance that
    its shared causes strike all but just 0, 1, ... of them (a row each, a
    column each evaluation), any so many as likely as any other. A member
    struck carries nothing; one spared has its own distribution, independent
    of the others'."""

    def __init__(self, members: Collection[Hashable], chances: np.ndarray):
        self.members = tuple(members)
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


class _Counting:
    """How many of the members of each common-cause group are spared, carried
    with a level as one number, its *code*: the sum of the groups' numbers,
    each times the group's ``stride``, that of a group below another (in a
    module of it) the larger, and groups in modules apart sharing theirs. A
    group's number is taken off once all of its members that are drawn are in,
    for its chance (``after``)."""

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
        for i in self.terms:
            kind, of = flow.terms[i][:2]
            if kind != NODE:
                self.seen[i] = added(self.still_open(c) for c in of)
            elif of in self.group_of:
                self.seen[i] = {self.group_of[of]: 1}
            else:
                self.seen[i] = {}
            for g, count in self.seen[i].items():
                if count == self.drawn[g]:
                    places.setdefault(g, i)
        self.stride: Dict[int, int] = {}
        above = self._stride([g for g in self.drawn if g not in places], 1)
        start = dict.fromkeys(flow.vertices, above)
        for i in reversed(self.terms):
            here = [g for g, place in places.items() if place == i]
            within = self._stride(here, start[i])
            if flow.terms[i][0] != NODE:
                start.update(dict.fromkeys(flow.terms[i][1], within))

    def still_open(self, i: int) -> Dict[int, int]:
        """How many members are in a term of each group that is not all in."""
        return {g: n for g, n in self.seen[i].items() if n < self.drawn[g]}

    def _stride(self, groups: Collection[int], stride: int) -> int:
        """Give ``groups`` strides from ``stride`` on, and the next one."""
        for g in groups:
            self.stride[g] = stride
            stride *= self.drawn[g] + 1
        if stride > np.iinfo(np.int64).max:
            raise NotImplementedError(
                f"{len(groups)} common-cause groups meet in one part of the "
                "diagram, too many for its capacity to be worked out. Leave "
                "out the groups that matter least, or work out the capacity "
                "of its parts."
            )
        return stride

    def member(self, name: Hashable, distribution: Distribution) -> Part:
        """A component's distribution: where it is in a group, its own while
        it is spared, and nothing once it is struck."""
        levels, rows = distribution
        g = self.group_of.get(name)
        if g is None:
            return Part(levels, np.zeros(len(levels), np.int64), rows)
        return _gathered(
            np.append(levels, 0.0),
            np.append(np.full(len(levels), self.stride[g]), 0),
            np.vstack([rows, np.ones((1, rows.shape[1]))]),
        )

    def number(self, code: int, g: int) -> int:
        """How many of group ``g``'s members are spared."""
        return code // self.stride[g] % (self.drawn[g] + 1)

    def after(self, code: int, seen: Mapping[int, int], all_in: bool = False):
        """``code`` once ``seen`` members of each group are in, less the
        groups that are then all in (or every one, ``all_in``: what comes no
        longer matters), and the chance to take for them (None for none taken
        off, 0 for a code that cannot be)."""
        chance = None
        for g, count in seen.items():
            spared = self.number(code, g)
            given = self.groups[g].given[count][spared]
            if not given.any():
                return code, 0.0
            if all_in or count == self.drawn[g]:
                code -= spared * self.stride[g]
                chance = given if chance is None else chance * given
        return code, chance

    def settled(self, part: Part, seen: Mapping[int, int]) -> Part:
        """``part`` with the chances of the groups that are all in taken."""
        if not seen:
            return part
        out = []
        for code in np.unique(part.codes).tolist():
            rows = part.codes == code
            after, chance = self.after(code, seen)
            probabilities = part.probabilities[rows]
            if chance is not None:
                probabilities = probabilities * chance
            levels = part.levels[rows]
            out.append(
                Part(levels, np.full(len(levels), after), probabilities)
            )
        return _together(out)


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
            value = _koon([out[c] for c in term[1]], term[2])
        else:
            assert kind in (SERIES, PARALLEL)
            how = np.minimum if kind == SERIES else np.add
            value = out[term[1][0]]
            for member in term[1][1:]:
                value = combine(value, out[member], how)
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
    for step, v in zip(steps, flow.vertices):
        levels, codes, chances = terms[v]
        entries = list(zip(levels.tolist(), codes.tolist(), chances))
        if step.known is None:
            seen = added([seen, counting.still_open(v)])
        after = functools.lru_cache(maxsize=None)(
            functools.partial(counting.after, seen=seen)
        )
        whole = functools.lru_cache(maxsize=None)(
            functools.partial(counting.after, seen=seen, all_in=True)
        )
        updated: Dict[tuple, np.ndarray] = {}
        for state, probability in states.items():
            if state is _NOTHING:
                _add(updated, _NOTHING, probability)
                continue
            reach, known, totals, least, code = state
            if step.known is None:
                choices = [
                    (level, code + its, probability * chance)
                    for level, its, chance in entries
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
                    chance = whole(spared)[1]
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
