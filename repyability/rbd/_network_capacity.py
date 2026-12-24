"""How much a network delivers between its two terminals: the maximum
flow through its elements, each carrying up to the amount it can at the
time.

An element (a link, or a node that can fail) is at one of its *levels*,
the amounts it can carry, the lowest 0, once it has failed. One that works
or has failed has two: 0 and its capacity, or no limit if it is given none.
One that wears before it fails has more: a capacity given as
``{level: probability}`` while it works, or the levels of its own model
(a degrading node's stages, a Markov component's states, a diagram's
capacities). A link carries at most its level (either way in an undirected
network, though not both ways at once; from its first node to its second in
a directed one). A node given a capacity passes at most its level: it is
split into the side its links reach and the side they leave, joined by an
arc of its own. The delivered amount is the maximum flow from the source to
the target, found by shortest augmenting paths (Edmonds and Karp) on the
network's own graph, for one state of the elements (each at one level).

The exact distribution enumerates the states that matter (``_Tree``). Each
element is known to be at a level between two of its own, at first its
lowest and its highest, and a branch ends as soon as the flow with every
element at its lowest equals the flow with every one at its highest, since
nothing still to be decided can then change it. Until then, one of the
elements that the larger flow passes through carries its part of it only
from some level up: it is asked whether it is at that level or a better
one, as the flow is a different one if it is not. Each branch's end is a
range of levels for each element, with the capacity they give: its
probability is the product of theirs, each a sum of its levels' own, so
the distribution is a sum of products with no differences, as precise as
the elements' probabilities. The branches depend on the structure and the
capacities alone, so they are found once and evaluated at any probabilities
(at each time, or in the long run). A network of more ends than
``network.MAX_CAPACITY_STATES`` refuses, pointing to the simulation of
states: each element's level drawn with its probability, and the maximum
flow of each distinct state drawn.

Levels are rounded to 12 significant digits (``capacity.tidy``), as a
diagram's are, and a flow below that share of the capacities' total is
taken as none.
"""

import functools
import math
from collections import deque
from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    List,
    NamedTuple,
    Optional,
    Tuple,
)

import numpy as np

from repyability.rbd import _montecarlo as montecarlo
from repyability.rbd import _repairable_capacity, _requirements
from repyability.rbd import capacity as _capacity
from repyability.rbd._curves import _nodes_down_at
from repyability.rbd._event_curves import _curves_to
from repyability.rbd._long_run import _long_run_unavailabilities
from repyability.rbd._model_utils import is_repaired
from repyability.rbd._windows import at_instants
from repyability.rbd.capacity import tidy
from repyability.rbd.non_repairable_rbd import (
    NonRepairableRBD,
    _brings_levels,
    _times,
)
from repyability.rbd.rbd import _node_collection
from repyability.rbd.results import CapacityDistribution, _meeting
from repyability.rbd.routes import Refused
from repyability.utils.checks import nonnegative_times, one_of, positive
from repyability.utils.checks import seed as check_seed
from repyability.utils.checks import simulation_options

#: The simulated states by default.
MC_SAMPLES = 10_000

#: The probability of each level of each element, by position: a row for
#: each level, from failed up.
_Chances = List[np.ndarray]


# -- the elements' levels -----------------------------------------------------


def levelled(net) -> Dict[Hashable, Any]:
    """The models that bring levels of their own to the ``net``work: those
    of the elements given no capacity."""
    lives = {
        name: model["reliability"] if isinstance(model, dict) else model
        for name, model in net.models.items()
        if name not in net.capacity
    }
    return {name: life for name, life in lives.items() if _brings_levels(life)}


def _own_levels(model) -> Tuple[float, ...]:
    """The levels above 0 that a ``model`` brings, in increasing order."""
    if isinstance(model, NonRepairableRBD):
        # Those of the diagram with every state of its nodes possible.
        own = {}
        for node, inner in model._capacity_models().items():
            levels = np.array((0.0, *_own_levels(inner)))
            own[node] = levels, np.full((len(levels), 1), 1 / len(levels))
        half = dict.fromkeys(model.reliabilities, np.full(1, 0.5))
        found = model._capacity_arrays(half, 1, own)[0].tolist()
    else:
        found = map(tidy, model.capacities)
    return tuple(sorted({level for level in found if level > 0.0}))


def _levels(net) -> List[Tuple[float, ...]]:
    """What each element of the ``net``work carries at each of its levels,
    by position: 0, failed, then the others in increasing order."""
    own = levelled(net)
    found = []
    for name in net.models:
        given = net.capacity.get(name, math.inf)
        if name in own:
            above = _own_levels(own[name])
        else:
            above = tuple(
                sorted(given) if isinstance(given, dict) else [given]
            )
        found.append((0.0, *above))
    return found


# -- the maximum flow ---------------------------------------------------------


class _Arc(NamedTuple):
    """A line of the flow graph: the ``part`` (an element's position) whose
    level is the most it carries (None: its ``limit`` is, always), and
    whether it carries it ``either`` way."""

    part: Optional[int]
    limit: float
    either: bool


class _Graph:
    """The network as a flow graph: the ``levels`` of its elements by
    position (the links, then the nodes that can fail, as in
    ``network.models``), its arcs, and at each node the arcs that meet it.
    The arcs are the links, but that one that works both ways is an arc each
    way where it meets a node with a limit (a flow both ways at once is no
    more than one of the two less the other), and such nodes' own."""

    def __init__(self, network):
        self.levels = _levels(network)
        position = {name: i for i, name in enumerate(network.models)}

        def limited(node: Hashable) -> bool:
            """Whether what passes through the node has a limit."""
            if node in network.nodes:
                return self.levels[position[node]] != (0.0, math.inf)
            return node not in network.links and math.isfinite(
                network.capacity.get(node, math.inf)
            )

        # The side of each node that its links reach and the side they
        # leave: one, unless the node has a limit.
        reached = {node: i for i, node in enumerate(network._adjacent)}
        split = dict.fromkeys(filter(limited, reached))
        left = {
            **reached,
            **{n: len(reached) + i for i, n in enumerate(split)},
        }
        self.source = reached[network.source]
        self.target = left[network.target]
        self.arcs: List[_Arc] = []
        # At each side: (arc, the side at its other end, +1 if this is
        # where the arc starts and -1 if where it ends).
        self.at: List[list] = [[] for _ in range(len(reached) + len(split))]
        # The element of each side of a node that can fail (None: it
        # always works).
        self.element: List[Optional[int]] = [None] * len(self.at)
        for node in network.nodes:
            for side in (reached[node], left[node]):
                self.element[side] = position[node]
        for name, (u, v) in network.links.items():
            apart = not network.directed and (u in split or v in split)
            arc = _Arc(
                position[name], math.inf, not network.directed and not apart
            )
            self._add(arc, left[u], reached[v])
            if apart:
                self._add(arc, left[v], reached[u])
        for node in split:
            part = position.get(node)
            limit = network.capacity[node] if part is None else math.inf
            self._add(_Arc(part, limit, False), reached[node], left[node])
        most = [max(filter(math.isfinite, each)) for each in self.levels]
        most += [arc.limit for arc in self.arcs if arc.part is None]
        #: A flow no larger is none (see the module docstring).
        self.eps = 1e-12 * (sum(most) or 1.0)

    def _add(self, arc: _Arc, start: int, end: int) -> None:
        """An ``arc`` from the side ``start`` to the side ``end``."""
        self.at[start].append((len(self.arcs), end, 1))
        self.at[end].append((len(self.arcs), start, -1))
        self.arcs.append(arc)

    def _residual(
        self, arc: int, sign: int, limits: List[float], flow: list
    ) -> float:
        """What more the arc can carry out of the side it meets with
        ``sign``: one that works either way its limit less what it
        carries that way (plus what it carries the other way); one that
        does not that from its start, and from its end only what it
        carries, taken back."""
        if sign > 0 or self.arcs[arc].either:
            return limits[arc] - sign * flow[arc]
        return flow[arc]

    def _path(
        self, limits: List[float], opened: List[bool], flow: list
    ) -> Optional[list]:
        """The fewest arcs from the source to the target that can each
        carry more within their ``limits``, through ``opened`` sides: as
        (arc, sign) from the target back to the source, or None if there is
        none."""
        if not opened[self.source]:
            return None
        back: Dict[int, tuple] = {self.source: ()}
        queue = deque([self.source])
        while queue:
            node = queue.popleft()
            for arc, other, sign in self.at[node]:
                if other in back or not opened[other]:
                    continue
                if self._residual(arc, sign, limits, flow) <= self.eps:
                    continue
                back[other] = (arc, sign, node)
                if other == self.target:
                    path = []
                    while other != self.source:
                        arc, sign, other = back[other]
                        path.append((arc, sign))
                    return path
                queue.append(other)
        return None

    def augment(
        self, state, flow: list, value: float
    ) -> Tuple[float, Optional[list]]:
        """The maximum flow with each element at the level that ``state``
        says (its place among the element's ``levels``), reached from
        ``flow`` (each arc's, from its start to its end), which carries
        ``value`` and is updated in place, and None; or ``inf`` and the
        path, once one of arcs with no limit joins the terminals (``flow``
        is then left as it was)."""
        limits = [
            limit if part is None else self.levels[part][state[part]]
            for part, limit, _ in self.arcs
        ]
        opened = [i is None or state[i] > 0 for i in self.element]
        while True:
            path = self._path(limits, opened, flow)
            if path is None:
                return value, None
            more = min(self._residual(a, s, limits, flow) for a, s in path)
            if math.isinf(more):
                return math.inf, path
            for arc, sign in path:
                flow[arc] += sign * more
            value += more

    def value(self, state) -> float:
        """The maximum flow with each element at the level that ``state``
        says, tidied."""
        return tidy(self.augment(state, [0.0] * len(self.arcs), 0.0)[0])

    def decide(
        self, lowest: list, highest: list
    ) -> Tuple[float, Optional[Tuple[int, int]]]:
        """For elements each known to be at a level from ``lowest`` to
        ``highest``: the capacity and None, if where in between cannot
        change it; otherwise the element to ask about next, and the level it
        is to be at or better than: one that at its lowest does not carry
        what the flow with them all at their highest takes through it (a
        node before a link, then the first in the elements' order), and the
        least level that does."""
        flow = [0.0] * len(self.arcs)
        least, path = self.augment(lowest, flow, 0.0)
        if path is not None:
            return least, None
        most, path = self.augment(highest, flow, least)
        if path is not None:
            # A path with no limit, whose elements have to carry any amount.
            carried = {arc: math.inf for arc, _ in path}
        elif most - least <= self.eps:
            return tidy(least), None
        else:
            carried = {
                arc: abs(f) for arc, f in enumerate(flow) if abs(f) > self.eps
            }
        needs: Dict[int, float] = {}
        for arc, amount in carried.items():
            part = self.arcs[arc].part
            if part is not None:
                needs[part] = max(needs.get(part, 0.0), amount)
        passed = [
            element
            for side, element in enumerate(self.element)
            if element is not None
            and any(arc in carried for arc, _, _ in self.at[side])
        ]
        for i in [*passed, *sorted(needs)]:
            # A node with no limit has only to work.
            need = needs.get(i, math.inf) - self.eps
            level = lowest[i]
            while level < highest[i] and self.levels[i][level] < need:
                level += 1
            if level > lowest[i]:
                return math.nan, (i, level)
        return tidy(least), None


class _Tree:
    """The states that matter, as a binary tree in the order it is walked:
    at each place what is ``asked`` there, ``(element, lowest, level,
    highest)`` (is the element, known to be at a level from ``lowest`` to
    ``highest``, at ``level`` or better?), or None at a branch's end; where
    the branch in which it is ``worse`` starts (the other starts at the next
    place); and at an end the position of its capacity in ``levels``. Each
    element is known at the ``start`` to be between two of its levels: its
    lowest and its highest, unless they are given."""

    def __init__(self, graph: _Graph, most: int, start=None):
        self.graph = graph
        self.start: List[Tuple[int, int]] = start or [
            (0, len(levels) - 1) for levels in graph.levels
        ]
        self.asked: List[Optional[Tuple[int, int, int, int]]] = []
        self.worse: List[int] = []
        values: List[float] = []
        self.ends = 0
        # The elements' lowest and highest levels, to work out, and the
        # place whose branch with the element worse they are.
        stack: List[Tuple[list, list, Optional[int]]] = [
            ([a for a, _ in self.start], [b for _, b in self.start], None)
        ]
        while stack:
            lowest, highest, parent = stack.pop()
            place = len(self.asked)
            if parent is not None:
                self.worse[parent] = place
            value, asked = graph.decide(lowest, highest)
            self.worse.append(-1)
            values.append(value)
            if asked is None:
                self.asked.append(None)
                self.ends += 1
                if self.ends > most:
                    raise _too_many(most)
                continue
            i, level = asked
            self.asked.append((i, lowest[i], level, highest[i]))
            below, above = list(highest), list(lowest)
            below[i], above[i] = level - 1, level
            stack.append((lowest, below, place))
            stack.append((above, highest, None))
        self.levels = np.array(
            sorted({v for v, asked in zip(values, self.asked) if not asked})
        )
        where = {level: i for i, level in enumerate(self.levels.tolist())}
        self.level = [
            -1 if asked else where[v] for v, asked in zip(values, self.asked)
        ]

    def rows(self, chances: _Chances) -> np.ndarray:
        """The probability of each of ``levels`` (a row each), from the
        elements' ``chances``, column by column: each end's is the product,
        over the elements, of the chance of the range of levels it leaves
        them."""
        size = chances[0].shape[1]

        @functools.cache
        def within(i: int, lowest: int, highest: int) -> np.ndarray:
            return chances[i][lowest : highest + 1].sum(axis=0)  # noqa: E203

        def share(i: int, lowest: int, highest: int, known: tuple) -> Any:
            """The chance of a range of levels, given the range ``known``."""
            part = within(i, lowest, highest)
            if known == self.start[i]:
                return part
            whole = within(i, *known)
            return np.divide(
                part, whole, out=np.zeros(size), where=whole > 0.0
            )

        out = np.zeros((len(self.levels), size))
        waiting = {0: np.ones(size)}
        for place, asked in enumerate(self.asked):
            reached = waiting.pop(place)
            if asked is None:
                out[self.level[place]] += reached
                continue
            i, lowest, level, highest = asked
            known = lowest, highest
            waiting[self.worse[place]] = reached * share(
                i, lowest, level - 1, known
            )
            waiting[place + 1] = reached * share(i, level, highest, known)
        return out


def _too_many(most: int) -> NotImplementedError:
    return NotImplementedError(
        f"The network's capacity takes more than {most:,} states of its "
        "links and nodes to work out exactly (each says which work, or "
        "between which levels they are, and gives one maximum flow). "
        "Estimate it with method='simulate', which draws the states "
        "(mc_samples of them, seeded with seed), or raise the limit, "
        "repyability.network.MAX_CAPACITY_STATES."
    )


def two_terminals(count: int) -> NotImplementedError:
    """The refusal of the capacity of a network of ``count`` terminals."""
    return NotImplementedError(
        "A network's capacity is the maximum flow between two terminals: "
        f"this one has {count}. Give source= and target= with capacity=, or "
        "leave capacity out."
    )


def require_capacity(net, name: str) -> None:
    """Raise unless the analysis ``name`` of the capacity applies to the
    ``net``work: some link or node has a capacity, the terminals are two,
    and the elements are repaired for the capacity over time."""
    if not net.capacity and not levelled(net):
        raise Refused(
            f"{name}() needs the links' capacities, and no link has one: "
            "give each link's throughput with capacity={link: amount} "
            "(or a node's) when building the network."
        )
    if len(net.terminals) != 2:
        raise two_terminals(len(net.terminals))
    if name == "capacity_distribution" and net.is_repairable:
        net._refuse_unrepaired(name)
    if name in ("point_capacity", "mission_capacity") and (
        not net.is_repairable
    ):
        raise Refused(
            f"{name}() works on repaired elements, and this network has "
            "none: capacity_distribution(x) gives the distribution of its "
            "capacity at x. Give the links, and the nodes that can fail, "
            "component specs ('reliability' and 'repairability') to have "
            "them repaired."
        )
    for element, life in levelled(net).items():
        if not is_repaired(net.models[element]):
            continue
        if isinstance(life, NonRepairableRBD):
            raise NotImplementedError(
                f"Element {element!r} is repaired, and its life is a diagram "
                "with capacities of its own: what it carries is not followed "
                "through its repairs. Give it a capacity (inf for no limit)."
            )
        _requirements._require_unscheduled_stages(net._repaired, element)


def _held(net, working_nodes, broken_nodes) -> Dict[Hashable, bool]:
    """The elements held working (True) or failed, checked."""
    working = _node_collection("working_nodes", working_nodes)
    broken = _node_collection("broken_nodes", broken_nodes)
    both = working & broken
    if both:
        raise ValueError(
            f"Element(s) {sorted(both, key=str)} given in both working_nodes "
            "and broken_nodes: hold each one way."
        )
    unknown = (working | broken) - set(net.models)
    if unknown:
        raise ValueError(
            f"Element(s) {sorted(unknown, key=str)} given in working_nodes "
            "or broken_nodes are no links of the network, nor nodes that can "
            "fail (give a node its model in nodes= to hold it)."
        )
    return {**dict.fromkeys(working, True), **dict.fromkeys(broken, False)}


def graph(net) -> _Graph:
    """The ``net``work's flow graph, built once."""
    if net._flow is None:
        net._flow = _Graph(net)
    return net._flow


def tree(net) -> _Tree:
    """The ``net``work's states that matter, found once; a refusal (too
    many) is kept, and raised again."""
    from repyability import network

    if net._capacity_refused is not None:
        raise NotImplementedError(net._capacity_refused)
    if net._capacity_tree is None:
        try:
            net._capacity_tree = _Tree(graph(net), network.MAX_CAPACITY_STATES)
        except NotImplementedError as refusal:
            net._capacity_refused = str(refusal)
            raise
    return net._capacity_tree


# -- the chance of each level -------------------------------------------------


def _chances(net, p: dict, q: dict, own: dict) -> _Chances:
    """The probability of each level of each element. They follow from the
    elements' probabilities of working ``p`` and of failing ``q``; for one
    that brings levels of its own, ``own`` gives those above 0, and a row of
    probabilities for each."""
    found = []
    for name, levels in zip(net.models, graph(net).levels):
        if name in own:
            above, rows = own[name]
        else:
            given = net.capacity.get(name, math.inf)
            shares = given if isinstance(given, dict) else {given: 1.0}
            above, rows = [*shares], np.outer([*shares.values()], p[name])
        chances = np.zeros((len(levels), np.size(q[name])))
        chances[0] = q[name]
        for level, row in zip(above, rows):
            chances[levels.index(level)] += row
        found.append(chances)
    return found


def _above(levels, rows) -> Tuple[np.ndarray, np.ndarray]:
    """The levels above 0 of a model's distribution, as ``_own_levels``
    gives them, and their rows."""
    above = np.asarray(levels) > 0.0
    return _tidied(np.asarray(levels)[above]), np.asarray(rows)[above]


def _tidied(levels) -> np.ndarray:
    return np.array([tidy(level) for level in levels])


def _alone_at(model, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The levels above 0 of a ``model`` that is not repaired, and a row of
    probabilities for each at the times ``x``."""
    distribution = model.capacity_distribution(x)
    return _above(distribution.levels, distribution.probabilities)


def _unrepaired(net, x: np.ndarray) -> _Chances:
    """``_chances`` of a network of lifetimes and probabilities at the times
    ``x``."""
    p, q = net._probabilities(x, net.models)
    own = {name: _alone_at(model, x) for name, model in levelled(net).items()}
    return _chances(net, p, q, own)


def _long_run(net) -> Tuple[_Chances, np.ndarray]:
    """``_chances`` of a network of repaired elements at the times its
    long-run values are averaged over, and those times' weights. An element
    is in each of its stages for the stage's share of the time that it
    works."""
    _, q, weights = _long_run_unavailabilities(net._repaired, None, None)
    q = net._with_fixed(q, len(weights))
    p = {name: 1.0 - value for name, value in q.items()}
    own = {
        name: (
            _tidied(model.capacities),
            np.outer(model.stage_fractions(), p[name]),
        )
        for name, model in levelled(net).items()
    }
    return _chances(net, p, q, own), weights


def _over_time(net, times: np.ndarray) -> Tuple[dict, Callable]:
    """The curves of the elements of a network of repaired ones, new at 0,
    to the last of the ``times``; and what gives the elements' ``_chances``
    at any times until then."""
    own = levelled(net)
    curves = _curves_to(net._repaired, times, stages=True)

    def at(x: np.ndarray) -> _Chances:
        q = net._with_fixed(_nodes_down_at(curves, x), len(x))
        p = {name: 1.0 - value for name, value in q.items()}
        rows = {
            name: (
                (_tidied(model.capacities), curves[name].stages_at(x))
                if name in net._repaired.components
                else _alone_at(model, x)
            )
            for name, model in own.items()
        }
        return _chances(net, p, q, rows)

    return curves, at


def _given(net, chances: _Chances, hold: Dict[Hashable, bool]) -> _Chances:
    """The elements' ``chances`` with those in ``hold`` working (True), at
    the levels they work at in proportion, or failed."""
    out = []
    for name, levels, each in zip(net.models, graph(net).levels, chances):
        if name in hold:
            works = _capacity.working((np.array(levels), each))[1]
            each = np.zeros(each.shape)
            if hold[name]:
                each[1:] = works
            else:
                each[0] = 1.0
        out.append(each)
    return out


def _of_diagram(
    net, p: dict, own: Optional[dict], failures: Optional[dict] = None
) -> _Chances:
    """The elements' ``_chances`` as a diagram gives them for its capacity
    (see ``RBD._capacity_arrays``): from their probabilities of working
    ``p`` (and of failing, ``failures``: one less by default), and the whole
    distribution, failed too, of each in ``own``."""
    q = {
        name: (
            1.0 - np.asarray(up, dtype=float)
            if failures is None
            else np.asarray(failures[name], dtype=float)
        )
        for name, up in p.items()
    }
    for name, (levels, rows) in (own or {}).items():
        q[name] = np.asarray(rows)[np.asarray(levels) == 0.0].sum(axis=0)
    above = {name: _above(*given) for name, given in (own or {}).items()}
    return _chances(net, p, q, above)


# -- the distribution ---------------------------------------------------------


def _exact(
    net, chances: _Chances, every: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """The capacity's levels and their probabilities (a row each) at the
    elements' ``chances``, column by column; the levels no column reaches
    left out, unless ``every``."""
    states = tree(net)
    rows = states.rows(chances)
    if every:
        return states.levels, rows
    reached = np.any(rows != 0.0, axis=1)
    return states.levels[reached], rows[reached]


def of_diagram(
    net, p: dict, own: Optional[dict], failures: Optional[dict] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """``_exact`` from what a diagram gives of the elements (see
    ``_of_diagram``)."""
    return _exact(net, _of_diagram(net, p, own, failures), every=True)


def in_states(
    net, up: dict, size: int, own: Optional[dict] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """The capacity in ``size`` states, each element surely ``up`` or down
    in each (1 or 0), and what is ``own`` at the level given: its levels,
    and a row for each. One that is up at several levels is at each with its
    probability; where none is, a state's capacity is one maximum flow, so
    this takes networks with too many states for ``tree``."""
    from repyability import network

    chances = _of_diagram(net, up, own)
    found = []
    for j in range(size):
        one = [each[:, [j]] for each in chances]
        at = [np.flatnonzero(each) for each in one]
        states = _Tree(
            graph(net),
            network.MAX_CAPACITY_STATES,
            [(int(i[0]), int(i[-1])) for i in at],
        )
        found.append((states.levels, states.rows(one)[:, 0]))
    levels = np.unique(np.concatenate([each for each, _ in found]))
    rows = np.zeros((len(levels), size))
    for j, (each, row) in enumerate(found):
        rows[np.searchsorted(levels, each), j] = row
    return levels, rows


def _simulated(
    net, chances: _Chances, u: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """The capacity's levels and their estimated probabilities, from the
    states drawn with the uniforms ``u`` (a row per sample, a column per
    element): in each column of the elements' ``chances`` (levels by
    samples, or by one, by columns) an element is at the best level that it
    is at, or better, with a probability above its uniform. Each distinct
    state's maximum flow is worked out once."""
    flows = graph(net)
    samples = len(u)
    # The chance of each level above 0, or a better one.
    better = [np.cumsum(each[:0:-1], axis=0)[::-1] for each in chances]
    known: Dict[bytes, float] = {}
    columns = []
    for j in range(better[0].shape[-1]):
        drawn = np.stack(
            [
                np.count_nonzero(u[:, i] < each[..., j], axis=0)
                for i, each in enumerate(better)
            ],
            axis=1,
        )
        states, counts = np.unique(drawn, axis=0, return_counts=True)
        shares: Dict[float, float] = {}
        for state, count in zip(states, counts.tolist()):
            key = state.tobytes()
            if key not in known:
                known[key] = flows.value(state.tolist())
            level = known[key]
            shares[level] = shares.get(level, 0) + count
        columns.append(shares)
    levels = np.array(sorted(set().union(*columns)))
    rows = np.array(
        [
            [shares.get(level, 0) / samples for shares in columns]
            for level in levels.tolist()
        ]
    ).reshape(len(levels), len(columns))
    return levels, rows


def _options(method: str, mc_samples, seed, name: str) -> Optional[int]:
    """The simulation's samples for the analysis ``name``, or None for
    the exact method, the options checked."""
    one_of("method", method, ("exact", "simulate"))
    if method == "exact":
        simulation_options(
            f"{name}()", {"mc_samples": mc_samples, "seed": seed}
        )
        return None
    check_seed(seed)
    samples = MC_SAMPLES if mc_samples is None else mc_samples
    montecarlo.check_count(samples, False, "mc_samples")
    return int(samples)


def _uniforms(net, samples: int, seed, extra: int = 0) -> np.ndarray:
    """The simulation's uniforms: a row per sample, a column per element
    and ``extra`` more."""
    rng = np.random.default_rng(check_seed(seed))
    return rng.random((samples, len(net.models) + extra))


def _worked_out(
    net, chances: _Chances, samples: Optional[int], seed
) -> Tuple[np.ndarray, np.ndarray]:
    """The capacity's levels and their probabilities at the elements'
    ``chances``: exactly, or estimated from as many ``samples``, the same
    uniforms for every column."""
    if samples is None:
        return _exact(net, chances)
    every = [each[:, None, :] for each in chances]
    return _simulated(net, every, _uniforms(net, samples, seed))


def _result(levels, rows, scalar: bool) -> CapacityDistribution:
    return CapacityDistribution(levels, rows[:, 0] if scalar else rows)


def capacity_distribution(
    net, x, method: str, mc_samples, seed, working_nodes, broken_nodes
) -> CapacityDistribution:
    """See ``Network.capacity_distribution``."""
    require_capacity(net, "capacity_distribution")
    hold = _held(net, working_nodes, broken_nodes)
    samples = _options(method, mc_samples, seed, "capacity_distribution")
    if net.is_repairable:
        if x is not None:
            raise ValueError(
                "capacity_distribution() of a network of repaired elements "
                "is its long-run distribution and takes no time: "
                "point_capacity(x) gives the distribution at x, and "
                "mission_capacity(t) its average over [0, t]."
            )
        chances, weights = _long_run(net)
        chances = _given(net, chances, hold)
        levels, rows = _worked_out(net, chances, samples, seed)
        return CapacityDistribution(levels, rows @ weights)
    times, scalar = _times(net, x)
    shape = times.shape
    chances = _given(net, _unrepaired(net, times.reshape(-1)), hold)
    levels, rows = _worked_out(net, chances, samples, seed)
    if scalar:
        return CapacityDistribution(levels, rows[:, 0])
    return CapacityDistribution(levels, rows.reshape((len(levels),) + shape))


def point_capacity(
    net, x, method: str, mc_samples, seed, working_nodes, broken_nodes
):
    """See ``Network.point_capacity``."""
    require_capacity(net, "point_capacity")
    hold = _held(net, working_nodes, broken_nodes)
    samples = _options(method, mc_samples, seed, "point_capacity")
    times = nonnegative_times(x).ravel()
    curves, at = _over_time(net, times)
    chances = _given(net, at(at_instants(curves.values(), times)), hold)
    levels, rows = _worked_out(net, chances, samples, seed)
    return _result(levels, rows, np.ndim(x) == 0)


def mission_capacity(
    net, t, method: str, mc_samples, seed, working_nodes, broken_nodes
):
    """See ``Network.mission_capacity``."""
    require_capacity(net, "mission_capacity")
    hold = _held(net, working_nodes, broken_nodes)
    samples = _options(method, mc_samples, seed, "mission_capacity")
    ends = nonnegative_times(t).ravel()
    scalar = np.ndim(t) == 0
    if samples is not None:
        # Each sample a time drawn evenly over the window, and the
        # elements' states then.
        u = _uniforms(net, samples, seed, extra=1)
        moments = (u[:, -1:] * ends[None, :]).ravel()
        _, at = _over_time(net, moments)
        drawn = [
            each.reshape(len(each), samples, ends.size)
            for each in _given(net, at(moments), hold)
        ]
        levels, rows = _simulated(net, drawn, u[:, :-1])
        return _result(levels, rows, scalar)
    curves, at = _over_time(net, ends)
    levels, rows = _repairable_capacity._mission_rows(
        net._repaired,
        list(curves.values()),
        lambda x: _exact(net, _given(net, at(x), hold), every=True),
        ends,
        float(ends.max()) if ends.size else 0.0,
    )
    return _result(levels, rows, scalar)


def capacity_importance(net, demand, x) -> Dict[Tuple[Hashable, float], Any]:
    """See ``Network.capacity_importance``."""
    require_capacity(net, "capacity_importance")
    demand = positive(demand, "demand")
    shape, weights = np.shape(x), None
    if not net.is_repairable:
        chances = _unrepaired(net, _times(net, x)[0].ravel())
    elif x is None:
        net._refuse_unrepaired("capacity_distribution")
        chances, weights = _long_run(net)
    else:
        times = nonnegative_times(x).ravel()
        curves, at = _over_time(net, times)
        chances = at(at_instants(curves.values(), times))
    states = tree(net)
    met = _meeting(states.levels, demand)
    size = chances[0].shape[1]
    out: Dict[Tuple[Hashable, float], Any] = {}
    for i, (name, levels) in enumerate(zip(net.models, states.graph.levels)):
        # The element held at each of its levels, the others as they are.
        held = [np.tile(each, len(levels)) for each in chances]
        held[i] = np.repeat(np.eye(len(levels)), size, axis=1)
        rows = states.rows(held).reshape(len(met), len(levels), size)
        meets, misses = rows[met].sum(axis=0), rows[~met].sum(axis=0)
        # From the smaller of the two, so that a small one keeps its digits.
        gains = np.where(
            misses[:-1] <= meets[1:],
            misses[:-1] - misses[1:],
            meets[1:] - meets[:-1],
        )
        for level, gain in zip(levels, gains):
            out[name, level] = (
                gain.reshape(shape)
                if shape
                else float(gain[0] if weights is None else gain @ weights)
            )
    return out
