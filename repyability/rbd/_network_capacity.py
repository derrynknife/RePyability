"""How much a network delivers between its two terminals: the maximum
flow through its working links, each carrying up to its capacity.

A link given a capacity carries at most that amount while it works (either
way in an undirected network, though not both ways at once; from its first
node to its second in a directed one), a link given none limits nothing,
and a failed link, or a link at a failed node, carries nothing. A node
given a capacity passes at most that amount: it is split into the side its
links reach and the side they leave, joined by an arc of its capacity. The
delivered amount is the maximum flow from the source to the target, found
by shortest augmenting paths (Edmonds and Karp) on the network's own
graph, for one state of the elements (each working or failed).

The exact distribution enumerates the states that matter (``_tree``): the
elements are decided one at a time, and a branch ends as soon as the flow
through the elements known to work equals the flow with the undecided ones
working too, since nothing still to be decided can then change it. The
element decided next is one the larger flow passes through, so its failure
is a different flow. Each branch's end is a set of elements working and a
set failed, with the capacity they give: its probability is the product of
theirs, so the distribution is a sum of products with no differences, as
precise as the elements' probabilities. The branches depend on the
structure and the capacities alone, so they are found once and evaluated
at any probabilities (at each time, or in the long run). A network of more
ends than ``network.MAX_CAPACITY_STATES`` refuses, pointing to the
simulation of states: each element drawn working or failed with its
probability, and the maximum flow of each distinct state drawn.

Levels are rounded to 12 significant digits (``capacity.tidy``), as a
diagram's are, and a flow below that share of the capacities' total is
taken as none.
"""

import math
from collections import deque
from typing import Dict, Hashable, List, NamedTuple, Optional, Tuple

import numpy as np

from repyability.rbd import _montecarlo as montecarlo
from repyability.rbd.capacity import tidy
from repyability.rbd.rbd import _node_collection
from repyability.rbd.results import CapacityDistribution
from repyability.rbd.routes import Refused
from repyability.utils.checks import nonnegative_times, one_of
from repyability.utils.checks import seed as check_seed
from repyability.utils.checks import simulation_options

# An element's state while the states are enumerated.
_UNDECIDED, _WORKS, _FAILED = 0, 1, 2

#: The simulated states by default.
MC_SAMPLES = 10_000


class _Arc(NamedTuple):
    """A line of the flow graph: the ``part`` (an element's position) that
    must work for it (None: it always does), the most it carries, and
    whether it carries it ``either`` way."""

    part: Optional[int]
    limit: float
    either: bool


class _Graph:
    """The network as a flow graph: its elements by position (the links,
    then the nodes that can fail, as in ``network.models``), its arcs, and
    at each node the arcs that meet it. The arcs are the links, but that
    one that works both ways is an arc each way where it meets a node with
    a capacity (a flow both ways at once is no more than one of the two
    less the other), and such nodes' own."""

    def __init__(self, network):
        self.names = list(network.models)
        position = {name: i for i, name in enumerate(self.names)}
        # The side of each node that its links reach and the side they
        # leave: one, unless the node has a capacity.
        limited = [n for n in network.capacity if n not in network.links]
        reached = {node: i for i, node in enumerate(network._adjacent)}
        left = dict(reached)
        for i, node in enumerate(limited, len(reached)):
            left[node] = i
        self.source = reached[network.source]
        self.target = left[network.target]
        self.arcs: List[_Arc] = []
        # At each side: (arc, the side at its other end, +1 if this is
        # where the arc starts and -1 if where it ends).
        self.at: List[list] = [[] for _ in range(len(reached) + len(limited))]
        # The element of each side of a node that can fail (None: it
        # always works).
        self.element: List[Optional[int]] = [None] * len(self.at)
        for node in network.nodes:
            for side in (reached[node], left[node]):
                self.element[side] = position[node]
        for name, (u, v) in network.links.items():
            limit = network.capacity.get(name, math.inf)
            split = u in limited or v in limited
            either = not network.directed and not split
            self._add(position[name], limit, either, left[u], reached[v])
            if not network.directed and split:
                self._add(position[name], limit, either, left[v], reached[u])
        for node in limited:
            self._add(
                self.element[left[node]],
                network.capacity[node],
                False,
                reached[node],
                left[node],
            )
        finite = [c for c in network.capacity.values() if math.isfinite(c)]
        #: A flow no larger is none (see the module docstring).
        self.eps = 1e-12 * (sum(finite) if finite else 1.0)

    def _add(self, part, limit, either: bool, start: int, end: int) -> None:
        """An arc from the side ``start`` to the side ``end``."""
        self.at[start].append((len(self.arcs), end, 1))
        self.at[end].append((len(self.arcs), start, -1))
        self.arcs.append(_Arc(part, limit, either))

    def _residual(self, arc: int, sign: int, flow: list) -> float:
        """What more the arc can carry out of the side it meets with
        ``sign``: one that works either way its capacity less what it
        carries that way (plus what it carries the other way); one that
        does not that from its start, and from its end only what it
        carries, taken back."""
        _, limit, either = self.arcs[arc]
        if sign > 0 or either:
            return limit - sign * flow[arc]
        return flow[arc]

    def _path(self, usable, flow: list) -> Optional[list]:
        """The fewest arcs from the source to the target that can each
        carry more, through usable elements: as (arc, sign) from the
        target back to the source, or None if there is none."""
        if not (self._open(self.source, usable)):
            return None
        back: Dict[int, tuple] = {self.source: ()}
        queue = deque([self.source])
        while queue:
            node = queue.popleft()
            for arc, other, sign in self.at[node]:
                part = self.arcs[arc].part
                if other in back or not (part is None or usable[part]):
                    continue
                if not self._open(other, usable):
                    continue
                if self._residual(arc, sign, flow) <= self.eps:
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

    def _open(self, node: int, usable) -> bool:
        element = self.element[node]
        return element is None or bool(usable[element])

    def augment(self, usable, flow: list, value: float) -> float:
        """The maximum flow through the ``usable`` elements, reached from
        ``flow`` (each arc's, from its start to its end), which carries
        ``value`` and is updated in place: ``inf`` once a path of arcs
        with no limit joins the terminals (``flow`` is then left as
        it was)."""
        while True:
            path = self._path(usable, flow)
            if path is None:
                return value
            more = min(self._residual(arc, s, flow) for arc, s in path)
            if math.isinf(more):
                return math.inf
            for arc, sign in path:
                flow[arc] += sign * more
            value += more

    def value(self, usable) -> float:
        """The maximum flow through the ``usable`` elements (one state),
        tidied."""
        return tidy(self.augment(usable, [0.0] * len(self.arcs), 0.0))

    def decide(self, state: list) -> Tuple[float, Optional[int]]:
        """For the elements' ``state`` (each undecided, working or
        failed): the capacity and None, if the undecided ones cannot
        change it; otherwise the undecided element to decide next, one
        the flow with them all working passes through (a node before a
        link, then the first in the elements' order)."""
        flow = [0.0] * len(self.arcs)
        works = [s == _WORKS for s in state]
        least = self.augment(works, flow, 0.0)
        if math.isinf(least):
            return least, None
        usable = [s != _FAILED for s in state]
        most = self.augment(usable, flow, least)
        if math.isinf(most):
            # The path with no limit, through some undecided element.
            path = self._path(usable, flow)
            assert path is not None
            carrying = {arc for arc, _ in path}
        elif most - least <= self.eps:
            return tidy(least), None
        else:
            carrying = {arc for arc, f in enumerate(flow) if abs(f) > self.eps}
        for node, element in enumerate(self.element):
            if element is not None and state[element] == _UNDECIDED:
                if any(arc in carrying for arc, _, _ in self.at[node]):
                    return math.nan, element
        parts = {self.arcs[arc].part for arc in carrying}
        return math.nan, min(
            part
            for part in parts
            if part is not None and state[part] == _UNDECIDED
        )


class _Tree:
    """The states that matter, as a binary tree in the order it is
    walked: at each place the ``element`` decided there (-1 at a branch's
    end), where the branch with it ``failed`` starts (the branch with it
    working starts at the next place), and at an end the position of its
    capacity in ``levels``."""

    def __init__(self, graph: _Graph, most: int):
        self.graph = graph
        self.element: List[int] = []
        self.failed: List[int] = []
        values: List[float] = []
        ends = 0
        # A state to work out, and the place whose failed branch it is.
        stack: List[Tuple[list, Optional[int]]] = [
            ([_UNDECIDED] * len(graph.names), None)
        ]
        while stack:
            state, parent = stack.pop()
            place = len(self.element)
            if parent is not None:
                self.failed[parent] = place
            value, element = graph.decide(state)
            self.failed.append(-1)
            values.append(value)
            if element is None:
                self.element.append(-1)
                ends += 1
                if ends > most:
                    raise _too_many(most)
                continue
            self.element.append(element)
            down, up = list(state), list(state)
            down[element], up[element] = _FAILED, _WORKS
            stack.append((down, place))
            stack.append((up, None))
        self.ends = ends
        self.levels = np.array(
            sorted({v for v, e in zip(values, self.element) if e < 0})
        )
        where = {level: i for i, level in enumerate(self.levels.tolist())}
        self.level = [
            where[v] if e < 0 else -1 for v, e in zip(values, self.element)
        ]

    def rows(self, p: list, q: list, size: int) -> np.ndarray:
        """The probability of each of ``levels`` (a row each, ``size``
        columns), from each element's probabilities of working ``p`` and
        of failing ``q``, by position: each end's is the product of those
        of the elements decided on the way to it."""
        out = np.zeros((len(self.levels), size))
        waiting = {0: np.ones(size)}
        for place, element in enumerate(self.element):
            reached = waiting.pop(place)
            if element < 0:
                out[self.level[place]] += reached
            else:
                waiting[self.failed[place]] = reached * q[element]
                waiting[place + 1] = reached * p[element]
        return out


def _too_many(most: int) -> NotImplementedError:
    return NotImplementedError(
        f"The network's capacity takes more than {most:,} states of its "
        "links and nodes to work out exactly (each a set of them working "
        "and failed that gives one maximum flow). Estimate it with "
        "method='simulate', which draws the states (mc_samples of them, "
        "seeded with seed), or raise the limit, "
        "repyability.network.MAX_CAPACITY_STATES."
    )


def require_capacity(net, name: str) -> None:
    """Raise unless the analysis ``name`` of the capacity applies to the
    ``net``work: some link or node has a capacity, and its elements are
    repaired for the capacity over time."""
    if not net.capacity:
        raise Refused(
            f"{name}() needs the links' capacities, and no link has one: "
            "give each link's throughput with capacity={link: amount} "
            "(or a node's) when building the network."
        )
    if name == "capacity_distribution" and net.is_repairable:
        net._refuse_unrepaired(name)
    if name != "capacity_distribution" and not net.is_repairable:
        raise Refused(
            f"{name}() works on repaired elements, and this network has "
            "none: capacity_distribution(x) gives the distribution of its "
            "capacity at x. Give the links, and the nodes that can fail, "
            "component specs ('reliability' and 'repairability') to have "
            "them repaired."
        )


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


def _columns(net, values: Dict[Hashable, np.ndarray]) -> list:
    """Each element's ``values``, by position."""
    return [np.asarray(values[name], dtype=float) for name in net.models]


def _exact(
    net, p: dict, q: dict, size: int, every: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """The capacity's levels and their probabilities (a row each, ``size``
    columns) at the elements' probabilities of working ``p`` and of
    failing ``q``; the levels no column reaches left out, unless
    ``every``."""
    states = tree(net)
    rows = states.rows(_columns(net, p), _columns(net, q), size)
    if every:
        return states.levels, rows
    reached = np.any(rows != 0.0, axis=1)
    return states.levels[reached], rows[reached]


def in_states(net, up: dict, size: int) -> Tuple[np.ndarray, np.ndarray]:
    """The capacity in ``size`` states, each element surely ``up`` or down
    in each (1 or 0): the levels it is at, and a row for each, 1 in the
    states at it. A state's is its maximum flow, so this takes networks
    with too many states for ``tree``."""
    flows = graph(net)
    states = np.column_stack(_columns(net, up)).astype(bool)
    values = [flows.value(state) for state in states.tolist()]
    levels, level = np.unique(values, return_inverse=True)
    return levels, (np.arange(len(levels))[:, None] == level).astype(float)


def _simulated(
    net, p: np.ndarray, u: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """The capacity's levels and their estimated probabilities, from the
    states drawn with the uniforms ``u`` (a row per sample, a column per
    element): in each column of ``p`` (elements by samples, or by one,
    by columns) an element works where its uniform is below its
    probability of working. Each distinct state's maximum flow is worked
    out once."""
    flows = graph(net)
    samples = len(u)
    known: Dict[bytes, float] = {}
    columns = []
    for j in range(p.shape[-1]):
        drawn = u < p[..., j].T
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
        from repyability.rbd import _long_run

        _, q, weights = _long_run._long_run_unavailabilities(
            net._repaired, None, None
        )
        q = net._with_fixed(q, len(weights))
        p, q = net._held({n: 1.0 - q[n] for n in net.models}, q, hold)
        if samples is None:
            levels, rows = _exact(net, p, q, len(weights))
            return CapacityDistribution(levels, rows @ weights)
        levels, rows = _simulated(
            net,
            np.array(_columns(net, p))[:, None, :],
            _uniforms(net, samples, seed),
        )
        return CapacityDistribution(levels, rows @ weights)
    from repyability.rbd.non_repairable_rbd import _times

    times, scalar = _times(net, x)
    shape = times.shape
    times = times.reshape(-1)
    p, q = net._held(*net._probabilities(times, net.models), hold)
    if samples is None:
        levels, rows = _exact(net, p, q, times.size)
    else:
        levels, rows = _simulated(
            net,
            np.array(_columns(net, p))[:, None, :],
            _uniforms(net, samples, seed),
        )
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
    times = nonnegative_times(x)
    ends = times.ravel()
    p, q = net._held(*net._availabilities(ends, net.models), hold)
    if samples is None:
        levels, rows = _exact(net, p, q, ends.size)
    else:
        levels, rows = _simulated(
            net,
            np.array(_columns(net, p))[:, None, :],
            _uniforms(net, samples, seed),
        )
    return _result(levels, rows, np.ndim(x) == 0)


def mission_capacity(
    net, t, method: str, mc_samples, seed, working_nodes, broken_nodes
):
    """See ``Network.mission_capacity``."""
    from repyability.rbd import _curves, _event_curves, _repairable_capacity

    require_capacity(net, "mission_capacity")
    hold = _held(net, working_nodes, broken_nodes)
    samples = _options(method, mc_samples, seed, "mission_capacity")
    windows = nonnegative_times(t)
    ends = windows.ravel()
    scalar = np.ndim(t) == 0
    if samples is not None:
        # Each sample a time drawn evenly over the window, and the
        # elements' states then.
        u = _uniforms(net, samples, seed, extra=1)
        moments = u[:, -1:] * ends[None, :]
        p, _ = net._held(
            *net._availabilities(moments.ravel(), net.models), hold
        )
        levels, rows = _simulated(
            net,
            np.array(_columns(net, p)).reshape(-1, samples, ends.size),
            u[:, :-1],
        )
        return _result(levels, rows, scalar)
    rbd = net._repaired
    horizon = float(ends.max()) if ends.size else 0.0
    curves = _event_curves._curves_to(rbd, ends)

    def rows_at(x: np.ndarray):
        q = net._with_fixed(_curves._nodes_down_at(curves, x), len(x))
        p, q = net._held({n: 1.0 - v for n, v in q.items()}, q, hold)
        return _exact(net, p, q, len(x), every=True)

    levels, rows = _repairable_capacity._mission_rows(
        rbd, list(curves.values()), rows_at, ends, horizon
    )
    return _result(levels, rows, scalar)
