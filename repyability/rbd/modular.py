"""The modular (series-parallel) decomposition behind the exact engine.

Before anything is evaluated, an RBD's diagram is reduced by collapsing the
parts that have a closed form into *modules*:

- a **series** chain: a node whose only successor has it as its only
  predecessor. The module works when all of its members work.
- a **parallel** group: nodes with the same predecessors, the same
  successors and the same ``k``, where every successor needs only one
  working predecessor. The module works when any member works.
- a **k-out-of-n** group: all the predecessors of a node that needs
  ``k >= 2`` of them, when they share their predecessors and ``k`` and feed
  only that node. The module works when at least ``k`` members work.
- a **bypassed** node: one whose only predecessor also feeds each of its
  successors directly, each needing only one working predecessor. Whether
  it works can never matter, so it is left out.

The rules are applied until none applies. Each is exact: the reduced
diagram works exactly when the original does. Every node ends up in at most
one module, so the members of a module are independent of everything
outside it, and a module's probability has a closed form in its members'.
What is left is either one module (or node) joining the input to the
output, which is the case for any series-parallel diagram, or a *core*: the
part of the diagram that is not series-parallel (e.g. a bridge), over
modules and single nodes. Only the core is worked out from its minimal path
sets, with the Shannon decomposition of ``shannon.py``; the core is usually
small, so large redundant diagrams stay fast. A diagram with no module at
all (e.g. a bridge of single nodes) is evaluated exactly as without the
reduction.

The decomposition is a tree of *terms*, stored in post-order (children
before their parents). A term is one of

- ``(NODE, name)``: an RBD node;
- ``(SERIES, children)`` and ``(PARALLEL, children)``;
- ``(KOON, children, k)``, with ``1 < k < len(children)``.

The children are the positions of other terms. Every probability is
computed together with its complement, both as sums of products of the
nodes' probabilities and complements, so neither loses precision however
close to 0 or 1 it is.

Each rule also keeps how much the diagram can carry, when its nodes have
capacities (see ``capacity.py``): a series chain carries the least of its
members' capacities, a parallel group the sum, and a bypassed node never
adds to what its predecessor already sends on directly. So the capacity
analysis works on the reduced diagram too, kept whole as a
:class:`FlowGraph`.
"""

import math
from collections import Counter, deque
from itertools import combinations, pairwise, product
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    Hashable,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from repyability.rbd import _compiled, bdd, shannon
from repyability.rbd._ordered_bdd import (
    FALSE,
    TRUE,
    OrderedBDD,
    critical_closures,
)
from repyability.rbd.min_path_sets import min_path_sets as find_min_path_sets
from repyability.rbd.rbd_graph import RBDGraph
from repyability.rbd.shannon import (
    _minimal_cut_sets,
    _shannon_plan,
    replay,
    room,
    value_and_gradient,
)
from repyability.utils.checks import structure_method

# The kinds of term.
NODE, SERIES, PARALLEL, KOON = 0, 1, 2, 3

# The reduced diagram's input and output vertices; its other vertices are
# term positions, from 0.
_SOURCE, _SINK = -1, -2

NO_PATHS = "RBD has no paths through! Need to re-evaluate the KooN nodes."

# The compiled structure function writes out the core's path (or cut) sets
# when they hold at most this many nodes in all, and loops over them if not.
_WRITTEN_OUT = 5000

#: How the core is decided: ``"paths"``, by the Shannon decomposition of
#: its minimal path sets, ``"bdd"``, by a binary decision diagram built
#: from its graph without listing them (see ``bdd.py``; #102), or
#: ``"auto"`` (the default, #103): the decision diagram for a core that may
#: have more than ``AUTO_PATHS`` minimal path sets, which multiply in a
#: meshed core while the diagram grows with the mesh's width, or whose path
#: sets, few but long, take more than ``shannon.STEP_LIMIT`` steps to work
#: through, or where a component drawn in several places is in line with a
#: part of its own at each (a shared cause; see ``_Drawn``); and the path
#: sets for any other. Read when a diagram is decomposed (on construction).
CORE_METHOD = "auto"
#: The most minimal path sets (as ``_path_count`` bounds them) for which
#: ``"auto"`` lists them: beyond, the decision diagram is several times
#: smaller and the listing slows (a hundred take about a tenth of a second
#: to decompose, four thousand about nine).
AUTO_PATHS = 100
#: The fewest steps in a core's plan for which, with numba installed, its
#: probabilities (and their gradient) are replayed compiled
#: (``_bdd_kernel``): the same replay (``shannon.replay``), so the same
#: values; below, replaying it in Python takes a few milliseconds, less
#: than loading the compiled replay does.
COMPILED_STEPS = 5000


class FlowGraph:
    """The reduced diagram, whole, for the capacity analysis.

    The structure function needs only the minimal path sets of what the
    reduction leaves, but the capacity needs the diagram itself: a
    component that can never decide whether the system works can still add
    to what it carries (through a k-out-of-n node that the system can also
    bypass). ``terms`` is the reduction's list of terms, in which each
    module comes after its members, with each node named by the component
    it stands for; a group that a node needs all of stays a k-out-of-n
    term here, with ``k`` its size, as it carries the sum of its members'
    capacities (the tree makes it a series module). ``vertices`` are the
    terms left, in topological order;
    two of them can stand for one component (a repeated node, drawn in two
    places). ``preds`` and ``k`` hold each vertex's predecessors
    (``_SOURCE`` for the input) and k, and ``sink_preds`` and ``sink_k``
    the output's.
    """

    def __init__(
        self,
        terms: Sequence[tuple],
        vertices: Sequence[int],
        preds: Sequence[tuple],
        k: Sequence[int],
        sink_preds: tuple,
        sink_k: int,
    ):
        self.terms = tuple(terms)
        self.vertices = tuple(vertices)
        self.preds = tuple(preds)
        self.k = tuple(k)
        self.sink_preds = sink_preds
        self.sink_k = sink_k
        self._cuts: Optional[List[tuple]] = None

    def cuts(self) -> List[tuple]:
        """The minimal sets of vertices whose removal leaves no path from
        the input to the output, taking every k as 1, each in topological
        order; none if an edge joins the input to the output directly. By
        the max-flow min-cut theorem the most the vertices can carry is the
        least total capacity of one of these sets."""
        if self._cuts is None:
            # Each vertex's minimal paths from the input, as vertex sets: a
            # path that holds another cannot be part of a minimal one.
            paths: Dict[int, list] = {_SOURCE: [frozenset()]}
            for v, preds in zip(self.vertices, self.preds):
                paths[v] = _minimal_sets(
                    p | {v} for u in preds for p in paths[u]
                )
            ends = _minimal_sets(p for u in self.sink_preds for p in paths[u])
            order = {v: i for i, v in enumerate(self.vertices)}
            try:
                plan = _shannon_plan(ends)
            except bdd.TooLarge as error:
                raise bdd.TooLarge(
                    "The diagram is too meshed for its capacity to be worked "
                    "out: its minimal cut sets take more than "
                    f"{shannon.STEP_LIMIT:,} steps to find "
                    "(repyability.rbd.shannon.STEP_LIMIT). Work out the "
                    "capacity of its parts instead, or, where a shock of a "
                    "large group is held, hold none."
                ) from error
            self._cuts = (
                []
                if frozenset() in ends
                else sorted(
                    tuple(sorted(cut, key=order.__getitem__))
                    for cut in _minimal_cut_sets(plan)
                )
            )
        return self._cuts


class Decomposition:
    """An RBD's structure function as a tree of modules over a core.

    Built by :func:`decompose`. ``terms`` is the tree, in post-order. The
    system is one of: ``root``, the position of the term joining the input
    to the output; the ``core``, given by its minimal path sets over the
    positions of its terms; or neither, when the system always works (e.g.
    an edge joins the input to the output directly). ``nodes`` are the
    nodes in the tree: the relevant ones. Every other node is in no minimal
    path set. ``flow`` is the reduced diagram whole, for the capacity
    analysis (None for a structure that is not reduced).
    """

    def __init__(
        self,
        terms: Sequence[tuple],
        root: Optional[int] = None,
        core: Optional[Iterable[Iterable[int]]] = None,
        flow: Optional[FlowGraph] = None,
        plan: Optional[tuple] = None,
        graph: Sequence[tuple] = (),
    ):
        self.terms = list(terms)
        self.root = root
        self._core: Optional[List[tuple]] = (
            None if core is None else [tuple(ps) for ps in core]
        )
        self.always_works = root is None and core is None and plan is None
        self.nodes = frozenset(t[1] for t in self.terms if t[0] == NODE)
        self.flow = flow
        # A core given as a decision diagram built from its graph (see
        # bdd.py) rather than by its path sets, which are then found from
        # it only when asked for.
        self.from_graph = plan is not None
        # That graph, for the lifetimes: each vertex in turn, the output
        # last, as the places of what feeds it (0 the input, then the
        # vertices), how many of them it needs, and the terms it needs.
        self._graph = list(graph)
        self._core_plan: Optional[tuple] = plan
        self._core_cut_sets: Optional[List[tuple]] = None
        self._functions: Dict[str, Callable] = {}
        # The Shannon decomposition of each core term's cut sets less the
        # term (see ``failed_cut_sets``), and the dual decomposition.
        self._cut_plan: Optional[tuple] = None
        self._dual: Optional["Decomposition"] = None
        # The core's plan as ``replay`` takes it (``_plan_rows``), and as
        # ``_bdd_kernel`` does (``_compiled_terms``).
        self._plan_arrays: Optional[tuple] = None
        self._kernel_plan: Optional[tuple] = None

    @property
    def core(self) -> Optional[List[tuple]]:
        """The core's minimal path sets, over term positions (None without
        a core); for a core decided from its graph, found from its decision
        diagram on first use."""
        if self._core is None and self.from_graph:
            assert self._core_plan is not None
            self._core = sorted(
                tuple(sorted(s)) for s in bdd.path_sets(self._core_plan)
            )
        return self._core

    def __getstate__(self) -> dict:
        # The compiled structure functions cannot be pickled; they are
        # compiled again on first use.
        state = dict(self.__dict__)
        state["_functions"] = {}
        return state

    # -- the core ----------------------------------------------------------

    def core_plan(self) -> tuple:
        """The Shannon decomposition of the core, over term positions."""
        if self._core_plan is None:
            assert self.core is not None
            self._core_plan = _shannon_plan(frozenset(s) for s in self.core)
        return self._core_plan

    def solvable_from_paths(self) -> bool:
        """Whether the core's minimal path sets can be worked through within
        ``shannon.STEP_LIMIT`` (True without a core)."""
        if self.core is not None:
            try:
                self.core_plan()
            except bdd.TooLarge:
                return False
        return True

    def core_cut_sets(self, max_order: Optional[int] = None) -> List[tuple]:
        """The core's minimal cut sets, over term positions (with
        ``max_order``, those of at most that many terms)."""
        if max_order is not None:
            return [
                tuple(sorted(cut))
                for cut in _minimal_cut_sets(
                    self.core_plan(), max_order=max_order
                )
            ]
        if self._core_cut_sets is None:
            self._core_cut_sets = [
                tuple(sorted(cut))
                for cut in _minimal_cut_sets(self.core_plan())
            ]
        return self._core_cut_sets

    # -- probabilities -----------------------------------------------------

    def _forward(self, p: Dict, q: Optional[Dict]) -> tuple[list, list]:
        """Every term's probability of working and of failing."""
        R: list = [None] * len(self.terms)
        Q: list = [None] * len(self.terms)
        for i, term in enumerate(self.terms):
            kind = term[0]
            if kind == NODE:
                R[i] = p[term[1]]
                Q[i] = 1 - R[i] if q is None else q[term[1]]
            elif kind == SERIES:
                # Fails at the first failed member: q1 + r1 q2 + r1 r2 q3...
                first, *rest = term[1]
                works, fails = R[first], Q[first]
                for c in rest:
                    fails = fails + works * Q[c]
                    works = works * R[c]
                R[i], Q[i] = works, fails
            elif kind == PARALLEL:
                # Works at the first working member: r1 + q1 r2 + q1 q2 r3...
                first, *rest = term[1]
                works, fails = R[first], Q[first]
                for c in rest:
                    works = works + fails * R[c]
                    fails = fails * Q[c]
                R[i], Q[i] = works, fails
            else:
                # below[j]: the probability that exactly j of the members so
                # far work (j < k); above: that at least k do.
                children, k = term[1], term[2]
                below: list = [1.0] + [0.0] * (k - 1)
                above: Any = 0.0
                for c in children:
                    above = above + below[k - 1] * R[c]
                    for j in range(k - 1, 0, -1):
                        below[j] = below[j] * Q[c] + below[j - 1] * R[c]
                    below[0] = below[0] * Q[c]
                R[i], Q[i] = above, sum(below)
        return R, Q

    def _plan_rows(self) -> tuple:
        """The core's plan as ``shannon.replay`` takes it: each step's
        pivot (a term's position), active and inactive slot."""
        # (A decomposition saved before the arrays were kept has none.)
        rows = getattr(self, "_plan_arrays", None)
        if rows is None or len(rows) != 3:
            steps, _ = self.core_plan()
            rows = self._plan_arrays = (
                [pivot for pivot, _, _ in steps],
                [a for _, a, _ in steps],
                [b for _, _, b in steps],
            )
        return rows

    def _compiled_terms(self, R: list, Q: list, shape) -> Optional[tuple]:
        """The core's plan as ``_bdd_kernel`` takes it (made once), the
        terms it branches on, and their probabilities of working and
        failing as arrays (a row per value, a column per term); None if
        the plan is too small to be worth compiling (``COMPILED_STEPS``),
        numba is not installed, or the probabilities are not plain numbers
        (traced by autograd, say)."""
        pivots = self._plan_rows()[0]
        if len(pivots) < COMPILED_STEPS or not _compiled.available():
            return None
        from repyability.rbd import _bdd_kernel

        kernel = getattr(self, "_kernel_plan", None)
        if kernel is None:
            kernel = self._kernel_plan = _bdd_kernel.plan(*self._plan_rows())
        plan, used = kernel
        size = 1 if shape is None else int(np.prod(shape))
        works = np.empty((size, len(used)))
        fails = np.empty((size, len(used)))
        for j, t in enumerate(used):
            for table, value in ((works, R[t]), (fails, Q[t])):
                if not isinstance(value, (float, int, np.number, np.ndarray)):
                    return None
                array = np.asarray(value)
                if array.dtype.kind not in "fiu":
                    return None
                table[:, j] = np.broadcast_to(array, shape or ()).reshape(-1)
        return plan, used, works, fails

    def _parts(self, R: list, Q: list, shape) -> Optional[list]:
        """The terms' probabilities as so few points at a time that the
        replay, which keeps a value for each step at each, holds no more than
        ``bdd.AT_ONCE`` of them, ``(points, R, Q)`` each; None if it may take
        them all at once."""
        size = 1 if shape is None else int(np.prod(shape))
        pivots = self._plan_rows()[0]
        step = max(1, bdd.AT_ONCE // len(pivots))
        if size <= step:
            return None

        def part(values: list, points: slice) -> list:
            out = list(values)
            for t in set(pivots):
                whole = np.broadcast_to(values[t], shape).reshape(-1)
                out[t] = whole[points]
            return out

        return [
            (
                min(step, size - i),
                part(R, slice(i, i + step)),
                part(Q, slice(i, i + step)),
            )
            for i in range(0, size, step)
        ]

    def _core_value(self, R: list, Q: list, fails: bool, shape) -> Any:
        """The core's probability of working (or, with ``fails``, of
        failing), from its terms' probabilities. The complement uses the
        same decomposition with the outcomes swapped, so it too is a sum of
        products and keeps its relative precision. Replayed compiled for a
        large plan (``COMPILED_STEPS``), with the same values."""
        root = self.core_plan()[1]
        compiled = self._compiled_terms(R, Q, shape)
        if compiled is not None:
            from repyability.rbd import _bdd_kernel

            plan, _, works, failing = compiled
            value = _bdd_kernel.replay(plan, root, works, failing, fails)
            return float(value[0]) if shape is None else value.reshape(shape)
        parts = self._parts(R, Q, shape)
        if parts is not None:
            values = [self._core_value(r, q, fails, n) for n, r, q in parts]
            return np.concatenate(values).reshape(shape)
        pivots, actives, inactives = self._plan_rows()
        zero: Any = 0.0 if shape is None else np.zeros(shape)
        one: Any = 1.0 if shape is None else np.ones(shape)
        ends = (one, zero) if fails else (zero, one)
        values = room(len(pivots), *ends)
        return replay(pivots, actives, inactives, root, R, Q, values)

    def probabilities(
        self,
        p: Dict,
        q: Optional[Dict] = None,
        shape=None,
        works: bool = True,
        fails: bool = True,
    ) -> tuple[Any, Any]:
        """The probabilities that the system works and that it fails.

        ``p`` holds each node's probability of working (floats, or arrays
        of shape ``shape``) and ``q`` their complements, by default
        ``1 - p``; pass them when they are known more precisely. Only the
        nodes in ``nodes`` are used. ``works`` and ``fails`` say which of
        the two are needed: the other may come back as None.
        """
        if self.always_works:
            if shape is None:
                return 1.0, 0.0
            return np.ones(shape), np.zeros(shape)
        R, Q = self._forward(p, q)
        if self.root is not None:
            return R[self.root], Q[self.root]
        return (
            self._core_value(R, Q, False, shape) if works else None,
            self._core_value(R, Q, True, shape) if fails else None,
        )

    def value_and_gradient(
        self, p: Dict[Any, Any], q: Dict[Any, Any], shape=None
    ) -> tuple[Any, Any, Dict[Any, Any]]:
        """For the nodes' probabilities ``p`` and their complements ``q``
        (single probabilities, or arrays of shape ``shape``): the
        probability that the system works, that it fails, and the
        derivative of the first with respect to each node's probability
        (its Birnbaum importance; nodes it does not depend on may be
        missing). All three keep their full relative precision: through
        the modules, the derivative is a product of the modules' own
        derivatives, each a product or a sum of products of their members'
        probabilities; in the core, it is taken from whichever of the
        probabilities of working and of failing is the smaller (element by
        element), so that it is a difference of small values, not of
        values near 1."""
        if self.always_works:
            if shape is None:
                return 1.0, 0.0, {}
            return np.ones(shape), np.zeros(shape), {}
        R, Q = self._forward(p, q)
        works, fails, slopes = self.from_the_top(R, Q, shape)
        gradient, _ = self.slopes_under(slopes, R, Q)
        return works, fails, gradient

    def from_the_top(self, R, Q, shape=None) -> tuple[Any, Any, dict]:
        """The probabilities that the system works and that it fails, from
        its terms' probabilities of working ``R`` and of failing ``Q``, and
        the derivative of the first with respect to the root's probability of
        working, or to those of the core's terms (see ``value_and_gradient``;
        one it does not depend on may be missing)."""
        if self.root is not None:
            return R[self.root], Q[self.root], {self.root: 1.0}
        works, d_works = self._core_gradient(R, Q, (0.0, 1.0), shape)
        fails, d_fails = self._core_gradient(R, Q, (1.0, 0.0), shape)
        # From whichever end is accurate: a difference of two values
        # near 1 would cancel.
        if np.ndim(works) == 0 and np.ndim(fails) == 0:
            if works <= fails:
                return works, fails, d_works
            return works, fails, {c: -d for c, d in d_fails.items()}
        from_works = np.asarray(works) <= np.asarray(fails)
        return (
            works,
            fails,
            {
                c: np.where(from_works, d, -d_fails[c])
                for c, d in d_works.items()
            },
        )

    def slopes_under(
        self, slopes: Dict[int, Any], R, Q, whole: Collection[int] = ()
    ) -> tuple[Dict[Any, Any], Dict[int, Any]]:
        """The derivative of a value with respect to the probability of
        working of each node under the terms ``slopes``, from its derivatives
        with respect to theirs: through the modules, products of their own
        derivatives (the terms' probabilities of working ``R`` and of failing
        ``Q``). It stops at the terms ``whole``, whose own are given beside,
        by their positions."""
        gradient: Dict[Any, Any] = {}
        stopped: Dict[int, Any] = {}
        left = list(slopes.items())
        while left:
            i, slope = left.pop()
            term = self.terms[i]
            kind = term[0]
            if i in whole:
                stopped[i] = slope
                continue
            if kind == NODE:
                gradient[term[1]] = slope
                continue
            children = term[1]
            if kind == SERIES:
                partials = _products_of_others([R[c] for c in children])
            elif kind == PARALLEL:
                partials = _products_of_others([Q[c] for c in children])
            else:
                partials = _koon_partials(
                    [R[c] for c in children], [Q[c] for c in children], term[2]
                )
            left += [(c, slope * d) for c, d in zip(children, partials)]
        return gradient, stopped

    def _core_gradient(self, R: list, Q: list, terminals, shape) -> tuple:
        """The core's plan's value and its derivative with respect to each
        term's probability (``shannon.replay_gradient``), compiled for a
        large plan, with the same values."""
        pivots, actives, inactives = self._plan_rows()
        root = self.core_plan()[1]
        compiled = self._compiled_terms(R, Q, shape)
        parts = None if compiled else self._parts(R, Q, shape)
        if parts is not None:
            done = [
                self._core_gradient(r, q, terminals, n) for n, r, q in parts
            ]

            def whole(of: Iterable) -> np.ndarray:
                return np.concatenate(list(of)).reshape(shape)

            return whole(value for value, _ in done), {
                t: whole(slopes[t] for _, slopes in done) for t in done[0][1]
            }
        if compiled is None:
            value, gradient, reached = value_and_gradient(
                pivots,
                actives,
                inactives,
                root,
                R,
                Q,
                terminals[0],
                terminals[1],
                len(R),
            )
            return value, {t: gradient[t] for t in range(len(R)) if reached[t]}
        from repyability.rbd import _bdd_kernel

        plan, used, works, fails = compiled
        value, gradient, has = _bdd_kernel.replay_gradient(
            plan, root, works, fails, terminals
        )
        if shape is None:
            return float(value[0]), {
                used[j]: float(gradient[j, 0])
                for j in np.flatnonzero(has).tolist()
            }
        return value.reshape(shape), {
            used[j]: gradient[j].reshape(shape)
            for j in np.flatnonzero(has).tolist()
        }

    def failed_cut_sets(
        self, p: Dict[Any, Any], q: Dict[Any, Any], shape=None
    ) -> Dict[Any, Any]:
        """For the nodes' probabilities of working ``p`` and of failing
        ``q`` (as for ``value_and_gradient``): for each node, the
        probability that some minimal cut set containing it has failed
        (every node in it), the numerator of its exact Fussell-Vesely
        importance. Nodes in no minimal cut set are missing.

        A module's members share no node, so its minimal cut sets join
        its members' (see ``_families``): a series module's are its
        members', so one containing node ``i`` is one of the member's that
        contains it; a parallel module's join one of each member's, so one
        containing ``i`` has failed when the member's has and every other
        member has failed; a k-out-of-n module's join those of
        ``n - k + 1`` members, so when the member's has and at least
        ``n - k`` of the others have failed. Down the tree, the probability
        is the node's probability of failing times such factors, as its
        Birnbaum importance is a product of the modules' derivatives. In a
        core, a term's factor is the probability that, for some minimal
        cut set of the core containing the term, every other term in it has
        failed: a union, worked out by the Shannon decomposition of those
        sets, failing for working. Every factor is a product or a sum of
        products, so a small probability keeps its precision."""
        if self.always_works:
            return {}
        R, Q = self._forward(p, q)
        # None: a term in no minimal cut set.
        factor: list = [None] * len(self.terms)
        if self.root is not None:
            factor[self.root] = 1.0
        else:
            terms, steps, roots = self._core_cut_plan()
            values: list = [
                0.0 if shape is None else np.zeros(shape),
                1.0 if shape is None else np.ones(shape),
            ]
            for pivot, failed, works in steps:
                values.append(
                    Q[pivot] * values[failed] + R[pivot] * values[works]
                )
            for t, root in zip(terms, roots):
                factor[t] = values[root]
        out: Dict[Any, Any] = {}
        for i in range(len(self.terms) - 1, -1, -1):
            a = factor[i]
            if a is None:
                continue
            term = self.terms[i]
            if term[0] == NODE:
                out[term[1]] = a * Q[i]
                continue
            children = term[1]
            if term[0] == SERIES:
                shares: list = [1.0] * len(children)
            elif term[0] == PARALLEL:
                shares = _products_of_others([Q[c] for c in children])
            else:
                shares = _koon_cut_shares(
                    [R[c] for c in children], [Q[c] for c in children], term[2]
                )
            for c, d in zip(children, shares):
                factor[c] = a * d
        return out

    def _core_cut_plan(self) -> tuple[list, list, list]:
        """The core's terms in some minimal cut set, and one decision
        diagram of, for each, the probability that for some minimal cut set
        of the core containing it every other term in it has failed:
        ``(terms, steps, roots)``, each step ``(term, slot if it failed,
        slot if it works)``.

        Such a cut set exists when the term is critical (the core works
        with it and fails without it) with some of the failed terms
        working again: the term's *critical* function, ``φ(t works) and
        not φ(t fails)``, closed upward (``ψ(x) = 1`` when ``ψ(x') = 1`` for
        some ``x'`` with every working term of ``x`` working). Both are
        worked out on the core's ordered decision diagram (see
        ``_ordered_bdd``), which stays small where the cut sets multiply:
        thirty rungs of a ladder of bridges took 19 seconds through the
        union of each term's cut sets (before #172)."""
        if self._cut_plan is None:
            self._cut_plan = _critical_closures(self.core_plan())
        return self._cut_plan

    def dual(self) -> "Decomposition":
        """The decomposition of the dual structure, which works unless every
        node of some minimal path set of this one has failed: series and
        parallel modules swap, a k-out-of-n module needs ``n - k + 1``, and
        the core's minimal path and cut sets swap. Its minimal cut sets are
        this structure's minimal path sets. Not for a structure that always
        works (whose dual never does)."""
        if self.always_works:
            raise ValueError("A structure that always works has no dual.")
        if self._dual is None:
            terms: list = []
            for term in self.terms:
                if term[0] == SERIES:
                    terms.append((PARALLEL, term[1]))
                elif term[0] == PARALLEL:
                    terms.append((SERIES, term[1]))
                elif term[0] == KOON:
                    terms.append((KOON, term[1], len(term[1]) - term[2] + 1))
                else:
                    terms.append(term)
            if self.root is not None:
                self._dual = Decomposition(terms, root=self.root)
            else:
                self._dual = Decomposition(terms, core=self.core_cut_sets())
                self._dual._core_cut_sets = list(self.core or [])
        return self._dual

    # -- the structure function --------------------------------------------

    def works(self, status, method: str = "p") -> bool:
        """Whether the system works, given whether each node works (truthy)
        or has failed (falsy). ``method`` says whether the core is checked
        through its minimal path sets (``"p"``) or cut sets (``"c"``)."""
        return self.structure_function(method)(status)

    def structure_function(self, method: str = "p") -> Callable:
        """The compiled structure function behind :meth:`works`, for callers
        (the simulations) that evaluate it at every event: ``function(status)``
        is ``works(status, method)``."""
        method = structure_method(method)
        function = self._functions.get(method)
        if function is None:
            function = self._functions[method] = self._structure_function(
                method
            )
        return function

    def _structure_function(self, method: str) -> Callable:
        """The structure function compiled to a Python function: one line
        per module, and the core's path (or cut) sets written out as ``or``
        of ``and`` (or ``and`` of ``or``). The simulations call it at every
        event, and this is several times faster than walking the tree."""
        names: list = []
        slot: Dict[Hashable, int] = {}
        lines: list = []
        value: Dict[int, str] = {}
        for i, term in enumerate(self.terms):
            if term[0] == NODE:
                if term[1] not in slot:
                    slot[term[1]] = len(names)
                    names.append(term[1])
                value[i] = f"s[n{slot[term[1]]}]"
                continue
            members = [value[c] for c in term[1]]
            if term[0] == SERIES:
                lines.append(f"m{i} = " + " and ".join(members))
            elif term[0] == PARALLEL:
                lines.append(f"m{i} = " + " or ".join(members))
            else:
                lines.append(
                    f"m{i} = sum(map(bool, ({', '.join(members)},)))"
                    f" >= {term[2]}"
                )
            value[i] = f"m{i}"
        namespace: Dict[str, Any] = {"names": tuple(names)}
        if self.always_works:
            result = "True"
        elif self.root is not None:
            result = value[self.root]
        elif self.from_graph:
            # One decision per variable on the way from the root.
            steps, root = self.core_plan()
            used = sorted({pivot for pivot, _, _ in steps})
            index = {c: j for j, c in enumerate(used)}
            namespace["walk"] = bdd.walk
            namespace["plan"] = (
                [(index[p], a, i) for p, a, i in steps],
                root,
            )
            lines.append(
                "v = (" + "".join(value[c] + ", " for c in used) + ")"
            )
            result = "walk(plan, v)"
        else:
            sets = self.core if method == "p" else self.core_cut_sets()
            inner, outer = (
                (" and ", " or ") if method == "p" else (" or ", " and ")
            )
            if sum(map(len, sets or [])) <= _WRITTEN_OUT:
                result = outer.join(
                    "(" + inner.join(value[c] for c in group) + ")"
                    for group in sets or []
                )
            else:
                # Too many to write out: loop over them instead.
                terms = sorted(set().union(*sets or []))
                index = {c: j for j, c in enumerate(terms)}
                namespace["groups"] = [
                    tuple(index[c] for c in group) for group in sets or []
                ]
                lines.append(
                    "v = (" + "".join(value[c] + ", " for c in terms) + ")"
                )
                if method == "p":
                    result = "any(all(map(v.__getitem__, g)) for g in groups)"
                else:
                    result = "all(any(map(v.__getitem__, g)) for g in groups)"
        lines.append(f"return True if {result} else False")
        arguments = "".join(f", n{j}=names[{j}]" for j in range(len(names)))
        source = f"def works(s{arguments}):\n" + "".join(
            f"    {line}\n" for line in lines
        )
        exec(source, namespace)  # the source is built from the tree alone
        return namespace["works"]

    def lifetime(self, lifetimes: Dict, size: int) -> np.ndarray:
        """The system's lifetime in each sample, from each node's: a series
        module fails at its first failure, a parallel one at its last, a
        k-out-of-n one at the failure that leaves fewer than k working, and
        the core when its last minimal path set breaks."""
        if self.always_works:
            return np.full(size, np.inf)
        values: list = [None] * len(self.terms)
        for i, term in enumerate(self.terms):
            kind = term[0]
            if kind == NODE:
                values[i] = lifetimes[term[1]]
                continue
            members = [values[c] for c in term[1]]
            if kind == SERIES:
                values[i] = np.min(members, axis=0)
            elif kind == PARALLEL:
                values[i] = np.max(members, axis=0)
            else:
                # The k-th longest of the members' lifetimes.
                values[i] = np.sort(members, axis=0)[len(members) - term[2]]
        if self.root is not None:
            return np.asarray(values[self.root], dtype=float)
        if self.from_graph:
            return self._graph_lifetime(values, size)
        out = np.full(size, -np.inf)
        for path_set in self.core or []:
            path_life = np.full(size, np.inf)
            for c in path_set:
                path_life = np.minimum(path_life, values[c])
            out = np.maximum(out, path_life)
        return out

    def _graph_lifetime(self, values: list, size: int) -> np.ndarray:
        """The core's lifetime from its terms' by its graph, in a step for
        each edge, where its decision diagram may take many for each vertex:
        a vertex is reached until one of its terms fails or fewer than ``k``
        of what feeds it are, the ``k``-th latest of their times."""
        reached = [np.full(size, np.inf)]
        for feeds, k, terms in self._graph:
            times = [reached[u] for u in feeds]
            until = (
                times[0]
                if len(times) == 1
                else np.sort(times, axis=0)[len(times) - k]
            )
            for c in terms:
                until = np.minimum(until, values[c])
            reached.append(until)
        return np.asarray(reached[-1], dtype=float)

    # -- path and cut sets -------------------------------------------------

    def _families(self, paths: bool, max_order: Optional[int] = None) -> list:
        """Every term's minimal path sets (or cut sets), over nodes. The
        members of a module share no node, so combining one minimal set of
        each needed member gives a minimal set of the module. With
        ``max_order``, those of at most that many nodes."""
        families: list = [None] * len(self.terms)
        for i, term in enumerate(self.terms):
            kind = term[0]
            if kind == NODE:
                families[i] = [frozenset([term[1]])]
                continue
            members = [families[c] for c in term[1]]
            if kind == KOON:
                # k working members, or n - k + 1 failed ones.
                size = term[2] if paths else len(members) - term[2] + 1
                if max_order is not None and size > max_order:
                    families[i] = []
                    continue
                families[i] = [
                    s
                    for chosen in combinations(members, size)
                    for s in _joint(chosen, max_order)
                ]
            elif (kind == SERIES) == paths:
                # Every member is needed.
                families[i] = _joint(members, max_order)
            else:
                # Any one member will do.
                families[i] = [s for family in members for s in family]
        return families

    def _sets(
        self, paths: bool, max_order: Optional[int] = None
    ) -> set[frozenset]:
        if self.always_works:
            return {frozenset()} if paths else set()
        families = self._families(paths, max_order)
        if self.root is not None:
            return set(families[self.root])
        core = self.core if paths else self.core_cut_sets(max_order)
        return {
            s
            for chosen in core or []
            for s in _joint([families[c] for c in chosen], max_order)
        }

    def count_sets(self, paths: bool) -> int:
        """How many minimal path sets (or cut sets) there are, counted
        without listing them: a series module's path sets multiply its
        members' and a parallel module's add (and the other way round for
        cut sets), a k-out-of-n module sums the products over each choice
        of members it needs, and a core multiplies over each of its sets
        of terms. No two of the terms so joined share a node (one drawn
        in several places is a term of its own), so no set is counted
        twice and the count is exact: proven in Lean
        (``docs/proofs/lean``, ``count_eq``)."""
        if self.always_works:
            return 1 if paths else 0
        counts: list = [0] * len(self.terms)
        for i, term in enumerate(self.terms):
            if term[0] == NODE:
                counts[i] = 1
                continue
            members = [counts[c] for c in term[1]]
            if term[0] == KOON:
                size = term[2] if paths else len(members) - term[2] + 1
                counts[i] = sum(
                    math.prod(chosen) for chosen in combinations(members, size)
                )
            elif (term[0] == SERIES) == paths:
                counts[i] = math.prod(members)
            else:
                counts[i] = sum(members)
        if self.root is not None:
            return counts[self.root]
        core = self.core if paths else self.core_cut_sets()
        return sum(
            math.prod(counts[c] for c in chosen) for chosen in core or []
        )

    def depth(self) -> int:
        """How deeply modules nest: 0 for a single node, 1 for a series,
        parallel or k-out-of-n group of nodes, one more for each module
        held in another. A core counts as one module over its terms."""
        if self.always_works or not self.terms:
            return 0
        levels: list = [0] * len(self.terms)
        for i, term in enumerate(self.terms):
            if term[0] != NODE:
                levels[i] = 1 + max(levels[c] for c in term[1])
        if self.root is not None:
            return levels[self.root]
        return 1 + max(
            (levels[c] for chosen in self.core or [] for c in chosen),
            default=0,
        )

    def path_sets(self) -> set[frozenset]:
        """The minimal path sets, over nodes."""
        return self._sets(True)

    def cut_sets(self, max_order: Optional[int] = None) -> set[frozenset]:
        """The minimal cut sets, over nodes. With ``max_order``, those of
        at most that many nodes, a larger one left at the module (or the
        core's step) where it grows past it, so that what is worked out is
        what is asked for."""
        return self._sets(False, max_order)


def pivots_in_turn(plan: tuple) -> list:
    """The variables a plan decides (``core_plan``'s format), in the order
    that a walk from the root first meets them: a plan built from the graph
    is ordered so, and stays as small."""
    steps, top = plan
    order: Dict[Any, None] = {}
    queue, seen = deque([top]), {0, 1}
    while queue:
        slot = queue.popleft()
        if slot in seen:
            continue
        seen.add(slot)
        pivot, active, inactive = steps[slot - 2]
        order.setdefault(pivot)
        queue.extend((active, inactive))
    return list(order)


def _critical_closures(plan: tuple) -> tuple[list, list, list]:
    """For the structure a plan decides (``core_plan``'s format), each
    variable it depends on, and one plan, in ``failed_cut_sets``' format
    (``(variable, slot if failed, slot if working)``), of the probability
    that some minimal cut set holding it has every other member failed:
    ``(variables, steps, roots)``. See ``Decomposition._core_cut_plan``."""
    steps, top = plan
    order = {v: i for i, v in enumerate(pivots_in_turn(plan))}
    named = {i: v for v, i in order.items()}
    d = OrderedBDD()
    made = [FALSE, TRUE]
    for pivot, active, inactive in steps:
        made.append(
            d.ite(
                d.node(order[pivot], FALSE, TRUE), made[active], made[inactive]
            )
        )
    variables, roots = critical_closures(d, made[top])
    plan_steps, slots = d.plan(roots, named.__getitem__)
    return (
        [named[v] for v in variables],
        [(p, inactive, active) for p, active, inactive in plan_steps],
        slots,
    )


def _minimal_sets(sets: Iterable[frozenset]) -> list:
    """The distinct sets that contain no other."""
    kept: list = []
    for s in sorted(set(sets), key=len):
        if not any(k <= s for k in kept):
            kept.append(s)
    return kept


def _joint(
    families: Sequence[Sequence[frozenset]], max_order: Optional[int] = None
) -> list:
    """One set from each family, joined, in every combination. With
    ``max_order``, those of at most that many nodes (the families share
    none): a combination is dropped as soon as the smallest sets of the
    families still to join would take it past."""
    if max_order is None:
        return [frozenset().union(*chosen) for chosen in product(*families)]
    if not all(families):
        return []
    smallest = [min(map(len, family)) for family in families]
    to_come = sum(smallest)
    joined: list = [frozenset()]
    for family, least in zip(families, smallest):
        to_come -= least
        joined = [
            s | more
            for s in joined
            for more in family
            if len(s) + len(more) + to_come <= max_order
        ]
    return joined


def _products_of_others(values: Sequence[Any]) -> list:
    """For each value, the product of all the others (with no division, so
    zeros are fine)."""
    n = len(values)
    before: list = [1.0] * n
    after: list = [1.0] * n
    for i in range(1, n):
        before[i] = before[i - 1] * values[i - 1]
    for i in range(n - 2, -1, -1):
        after[i] = after[i + 1] * values[i + 1]
    return [b * a for b, a in zip(before, after)]


def _others_working(
    R: Sequence[Any], Q: Sequence[Any], counts: Iterable[int]
) -> list:
    """For each of ``n`` independent members working with probabilities
    ``R`` (failing with ``Q``): the probabilities that exactly ``j`` of the
    others work, for each ``j`` in ``counts``, each a sum of products."""
    counts = list(counts)
    n = len(R)

    def distributions(order: Iterable[int]) -> list:
        # dists[m][j]: the probability that exactly j of the first m
        # members taken in ``order`` work.
        dists = [[1.0]]
        for i in order:
            last = dists[-1]
            new = [0.0] * (len(last) + 1)
            for j, value in enumerate(last):
                new[j] += value * Q[i]
                new[j + 1] += value * R[i]
            dists.append(new)
        return dists

    before = distributions(range(n))
    after = distributions(range(n - 1, -1, -1))
    out = []
    for i in range(n):
        b, a = before[i], after[n - 1 - i]
        out.append(
            [
                sum(
                    b[x] * a[j - x]
                    for x in range(len(b))
                    if 0 <= j - x < len(a)
                )
                for j in counts
            ]
        )
    return out


def _koon_partials(R: Sequence[float], Q: Sequence[float], k: int) -> list:
    """For each member of a k-out-of-n module, the derivative of the
    module's probability of working with respect to the member's: the
    probability that exactly ``k - 1`` of the others work."""
    return [exactly[0] for exactly in _others_working(R, Q, [k - 1])]


def _koon_cut_shares(R: Sequence[Any], Q: Sequence[Any], k: int) -> list:
    """For each member of a k-out-of-n module, the probability that at most
    ``k - 1`` of the others work (at least ``n - k`` have failed): with a
    cut set of the member failed, one of the module's has then failed."""
    return [sum(exactly) for exactly in _others_working(R, Q, range(k))]


class GraphStructure(Decomposition):
    """The structure of a diagram whose core is too meshed to work out
    exactly (its decision diagram needs more than ``bdd.STEP_LIMIT``
    states, #172), from its graph alone: whether the system works, and
    how long it lasts, by following the diagram from the input (a node is
    reached while it works and at least ``k`` of its predecessors are),
    which is all the simulations need. Everything exact (the
    probabilities, the importance measures, the path and cut sets, the
    capacity) refuses, with ``reason``.

    ``aliases`` maps a repeated node to the component it stands for, and
    the ``perfect`` nodes (a ``RepairableRBD``'s junctions) always work.
    It stands in for a ``Decomposition``, every method of which that needs
    the structure worked out refusing.
    """

    always_works = False
    root = None
    from_graph = False
    flow = None

    def __init__(
        self,
        graph: RBDGraph,
        input_node,
        output_node,
        aliases: Optional[Dict[Hashable, Hashable]],
        perfect: Iterable[Hashable],
        reason: str,
    ):
        import networkx as nx

        aliases = aliases or {}
        always = frozenset(perfect) | {output_node}
        self.reason = reason
        self.terms: list = []
        self._input, self._output = input_node, output_node
        self._order = [
            v for v in nx.topological_sort(graph) if v != input_node
        ]
        self._preds = [tuple(graph.predecessors(v)) for v in self._order]
        self._k = [graph.nodes[v]["k"] for v in self._order]
        # The component each vertex stands for; None for one always working.
        self._of = [
            (
                None
                if v in always or aliases.get(v, v) in always
                else aliases.get(v, v)
            )
            for v in self._order
        ]
        self.nodes = frozenset(c for c in self._of if c is not None)

    def _refuse(self, *args, **kwargs):
        raise NotImplementedError(self.reason)

    probabilities = value_and_gradient = failed_cut_sets = _refuse
    path_sets = cut_sets = core_plan = core_cut_sets = dual = _refuse

    @property
    def core(self):
        raise NotImplementedError(self.reason)

    def works(self, status, method: str = "p") -> bool:
        """Whether the system works, given whether each node works."""
        return self.structure_function(method)(status)

    def structure_function(self, method: str = "p") -> Callable:
        """``function(status)``, whether the system works given whether
        each node works (``method`` changes nothing here)."""
        steps = list(zip(self._order, self._preds, self._k, self._of))
        source, output = self._input, self._output

        def works(s) -> bool:
            reached = {source: True}
            for v, preds, k, component in steps:
                reached[v] = sum(1 for u in preds if reached[u]) >= k and (
                    component is None or bool(s[component])
                )
            return reached[output]

        return works

    def lifetime(self, lifetimes: Dict, size: int) -> np.ndarray:
        """The system's lifetime in each sample, from each node's: a node
        is reached until it fails or fewer than ``k`` of its predecessors
        are, the ``k``-th latest of their times."""
        reach: Dict[Hashable, np.ndarray] = {
            self._input: np.full(size, np.inf)
        }
        for v, preds, k, component in zip(
            self._order, self._preds, self._k, self._of
        ):
            times = [reach[u] for u in preds]
            if len(times) == 1:
                kth = times[0]
            else:
                kth = np.sort(times, axis=0)[len(times) - k]
            reach[v] = (
                kth
                if component is None
                else np.minimum(kth, lifetimes[component])
            )
        return np.asarray(reach[self._output], dtype=float)


class _Reduction:
    """The reduction rules, applied to a working copy of the diagram whose
    vertices are term positions (and the input and output).

    The ``pinned`` nodes (those that stand for a component drawn in more
    than one place) never become members of a module: a module's closed
    form assumes its members are independent of everything outside it.
    They may still be bypassed: an appearance that can never make a
    difference is dropped, whichever component it stands for."""

    def __init__(
        self,
        graph: RBDGraph,
        input_node,
        output_node,
        pinned: Iterable[Hashable] = (),
    ):
        self.terms: list = []
        vertex: Dict[Hashable, int] = {input_node: _SOURCE, output_node: _SINK}
        for node in graph.nodes:
            if node not in vertex:
                vertex[node] = len(self.terms)
                self.terms.append((NODE, node))
        self.pinned = {vertex[n] for n in pinned if n in vertex}
        self.pred: Dict[int, set] = {v: set() for v in vertex.values()}
        self.succ: Dict[int, set] = {v: set() for v in vertex.values()}
        for a, b in graph.edges:
            self.succ[vertex[a]].add(vertex[b])
            self.pred[vertex[b]].add(vertex[a])
        self.k = {vertex[n]: graph.nodes[n]["k"] for n in graph.nodes}
        self.alive = set(range(len(self.terms)))

    def run(self) -> None:
        work = [_SINK] + sorted(self.alive, reverse=True)
        # The vertices fed by one that has changed and feeds nothing else:
        # their predecessors may have become a k-out-of-n group. Looked at
        # when nothing else is left to.
        votes: list = []
        while work or votes:
            v = work.pop() if work else votes.pop()
            if v != _SINK and v not in self.alive:
                continue
            changed = (
                self._bypass(v)
                or self._series(v)
                or self._parallel(v)
                or self._koon(v)
            )
            if changed:
                work.extend(changed)
                for u in changed:
                    if u >= 0 and len(self.succ[u]) == 1:
                        votes.extend(self.succ[u])

    def _module(self, kind: int, members: Sequence[int], k: int = 0) -> int:
        # Members of the same kind of series or parallel module are merged
        # into it, keeping the tree shallow.
        children: list = []
        for v in members:
            term = self.terms[v]
            if kind in (SERIES, PARALLEL) and term[0] == kind:
                children.extend(term[1])
            else:
                children.append(v)
        if kind == KOON:
            self.terms.append((KOON, tuple(children), k))
        else:
            self.terms.append((kind, tuple(children)))
        m = len(self.terms) - 1
        self.alive.difference_update(members)
        self.alive.add(m)
        return m

    def _replace(
        self, members: Sequence[int], m: int, pred: set, succ: set, k: int
    ) -> list:
        """Put module ``m`` in place of ``members``, between ``pred`` and
        ``succ``; returns the vertices to look at again."""
        pred, succ, gone = set(pred), set(succ), set(members)
        for v in gone:
            del self.pred[v], self.succ[v], self.k[v]
        self.pred[m], self.succ[m], self.k[m] = pred, succ, k
        for v in pred:
            self.succ[v] -= gone
            self.succ[v].add(m)
        for v in succ:
            self.pred[v] -= gone
            self.pred[v].add(m)
        return [m, *pred, *succ]

    def _bypass(self, v: int) -> list:
        # Its only predecessor reaches each of its successors directly, and
        # each needs one working predecessor: v can never make a difference.
        # (A node with one predecessor has k = 1: the diagram is valid, and
        # the rules keep every k within its node's number of predecessors.)
        if v < 0 or len(self.pred[v]) != 1:
            return []
        (p,) = self.pred[v]
        succ = self.succ[v]
        if not all(self.k[w] == 1 and p in self.pred[w] for w in succ):
            return []
        self.succ[p].discard(v)
        for w in succ:
            self.pred[w].discard(v)
        del self.pred[v], self.succ[v], self.k[v]
        self.alive.discard(v)
        return [p, *succ]

    def _series(self, v: int) -> list:
        # The longest chain through v in which each node's only successor
        # has it as its only predecessor.
        if v < 0 or v in self.pinned:
            return []
        before: list = []
        u = v
        while len(self.pred[u]) == 1:
            (p,) = self.pred[u]
            if p < 0 or len(self.succ[p]) != 1 or p in self.pinned:
                break
            before.append(p)
            u = p
        chain = before[::-1] + [v]
        w = v
        while len(self.succ[w]) == 1:
            (x,) = self.succ[w]
            if x < 0 or len(self.pred[x]) != 1 or x in self.pinned:
                break
            chain.append(x)
            w = x
        if len(chain) < 2:
            return []
        pred, succ = self.pred[chain[0]], self.succ[chain[-1]]
        m = self._module(SERIES, chain)
        return self._replace(chain, m, pred, succ, self.k[chain[0]])

    def _parallel(self, v: int) -> list:
        # The nodes sharing v's predecessors, successors and k, when each of
        # the successors needs just one working predecessor.
        if v < 0:
            return []
        pred, succ, k = self.pred[v], self.succ[v], self.k[v]
        if not all(self.k[w] == 1 for w in succ):
            return []
        group = [
            u
            for u in self.succ[next(iter(pred))]
            if u >= 0
            and u not in self.pinned
            and self.k[u] == k
            and self.pred[u] == pred
            and self.succ[u] == succ
        ]
        if len(group) < 2:
            return []
        m = self._module(PARALLEL, group)
        return self._replace(group, m, pred, succ, k)

    def _koon(self, w: int) -> list:
        # All of w's predecessors, when w needs k >= 2 of them and they
        # share their predecessors and k and feed only w.
        if self.k[w] < 2:
            return []
        # (The input cannot be a member: it has no predecessors to share.)
        members, k = list(self.pred[w]), self.k[w]
        pred, member_k = self.pred[members[0]], self.k[members[0]]
        if not all(
            u not in self.pinned
            and self.succ[u] == {w}
            and self.k[u] == member_k
            and self.pred[u] == pred
            for u in members
        ):
            return []
        # Needing all of them works as a series chain would, but carries
        # their sum, not the least of them (see FlowGraph): the tree makes
        # it a series module (see _tree).
        m = self._module(KOON, members, k)
        changed = self._replace(members, m, pred, {w}, member_k)
        self.k[w] = 1
        return changed

    def flow_graph(self, aliases: Dict[Hashable, Hashable]) -> FlowGraph:
        """The reduced diagram as the capacity analysis needs it (see
        :class:`FlowGraph`), its vertices in topological order."""
        terms = [
            (NODE, aliases.get(t[1], t[1])) if t[0] == NODE else t
            for t in self.terms
        ]
        waiting = {
            v: sum(1 for u in self.pred[v] if u != _SOURCE) for v in self.alive
        }
        ready = sorted(v for v, count in waiting.items() if count == 0)
        order: list = []
        while ready:
            v = ready.pop()
            order.append(v)
            for w in sorted(self.succ[v], reverse=True):
                if w >= 0:
                    waiting[w] -= 1
                    if waiting[w] == 0:
                        ready.append(w)
        return FlowGraph(
            terms,
            order,
            [tuple(sorted(self.pred[v])) for v in order],
            [self.k[v] for v in order],
            tuple(sorted(self.pred[_SINK])),
            self.k[_SINK],
        )

    def core_graph(self) -> RBDGraph:
        """The reduced diagram, with each vertex's k."""
        graph = RBDGraph()
        for v in (_SOURCE, _SINK, *sorted(self.alive)):
            graph.add_node(v)
            graph.nodes[v]["k"] = self.k[v]
        for v, successors in self.succ.items():
            for w in successors:
                graph.add_edge(v, w)
        return graph


def core(
    graph: RBDGraph, input_node, output_node, pinned: Iterable[Hashable]
) -> Optional[Tuple[RBDGraph, int]]:
    """The core the reduction leaves of ``graph``, with the ``pinned`` nodes
    kept out of every module (see ``_Reduction``), as ``(core, output)``:
    each vertex with its ``k`` and the ``components`` (the nodes of
    ``graph``) it stands for; or None when the diagram reduces to one
    module (or to a direct edge)."""
    reduction = _Reduction(graph, input_node, output_node, pinned=pinned)
    reduction.run()
    if len(reduction.alive) <= 1:
        return None
    found = reduction.core_graph()
    terms = reduction.terms

    def components(v: int) -> frozenset:
        if v < 0:
            return frozenset()
        out: set = set()
        stack = [v]
        while stack:
            term = terms[stack.pop()]
            if term[0] == NODE:
                out.add(term[1])
            else:
                stack.extend(term[1])
        return frozenset(out)

    for v in found.nodes:
        found.nodes[v]["components"] = components(v)
    return found, _SINK


def _tree(terms: list, roots: Iterable[int]) -> tuple[list, Dict[int, int]]:
    """The terms under ``roots``, renumbered in post-order, and each kept
    term's new position."""
    position: Dict[int, int] = {}
    tree: list = []
    stack = [(v, False) for v in reversed(list(roots))]
    while stack:
        # Each term has one parent, so each is reached once.
        v, expanded = stack.pop()
        term = terms[v]
        if term[0] == NODE:
            position[v] = len(tree)
            tree.append(term)
        elif expanded:
            children = tuple(position[c] for c in term[1])
            position[v] = len(tree)
            if term[0] == KOON and term[2] == len(children):
                # All k of them: whether it works is a series chain's.
                tree.append((SERIES, children))
            else:
                tree.append((term[0], children, *term[2:]))
        else:
            stack.append((v, True))
            stack.extend((c, False) for c in reversed(term[1]))
    return tree, position


def _from_path_sets(
    terms: list,
    path_sets: Sequence[set],
    ends: tuple,
    aliases: Optional[Dict[Hashable, Hashable]] = None,
) -> Decomposition:
    """The decomposition whose core has the given minimal path sets (over
    term positions, including the input and output ``ends``).

    With ``aliases`` (``{node: component}`` for the nodes that stand for a
    component drawn in several places), every appearance of a component
    becomes one term, named after the component, and the path sets are
    made minimal again: a component is one random variable, wherever it is
    drawn."""
    if not path_sets:
        raise ValueError(NO_PATHS)
    core = [frozenset(ps) - set(ends) for ps in path_sets]
    if aliases:
        terms = list(terms)
        appearing = set().union(*core)
        canonical: Dict[Hashable, int] = {}
        rename: Dict[int, int] = {}
        for v in sorted(appearing):
            if terms[v][0] != NODE:
                continue
            node = terms[v][1]
            component = aliases.get(node, node)
            if component not in canonical:
                canonical[component] = v
                terms[v] = (NODE, component)
            else:
                rename[v] = canonical[component]
        core = _minimal_sets(
            [frozenset(rename.get(v, v) for v in ps) for ps in core]
        )
    if frozenset() in core:
        # A path set of the input and output alone: always works.
        return Decomposition([])
    used = sorted(set().union(*core))
    tree, position = _tree(terms, used)
    return Decomposition(
        tree, core=[sorted(position[c] for c in ps) for ps in core]
    )


def decompose(
    graph: RBDGraph,
    input_node,
    output_node,
    reduce: bool = True,
    aliases: Optional[Dict[Hashable, Hashable]] = None,
    core: Optional[str] = None,
) -> Decomposition:
    """The modular decomposition of the RBD diagram ``graph``.

    With ``reduce=False`` no module is formed: the core is the whole
    diagram, with the minimal path sets found by the memoised search (for
    structures that are not valid RBDs, whose semantics are those of that
    search).

    ``core`` is how what the reduction leaves is decided: ``"paths"``,
    ``"bdd"`` or ``"auto"`` (see ``CORE_METHOD``, the default).

    ``aliases`` maps each node that stands for a component drawn in more
    than one place (a repeated node) to that component. Every appearance
    of such a component stays out of the modules, and the core treats all
    its appearances as one component, named after it.

    Raises
    ------
    ValueError
        If no set of working nodes can reach the output node, or ``core``
        is unknown.
    """
    method = CORE_METHOD if core is None else core
    if method not in ("paths", "bdd", "auto"):
        raise ValueError(
            f"core must be 'paths', 'bdd' or 'auto', got {method!r}."
        )
    if not reduce:
        terms = [(NODE, n) for n in graph.nodes]
        position = {n: i for i, (_, n) in enumerate(terms)}
        found = find_min_path_sets(
            rbd_graph=graph, curr_node=output_node, solns={}
        )
        ends = tuple(
            position[n] for n in (input_node, output_node) if n in position
        )
        return _from_path_sets(
            terms, [{position[n] for n in ps} for ps in found], ends, aliases
        )

    aliases = aliases or {}
    shared = set(aliases) | set(aliases.values())
    reduction = _Reduction(graph, input_node, output_node, pinned=shared)
    reduction.run()
    flow = reduction.flow_graph(aliases)
    alive = reduction.alive
    if not alive:
        # Only a direct edge from the input to the output is left.
        return Decomposition([], flow=flow)
    if len(alive) == 1:
        # One module is left, fed by the input alone. It feeds the output,
        # which may also have a direct edge from the input: then the output
        # needs both (with one, the module would have been bypassed).
        (v,) = alive
        terms = list(reduction.terms)
        if terms[v][0] == NODE:
            # One appearance of a component is left: it is the system.
            terms[v] = (NODE, aliases.get(terms[v][1], terms[v][1]))
        tree, position = _tree(terms, [v])
        return Decomposition(tree, root=position[v], flow=flow)
    decomposition = None
    drawn = _Drawn(reduction, aliases)
    if method == "paths" or (
        method == "auto"
        and not drawn.causes
        and _path_count(reduction) <= AUTO_PATHS
    ):
        path_sets = find_min_path_sets(
            rbd_graph=reduction.core_graph(), curr_node=_SINK, solns={}
        )
        decomposition = _from_path_sets(
            reduction.terms, path_sets, (_SOURCE, _SINK), aliases
        )
        if method == "auto" and not decomposition.solvable_from_paths():
            decomposition = None
    if decomposition is None:
        decomposition = _from_graph(drawn)
    decomposition.flow = flow
    return decomposition


def flow_graph(
    graph: RBDGraph,
    input_node: Hashable,
    output_node: Hashable,
    aliases: Dict[Hashable, Hashable],
) -> FlowGraph:
    """The reduced diagram of ``graph`` for the capacity analysis, as
    ``decompose`` gives it."""
    shared = set(aliases) | set(aliases.values())
    reduction = _Reduction(graph, input_node, output_node, pinned=shared)
    reduction.run()
    return reduction.flow_graph(aliases)


#: A term that always works, while folding (see ``fold``).
_WORKS = -1


def fold(decomposition: Decomposition, perfect: Iterable) -> Decomposition:
    """``decomposition`` with the ``perfect`` nodes, which always work (a
    ``RepairableRBD``'s junctions, #182), folded in: a series module leaves
    them out, a parallel one with one always works, and a k-out-of-n one
    needs one fewer of the rest for each; the core's path sets leave them
    out, and its decision diagram takes each one's working branch. What is
    left names none of them, so nothing that evaluates the structure (the
    probabilities, the simulations' structure function, the path and cut
    sets) needs them. The reduced diagram for the capacity analysis keeps
    them, as nodes that pass what reaches them, up to their capacity."""
    perfect = frozenset(perfect)
    if not perfect & decomposition.nodes:
        return decomposition
    folded: list = []

    def needing(members: tuple, k: int) -> int:
        """The term (or _WORKS) that works when ``k`` of ``members``
        do."""
        if k <= 0:
            return _WORKS
        if len(members) == 1:
            return members[0]
        kind = PARALLEL if k == 1 else SERIES if k == len(members) else KOON
        if kind != KOON:
            # Members of the same kind are merged in, as the reduction does.
            members = tuple(
                c
                for m in members
                for c in (folded[m][1] if folded[m][0] == kind else (m,))
            )
        folded.append((kind, members, k) if kind == KOON else (kind, members))
        return len(folded) - 1

    position: Dict[int, int] = {}
    for i, term in enumerate(decomposition.terms):
        if term[0] == NODE:
            if term[1] in perfect:
                position[i] = _WORKS
            else:
                folded.append(term)
                position[i] = len(folded) - 1
            continue
        members = [position[c] for c in term[1]]
        rest = tuple(m for m in members if m != _WORKS)
        working = len(members) - len(rest)
        if term[0] == SERIES:
            k = len(rest)
        elif term[0] == PARALLEL:
            k = 0 if working else 1
        else:
            k = term[2] - working
        position[i] = needing(rest, k)

    flow = decomposition.flow
    if decomposition.root is not None:
        root = position[decomposition.root]
        if root == _WORKS:
            return Decomposition([], flow=flow)
        tree, renumbered = _tree(folded, [root])
        return Decomposition(tree, root=renumbered[root], flow=flow)
    if decomposition.from_graph:
        # A step on a node that always works is its working branch; one
        # whose branches are now the same is either.
        steps, top = decomposition.core_plan()
        slot = {bdd.FAIL: bdd.FAIL, bdd.WORK: bdd.WORK}
        kept: list = []
        for j, (pivot, active, inactive) in enumerate(steps):
            on, off = slot[active], slot[inactive]
            if position[pivot] == _WORKS or on == off:
                slot[j + 2] = on
            else:
                kept.append((position[pivot], on, off))
                slot[j + 2] = len(kept) + 1
        top = slot[top]
        if top == bdd.WORK:
            return Decomposition([], flow=flow)
        tree, renumbered = _tree(folded, sorted({p for p, _, _ in kept}))
        plan = ([(renumbered[p], a, b) for p, a, b in kept], top)
        # (A term that no longer matters may as well always work.)
        graph = [
            (
                feeds,
                k,
                [
                    renumbered[c]
                    for p in terms
                    if (c := position[p]) in renumbered
                ],
            )
            for feeds, k, terms in decomposition._graph
        ]
        return Decomposition(tree, plan=plan, flow=flow, graph=graph)
    core = _minimal_sets(
        frozenset(position[c] for c in path_set if position[c] != _WORKS)
        for path_set in decomposition.core or ()
    )
    if frozenset() in core:
        return Decomposition([], flow=flow)
    tree, renumbered = _tree(folded, sorted(set().union(*core)))
    return Decomposition(
        tree,
        core=[sorted(renumbered[c] for c in ps) for ps in core],
        flow=flow,
    )


def _path_count(reduction: "_Reduction", cap: int = 10**15) -> int:
    """At least as many as the minimal path sets of what ``reduction``
    leaves (capped at ``cap``): the ways of reaching each vertex, from its
    predecessors' in topological order, a vertex that needs ``k`` of them
    combining ``k`` of their ways (the elementary symmetric sum of degree
    ``k``). Each path set is one of these ways; a way may hold another, or
    a component twice, so there may be fewer."""
    waiting = {
        v: sum(1 for u in reduction.pred[v] if u != _SOURCE)
        for v in reduction.alive
    }
    ready = [v for v, n in waiting.items() if n == 0]
    ways: Dict[int, int] = {_SOURCE: 1}

    def combined(v: int) -> int:
        k = reduction.k[v]
        sums = [1] + [0] * k
        for u in reduction.pred[v]:
            x = ways.get(u, 0)
            for j in range(k, 0, -1):
                sums[j] = min(sums[j] + sums[j - 1] * x, cap)
        return sums[k]

    while ready:
        v = ready.pop()
        ways[v] = combined(v)
        for w in reduction.succ[v]:
            if w in waiting:
                waiting[w] -= 1
                if waiting[w] == 0:
                    ready.append(w)
    return combined(_SINK)


class _Drawn:
    """The core that ``reduction`` leaves as ``bdd.py`` builds from it: its
    ``vertices``, their edges (``pred``, ``succ``) and votes (``k``), and the
    ``variable`` that each vertex stands for, a position in ``terms``. Every
    appearance of a component drawn in several places is one variable, named
    after the component, as in ``_from_path_sets``.

    One that is in line, wherever it is drawn, with a part that is nowhere
    drawn without it (a shock's cause, after each of the parts that it fails)
    is no vertex: ``causes`` holds the variables that each such one fails, for
    ``bdd.joined``."""

    def __init__(
        self, reduction: _Reduction, aliases: Dict[Hashable, Hashable]
    ):
        self.terms = list(reduction.terms)
        self.vertices = sorted(reduction.alive)
        self.pred: Dict[int, set] = reduction.pred
        self.succ: Dict[int, set] = reduction.succ
        self.k: Dict[int, int] = reduction.k
        self.variable: Dict[int, int] = {}
        canonical: Dict[Hashable, int] = {}
        for v in self.vertices:
            self.variable[v] = v
            if self.terms[v][0] == NODE:
                node = self.terms[v][1]
                component = aliases.get(node, node)
                if component not in canonical:
                    canonical[component] = v
                    self.terms[v] = (NODE, component)
                self.variable[v] = canonical[component]
        self.causes: Dict[int, set] = {}
        drawn = Counter(self.variable.values())
        if max(drawn.values()) > 1:
            self._take_out(drawn)

    def _chains(self) -> List[List[int]]:
        """The vertices by the lines that they are drawn in: each one's only
        successor has it as its only predecessor."""
        after = {
            v: w
            for v in self.vertices
            for w in self.succ[v]
            if w != _SINK and len(self.succ[v]) == len(self.pred[w]) == 1
        }
        chains = []
        for v in sorted(set(self.vertices) - set(after.values())):
            chains.append([v])
            while v in after:
                v = after[v]
                chains[-1].append(v)
        return chains

    def _take_out(self, drawn: Mapping[int, int]) -> None:
        """Find the ``causes`` and what each fails, and take them out of the
        graph. (``drawn``: in how many places each variable is.)"""
        variable, chains = self.variable, self._chains()
        lines: Dict[int, set] = {x: set() for x in drawn}
        for i, chain in enumerate(chains):
            for v in chain:
                lines[variable[v]].add(i)
        left_in = [dict.fromkeys(variable[v] for v in c) for c in chains]

        def fails(x: int, line: int) -> List[int]:
            # The parts in the line that are nowhere drawn without x.
            return [
                y for y in left_in[line] if y != x and lines[y] <= lines[x]
            ]

        # From the most widely drawn, as one may be in line with another.
        for x in sorted(drawn, key=lambda x: -len(lines[x])):
            if drawn[x] > 1 and all(fails(x, line) for line in lines[x]):
                self.causes[x] = set()
                for line in lines[x]:
                    del left_in[line][x]
        if not self.causes:
            return
        causes = self.causes
        for x, failed in causes.items():
            for line in lines[x]:
                failed.add(min(fails(x, line), key=drawn.__getitem__))
        # Each line less those components, in the place of the whole line.
        kept = [[v for v in c if variable[v] not in causes] for c in chains]
        first = {c[0]: left[0] for c, left in zip(chains, kept)}
        last = {c[-1]: left[-1] for c, left in zip(chains, kept)}
        pred, succ, k = self.pred, self.succ, self.k
        self.vertices = sorted(v for left in kept for v in left)
        self.pred = {_SINK: {last.get(u, u) for u in pred[_SINK]}}
        self.succ = {_SOURCE: {first.get(w, w) for w in succ[_SOURCE]}}
        self.k = {_SINK: k[_SINK]}
        for chain, left in zip(chains, kept):
            self.k[left[0]] = k[chain[0]]
            self.pred[left[0]] = {last.get(u, u) for u in pred[chain[0]]}
            for v, w in pairwise(left):
                self.succ[v], self.pred[w], self.k[w] = {w}, {v}, 1
            self.succ[left[-1]] = {first.get(w, w) for w in succ[chain[-1]]}


def _from_graph(drawn: _Drawn) -> Decomposition:
    """The decomposition whose core is the binary decision diagram of what
    the reduction leaves, built from its graph (see ``bdd.py``)."""
    variable = drawn.variable
    graph = drawn.pred, drawn.succ
    sequence = bdd.order(drawn.vertices, *graph, _SOURCE, _SINK)
    plan = bdd.build(sequence, *graph, drawn.k, _SOURCE, _SINK, variable)
    if drawn.causes:
        order = list(dict.fromkeys(variable[v] for v in sequence))
        plan = bdd.joined(plan, order, drawn.causes)
    steps, root = plan
    if root == bdd.FAIL:
        raise ValueError(NO_PATHS)
    if root == bdd.WORK:
        return Decomposition([])
    tree, position = _tree(drawn.terms, sorted({p for p, _, _ in steps}))
    place = {v: i for i, v in enumerate([_SOURCE, *sequence])}
    needed = {variable[v]: [variable[v]] for v in sequence}
    for x, failed in drawn.causes.items():
        for y in failed:
            needed[y].append(x)
    return Decomposition(
        tree,
        plan=([(position[p], a, i) for p, a, i in steps], root),
        graph=[
            (
                sorted(place[u] for u in drawn.pred[v]),
                drawn.k[v],
                # (A term that does not matter may as well always work.)
                [
                    position[x]
                    for x in (needed[variable[v]] if v != _SINK else ())
                    if x in position
                ],
            )
            for v in [*sequence, _SINK]
        ],
    )
