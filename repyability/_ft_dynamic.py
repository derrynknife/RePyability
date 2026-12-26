"""The time to the top event of a fault tree with dynamic gates.

A dynamic gate's output depends on the order in which its inputs occur,
so the tree is worked out over time, from the times its events occur:

- **PAND** (priority AND) occurs when all its inputs have occurred, in
  their order, left to right (inclusive: inputs occurring at one instant,
  as an FDEP gate can make them, are in order);
- **SPARE** gives its primary (the first input, an event or a gate) the
  spares after it (basic events), each switched in, in turn, when the one
  working fails; it occurs when the primary and every spare have failed. A
  spare waiting in reserve ages at the gate's dormancy factor ``a`` (0 a
  cold spare that cannot fail in reserve, 1 a hot one that ages as if
  working, between them a warm one): it accumulates ``a`` units of age per
  unit of time, and a spare found failed when needed is passed over. A
  spare may be shared by several SPARE gates (a spare pool): when a gate's
  working unit fails it takes the first spare in its own list that has
  neither failed in reserve nor been taken by another gate of the pool,
  and a spare once taken serves that gate alone. Gates whose working units
  fail at one instant take a spare each, in the order the gates are listed
  in the tree. The gates of a pool share one dormancy factor, and a
  primary may not depend on a gate or spare of its own pool. Gates that
  share spares are not independent modules, so they are simulated
  (``method="simulate"``). A cold spare that is dead on arrival is found
  so when it is switched in: as an event it occurs then, not before;
- **SEQ** (sequence enforcing) makes its inputs, basic events, occur in
  their order: each starts ageing when the one before it occurs, so the
  gate occurs at the sum of their lives;
- **FDEP** (functional dependency) is written out before anything here
  (see ``FaultTree``): an event it forces is an OR of itself and its
  triggers.

Where a dynamic gate is an independent module (nothing below it is shared
with the rest of the tree, and its inputs share nothing with each other)
its probability of having occurred by ``t`` is integrated over its
inputs' distributions (``Integrated``), on a grid halved until two
Richardson-extrapolated passes agree, and so, in its own right, is that of
not having (a PAND's last input has not, or did before the others had; a
SPARE's or a SEQ's unit is at work), which late on is tiny:

- PAND: ``G_k(t) = integral of G_{k-1}(s) dF_k(s)`` over ``[0, t]``, by
  Stieltjes sums, ``G_1 = F_1``;
- SPARE: the measure of the times the unit at work fails, carried from
  one unit to the next: unit ``j`` switched in at ``s`` has age ``a s``
  and fails by ``t`` with ``F_j(a s + t - s)``, and a spare failed in
  reserve by ``s``, with ``F_j(a s)``, is passed over (for one cold spare
  this is the convolution ``integral of F_2(t - s) dF_1(s)``, for a hot
  one the product ``F_1(t) F_2(t)``);
- SEQ: the cold SPARE of its inputs.

Its inputs' distributions are the events' models, or a gate's own: an
independent static gate's from the tree's exact engine (the gate's subtree
as a tree, whose integrated dynamic gates are events of it), a dynamic
gate's by the same integration. The static part of the tree above the
dynamic gates is exact in the same way, the dynamic gates its events. A
dynamic gate that is not an independent module is simulated (``method=
"simulate"``), with the smallest independent part of the tree that holds
it (``simulate``), and the rest stays exact.
"""

import warnings
from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    List,
    NamedTuple,
    Optional,
    Set,
    Tuple,
)

import numpy as np

from repyability.utils.wrappers import outside_level

#: The integration stops halving its grid once two passes agree to this,
#: absolutely, in the probability of having occurred, and to this share of
#: itself in that of not having (of ``LEAST``, where it is less).
TOLERANCES = np.array([1e-10, 1e-8])
LEAST = 1e-12
#: The most points a grid of a PAND (a sum per step) and of a SPARE or SEQ
#: (a sum per pair of steps) has.
FINEST = {"pand": 2**17, "spare": 2**12, "seq": 2**12}
#: The rows of a SPARE's pairs of steps worked out at once.
_ROWS = 256


class Law(NamedTuple):
    """When an input occurs, as two functions of the time, each worked out
    as itself: the probability that it has occurred by then, and that it
    has not."""

    ff: Callable[[np.ndarray], np.ndarray]
    sf: Callable[[np.ndarray], np.ndarray]


def _event_law(model) -> Law:
    """A basic event's law: a probability is one at the start, for good."""
    if isinstance(model, float):
        return Law(
            lambda t: np.full(np.shape(t), model),
            lambda t: np.full(np.shape(t), 1.0 - model),
        )

    def of(function):
        return lambda t: np.broadcast_to(
            np.asarray(function(t), dtype=float), np.shape(t)
        ).copy()

    return Law(of(model.ff), of(model.sf))


def _steps(occurred: np.ndarray, waiting: np.ndarray) -> np.ndarray:
    """The probability of occurring in each step of a grid, along the last
    axis, from the probabilities of having occurred by its points, and of
    not having (``waiting``): the differences of the smaller of the two,
    whose digits are the step's own."""
    return np.where(
        waiting[..., 1:] < 0.5,
        waiting[..., :-1] - waiting[..., 1:],
        np.diff(occurred, axis=-1),
    )


def _base(end: float) -> np.ndarray:
    """The grid the integration refines over ``[0, end]``: halvings of
    ``end`` down to ``2**-30`` of it (a step for every scale) and 16
    equal steps."""
    halvings = end * 2.0 ** -np.arange(30, 0, -1)
    return np.unique(
        np.concatenate(([0.0], halvings, np.linspace(0.0, end, 17)))
    )


def _extrapolated_log(coarse: np.ndarray, fine: np.ndarray) -> np.ndarray:
    """The logarithm of the limit of two passes, the ``fine`` one's grid
    half the ``coarse`` one's, whose error is a share of the value that
    falls four-fold a halving; ``-inf`` where either is 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        fine, coarse = np.log(fine), np.log(coarse)
        limit = fine + (fine - coarse) / 3.0
    return np.where(np.isfinite(fine) & np.isfinite(coarse), limit, -np.inf)


def _exponential(grid: np.ndarray, log: np.ndarray) -> Callable:
    """The function whose logarithm is the cubic spline through ``log`` on
    the ``grid``: 0 from the first point at which it is 0 on."""
    from scipy.interpolate import CubicSpline

    ends = int(np.argmin(np.append(np.isfinite(log), False)))
    if ends < 2:
        level = np.exp(log[:1])
        return lambda t: np.where(t < grid[min(ends, 1)], level, 0.0)
    spline = CubicSpline(grid[:ends], log[:ends])
    last = grid[ends] if ends < len(grid) else np.inf
    return lambda t: np.where(t < last, np.exp(spline(t)), 0.0)


def _refined(base: np.ndarray, level: int) -> np.ndarray:
    """``base`` with each step cut into ``2**level`` equal ones."""
    parts = 2**level
    steps = np.diff(base)
    fractions = np.arange(parts) / parts
    inner = base[:-1, None] + steps[:, None] * fractions[None, :]
    return np.concatenate((inner.reshape(-1), base[-1:]))


def _is_chance(model) -> bool:
    """Whether an event is given as a probability, whatever the time."""
    from repyability.rbd._model_utils import is_fixed_probability

    return isinstance(model, float) or is_fixed_probability(model)


class Simulated:
    """A part of the tree as an event of the rest: its simulated times to
    occur, ``ff`` and ``sf`` their shares by and after ``t``."""

    def __init__(self, times: np.ndarray):
        self._sorted = np.sort(times)

    def ff(self, t):
        t = np.asarray(t, dtype=float)
        n = len(self._sorted)
        return np.searchsorted(self._sorted, t, side="right") / n

    def sf(self, t):
        t = np.asarray(t, dtype=float)
        n = len(self._sorted)
        return (n - np.searchsorted(self._sorted, t, side="right")) / n


class Integrated:
    """An independent dynamic gate as an event of the rest of the tree:
    its probabilities of having occurred by ``t`` and of not having, each
    integrated in its own right (see the module's notes). ``first`` are the
    laws of the inputs taken on the grid (every PAND input; a SPARE's
    primary or a SEQ's first), ``spares`` those of a SPARE's spares or a
    SEQ's later inputs, taken at any age."""

    def __init__(
        self,
        name: Hashable,
        kind: str,
        dormancy: float,
        first: List[Law],
        spares: List[Law],
    ):
        self.name, self.kind = name, kind
        self.dormancy = 0.0 if kind == "seq" else dormancy
        self._first, self._spares = first, spares
        self._curves: Dict[float, Any] = {}

    def ff(self, t):
        return self._at(t, 0)

    def sf(self, t):
        return self._at(t, 1)

    def _at(self, t, side: int) -> np.ndarray:
        """The probability at ``t`` of having occurred (``side`` 0), or of
        not having (1)."""
        t = np.asarray(t, dtype=float)
        flat = t.reshape(-1)
        end = float(flat.max(initial=0.0))
        if end <= 0.0:
            at_zero = self._values(np.zeros(1))[side][0]
            return np.full(t.shape, at_zero)
        value = self._curve(end)[side](flat)
        return np.clip(value, 0.0, 1.0).reshape(t.shape)

    def _curve(self, end: float) -> Law:
        """The gate's law over ``[0, end]``: cubic splines through
        Richardson-extrapolated values on a grid halved until the splines
        of one halving agree with the next's values, at every point of its
        grid (or the next grid would pass ``FINEST`` points), so both the
        sums and the splines between their points are checked: the
        probability of having occurred, and that of not having (whose
        spline is of its logarithm), within ``TOLERANCES``. The grid starts
        from ``_base(end)``, fine at every scale below ``end``, so the
        answer does not depend on how far ``end`` lies past the lives."""
        from scipy.interpolate import CubicSpline

        for kept, curve in self._curves.items():
            if kept >= end:
                return curve
        base = _base(end)
        level = 1
        coarse = self._values(_refined(base, level))
        law: Any = None
        change = np.full(2, np.inf)
        while len(_refined(base, level + 1)) <= FINEST[self.kind]:
            fine = self._values(_refined(base, level + 1))
            grid = _refined(base, level)
            # Second order: the error of a pass falls four-fold a halving.
            occurred = fine[0][::2] + (fine[0][::2] - coarse[0]) / 3.0
            waiting = _extrapolated_log(coarse[1], fine[1][::2])
            if law is not None:
                share, left = law.sf(grid), np.exp(waiting)
                change = np.array(
                    [
                        np.max(np.abs(law.ff(grid) - occurred)),
                        np.max(np.abs(share - left) / np.maximum(left, LEAST)),
                    ]
                )
            law = Law(CubicSpline(grid, occurred), _exponential(grid, waiting))
            if (change <= TOLERANCES).all():
                break
            coarse, level = fine, level + 1
        if (change > 1e4 * TOLERANCES).any():
            warnings.warn(
                f"The {self.kind.upper()} gate {self.name!r} was integrated "
                f"to about {change[0]:.1g} only, and its probability of not "
                f"having occurred to about {change[1]:.1g} of itself (its "
                "inputs' distributions are not smooth enough for its grid).",
                stacklevel=outside_level(),
            )
        self._curves[end] = law
        return law

    def _values(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The gate's probabilities of having occurred by each point of the
        grid ``u`` (from 0, increasing), and of not having."""
        if self.kind == "pand":
            return self._pand(u)
        return self._spare(u)

    def _pand(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        def summed(values, steps):
            # The values averaged over each step, times its probability.
            return np.cumsum(0.5 * (values[:-1] + values[1:]) * steps)

        G, H = self._first[0].ff(u), self._first[0].sf(u)
        for law in self._first[1:]:
            F, S = law.ff(u), law.sf(u)
            steps = _steps(F, S)
            # Inclusive: inputs that occur together, at 0, are in order.
            # It has not occurred while the last input has not, or where it
            # did before those before it had, in their order.
            G, H = (
                np.concatenate((start, start + summed(values, steps)))
                for values, start in ((G, G[:1] * F[:1]), (H, H[:1] * F[:1]))
            )
            H = H + S
        return G, H

    def _spare(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        a = self.dormancy
        F0, S0 = self._first[0].ff(u), self._first[0].sf(u)
        # Each step's measure sits at its middle; the start's at 0.
        where = np.concatenate((u[:1], 0.5 * (u[:-1] + u[1:])))
        failed: List[np.ndarray] = [law.ff(a * where) for law in self._spares]
        m = len(self._spares)

        def reserve_failed(lo: int, hi: int) -> np.ndarray:
            # Spares lo..hi-1 (counted from 1) all failed in reserve.
            out = np.ones(len(u))
            for i in range(lo, hi):
                out = out * failed[i - 1]
            return out

        units = [np.concatenate((F0[:1], _steps(F0, S0)))]
        occurs = units[0] * reserve_failed(1, m + 1)
        # Not occurred: the primary works, or the spare switched in does.
        works = S0
        for j in range(1, m + 1):
            switched = sum(
                units[k] * reserve_failed(k + 1, j) for k in range(j)
            )
            unit, working = self._carried(
                switched, self._spares[j - 1], a, where, u
            )
            units.append(unit)
            occurs = occurs + unit * reserve_failed(j + 1, m + 1)
            works = works + working
        return np.cumsum(occurs), works

    @staticmethod
    def _carried(
        switched: np.ndarray,
        law: Law,
        a: float,
        where: np.ndarray,
        u: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """The measure of the times a unit fails, by step of ``u``, given
        the measure of the times it is switched in (``switched``, at
        ``where``): switched in at ``s`` with age ``a s``, it has failed by
        ``t`` with ``F(a s + t - s)``; and the probability that it works at
        each point of ``u``."""
        out, working = np.zeros(len(u)), np.zeros(len(u))
        rows = np.flatnonzero(switched)
        for start in range(0, len(rows), _ROWS):
            block = rows[start : start + _ROWS]
            # Switched in within a step (or at 0), from its end on.
            first = max(block[0] - 1, 0)
            s, since = where[block, None], u[None, first:]
            age = a * s + np.maximum(since - s, 0.0)
            failed, alive = (
                f(age.reshape(-1)).reshape(age.shape) for f in law
            )
            out[first + 1 :] += switched[block] @ _steps(failed, alive)
            working[first:] += switched[block] @ (alive * (since >= s))
        return out, working


class Dynamic:
    """The dynamic gates of a ``FaultTree`` (its ``_gates``, FDEP written
    out), checked; how its top event is worked out (``plan``); and its
    simulation (``simulate``)."""

    def __init__(self, tree):
        self.tree = tree
        gates, events = tree._gates, tree._leaves
        role: Dict[Hashable, Hashable] = {}
        owners: Dict[Hashable, List[Hashable]] = {}
        for name, gate in gates.items():
            if gate.kind not in ("spare", "seq"):
                continue
            held = gate.inputs[1:] if gate.kind == "spare" else gate.inputs
            for x in held:
                what = "spare" if gate.kind == "spare" else "input"
                if x not in events:
                    raise ValueError(
                        f"{gate.kind.upper()} gate {name!r}: its {what} {x!r} "
                        "must be a basic event"
                        + (
                            " (the primary, first, may be a gate)."
                            if gate.kind == "spare"
                            else "."
                        )
                    )
                if x in role and (
                    gate.kind == "seq" or gates[role[x]].kind == "seq"
                ):
                    raise NotImplementedError(
                        f"Event {x!r} is a spare or sequence member of gates "
                        f"{role[x]!r} and {name!r}: an event shared with a "
                        "SEQ gate is not supported (a spare may be shared "
                        "between SPARE gates only), and RePyability has no "
                        "other way to it yet."
                    )
                if x in owners and name in owners[x]:
                    raise ValueError(
                        f"SPARE gate {name!r} lists the spare {x!r} twice."
                    )
                role.setdefault(x, name)
                owners.setdefault(x, []).append(name)
        self.role = role
        self.owners = owners
        self.pool_of = self._pools(gates)
        self.order = self._ordered()
        self._below = self._descendants()
        self._exact: Optional[dict] = None

    # -- structure ---------------------------------------------------------

    def _depends(self, x: Hashable) -> tuple:
        """What the time ``x`` occurs depends on."""
        gates = self.tree._gates
        if x in gates:
            return gates[x].inputs
        owner = self.role.get(x)
        if owner is None:
            return ()
        gate = gates[owner]
        if owner in self.pool_of:
            # A pooled spare's time depends on when every gate of the pool
            # needs a spare.
            return tuple(gates[g].inputs[0] for g in self.pool_of[owner])
        if gate.kind == "spare":
            return gate.inputs[:1]
        i = gate.inputs.index(x)
        return gate.inputs[i - 1 : i]

    def _pools(self, gates) -> Dict[Hashable, tuple]:
        """The SPARE gates that share spares, joined into pools: each such
        gate's pool (the gates in the tree's order), checked."""
        parent: Dict[Hashable, Hashable] = {}

        def find(g):
            while parent.setdefault(g, g) != g:
                g = parent[g]
            return g

        for held in self.owners.values():
            for g in held[1:]:
                parent[find(g)] = find(held[0])
        groups: Dict[Hashable, list] = {}
        for g in gates:
            if g in parent:
                groups.setdefault(find(g), []).append(g)
        pool_of: Dict[Hashable, tuple] = {}
        for members in groups.values():
            if len(members) < 2:
                continue
            dormancies = {gates[g].dormancy for g in members}
            if len(dormancies) > 1:
                raise ValueError(
                    f"SPARE gates {members!r} share spares but have "
                    "different dormancy factors "
                    f"({[gates[g].dormancy for g in members]!r}): a spare "
                    "in reserve ages at one rate. Give the gates that "
                    "share spares the same dormancy factor."
                )
            pool = tuple(members)
            in_pool: Set[Hashable] = set(pool)
            for g in pool:
                in_pool.update(gates[g].inputs[1:])
            for g in pool:
                below = self._subtree(gates, gates[g].inputs[0])
                clash = sorted(below & in_pool, key=str)
                if clash:
                    raise ValueError(
                        f"SPARE gate {g!r}: its primary depends on "
                        f"{clash!r}, a gate or spare of the spare pool it "
                        f"belongs to ({list(pool)!r}). A primary must not "
                        "depend on its own pool."
                    )
                pool_of[g] = pool
        return pool_of

    @staticmethod
    def _subtree(gates, x) -> Set[Hashable]:
        """``x`` and everything below it."""
        found: Set[Hashable] = set()
        stack = [x]
        while stack:
            y = stack.pop()
            if y in found:
                continue
            found.add(y)
            if y in gates:
                stack.extend(gates[y].inputs)
        return found

    def _ordered(self) -> list:
        """Every gate and event, each after what its time depends on; a
        ValueError if they depend on each other in a loop."""
        order: list = []
        state: Dict[Hashable, int] = {}
        for start in list(self.tree._gates) + list(self.tree._leaves):
            stack = [(start, False)]
            while stack:
                x, done = stack.pop()
                if done:
                    state[x] = 2
                    order.append(x)
                    continue
                if state.get(x) == 2:
                    continue
                if state.get(x) == 1:
                    raise ValueError(
                        "The dynamic gates make the times events occur "
                        f"depend on each other in a loop, through {x!r}."
                    )
                state[x] = 1
                stack.append((x, True))
                for c in self._depends(x):
                    if state.get(c) != 2:
                        stack.append((c, False))
        return order

    def _descendants(self) -> Dict[Hashable, Set[Hashable]]:
        """Each gate's subtree, the gate included."""
        below: Dict[Hashable, Set[Hashable]] = {}
        gates = self.tree._gates
        for x in self.tree._post_order(self.tree.top):
            if x in gates:
                found = {x}
                for c in gates[x].inputs:
                    found |= below.get(c, {c})
                below[x] = found
        return below

    def _is_module(self, g: Hashable) -> bool:
        """Whether nothing in ``g``'s subtree is an input outside it, and
        every SPARE or SEQ gate an event of it belongs to is in it."""
        inside = self._below[g]
        parents = self.tree._parents
        for x in inside:
            if x != g and not set(parents.get(x, ())) <= inside:
                return False
            if x in self.owners and not set(self.owners[x]) <= inside:
                return False
        return True

    def plan(self, simulate: bool) -> Dict[Hashable, str]:
        """The parts of the tree worked out on their own, each an event of
        the rest, by gate: ``"integrated"`` or ``"simulated"``. With
        ``simulate``, every dynamic gate's part is simulated."""
        gates = self.tree._gates
        dynamic = [
            g for g in self.tree._post_order(self.tree.top) if g in gates
        ]
        dynamic = [
            g for g in dynamic if gates[g].kind in ("pand", "spare", "seq")
        ]
        integrable: Dict[Hashable, bool] = {}
        for g in dynamic:  # inner gates first
            parts = [self._below.get(c, {c}) for c in gates[g].inputs]
            disjoint = sum(map(len, parts)) == len(set().union(*parts))
            inner = [d for d in dynamic if d != g and d in self._below[g]]
            integrable[g] = (
                self._is_module(g)
                and disjoint
                and all(integrable[d] for d in inner)
            )
        units: Dict[Hashable, str] = {}
        for g in dynamic:
            if integrable[g]:
                units[g] = "simulated" if simulate else "integrated"
                continue
            holding = [
                h for h in gates if g in self._below[h] and self._is_module(h)
            ]
            unit = min(holding, key=lambda h: len(self._below[h]))
            units[unit] = "simulated"
        # A part inside a simulated one is simulated with it.
        simulated = [u for u, how in units.items() if how == "simulated"]
        return {
            u: how
            for u, how in units.items()
            if not any(s != u and u in self._below[s] for s in simulated)
        }

    def needs_simulation(self) -> List[Hashable]:
        """The dynamic gates that are not independent modules, so cannot
        be integrated."""
        units = self.plan(simulate=False)
        return sorted(
            (u for u, how in units.items() if how == "simulated"), key=str
        )

    # -- evaluation --------------------------------------------------------

    def _reduced(self, root: Hashable, parts: Dict[Hashable, Any]):
        """``root``'s subtree as a static tree, each part in ``parts``
        below it an event (its model there)."""
        from repyability.fault_tree import FaultTree

        gates, events = self.tree._gates, self.tree._leaves
        kept_gates: Dict[Hashable, tuple] = {}
        kept_events: Dict[Hashable, Any] = {}
        stack = [root]
        while stack:
            x = stack.pop()
            if x in kept_gates or x in kept_events:
                continue
            if x in events:
                kept_events[x] = events[x]
            elif x != root and x in parts:
                kept_events[x] = parts[x]
            else:
                kept_gates[x] = gates[x].written()
                stack.extend(gates[x].inputs)
        return FaultTree(kept_gates, kept_events, top=root)

    def _law(self, x: Hashable, parts: Dict[Hashable, Any]) -> Law:
        """When an event or a gate of the tree occurs."""
        events = self.tree._leaves
        if x in events:
            return _event_law(events[x])
        model = parts[x] if x in parts else self._reduced(x, parts)
        return Law(
            lambda t: np.asarray(model.ff(t), dtype=float),
            lambda t: np.asarray(model.sf(t), dtype=float),
        )

    def _parts(
        self, simulate: bool, mc_samples: int, entropy: Optional[int]
    ) -> Dict[Hashable, Any]:
        """Each part worked out on its own, inner first, as a model with
        ``ff`` and ``sf``."""
        if not simulate and self._exact is not None:
            return self._exact
        units = self.plan(simulate)
        gates = self.tree._gates
        parts: Dict[Hashable, Any] = {}
        for u in sorted(units, key=lambda g: len(self._below[g])):
            if units[u] == "simulated":
                parts[u] = Simulated(self.simulate(u, mc_samples, entropy))
                continue
            gate = gates[u]
            split = 1 if gate.kind in ("spare", "seq") else len(gate.inputs)
            parts[u] = Integrated(
                u,
                gate.kind,
                gate.dormancy,
                [self._law(c, parts) for c in gate.inputs[:split]],
                [self._law(c, parts) for c in gate.inputs[split:]],
            )
        if not simulate:
            self._exact = parts
        return parts

    def gate_probabilities(
        self,
        t: np.ndarray,
        simulate: bool,
        mc_samples: int,
        entropy: Optional[int],
    ) -> Dict[Hashable, Any]:
        """Each gate's probability of having occurred by each of the times
        ``t``: a gate of a simulated part from the part's simulations, any
        other from the distributions of the parts below it."""
        parts = self._parts(simulate, mc_samples, entropy)
        gates = self.tree._gates
        out: Dict[Hashable, Any] = {}
        for unit, model in parts.items():
            if isinstance(model, Simulated):
                times = self._simulated(unit, mc_samples, entropy)
                for g in self._below[unit]:
                    if g in gates:
                        out[g] = Simulated(times[g]).ff(t)
        for g in gates:
            if g not in out:
                out[g] = self._law(g, parts).ff(t)
        return out

    def probabilities(
        self,
        t: np.ndarray,
        simulate: bool,
        mc_samples: int,
        entropy: Optional[int],
    ):
        """The probabilities that the top event has not occurred and that
        it has, by each of the times ``t``."""
        parts = self._parts(simulate, mc_samples, entropy)
        top = self.tree.top
        if top in parts:
            model = parts[top]
        else:
            model = self._reduced(top, parts)
            return model.sf(t), model.ff(t)
        return (
            np.asarray(model.sf(t), dtype=float),
            np.asarray(model.ff(t), dtype=float),
        )

    # -- simulation --------------------------------------------------------

    def _lives(
        self,
        names: Set[Hashable],
        size: int,
        entropy: Optional[int],
        uniforms: Optional[Callable[[Hashable], np.ndarray]] = None,
    ) -> Dict[Hashable, np.ndarray]:
        """Each event's life (its age at occurring), from a stream of its
        own: the event's place among the tree's events and ``entropy``
        key it, so a part simulated alone draws what the whole tree
        draws; or, given ``uniforms``, ``uniforms(event)`` (keyed by the
        event's name, for common random numbers: see ``_paired``)."""
        from repyability.rbd._sampling import stream_sampler

        events = list(self.tree._leaves)
        streams = np.random.SeedSequence(entropy).spawn(len(events))
        out: Dict[Hashable, np.ndarray] = {}
        for i, e in enumerate(events):
            if e not in names:
                continue
            u = (
                np.random.Generator(np.random.PCG64(streams[i])).random(size)
                if uniforms is None
                else uniforms(e)
            )
            model = self.tree._leaves[e]
            if _is_chance(model):
                p = (
                    model
                    if isinstance(model, float)
                    else float(np.ravel(model.ff(1.0))[0])
                )
                out[e] = np.where(u < p, 0.0, np.inf)
                continue
            sampler = stream_sampler(model)
            if sampler is None:
                raise NotImplementedError(
                    f"The model of event {e!r} cannot be drawn from its "
                    "quantile function, which the simulation of a tree with "
                    "dynamic gates takes: give it a surpyval distribution."
                )
            out[e] = np.asarray(sampler(u), dtype=float)
        return out

    def simulate(
        self,
        root: Hashable,
        size: int,
        entropy: Optional[int],
        uniforms: Optional[Callable[[Hashable], np.ndarray]] = None,
    ) -> np.ndarray:
        """``size`` simulated times at which ``root`` occurs (``inf``
        where it never does), its subtree simulated alone (each event's
        uniforms ``uniforms(event)`` where given, see ``_lives``)."""
        return self._simulated(root, size, entropy, uniforms)[root]

    def _simulated(
        self,
        root: Hashable,
        size: int,
        entropy: Optional[int],
        uniforms: Optional[Callable[[Hashable], np.ndarray]] = None,
    ) -> Dict[Hashable, np.ndarray]:
        """``simulate``'s times of ``root`` and of everything its time
        depends on, in the same simulations."""
        gates = self.tree._gates
        needed: Set[Hashable] = set()
        stack = [root]
        while stack:
            x = stack.pop()
            if x in needed:
                continue
            needed.add(x)
            stack.extend(self._depends(x))
            if x in self.owners:
                stack.extend(self.owners[x])
            if x in self.pool_of:
                stack.extend(self.pool_of[x])
        lives = self._lives(
            {x for x in needed if x in self.tree._leaves},
            size,
            entropy,
            uniforms,
        )
        times: Dict[Hashable, np.ndarray] = {}
        done: Set[Hashable] = set()
        for x in self.order:
            if x not in needed or x in times:
                continue
            if x in gates:
                gate = gates[x]
                if x in self.pool_of:
                    self._run_pool(self.pool_of[x], lives, times)
                    continue
                if gate.kind in ("spare", "seq"):
                    self._run(x, lives, times)
                    continue
                stack_ = np.vstack([times[c] for c in gate.inputs])
                if gate.kind == "pand":
                    ordered = np.all(stack_[:-1] <= stack_[1:], axis=0)
                    times[x] = np.where(ordered, stack_[-1], np.inf)
                else:
                    times[x] = np.sort(stack_, axis=0)[gate.k - 1]
            elif x in self.role:
                owner = self.role[x]
                if owner in self.pool_of:
                    self._run_pool(self.pool_of[owner], lives, times)
                elif owner not in done:
                    self._run(owner, lives, times)
                    done.add(owner)
            else:
                times[x] = lives[x]
        return times

    def reserve(self, gate, x: Hashable) -> float:
        """How fast the spare ``x`` of a SPARE ``gate`` ages in reserve: at
        the gate's dormancy factor, but for one that is a probability. It
        is down from the start or never, as a hot one that is dead on
        arrival or never fails."""
        return 1.0 if _is_chance(self.tree._leaves[x]) else gate.dormancy

    def _run(
        self,
        name: Hashable,
        lives: Dict[Hashable, np.ndarray],
        times: Dict[Hashable, np.ndarray],
    ) -> None:
        """A SPARE or SEQ gate's time, and those of its spares or
        members, into ``times`` (once)."""
        if name in times:
            return
        gate = self.tree._gates[name]
        with np.errstate(invalid="ignore"):
            if gate.kind == "seq":
                clock = np.zeros_like(lives[gate.inputs[0]])
                for x in gate.inputs:
                    clock = clock + lives[x]
                    times[x] = clock
                times[name] = clock
                return
            clock = times[gate.inputs[0]]
            for x in gate.inputs[1:]:
                life, a = lives[x], self.reserve(gate, x)
                # A cold one may be dead on arrival, but is found so later.
                in_reserve = life / a if a > 0.0 else np.inf
                passed = in_reserve <= clock
                ends = np.where(passed, clock, clock + life - a * clock)
                times[x] = np.where(passed, in_reserve, ends)
                clock = ends
        times[name] = clock

    def _run_pool(
        self,
        pool: tuple,
        lives: Dict[Hashable, np.ndarray],
        times: Dict[Hashable, np.ndarray],
    ) -> None:
        """The times of the SPARE gates of a pool that share spares, and
        of their spares, into ``times`` (once): one instant per sample at a
        time, the gates whose working units fail first each taking, in the
        tree's order, the first spare of its own list that has neither
        failed in reserve nor been taken."""
        if pool[0] in times:
            return
        gates = self.tree._gates
        spares = {
            x: self.reserve(gates[g], x)
            for g in pool
            for x in gates[g].inputs[1:]
        }
        with np.errstate(invalid="ignore"):
            clock = np.vstack([times[gates[g].inputs[0]] for g in pool])
            done = np.zeros(clock.shape, dtype=bool)
            size = clock.shape[1]
            taken = {x: np.zeros(size, dtype=bool) for x in spares}
            # When each fails if it is never switched in.
            reserve = {
                x: lives[x] / a if a > 0.0 else np.full(size, np.inf)
                for x, a in spares.items()
            }
            ends = dict(reserve)
            while not done.all():
                # A working unit that never fails needs no spare.
                done |= np.isinf(clock)
                first = np.where(done, np.inf, clock).min(axis=0)
                for i, g in enumerate(pool):
                    now = clock[i].copy()
                    lost = ~done[i] & (now == first)
                    for x in gates[g].inputs[1:]:
                        take = lost & ~taken[x] & (reserve[x] > now)
                        end = now + lives[x] - spares[x] * now
                        ends[x] = np.where(take, end, ends[x])
                        clock[i] = np.where(take, end, clock[i])
                        taken[x] |= take
                        lost &= ~take
                    # What found no spare is down for good.
                    done[i] |= lost
        for i, g in enumerate(pool):
            times[g] = clock[i]
        for x in spares:
            times[x] = ends[x]
