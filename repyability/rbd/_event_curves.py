"""Events that are repaired or tested, for a structure that is not drawn as
a block diagram: a fault tree's (and a network's, which can take them the
same way).

Each event is a component spec, as a ``RepairableRBD`` takes one: its
``"reliability"``, its ``"repairability"`` and, for a hidden failure found
by periodic tests, its ``"inspection"`` (and its ``"priority"`` for a
repair crew); or a ``MarkovComponent``, restored by its own transitions.
Its curves come from the
repairable machinery with no renewal code of its own: the events are the
components of one ``RepairableRBD`` (``Structured``) whose structure is
the owner's decomposition (a tree's decision diagram, repeated events and
VOTE gates included), so that the diagram's values over time
(``point_unavailability``, ``mission_unavailability``,
``failure_frequency``, ``expected_failures``) and in the long run
(``mean_unavailability``, ``system_failure_frequency``) are the
owner's.

A tree may mix them with events that are not repaired (#831): a fixed
probability ``q`` (down with it at every time, never failing over time:
``w = 0``), which the diagram adds to the structure's inputs wherever it
is evaluated (``_node_pairs``), so that every value over time and in the
long run takes it; and a life that is not repaired, down from its failure
on (``q(t) = F(t)``, ``w(t)`` its density), which follows a curve of its
own (``LifeCurve``) beside the components' and has no long run. With
common-cause groups over its repaired events (the diagram's own
``ccf_groups``), the diagram's values are its groups' chains' (see
``_ccf_groups``), conditioned on module by module over the structure,
and the owner's measures at a time condition on the groups' joint
states then (``grouped_at``).
"""

from functools import partial
from typing import (
    Any,
    Collection,
    Dict,
    Hashable,
    Mapping,
    Optional,
    Tuple,
)

import numpy as np

from repyability.rbd import _curves, _long_run, _windows
from repyability.rbd._crews import _markov
from repyability.rbd._measures import density
from repyability.rbd._point_availability import (
    Atoms,
    _atoms,
    _spread_density,
    knots,
)
from repyability.rbd.repairable_rbd import RepairableRBD
from repyability.utils.vectors import just_after

#: The keys an event's spec may have: its life, its repair, its tests, and
#: its priority for a repair crew.
EVENT_SPEC_KEYS = ("reliability", "repairability", "inspection", "priority")


def checked_spec(name: Hashable, spec: Mapping, convert: str) -> dict:
    """An event's ``spec``, its keys checked (the values are checked as a
    diagram's component's are, when ``Structured`` is built). Any other
    key refuses, naming the diagram (``convert``) that takes it."""
    unknown = set(spec) - set(EVENT_SPEC_KEYS)
    if unknown:
        raise ValueError(
            f"Event {name!r} has key(s) {sorted(map(str, unknown))}: an "
            f"event takes {', '.join(EVENT_SPEC_KEYS)} only. For costs, "
            "preventive maintenance, standby units, spares and the rest, "
            f"convert the structure with {convert} and give its "
            "components the full spec."
        )
    return dict(spec)


class LifeCurve:
    """An event that is not repaired, as a curve (see
    ``_point_availability``): up until its life ends and down from then
    on, ``sf(t)``, its failures by ``t`` ``F(t)`` and its failure
    intensity its density. It bends between its life's quantiles
    (``knots``), which are its breaks, and is never constant (it has no
    long run). ``jumps`` are the exact times it may fail at, each with its
    probability: 0, dead on arrival, and any fixed length of its life."""

    period = None
    settle = np.inf

    def __init__(self, model):
        self.model = model
        self._knots = knots(model)
        dead = float(self.down_at(np.zeros(1))[0])
        self.jumps = [(0.0, dead)] if dead > 0.0 else []
        self.jumps += _atoms(self.down_at, self._knots, np.inf)
        self._density = _spread_density(
            self.down_at, partial(density, model), self._knots, np.inf
        )

    def _values(self, f, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        with np.errstate(all="ignore"):
            values = np.asarray(f(x), dtype=float)
        return np.broadcast_to(values, x.shape).copy()

    def at(self, x: np.ndarray) -> np.ndarray:
        return self._values(self.model.sf, x)

    def down_at(self, x: np.ndarray) -> np.ndarray:
        return self._values(self.model.ff, x)

    failed_at = down_at

    def intensity(self, x: np.ndarray) -> np.ndarray:
        """Its failures per unit of time at ``x``: its density, but for
        its ``jumps``, which have no rate."""
        return self._density(np.asarray(x, dtype=float))

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """Its expected events before each time ``x``: one failure, by
        ``F(x)`` less its chance of being then, and nothing else (it is
        not repaired)."""
        zero = np.zeros(np.shape(x))
        failed = self.down_at(x)
        for at, chance in self.jumps:
            failed -= chance * (np.asarray(x, dtype=float) == at)
        return {
            "failures": failed,
            "planned": zero,
            "corrective": zero,
            "preventive": zero,
            "inspections": zero,
        }

    def atoms(self, stop: float) -> Atoms:
        """Its failure at each of its ``jumps`` before ``stop``."""
        before = [jump for jump in self.jumps if jump[0] < stop]
        at, chance = np.array(before, dtype=float).reshape(-1, 2).T
        zero = np.zeros(len(at))
        return Atoms(at, chance, zero, zero, chance, zero)

    def breaks(self, start: float, stop: float) -> np.ndarray:
        """Its life's quantiles in ``[start, stop]``, between which it is
        smooth (see ``curve_breaks``)."""
        k = self._knots
        return k[(k >= start) & (k <= stop)]

    knots = breaks

    def grids(self) -> list:
        return []

    def may_jump(self, start: float, stop: float) -> np.ndarray:
        """The times of its ``jumps`` in ``[start, stop]``: its quantiles,
        where it only bends, may lie next to a time asked for."""
        at = np.array([time for time, _ in self.jumps], dtype=float)
        return at[(at >= start) & (at <= stop)]


class Structured(RepairableRBD):
    """A ``RepairableRBD`` of the events (in series, as drawn), evaluated
    over ``structure``: a decomposition over the events working, which
    stands for the diagram's own (see ``RBD._decomposition``). The
    structure's other inputs are the events that are not repaired:
    ``fixed``, each a probability of being down at every time, and
    ``lives``, each a life that is not repaired (a ``LifeCurve``). With
    ``ccf_groups``, over the repaired events, as a diagram takes them. The
    owner follows the levels of the events in ``levels`` through their
    stages or states (see ``_capacity_models``), and of the others only
    whether they are down."""

    def __init__(
        self,
        specs: Mapping[Hashable, dict],
        structure: Any,
        fixed: Optional[Mapping[Hashable, float]] = None,
        lives: Optional[Mapping[Hashable, Any]] = None,
        ccf_groups: Optional[list] = None,
        levels: Collection[Hashable] = (),
    ):
        self._fixed = dict(fixed or {})
        self._levels = frozenset(levels)
        self._lives = {name: LifeCurve(m) for name, m in (lives or {}).items()}
        names = list(specs)
        taken = set(names)
        ends = []
        for base in ("input", "output"):
            end = base
            while end in taken:
                end = f"{end}'"
            taken.add(end)
            ends.append(end)
        nodes = [ends[0], *names, ends[1]]
        super().__init__(
            list(zip(nodes[:-1], nodes[1:])),
            dict(specs),
            input_node=ends[0],
            output_node=ends[1],
            ccf_groups=ccf_groups,
        )
        # Built as a series diagram (every event relevant, each checked
        # as a component), and evaluated over the structure from now on,
        # with what the structure says is carried in each state, if it is
        # a network's with capacities.
        self._structure = structure
        self.capacity = dict(getattr(structure, "capacity", {}))

    def _decomposition(self):
        structure = self.__dict__.get("_structure")
        return super()._decomposition() if structure is None else structure

    def _capacity_models(self) -> dict:
        """``RepairableRBD._capacity_models``, of the events whose levels
        the owner follows."""
        return {
            node: model
            for node, model in super()._capacity_models().items()
            if node in self._levels
        }

    def _capacity_arrays(
        self,
        arrays: Dict,
        size: int,
        own: Optional[Dict] = None,
        failures: Optional[Dict] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """``RBD._capacity_arrays``, by the structure."""
        return self._structure.capacity_distribution(arrays, own, failures)

    def _capacity_in_states(
        self, arrays: Dict, size: int, own: Optional[Dict] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """``RBD._capacity_in_states``, by the structure."""
        return self._structure.capacity_in_states(arrays, size, own)

    def _evaluated_nodes(self) -> list:
        """The components, and the lives that are not repaired, whose
        probabilities come with the components' (from their curves)."""
        return [*self.nodes, *self.__dict__.get("_lives", ())]

    def _unrepaired_curves(self) -> dict:
        """The curves of the lives that are not repaired (see
        ``_curves._availability_curves``)."""
        return dict(self._lives)

    def _node_arrays(
        self, node_probabilities: Dict, failures: bool = False
    ) -> tuple:
        """``RBD._node_arrays``, with the fixed events' probabilities of
        not being down (or, where they are ``failures``, of being down)."""
        arrays, size = super()._node_arrays(node_probabilities, failures)
        for event, q in self.__dict__.get("_fixed", {}).items():
            arrays[event] = np.full(size, q if failures else 1.0 - q)
        return arrays, size

    def _node_pairs(
        self, node_probabilities: Dict, node_failures: Optional[Dict] = None
    ) -> tuple:
        """``RBD._node_pairs``, with each fixed event down with its
        probability exactly."""
        p, q, size = super()._node_pairs(node_probabilities, node_failures)
        for event, value in self.__dict__.get("_fixed", {}).items():
            q[event] = np.full(size, value)
        return p, q, size


def _horizon(times: np.ndarray) -> float:
    """The time that the curves are followed to, for their values at the
    ``times`` (0 for none): just past the last, as a diagram's own are (see
    ``_windows._point``)."""
    return just_after(float(times.max())) if times.size else 0.0


def _curves_to(rbd: Structured, times: np.ndarray, stages: bool = False):
    """Each event's curve to the last of the ``times``, from new; with
    ``stages``, through the stages of those whose levels are followed."""
    states = _curves._states(rbd, None, frozenset())
    return _curves._availability_curves(
        rbd, _horizon(times), frozenset(), state=states, stages=stages
    )


def down_at(rbd: Structured, times: np.ndarray) -> Dict[Hashable, Any]:
    """Each event's probability of being down at the ``times``, worked out
    in its own right (see ``_curves._nodes_down_at``), a time a rounding
    before a date read at it (see ``_windows.at_instants``)."""
    curves = _curves_to(rbd, times)
    times = _windows.at_instants(curves.values(), times)
    return _curves._nodes_down_at(curves, times)


def grouped_at(rbd: Structured, times: np.ndarray) -> Tuple[dict, list]:
    """With common-cause groups, at the ``times``: each event's
    probability of being down (one outside the groups in its own right,
    see ``down_at``; a member's from its group's chain, summed over its
    combinations), and each group's members' joint states then (its
    ``_ccf_chain.GroupStates``), which ``_ccf_groups._ccf_tabled``
    conditions on."""
    from repyability.rbd import _ccf_groups
    from repyability.rbd._ccf_chain import GroupStates

    grouped = _ccf_groups._groups_curve(rbd, _horizon(times))
    times = _windows.at_instants([grouped], times)
    down = _curves._nodes_down_at(grouped.curves, times)
    tables = []
    for group in grouped.system.groups:
        chances = np.asarray(group.probabilities(times), dtype=float)
        tables.append(GroupStates(tuple(group.members), group.down, chances))
        for k, member in enumerate(group.members):
            down[member] = chances @ np.where(group.down[:, k], 1.0, 0.0)
    return down, tables


#: How a Markov component is followed.
_CHAIN = "its Markov chain, followed over time"


def down_routes(rbd: Structured) -> Dict[Hashable, Tuple[str, str]]:
    """How each event's probability of being down at a time is worked
    out (see ``routes.with_nodes``): in closed form for an exponential
    life and repair, else from its curve, numerically, or refused, as its
    curve is."""
    from repyability.rbd import routes as r

    out = _followed(
        rbd,
        "availability",
        "an exponential life and repair, in closed form",
        "its renewal (or test) cycle's curve, on a grid",
    )
    for node in rbd._fixed:
        out[node] = (r.EXACT, "a fixed probability")
    for node in rbd._lives:
        out[node] = (r.EXACT, "not repaired: its life's F(t)")
    return out


def _followed(
    rbd: Structured, kind: str, closed_form: str, curve: str
) -> Dict[Hashable, Tuple[str, str]]:
    """How what is asked of each component's curve (see
    ``_curves._node_over_time``, which says what it refuses) is worked
    out: by its ``closed_form``, if it has one, else by its ``curve``."""
    from repyability.rbd import routes as r

    closed = _curves._closed_form_rates(rbd, None) if closed_form else {}
    out = {}
    for node in rbd.components:
        route, how = _curves._node_over_time(rbd, node, kind)
        if route != r.REFUSED:
            route, how = r.NUMERICAL, _CHAIN if _markov(rbd, node) else curve
            if node in closed:
                route, how = r.EXACT, closed_form
        out[node] = route, how
    return out


def intensity_routes(
    rbd: Structured, name: str
) -> Dict[Hashable, Tuple[str, str]]:
    """How each event's failure intensity is worked out for the analysis
    ``name``: at a time, exactly for a constant failure rate whose
    probability of being down is exact, else on its curve's grid; in the
    long run, as its long-run values are; over a window, numerically; or
    refused, as those are."""
    from repyability.rbd import routes as r

    # A fixed probability never fails over time; a life that is not
    # repaired fails once, by F(t), at its density.
    lives = {
        node: (
            (r.EXACT, "not repaired: its life's F(t)")
            if name == "expected_failures"
            else (r.EXACT, "not repaired: its life's density")
        )
        for node in rbd._lives
    }
    if name == "system_failure_frequency":
        return _long_run._long_run_nodes(rbd)
    if name == "expected_failures":
        followed = _followed(
            rbd, "window", "", "its renewal equation, on a grid"
        )
    else:
        followed = _followed(
            rbd,
            "window",
            "its constant rate while it works",
            "its life's density, and its later units' failures from its "
            "renewal (or test) cycle's curve, on a grid",
        )
    return {**followed, **lives}
