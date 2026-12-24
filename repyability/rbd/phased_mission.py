"""Phased missions (#100): a mission that runs through phases (take-off,
cruise, landing), each with its own duration and its own diagram over the
same non-repairable components.

A component that fails in one phase stays failed in the later ones, so the
phases are not independent, and the mission's reliability is not the
product of theirs. The mission succeeds if each phase's diagram works
throughout the phase; as the components only ever fail, that is its
working at the phase's end, ``T_j``. (Blocks repaired during the phases,
``repairability``, can fail and come back, so the mission then fails at
the first instant a phase's diagram is down: see ``_mission_repairs``.)

The exact values use the classic transformation of Esary and Ziehms (1975):
a component's life through the mission is a chain of independent segments,
one per phase, the ``k``-th survived with probability ``R(T_k) /
R(T_{k-1})``, and the component works at ``T_j`` if it survives its first
``j`` segments. The mission succeeds when every phase's diagram works with
its components so, a condition on independent segments that a binary
decision diagram works out exactly (#142), after Zang, Sun and Trivedi
(1999): each phase's structure is built from its diagram's modules and
core (see ``modular.py``) as an ordered decision diagram over the
segments, a component's segments next to each other in phase order, and
the phases are combined by conjunction (see ``_ordered_bdd.py``). No path
set is listed, so a meshed phase stays as cheap as its diagram.
``METHOD = "paths"`` decomposes the phases' minimal path sets over the
segments instead, as before (``_mission_plan``). The simulation draws each
component's life once per mission instead.

The importance measures (#316) hold a component across every phase: working
throughout (every segment survived) or failed from the start (from the
first phase it can fail in, those in which it is guaranteed or not called
on survived), and replay the plan with its segments so held. The mission's
minimal cut sets are sets of events "component failed by the end of phase
j", from the phases' own cut sets with the usual phased-mission minimisation
(a set is dropped when another is implied by it: fewer components, or later
phases); the exact Fussell-Vesely importance takes the probability that some
cut set naming a component has occurred from a decision diagram of those
events over the segments (``_cut_set_plan``).
"""

import dataclasses
import json
import math
from typing import (
    TYPE_CHECKING,
    Any,
    Collection,
    Dict,
    Hashable,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np

from repyability._version import __version__
from repyability.rbd import (
    _barlow_proschan,
    _measures,
    _mission_ccf,
    _mission_chain,
    _mission_repairs,
    _mission_runs,
    _mission_uncertainty,
)
from repyability.rbd import _montecarlo as montecarlo
from repyability.rbd import bdd, modular, routes
from repyability.rbd._differential import check as check_differential
from repyability.rbd._differential import shares
from repyability.rbd._importances import with_importances
from repyability.rbd._measures import Level, Stretch, SystemValues, gained
from repyability.rbd._mission_results import (
    MissionDrivers,
    MissionPhaseSummary,
    MissionSummary,
    wilson_band,
)
from repyability.rbd._mission_settings import (
    BlockSetting,
    Life,
    MissionPhase,
    behaviour,
    instant_demands,
    life_of,
    on_demand,
    setting_from_dict,
    setting_to_dict,
    settings_to_dict,
)
from repyability.rbd._ordered_bdd import FALSE, TRUE, OrderedBDD
from repyability.rbd._units import diagram_unit, stamp_unit
from repyability.rbd.ccf import as_groups
from repyability.rbd.dependencies import check_repaired, written_out
from repyability.rbd.rbd import Pairs
from repyability.rbd.results import (
    ConfidenceInterval,
    ImportanceTable,
    UncertaintyImportance,
    UncertaintyResult,
)
from repyability.rbd.shannon import (
    _plan_rows,
    replay,
    room,
    value_and_gradient,
)
from repyability.utils.checks import one_of, real_array, simulation_options
from repyability.utils.deprecation import refuse_removed_names
from repyability.utils.json_io import read_json, write_json
from repyability.utils.wrappers import numpy_seed

#: How the exact values are worked out: ``"bdd"`` (the default), by the
#: phases' decision diagrams over the segments, or ``"paths"``, by the
#: Shannon decomposition of the phases' minimal path sets over them
#: (slower, but for the smallest missions). Read when a mission's values
#: are first worked out.
METHOD = "bdd"

#: The most nodes of the missions's decision diagram before the exact values
#: refuse, pointing to the simulation (and of the cut sets' diagram before
#: the exact Fussell-Vesely importance refuses, pointing to the rare-event
#: sum).
MAX_NODES = 1_000_000

#: The most distinct sub-problems the decomposition of the path sets
#: (``METHOD = "paths"``) solves before it refuses.
MAX_STATES = 200_000

#: About how many values the decision diagram's replay for several times at
#: once keeps: the times are taken as many at a time as its steps leave room
#: for, which no value depends on.
_REPLAYED = 1_000_000

if TYPE_CHECKING:
    from repyability.rbd.results import Lever, TornadoResult

# A value at the end of each phase: numbers, the last of a list an array
# where it is for several times within its phase (``_system_values``).
_AtEnds = Union[np.ndarray, List[Any]]

# The settings a member of a common-cause group may have in a phase.
_PLAIN = (BlockSetting(), BlockSetting(state="not_needed"))

# Value slots 0 and 1 of a plan hold the mission failing and succeeding.
_FAIL, _SUCCEED = 0, 1


class _Phase(NamedTuple):
    name: Hashable
    duration: float
    rbd: Any
    #: When the phase ends, from the mission's start.
    end: float
    #: The components its diagram uses.
    components: Tuple[Hashable, ...]


def _mission_plan(families: Sequence[Sequence[frozenset]]) -> tuple:
    """The Shannon decomposition of the probability that each of
    ``families`` has a set whose elements are all active (the elements
    independent), as a plan ``_shannon_value_and_gradient`` replays: step
    ``i`` fills value slot ``i + 2`` from its pivot's two branches.

    A state is the families still to be satisfied, each with the elements
    already active taken out of its sets: a family with an empty set is
    satisfied and drops out, and a state with a family that has no set left
    fails. Each distinct state is solved once.

    Raises
    ------
    NotImplementedError
        If more than ``MAX_STATES`` states are needed.
    """
    slots: Dict[frozenset, int] = {}
    steps: List[tuple] = []

    def settle(families) -> Optional[frozenset]:
        """The state of ``families``: None if one cannot be satisfied."""
        state = []
        for family in families:
            if frozenset() in family:
                continue
            if not family:
                return None
            state.append(family)
        return frozenset(state)

    def known(state: Optional[frozenset]) -> Optional[int]:
        if state is None:
            return _FAIL
        if not state:
            return _SUCCEED
        return slots.get(state)

    def split(state: frozenset) -> list:
        # Pivot on the element in the most sets, the lowest on a tie (the
        # elements are numbered, so the plan is the same in every run).
        counts: Dict[int, int] = {}
        for family in state:
            for elements in family:
                for element in elements:
                    counts[element] = counts.get(element, 0) + 1
        pivot = max(counts, key=lambda e: (counts[e], -e))
        active = settle(
            frozenset(s - {pivot} for s in family) for family in state
        )
        inactive = settle(
            frozenset(s for s in family if pivot not in s) for family in state
        )
        return [state, pivot, [active, inactive], []]

    root_state = settle(frozenset(family) for family in families)
    root = known(root_state)
    stack = []
    if root is None:
        assert root_state is not None
        stack.append(split(root_state))
    while stack:
        state, pivot, branches, solved = stack[-1]
        if len(solved) < 2:
            branch = branches[len(solved)]
            slot = known(branch)
            if slot is None:
                if len(slots) + len(stack) > MAX_STATES:
                    raise NotImplementedError(
                        "The mission is too large to solve exactly (more "
                        f"than {MAX_STATES:,} states of its decomposition). "
                        "Simulate it: method='simulate'."
                    )
                stack.append(split(branch))
            else:
                solved.append(slot)
            continue
        steps.append((pivot, solved[0], solved[1]))
        slots[state] = len(steps) + 1
        stack.pop()
        if stack:
            stack[-1][3].append(slots[state])
        else:
            root = slots[state]
    assert root is not None
    return steps, root


def _phase_diagram(
    manager: OrderedBDD, rbd, j: int, rank: Dict[Hashable, int], count: int
) -> int:
    """Phase ``j``'s structure as a decision diagram over the segments:
    built from its diagram's modules and core (see ``modular.py``, the
    junctions folded in as always working), each component working when
    its first ``j + 1`` segments are survived. Component ``c``'s ``k``-th
    segment is variable ``rank[c] * count + k``, so a component's segments
    are decided together, in phase order."""
    try:
        decomposition = rbd._set_structure()
    except ValueError:
        return FALSE  # no set of working nodes makes the phase work
    if decomposition.always_works:
        return TRUE
    made: List[int] = []
    for term in decomposition.terms:
        kind = term[0]
        if kind == modular.NODE:
            chain = TRUE
            for k in range(j, -1, -1):
                chain = manager.node(rank[term[1]] * count + k, FALSE, chain)
            made.append(chain)
        elif kind == modular.SERIES:
            made.append(manager.conjunction([made[c] for c in term[1]]))
        elif kind == modular.PARALLEL:
            made.append(manager.disjunction([made[c] for c in term[1]]))
        else:
            made.append(manager.at_least([made[c] for c in term[1]], term[2]))
    if decomposition.root is not None:
        return made[decomposition.root]
    steps, root = decomposition.core_plan()
    slots = [FALSE, TRUE]
    for pivot, active, inactive in steps:
        slots.append(manager.ite(made[pivot], slots[active], slots[inactive]))
    return slots[root]


def _replayed(plan: tuple, p: Dict[int, Any], q: Dict[int, Any]) -> list:
    """The probabilities that the mission of ``plan`` succeeds and that it
    fails, for the segments' survival probabilities ``p`` and their
    complements ``q`` (by element number; numbers, or arrays of a value
    for each of several times), each to its own relative precision: the
    plan replayed with the terminals of failing and succeeding at 0 and 1,
    and again with them swapped."""
    pivots, actives, inactives, names = _plan_rows(plan)
    works = [p[name] for name in names]
    fails = [q[name] for name in names]
    return [
        replay(
            pivots,
            actives,
            inactives,
            plan[1],
            works,
            fails,
            room(len(pivots), fail, work),
        )
        for fail, work in ((0.0, 1.0), (1.0, 0.0))
    ]


def _outcomes(
    plan: tuple, p: Dict[int, float], q: Dict[int, float]
) -> Tuple[float, float]:
    """``_replayed`` for one time, as two numbers."""
    success, failure = _replayed(plan, p, q)
    return float(success), float(failure)


def _weaker(one: Dict[Hashable, int], other: Dict[Hashable, int]) -> bool:
    """Whether the cut set ``one`` (each component's phase, by number) is
    implied by ``other`` and is not it: every event of ``one`` follows from
    one of ``other``, the same component failed by that phase or an
    earlier one. Then ``other`` is no minimal cut set."""
    return one != other and all(
        component in other and other[component] <= phase
        for component, phase in one.items()
    )


@refuse_removed_names
class PhasedMission:
    """A mission through phases, each with its own duration and diagram over
    the same non-repairable components.

    A mission (take-off, cruise, landing) runs through its phases in order.
    Each phase is a ``NonRepairableRBD`` over some of the mission's
    components, which it must keep working for the phase's duration. A
    component is the same in every phase that uses it (the same node name,
    with the same model), and its life runs through the whole mission: once
    failed, it stays failed in the later phases, even those whose diagrams
    tolerate it. So the phases are not independent, and the mission's
    reliability is not the product of theirs. The mission succeeds if every
    phase's diagram works to the phase's end.

    ``reliability`` and ``phase_failure_probabilities`` are exact by
    default: each component's life through the mission is a chain of
    independent segments, one per phase (Esary and Ziehms, 1975), and the
    phases' structures over those segments are combined in one binary
    decision diagram, built from their diagrams' modules and cores
    without listing path sets (see the module docstring), up to
    ``MAX_NODES`` nodes. ``method="simulate"`` draws each component's life
    once per mission
    instead, and ``reliability_interval`` gives the simulated reliability
    with a confidence interval, to a tolerance if asked. The importance
    measures (``birnbaum_importance`` and the others) hold a component
    across every phase, working throughout or failed from the start, and
    ``minimal_cut_sets`` gives the events, a component failed by the end
    of a phase, that together fail the mission. The structural importance
    counts each component's state as the phase it fails in, or none, so
    it is of the profile as given. There is no ``mean``, as a mission that
    succeeds has no time to failure (``mean_time_to_failure`` is of the
    missions that fail): ``expected_mission_time`` is the
    mean time it runs, to its failure or its end. ``ccf_groups`` gives the
    mission common-cause groups, each shared cause a component of its own
    that fails its members from the phase it strikes in, and
    ``repairability`` the blocks repaired while the mission runs.
    ``levers()`` lists the
    components' parameters and the phases' durations, which
    ``parameter_sensitivity`` differences and ``with_levers`` moves, and
    ``to_dict`` and ``to_json`` save the mission (``from_dict`` and
    ``from_json`` load it).

    Parameters
    ----------
    phases : Sequence[tuple[Hashable, float, NonRepairableRBD]]
        The phases in order, each a ``(name, duration, rbd)``: a distinct
        name, a duration (finite, and not negative: a phase of no duration
        needs its diagram working at that instant), and the phase's
        diagram, whose node names are the mission's components.
    ccf_groups : CCFGroup or list of CCFGroup, optional
        Common-cause groups over the mission's components: a shared cause
        that strikes in one phase fails its members from then on. A
        group's model has a life for each cause: one that splits the
        failure rate (``BetaFactor(beta, basis="rate")``, an ``MGL`` or
        ``AlphaFactor`` so), whose members carry one surpyval parametric
        model, or ``Shocks`` at a rate of their own, for members of any
        models. Each shared cause is then a component of the mission,
        named ``("cause", members it fails)`` (``"cause 1"``, ``"cause
        2"``, ... with several groups), and a member's own entry is that
        of its own failures. See the [phased missions
        guide](../guide/phased-missions.md).
    repairability : dict, optional
        The blocks repaired during the phases: each one's model of its
        repair times, by name. Such a block is under repair from the
        moment it fails and then runs again, as good as new, whatever
        the phase by then (while a block on standby runs in its place, it
        waits, the next to be called on). The mission then fails at the
        first instant the diagram of the phase under way is down, and at a
        phase's start if its diagram is down then. Exact where every life
        has a constant failure rate and every repair is exponential (a
        Markov chain through the phases), and simulated otherwise. A
        repaired block is in no common-cause group. See the [phased
        missions guide](../guide/phased-missions.md).

    Attributes
    ----------
    phases : list
        The phases, each with its ``name``, ``duration``, ``rbd``, ``end``
        (from the mission's start) and the ``components`` it uses.
    components : dict
        Each component's model, by node name, in order of first use: with
        common-cause groups, a member's model of its own failures, and
        each shared cause's.
    ccf_groups : list
        The common-cause groups.
    repairability : dict
        Each repaired block's model of its repair times, by name.
    duration : float
        The mission's length: the sum of the phases' durations.

    Raises
    ------
    ValueError
        If ``phases`` is empty, a phase is not a ``(name, duration, rbd)``
        with a distinct name, a duration that is finite and not negative
        and a ``NonRepairableRBD``, a phase's diagram has common-cause
        groups of its own, a node name has different models in different
        phases, or a common-cause group is not one of the mission's (a
        member that is not a component or is in two groups, members of
        different models, a model that splits a failure probability, or
        members' models that take no hazard ratio), or ``repairability``
        is not a dict of the mission's components' repair models (or
        names a member of a group, or a block whose life is a
        probability of failing).
    TypeError
        If a repair model is not a model of a time, or is a surpyval
        distribution itself.

    Examples
    --------
    Two engines, either of which is enough to cruise, but both needed to
    take off, for 0.1 hours then 5:

    >>> import surpyval as surv
    >>> from repyability import NonRepairableRBD, PhasedMission
    >>> engine = surv.Exponential.from_params([0.01])
    >>> both = NonRepairableRBD(
    ...     [("s", "e1"), ("e1", "e2"), ("e2", "t")],
    ...     {"e1": engine, "e2": engine},
    ... )
    >>> either = NonRepairableRBD(
    ...     [("s", "e1"), ("s", "e2"), ("e1", "t"), ("e2", "t")],
    ...     {"e1": engine, "e2": engine},
    ... )
    >>> mission = PhasedMission(
    ...     [("take-off", 0.1, both), ("cruise", 5.0, either)]
    ... )
    >>> round(mission.reliability(), 6)
    0.995628
    """

    def __init__(
        self,
        phases: Sequence[Tuple[Hashable, float, Any]],
        ccf_groups: Any = None,
        repairability: Optional[Mapping[Hashable, Any]] = None,
    ):
        phases = list(phases)
        if not phases:
            raise ValueError("A mission needs at least one phase.")
        self._build(phases, as_groups(ccf_groups), repairability)
        self._depend([d for _, _, rbd in phases for d in rbd.dependencies])

    def _depend(self, dependencies: list) -> None:
        """Keep its diagrams' ``dependencies``, for a campaign or a
        programme to check, having checked them against its own repairs."""
        self._dependencies = dependencies
        check_repaired(dependencies, self.repairability, "a mission")

    def _build(
        self,
        phases: list,
        groups: list,
        repairability: Optional[Mapping[Hashable, Any]],
        settings: Optional[List[MissionPhase]] = None,
    ) -> None:
        """Make the mission of ``phases`` (each a ``(name, duration,
        rbd)``), its blocks behaving in them as ``settings`` say (see
        ``from_diagram``; every block working by default)."""
        # As given, for ``with_levers`` (see ``_from_args``).
        self._init_args: Dict[str, Any] = {
            "phases": phases,
            "ccf_groups": groups,
            "repairability": repairability,
        }
        self.components, self.phases, end = self._read(phases)
        if settings is None:
            settings = [
                MissionPhase(phase.name, phase.duration)
                for phase in self.phases
            ]
        # The components as given: with common-cause groups, the members
        # with their whole lives, and no cause.
        self._given: Dict[Hashable, Any] = self.components
        self.ccf_groups: list = _mission_ccf.checked(
            groups, self._given, phases
        )
        # Each component's model as a life, a block's that fails on demand
        # as its life in demands.
        lives, settings = on_demand(self.components, settings)
        if self.ccf_groups:
            # Each shared cause a component of its own, after each member
            # it fails in every phase's diagram, and called on as its
            # members are (see ``_mission_ccf``).
            settings = _mission_ccf.called_on(self.ccf_groups, lives, settings)
            self.components, self.phases, end = self._read(
                _mission_ccf.written(phases, self.ccf_groups, lives)
            )
            lives, settings = on_demand(self.components, settings)
        self.duration = end
        # The blocks repaired during the phases, each with its model of
        # its repair times (see ``_mission_repairs``).
        self.repairability: Dict[Hashable, Any] = _mission_repairs.checked(
            repairability, self, lives
        )
        _mission_repairs.check_settings(self.repairability, settings)
        # The unit the components' models (and so the phases' durations)
        # are in, None if they name none; a warning names the components
        # when they name different units. A component that every phase
        # counts in demands is in no unit of time.
        self.unit: Optional[str] = diagram_unit(
            {
                node: model
                for node, model in self.components.items()
                if any(node not in phase.demands for phase in settings)
            },
            "mission",
        )
        # Each phase's settings of its blocks, and each component's life on
        # its running clock.
        self._settings: List[MissionPhase] = settings
        self._lives: Dict[Hashable, Life] = {
            node: life_of(node, model, settings, self._starts())
            for node, model in lives.items()
        }
        instant = instant_demands(settings) if self._chained() else None
        if instant is not None:
            raise ValueError(
                f"Phase {instant.name!r} has no duration, so the demands on "
                "its blocks all come at one instant, and the mission has "
                f"{self._chained()}, which turn on when each block fails: "
                "give the phase a short duration to spread its demands over."
            )
        # The decomposition of the first so many phases, once worked out.
        self._plans: Dict[int, tuple] = {}
        # The minimal cut sets, and the plan of their occurrence by
        # component (see ``_cut_set_plan``), once worked out.
        self._cut_sets: Optional[List[frozenset]] = None
        self._cut_plan: Optional[Tuple[tuple, Dict[Hashable, int]]] = None
        # The values from the Markov chain of a mission with blocks on
        # standby or repaired, once worked out.
        self._chain_kept: Optional[_mission_chain.ChainValues] = None

    @staticmethod
    def _read(
        phases: Sequence[Any],
    ) -> Tuple[Dict[Hashable, Any], List[_Phase], float]:
        """The mission's components (each one's model, by name, in order
        of first use), its phases and its duration, from the ``phases``
        given, each checked."""
        from repyability.rbd.non_repairable_rbd import NonRepairableRBD

        components: Dict[Hashable, Any] = {}
        read: List[_Phase] = []
        names: set = set()
        end = 0.0
        for phase in phases:
            if not (isinstance(phase, (tuple, list)) and len(phase) == 3):
                raise ValueError(
                    "Each phase must be a (name, duration, rbd), got "
                    f"{phase!r}."
                )
            name, duration, rbd = phase
            if name in names:
                raise ValueError(f"Two phases are named {name!r}.")
            names.add(name)
            if (
                isinstance(duration, bool)
                or not isinstance(duration, (int, float, np.number))
                or not 0.0 <= float(duration) < np.inf
            ):
                raise ValueError(
                    f"Phase {name!r}: the duration must be a finite number, "
                    f"not negative, got {duration!r}."
                )
            if not isinstance(rbd, NonRepairableRBD):
                raise ValueError(
                    f"Phase {name!r}: the diagram must be a NonRepairableRBD, "
                    f"got {type(rbd).__name__}."
                )
            if rbd.ccf_groups:
                raise ValueError(
                    f"Phase {name!r} has common-cause groups, which a phase "
                    "cannot hold on its own, as a cause that strikes in one "
                    "phase fails its members in the later ones too: give "
                    "the groups to the mission (ccf_groups=...)."
                )
            # A junction (a PerfectReliability node, such as a vote point)
            # is no component: the diagram folds it out of its structure.
            left_out = {rbd.input_node, rbd.output_node} | rbd._junctions()
            used = tuple(n for n in rbd._components() if n not in left_out)
            for node in used:
                model = rbd.reliabilities[node]
                known = components.setdefault(node, model)
                if not NonRepairableRBD._same_model(known, model):
                    raise ValueError(
                        f"Node {node!r} has a different model in phase "
                        f"{name!r} than before: a component keeps one "
                        "lifetime model through the mission."
                    )
            end += float(duration)
            read.append(_Phase(name, float(duration), rbd, end, used))
        return components, read, end

    @classmethod
    def from_diagram(
        cls,
        rbd: Any,
        phases: Sequence[MissionPhase],
        ccf_groups: Any = None,
        repairability: Optional[Mapping[Hashable, Any]] = None,
    ) -> "PhasedMission":
        """A mission drawn as one diagram, run through phases that each
        set how its blocks behave: one block on standby, another unable to
        fail, a third not needed, a block called on a number of times, a
        block on a life model of the phase's own, a regression block at
        the phase's covariates, a vote needing fewer inputs.

        Each phase is a [`MissionPhase`][repyability.MissionPhase]: a
        name, a duration, and for some blocks a state (``"working"``, the
        default; ``"standby"``; ``"guaranteed"``; ``"not_needed"``) or a
        [`BlockSetting`][repyability.BlockSetting] with the block's life
        model or covariates in the phase, for some k-out-of-n nodes
        the number of inputs the phase needs, and for some blocks how many
        times the phase calls on them (its ``demands``), which then wear
        them in place of its time. Every block has one running clock
        through the mission and one budget of hazard: it ages while it
        runs, spends hazard while it runs and can fail, and fails once it
        has spent its budget. Working, it runs; guaranteed, it runs but
        spends nothing; on standby it is idle (neither ageing nor
        spending) until the phase's structure needs it, then runs to the
        phase's end; not needed, the structure takes it as working while
        it runs on. Given a model in a phase, it runs on that model
        through the phase, its age carried in and out. The [phased missions
        guide](../guide/phased-missions.md) has the rules for starting
        blocks on standby, and for repairing blocks while others stand by.

        A mission with no block on standby is exact, as one built from a
        diagram per phase is (each block's segments survived with its
        life's probabilities, 1 in a phase it is guaranteed or not called
        on). One with a block on standby is exact too where every block's
        life has a constant failure rate in every phase (a Markov chain
        over the blocks' states), and simulated otherwise.
        ``analysis_routes()`` says which.

        Parameters
        ----------
        rbd : NonRepairableRBD
            The diagram, the same in every phase but for the settings.
        phases : Sequence[MissionPhase]
            The phases in order, with distinct names.
        ccf_groups : CCFGroup or list of CCFGroup, optional
            Common-cause groups over the diagram's blocks, as the
            constructor takes them. A member is working or not needed in
            every phase, on its node's model; and a phase calls on the
            members of a group that splits their failure rate alike.
        repairability : dict, optional
            The blocks repaired during the phases, as the constructor
            takes them. A repaired block is working, on standby or not
            needed in each phase, on its node's model.

        Returns
        -------
        PhasedMission
            The mission, with a phase per ``MissionPhase``, each with the
            diagram as the phase sees it (a block not needed taken as
            working, the phase's vote counts).

        Raises
        ------
        ValueError
            If ``rbd`` is not a ``NonRepairableRBD`` or has common-cause
            groups of its own, a group is not one the mission takes (see
            the class) or a phase sets a member, ``repairability`` is not
            as the class takes it, or a phase guarantees a repaired block
            or gives it a model or covariates, a phase with demands has no
            duration in a mission with blocks on standby or repaired,
            there is no phase, a phase is not a ``MissionPhase``,
            two have one name, a phase names a block the diagram does not
            have (or a repeated node, the input or output node, or a
            junction), a vote count for a node not in the diagram or that
            the diagram refuses, a phase's model the block's node could
            not have been given (or for a block whose model is a
            probability of failing), demands on a block whose model is a
            diagram of probabilities, or covariates for a block whose model
            is not a ``RegressionNode`` with fixed covariates, or of the
            wrong length.
        TypeError
            If a phase's model is not a model the node could have been
            given (as the diagram's own check says).

        Examples
        --------
        Two exponential units in series, the second unable to fail in the
        first phase: ``R = exp(-0.01 * 30) * exp(-0.02 * 20)``.

        >>> import math
        >>> import surpyval as surv
        >>> from repyability import MissionPhase, NonRepairableRBD
        >>> from repyability import PhasedMission
        >>> series = NonRepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")],
        ...     {
        ...         "a": surv.Exponential.from_params([0.01]),
        ...         "b": surv.Exponential.from_params([0.02]),
        ...     },
        ... )
        >>> mission = PhasedMission.from_diagram(
        ...     series,
        ...     [
        ...         MissionPhase("first", 10.0, blocks={"b": "guaranteed"}),
        ...         MissionPhase("second", 20.0),
        ...     ],
        ... )
        >>> math.isclose(mission.reliability(), math.exp(-0.3 - 0.4))
        True
        """
        from repyability.rbd.non_repairable_rbd import NonRepairableRBD

        if not isinstance(rbd, NonRepairableRBD):
            raise ValueError(
                "The diagram must be a NonRepairableRBD, got "
                f"{type(rbd).__name__}."
            )
        if rbd.ccf_groups:
            raise ValueError(
                "The diagram has common-cause groups: give them to the "
                "mission (ccf_groups=...), as a cause that strikes in one "
                "phase fails its members in the later ones too."
            )
        phases = list(phases)
        if not phases:
            raise ValueError("A mission needs at least one phase.")
        drawn = set(rbd.G.nodes)
        ends = {rbd.input_node, rbd.output_node}
        blocks = set(rbd._components()) - ends - rbd._junctions()
        for phase in phases:
            if not isinstance(phase, MissionPhase):
                raise ValueError(
                    f"Each phase must be a MissionPhase, got {phase!r}."
                )
            for node in [*phase.blocks, *phase.demands]:
                if node in blocks:
                    continue
                named = (
                    "sets block"
                    if node in phase.blocks
                    else "gives the demands on block"
                )
                if node in rbd.repeated:
                    why = (
                        f"is a repeat of {rbd.repeated[node]!r}: set the "
                        "component it repeats"
                    )
                elif node in ends or node in drawn:
                    why = "is the input or output node, or a junction"
                else:
                    why = "is not a node of the diagram"
                raise ValueError(
                    f"Phase {phase.name!r} {named} {node!r}, which {why}."
                )
            for node in phase.k:
                if node not in drawn:
                    raise ValueError(
                        f"Phase {phase.name!r} sets the vote count of "
                        f"{node!r}, which is not a node of the diagram."
                    )
        groups = as_groups(ccf_groups)
        for group in [*groups, *rbd.shock_groups]:
            for phase in phases:
                for node in getattr(group, "members", ()):
                    setting = phase.blocks.get(node)
                    if setting is not None and setting not in _PLAIN:
                        raise ValueError(
                            f"Phase {phase.name!r} sets block {node!r}, a "
                            "member of a common-cause group, whose life is "
                            "split between its causes: a member is working "
                            "or not needed in a phase, on its node's model."
                        )
        mission = cls.__new__(cls)
        mission._build(
            [
                (phase.name, phase.duration, cls._as_seen(rbd, phase))
                for phase in phases
            ],
            groups,
            repairability,
            phases,
        )
        mission._depend(rbd.dependencies)
        mission._init_args = {
            "rbd": rbd,
            "phases": phases,
            "ccf_groups": groups,
            "repairability": repairability,
        }
        return mission

    @staticmethod
    def _as_seen(rbd: Any, phase: MissionPhase) -> Any:
        """The diagram as ``phase`` sees it: each block it does not need a
        junction (always working, whatever a shock has done to it and
        whether or not it has what it needs), and its vote counts; the
        diagram itself if it changes neither."""
        from repyability.rbd.helper_classes import PerfectReliability
        from repyability.rbd.non_repairable_rbd import NonRepairableRBD

        dropped = [
            node
            for node, setting in phase.blocks.items()
            if not behaviour(setting).in_structure
        ]
        if not dropped and not phase.k:
            return rbd
        given = written_out(rbd._as_given(), unneeded=dropped)
        in_edges = {node for edge in given["edges"] for node in edge}
        reliabilities = {
            node: PerfectReliability if node in dropped else model
            for node, model in given["reliabilities"].items()
            if node in in_edges
        }
        try:
            return NonRepairableRBD(
                given["edges"],
                reliabilities,
                k={**(given["k"] or {}), **phase.k},
                input_node=given["input_node"],
                output_node=given["output_node"],
                on_infeasible_rbd=given["on_infeasible_rbd"],
            )
        except ValueError as error:
            raise ValueError(f"Phase {phase.name!r}: {error}") from error

    # ------------------------------------------------------------------
    # Exact
    # ------------------------------------------------------------------

    def _guaranteed(self, node: Hashable) -> List[bool]:
        """Whether block ``node`` is sure to survive each phase: it is
        guaranteed (spends no hazard) in it, or not used by it (called on
        0 times)."""
        clock = self._lives[node].clock
        return [
            not (behaviour(phase.setting(node)).spends and clock.used(j))
            for j, phase in enumerate(self._settings)
        ]

    def _standby(self) -> List[Hashable]:
        """The components on standby in some phase."""
        return [
            node
            for node in self.components
            if any(behaviour(p.setting(node)).standby for p in self._settings)
        ]

    def _chained(self) -> str:
        """What makes the mission's exact values a Markov chain's
        (``_mission_chain``) rather than the decision diagram's, as a
        refusal names it: its blocks on standby, and those repaired during
        its phases; empty if neither."""
        return " and ".join(
            f"blocks {what} ({', '.join(repr(node) for node in found)})"
            for found, what in (
                (self._standby(), "on standby"),
                (list(self.repairability), "repaired during its phases"),
            )
            if found
        )

    def _require_exact(self, what: Optional[str] = None) -> None:
        """Refuse an exact analysis of a mission with blocks on standby or
        repaired that its Markov chain cannot work out (``_mission_chain``:
        a life with no constant rate, too many states), whose take-overs
        and repairs are then simulated; and, whatever the lives, an
        analysis of such a mission that the chain does not give (``what``:
        the importance measures and cut sets, which then name the one to
        use instead)."""
        chained = self._chained()
        if not chained:
            return
        if what is None:
            self._chain_values()
            return
        raise NotImplementedError(
            f"A mission with {chained} has its {what} "
            "not worked out: failure_drivers gives each block's part in "
            "the mission's failures (exact where the mission is, else "
            "simulated)."
        )

    def _require_failures(self) -> None:
        """Refuse the Barlow-Proschan importance where the blocks' failures
        do not come one after another: with blocks on standby or repaired
        (see ``_require_exact``), or with demands that all come at one
        instant."""
        self._require_exact("Barlow-Proschan importance")
        instant = instant_demands(self._settings)
        if instant is not None:
            raise NotImplementedError(
                "The Barlow-Proschan importance shares out the mission's "
                "failures as time passes, and phase "
                f"{instant.name!r} has no duration, so the demands on its "
                "blocks all come at one instant: give the phase a short "
                "duration, or use failure_drivers for each block's part in "
                "the mission's failures."
            )

    def _require_measures(self, what: str) -> None:
        """Refuse the measures ``what`` of a mission with blocks on
        standby or repaired whose Markov chain cannot be worked out (they
        are taken from the chain, a block held working or failed in it),
        naming ``failure_drivers``, which simulates each block's part."""
        chained = self._chained()
        if not chained:
            return
        try:
            self._chain_values()
        except _mission_chain.ChainRefused as error:
            raise NotImplementedError(
                f"The {what} of a mission with {chained} "
                "are worked out from its Markov chain, as its reliability "
                f"is: {error.reason}. failure_drivers gives each block's "
                "part in the mission's failures, simulated."
            ) from error

    def _chain_values(
        self,
        held: Optional[Dict[Hashable, bool]] = None,
    ) -> "_mission_chain.ChainValues":
        """The values of a mission with blocks on standby or repaired from
        its Markov chain (see ``_mission_chain.run``: each ``held`` working,
        True, or failed from the start, False), the plain ones kept, with
        each phase's chain for the values over the mission's time."""
        if held is not None:
            return _mission_chain.run(self, held)
        if self._chain_kept is None:
            self._chain_kept = _mission_chain.run(self)
        return self._chain_kept

    def _raw_ends(self) -> Dict[Hashable, Tuple[np.ndarray, np.ndarray]]:
        """Each component's life's probabilities of working and of having
        failed at the phases' ends, from its model on its running clock
        (see ``Life.outcomes``)."""
        phases = np.arange(len(self.phases))
        ends = np.array([phase.end for phase in self.phases])
        return {
            node: self._lives[node].outcomes(phases, ends)
            for node in self.components
        }

    @staticmethod
    def _chain(
        sf: _AtEnds, ff: _AtEnds, guaranteed: Sequence[bool]
    ) -> Tuple[List[Any], List[Any]]:
        """A component's segments' survival probabilities and their
        complements, from its life's at the phases' ends (the last may be
        an array, of times within its phase, ``_system_values``): the ``k``-th
        survived with ``R(T_k) / R(T_{k-1})``, the first from the mission's
        start (so a unit dead on arrival fails in it), and surely in a
        phase in which it is guaranteed (where it ages but cannot fail) or
        not called on."""
        p: List[Any] = []
        q: List[Any] = []
        before_sf, before_ff = 1.0, 0.0
        for k in range(len(sf)):
            if guaranteed[k]:
                p.append(1.0)
                q.append(0.0)
            elif before_sf > 0.0:
                p.append(np.minimum(sf[k] / before_sf, 1.0))
                # (By whichever is the smaller: one guaranteed for long is
                # of an age that next to none of its life's units reach.)
                lost = gained((before_sf, before_ff), (sf[k], ff[k]))
                lost = np.maximum(lost, 0.0)
                q.append(np.minimum(lost / before_sf, 1.0))
            else:
                p.append(0.0)
                q.append(1.0)
            before_sf, before_ff = sf[k], ff[k]
        return p, q

    def _at_ends(self) -> Dict[Hashable, Tuple[np.ndarray, np.ndarray]]:
        """Each component's probabilities of working and of having failed
        at the phases' ends: its life's, or where it is guaranteed in some
        phase, through its segments (``F_j = F_{j-1} + R_{j-1} q_j``, so a
        small one keeps its precision)."""
        out = self._raw_ends()
        for node, (sf, ff) in out.items():
            guaranteed = self._guaranteed(node)
            if any(guaranteed):
                p, q = self._chain(sf, ff, guaranteed)
                works, failed = np.empty(len(p)), np.empty(len(p))
                before = 1.0
                for k in range(len(p)):
                    failed[k] = (failed[k - 1] if k else 0.0) + before * q[k]
                    works[k] = before = before * p[k]
                out[node] = (works, failed)
        return out

    def _segments(
        self, held: Optional[Dict[Hashable, float]] = None
    ) -> Tuple[Dict[int, float], Dict[int, float]]:
        """Each component's segments' survival probabilities, and their
        complements, by element number (``component * phases + k``; see
        ``_chain``). A component in ``held`` has every segment survived
        with that probability (1: working throughout; an importance's hold
        of a failed component is ``_held_segments``')."""
        return self._segments_of(self._raw_ends(), held)

    def _segments_of(
        self,
        ends: Mapping[Hashable, Tuple[np.ndarray, np.ndarray]],
        held: Optional[Dict[Hashable, float]] = None,
    ) -> Tuple[Dict[int, float], Dict[int, float]]:
        """``_segments`` from the components' ``_raw_ends``."""
        count = len(self.phases)
        p: Dict[int, float] = {}
        q: Dict[int, float] = {}
        held = held or {}
        for index, (node, (sf, ff)) in enumerate(ends.items()):
            chain = (
                ([held[node]] * len(sf), [1.0 - held[node]] * len(sf))
                if node in held
                else self._chain(sf, ff, self._guaranteed(node))
            )
            for k, (works, fails) in enumerate(zip(*chain)):
                p[index * count + k] = works
                q[index * count + k] = fails
        return p, q

    def _families(self) -> List[List[frozenset]]:
        """Each phase's minimal path sets over the segments: a path of
        phase ``j`` needs each of its components' first ``j`` segments."""
        index = {node: i for i, node in enumerate(self.components)}
        count = len(self.phases)
        families = []
        for j, phase in enumerate(self.phases):
            try:
                paths = phase.rbd.get_min_path_sets(include_in_out_nodes=False)
            except ValueError:
                paths = set()  # no set of working nodes makes it work
            families.append(
                [
                    frozenset(
                        index[node] * count + k
                        for node in path
                        for k in range(j + 1)
                    )
                    for path in paths
                ]
            )
        return families

    def _order(self) -> List[Hashable]:
        """The components in the order the decision diagram decides them:
        as the phases' structures meet them, the first phase's first (its
        core's terms in the order its own decision diagram decides them,
        each term's components depth first), then any no phase needs."""
        order: Dict[Hashable, None] = {}
        for phase in self.phases:
            try:
                decomposition = phase.rbd._set_structure()
            except ValueError:
                continue  # the phase cannot work: it uses no component
            terms = decomposition.terms
            if decomposition.root is not None:
                tops = [decomposition.root]
            elif decomposition.always_works:
                tops = []
            else:
                tops = bdd.pivots(decomposition.core_plan())
            stack = list(reversed(tops))
            while stack:
                term = terms[stack.pop()]
                if term[0] == modular.NODE:
                    order.setdefault(term[1], None)
                else:
                    stack.extend(reversed(term[1]))
        for component in self.components:
            order.setdefault(component, None)
        return list(order)

    def _diagram_plans(self) -> List[tuple]:
        """For each number of phases, the plan of the probability that the
        mission gets through that many (see ``_mission_plan``), from the
        decision diagram of the phases over the segments.

        Raises
        ------
        NotImplementedError
            If the diagram needs more than ``MAX_NODES`` nodes.
        """
        count = len(self.phases)
        order = self._order()
        rank = {component: i for i, component in enumerate(order)}
        element = {component: i for i, component in enumerate(self.components)}
        manager = OrderedBDD(
            MAX_NODES,
            "The mission is too large to solve exactly (more than "
            f"{MAX_NODES:,} nodes of its decision diagram). Simulate it: "
            "method='simulate'.",
        )
        mission, roots = TRUE, []
        for j, phase in enumerate(self.phases):
            mission = manager.ite(
                mission,
                _phase_diagram(manager, phase.rbd, j, rank, count),
                FALSE,
            )
            roots.append(mission)

        def pivot(variable: int) -> int:
            # A segment's element number, as ``_segments`` numbers it.
            component = order[variable // count]
            return element[component] * count + variable % count

        plans = []
        for root in roots:
            steps, (slot,) = manager.plan([root], pivot)
            plans.append((steps, slot))
        return plans

    def _plan(self, phases: int) -> tuple:
        """The plan of the probability that the mission gets through its
        first ``phases`` phases (see ``_mission_plan``), worked out once.

        Raises
        ------
        NotImplementedError
            If the diagram needs more than ``MAX_NODES`` nodes (with
            ``METHOD = "paths"``, the decomposition more than
            ``MAX_STATES`` states).
        """
        plan = self._plans.get(phases)
        if plan is None:
            if METHOD not in ("bdd", "paths"):
                raise ValueError(
                    f"phased_mission.METHOD must be 'bdd' or 'paths', got "
                    f"{METHOD!r}."
                )
            if METHOD == "paths":
                plan = _mission_plan(self._families()[:phases])
                self._plans[phases] = plan
            else:
                for j, made in enumerate(self._diagram_plans()):
                    self._plans[j + 1] = made
                plan = self._plans[phases]
        return plan

    def _exact(self, phases: int) -> Tuple[float, float]:
        """The probability that the mission gets through its first
        ``phases`` phases, and that it fails in them, each to its own
        relative precision."""
        self._require_exact()
        if self._chained():
            chain = self._chain_values()
            return chain.through[phases - 1], float(
                sum(chain.failing[:phases])
            )
        return _outcomes(self._plan(phases), *self._segments())

    # ------------------------------------------------------------------
    # Importance and cut sets (#316)
    # ------------------------------------------------------------------

    def _held_segments(
        self, node: Hashable, works: bool
    ) -> Tuple[List[float], List[float]]:
        """Component ``node``'s segments held working throughout (every
        one survived) or failed from the start: from the first phase it
        can fail in (one in which it is guaranteed or not called on is
        not), surviving those before."""
        count = len(self.phases)
        if works:
            return [1.0] * count, [0.0] * count
        p, q = [], []
        failed = False
        for guaranteed in self._guaranteed(node):
            failed = failed or not guaranteed
            p.append(0.0 if failed else 1.0)
            q.append(1.0 if failed else 0.0)
        return p, q

    def _held_outcomes(
        self,
        holds: Sequence[Dict[Hashable, bool]],
        segments: Optional[Tuple[Dict[int, float], Dict[int, float]]] = None,
    ) -> List[Tuple[float, float]]:
        """For each of ``holds``, components held working throughout (True:
        every segment survived) or failed from the start (False: from the
        first phase it can fail in, see ``_held_segments``), the
        mission's reliability and unreliability, each to its own
        precision: the plan replayed with their segments so held (the
        others' ``segments``, by default their lives'), or, with blocks
        on standby, the Markov chain run with them so held."""
        if self._chained():
            out = []
            for held in holds:
                chain = self._chain_values(held=held)
                out.append((chain.through[-1], float(sum(chain.failing))))
            return out
        count = len(self.phases)
        plan = self._plan(count)
        p, q = self._segments() if segments is None else segments
        index = {node: i for i, node in enumerate(self.components)}
        out = []
        for held in holds:
            given, failing = dict(p), dict(q)
            for node, works in held.items():
                kept, lost = self._held_segments(node, works)
                first = index[node] * count
                for k in range(count):
                    given[first + k], failing[first + k] = kept[k], lost[k]
            out.append(_outcomes(plan, given, failing))
        return out

    def _held(self) -> Dict[Hashable, Tuple[float, float, float, float]]:
        """For each component, the mission's reliability and unreliability
        with it working throughout (every segment survived), then with it
        failed from the start (see ``_held_segments``); see
        ``_held_outcomes``."""
        components = list(self.components)
        values = self._held_outcomes(
            [{node: works} for node in components for works in (True, False)]
        )
        return {
            node: (*values[2 * k], *values[2 * k + 1])
            for k, node in enumerate(components)
        }

    def _measures(self) -> Dict[Hashable, Tuple[float, float, float]]:
        """Each component's Birnbaum importance, ``R(works) - R(failed)``,
        improvement potential, ``R(works) - R``, and the fall in the
        reliability with it failed from the start, ``R - R(failed)``, each
        taken from the probabilities of succeeding or of failing,
        whichever are the smaller (a difference of values near 1 would
        cancel), as a diagram's are (see
        ``modular.Decomposition.value_and_gradient``): ``R(works) -
        R(failed)`` is ``F(failed) - F(works)``."""
        base = self._exact(len(self.phases))
        return {
            component: _measures.held_difference(
                base, (r_works, f_works), (r_failed, f_failed)
            )
            for component, (
                r_works,
                f_works,
                r_failed,
                f_failed,
            ) in self._held().items()
        }

    def _cut_set_plan(self) -> Tuple[tuple, Dict[Hashable, int]]:
        """One plan (in ``shannon.py``'s format) of, for each component,
        the event that some minimal cut set naming it (in any phase) has
        occurred, with the root slot of each component's: a decision
        diagram over the segments, an event "failed by the end of phase
        ``j``" being the component's first ``j + 1`` segments not all
        survived. Worked out once.

        Raises
        ------
        NotImplementedError
            If the diagram needs more than ``MAX_NODES`` nodes.
        """
        if self._cut_plan is None:
            count = len(self.phases)
            index = {node: i for i, node in enumerate(self.components)}
            phase = {ph.name: j for j, ph in enumerate(self.phases)}
            manager = OrderedBDD(
                MAX_NODES,
                "The mission's cut sets are too many to combine exactly "
                f"(more than {MAX_NODES:,} nodes of their decision "
                "diagram). Sum them instead: method='rare_event'.",
            )
            occurred: Dict[Hashable, List[int]] = {
                node: [] for node in self.components
            }
            for cut in self.minimal_cut_sets():
                events = []
                for node, name in cut:
                    chain = TRUE
                    for k in range(phase[name], -1, -1):
                        chain = manager.node(
                            index[node] * count + k, FALSE, chain
                        )
                    events.append(manager.ite(chain, FALSE, TRUE))
                diagram = manager.conjunction(events)
                for node, _ in cut:
                    occurred[node].append(diagram)
            roots = {
                node: manager.disjunction(diagrams)
                for node, diagrams in occurred.items()
            }
            steps, slots = manager.plan(list(roots.values()), lambda v: v)
            # The plan's own root is no one component's: each's slot is
            # read from the replayed values.
            self._cut_plan = ((steps, _FAIL), dict(zip(roots, slots)))
        return self._cut_plan

    def _fv_numerators(self, method: str) -> Dict[Hashable, float]:
        """For each component, the probability that some minimal cut set
        naming it has occurred (``method="exact"``), or the sum of the cut
        sets' probabilities (``"rare_event"``), each cut set's the product
        of its events', ``F_c(T_j)`` for "``c`` failed by the end of phase
        ``j``"."""
        one_of("method", method, ("exact", "rare_event"))
        if method == "exact":
            plan, slots = self._cut_set_plan()
            pivots, actives, inactives, names = _plan_rows(plan)
            p, q = self._segments()
            values = room(len(pivots), 0.0, 1.0)
            replay(
                pivots,
                actives,
                inactives,
                _FAIL,
                [p[name] for name in names],
                [q[name] for name in names],
                values,
            )
            return {node: float(values[slot]) for node, slot in slots.items()}
        failed = self._at_ends()
        phase = {ph.name: j for j, ph in enumerate(self.phases)}
        out: Dict[Hashable, float] = dict.fromkeys(self.components, 0.0)
        for cut in self.minimal_cut_sets():
            chance = float(
                np.prod([failed[node][1][phase[name]] for node, name in cut])
            )
            for node, _ in cut:
                out[node] += chance
        return out

    # ------------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------------

    def _failure_phases(self, size: int, antithetic: bool) -> np.ndarray:
        """The phase in which each of ``size`` simulated missions fails
        (its number, ``len(phases)`` for none), each component's life drawn
        once per mission from numpy's global RNG as it stands."""
        return self._runs(size, antithetic).phase

    def _runs(
        self, size: int, antithetic: bool = False
    ) -> "_mission_runs.Runs":
        """``size`` simulated missions (see ``_mission_runs``)."""
        lives = _mission_runs.draw(self, size, antithetic)
        switches = _mission_runs.draw_switches(self, size, antithetic)
        places = _mission_runs.draw_places(self, size, antithetic)
        source = _mission_repairs.Source(self, size, antithetic)
        return _mission_runs.play(
            self,
            lives,
            size,
            switches=switches,
            source=source,
            places=places,
        )

    def _simulated(
        self,
        mc_samples: int,
        seed,
        antithetic: bool = False,
        tolerance=None,
        confidence: float = 0.95,
        max_samples=None,
        least: int = 1,
    ) -> np.ndarray:
        """The failure phases of ``mc_samples`` simulated missions (at
        least ``least``), then more while a run to ``tolerance`` needs
        them."""
        return self._simulated_runs(
            mc_samples,
            seed,
            antithetic,
            tolerance,
            confidence,
            max_samples,
            least,
        ).phase

    def _simulated_runs(
        self,
        mc_samples: int,
        seed,
        antithetic: bool = False,
        tolerance=None,
        confidence: float = 0.95,
        max_samples=None,
        least: int = 1,
    ) -> "_mission_runs.Runs":
        """``mc_samples`` simulated missions (at least ``least``), then
        more while a run to ``tolerance`` needs them."""
        montecarlo.check_count(mc_samples, antithetic, "mc_samples", least)
        montecarlo.check_confidence(confidence)
        limit = montecarlo.sample_limit(
            mc_samples,
            tolerance,
            max_samples,
            antithetic,
            ("mc_samples", "max_samples"),
        )
        parts: List[_mission_runs.Runs] = []
        with numpy_seed(seed):
            batch = mc_samples
            while batch:
                parts.append(self._runs(batch, antithetic))
                batch = 0
                if limit is not None:
                    succeeded = _mission_runs.joined(parts).phase == len(
                        self.phases
                    )
                    batch = montecarlo.more_samples(
                        succeeded.astype(float),
                        mc_samples,
                        tolerance,
                        confidence,
                        limit,
                        antithetic,
                        "mission reliability",
                        "max_samples",
                    )
        return _mission_runs.joined(parts)

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def reliability(
        self,
        method: str = "exact",
        *,
        mc_samples: Optional[int] = None,
        seed=None,
    ) -> float:
        """The probability that the mission succeeds: that every phase's
        diagram works to the phase's end.

        Parameters
        ----------
        method : str, optional
            ``"exact"`` (the default): the Esary-Ziehms decomposition (see
            the class docstring). ``"simulate"``: the fraction of
            ``mc_samples`` simulated missions that succeed.
        mc_samples : int, optional
            The number of simulated missions, by default 10_000
            (``method="simulate"`` only).
        seed : int, optional
            Seeds the simulation, by default None.

        Returns
        -------
        float
            The mission's reliability.

        Raises
        ------
        ValueError
            If ``method`` is unknown, or ``mc_samples`` or ``seed`` is
            given with ``method="exact"``, or ``mc_samples`` is not a
            positive integer.
        NotImplementedError
            If the mission's decision diagram needs more than
            ``MAX_NODES`` nodes (with ``METHOD = "paths"``, the
            decomposition more than ``MAX_STATES`` sub-problems): simulate
            instead.

        Examples
        --------
        Two phases with the same diagram are one phase as long as both:

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> unit = surv.Weibull.from_params([100, 2])
        >>> pair = NonRepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        ...     {"a": unit, "b": unit},
        ... )
        >>> mission = PhasedMission(
        ...     [("first", 30.0, pair), ("second", 20.0, pair)]
        ... )
        >>> round(mission.reliability(), 10) == round(float(pair.sf(50.0)), 10)
        True
        """
        return self._outcome(method, mc_samples, seed, "reliability")[0]

    def unreliability(
        self,
        method: str = "exact",
        *,
        mc_samples: Optional[int] = None,
        seed=None,
    ) -> float:
        """The probability that the mission fails, ``1 - reliability()``,
        computed to its own relative precision when it is small (see
        ``reliability`` for the parameters).

        Parameters
        ----------
        method : str, optional
            ``"exact"`` (the default) or ``"simulate"``.
        mc_samples : int, optional
            The number of simulated missions, by default 10_000.
        seed : int, optional
            Seeds the simulation, by default None.

        Returns
        -------
        float
            The mission's unreliability.
        """
        return self._outcome(method, mc_samples, seed, "unreliability")[1]

    #: The mission's reliability, by the name the diagrams give it (#179).
    sf = reliability
    #: The mission's unreliability, by the name the diagrams give it.
    ff = unreliability

    def phase_failure_probabilities(
        self,
        method: str = "exact",
        *,
        mc_samples: Optional[int] = None,
        seed=None,
    ) -> Dict[Hashable, float]:
        """The probability that the mission fails in each phase: that the
        earlier phases get through and this one does not. They add up to
        the mission's unreliability.

        Parameters
        ----------
        method : str, optional
            ``"exact"`` (the default) or ``"simulate"``: the fraction of
            ``mc_samples`` simulated missions that fail in each phase.
        mc_samples : int, optional
            The number of simulated missions, by default 10_000.
        seed : int, optional
            Seeds the simulation, by default None.

        Returns
        -------
        dict[Hashable, float]
            Per phase, by name, the probability of failing in it.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> unit = surv.Exponential.from_params([0.01])
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
        >>> mission = PhasedMission([("out", 10.0, one), ("back", 10.0, one)])
        >>> failing = mission.phase_failure_probabilities()
        >>> {name: round(chance, 5) for name, chance in failing.items()}
        {'out': 0.09516, 'back': 0.08611}
        """
        method = self._method(
            method, mc_samples, seed, "phase_failure_probabilities"
        )
        names = [phase.name for phase in self.phases]
        if method == "simulate":
            failed = self._simulated(
                10_000 if mc_samples is None else mc_samples, seed
            )
            counts = np.bincount(failed, minlength=len(names) + 1)
            return {
                name: float(counts[j] / len(failed))
                for j, name in enumerate(names)
            }
        out: Dict[Hashable, float] = {}
        before = 0.0
        for j, name in enumerate(names):
            _, failure = self._exact(j + 1)
            out[name] = max(failure - before, 0.0)
            before = failure
        return out

    def reliability_interval(
        self,
        mc_samples: int = 10_000,
        seed=None,
        *,
        confidence: float = 0.95,
        tolerance: Optional[float] = None,
        max_samples: Optional[int] = None,
        antithetic: bool = False,
    ) -> ConfidenceInterval:
        """The mission's reliability by simulation, with a confidence
        interval: each component's life drawn once per mission.

        Parameters
        ----------
        mc_samples : int, optional
            The number of simulated missions, by default 10_000; with a
            ``tolerance``, the size of each batch.
        seed : int, optional
            Seeds the simulation, by default None.
        confidence : float, optional
            The interval's confidence level, by default 0.95.
        tolerance : float, optional
            Simulate until the interval is at most ``tolerance`` either side
            of the estimate, in batches of ``mc_samples``, or until
            ``max_samples`` missions (then with a RuntimeWarning). By
            default None: ``mc_samples`` missions.
        max_samples : int, optional
            The most missions a run to ``tolerance`` simulates, by default
            ``100 * mc_samples``.
        antithetic : bool, optional
            Draw the missions in antithetic pairs, the second of each from
            ``1 - u`` for the first's uniforms ``u``, by default False
            (``mc_samples`` must then be even).

        Returns
        -------
        ConfidenceInterval
            The estimate, its standard error and a normal interval, clipped
            to ``[0, 1]``.

        Raises
        ------
        ValueError
            If ``mc_samples`` is not a whole number of at least 2 (an
            interval needs two missions; even, with ``antithetic``), or
            ``confidence``, ``tolerance`` or ``max_samples`` is invalid.
        NotImplementedError
            If ``antithetic`` is asked for and a component's lives cannot
            be drawn from uniforms.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> unit = surv.Exponential.from_params([0.01])
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
        >>> mission = PhasedMission([("out", 10.0, one), ("back", 10.0, one)])
        >>> interval = mission.reliability_interval(20_000, seed=1)
        >>> bool(interval.lower < mission.reliability() < interval.upper)
        True
        """
        failed = self._simulated(
            mc_samples,
            seed,
            antithetic,
            tolerance,
            confidence,
            max_samples,
            least=2,
        )
        succeeded = (failed == len(self.phases)).astype(float)
        estimate = float(succeeded.mean())
        error = montecarlo.standard_error(succeeded, antithetic)
        half = montecarlo.z_value(confidence) * error
        return ConfidenceInterval(
            estimate=estimate,
            lower=max(estimate - half, 0.0),
            upper=min(estimate + half, 1.0),
            confidence=confidence,
            standard_error=error,
            n_samples=len(succeeded),
            method="simulated",
        )

    def importances(self, *, simulate: bool = False) -> ImportanceTable:
        """Every importance measure in one table.

        Calls each importance method of this model in turn (Birnbaum,
        improvement potential, risk achievement and reduction worth,
        criticality, Fussell-Vesely, differential, joint, Barlow-Proschan
        and structural, those the model has) with the arguments given, and
        gathers what they return. Each entry of ``measures`` is exactly
        the method's own result; nothing is computed a second way. A
        measure this model cannot work out is named under ``refused`` with
        the reason its method gives (as
        [`analysis_routes`][repyability.PhasedMission.analysis_routes]
        has it), and a measure only a simulation gives is listed there as
        simulated unless ``simulate=True``.

        Parameters
        ----------
        simulate : bool, optional
            Whether to run the measures that are simulated. By default
            False: they are listed under ``refused`` with ``"simulated:
            pass simulate=True"``.

        Returns
        -------
        ImportanceTable
            [`ImportanceTable`][repyability.ImportanceTable]: ``measures``
            (``{method name: {component: value}}``), ``refused``
            (``{method name: reason}``) and ``rows()``, one plain dict
            per component for a table. The joint importance, which is per
            pair, is in ``measures`` and not in ``rows()``.

        Raises
        ------
        NotImplementedError
            If no measure can be worked out here; the message gives each
            one's reason.
        ValueError
            If ``simulate`` is not a bool.
        """
        from repyability.rbd import _importances

        calls = {
            name: getattr(self, name)
            for name in _importances.MEASURES
            if hasattr(self, name)
        }
        return _importances.table(self, calls, simulate)

    def birnbaum_importance(self) -> Dict[Hashable, float]:
        """Birnbaum importance of each component over the mission.

        ``B_i = R(i works) - R(i failed)``: the mission's reliability with
        component ``i`` working throughout (every phase's segment of its
        life survived) less its reliability with ``i`` failed from the
        start (failed in the first phase it can fail in, so in every one
        after; a phase in which it is guaranteed, or not called on, it
        survives), the probability that ``i`` is critical to the mission.
        Each is the mission's decision diagram replayed with the
        component's segments so held, and the difference is taken from the
        probabilities of succeeding or of failing, whichever are the
        smaller, so a small importance in a reliable mission keeps its
        precision. With blocks on standby, each is the mission's Markov
        chain run with the block so held (working: it never fails, nor
        does its switch, though it idles until called on; failed: from the
        first phase it can fail in), where the chain is worked out (every
        life at a constant rate), as for ``reliability``; the other
        measures follow. Exact, at the mission's end; it assumes
        independent components.

        Returns
        -------
        dict[Hashable, float]
            ``{component: importance}`` over the mission's components.

        Raises
        ------
        NotImplementedError
            If the mission's decision diagram needs more than ``MAX_NODES``
            nodes, or a block is on standby and the mission's Markov chain
            cannot be worked out (naming ``failure_drivers``).

        Examples
        --------
        Two engines, both needed to take off and either to cruise: an
        engine failed from the start fails the take-off, and one working
        throughout carries the mission unless the other fails in the
        take-off, so each is critical with the probability that the other
        lasts the take-off, ``exp(-0.01 * 0.1)``.

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> engine = surv.Exponential.from_params([0.01])
        >>> both = NonRepairableRBD(
        ...     [("s", "e1"), ("e1", "e2"), ("e2", "t")],
        ...     {"e1": engine, "e2": engine},
        ... )
        >>> either = NonRepairableRBD(
        ...     [("s", "e1"), ("s", "e2"), ("e1", "t"), ("e2", "t")],
        ...     {"e1": engine, "e2": engine},
        ... )
        >>> mission = PhasedMission(
        ...     [("take-off", 0.1, both), ("cruise", 5.0, either)]
        ... )
        >>> {k: round(v, 6) for k, v in mission.birnbaum_importance().items()}
        {'e1': 0.999, 'e2': 0.999}
        """
        self._require_measures("importance measures")
        return {
            component: birnbaum
            for component, (birnbaum, _, _) in self._measures().items()
        }

    def improvement_potential(self) -> Dict[Hashable, float]:
        """Improvement potential of each component over the mission.

        ``IP_i = R(i works) - R``: how much the mission's reliability would
        rise if component ``i`` worked throughout (every phase's segment
        of its life survived). Each is the mission's decision diagram
        replayed with the component's segments so held (see
        [`birnbaum_importance`][repyability.PhasedMission.birnbaum_importance]),
        the difference taken from the probabilities of succeeding or of
        failing, whichever are the smaller. Exact, at the mission's end; it
        assumes independent components.

        Returns
        -------
        dict[Hashable, float]
            ``{component: improvement potential}`` over the mission's
            components.

        Raises
        ------
        NotImplementedError
            If the mission's decision diagram needs more than ``MAX_NODES``
            nodes, or a block is on standby and the mission's Markov chain
            cannot be worked out (naming ``failure_drivers``).

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> engine = surv.Exponential.from_params([0.01])
        >>> both = NonRepairableRBD(
        ...     [("s", "e1"), ("e1", "e2"), ("e2", "t")],
        ...     {"e1": engine, "e2": engine},
        ... )
        >>> either = NonRepairableRBD(
        ...     [("s", "e1"), ("s", "e2"), ("e1", "t"), ("e2", "t")],
        ...     {"e1": engine, "e2": engine},
        ... )
        >>> mission = PhasedMission(
        ...     [("take-off", 0.1, both), ("cruise", 5.0, either)]
        ... )
        >>> potential = mission.improvement_potential()
        >>> {k: round(v, 6) for k, v in potential.items()}
        {'e1': 0.003372, 'e2': 0.003372}
        """
        self._require_measures("importance measures")
        return {
            component: potential
            for component, (_, potential, _) in self._measures().items()
        }

    def risk_achievement_worth(self) -> Dict[Hashable, float]:
        """Risk achievement worth (RAW) of each component over the mission.

        ``RAW_i = F(i failed) / F``, per Modarres & Kaminskiy: the factor by
        which the mission's unreliability would grow if component ``i``
        were failed from the start (failed in the first phase it can fail
        in, so in every one after). It is at least 1. Each unreliability
        is the mission's decision diagram replayed with the component's
        segments so held (see
        [`birnbaum_importance`][repyability.PhasedMission.birnbaum_importance]),
        in its own right (not as one less a reliability), so a small one
        keeps its precision; where the mission cannot fail the division
        gives ``inf`` or ``nan``. Exact, at the mission's end; it assumes
        independent components.

        Returns
        -------
        dict[Hashable, float]
            ``{component: RAW}`` over the mission's components.

        Raises
        ------
        NotImplementedError
            If the mission's decision diagram needs more than ``MAX_NODES``
            nodes, or a block is on standby and the mission's Markov chain
            cannot be worked out (naming ``failure_drivers``).

        Examples
        --------
        Either engine failed from the start fails the take-off, so the
        mission: its unreliability becomes 1.

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> engine = surv.Exponential.from_params([0.01])
        >>> both = NonRepairableRBD(
        ...     [("s", "e1"), ("e1", "e2"), ("e2", "t")],
        ...     {"e1": engine, "e2": engine},
        ... )
        >>> either = NonRepairableRBD(
        ...     [("s", "e1"), ("s", "e2"), ("e1", "t"), ("e2", "t")],
        ...     {"e1": engine, "e2": engine},
        ... )
        >>> mission = PhasedMission(
        ...     [("take-off", 0.1, both), ("cruise", 5.0, either)]
        ... )
        >>> raw = mission.risk_achievement_worth()
        >>> {k: round(v, 2) for k, v in raw.items()}
        {'e1': 228.74, 'e2': 228.74}
        >>> round(1 / mission.unreliability(), 2)
        228.74
        """
        self._require_measures("importance measures")
        _, failure = self._exact(len(self.phases))
        with np.errstate(divide="ignore", invalid="ignore"):
            return {
                component: float(np.float64(f_failed) / failure)
                for component, (_, _, _, f_failed) in self._held().items()
            }

    def risk_reduction_worth(self) -> Dict[Hashable, float]:
        """Risk reduction worth (RRW) of each component over the mission.

        ``RRW_i = F / F(i works)``, per Modarres & Kaminskiy: the factor by
        which the mission's unreliability would shrink if component ``i``
        worked throughout (every phase's segment of its life survived). It
        is at least 1, and ``inf`` where the component working throughout
        makes the mission certain. Each unreliability is the mission's
        decision diagram replayed with the component's segments so held
        (see
        [`birnbaum_importance`][repyability.PhasedMission.birnbaum_importance]),
        in its own right, so a small one keeps its precision. Exact, at the
        mission's end; it assumes independent components.

        Returns
        -------
        dict[Hashable, float]
            ``{component: RRW}`` over the mission's components.

        Raises
        ------
        NotImplementedError
            If the mission's decision diagram needs more than ``MAX_NODES``
            nodes, or a block is on standby and the mission's Markov chain
            cannot be worked out (naming ``failure_drivers``).

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> engine = surv.Exponential.from_params([0.01])
        >>> both = NonRepairableRBD(
        ...     [("s", "e1"), ("e1", "e2"), ("e2", "t")],
        ...     {"e1": engine, "e2": engine},
        ... )
        >>> either = NonRepairableRBD(
        ...     [("s", "e1"), ("s", "e2"), ("e1", "t"), ("e2", "t")],
        ...     {"e1": engine, "e2": engine},
        ... )
        >>> mission = PhasedMission(
        ...     [("take-off", 0.1, both), ("cruise", 5.0, either)]
        ... )
        >>> rrw = mission.risk_reduction_worth()
        >>> {k: round(v, 4) for k, v in rrw.items()}
        {'e1': 4.374, 'e2': 4.374}
        """
        self._require_measures("importance measures")
        _, failure = self._exact(len(self.phases))
        with np.errstate(divide="ignore", invalid="ignore"):
            return {
                component: float(np.float64(failure) / f_works)
                for component, (_, f_works, _, _) in self._held().items()
            }

    def criticality_importance(
        self, kind: str = "failure"
    ) -> Dict[Hashable, float]:
        """Criticality importance of each component over the mission.

        With ``R`` and ``F`` the mission's reliability and unreliability,
        and ``R(i works)`` and ``R(i failed)`` its reliability with
        component ``i`` working throughout and failed from the start (see
        [`birnbaum_importance`][repyability.PhasedMission.birnbaum_importance]):

        - ``kind="failure"`` (the default) gives the failure-oriented form
          (Rausand & Høyland), ``CI_i = (R(i works) - R) / F``: the
          probability, given that the mission has failed, that it would
          have succeeded with component ``i`` working throughout; the
          share of the mission's failures that ``i`` accounts for. For a
          diagram this is ``B_i * (1 - R_i) / (1 - R_sys)``, as
          [`criticality_importance`][repyability.NonRepairableRBD.criticality_importance]
          gives it. It is ``nan`` where the mission cannot fail.
        - ``kind="success"`` gives the success-oriented form,
          ``CI_i = (R - R(i failed)) / R``: the probability, given that the
          mission succeeds, that it would have failed with component ``i``
          failed from the start (for a diagram, ``B_i * R_i / R_sys``). It
          is ``nan`` where the mission cannot succeed.

        Each difference is taken from the probabilities of succeeding or
        of failing, whichever are the smaller, so a small share keeps its
        precision. Exact, at the mission's end; it assumes independent
        components.

        Parameters
        ----------
        kind : str, optional
            ``"failure"`` (the default) or ``"success"``.

        Returns
        -------
        dict[Hashable, float]
            ``{component: criticality importance}`` over the mission's
            components.

        Raises
        ------
        ValueError
            If ``kind`` is neither ``"failure"`` nor ``"success"``.
        NotImplementedError
            If the mission's decision diagram needs more than ``MAX_NODES``
            nodes, or a block is on standby and the mission's Markov chain
            cannot be worked out (naming ``failure_drivers``).

        Examples
        --------
        Two engines, both needed to take off and either to cruise: the
        mission's failures without either engine's own failure are the
        other's in the take-off, so each engine accounts for a share
        ``1 - 1 / RRW_i`` of the failures.

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> engine = surv.Exponential.from_params([0.01])
        >>> both = NonRepairableRBD(
        ...     [("s", "e1"), ("e1", "e2"), ("e2", "t")],
        ...     {"e1": engine, "e2": engine},
        ... )
        >>> either = NonRepairableRBD(
        ...     [("s", "e1"), ("s", "e2"), ("e1", "t"), ("e2", "t")],
        ...     {"e1": engine, "e2": engine},
        ... )
        >>> mission = PhasedMission(
        ...     [("take-off", 0.1, both), ("cruise", 5.0, either)]
        ... )
        >>> ci = mission.criticality_importance()
        >>> {k: round(v, 4) for k, v in ci.items()}
        {'e1': 0.7714, 'e2': 0.7714}
        >>> round(1 - 1 / mission.risk_reduction_worth()["e1"], 4)
        0.7714
        """
        self._require_measures("importance measures")
        one_of("kind", kind, ("failure", "success"))
        success, failure = self._exact(len(self.phases))
        mission, which = (failure, 1) if kind == "failure" else (success, 2)
        return {
            component: (
                float(measures[which] / mission) if mission > 0.0 else math.nan
            )
            for component, measures in self._measures().items()
        }

    def fussell_vesely(self, method: str = "exact") -> Dict[Hashable, float]:
        """Fussell-Vesely importance of each component over the mission:
        the share of the mission's failure probability that involves the
        component, through the mission's minimal cut sets (see
        [`minimal_cut_sets`][repyability.PhasedMission.minimal_cut_sets]),
        sets of events "component ``c`` has failed by the end of phase
        ``j``", each with probability ``F_c(T_j)``, that together fail the
        mission. A cut set has occurred when every one of its events has,
        and a component's are the cut sets naming it in any phase:

            FV_i = P(some minimal cut set naming i has occurred) / F

        with ``F`` the mission's unreliability. ``method="exact"`` (the
        default) works out the probability of that union exactly, from a
        decision diagram of the cut sets' events over the components'
        segments (an event being the component's first ``j + 1`` segments
        not all survived), so it is between 0 and 1.
        ``method="rare_event"`` gives the rare-event approximation that
        many PRA tools report, summing the cut sets' probabilities, each
        the product of its events', instead of taking their union:

            FV_i = sum over minimal cut sets C naming i of
                   prod over (c, j) in C of F_c(T_j), divided by F

        The sum over-estimates the union, so it can exceed 1 when the
        failure probabilities are not small. ``F`` and each event's
        probability are worked out in their own right (the mission's as
        [`unreliability`][repyability.PhasedMission.unreliability] is, a
        component's from its model's ``ff``), and so is the union, so
        small ones keep their precision. Exact; it assumes independent
        components.

        Parameters
        ----------
        method : str, optional
            ``"exact"`` (the default): the probability of the union of the
            cut sets' occurrences; or ``"rare_event"``: the sum of their
            probabilities.

        Returns
        -------
        dict[Hashable, float]
            ``{component: Fussell-Vesely importance}`` over the mission's
            components.

        Raises
        ------
        ValueError
            If ``method`` is not ``"exact"`` or ``"rare_event"``.
        NotImplementedError
            If the mission's decision diagram, or with ``method="exact"``
            the cut sets', needs more than ``MAX_NODES`` nodes.

        Examples
        --------
        Two engines, both needed to take off and either to cruise: an
        engine's share is the failures through its own loss in the
        take-off or both engines' by the end of the cruise, not through the
        other's loss in the take-off alone. The rare-event sum counts a
        failure that is both at once twice.

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> engine = surv.Exponential.from_params([0.01])
        >>> both = NonRepairableRBD(
        ...     [("s", "e1"), ("e1", "e2"), ("e2", "t")],
        ...     {"e1": engine, "e2": engine},
        ... )
        >>> either = NonRepairableRBD(
        ...     [("s", "e1"), ("s", "e2"), ("e1", "t"), ("e2", "t")],
        ...     {"e1": engine, "e2": engine},
        ... )
        >>> mission = PhasedMission(
        ...     [("take-off", 0.1, both), ("cruise", 5.0, either)]
        ... )
        >>> fv = mission.fussell_vesely()
        >>> {k: round(v, 4) for k, v in fv.items()}
        {'e1': 0.7827, 'e2': 0.7827}
        >>> fv = mission.fussell_vesely(method="rare_event")
        >>> {k: round(v, 4) for k, v in fv.items()}
        {'e1': 0.7941, 'e2': 0.7941}
        """
        self._require_exact("Fussell-Vesely importance")
        _, failure = self._exact(len(self.phases))
        numerators = self._fv_numerators(method)
        with np.errstate(divide="ignore", invalid="ignore"):
            return {
                component: float(np.float64(numerator) / failure)
                for component, numerator in numerators.items()
            }

    def differential_importance(
        self,
        *,
        change: str = "uniform",
        kind: str = "failure",
        groups: Optional[Mapping[Hashable, Collection[Hashable]]] = None,
    ) -> Dict[Hashable, float]:
        """Each component's share of the change in the mission's
        reliability when they all change together: the differential
        importance measure (DIM, Borgonovo & Apostolakis, 2001), as
        [`NonRepairableRBD.differential_importance`][repyability.NonRepairableRBD.differential_importance]
        defines it over the components, each held across every phase.

        ``change="uniform"`` moves every component's probability by as
        much, and shares out the Birnbaum importance (see
        [`birnbaum_importance`][repyability.PhasedMission.birnbaum_importance]);
        ``"proportional"`` each by the same fraction of itself, and shares
        out the criticality importance of that ``kind`` (see
        [`criticality_importance`][repyability.PhasedMission.criticality_importance]).
        The shares add up to 1, and a group's share is the sum of its
        members' (``groups``). NaN where there is nothing to share out. At
        the mission's end; with blocks on standby, from the mission's
        Markov chain, as the Birnbaum importance is.

        Parameters
        ----------
        change : str, optional
            ``"uniform"`` (the default) or ``"proportional"``.
        kind : str, optional
            With a proportional change, which of each component's
            probabilities moves in proportion: ``"failure"`` (the
            default), of failing, or ``"success"``, of working.
        groups : dict, optional
            ``{name: components}``: each group's share, the sum of its
            components', instead of each component's.

        Returns
        -------
        dict[Hashable, float]
            The shares, by component or group name.

        Raises
        ------
        ValueError
            For an unknown ``change`` or ``kind``, or a group naming an
            unknown component.
        NotImplementedError
            As the Birnbaum importance refuses.

        Examples
        --------
        One unit through two phases, and a second needed only in the
        last, its life running from the mission's start: ``B_a =
        exp(-0.4)`` (``b`` lasting 20 hours) and ``B_b = exp(-0.2)``.

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> E = surv.Exponential.from_params
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": E([0.01])})
        >>> two = NonRepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")],
        ...     {"a": E([0.01]), "b": E([0.02])},
        ... )
        >>> mission = PhasedMission([("out", 10.0, one), ("back", 10.0, two)])
        >>> shares = mission.differential_importance()
        >>> {k: round(v, 4) for k, v in shares.items()}
        {'a': 0.4502, 'b': 0.5498}
        """
        check_differential("components", change, kind)
        if change == "uniform":
            values = self.birnbaum_importance()
        else:
            values = self.criticality_importance(kind)
        return shares(values, groups)

    def joint_importance(self) -> Dict[Tuple[Hashable, Hashable], float]:
        """The joint (second-order) importance of each pair of components
        over the mission: whether improving the two together is worth more
        than improving each (Hong & Lie, 1993), as
        [`NonRepairableRBD.joint_importance`][repyability.NonRepairableRBD.joint_importance]
        defines it, each component held across every phase.

        ``JRI(i, j) = R(1_i, 1_j) - R(1_i, 0_j) - R(0_i, 1_j) + R(0_i,
        0_j)``, with ``1`` a component working throughout and ``0`` failed
        from the start: how much component ``j``'s Birnbaum importance
        rises when ``i`` goes from failed to working. Each value is the
        mission's decision diagram replayed with the two so held (with
        blocks on standby, the mission's Markov chain run so), and the sum
        is taken of the probabilities of succeeding or of failing,
        whichever are the smaller, so a small one keeps its precision.
        Positive, the two are complements (needed together); negative,
        substitutes (either will do); 0 where neither changes what the
        other is worth. Exact, at the mission's end.

        Returns
        -------
        dict
            ``{(i, j): JRI}`` for each pair once, its names in order as
            text, and found either way round.

        Raises
        ------
        NotImplementedError
            As the Birnbaum importance refuses.

        Examples
        --------
        Two engines, both needed to take off and either to cruise: with
        either failed from the start the mission fails, so the two are
        complements, each worth everything with the other working and
        nothing without it.

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> engine = surv.Exponential.from_params([0.01])
        >>> both = NonRepairableRBD(
        ...     [("s", "e1"), ("e1", "e2"), ("e2", "t")],
        ...     {"e1": engine, "e2": engine},
        ... )
        >>> either = NonRepairableRBD(
        ...     [("s", "e1"), ("s", "e2"), ("e1", "t"), ("e2", "t")],
        ...     {"e1": engine, "e2": engine},
        ... )
        >>> mission = PhasedMission(
        ...     [("take-off", 0.1, both), ("cruise", 5.0, either)]
        ... )
        >>> mission.joint_importance()["e1", "e2"]
        1.0
        """
        self._require_measures("importance measures")
        success, failure = self._exact(len(self.phases))
        names = list(self.components)
        pairs = [(i, j) for k, i in enumerate(names) for j in names[k + 1 :]]
        values = self._held_outcomes(
            [
                {i: first, j: second}
                for i, j in pairs
                for first, second in (
                    (True, True),
                    (True, False),
                    (False, True),
                    (False, False),
                )
            ]
        )
        out = Pairs()
        for n, (i, j) in enumerate(pairs):
            both, one, other, neither = values[4 * n : 4 * n + 4]
            if success <= failure:
                value = both[0] - one[0] - other[0] + neither[0]
            else:
                value = -(both[1] - one[1] - other[1] + neither[1])
            out[Pairs.oriented(i, j)] = float(value)
        return out

    def _stretches(self) -> List[Stretch]:
        """What the measures over time need of the mission (see
        ``NonRepairableRBD._system_values``), phase by phase: the system
        works while the mission has not failed, and a component if it gets
        so far through the phase, given that it got to its start."""
        ends = self._raw_ends()
        whole = self._segments_of(ends)
        return [
            Stretch(start, phase.end, self._system_values(j, ends, *whole))
            for j, (start, phase) in enumerate(
                zip(self._starts(), self.phases)
            )
        ]

    def _system_values(
        self,
        j: int,
        ends: Mapping[Hashable, Tuple[np.ndarray, np.ndarray]],
        whole_p: Dict[int, float],
        whole_q: Dict[int, float],
    ) -> SystemValues:
        """``_stretches``' values in phase number ``j``, which is cut short
        at each time, the segments of the phases before it whole."""
        count = len(self.phases)
        number = {
            node: i * count + j for i, node in enumerate(self.components)
        }

        def elements(t: np.ndarray) -> Tuple[dict, dict]:
            phases, ended = np.full(t.shape, j), t == self.phases[j].end
            p, q = {}, {}
            for node, at_ends in ends.items():
                at = self._lives[node].outcomes(phases, t)
                # At its end, the phase is whole.
                sf, ff = (
                    [*at_end[:j], np.where(ended, at_end[j], now)]
                    for at_end, now in zip(at_ends, at)
                )
                works, fails = self._chain(sf, ff, self._guaranteed(node))
                p[node] = works[j] + np.zeros(t.shape)
                q[node] = fails[j] + np.zeros(t.shape)
            return p, q

        def some(p: dict, q: dict) -> Iterator[Tuple[slice, dict, dict]]:
            """The segments' values at some of the times at once: a large
            decision diagram is replayed for few (see ``_REPLAYED``)."""
            most = max(_REPLAYED // (len(self._plan(j + 1)[0]) + 1), 1)
            for first in range(0, len(next(iter(p.values()))), most):
                at = slice(first, first + most)
                now_p = {number[node]: value[at] for node, value in p.items()}
                now_q = {number[node]: value[at] for node, value in q.items()}
                yield at, {**whole_p, **now_p}, {**whole_q, **now_q}

        def system(p: dict, q: dict) -> Tuple[np.ndarray, np.ndarray]:
            works, fails = np.empty((2, len(next(iter(p.values())))))
            for at, given_p, given_q in some(p, q):
                works[at], fails[at] = _replayed(
                    self._plan(j + 1), given_p, given_q
                )
            return works, fails

        def importances(
            p: dict, q: dict
        ) -> Tuple[dict, np.ndarray, np.ndarray]:
            works, fails = system(p, q)
            out = {node: np.zeros(works.shape) for node in number}
            pivots, actives, inactives, names = _plan_rows(self._plan(j + 1))
            for at, given_p, given_q in some(p, q):
                _, gradient, reached = value_and_gradient(
                    pivots,
                    actives,
                    inactives,
                    self._plan(j + 1)[1],
                    [given_p[name] for name in names],
                    [given_q[name] for name in names],
                    1.0,
                    0.0,
                    len(names),
                )
                slopes = {
                    name: slope
                    for name, slope, has in zip(names, gradient, reached)
                    if has
                }
                for node, name in number.items():
                    # As -dF/dp: the replay is of failing.
                    out[node][at] = -slopes.get(name, 0.0)
            return out, works, fails

        return SystemValues(elements, system, importances)

    def _rate_parts(self, t: np.ndarray) -> Dict[Hashable, np.ndarray]:
        """Each component's part of the rate of change of the mission's
        reliability, ``dR/dt``, at the times ``t``, each in the phase under
        way then (see ``barlow_proschan_importance``): how fast the chance
        that it gets through the phase so far falls, its life's density over
        its reliability at the phase's start, times its importance then."""
        t = np.ravel(np.asarray(t, dtype=float))
        phases, ends = self._phase_of(t), self._raw_ends()
        out = {node: np.zeros(t.shape) for node in self.components}
        if not out:
            return out
        for j, (_, _, values) in enumerate(self._stretches()):
            inside = phases == j
            if not np.any(inside):
                continue
            begun = {
                node: 0.0 if self._guaranteed(node)[j] else [1.0, *sf][j]
                for node, (sf, _) in ends.items()
            }

            def density(node, at, j=j, begun=begun) -> np.ndarray:
                if not begun[node] > 0.0:
                    return np.zeros(at.shape)
                life = self._lives[node]
                return life.density(np.full(at.shape, j), at) / begun[node]

            parts = _measures.rate_parts(values, density, t[inside])
            for node, part in parts.items():
                out[node][inside] = part
        return out

    def barlow_proschan_importance(self, x=None) -> Dict[Hashable, Any]:
        """Each component's Barlow-Proschan importance over the mission:
        the probability that the mission's failure is caused by the
        component's, given that it fails during its phases by ``x``, or
        by its end.

        In phase ``j``, component ``i``'s failure at time ``t`` fails the
        mission when the mission has got that far with ``i`` critical to
        phase ``j`` then: the rate of change of the mission's reliability
        ``R(t)`` (see
        [`reliability_over_time`][repyability.PhasedMission.reliability_over_time])
        with the probability that ``i`` survives the phase so far, ``p_ij(t)
        = R_i(t) / R_i(T_{j-1})`` (one reverse pass of the mission's
        decision diagram gives every component's). A component's part is
        that rate integrated over the fall of its ``p_ij``, phase by phase,
        numerically; its share of the parts' sum is its importance, and the
        shares add up to 1. Each part is a component's term of ``-dR/dt``
        within the phases, integrated. A failure at a phase's start, of a
        phase that needs a component already failed, is caused by no
        failure then and takes no part: the shares are of the failures
        during the phases. With one phase it is the diagram's
        [`barlow_proschan_importance`][repyability.NonRepairableRBD.barlow_proschan_importance]
        at the phase's end.

        Parameters
        ----------
        x : float or array_like, optional
            Mission times, from 0 to the duration, by which the mission has
            failed; by default its end.

        Returns
        -------
        dict
            Each component's share: floats for a scalar ``x`` or the
            mission's end, arrays otherwise; nan where the mission cannot
            have failed during its phases by then.

        Raises
        ------
        ValueError
            If a time is not from 0 to the mission's duration.
        NotImplementedError
            If a block is on standby (its failure fails the mission only
            once it is called on), naming ``failure_drivers``, or the
            mission's decision diagram is too large.

        Examples
        --------
        Two units in series through one phase, with failure rates 1 and 3
        per thousand hours: the second causes three quarters of the
        failures.

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> E = surv.Exponential.from_params
        >>> series = NonRepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")],
        ...     {"a": E([0.001]), "b": E([0.003])},
        ... )
        >>> mission = PhasedMission([("only", 100.0, series)])
        >>> shares = mission.barlow_proschan_importance()
        >>> {k: round(v, 6) for k, v in shares.items()}
        {'a': 0.25, 'b': 0.75}
        """
        self._require_failures()
        times = self._times(self.duration if x is None else x, "x")
        if not self.components:
            return {}
        lives = self._lives.values()
        return _barlow_proschan.shares_in_turn(
            self._stretches(),
            np.concatenate([life.knots() for life in lives]),
            np.concatenate([life.kinks() for life in lives]),
            times,
        )

    def minimal_cut_sets(self) -> List[frozenset]:
        """The mission's minimal cut sets: sets of events ``(component,
        phase name)``, "the component has failed by the end of that
        phase", that together fail the mission, smallest first (then by
        name).

        A failure by one phase is one by every later phase, so an event is
        implied by the same component's at an earlier phase. A cut set is
        minimal when no event can be dropped and none replaced by a weaker
        one, the component's failure by a later phase. They are the
        phases' own minimal cut sets (each a phase's diagram's, its
        components' failures dated to that phase), less those another
        implies: a set is dropped when every event of another follows from
        one of its own (the other names no component it lacks, each at
        that phase or a later one), the usual phased-mission minimisation.
        A phase whose diagram can never work has the empty cut set, which
        implies every other. They are worked out on first use and kept.

        Returns
        -------
        list of frozenset
            The minimal cut sets, each a frozenset of ``(component, phase
            name)`` events.

        Raises
        ------
        NotImplementedError
            If a phase's diagram is too meshed for its cut sets.

        Examples
        --------
        Two engines, both needed to take off and either to cruise: an
        engine failed by the end of the take-off fails the mission, as do
        both failed by the end of the cruise.

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> engine = surv.Exponential.from_params([0.01])
        >>> both = NonRepairableRBD(
        ...     [("s", "e1"), ("e1", "e2"), ("e2", "t")],
        ...     {"e1": engine, "e2": engine},
        ... )
        >>> either = NonRepairableRBD(
        ...     [("s", "e1"), ("s", "e2"), ("e1", "t"), ("e2", "t")],
        ...     {"e1": engine, "e2": engine},
        ... )
        >>> mission = PhasedMission(
        ...     [("take-off", 0.1, both), ("cruise", 5.0, either)]
        ... )
        >>> for cut in mission.minimal_cut_sets():
        ...     print(sorted(cut))
        [('e1', 'take-off')]
        [('e2', 'take-off')]
        [('e1', 'cruise'), ('e2', 'cruise')]
        """
        self._require_exact("minimal cut sets")
        if self._cut_sets is None:
            dated: List[Dict[Hashable, int]] = []
            for j, phase in enumerate(self.phases):
                try:
                    cuts = phase.rbd.get_min_cut_sets()
                except ValueError:
                    cuts = {frozenset()}  # no set of working nodes works
                dated.extend(dict.fromkeys(cut, j) for cut in cuts)
            kept = [
                cut
                for cut in dated
                if not any(_weaker(other, cut) for other in dated)
            ]
            self._cut_sets = sorted(
                (
                    frozenset(
                        (node, self.phases[j].name) for node, j in cut.items()
                    )
                    for cut in kept
                ),
                key=lambda cut: (len(cut), sorted(map(str, cut))),
            )
        return list(self._cut_sets)

    # ------------------------------------------------------------------
    # The whole mission at once
    # ------------------------------------------------------------------

    def _starts(self) -> List[float]:
        """When each phase starts, from the mission's start."""
        return [0.0] + [phase.end for phase in self.phases[:-1]]

    def _choose(self, method: Optional[str], mc_samples, seed, name: str):
        """``"exact"`` or ``"simulate"``, and why it is simulated: by
        default (``method=None``), exact unless a block is on standby and
        the mission's Markov chain cannot be worked out."""
        if method is None:
            reason = routes.refusal(self._require_exact)
            return ("simulate", reason) if reason else ("exact", None)
        method = self._method(method, mc_samples, seed, name)
        return method, (
            "Asked for (method='simulate')." if method == "simulate" else None
        )

    def _times(self, t, name: str = "t") -> np.ndarray:
        """``t`` checked: times from 0 to the mission's duration."""
        times = real_array(t, name)
        if not np.all((times >= 0.0) & (times <= self.duration)):
            raise ValueError(
                f"{name} must be times from 0 to the mission's duration, "
                f"{self.duration:g}, got {t!r}."
            )
        return times

    def _exact_over_time(self, times: np.ndarray) -> np.ndarray:
        """The mission's exact reliability at each of ``times``: the
        phases before the one under way (the latest to start by then)
        whole, and that one cut short."""
        return self._over_time(times)[0]

    def _over_time(self, times: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The mission's exact reliability and unreliability at each of
        ``times`` (see ``_exact_over_time``), each to its own precision:
        the decision diagram's, or the Markov chain's (its live states
        and its failed ones)."""
        if self._chained():
            found = self._chain_values().at(times)
            return found.curve, found.failed
        if not self.components:  # nothing in it can fail
            return np.ones(times.shape), np.zeros(times.shape)
        flat = np.ravel(times)
        phases = self._phase_of(flat)
        works, fails = np.empty((2, flat.size))
        for j, (_, _, values) in enumerate(self._stretches()):
            inside = phases == j
            if np.any(inside):
                works[inside], fails[inside] = values.system(
                    *values.elements(flat[inside])
                )
        return works.reshape(times.shape), fails.reshape(times.shape)

    def reliability_over_time(
        self,
        t,
        method: Optional[str] = None,
        *,
        mc_samples: Optional[int] = None,
        seed=None,
    ):
        """The probability that the mission has not failed by each mission
        time ``t``, on one clock across the phases.

        It falls through each phase as the blocks fail, and may step down
        at a phase's start, where the phase needs blocks that the earlier
        ones did not (a time at a boundary belongs to the phase starting
        then, so a failure at its start has happened by it). At the
        mission's duration it is the mission's reliability.

        Parameters
        ----------
        t : float or array_like
            Times from 0 to the mission's duration.
        method : str, optional
            ``"exact"``: each time's phase cut short there, the earlier
            ones whole, through the mission's decision diagram.
            ``"simulate"``: the fraction of simulated missions not failed
            by then. By default exact, unless a block is on standby and
            the mission's Markov chain cannot be worked out.
        mc_samples : int, optional
            The number of simulated missions, by default 10_000 (used only
            when simulated).
        seed : int, optional
            Seeds the simulation, by default None.

        Returns
        -------
        float or numpy.ndarray
            The reliability at each time: a float for a scalar ``t``.

        Raises
        ------
        ValueError
            If a time is not from 0 to the duration, or ``method`` is
            unknown, or ``mc_samples`` or ``seed`` is given with
            ``method="exact"``.
        NotImplementedError
            With ``method="exact"``, if a block is on standby and a life
            has no constant rate (or the chain too many states), or the
            mission's decision diagram is too large.

        Examples
        --------
        One exponential unit through two phases: ``R(t) = exp(-0.01 t)``
        across them.

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> unit = surv.Exponential.from_params([0.01])
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
        >>> mission = PhasedMission([("out", 10.0, one), ("back", 10.0, one)])
        >>> over = mission.reliability_over_time([5.0, 15.0])
        >>> [round(float(r), 6) for r in over]
        [0.951229, 0.860708]
        """
        times = self._times(t)
        method, _ = self._choose(
            method, mc_samples, seed, "reliability_over_time"
        )
        if method == "simulate":
            runs = self._simulated_runs(
                10_000 if mc_samples is None else mc_samples, seed
            )
            out = np.mean(runs.time[:, None] > times.ravel()[None, :], axis=0)
            out = out.reshape(times.shape)
        else:
            out = self._exact_over_time(times)
        return float(out) if out.ndim == 0 else out

    def expected_mission_time(
        self,
        method: Optional[str] = None,
        *,
        mc_samples: Optional[int] = None,
        seed=None,
    ) -> float:
        """The expected time the mission runs: until it fails, or to its
        end, whichever comes first.

        A mission that succeeds has no time to failure, so it has no mean
        life (``mean``); this is the integral of the reliability over the
        mission's time (see
        [`reliability_over_time`][repyability.PhasedMission.reliability_over_time]),
        from 0 to the duration, ``E[min(T, duration)]``: the duration
        less the time a failed mission loses. Exact, it is integrated by
        adaptive Gauss-Legendre quadrature on pieces split at the phases'
        boundaries; with blocks on standby or repaired, by the mission's
        Markov chain, as
        [`mean_time_to_failure`][repyability.PhasedMission.mean_time_to_failure].

        Parameters
        ----------
        method : str, optional
            ``"exact"``: the reliability over time integrated (numerical).
            ``"simulate"``: the mean over simulated missions of the time
            each runs. By default exact, unless a block is on standby and
            the mission's Markov chain cannot be worked out.
        mc_samples : int, optional
            The number of simulated missions, by default 10_000 (used only
            when simulated).
        seed : int, optional
            Seeds the simulation, by default None.

        Returns
        -------
        float
            The expected time the mission runs, in the components' unit.

        Raises
        ------
        ValueError
            If ``method`` is unknown, or ``mc_samples`` or ``seed`` is
            given with ``method="exact"``.
        NotImplementedError
            With ``method="exact"``, as ``reliability_over_time`` refuses.

        Examples
        --------
        One exponential unit for 20 hours: ``(1 - exp(-0.2)) / 0.01``.

        >>> import math
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> unit = surv.Exponential.from_params([0.01])
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
        >>> mission = PhasedMission([("out", 10.0, one), ("back", 10.0, one)])
        >>> math.isclose(
        ...     mission.expected_mission_time(),
        ...     (1 - math.exp(-0.2)) / 0.01,
        ...     rel_tol=1e-9,
        ... )
        True
        """
        method, _ = self._choose(
            method, mc_samples, seed, "expected_mission_time"
        )
        if method == "simulate":
            runs = self._simulated_runs(
                10_000 if mc_samples is None else mc_samples, seed
            )
            return float(np.mean(np.minimum(runs.time, self.duration)))
        if self._chained():
            return self.duration - self._time_failed()
        return self._integrated(failing=False)

    def _time_failed(self) -> float:
        """How long the mission has been failed for by its end, on average:
        the integral over its time of its exact unreliability."""
        if self._chained():
            return self._chain_values().failed_integral()
        return self._integrated(failing=True)

    def _integrated(self, failing: bool) -> float:
        """The integral over the mission's time of its exact reliability
        (or, ``failing``, its unreliability), by adaptive Gauss-Legendre
        quadrature on pieces split at the phases' boundaries and the
        models' knots."""
        from repyability.rbd import _rates

        if self.duration == 0.0:
            return 0.0
        knots = np.concatenate(
            [np.empty(0)] + [life.knots() for life in self._lives.values()]
        )
        inside = knots[(knots > 0.0) & (knots < self.duration)]
        edges = np.unique(
            np.concatenate([[0.0], [p.end for p in self.phases], inside])
        )
        which = 1 if failing else 0
        return float(
            _rates.integral(
                lambda t: self._over_time(np.asarray(t))[which][:, None],
                edges,
            )[0]
        )

    def _require_lifetime(self, what: str) -> None:
        """Refuse ``what`` (a function of the reliability over the
        mission's time) where that reliability is not worked out exactly:
        a mission with blocks on standby or repaired whose Markov chain
        cannot be worked out, whose reliability over time is then
        simulated."""
        try:
            self._require_exact()
        except _mission_chain.ChainRefused as error:
            raise NotImplementedError(
                f"The {what} of a mission with {self._chained()} is worked "
                "out from its Markov chain, as its reliability over time "
                f"is: {error.reason}. reliability_over_time simulates the "
                "reliability over time instead."
            ) from error

    def _phase_of(self, times: np.ndarray) -> np.ndarray:
        """The phase under way at each of ``times``: the latest to start
        by then (the last at the mission's end)."""
        starts = np.asarray(self._starts())
        return np.searchsorted(starts, times, side="right") - 1

    def df(self, t):
        """The density of the time to the mission's failure within its
        phases: ``f(t) = -dR/dt``, ``R`` the reliability over the
        mission's time (see
        [`reliability_over_time`][repyability.PhasedMission.reliability_over_time]).

        Within the phase under way at ``t`` (the latest to start by then),
        ``f`` is the sum over the components of the mission decision diagram's
        derivative by the component's segment of the phase, over its
        reliability at the phase's start, times its density (its model's
        ``df``, or differences of its ``ff``): the parts of the Barlow-Proschan
        importance, with no difference of the reliability over time, so that a
        small one keeps its digits. (It has few in the first moments of a
        phase that needs several failures, while the chance that all but the
        last have come since it began is far below ``1e-12``.) With
        blocks on standby or repaired it is the mission's Markov chain's rate
        of flow into its failed states, exactly. At a phase's start the
        reliability may also step down, where the phase needs a block that has
        already failed: that is a probability, not a density
        (``reliability_over_time`` just before and at the start, and
        [`phase_failure_probabilities`][repyability.PhasedMission.phase_failure_probabilities]),
        and is not in ``f``. A phase of no duration has no density: at its time
        (the latest phase to start then), ``f`` is 0.

        Parameters
        ----------
        t : float or array_like
            Times from 0 to the mission's duration.

        Returns
        -------
        float or numpy.ndarray
            The density at each time: a float for a scalar ``t``.

        Raises
        ------
        ValueError
            If a time is not from 0 to the duration.
        NotImplementedError
            Where the reliability over time is not exact: a block on
            standby or repaired whose Markov chain cannot be worked out,
            or a decision diagram too large.

        Examples
        --------
        One exponential unit through two phases: ``f(t) = 0.01 exp(-0.01
        t)`` across them.

        >>> import math
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> unit = surv.Exponential.from_params([0.01])
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
        >>> mission = PhasedMission([("out", 10.0, one), ("back", 10.0, one)])
        >>> f = mission.df(15.0)
        >>> math.isclose(f, 0.01 * math.exp(-0.15), rel_tol=1e-12)
        True
        """
        times = self._times(t)
        self._require_lifetime("density")
        flat = np.ravel(times).astype(float)
        if self._chained():
            # The chain's rate of flow into its failed states, exactly.
            out = self._chain_values().at(flat).density
        else:
            out = _measures.system_density(self._rate_parts(flat))
        durations = np.asarray([p.duration for p in self.phases])
        out = np.where(durations[self._phase_of(flat)] > 0.0, out, 0.0)
        shaped = out.reshape(times.shape)
        return float(shaped) if shaped.ndim == 0 else shaped

    def bx_life(self, x):
        """The time by which ``x`` percent of missions have failed: the
        first mission time at which the reliability over the mission's
        time (see
        [`reliability_over_time`][repyability.PhasedMission.reliability_over_time])
        is ``1 - x / 100`` or less.

        The reliability falls through each phase and may step down at a
        phase's start, where the phase needs a block that has already
        failed, so a B-life often sits on a phase's start: a target the
        step takes the reliability past is that phase's start. One
        passed within a phase is found there from the exact reliability, as
        [`NonRepairableRBD.time_to_reliability`][repyability.NonRepairableRBD.time_to_reliability]
        finds a diagram's. A target below the mission's reliability at
        its end is never reached.

        Parameters
        ----------
        x : float or array_like
            The percentage failed (10 for the B10 life, not a fraction),
            in (0, 100), or several.

        Returns
        -------
        float or numpy.ndarray
            The mission time by which ``x`` percent have failed (one for
            each ``x``, if several are given).

        Raises
        ------
        ValueError
            If ``x`` is not in (0, 100), or more missions are asked to
            fail than do (naming the share that does).
        NotImplementedError
            As [`df`][repyability.PhasedMission.df] refuses.

        Examples
        --------
        One exponential unit through two phases: ``R(t) = exp(-0.01
        t)``, so the B10 life is ``-ln(0.9) / 0.01``.

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> unit = surv.Exponential.from_params([0.01])
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
        >>> mission = PhasedMission([("out", 10.0, one), ("back", 10.0, one)])
        >>> round(mission.bx_life(10), 6)
        10.536052
        """
        level = _measures.percent_failed(x)
        self._require_lifetime("B-life")
        out = self._first_below(level)
        if np.any(np.isinf(out)):
            raise ValueError(
                f"x must be at most the share of missions that fail, "
                f"{100.0 * float(np.sum(self._phase_failures())):.6g}%, got "
                f"{x!r}: more never fail."
            )
        return float(out) if out.ndim == 0 else out

    def _first_below(self, level: Level) -> np.ndarray:
        """The first mission time at which the exact reliability is each
        of a ``level``'s or less: ``inf`` for one below the reliability at
        the mission's end."""
        starts = np.asarray(self._starts())
        # The reliability and unreliability at each phase's start (after any
        # step there), and at its end, the phase whole.
        at_start = [np.ravel(side) for side in self._over_time(starts)]
        failed = np.cumsum(self._phase_failures())
        through = [1.0 - failed, failed]

        def life(one: Level) -> float:
            def there(values: Sequence[np.ndarray], j: int) -> bool:
                if one.fails <= 0.5:
                    return bool(values[1][j] >= one.fails)
                return bool(values[0][j] <= one.works)

            if not there(through, -1):
                return math.inf
            for j, phase in enumerate(self.phases):
                start = float(starts[j])
                if there(at_start, j):
                    return start
                if there(through, j):
                    # As a share of the phase, from its start (its end, to
                    # rounding, if not before).
                    length = phase.end - start
                    share = _measures.first_times(
                        lambda u: self._over_time(start + u * length)[0],
                        lambda u: self._over_time(start + u * length)[1],
                        one,
                        latest=1.0,
                    )
                    return start + min(float(share), 1.0) * length
            return self.duration  # reached at the end (rounding)

        each = zip(*(np.ravel(side) for side in level))
        out = np.array([life(Level(*one)) for one in each])
        return out.reshape(np.shape(level.works))

    def mean_time_to_failure(self) -> float:
        """The mean time to failure of the missions that fail: ``E[T | T
        <= D]``, ``T`` the time the mission fails and ``D`` its duration.

        A mission that succeeds has no time to failure, so the mission
        has no unconditional mean life; this is the mean over those that
        fail, ``D - (integral of F from 0 to D) / F(D)``, ``F`` the
        unreliability over the mission's time (see
        [`reliability_over_time`][repyability.PhasedMission.reliability_over_time]),
        integrated by adaptive Gauss-Legendre quadrature on pieces split
        at the phases' boundaries; with blocks on standby or repaired,
        from the mission's Markov chain, each phase's integral by the
        exponential of its generator bordered by its start.
        [`expected_mission_time`][repyability.PhasedMission.expected_mission_time]
        is the mean time every mission runs, to its failure or its end.

        Returns
        -------
        float
            The mean time to failure of the missions that fail.

        Raises
        ------
        ValueError
            If the mission cannot fail.
        NotImplementedError
            As [`df`][repyability.PhasedMission.df] refuses.

        Examples
        --------
        One exponential unit for 20 hours: the mean of its life given
        that it ends by 20, ``1 / 0.01 - 20 exp(-0.2) / (1 - exp(-0.2))``.

        >>> import math
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> unit = surv.Exponential.from_params([0.01])
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
        >>> mission = PhasedMission([("out", 10.0, one), ("back", 10.0, one)])
        >>> math.isclose(
        ...     mission.mean_time_to_failure(),
        ...     100 - 20 * math.exp(-0.2) / (1 - math.exp(-0.2)),
        ...     rel_tol=1e-9,
        ... )
        True
        """
        self._require_lifetime("mean time to failure")
        found = self._mean_failure()
        if math.isnan(found):
            raise ValueError(
                "The mission cannot fail, so it has no time to failure."
            )
        return found

    def _mean_failure(self) -> float:
        """The exact mean time to failure of the missions that fail; nan
        for a mission that cannot fail."""
        _, failing = self._exact(len(self.phases))
        if failing <= 0.0:
            return math.nan
        return _measures.mean_given_failure(
            self.duration, self._time_failed(), failing
        )

    def tornado(
        self,
        *,
        quantity: str = "reliability",
        ranges: Optional[dict] = None,
        relative: float = 0.1,
    ) -> "TornadoResult":
        """The numbers of a tornado chart: the mission's reliability with
        each lever at its low and at its high, every other at its value,
        the levers sorted by how far they swing it.

        Where ``parameter_sensitivity`` gives each lever's slope, this
        gives what a range of it does: each end is the mission rebuilt
        with the lever there (as
        [`with_levers`][repyability.PhasedMission.with_levers] builds it:
        a component's parameter in every phase that uses it, or a phase's
        duration), its reliability worked out exactly. A lever's range is
        ``ranges[lever]`` where given, and otherwise a share ``relative``
        of its scale either way, cut to its range of values, as
        [`NonRepairableRBD.tornado`][repyability.NonRepairableRBD.tornado]
        has it; a lever with no range, or whose mission cannot be built
        or worked out at an end, is listed in ``skipped`` with the reason.

        Parameters
        ----------
        quantity : str, optional
            ``"reliability"``, the one quantity: the mission's.
        ranges : dict, optional
            ``{lever: (low, high)}``, each lever by its
            [`Lever`][repyability.Lever] (from ``levers()``) or its
            ``(key, name)``.
        relative : float, optional
            The share of each lever's scale it moves either way where no
            range is given, in ``(0, 1)``; by default 0.1.

        Returns
        -------
        TornadoResult
            The base reliability, a [`TornadoRow`][repyability.TornadoRow]
            for each lever, the largest swing first, and those skipped.

        Raises
        ------
        ValueError
            If a range or share is not valid.
        NotImplementedError
            As ``reliability`` refuses, or, with blocks on standby or
            repaired whose Markov chain cannot be worked out, naming
            ``failure_drivers``.

        Examples
        --------
        One exponential unit for 10 hours then 10 more: ``R = exp(-20
        rate)``, so a tenth more or less on its rate gives ``exp(-0.18)``
        and ``exp(-0.22)``.

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> unit = surv.Exponential.from_params([0.01])
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
        >>> mission = PhasedMission([("out", 10.0, one), ("back", 10.0, one)])
        >>> row = mission.tornado().rows[0]
        >>> row.key, row.name, round(row.value_low, 6)
        ('a', 'failure_rate', 0.83527)
        >>> round(row.value_high, 6)
        0.802519
        """
        from repyability.rbd import _sensitivity

        one_of("quantity", quantity, ("reliability",))
        self._require_measures("tornado values")

        def evaluate(mission: "PhasedMission") -> float:
            return mission._exact(len(mission.phases))[0]

        return _sensitivity._tornado(
            self, evaluate, quantity, ranges, relative
        )

    def _require_structure(self) -> None:
        """Refuse the structural importance of a mission with blocks on
        standby or repaired, whose states are more than a phase of
        failure."""
        chained = self._chained()
        if chained:
            raise NotImplementedError(
                f"The structural importance of a mission with {chained} is "
                "not worked out: a block's state over the mission is then "
                "more than the phase it fails in. failure_drivers gives "
                "each block's part in the mission's failures."
            )

    def structural_importance(self) -> Dict[Hashable, float]:
        """The structural (probability-free) importance of each component
        over the mission: the fraction of the other components' states in
        which it is pivotal.

        A component's state over the mission is the phase it fails in,
        or none (a phase in which it is guaranteed, or not called on, is
        not one it can fail in). It is pivotal where the mission succeeds
        with it working throughout and fails with it failed from the
        start. So this is the Birnbaum importance with each of the other
        components' states equally likely (in the ``r``-th of the ``m``
        phases it can fail in, it fails with ``1 / (m + 2 - r)`` given it
        got there), worked out exactly by the mission's decision diagram.
        It depends only on the phases' structures, not on any failure
        model. With one phase it is the diagram's
        [`structural_importance`][repyability.RBD.structural_importance];
        it counts the phases as states, whatever they need, so splitting
        a phase in two, adding one of no duration (a check) or one that
        does not use the component changes it, though the mission's
        logic is the same: it is of the profile as given. A common-cause
        group does not change it: its shared causes are held working.

        Returns
        -------
        dict[Hashable, float]
            Each component's structural importance, in ``[0, 1]``.

        Raises
        ------
        NotImplementedError
            With blocks on standby or repaired, whose states over the
            mission are more than the phase they fail in, or if the
            mission's decision diagram is too large.

        Examples
        --------
        Two engines, both needed to take off and either to cruise: an
        engine failed from the start fails the take-off, and one working
        throughout carries the mission unless the other fails in the
        take-off, in 2 of the other's 3 states (fails in the take-off, in
        the cruise, or never).

        >>> from surpyval import FixedEventProbability
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> engine = FixedEventProbability.from_params(0.1)
        >>> both = NonRepairableRBD(
        ...     [("s", "e1"), ("e1", "e2"), ("e2", "t")],
        ...     {"e1": engine, "e2": engine},
        ... )
        >>> either = NonRepairableRBD(
        ...     [("s", "e1"), ("s", "e2"), ("e1", "t"), ("e2", "t")],
        ...     {"e1": engine, "e2": engine},
        ... )
        >>> mission = PhasedMission(
        ...     [("take-off", 0.1, both), ("cruise", 5.0, either)]
        ... )
        >>> found = mission.structural_importance()
        >>> {k: round(v, 6) for k, v in found.items()}
        {'e1': 0.666667, 'e2': 0.666667}
        """
        self._require_structure()
        count = len(self.phases)
        p: Dict[int, float] = {}
        q: Dict[int, float] = {}
        for index, node in enumerate(self.components):
            guaranteed = self._guaranteed(node)
            # A shared cause (a component of its own) is held working.
            held = node not in self._given
            states = count - sum(guaranteed)
            r = 0
            for k in range(count):
                if held or guaranteed[k]:
                    p[index * count + k], q[index * count + k] = 1.0, 0.0
                    continue
                r += 1
                fails = 1.0 / (states + 2 - r)
                p[index * count + k], q[index * count + k] = 1.0 - fails, fails
        components = [node for node in self.components if node in self._given]
        base = _outcomes(self._plan(count), p, q)
        values = self._held_outcomes(
            [{node: works} for node in components for works in (True, False)],
            (p, q),
        )
        return {
            node: _measures.held_difference(
                base, values[2 * k], values[2 * k + 1]
            )[0]
            for k, node in enumerate(components)
        }

    def _phase_failures(self, held: Optional[Hashable] = None) -> List[float]:
        """The exact probability of failing in each phase, with the
        component ``held`` (if any) working throughout."""
        if self._chained():
            hold = None if held is None else {held: True}
            return list(self._chain_values(held=hold).failing)
        segments = self._segments(held=None if held is None else {held: 1.0})
        out: List[float] = []
        before = 0.0
        for j in range(len(self.phases)):
            _, failure = _outcomes(self._plan(j + 1), *segments)
            out.append(failure - before)
            before = failure
        return out

    def _drivers(
        self, runs: Optional[Tuple[Any, Dict[Hashable, Any]]]
    ) -> "MissionDrivers":
        """The drivers, exact (``runs`` None) or from simulated missions
        ``runs``: the base run and one with each component held."""
        names = [phase.name for phase in self.phases]
        count = len(names)
        falls: Dict[Hashable, Dict[Hashable, float]] = {}
        totals: Dict[Hashable, float] = {}
        if runs is None:
            self._require_exact()
            base = self._phase_failures()
            for node in self.components:
                with_it = self._phase_failures(node)
                falls[node] = {
                    name: base[j] - with_it[j] for j, name in enumerate(names)
                }
                totals[node] = float(sum(falls[node].values()))
            return MissionDrivers("exact", names, falls, totals)
        plain, held = runs
        errors: Dict[Hashable, float] = {}
        for node, other in held.items():
            falls[node] = {
                name: float(
                    np.mean(plain.phase == j) - np.mean(other.phase == j)
                )
                for j, name in enumerate(names)
            }
            difference = (plain.phase < count).astype(float) - (
                other.phase < count
            ).astype(float)
            totals[node] = float(difference.mean())
            errors[node] = montecarlo.standard_error(difference, False)
        return MissionDrivers(
            "simulated", names, falls, totals, errors, len(plain.phase)
        )

    def _played(
        self, mc_samples: int, seed
    ) -> Tuple[Any, Dict[Hashable, Any]]:
        """``mc_samples`` simulated missions, and the same missions with
        each component never failing (common random numbers)."""
        montecarlo.check_count(mc_samples, False, "mc_samples", 2)
        with numpy_seed(seed):
            lives = _mission_runs.draw(self, mc_samples, False)
            switches = _mission_runs.draw_switches(self, mc_samples)
            places = _mission_runs.draw_places(self, mc_samples)
            # A repaired block's later draws are made as the plays ask for
            # them, and kept for the plays that follow.
            source = _mission_repairs.Source(self, mc_samples)
            plain, *others = (
                _mission_runs.play(
                    self, lives, mc_samples, node, switches, source, places
                )
                for node in (None, *self.components)
            )
        return plain, dict(zip(self.components, others))

    def failure_drivers(
        self,
        method: Optional[str] = None,
        *,
        mc_samples: Optional[int] = None,
        seed=None,
    ) -> "MissionDrivers":
        """Which blocks drove the mission's failures, phase by phase.

        For each block and each phase, the fall in the phase's failure
        probability if the block never failed: the mission worked out
        again with the block held working throughout (on standby it still
        idles until needed, but never fails). The total over the phases
        is the fall in the mission's unreliability, the block's
        improvement potential. A fall can be negative in a phase, when
        the block never failing carries missions into a later phase that
        then fails.

        Parameters
        ----------
        method : str, optional
            ``"exact"``: the mission's decision diagram replayed with each
            block's segments held. ``"simulate"``: ``mc_samples`` missions
            played again with each block held, on the same draws (common
            random numbers), with each total's standard error. By default
            exact, unless a block is on standby and the mission's Markov
            chain cannot be worked out.
        mc_samples : int, optional
            The number of simulated missions, by default 10_000 (used only
            when simulated).
        seed : int, optional
            Seeds the simulation, by default None.

        Returns
        -------
        MissionDrivers
            The falls by block and phase, and their totals.

        Raises
        ------
        ValueError
            If ``method`` is unknown, or ``mc_samples`` or ``seed`` is
            given with ``method="exact"``.
        NotImplementedError
            With ``method="exact"``, if a block is on standby and a life
            has no constant rate (or the chain too many states), or the
            mission's decision diagram is too large.

        Examples
        --------
        Two exponential units in series for one phase: the mission fails
        with ``1 - exp(-0.03 t)``, and without unit ``a``'s failures with
        ``1 - exp(-0.02 t)``.

        >>> import math
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> series = NonRepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")],
        ...     {
        ...         "a": surv.Exponential.from_params([0.01]),
        ...         "b": surv.Exponential.from_params([0.02]),
        ...     },
        ... )
        >>> mission = PhasedMission([("only", 10.0, series)])
        >>> drivers = mission.failure_drivers()
        >>> math.isclose(drivers.totals["a"], math.exp(-0.2) - math.exp(-0.3))
        True
        """
        method, _ = self._choose(method, mc_samples, seed, "failure_drivers")
        if method == "simulate":
            return self._drivers(
                self._played(
                    10_000 if mc_samples is None else mc_samples, seed
                )
            )
        return self._drivers(None)

    def summary(
        self,
        times=None,
        method: Optional[str] = None,
        *,
        mc_samples: Optional[int] = None,
        seed=None,
        confidence: float = 0.95,
    ) -> "MissionSummary":
        """The whole mission at once, from one run: its reliability, its
        reliability over time, each phase's part in its failures, and the
        blocks that drove them.

        Exact where the mission is (no block on standby, or every life
        with a constant rate), else from one
        simulation of ``mc_samples`` missions, which every value is read
        from (the drivers from the same missions played again with each
        block held, see
        [`failure_drivers`][repyability.PhasedMission.failure_drivers]).

        Parameters
        ----------
        times : array_like, optional
            The times for the reliability over time, from 0 to the
            duration; by default 20 steps through each phase, every phase
            boundary included.
        method : str, optional
            ``"exact"`` or ``"simulate"``; by default exact unless a
            block is on standby and a life has no constant rate.
        mc_samples : int, optional
            The number of simulated missions, by default 10_000 (used only
            when simulated).
        seed : int, optional
            Seeds the simulation, by default None.
        confidence : float, optional
            The confidence level of the simulated reliability's interval
            and of the band about its reliability over time (two-sided),
            by default 0.95.

        Returns
        -------
        MissionSummary
            The mission's values, each phase's
            ([`MissionPhaseSummary`][repyability.MissionPhaseSummary]) and
            the drivers ([`MissionDrivers`][repyability.MissionDrivers]).

        Raises
        ------
        ValueError
            If a time is not from 0 to the duration, ``method`` is
            unknown, ``mc_samples`` or ``seed`` is given with
            ``method="exact"``, or ``mc_samples`` is less than 2.
        NotImplementedError
            With ``method="exact"``, if a block is on standby and a life
            has no constant rate (or the chain too many states), or the
            mission's decision diagram is too large.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> unit = surv.Exponential.from_params([0.01])
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
        >>> mission = PhasedMission([("out", 10.0, one), ("back", 10.0, one)])
        >>> result = mission.summary()
        >>> result.method, result.riskiest_phase
        ('exact', 'out')
        >>> round(result.phases[1].conditional_failure, 6)  # 1 - exp(-0.1)
        0.095163
        """
        starts = self._starts()
        names = [phase.name for phase in self.phases]
        count = len(names)
        if times is None:
            grid = [
                np.linspace(start, phase.end, 21)
                for start, phase in zip(starts, self.phases)
            ]
            grid_times = np.unique(np.concatenate(grid))
        else:
            grid_times = np.ravel(self._times(times, "times"))
        method, reason = self._choose(method, mc_samples, seed, "summary")
        takeovers: List[Dict[Hashable, float]] = [{} for _ in names]
        interval = None
        n_samples = None
        band: Tuple[Optional[np.ndarray], Optional[np.ndarray]] = (None, None)
        if method == "simulate":
            montecarlo.check_confidence(confidence)
            n_samples = 10_000 if mc_samples is None else mc_samples
            runs = self._played(n_samples, seed)
            plain = runs[0]
            succeeded = (plain.phase == count).astype(float)
            success = float(succeeded.mean())
            failure = 1.0 - success
            error = montecarlo.standard_error(succeeded, False)
            half = montecarlo.z_value(confidence) * error
            interval = ConfidenceInterval(
                estimate=success,
                lower=max(success - half, 0.0),
                upper=min(success + half, 1.0),
                confidence=confidence,
                standard_error=error,
                n_samples=n_samples,
                method="simulated",
            )
            failing = [float(np.mean(plain.phase == j)) for j in range(count)]
            through = [float(np.mean(plain.phase > j)) for j in range(count)]
            curve = np.mean(plain.time[:, None] > grid_times[None, :], axis=0)
            band = wilson_band(
                curve, n_samples, montecarlo.z_value(confidence)
            )
            for (j, node), started in plain.started.items():
                takeovers[j][node] = float(started.mean())
            drivers = self._drivers(runs)
        else:
            success, failure = self._exact(count)
            failing = self._phase_failures()
            through = [self._exact(j + 1)[0] for j in range(count)]
            curve = self._exact_over_time(grid_times)
            drivers = self._drivers(None)
            if self._chained():
                takeovers = list(self._chain_values().takeovers)
        phases = []
        reached = 1.0
        given = (
            self._init_args["phases"]
            if "rbd" in self._init_args
            else self._settings
        )
        for j, (phase, setting) in enumerate(zip(self.phases, given)):
            phases.append(
                MissionPhaseSummary(
                    name=phase.name,
                    start=starts[j],
                    end=phase.end,
                    failure_probability=failing[j],
                    share=failing[j] / failure if failure > 0 else math.nan,
                    conditional_failure=(
                        failing[j] / reached if reached > 0 else math.nan
                    ),
                    reliability_at_end=through[j],
                    settings=settings_to_dict(setting),
                    takeovers=takeovers[j],
                    top_driver=drivers.top(phase.name),
                )
            )
            reached = through[j]
        riskiest = names[int(np.argmax(failing))] if max(failing) > 0 else None
        return MissionSummary(
            method="simulated" if method == "simulate" else "exact",
            reason=reason,
            duration=self.duration,
            reliability=success,
            unreliability=failure,
            interval=interval,
            times=grid_times,
            reliability_over_time=np.asarray(curve, dtype=float),
            phases=phases,
            drivers=drivers,
            riskiest_phase=riskiest,
            n_samples=n_samples,
            lower=band[0],
            upper=band[1],
        )

    def compare(
        self,
        other: "PhasedMission",
        mc_samples: int = 100_000,
        seed=None,
        *,
        confidence: float = 0.95,
        method: Optional[str] = None,
    ) -> ConfidenceInterval:
        """How much more (or less) likely this mission is to succeed than
        ``other``: exactly where ``reliability`` works out both, and
        otherwise by simulation with common random numbers, as
        [`NonRepairableRBD.compare`][repyability.NonRepairableRBD.compare]
        compares two diagrams.

        Simulated, both missions are played ``mc_samples`` times, a
        component of the same name in both drawing the same random
        numbers for its life (the same quantile of its own model), and a
        block on standby the same for whether it starts in a phase of the
        same number, so the differences come from how the missions
        differ, not from chance. ``reliability_interval`` draws as it did.

        Parameters
        ----------
        other : PhasedMission
            The mission to compare with.
        mc_samples : int, optional
            Simulated, the number of missions of each, by default 100_000.
        seed : int, optional
            Simulated, the seed, by default None.
        confidence : float, optional
            The confidence level of the interval, by default 0.95.
        method : str, optional
            None (the default): exact where both reliabilities are, else
            simulated. ``"exact"``: refused where one is not exact.
            ``"simulate"``: simulated whatever.

        Returns
        -------
        ConfidenceInterval
            This mission's reliability minus ``other``'s: exact
            (``method="exact"``, with no error), or the mean of the paired
            differences of success (``"simulated"``), with its standard
            error and a normal interval within ``[-1, 1]``.

        Raises
        ------
        TypeError
            If ``other`` is not a ``PhasedMission``.
        ValueError
            If ``mc_samples``, ``confidence`` or ``method`` is not valid.
        NotImplementedError
            Simulated, if a block's life cannot be drawn from uniforms;
            with ``method="exact"``, as ``reliability`` refuses.

        Examples
        --------
        The way back cut from 10 hours to 5, for a unit failing at 0.01 an
        hour: ``exp(-0.15) - exp(-0.2)``, about 0.042.

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> unit = surv.Exponential.from_params([0.01])
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
        >>> long = PhasedMission([("out", 10.0, one), ("back", 10.0, one)])
        >>> short = PhasedMission([("out", 10.0, one), ("back", 5.0, one)])
        >>> gain = short.compare(long)
        >>> round(gain.estimate, 4), gain.method
        (0.042, 'exact')
        """
        from repyability.rbd import _paired

        _paired.check(method, mc_samples, confidence)
        _paired.same_kind(
            self, other, "a mission compares with another mission"
        )
        if method != "simulate":
            try:
                exact = float(self.reliability() - other.reliability())
            except NotImplementedError:
                if method == "exact":
                    raise
            else:
                return _paired.exact(exact, confidence)
        key = _paired.key(seed)
        count = (len(self.phases), len(other.phases))
        ours = _mission_runs.keyed(self, mc_samples, key).phase == count[0]
        theirs = _mission_runs.keyed(other, mc_samples, key).phase == count[1]
        return _paired.simulated(
            ours.astype(float) - theirs.astype(float), confidence, clip=1.0
        )

    # ------------------------------------------------------------------
    # Uncertain lives
    # ------------------------------------------------------------------

    def sf_uncertainty(
        self,
        x=None,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
    ) -> UncertaintyResult:
        """How sure the mission's reliability is: its range over plausible
        lives of the blocks (parameter uncertainty).

        A block's life is estimated from data, so its parameters are
        uncertain: *epistemic* uncertainty, about what the life is, as
        opposed to the chance of failing that it describes. Each of the
        ``n_draws`` draws gives every uncertain block a plausible life
        (and a repaired one a plausible repair time) for the whole
        mission, whose reliability is then worked out exactly, as
        ``reliability`` works it out. The spread of the draws, and its
        percentiles (``interval``), say how well the reliability is
        known.

        ``uncertainty`` maps an input to its uncertainty, as for a
        repairable diagram. An input is a block; a tuple of blocks of one
        population, holding one model, which each draw gives them alike;
        a common-cause group (the [`CCFGroup`][repyability.CCFGroup]
        itself, for its model); or ``(block, phase)``, for the model a
        phase gives a block of its own (``BlockSetting``'s ``model``).
        Its uncertainty is

        - ``"fit"``: each of its models that is a surpyval fit is drawn
          from the fit's parameter covariance, or from a Bayesian fit's
          posterior, as
          [`NonRepairableRBD.sf_uncertainty`][repyability.NonRepairableRBD.sf_uncertainty]
          describes;
        - ``{parameter: distribution}`` over its life's parameters, or a
          list of lives (refits to resampled data, say), drawn with
          replacement;
        - ``{"reliability": ..., "repairability": ...}``: one of these for
          a repaired block's life, its repair, or both.

        See the [phased missions guide](../guide/phased-missions.md).

        Parameters
        ----------
        x : float or array_like, optional
            Mission times, from 0 to the duration, for the range of
            ``reliability_over_time`` at each. By default the whole
            mission.
        uncertainty : dict, optional
            ``{block, tuple of blocks, (block, phase) or CCFGroup:
            uncertainty}`` (see above); the others keep their models. By
            default, every model that is a surpyval fit is drawn as
            ``"fit"``, once for all the blocks that hold it, and for a
            common-cause group's members together.
        n_draws : int, optional
            The number of draws, by default 1000.
        seed : int, optional
            Seed for the draws, for reproducible results.
        sampling : str, optional
            ``"random"`` (the default) draws with pseudo-random numbers;
            ``"sobol"`` from the points of a scrambled Sobol sequence,
            which cover the parameters more evenly and shrink the error of
            the summaries for the same number of draws.

        Returns
        -------
        UncertaintyResult
            The reliability of every draw (``samples``), the ``nominal``
            value with the blocks' own models, summaries (``mean``,
            ``median``, ``std``, ``percentile``, ``interval``), and what
            the band is (``band``: a confidence band from fits, a credible
            one from Bayesian fits, or mixed).

        Raises
        ------
        ValueError
            If a time is not from 0 to the duration; if ``uncertainty``
            names an unknown block, or one twice, blocks of a population
            with different models, or a common-cause group's members
            apart; if none is given and no model is a fit
            (``routes.Refused``); if a model's uncertainty cannot be
            drawn; or if ``n_draws`` or ``sampling`` is invalid.
        NotImplementedError
            If the mission's reliability is only simulated (a block on
            standby or repaired whose life is not exponential, say), or
            its decision diagram is too large.

        Examples
        --------
        One unit fitted to 40 failures at a mean life of 100 h, flown out
        and back: ``R = exp(-20 rate)``, the rate known to ``1 /
        sqrt(40)`` of itself on a log scale.

        >>> import numpy as np
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> lives = -np.log(1 - (np.arange(40) + 0.5) / 40)
        >>> unit = surv.Exponential.fit(100 * lives / lives.mean())
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
        >>> mission = PhasedMission([("out", 10.0, one), ("back", 10.0, one)])
        >>> result = mission.sf_uncertainty(sampling="sobol", seed=0)
        >>> round(result.nominal, 4), result.band
        (0.8187, 'confidence')
        >>> [round(end, 2) for end in result.interval(0.9)]
        [0.77, 0.86]
        >>> rates = 0.01 * np.exp(np.array([1.645, -1.645]) / 40**0.5)
        >>> np.round(np.exp(-20 * rates), 2).tolist()  # in closed form
        [0.77, 0.86]
        """
        return _mission_uncertainty.mission_range(
            self, "sf", x, uncertainty, n_draws, seed, sampling
        )

    def phase_failure_probabilities_uncertainty(
        self,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
    ) -> Dict[Hashable, UncertaintyResult]:
        """How sure each phase's part of the mission's failures is: the
        range of the probability that the mission fails in each phase
        (``phase_failure_probabilities``) over plausible lives of the
        blocks, drawn as
        [`sf_uncertainty`][repyability.PhasedMission.sf_uncertainty] draws
        them (the same draws, for the same seed).

        Parameters
        ----------
        uncertainty : dict, optional
            As for ``sf_uncertainty``.
        n_draws : int, optional
            As for ``sf_uncertainty``.
        seed : int, optional
            As for ``sf_uncertainty``.
        sampling : str, optional
            As for ``sf_uncertainty``.

        Returns
        -------
        dict
            ``{phase name: UncertaintyResult}``, in order. A draw's
            values add up to its mission's unreliability.

        Raises
        ------
        ValueError
            As for ``sf_uncertainty``.
        NotImplementedError
            As for ``sf_uncertainty``.

        Examples
        --------
        A unit fitted to 40 failures at a mean life of 100 h, for two
        phases of 10 h: the second fails the mission a little less often,
        having to be reached.

        >>> import numpy as np
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> lives = -np.log(1 - (np.arange(40) + 0.5) / 40)
        >>> unit = surv.Exponential.fit(100 * lives / lives.mean())
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
        >>> mission = PhasedMission([("out", 10.0, one), ("back", 10.0, one)])
        >>> ranges = mission.phase_failure_probabilities_uncertainty(
        ...     sampling="sobol", seed=0
        ... )
        >>> {name: round(r.nominal, 3) for name, r in ranges.items()}
        {'out': 0.095, 'back': 0.086}
        >>> [round(end, 2) for end in ranges["out"].interval(0.9)]
        [0.07, 0.12]
        """
        whole = _mission_uncertainty.mission_range(
            self,
            "phase_failure_probabilities",
            None,
            uncertainty,
            n_draws,
            seed,
            sampling,
        )
        return {
            phase.name: stamp_unit(
                UncertaintyResult(
                    whole.samples[:, j],
                    float(whole.nominal[j]),
                    n_draws,
                    whole.band,
                ),
                self.unit,
            )
            for j, phase in enumerate(self.phases)
        }

    def bx_life_uncertainty(
        self,
        x,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
    ) -> UncertaintyResult:
        """How sure the time by which ``x`` percent of missions have
        failed is: the range of ``bx_life`` over plausible lives of the
        blocks, drawn as
        [`sf_uncertainty`][repyability.PhasedMission.sf_uncertainty] draws
        them.

        Parameters
        ----------
        x : float or array_like
            The percentage failed (10 for the B10 life, not a fraction),
            in (0, 100), or several.
        uncertainty : dict, optional
            As for ``sf_uncertainty``.
        n_draws : int, optional
            As for ``sf_uncertainty``.
        seed : int, optional
            As for ``sf_uncertainty``.
        sampling : str, optional
            As for ``sf_uncertainty``.

        Returns
        -------
        UncertaintyResult
            The mission time by which ``x`` percent have failed in every
            draw: ``inf`` in a draw of which fewer ever fail.

        Raises
        ------
        ValueError
            As for ``sf_uncertainty``, or as ``bx_life`` refuses the
            mission itself.
        NotImplementedError
            As for ``sf_uncertainty``.

        Examples
        --------
        One unit fitted to 40 failures at a mean life of 100 h, flown out
        and back: ``R(t) = exp(-rate t)``, so the B10 life is ``-ln(0.9) /
        rate``.

        >>> import numpy as np
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> lives = -np.log(1 - (np.arange(40) + 0.5) / 40)
        >>> unit = surv.Exponential.fit(100 * lives / lives.mean())
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
        >>> mission = PhasedMission([("out", 10.0, one), ("back", 10.0, one)])
        >>> b10 = mission.bx_life_uncertainty(10, sampling="sobol", seed=0)
        >>> round(b10.nominal, 1)
        10.5
        >>> [round(end) for end in b10.interval(0.9)]
        [8, 14]
        """
        if x is None:
            raise ValueError(
                "x is required: the percentage failed (10 for the B10 life)."
            )
        return _mission_uncertainty.mission_range(
            self, "bx_life", x, uncertainty, n_draws, seed, sampling
        )

    def mean_time_to_failure_uncertainty(
        self,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
    ) -> UncertaintyResult:
        """How sure the mean time to failure of the missions that fail
        is: the range of ``mean_time_to_failure`` over plausible lives of
        the blocks, drawn as
        [`sf_uncertainty`][repyability.PhasedMission.sf_uncertainty] draws
        them.

        Parameters
        ----------
        uncertainty : dict, optional
            As for ``sf_uncertainty``.
        n_draws : int, optional
            As for ``sf_uncertainty``.
        seed : int, optional
            As for ``sf_uncertainty``.
        sampling : str, optional
            As for ``sf_uncertainty``.

        Returns
        -------
        UncertaintyResult
            The mean time to failure of every draw's missions that fail:
            ``nan`` for a draw that cannot fail, which the summaries leave
            out (``undefined`` counts them).

        Raises
        ------
        ValueError
            As for ``sf_uncertainty``, or if the mission itself cannot
            fail.
        NotImplementedError
            As for ``sf_uncertainty``.

        Examples
        --------
        A unit that wears out, fitted to 40 failures at 30 hours or so,
        flown for 20: the missions that fail do so late, the later the
        steeper its wear.

        >>> import numpy as np
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> unit = surv.Weibull.fit(
        ...     30 * (-np.log(1 - (np.arange(40) + 0.5) / 40)) ** 0.5
        ... )
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
        >>> mission = PhasedMission([("out", 10.0, one), ("back", 10.0, one)])
        >>> mean = mission.mean_time_to_failure_uncertainty(
        ...     sampling="sobol", seed=0
        ... )
        >>> round(mean.nominal, 1)
        12.8
        >>> [round(end, 1) for end in mean.interval(0.9)]
        [11.7, 13.9]
        """
        return _mission_uncertainty.mission_range(
            self,
            "mean_time_to_failure",
            None,
            uncertainty,
            n_draws,
            seed,
            sampling,
        )

    def expected_mission_time_uncertainty(
        self,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
    ) -> UncertaintyResult:
        """How sure the expected time the mission runs, to its failure or
        its end, is: the range of ``expected_mission_time`` over plausible
        lives of the blocks, drawn as
        [`sf_uncertainty`][repyability.PhasedMission.sf_uncertainty] draws
        them.

        Parameters
        ----------
        uncertainty : dict, optional
            As for ``sf_uncertainty``.
        n_draws : int, optional
            As for ``sf_uncertainty``.
        seed : int, optional
            As for ``sf_uncertainty``.
        sampling : str, optional
            As for ``sf_uncertainty``.

        Returns
        -------
        UncertaintyResult
            The expected mission time of every draw.

        Raises
        ------
        ValueError
            As for ``sf_uncertainty``.
        NotImplementedError
            As for ``sf_uncertainty``.

        Examples
        --------
        One unit fitted to 40 failures at a mean life of 100 h, for 20 h:
        ``(1 - exp(-20 rate)) / rate``.

        >>> import numpy as np
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> lives = -np.log(1 - (np.arange(40) + 0.5) / 40)
        >>> unit = surv.Exponential.fit(100 * lives / lives.mean())
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
        >>> mission = PhasedMission([("out", 10.0, one), ("back", 10.0, one)])
        >>> time = mission.expected_mission_time_uncertainty(
        ...     sampling="sobol", seed=0
        ... )
        >>> round(time.nominal, 1)
        18.1
        >>> [round(end, 1) for end in time.interval(0.9)]
        [17.6, 18.5]
        """
        return _mission_uncertainty.mission_range(
            self,
            "expected_mission_time",
            None,
            uncertainty,
            n_draws,
            seed,
            sampling,
        )

    def uncertainty_importance(
        self,
        x=None,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        of: str = "sf",
        method: str = "delta",
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
        rel_step: Optional[float] = None,
    ) -> UncertaintyImportance:
        """Whose uncertain life makes the mission's reliability uncertain:
        each uncertain input's share of its variance over the lives'
        uncertainty, the inputs as for
        [`sf_uncertainty`][repyability.PhasedMission.sf_uncertainty].

        In the guide's Greeks it is *vega* (see [Sensitivities: the
        Greeks](../guide/greeks.md)): the block with the largest share is
        the one whose data would narrow the range the most.

        ``method="delta"`` (the default) linearises the quantity in the
        inputs' parameters: ``Var(Q) ~ sum_k g_k^T Sigma_k g_k``, ``g_k``
        its derivatives in input ``k``'s parameters (the levers of
        ``parameter_sensitivity``, a population's summed over its blocks,
        which move together) and ``Sigma_k`` their covariance (a fit's
        ``covariance()``, or the variances of the distributions given).
        The inputs are independent, so the shares add up to 1. A list of
        lives has no parameters to move, a Bayesian fit no one value of
        them, and a regression's coefficients and a phase's own model of a
        block are no levers: they need ``method="sobol"``. So does a B-life
        that sits on a phase's start (see ``bx_life``): a small change of
        the lives does not move it, so by the delta method it has no
        variance, and its shares are ``nan``.

        ``method="sobol"`` draws the inputs as ``sf_uncertainty`` does and
        estimates the first-order and total Sobol indices (Jansen's
        estimators) from ``n_draws`` draws of two independent sets and one
        more set for each input, ``n_draws * (inputs + 2)`` missions in
        all, at the cost of sampling error, which ``sampling="sobol"``
        shrinks.

        Parameters
        ----------
        x : float or array_like, optional
            For ``of="sf"``, mission times (by default the whole mission);
            for ``"bx_life"``, the percentage failed; none for the means.
        uncertainty : dict, optional
            As for ``sf_uncertainty``.
        of : str, optional
            The quantity: ``"sf"`` (the default), ``"bx_life"``,
            ``"mean_time_to_failure"`` or ``"expected_mission_time"``.
        method : str, optional
            ``"delta"`` (the default) or ``"sobol"``.
        n_draws : int, optional
            With ``method="sobol"``, the draws of each set, by default
            1000.
        seed : int, optional
            With ``method="sobol"``, the seed of the draws.
        sampling : str, optional
            With ``method="sobol"``, ``"random"`` (the default) or
            ``"sobol"``, as for ``sf_uncertainty``.
        rel_step : float, optional
            With ``method="delta"``, the levers' first step, as for
            ``parameter_sensitivity``.

        Returns
        -------
        UncertaintyImportance
            The ``method``, the quantity's ``variance``, and each input's
            ``first_order`` and ``total`` shares, by the key it was given
            under: floats, or arrays for an array ``x``.

        Raises
        ------
        ValueError
            For an unknown ``of`` or ``method``, an ``x`` the quantity
            does not take, an input the delta method cannot move, or as
            ``sf_uncertainty`` and the quantity's own method do.
        NotImplementedError
            As for ``sf_uncertainty``.

        Examples
        --------
        A pump fitted to 10 failures in series with a valve fitted to 40
        of the same life: each variance of a rate is the rate squared over
        the number of failures, so the pump makes four fifths of it.

        >>> import numpy as np
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> def fitted(n):
        ...     u = (np.arange(n) + 0.5) / n
        ...     life = -np.log(1 - u)
        ...     return surv.Exponential.fit(100 * life / life.mean())
        >>> line = NonRepairableRBD(
        ...     [("s", "pump"), ("pump", "valve"), ("valve", "t")],
        ...     {"pump": fitted(10), "valve": fitted(40)},
        ... )
        >>> mission = PhasedMission([("out", 5.0, line), ("back", 5.0, line)])
        >>> parts = mission.uncertainty_importance()
        >>> {n: round(s, 3) for n, s in parts.first_order.items()}
        {'pump': 0.8, 'valve': 0.2}
        """
        return _mission_uncertainty.uncertainty_importance(
            self,
            x,
            uncertainty,
            of=of,
            method=method,
            n_draws=n_draws,
            seed=seed,
            sampling=sampling,
            rel_step=rel_step,
        )

    # ------------------------------------------------------------------
    # Levers
    # ------------------------------------------------------------------

    @classmethod
    def _from_args(cls, args: Dict[str, Any]) -> "PhasedMission":
        """The mission built from its constructor's arguments (see
        ``_init_args``): ``from_diagram``'s, with the diagram under
        ``"rbd"``, or the constructor's own."""
        groups, repairs = args.get("ccf_groups"), args.get("repairability")
        if "rbd" in args:
            return cls.from_diagram(
                args["rbd"], args["phases"], groups, repairs
            )
        return cls(args["phases"], groups, repairs)

    def _args_with(
        self,
        specs: Mapping[Hashable, Mapping[str, Any]],
        ccf_groups: Optional[list] = None,
    ) -> Dict[str, Any]:
        """This mission's arguments (see ``_init_args``) with some of its
        models replaced. ``specs`` holds, by block, its new life
        (``"reliability"``), for every phase's diagram that uses it (or
        the one diagram of a mission drawn so), its new repair
        (``"repairability"``), or both; and by ``(block, phase)``, the new
        model the phase gives the block (``"reliability"``).
        ``ccf_groups``: the common-cause groups, where they change."""
        args = dict(self._init_args)
        if ccf_groups is not None:
            args["ccf_groups"] = ccf_groups
        lives: Dict[Hashable, Any] = {}
        repairs: Dict[Hashable, Any] = {}
        in_phase: Dict[Hashable, Any] = {}
        for name, spec in specs.items():
            if "repairability" in spec:
                repairs[name] = spec["repairability"]
            if "reliability" in spec:
                kept = lives if name in self._given else in_phase
                kept[name] = spec["reliability"]
        if repairs:
            args["repairability"] = {**args["repairability"], **repairs}
        if "rbd" not in args:
            made = {id(r): r._with_lives(lives) for *_, r in args["phases"]}
            args["phases"] = [
                (name, duration, made[id(rbd)])
                for name, duration, rbd in args["phases"]
            ]
            return args

        def seen(phase: MissionPhase) -> MissionPhase:
            own = {
                node: dataclasses.replace(
                    setting, model=in_phase[node, phase.name]
                )
                for node, setting in phase.blocks.items()
                if (node, phase.name) in in_phase
            }
            if not own:
                return phase
            return dataclasses.replace(phase, blocks={**phase.blocks, **own})

        args["rbd"] = args["rbd"]._with_lives(lives)
        args["phases"] = [seen(phase) for phase in args["phases"]]
        return args

    def _rebuilt(self, args: Dict[str, Any]) -> "PhasedMission":
        """This mission built again from ``args``, its arguments with some
        of the lives, repairs, groups' models or durations changed, for an
        analysis that drops it: while its components are this one's (a
        shared cause may come or go with its share), so is its structure,
        and with it the phases' decision diagrams."""
        made = self._from_args(args)
        if list(made.components) == list(self.components):
            made._plans = self._plans
        return made

    def parameter_sensitivity(
        self, rel_step: Optional[float] = None
    ) -> Dict[Hashable, Dict[str, float]]:
        """The sensitivity of the mission's reliability to each lever: each
        component's model's parameters, by surpyval's names, and each
        phase's duration.

        Each is a derivative of the mission's exact reliability in the
        lever, as [`with_levers`][repyability.PhasedMission.with_levers]
        moves it: a component's model in every phase that uses it, a
        phase's duration moving the later phases with it. For a component's
        it is how far its chance of having failed by each phase's end moves,
        times how much worse the mission does for its failing in that phase
        rather than later. What moves is differenced over smaller and
        smaller changes of the lever, to no change, until the slopes agree
        to 0.1% or better (one-sided at the end of the lever's range); where
        they do not, it is nan, with a warning. For blocks on standby or
        repaired, for common-cause groups and for a duration the mission's
        own unreliability is, or its reliability where that is the smaller.
        A block's model of a phase's own (a ``BlockSetting``'s ``model``) is
        not a lever. ``levers()`` lists them, with their values and ranges.

        In the guide's Greeks it is the levers' *deltas* (see
        [Sensitivities: the Greeks](../guide/greeks.md)).

        Parameters
        ----------
        rel_step : float, optional
            The first and largest change of each lever, as a share of its
            size (its value; 1 for the log of a time; for a phase of no
            duration the mission's, and for any other at 0 the end of its
            range, or 1), by default 0.01. The slopes do not turn on it.

        Returns
        -------
        dict
            ``{component: {parameter: derivative}}``, and the phases'
            durations under ``None``, as ``{"phase.<name>.duration":
            derivative}``.

        Raises
        ------
        ValueError
            If ``rel_step`` is not a number in ``(0, 0.5)``.
        NotImplementedError
            As ``reliability`` refuses, or, with blocks on standby whose
            Markov chain cannot be worked out, naming ``failure_drivers``.

        Examples
        --------
        One exponential unit for 10 hours then 10 more: ``R = exp(-20
        rate)``, so ``dR/d rate = -20 exp(-0.2)``, and each phase's
        duration moves it by ``-0.01 exp(-0.2)``.

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> unit = surv.Exponential.from_params([0.01])
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
        >>> mission = PhasedMission([("out", 10.0, one), ("back", 10.0, one)])
        >>> sens = mission.parameter_sensitivity()
        >>> round(sens["a"]["failure_rate"], 4)
        -16.3746
        >>> round(sens[None]["phase.back.duration"], 6)
        -0.008187
        """
        from repyability.rbd import _sensitivity, _slopes

        self._require_measures("parameter sensitivities")
        first = _slopes.first_step(rel_step)
        apart = not self._chained()
        # What a phase of no duration is measured by.
        lasts = sum(phase.duration for phase in self.phases)

        def whole(mission) -> Tuple[np.ndarray, np.ndarray]:
            success, failure = mission._exact(len(mission.phases))
            return np.array([success]), np.array([failure])

        def slope(of, lever) -> np.ndarray:
            """How ``of(mission)[0]`` moves with the ``lever``, ``of``
            giving probabilities and what each is short of 1, the smaller
            of which is differenced."""
            works, fails = of(self)
            rare = fails <= works

            def at(value):
                try:
                    works, fails = of(self._rebuilt(lever.build(value)))
                except (ValueError, TypeError):
                    return None
                return np.where(rare, fails, works)

            base = np.where(rare, fails, works)
            found = _sensitivity._change(at, lever, base, first, lasts or 1.0)
            return np.where(rare, -found, found)

        gains: Dict[Hashable, np.ndarray] = {}
        out: Dict[Hashable, Dict[str, float]] = {}
        for lever in _sensitivity._mission_levers(self):
            node = lever.node
            if apart and node is not None:
                if node not in gains:
                    gains[node] = self._gains(node)
                each = slope(lambda m, node=node: m._at_ends()[node], lever)
                parts = np.where(gains[node] == 0, 0.0, gains[node] * each)
                change = float(parts.sum())
            else:
                change = float(slope(whole, lever)[0])
            out.setdefault(lever.key, {})[lever.name] = change
        _slopes.warn_undefined(out)
        return out

    def _gains(self, node: Hashable) -> np.ndarray:
        """For each phase, how much better the mission does with component
        ``node`` lasting past its end than failing in it: its reliability
        with it failing in the next phase (never, after the last) less that
        with it failing in this one. The reliability is linear in the
        chances of each, so it moves by this as the chance that ``node``
        lasts past the phase's end does. Each is taken from the
        probabilities of failing where the mission's own is the smaller."""
        count = len(self.phases)
        plan = self._plan(count)
        p, q = self._segments()
        success, failure = _outcomes(plan, p, q)
        first = list(self.components).index(node) * count
        lasts = np.arange(count + 1)  # how many phases it gets through
        works = {name: np.full(count + 1, value) for name, value in p.items()}
        fails = {name: np.full(count + 1, value) for name, value in q.items()}
        for k in range(count):
            works[first + k] = np.where(lasts > k, 1.0, 0.0)
            fails[first + k] = np.where(lasts > k, 0.0, 1.0)
        succeeds, falls = (
            np.broadcast_to(value, (count + 1,))
            for value in _replayed(plan, works, fails)
        )
        return -np.diff(falls) if failure <= success else np.diff(succeeds)

    def levers(self) -> List["Lever"]:
        """The levers ``parameter_sensitivity`` moves, in the order it
        reports them: each component's model's parameters, by surpyval's
        names (a regression block's covariates), then each phase's
        duration, under ``None`` as ``"phase.<name>.duration"``; each a
        [`Lever`][repyability.Lever] with its value and range, as a
        diagram's ``levers()`` lists them. Nothing is worked out;
        [`with_levers`][repyability.PhasedMission.with_levers] sets them.

        Returns
        -------
        list of Lever
            The levers, in ``parameter_sensitivity``'s order.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> unit = surv.Weibull.from_params([100, 2])
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
        >>> mission = PhasedMission([("out", 10.0, one), ("back", 5.0, one)])
        >>> for lever in mission.levers():
        ...     print(lever.key, lever.name, lever.value)
        a alpha 100.0
        a beta 2.0
        None phase.out.duration 10.0
        None phase.back.duration 5.0
        """
        from repyability.rbd import _sensitivity

        return _sensitivity.public_levers(self)

    def with_levers(self, values) -> "PhasedMission":
        """A copy of this mission with levers at new values: a component's
        model rebuilt with the parameter changed, in every phase's diagram
        that uses it, or a phase's duration. ``levers()`` lists them.

        Parameters
        ----------
        values : dict
            Each lever's new value, by its [`Lever`][repyability.Lever]
            (from ``levers()``) or by its ``(key, name)``, as
            ``parameter_sensitivity`` reports it.

        Returns
        -------
        PhasedMission
            The new mission, built as this one was with the levers moved;
            this one is unchanged.

        Raises
        ------
        ValueError
            For a lever the mission does not have (with the closest name),
            or a value its model or the mission refuses (one outside the
            lever's ``bounds``).
        TypeError
            If ``values`` is not a dict, a lever is neither a ``Lever``
            nor a ``(key, name)``, or a value is not a number.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> unit = surv.Exponential.from_params([0.01])
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
        >>> mission = PhasedMission([("out", 10.0, one), ("back", 10.0, one)])
        >>> shorter = mission.with_levers({(None, "phase.back.duration"): 5.0})
        >>> shorter.duration
        15.0
        """
        from repyability.rbd import _sensitivity

        return _sensitivity.with_levers(self, values)

    # ------------------------------------------------------------------
    # Saving
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """The mission as a JSON-friendly dict (see ``from_dict``), as a
        diagram saves itself (see [`RBD.to_dict`][repyability.RBD.to_dict]).

        A mission built from a diagram per phase saves each phase's name,
        duration and diagram (``NonRepairableRBD.to_dict``); one drawn as
        one diagram (``from_diagram``) saves the diagram once, and each
        phase's name, duration, blocks' settings (their states,
        covariates, models, start probabilities and dormancy), vote counts
        and the demands on its blocks.

        Returns
        -------
        dict
            The ``repyability_version`` that wrote it, the ``type``
            (``"PhasedMission"``), the ``phases``, for a mission drawn
            as one diagram the ``rbd``, and the ``ccf_groups`` and the
            ``repairability`` if it has any.

        Raises
        ------
        NotImplementedError
            If a model cannot be serialised: one that is not surpyval's
            (nor a RePyability node model).

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> unit = surv.Weibull.from_params([100, 2])
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
        >>> mission = PhasedMission([("out", 10.0, one), ("back", 5.0, one)])
        >>> d = mission.to_dict()
        >>> d["type"], [phase["duration"] for phase in d["phases"]]
        ('PhasedMission', [10.0, 5.0])
        """
        out: Dict[str, Any] = {
            "repyability_version": __version__,
            "type": "PhasedMission",
        }
        from repyability.rbd.serialisation import (
            _ccf_to_list,
            serialise_model,
        )

        if self.ccf_groups:
            out["ccf_groups"] = _ccf_to_list(self.ccf_groups)
        if self.repairability:
            out["repairability"] = [
                {"node": node, "model": serialise_model(model)}
                for node, model in self.repairability.items()
            ]
        if "rbd" not in self._init_args:
            # The diagrams as given: a group's causes are written into
            # them again when the mission is rebuilt.
            out["phases"] = [
                {
                    "name": name,
                    "duration": float(duration),
                    "rbd": rbd.to_dict(),
                }
                for name, duration, rbd in self._init_args["phases"]
            ]
            return out
        out["rbd"] = self._init_args["rbd"].to_dict()
        out["phases"] = [
            {
                "name": setting.name,
                "duration": setting.duration,
                "blocks": [
                    {
                        "node": node,
                        "setting": setting_to_dict(given, saving=True),
                    }
                    for node, given in setting.blocks.items()
                ],
                "k": [
                    {"node": node, "k": count}
                    for node, count in setting.k.items()
                ],
                **(
                    {
                        "demands": [
                            {"node": node, "demands": count}
                            for node, count in setting.demands.items()
                        ]
                    }
                    if setting.demands
                    else {}
                ),
            }
            for setting in self._init_args["phases"]
        ]
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "PhasedMission":
        """Rebuild a mission from ``to_dict``'s output, by calling the
        constructor (or ``from_diagram``) again, so it is checked again.
        Tuple names, which JSON turns into lists, are turned back.

        Parameters
        ----------
        d : dict
            As ``to_dict`` returns (possibly after a JSON round trip).

        Returns
        -------
        PhasedMission
            The mission.

        Raises
        ------
        ValueError
            If ``d`` is not a mission's dict, a model kind is unknown, or
            the constructor rejects the stored inputs.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> unit = surv.Weibull.from_params([100, 2])
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
        >>> mission = PhasedMission([("out", 10.0, one), ("back", 5.0, one)])
        >>> again = PhasedMission.from_dict(mission.to_dict())
        >>> again.reliability() == mission.reliability()
        True
        """
        from repyability.rbd.non_repairable_rbd import NonRepairableRBD
        from repyability.rbd.serialisation import (
            _ccf_from_list,
            _node_name,
            deserialise_model,
        )

        kind = d.get("type") if isinstance(d, Mapping) else None
        if kind != "PhasedMission":
            raise ValueError(
                "PhasedMission.from_dict takes a mission's to_dict() "
                f'document, whose "type" is "PhasedMission", got {kind!r}.'
            )
        repairs = {
            _node_name(entry["node"]): deserialise_model(entry["model"])
            for entry in d.get("repairability") or ()
        }
        if "rbd" not in d:
            return cls(
                [
                    (
                        _node_name(phase["name"]),
                        phase["duration"],
                        NonRepairableRBD.from_dict(phase["rbd"]),
                    )
                    for phase in d["phases"]
                ],
                ccf_groups=_ccf_from_list(d.get("ccf_groups")),
                repairability=repairs or None,
            )
        return cls.from_diagram(
            NonRepairableRBD.from_dict(d["rbd"]),
            [
                MissionPhase(
                    _node_name(phase["name"]),
                    phase["duration"],
                    blocks={
                        _node_name(entry["node"]): setting_from_dict(
                            entry["setting"]
                        )
                        for entry in phase.get("blocks") or ()
                    },
                    k={
                        _node_name(entry["node"]): entry["k"]
                        for entry in phase.get("k") or ()
                    },
                    demands={
                        _node_name(entry["node"]): entry["demands"]
                        for entry in phase.get("demands") or ()
                    },
                )
                for phase in d["phases"]
            ],
            ccf_groups=_ccf_from_list(d.get("ccf_groups")),
            repairability=repairs or None,
        )

    def to_json(self, fp=None, **json_kwargs) -> Optional[str]:
        """The mission as a JSON document (see ``to_dict``): returned, or
        written to ``fp`` (as surpyval's models' ``to_json(fp)`` writes
        them).

        Parameters
        ----------
        fp : str, os.PathLike or file, optional
            A path, or a file opened for writing, to write the document to;
            by default None: it is returned.
        **json_kwargs
            Passed to ``json.dumps``, e.g. ``indent=2``.

        Returns
        -------
        str or None
            The JSON document, or None once written to ``fp``.

        Raises
        ------
        NotImplementedError
            If a model cannot be serialised (see ``to_dict``).
        TypeError
            If a name cannot be encoded as JSON.
        """
        return write_json(json.dumps(self.to_dict(), **json_kwargs), fp)

    @classmethod
    def from_json(cls, s) -> "PhasedMission":
        """Rebuild a mission from ``to_json``'s output.

        Parameters
        ----------
        s : str, os.PathLike or file
            The JSON document: its text, a path to a file holding it, or a
            file opened for reading.

        Returns
        -------
        PhasedMission
            The mission.

        Raises
        ------
        ValueError
            If ``s`` is not valid JSON, or for the reasons given in
            ``from_dict``.
        FileNotFoundError
            If ``s`` is neither a JSON document nor the path of a file.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> unit = surv.Weibull.from_params([100, 2])
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
        >>> mission = PhasedMission([("out", 10.0, one), ("back", 5.0, one)])
        >>> round(PhasedMission.from_json(mission.to_json()).reliability(), 4)
        0.9778
        """
        return cls.from_dict(json.loads(read_json(s)))

    def analysis_routes(self) -> Dict[str, routes.AnalysisRoute]:
        """How each analysis of the mission is computed, found without
        running it: exactly, by simulation, or not at all.

        The exact analyses replay the phases' decision diagram over the
        components' segments, and refuse when it would need more than
        ``MAX_NODES`` nodes (the diagram is built, and kept for the
        analyses; the Fussell-Vesely importance's cut sets' diagram too).
        They are as exact as the components' reliabilities: a component
        whose reliability is numerical makes them numerical, and one with
        none (a ``StandbyModel`` only simulations take) makes them refuse,
        as the diagrams' routes have it. The refusal is the message the
        method would raise.

        Returns
        -------
        dict[str, AnalysisRoute]
            For each public analysis, by method name: its ``route``
            (``"exact"``, ``"numerical"``, ``"simulated"`` or
            ``"refused"``), the ``reason`` and the components that decide
            it (see [`AnalysisRoute`][repyability.AnalysisRoute]).

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PhasedMission
        >>> unit = surv.Exponential.from_params([0.01])
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
        >>> mission = PhasedMission([("out", 10.0, one), ("back", 10.0, one)])
        >>> routes = mission.analysis_routes()
        >>> routes["reliability"].route, routes["reliability_interval"].route
        ('exact', 'simulated')
        """
        r = routes
        # A component whose model has no exact or numerical reliability
        # refuses what is built on it, as the diagrams' routes have it.
        # A block's route is the worst of its models' (one per phase where
        # a phase sets its model or covariates).
        nodes = {
            n: max(
                (r.model_route(m) for m in life.models()),
                key=lambda found: r._RANK[found[0]],
            )
            for n, life in self._lives.items()
        }
        count = len(self.phases)
        repaired, standby = bool(self.repairability), bool(self._standby())
        refused = r.refusal(self._require_exact) or (
            None
            if repaired or standby
            else r.refusal(lambda: self._plan(count))
        )
        chain = (
            "A Markov chain over the blocks' states ({}), carried through "
            "the phases, "
        )
        if repaired and standby:
            how = chain.format("running, idle, failed") + (
                "the take-overs of the blocks on standby and the repaired "
                "blocks coming back in it; the mission fails at the first "
                "instant a phase's diagram is down and no idle block makes "
                "it work."
            )
        elif repaired:
            how = chain.format("running or failed") + (
                "the repaired blocks coming back in it; the mission fails at "
                "the first instant a phase's diagram is down."
            )
        elif standby:
            how = chain.format("running, idle, failed") + (
                "the take-overs of the blocks on standby in it."
            )
        else:
            how = (
                "The phases' decision diagram over the components' segments "
                "(Esary and Ziehms), replayed."
            )
        if self.ccf_groups:
            how += (
                " Each common-cause group's shared causes are components of "
                "their own, a cause's segments repeated across the members it "
                "fails."
            )
        if any(phase.demands for phase in self._settings):
            how += (
                " A block that a phase calls on is worn by its demands, "
                "spread evenly over the phase, not by the phase's time."
            )
        diagram = (
            r.refused(refused)
            if refused
            else r.with_nodes(r.EXACT, how, nodes, "reliabilities")
        )
        out = {
            name: diagram
            for name in ("reliability", "unreliability", "sf", "ff")
        }
        out["phase_failure_probabilities"] = diagram
        measures = r.refusal(
            lambda: self._require_measures("importance measures")
        )
        for name in (
            "birnbaum_importance",
            "improvement_potential",
            "risk_achievement_worth",
            "risk_reduction_worth",
            "criticality_importance",
            "differential_importance",
            "joint_importance",
        ):
            out[name] = r.refused(measures) if measures else diagram
        cuts = (
            r.refusal(lambda: self._require_exact("Fussell-Vesely importance"))
            or refused
            or r.refusal(self._cut_set_plan)
        )
        out["fussell_vesely"] = (
            r.refused(cuts)
            if cuts
            else r.with_nodes(
                r.EXACT,
                "The mission's minimal cut sets, their occurrence a "
                "decision diagram over the components' segments.",
                nodes,
                "reliabilities",
            )
        )
        at_once = r.refusal(self._require_failures) or refused
        out["barlow_proschan_importance"] = (
            r.refused(at_once)
            if at_once
            else r.with_nodes(
                r.NUMERICAL,
                "Each component's importance to the mission as its phases "
                "run (the decision diagram's derivative by the component's "
                "segment), integrated against the component's own failures.",
                nodes,
                "reliabilities",
            )
        )
        moved = r.refusal(
            lambda: self._require_measures("parameter sensitivities")
        )
        out["parameter_sensitivity"] = (
            r.refused(moved or diagram.reason)
            if moved or diagram.route == r.REFUSED
            else r.with_nodes(
                r.NUMERICAL,
                "The slope of the mission's exact reliability in each lever, "
                "by differences. " + diagram.reason,
                nodes,
                "reliabilities",
            )
        )
        simulated = r.AnalysisRoute(
            r.SIMULATED,
            (
                "Each component's life drawn once per mission, and each "
                "repaired block's repairs and later lives as it fails and "
                "comes back."
                if repaired
                else "Each component's life drawn once per mission."
            ),
        )
        out["reliability_interval"] = simulated
        _, reason = self._choose(None, None, None, "")
        whole = (
            r.AnalysisRoute(
                r.SIMULATED,
                f"{reason} Each block's life drawn once per mission, the "
                "missions played through the phases.",
            )
            if reason
            else diagram
        )
        for name in ("reliability_over_time", "failure_drivers", "summary"):
            out[name] = whole
        by_the_chain = (
            "The unreliability over the mission's time integrated, each "
            "phase's by the exponential of the Markov chain's generator "
            "bordered by its start, "
        )
        if whole.route != r.EXACT:
            out["expected_mission_time"] = whole
        elif self._chained():
            out["expected_mission_time"] = dataclasses.replace(
                diagram,
                reason=by_the_chain
                + "taken from the mission's duration. "
                + diagram.reason,
            )
        else:
            out["expected_mission_time"] = r.with_nodes(
                r.NUMERICAL,
                "The reliability over the mission's time integrated by "
                "adaptive Gauss-Legendre quadrature. " + diagram.reason,
                nodes,
                "reliabilities",
            )

        # The lifetime measures: functions of the reliability over time,
        # refused where it is simulated.
        # Whether every model has a density of its own (else ``df``
        # differences that model's probability of failing).
        dense = not any(
            _measures.differenced(
                dict(enumerate([life.model, *life.models()]))
            )
            for life in self._lives.values()
        )

        def lifetime_refusal(what: str) -> Optional[str]:
            return r.refusal(lambda: self._require_lifetime(what))

        for name, what, how, as_exact in (
            (
                "df",
                "density",
                (
                    "The Markov chain's rate of flow into its failed states."
                    if self._chained()
                    else "The mission decision diagram's derivative by each "
                    "component's segment of the phase under way, times its "
                    "density (the Barlow-Proschan importance's parts), "
                    "summed"
                    + (
                        "."
                        if dense
                        else ", a density by differences where a model has "
                        "none."
                    )
                ),
                bool(self._chained()) or dense,
            ),
            (
                "bx_life",
                "B-life",
                "The exact reliability over the mission's time inverted: "
                "a phase's start where a step there passes the target, "
                "else by root-finding within the phase.",
                False,
            ),
            (
                "mean_time_to_failure",
                "mean time to failure",
                (
                    by_the_chain + "over the unreliability at its end."
                    if self._chained()
                    else "The unreliability over the mission's time "
                    "integrated by adaptive Gauss-Legendre quadrature, "
                    "over the unreliability at its end."
                ),
                bool(self._chained()),
            ),
        ):
            lifetime = (
                r.refused(lifetime_refusal(what) or whole.reason)
                if whole.route == r.SIMULATED
                else whole
            )
            # As exact as the mission's reliability where it is worked
            # out as it is, numerical where it is inverted or integrated.
            out[name] = (
                lifetime
                if lifetime.route == r.REFUSED
                else (
                    dataclasses.replace(
                        diagram, reason=how + " " + diagram.reason
                    )
                    if as_exact
                    else r.with_nodes(
                        r.NUMERICAL,
                        how + " " + diagram.reason,
                        nodes,
                        "reliabilities",
                    )
                )
            )
        swung = r.refusal(lambda: self._require_measures("tornado values"))
        out["tornado"] = (
            r.refused(swung or diagram.reason)
            if swung or diagram.route == r.REFUSED
            else dataclasses.replace(
                diagram,
                reason="The mission rebuilt with each lever at its low and "
                "at its high, its reliability worked out as the mission's "
                "is. " + diagram.reason,
            )
        )
        structure = r.refusal(self._require_structure) or refused
        out["structural_importance"] = (
            r.refused(structure)
            if structure
            else r.AnalysisRoute(
                r.EXACT,
                "The Birnbaum importance with each other component's phase "
                "of failure (or none) equally likely, through the mission's "
                "decision diagram; no failure model is used.",
            )
        )
        # The lives' uncertainty: each draw's mission worked out as its
        # own, so refused where that is refused or simulated.
        refused = r.refusal(lambda: _mission_uncertainty.of_mission(self))
        ranged, varied = (
            ("", "")
            if refused
            else _mission_uncertainty.route_notes(
                _mission_uncertainty.of_mission(self)
            )
        )
        for name in (
            "sf",
            "phase_failure_probabilities",
            "bx_life",
            "mean_time_to_failure",
            "expected_mission_time",
        ):
            own = r.refused(refused) if refused else out[name]
            out[f"{name}_uncertainty"] = (
                own
                if own.route == r.REFUSED
                else r.AnalysisRoute(
                    r.SIMULATED,
                    "The blocks' models drawn from their uncertainty, and "
                    f"each draw's mission's {name} worked out as its own "
                    f"({own.route})." + ranged,
                )
            )
        own = r.refused(refused) if refused else out["parameter_sensitivity"]
        out["uncertainty_importance"] = (
            own
            if own.route == r.REFUSED
            else r.AnalysisRoute(
                r.NUMERICAL,
                "The delta method: the exact reliability's slope in each "
                "uncertain parameter, with the parameters' covariance "
                "(method='sobol' estimates Sobol indices from draws "
                "instead)." + varied,
            )
        )
        replay = r.refusal(lambda: _mission_runs.replayable(self))
        if diagram.route != r.REFUSED:
            out["compare"] = dataclasses.replace(
                diagram,
                reason="The difference of the two missions' reliabilities, "
                "where the other's is worked out too; otherwise, or with "
                "method='simulate', missions of both played with common "
                "random numbers. " + diagram.reason,
            )
        else:
            out["compare"] = (
                r.refused(replay)
                if replay
                else r.AnalysisRoute(
                    r.SIMULATED,
                    "Missions of both played, a component of the same name "
                    "drawing the same random numbers in both (common random "
                    "numbers).",
                )
            )
        return with_importances(out)

    def _method(self, method: str, mc_samples, seed, name: str) -> str:
        one_of("method", method, ("exact", "simulate"))
        if method == "exact":
            simulation_options(
                f"{name}()", {"mc_samples": mc_samples, "seed": seed}
            )
        return method

    def _outcome(
        self, method: str, mc_samples, seed, name: str
    ) -> Tuple[float, float]:
        """The mission's reliability and unreliability, as ``name`` asks
        for them."""
        method = self._method(method, mc_samples, seed, name)
        if method == "simulate":
            failed = self._simulated(
                10_000 if mc_samples is None else mc_samples, seed
            )
            success = float(np.mean(failed == len(self.phases)))
            return success, 1.0 - success
        return self._exact(len(self.phases))

    def __repr__(self) -> str:
        phases = ", ".join(
            f"{phase.name!r} ({phase.duration:g})" for phase in self.phases
        )
        unit = "" if self.unit is None else f"; unit {self.unit!r}"
        return f"PhasedMission({phases}{unit})"
