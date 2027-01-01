"""Fault tree analysis: static trees exactly, NOT gates and dynamic gates.

A fault tree works down from an undesired *top event*, usually the system
failing, to its causes, through *gates*:

- an **OR** gate occurs when any of its inputs occurs;
- an **AND** gate occurs when all of its inputs occur;
- a **VOTE** gate (k-out-of-n) occurs when at least ``k`` of its ``n``
  inputs occur.

Its leaves are the *basic events*: component failures, each with a
probability of having occurred or a lifetime model. An event (or a gate) may
feed several gates: a *repeated* event, such as a power supply that several
subsystems share. A component may also be at one of several *levels* (a pump
that gives all of its flow, 60% of it or none), and a **level** gate occurs
while it is at a level or worse.

A fault tree and a reliability block diagram describe one system from
opposite sides: the tree says when the system fails, the diagram when it
works. An OR gate is a block of its inputs in series, an AND gate a block in
parallel, and a VOTE gate needing ``k`` of ``n`` failures a block needing
``n - k + 1`` of ``n`` working. So the tree is evaluated by the exact engine
behind the diagrams (see ``rbd/modular.py``): every gate below which nothing
is shared with the rest of the tree is a module with a closed form, and what
the repeated events tie together is left as a core: its binary decision
diagram, built from the gates (#171), so that the minimal path and cut sets,
which multiply with the shared events, are found from it only when asked
for. Nothing is approximated: the top event probability and the importance
measures are exact, repeated events included.

The analyses over a lifetime are the diagram's, on the tree's own
evaluation (#314): the mean time to the top event, the B-lives, the density
and hazard, the Barlow-Proschan importance and the parameter sensitivities
call the functions ``rbd/non_repairable_rbd.py`` shares with
``NonRepairableRBD``, with the tree's probabilities in place of the
diagram's; the uncertainty from fitted event models is drawn by the
diagram of the tree (``to_rbd()``, converted once), whose draws are the
events'.

A tree with NOT gates (non-coherent) is evaluated through its decision
diagram, with prime implicants for cut sets (``_ft_logic.py``); a tree
with dynamic gates (PAND, SPARE, SEQ) over time, each integrated where it
is an independent module and simulated otherwise, its static part exact
(``_ft_dynamic.py``); over repaired events, by a Markov chain or a
simulation of the events, the gates and any repair crews
(``_ft_repairs.py``). An FDEP gate is written out as OR gates before
anything else (``_without_fdep``), so a tree whose only dynamic gates are
FDEPs is a static one; and a level gate, before that, as an AND gate of its
component's steps down to the level (``_without_levels``, ``_ft_levels.py``),
so that a tree with levels is one of two-state events too.
``_ft_open_psa.py`` writes a tree as Open-PSA.
"""

import dataclasses
import functools
import json
import warnings
from typing import (
    TYPE_CHECKING,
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
from numpy.typing import ArrayLike

from repyability import _ft_levels
from repyability.rbd import _measures
from repyability.rbd._from_zero import from_zero
from repyability.rbd._importances import with_importances
from repyability.rbd._model_utils import is_repaired
from repyability.rbd._ordered_bdd import OrderedBDD
from repyability.rbd._streams import entropy_of
from repyability.rbd._units import diagram_unit
from repyability.rbd.capacity import (
    checked_distribution,
    is_distribution,
    tidy,
)
from repyability.rbd.modular import (
    KOON,
    NODE,
    PARALLEL,
    SERIES,
    Decomposition,
)
from repyability.rbd.routes import AnalysisRoute, Refused
from repyability.utils.checks import (
    is_number,
    no_distribution,
    one_of,
    real_array,
)
from repyability.utils.checks import seed as checked_seed
from repyability.utils.checks import (
    simulation_options,
    simulation_window,
    whole_number,
)
from repyability.utils.deprecation import refuse_removed_names
from repyability.utils.own_models import owns_models
from repyability.utils.wrappers import outside_level

if TYPE_CHECKING:  # pragma: no cover
    from repyability.rbd._measures import SystemValues
    from repyability.rbd.non_repairable_rbd import NonRepairableRBD
    from repyability.rbd.repairable_rbd import RepairableRBD
    from repyability.rbd.results import (
        AvailabilityResult,
        ConditionalProbabilities,
        ConfidenceInterval,
        ImportanceTable,
        Lever,
        PrimeImplicant,
        RankedCutSet,
        TornadoResult,
        UncertaintyResult,
    )

#: The kinds of gate: the static ones, NOT, a component's level, and the
#: dynamic ones.
GATE_KINDS = (
    "or",
    "and",
    "vote",
    "not",
    "level",
    "pand",
    "spare",
    "seq",
    "fdep",
)

#: The dynamic gates whose output depends on the order of their inputs'
#: occurrences (FDEP is rewritten as OR gates, see ``FaultTree``).
DYNAMIC_KINDS = ("pand", "spare", "seq")

#: The version of a saved tree that carries its events' uncertainty, which
#: a reader of the first form would leave out. A tree without one saves as
#: it always has, with no version.
UNCERTAIN_VERSION = 2

#: The version of a saved tree whose repaired events share repair crews,
#: which a reader of the earlier forms would leave out.
CREWS_VERSION = 3

#: The version of a saved tree with level gates, or an event given by the
#: probability of each of its levels, which are new to the later form.
LEVELS_VERSION = 4

#: Building the core's decision diagram gives up, with guidance, beyond
#: this many nodes.
DIAGRAM_LIMIT = 2_000_000


class _Made(NamedTuple):
    """A gate ``FaultTree.from_rbd`` has made, by its place among them,
    before it is named."""

    place: int


class Forced(NamedTuple):
    """The place of a basic event a functional dependency (an FDEP gate)
    forces: the OR gate of the event and its triggers that stands in for
    it wherever it is an input."""

    event: Hashable


class AtLevel(NamedTuple):
    """The place of a component that has failed (is at ``level`` 0) and
    that level gates ask about: the AND gate of its ``steps`` there (see
    ``_ft_levels``), which stands in for it wherever it is an input."""

    event: Hashable
    level: float
    steps: int


class _Gate(NamedTuple):
    kind: str
    # The gate occurs when at least k of its inputs occur (an OR, AND or
    # VOTE gate; k = n for PAND, SPARE and SEQ, 1 for NOT, LEVEL and FDEP).
    k: int
    inputs: Tuple[Hashable, ...]
    # A SPARE gate's dormancy factor (0 cold, 1 hot).
    dormancy: float = 0.0
    # The level a LEVEL gate asks about: its input's component at it or
    # worse.
    level: float = 0.0

    def written(self) -> tuple:
        """The gate as it is given to ``FaultTree``."""
        inputs = list(self.inputs)
        if self.kind == "vote":
            return (self.kind, self.k, inputs)
        if self.kind == "level":
            return (self.kind, self.level, inputs)
        if self.kind == "spare" and self.dormancy != 0.0:
            return (self.kind, self.dormancy, inputs)
        if self.kind == "fdep":
            return (self.kind, inputs[0], inputs[1:])
        return (self.kind, inputs)


def _parse_gate(name, spec) -> _Gate:
    """A gate from ``("or", inputs)``, ``("and", inputs)``, ``("vote", k,
    inputs)``, ``("not", [input])``, ``("level", level, [event])``,
    ``("pand", inputs)``, ``("spare", inputs)`` or ``("spare", dormancy,
    inputs)``, ``("seq", inputs)`` or ``("fdep", trigger, dependents)``, or
    a ValueError naming the gate."""
    usage = (
        f"Gate {name!r} must be ('or', inputs), ('and', inputs), ('vote', "
        "k, inputs), ('not', [input]), ('level', level, [event]), ('pand', "
        "inputs), ('spare', inputs), ('spare', dormancy, inputs), ('seq', "
        f"inputs) or ('fdep', trigger, dependents), got {spec!r}."
    )
    if not isinstance(spec, (tuple, list)) or not spec:
        raise ValueError(usage)
    kind = spec[0]
    if not isinstance(kind, str) or kind.lower() not in GATE_KINDS:
        raise ValueError(usage)
    kind = kind.lower()
    three = kind in ("vote", "level", "fdep") or (
        kind == "spare" and len(spec) == 3
    )
    if len(spec) != (3 if three else 2):
        raise ValueError(usage)
    inputs = spec[-1]
    if not isinstance(inputs, (tuple, list)) or not inputs:
        raise ValueError(
            f"Gate {name!r} needs a non-empty list of inputs, got "
            f"{inputs!r}."
        )
    inputs = tuple(inputs)
    if kind == "fdep":
        inputs = (spec[1],) + inputs
    if len(set(inputs)) != len(inputs):
        raise ValueError(f"Gate {name!r} lists an input more than once.")
    n = len(inputs)
    if kind == "or":
        return _Gate(kind, 1, inputs)
    if kind == "and":
        return _Gate(kind, n, inputs)
    if kind == "not":
        if n != 1:
            raise ValueError(
                f"NOT gate {name!r} takes one input, got {n}: {list(inputs)}."
            )
        return _Gate(kind, 1, inputs)
    if kind == "level":
        level = spec[1]
        if n != 1:
            raise ValueError(
                f"Level gate {name!r} asks about one event's component, got "
                f"{n}: {list(inputs)}. Give each a level gate of its own."
            )
        if not is_number(level) or not float(level) >= 0.0:
            raise ValueError(
                f"Level gate {name!r}: the level must be a number, 0 (failed) "
                f"or more, got {level!r}."
            )
        return _Gate(kind, 1, inputs, level=float(level))
    if kind == "fdep":
        return _Gate(kind, 1, inputs)
    if kind in DYNAMIC_KINDS:
        if n < 2:
            raise ValueError(
                f"{kind.upper()} gate {name!r} needs at least two inputs, "
                f"got {list(inputs)}."
            )
        dormancy = 0.0
        if kind == "spare" and len(spec) == 3:
            dormancy = spec[1]
            if (
                isinstance(dormancy, bool)
                or not isinstance(
                    dormancy, (int, float, np.integer, np.floating)
                )
                or not 0.0 <= float(dormancy) <= 1.0
            ):
                raise ValueError(
                    f"SPARE gate {name!r}: the dormancy factor must be a "
                    f"number in [0, 1] (0 cold, 1 hot), got {dormancy!r}."
                )
        return _Gate(kind, n, inputs, float(dormancy))
    k = spec[1]
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError(
            f"Vote gate {name!r}: k must be an integer, got {k!r}."
        )
    if not 1 <= k <= n:
        raise ValueError(
            f"Vote gate {name!r}: k must be between 1 and its {n} inputs, "
            f"got {k}."
        )
    return _Gate(kind, int(k), inputs)


def _parse_event(name, model):
    """A basic event's model: a probability (a float), an object with
    ``sf``, a repaired or tested component's spec (a dict, see
    ``rbd._event_curves``), or the probability of each level its component
    can be at (a dict too, by numbers, see ``_ft_levels``)."""
    if is_distribution(model):
        return checked_distribution(f"Event {name!r}", model)
    if isinstance(model, Mapping):
        from repyability.rbd._event_curves import checked_spec

        return checked_spec(name, model, "FaultTree.to_repairable_rbd()")
    if isinstance(model, (int, float, np.integer, np.floating)) and not (
        isinstance(model, bool)
    ):
        probability = float(model)
        if not 0.0 <= probability <= 1.0:
            raise ValueError(
                f"Event {name!r}: a probability must be in [0, 1], got "
                f"{model!r}."
            )
        return probability
    no_distribution(model, f"Event {name!r}")
    if not hasattr(model, "sf"):
        raise ValueError(
            f"Event {name!r} must be a probability or a lifetime model with "
            "sf and ff (e.g. a surpyval distribution), or a repaired "
            "component's spec (a dict with 'reliability' and "
            "'repairability'), or the probability of each level its "
            f"component can be at (a dict of numbers), got {model!r}."
        )
    return from_zero(model)


#: What a tree with dynamic gates gives (the rest is refused, saying so).
_DYNAMIC_GIVES = frozenset(
    {
        "compare",
        "top_event_probability",
        "gate_probabilities",
        "ff",
        "sf",
        "random",
        "levers",
        "with_levers",
        "tornado",
    }
)
#: What a tree with NOT gates gives.
_NON_COHERENT_GIVES = frozenset(
    {
        "compare",
        "top_event_probability",
        "gate_probabilities",
        "ff",
        "sf",
        "birnbaum_importance",
        "conditional_probabilities",
        "occurs",
        "prime_implicants",
        "to_open_psa",
        "levers",
        "with_levers",
        "tornado",
    }
)
_NEEDS_CUT_SETS = frozenset(
    {
        "minimal_cut_sets",
        "get_min_cut_sets",
        "minimal_path_sets",
        "get_min_path_sets",
        "ranked_cut_sets",
        "fussell_vesely",
    }
)
_NEEDS_A_LIFETIME = frozenset(
    {
        "Hf",
        "df",
        "hf",
        "mean",
        "random",
        "time_to_reliability",
        "bx_life",
        "time_to_reliability_uncertainty",
        "bx_life_uncertainty",
        "barlow_proschan_importance",
        "mean_uncertainty",
    }
)
_NEEDS_A_DIAGRAM = frozenset(
    {"to_rbd", "sf_uncertainty", "top_event_probability_uncertainty"}
)
#: What a tree of repaired (or tested) events gives: its values over time
#: and in the long run, and what is made of the events' probabilities of
#: being down at a time (the top event's, the importance measures, the
#: cut sets). The rest needs a time to the top event, which comes and
#: goes, or is not worked out for repaired events yet.
_REPAIRABLE_GIVES = frozenset(
    {
        "availability",
        "compare",
        "top_event_probability",
        "gate_probabilities",
        "point_unavailability",
        "mean_unavailability",
        "failure_frequency",
        "expected_failures",
        "system_failure_frequency",
        "vesely_rate",
        "to_repairable_rbd",
        "birnbaum_importance",
        "improvement_potential",
        "risk_achievement_worth",
        "risk_reduction_worth",
        "criticality_importance",
        "conditional_probabilities",
        "ranked_cut_sets",
        "fussell_vesely",
        "joint_importance",
        "differential_importance",
        "structural_importance",
        "occurs",
        "minimal_cut_sets",
        "get_min_cut_sets",
        "minimal_path_sets",
        "get_min_path_sets",
        "prime_implicants",
    }
)
#: Of ``_REPAIRABLE_GIVES``, what a tree of probabilities or lifetimes
#: gives too (the rest are repaired events' own).
_REPAIRED_OWN = frozenset(
    {
        "availability",
        "point_unavailability",
        "mean_unavailability",
        "failure_frequency",
        "expected_failures",
        "system_failure_frequency",
        "vesely_rate",
        "to_repairable_rbd",
    }
)
#: Of ``_REPAIRABLE_GIVES``, the tree's values over time and in the long
#: run.
_VALUES = frozenset(
    {
        "top_event_probability",
        "gate_probabilities",
        "point_unavailability",
        "mean_unavailability",
        "failure_frequency",
        "expected_failures",
        "system_failure_frequency",
        "vesely_rate",
    }
)
#: Of ``_REPAIRABLE_GIVES``, the measures at a time, made of each event's
#: probability of being down then.
_MEASURES = frozenset(
    {
        "birnbaum_importance",
        "improvement_potential",
        "risk_achievement_worth",
        "risk_reduction_worth",
        "criticality_importance",
        "conditional_probabilities",
        "ranked_cut_sets",
        "fussell_vesely",
        "joint_importance",
        "differential_importance",
    }
)
#: The analyses of a tree of repaired events that need its events'
#: failure intensities, and so a coherent tree (see ``failure_frequency``).
_NEEDS_FREQUENCIES = frozenset(
    {
        "failure_frequency",
        "expected_failures",
        "system_failure_frequency",
        "vesely_rate",
    }
)


#: What a tree with level gates does not give, and why, in groups: each
#: with what to ask instead.
_LEVELS_REFUSE = (
    (
        {"to_rbd", "random", "to_repairable_rbd", "availability"},
        "goes through a block diagram, or plays events, that are each up or "
        "down, and level gates tell several levels of a component apart. The "
        "tree's own methods work it out exactly (top_event_probability, "
        "mean, or over repaired events point_unavailability, "
        "mean_unavailability, failure_frequency, ...)",
    ),
    (
        {
            "sf_uncertainty",
            "top_event_probability_uncertainty",
            "time_to_reliability_uncertainty",
            "bx_life_uncertainty",
            "mean_uncertainty",
        },
        "is not available for a tree with level gates: build the tree for "
        "each draw of its numbers and ask it",
    ),
    (
        {"minimal_path_sets", "get_min_path_sets"},
        "is not available for a tree with level gates: minimal_cut_sets() "
        "lists the levels that together make the top event occur",
    ),
    (
        {"prime_implicants"},
        "is not available for a tree with level gates: "
        "conditional_probabilities() and birnbaum_importance() say what each "
        "level does to the top event",
    ),
    (
        {"to_open_psa"},
        "cannot hold level gates: an Open-PSA basic event occurs or does "
        "not. Save the tree with to_json()",
    ),
)


def _sort_key(s: frozenset) -> tuple:
    return (len(s), sorted(map(str, s)))


@owns_models
@refuse_removed_names
class FaultTree:
    """A fault tree: gates over basic events.

    Parameters
    ----------
    gates : dict
        ``{gate name: gate}``, each gate one of ``("or", inputs)`` (occurs
        when any input occurs), ``("and", inputs)`` (when all do) or
        ``("vote", k, inputs)`` (when at least ``k`` of them do, ``1 <= k <=
        len(inputs)``); ``("not", [input])`` (while its input has not
        occurred); or the dynamic gates ``("pand", inputs)`` (all occur,
        in order), ``("spare", inputs)`` or ``("spare", dormancy,
        inputs)`` (a primary and its spares, basic events, cold by
        default), ``("seq", inputs)`` (basic events that occur in order,
        each ageing once the one before has occurred) and ``("fdep",
        trigger, dependents)`` (the trigger forces its dependents, basic
        events; it is no gate's input); or ``("level", level, [event])``
        (while the event's component is at that level or a worse, lower
        one). See the guide's
        [NOT gates](../guide/fault-trees.md#not-gates-non-coherent-trees),
        [dynamic gates](../guide/fault-trees.md#dynamic-gates) and
        [components that wear before they
        fail](../guide/fault-trees.md#components-that-wear-before-they-fail).
        ``inputs`` is a list of gate and event names. An
        input may feed several gates, but the gates must not form a loop.
    events : dict
        ``{event name: model}`` for the basic events: the probability that
        the event has occurred, a number in [0, 1], or a lifetime model whose
        ``ff(t)`` is the probability that it has occurred by time ``t``
        (a surpyval distribution such as ``Weibull`` or
        ``FixedEventProbability``, or a RePyability model with ``sf``); or
        a repaired or tested event's component spec (a dict of
        ``"reliability"``, ``"repairability"``, ``"inspection"`` and
        ``"priority"``, see
        [`point_unavailability`][repyability.FaultTree.point_unavailability]),
        or a [`MarkovComponent`][repyability.MarkovComponent] restored by
        its own transitions, beside which a probability is down with it at
        every time and a lifetime model is a life that is not repaired.
        Dynamic gates over repaired events come and go with them, by the
        guide's
        [rules](../guide/fault-trees.md#dynamic-gates-over-repaired-events).
        A component that a level gate asks about has levels: it is a
        [`DegradingNode`][repyability.DegradingNode] (as a model, or as the
        ``"reliability"`` of a component spec), a
        [`MarkovComponent`][repyability.MarkovComponent] with a ``capacity``
        for each state, or the probability of each level it can be at,
        ``{level: probability}``; elsewhere it has occurred once it has
        failed, at level 0. Gate and event names must differ.
    top : Hashable, optional
        The top event, a gate. By default the one gate that is no other
        gate's input.
    ccf_groups : list of CCFGroup, optional
        Common-cause groups over basic events (keyword only), as a
        ``NonRepairableRBD`` takes them: each group's members,
        events with the same model, occur together through its shared
        causes as well as on their own, split by its ``BetaFactor``,
        ``MGL`` or ``AlphaFactor`` model at every ``t``. The top event
        probability and the importance measures sum over the groups'
        shock outcomes, exactly
        as the diagram's do; the cut sets stay sets of basic events (their
        probabilities, in ``ranked_cut_sets``, take the groups in). Over
        repaired events, a group splits its members' failure rates, as a
        ``RepairableRBD``'s does, and the values over time are its
        chains'. By default none.
    repair_crews : int, optional
        The number of repair crews the repaired events share (keyword
        only), as a [`RepairableRBD`][repyability.RepairableRBD]'s
        components do: a failed event waits for one by its ``"priority"``
        (the highest first, by default 0), then first come first served.
        By default one each.
    uncertainty : dict, optional
        What is known of the uncertainty of the events' own numbers
        (keyword only), as
        [`sf_uncertainty`][repyability.FaultTree.sf_uncertainty] takes
        it: ``{event: {parameter name: distribution}}``, events that
        share one number together in a tuple. A probability's or a rate's
        lognormal error factor is
        [`error_factor`][repyability.error_factor]. The tree carries it:
        the ``*_uncertainty`` methods draw from it unless they are given
        another, and it is saved with the tree, written to Open-PSA and
        read from it. A repaired event's is by role, as
        [`RepairableRBD.mean_availability_uncertainty`][repyability.RepairableRBD.mean_availability_uncertainty]
        takes it. The tree's other values are of the events' own numbers,
        whatever their uncertainty. By default none.

    Attributes
    ----------
    top : Hashable
        The top event.
    gates : dict
        ``{gate name: gate}`` as given, the kind in lower case.
    events : dict
        ``{event name: model}``, probabilities as floats.
    repeated_events : frozenset
        The events that feed more than one gate.
    is_fixed : bool
        Whether no event's probability depends on time, so that ``t`` may
        be left out.
    is_coherent : bool
        Whether the tree has no NOT gate.
    is_dynamic : bool
        Whether the tree has a PAND, SPARE or SEQ gate.
    is_repairable : bool
        Whether events are repaired or tested, so that the top event comes
        and goes.
    ccf_groups : list of CCFGroup
        The common-cause groups, as given.
    repair_crews : int or None
        The number of repair crews, as given.
    uncertainty : dict
        The uncertainty the tree carries, as given (empty if none).

    Raises
    ------
    ValueError
        If a gate is malformed, an input is neither a gate nor an event, a
        name is both, the gates form a loop, a gate or event is not below
        the top event, the top event is not a gate (or cannot be inferred),
        an event's model is invalid, or a common-cause group's member is
        not an event, is in two groups, or has a model the others do not;
        or a SPARE's spare or a SEQ's input is not a basic event; or SPARE
        gates that share a spare have different dormancy factors, or one's
        primary depends on a gate or spare of its own pool; or a level gate
        asks about a gate, an event without levels, or a level that is not
        one of its component's below the highest.
    NotImplementedError
        For NOT gates and dynamic gates in one tree, common-cause groups
        with either, an event shared with a SEQ gate, or one an
        FDEP forces as a spare or a member of a sequence; a common-cause
        group over an event that is not repaired, beside repaired ones, or
        with ``repair_crews``; level gates with dynamic gates, common-cause
        groups, ``repair_crews`` or an ``uncertainty``.

    Examples
    --------
    Cooling is lost if both pumps fail or the valve fails:

    >>> from repyability import FaultTree
    >>> tree = FaultTree(
    ...     {
    ...         "no cooling": ("or", ["no flow", "valve"]),
    ...         "no flow": ("and", ["pump 1", "pump 2"]),
    ...     },
    ...     {"pump 1": 0.1, "pump 2": 0.1, "valve": 0.05},
    ... )
    >>> tree.top
    'no cooling'
    >>> round(tree.top_event_probability(), 4)  # 1 - (1 - 0.01) * 0.95
    0.0595
    >>> [sorted(c) for c in tree.minimal_cut_sets()]
    [['valve'], ['pump 1', 'pump 2']]
    """

    def __init__(
        self,
        gates: Mapping[Hashable, Sequence[Any]],
        events: Mapping[Hashable, Any],
        top: Optional[Hashable] = None,
        *,
        ccf_groups: Optional[Sequence[Any]] = None,
        repair_crews: Optional[int] = None,
        uncertainty: Optional[Mapping[Hashable, Any]] = None,
    ):
        if not gates:
            raise ValueError("A fault tree needs at least one gate.")
        self._given = {
            name: _parse_gate(name, spec) for name, spec in gates.items()
        }
        self.events = {
            name: _parse_event(name, m) for name, m in events.items()
        }
        # The unit the events' models are in (None if they name none); a
        # warning names the events when they name different units.
        self.unit: Optional[str] = diagram_unit(
            {name: _ft_levels.life_of(m) for name, m in self.events.items()},
            "fault tree",
        )
        both = set(self._given) & set(self.events)
        if both:
            raise ValueError(
                f"Name(s) {sorted(map(str, both))} are both gates and events."
            )
        for name, gate in self._given.items():
            for x in gate.inputs:
                if x not in self._given and x not in self.events:
                    raise ValueError(
                        f"Gate {name!r} has input {x!r}, which is neither a "
                        "gate nor an event."
                    )
                if x in self._given and self._given[x].kind == "fdep":
                    raise ValueError(
                        f"Gate {name!r} has input {x!r}, an FDEP gate, which "
                        "has no output: it forces its dependents."
                    )
        if any(g.kind == "level" for g in self._given.values()):
            _refuse_beside_levels(
                self._given, ccf_groups, repair_crews, uncertainty
            )
        # What the level gates ask of which components; and the two-state
        # events the tree is worked out over: each event as it is given, but
        # a component that level gates ask about by its levels.
        level_free, self._levels = _without_levels(self._given, self.events)
        self._leaves = self._levels.models
        self._gates = _without_fdep(level_free, self._leaves)
        parents: Dict[Hashable, List[Hashable]] = {}
        for name, gate in self._gates.items():
            for x in gate.inputs:
                parents.setdefault(x, []).append(name)
        if top is None:
            roots = [g for g in self._gates if g not in parents]
            if not roots:
                # Each gate is another's input, so going up from any gate
                # comes back round: the gates form a loop (#232).
                seen_gates: set = set()
                place: Hashable = next(iter(self._gates))
                while place not in seen_gates:
                    seen_gates.add(place)
                    place = parents[place][0]
                raise ValueError(f"The gates form a loop through {place!r}.")
            if len(roots) > 1:
                raise ValueError(
                    f"Give the top event: gates {sorted(map(str, roots))} "
                    "are no gate's input."
                )
            top = roots[0]
        elif top not in self._gates:
            raise ValueError(
                f"The top event {top!r} must be a gate (not an FDEP gate)."
            )
        self.top = top
        self._parents = parents
        order = self._post_order(top)
        unused = (set(self._gates) | set(self._leaves)) - set(order)
        if unused:
            raise ValueError(
                f"Gate(s) or event(s) {sorted(map(str, unused))} are not "
                f"below the top event {top!r}."
            )
        # (Each gate that asks about a component takes its first step.)
        self.repeated_events = frozenset(
            e
            for e in self.events
            if len(parents.get(self._levels.leaves.get(e, (e,))[0], ())) > 1
        )
        specs = [e for e, m in self._leaves.items() if is_repaired(m)]
        #: Whether events are repaired (or tested) components, whose top
        #: event comes and goes (see ``point_unavailability``); the
        #: others are then fixed probabilities, down with them at every
        #: time, and lives that are not repaired, down from their end on.
        self.is_repairable = bool(specs)
        self.is_fixed = not specs and all(
            isinstance(m, float) or _model_is_fixed(m)
            for m in self._leaves.values()
        )
        kinds = {g.kind for g in self._gates.values()}
        self.is_coherent = "not" not in kinds
        self.is_dynamic = bool(kinds & set(DYNAMIC_KINDS))
        if self.is_dynamic and not self.is_coherent:
            raise NotImplementedError(
                "NOT gates and dynamic gates (PAND, SPARE, SEQ) in one tree "
                "are not supported: a NOT gate over an order of failures has "
                "no agreed meaning over time. RePyability has no other way "
                "to such a tree yet; parts of it that share no event can "
                "each be a tree of its own."
            )
        self._dynamic: Optional[Any] = None
        self._structures: Dict[Hashable, Any] = {}
        if self.is_dynamic:
            from repyability._ft_dynamic import Dynamic

            self._dynamic = Dynamic(self)
            self._decomposition: Any = None
        else:
            self._decomposition = self._structure(top)
        self._cut_sets: Optional[List[frozenset]] = None
        self.ccf_groups = self._validated_ccf(ccf_groups)
        if self.ccf_groups and (self.is_dynamic or not self.is_coherent):
            raise NotImplementedError(
                "Common-cause groups are supported in static trees of OR, "
                "AND and VOTE gates only, not with "
                + ("dynamic" if self.is_dynamic else "NOT")
                + " gates. Write each shared cause as a basic event of its "
                "own, in an OR gate with each member it fails"
                + (
                    " (method='simulate' takes a PAND gate over such "
                    "gates)."
                    if self.is_dynamic
                    else "."
                )
            )
        self._ccf_warned: set = set()
        self._repaired: Any = None
        if self.is_repairable:
            from repyability.rbd._event_curves import Structured

            # The repaired events as one diagram's components, over the
            # tree's own structure, the others its fixed inputs and lives
            # of their own (#831): their curves, the values over time and
            # the common-cause groups' chains.
            fixed, lives = {}, {}
            for e, m in self._leaves.items():
                if is_repaired(m):
                    continue
                if isinstance(m, float) or _model_is_fixed(m):
                    fixed[e] = _fixed_probability(m)
                else:
                    lives[e] = m
            self._repaired = Structured(
                {e: self._leaves[e] for e in specs},
                self._decomposition,
                fixed=fixed,
                lives=lives,
                ccf_groups=self.ccf_groups or None,
            )
        self.repair_crews = self._validated_crews(repair_crews)
        #: How the tree is followed whose repaired events do not stand
        #: alone (under dynamic gates, or with too few crews for them).
        self._repairs: Any = None
        if self.is_repairable and (
            self.is_dynamic or self.repair_crews is not None
        ):
            from repyability._ft_repairs import Repairs

            repairs = Repairs(self)
            if self.is_dynamic or repairs.crews is not None:
                self._repairs = repairs
        self.uncertainty = self._validated_uncertainty(uncertainty)

    def _validated_crews(self, crews) -> Optional[int]:
        """``repair_crews``, checked: a whole number, for a tree of
        repaired events with no common-cause group (or None)."""
        if crews is None:
            return None
        crews = whole_number(crews, "repair_crews")
        if not self.is_repairable:
            raise ValueError(
                "repair_crews are for repaired events, and this tree has "
                "none: give the events component specs ('reliability' and "
                "'repairability'), or leave repair_crews out."
            )
        if self.ccf_groups:
            raise NotImplementedError(
                "repair_crews and common-cause groups in one tree are not "
                "supported: draw it as a diagram with to_repairable_rbd() "
                "and give a RepairableRBD both, or leave one out."
            )
        return crews

    def _validated_ccf(self, groups) -> list:
        """The common-cause groups, checked: each a ``CCFGroup`` of basic
        events, an event in one group at most, and the members of a group
        with one model (a symmetric group, as the models assume)."""
        from repyability.rbd.ccf import as_groups, checked_groups
        from repyability.rbd.serialisation import serialise_model

        groups = as_groups(groups)
        if not groups:
            return []

        def check_member(member, group):
            if member not in self.events:
                raise ValueError(
                    f"CCF group member {member!r} is not a basic event "
                    "of the tree."
                )
            if self.is_repairable and not is_repaired(self._leaves[member]):
                raise NotImplementedError(
                    f"CCF group member {member!r} is a fixed probability "
                    "or a life that is not repaired, in a tree of repaired "
                    "events, whose groups split their members' failure "
                    "rates: give the group repaired events only, or give "
                    f"{member!r} a component spec ('reliability' and "
                    "'repairability')."
                )

        def saved(member):
            # Compared as saved, as the diagram compares its members (and,
            # as there, not at all for a model that cannot be saved).
            event = self._leaves[member]
            return (
                event if isinstance(event, float) else serialise_model(event)
            )

        return checked_groups(
            groups,
            check_member,
            saved,
            lambda group: (
                f"CCF group {list(group.members)} is not symmetric: its "
                "members must have the same model."
            ),
            noun="Event",
        )

    def _validated_uncertainty(self, uncertainty) -> Dict[Hashable, Any]:
        """The uncertainty the tree carries, checked as the methods that
        draw it check theirs, with nothing drawn: the diagram's of a tree
        of probabilities and lifetimes, and for repaired events, the
        repairable diagram's."""
        from repyability.rbd import _repairable_uncertainty
        from repyability.rbd import uncertainty as drawing

        if uncertainty is None:
            return {}
        if not isinstance(uncertainty, Mapping):
            raise TypeError(
                "uncertainty must be a dict of the uncertain events, "
                "{event: {parameter name: distribution}}, got "
                f"{type(uncertainty).__name__}."
            )
        own, repaired = self._split_uncertainty(uncertainty)
        if repaired:
            _repairable_uncertainty.require_drawable(self._repaired, repaired)
        sources, groups = self._uncertain_events(own)
        drawing.require_drawable(
            sources, groups, self._event_models(), self.ccf_groups, "event"
        )
        return dict(uncertainty)

    def _split_uncertainty(self, uncertainty) -> Tuple[dict, dict]:
        """An uncertainty's entries for events that are not repaired (and
        for the common-cause groups of a tree of them), and those for
        repaired events, whose are by role."""
        from repyability.rbd.uncertainty import names_under

        own = dict(uncertainty)
        if self._repaired is None:
            return own, {}
        components = set(self._repaired.components)
        repaired = {
            key: own.pop(key)
            for key in list(own)
            if any(key is group for group in self.ccf_groups)
            or components.issuperset(names_under(key, self.events))
        }
        return own, repaired

    def _event_models(self) -> Dict[Hashable, Any]:
        """The model of each event that is not repaired (see
        ``_event_model``)."""
        return {
            event: self._event_model(event)
            for event, model in self._leaves.items()
            if not is_repaired(model)
        }

    def _uncertain_events(self, uncertainty) -> tuple:
        """The events and the common-cause groups ``uncertainty`` gives,
        checked (see ``uncertainty.checked_sources``)."""
        from repyability.rbd.uncertainty import checked_sources

        return checked_sources(
            uncertainty,
            self._event_models(),
            [] if self.is_repairable else self.ccf_groups,
            kind="event",
            known=(
                "an event of the tree that is not repaired (repaired events "
                "are given together with repaired events alone)"
                if self.is_repairable
                else "a basic event of the tree"
            ),
        )

    def _uncertain_inputs(self) -> Tuple[List[Tuple[tuple, dict]], dict]:
        """What the tree carries the uncertainty of, for its Open-PSA
        document: the events drawn together, with what each of their
        models is drawn from, by role (a life or a probability is the
        ``"reliability"``), and the common-cause groups' models, by the
        group's index."""
        from repyability.rbd import _repairable_uncertainty

        own, repaired = self._split_uncertainty(self.uncertainty)
        sources, groups = self._uncertain_events(own)
        events = [
            (members, {"reliability": spec}) for _, members, spec in sources
        ]
        if repaired:
            inputs, _ = _repairable_uncertainty.sources(
                self._repaired, repaired
            )
            events += [(item.members, item.specs) for item in inputs]
        return events, {i: spec for i, (_, spec) in groups.items()}

    def _to_draw(self, uncertainty) -> Any:
        """The uncertainty an analysis draws: ``uncertainty`` as it is
        given, or by default the tree's own, with the fit of each event
        fitted from data that it does not name."""
        from repyability.rbd.uncertainty import with_fits

        if uncertainty is not None or not self.uncertainty:
            return uncertainty
        return with_fits(
            self._carried_without(set()),
            self._rbd()._fitted_uncertainty(),
            self.events,
        )

    def _carried_without(self, moved: set) -> Dict[Hashable, Any]:
        """The uncertainty the tree carries, but the events' ``moved``: a
        common-cause group's own parameters under the group, its members'
        model's under their names."""
        from repyability.rbd.uncertainty import without

        sources, groups = self._uncertain_events(self.uncertainty)
        out = without(
            {members: spec for _, members, spec in sources}, moved, self.events
        )
        for i, (_, spec) in groups.items():
            if moved.isdisjoint(self.ccf_groups[i].members):
                out[self.ccf_groups[i]] = spec
        return out

    def _evaluation(
        self,
        p: dict,
        q: dict,
        size: int,
        expand: bool = True,
        groups: Optional[list] = None,
        structure: Optional[Decomposition] = None,
        gate: Optional[Hashable] = None,
    ):
        """The tree's probabilities at the events' probabilities of not
        having occurred ``p`` and of having occurred ``q``, with the
        common-cause groups (the tree's, or ``groups`` in their place, as
        the sensitivities move a group's model) each conditioned on within
        the smallest module holding its members, or (with ``expand``)
        written out as shock events where those would multiply (#219, see
        ``rbd._ccf_modules``); over ``structure`` (the decomposition's
        dual, for the path sets) in place of the decomposition, or of
        ``gate`` in place of the top event."""
        from repyability.rbd import _ccf_modules

        if groups is None:
            groups = self.ccf_groups
        if gate is None:
            gate = self.top
        if structure is None:
            structure = self._structure(gate)
        plan = self._ccf_plan(groups, structure, gate if expand else None)
        return _ccf_modules.Evaluation(
            plan, groups, p, q, size, self._ccf_check
        )

    def _ccf_plan(
        self, groups: list, structure: Decomposition, gate: Optional[Hashable]
    ):
        """How ``groups`` are worked out (see ``_ccf_modules.Plan``) on
        ``structure``, that of ``gate``, whose groups may be written out as
        shock events (None: each is conditioned on): once for each structure
        and the groups' members and causes."""
        from repyability.rbd import _ccf_modules

        plans = self.__dict__.setdefault("_ccf_plans", {})
        key = (
            gate is not None,
            _ccf_modules.Plan.key(groups),
            id(structure),
        )
        if key not in plans:
            plans[key] = _ccf_modules.Plan(
                structure,
                groups,
                (
                    None
                    if gate is None
                    else functools.partial(
                        self._ccf_expanded, gate=gate, groups=groups
                    )
                ),
            )
        return plans[key]

    def _too_many_outcomes(self, conditioned: bool = False) -> Optional[str]:
        """Why the tree cannot be worked out with its common-cause groups, if
        their outcomes are too many (see ``NonRepairableRBD``'s); None if it
        can."""
        from repyability.rbd import _ccf_modules, routes

        def check() -> None:
            if not _ccf_modules.surely_few(self.ccf_groups):
                plan = self._ccf_plan(
                    self.ccf_groups, self._structure(self.top), self.top
                )
                plan.require_few(plan.base if conditioned else None)

        return routes.refusal(check)

    def _ccf_expanded(
        self, chosen: dict, gate: Hashable, groups: list
    ) -> Optional[Decomposition]:
        """The structure of ``gate`` with the causes of the groups
        ``chosen`` (each group's, as the members each fails) written out as
        events of their own (#219): each member's place taken by an OR gate
        of its own failure and the causes that strike it, every cause one
        event (``_ccf_modules.Shock``) under all its members' gates. None
        if the tree is then too entangled to work out."""
        from repyability.rbd._ccf_modules import Failed, Shock

        below = self._post_order(gate)
        gates = {
            x: self._gates[x].written() for x in below if x in self._gates
        }
        events: Dict[Hashable, Any] = {
            x: 0.5 for x in below if x in self.events
        }
        failed: Dict[Hashable, Any] = {}
        for g, sets in chosen.items():
            for member in groups[g].members:
                if member not in events:
                    continue
                strikes = [
                    Shock(g, k)
                    for k, struck in enumerate(sets)
                    if member in struck
                ]
                for shock in strikes:
                    events[shock] = 0.5
                failed[member] = Failed(member)
        for name, (*head, inputs) in list(gates.items()):
            gates[name] = (*head, [failed.get(x, x) for x in inputs])
        for member, struck_or_failed in failed.items():
            g = next(
                i for i, group in enumerate(groups) if member in group.members
            )
            gates[struck_or_failed] = (
                "or",
                [member]
                + [
                    Shock(g, k)
                    for k, struck in enumerate(chosen[g])
                    if member in struck
                ],
            )
        try:
            return FaultTree(gates, events, top=gate)._decomposition
        except NotImplementedError:
            return None

    def _ccf_check(self, index: int, group, Q: np.ndarray) -> None:
        """Warn, once per group, where a group splitting the probability
        of failing is evaluated past ``VALIDITY`` (as the RBD does)."""
        from repyability.rbd.ccf import VALIDITY, validity_warning

        if group.model.basis != "probability" or index in self._ccf_warned:
            return
        largest = float(np.nanmax(Q, initial=0.0))
        if largest > VALIDITY:
            self._ccf_warned.add(index)
            validity_warning(group, largest)

    def _refuse(self, name: str) -> None:
        """Raise ``NotImplementedError`` if the analysis ``name`` does not
        apply to this tree's gates: a tree with dynamic gates gives the
        top event probability over time and simulated times to it; a tree
        with NOT gates (non-coherent) gives the probability, the logic and
        the measures made of the top event conditioned on each event; a
        tree of repaired events, its values over time and those made of
        its events' probabilities of being down then; and a tree with level
        gates, what needs no event to have two states only."""
        if self._levels and (self.is_repairable or name not in _REPAIRED_OWN):
            for names, why in _LEVELS_REFUSE:
                if name in names:
                    raise NotImplementedError(f"{name}() {why}.")
        self._refuse_repaired(name)
        if name in _REPAIRED_OWN:
            return
        if self.is_dynamic and name not in _DYNAMIC_GIVES:
            raise NotImplementedError(
                f"{name}() is not available for a tree with dynamic gates "
                "(PAND, SPARE, SEQ) yet: such a tree gives the probability "
                "of its top event over time (top_event_probability, ff, sf) "
                "and simulated times to it (random)."
            )
        if self.is_coherent or name in _NON_COHERENT_GIVES:
            return
        if name in _NEEDS_CUT_SETS:
            raise NotImplementedError(
                f"{name}() needs minimal cut or path sets, which a tree with "
                "NOT gates (non-coherent) does not have: an event not "
                "occurring can be what makes the top event occur. "
                "prime_implicants() lists the smallest combinations of "
                "events occurring and not occurring that make it occur."
            )
        if name in _NEEDS_A_LIFETIME:
            raise NotImplementedError(
                f"{name}() needs a time to the top event, which a tree with "
                "NOT gates (non-coherent) does not have: the top event can "
                "stop occurring once an event below a NOT gate occurs. "
                "top_event_probability(t) gives the probability that it is "
                "in effect at t."
            )
        if name in _NEEDS_A_DIAGRAM:
            raise NotImplementedError(
                f"{name}() works through the tree's block diagram "
                "(to_rbd), which cannot hold a NOT gate. "
                "top_event_probability(t), birnbaum_importance(t) and "
                "tornado(t) work from the tree itself."
            )
        if name == "parameter_sensitivity":
            raise NotImplementedError(
                "parameter_sensitivity() is not available for a tree with "
                "NOT gates yet: tornado(t) moves each parameter in turn, "
                "and birnbaum_importance(t) gives each event's part."
            )
        raise NotImplementedError(
            f"{name}() assumes a coherent tree, where an event occurring "
            "can only make the top event more likely; this tree has NOT "
            "gates. birnbaum_importance and conditional_probabilities "
            "apply (the Birnbaum importance of an event can be negative "
            "here)."
        )

    def _refuse_repaired(self, name: str) -> None:
        """Raise if the analysis ``name`` does not apply to this tree's
        events: those of repaired events (see ``point_unavailability``)
        refuse a tree of probabilities or lifetimes, and a tree of
        repaired events refuses what needs a time to its top event."""
        if not self.is_repairable:
            if name not in _REPAIRED_OWN:
                return
            instead = (
                "hf gives its hazard rate, the rate at which it occurs at t "
                "if it has not"
                if name == "vesely_rate"
                else "top_event_probability gives the probability that it "
                "has occurred by t"
            )
            raise Refused(
                f"{name}() works on repaired or tested events, and this "
                "tree has none: its top event, once it has occurred, stays "
                f"({instead}). Give the events component specs "
                "('reliability' and 'repairability') to have them repaired."
            )
        if self._repairs is not None:
            self._refuse_followed(name)
        elif name in _NEEDS_FREQUENCIES and not self.is_coherent:
            raise NotImplementedError(
                f"{name}() is not available for a tree with NOT gates: the "
                "top event of a non-coherent tree can also occur when an "
                "event is repaired, which needs each event's repair "
                "intensity too. Ask for point_unavailability or "
                "mean_unavailability, which are exact for it."
            )
        self._refuse_unrepaired(name)
        if name == "availability":
            self._simulation().require_simulated()
        if self.ccf_groups and name in _VALUES | _MEASURES:
            from repyability.rbd import _ccf_groups

            # The groups' chains must cover them (as the diagram's own
            # values over time and in the long run need).
            _ccf_groups._require_groups_over_time(self._repaired, {})
        if name in _REPAIRABLE_GIVES:
            return
        if name in _NEEDS_A_LIFETIME | {"ff", "sf"}:
            raise NotImplementedError(
                f"{name}() needs a time to the top event, which a tree of "
                "repaired events does not have: its top event comes and "
                "goes as they fail and are repaired. Ask for "
                "point_unavailability (the probability that it is in "
                "effect at t), mean_unavailability, failure_frequency or "
                "expected_failures"
                + (
                    ", which is at least the probability that it has "
                    "occurred by t."
                    if self.is_dynamic
                    else "; for the time to the first top event, simulate "
                    "the diagram of the tree, "
                    "to_repairable_rbd().simulate_timelines()."
                )
            )
        if name == "to_rbd":
            raise NotImplementedError(
                "to_rbd() draws the tree as a NonRepairableRBD, which "
                "cannot hold repaired events: "
                + (
                    "the tree's own methods work it out "
                    "(point_unavailability, mean_unavailability, ...)."
                    if self.is_dynamic
                    else "use to_repairable_rbd()."
                )
            )
        if self.is_dynamic:
            raise NotImplementedError(
                f"{name}() is not available for a tree with dynamic gates "
                "over repaired events: such a tree gives its values over "
                "time and in the long run (point_unavailability, "
                "mean_unavailability, failure_frequency, expected_failures, "
                "...) and simulated histories (availability)."
            )
        if name in ("sf_uncertainty", "top_event_probability_uncertainty"):
            raise NotImplementedError(
                f"{name}() is not available for a tree of repaired events: "
                "ask the tree's diagram, to_repairable_rbd(), whose "
                "point_availability_uncertainty(t, uncertainty) and "
                "mean_availability_uncertainty(uncertainty) take the "
                "uncertainty the tree carries (the top event's probability "
                "is one less the availability)."
            )
        raise NotImplementedError(
            f"{name}() is not available for a tree of repaired events yet: "
            + (
                "build the tree with each number moved, and compare "
                "their values (point_unavailability, mean_unavailability, "
                "...)."
                if self._levels
                else "convert the tree with to_repairable_rbd() and ask the "
                "diagram, which takes its components' specs."
            )
        )

    def _refuse_followed(self, name: str) -> None:
        """Raise if the analysis ``name``, of those a tree of repaired
        events gives, needs them to fail and be repaired independently,
        and dynamic gates or too few repair crews tie them together; or if
        it is of the tree's exact values and they are not worked out (see
        ``_ft_repairs``)."""
        if name in _VALUES & _REPAIRED_OWN:
            self._repairs.solved  # raises where there is no chain
        if self.is_dynamic and name == "to_repairable_rbd":
            raise NotImplementedError(
                "A block diagram holds no PAND, SPARE or SEQ gate: the "
                "tree's own methods work it out (point_unavailability, "
                "mean_unavailability, failure_frequency, ...). Alike units "
                "of one SPARE gate can be drawn as a RepairableRBD's "
                "standby group (a component's 'standby')."
            )
        if self.is_dynamic and name in _REPAIRABLE_GIVES - _VALUES:
            if name in ("availability", "compare"):
                return
            raise NotImplementedError(
                f"{name}() is not available for a tree with dynamic gates "
                "(PAND, SPARE, SEQ) yet: over repaired events, such a tree "
                "gives its values over time and in the long run "
                "(point_unavailability, mean_unavailability, "
                "failure_frequency, expected_failures, ...) and simulated "
                "histories (availability)."
            )
        if name in _MEASURES:
            raise NotImplementedError(
                f"With {self.repair_crews} repair crew(s) for "
                f"{len(self._repairs.priorities)} repaired events, an event "
                "can wait for a crew, so the events no longer fail and are "
                f"repaired independently, which {name}() assumes. "
                "point_unavailability, mean_unavailability and the rest of "
                "the values over time follow the crews; leave repair_crews "
                "out for the measures with a crew for each event."
            )

    def _unrepaired(self) -> Tuple[list, list]:
        """A tree of repaired events' fixed probabilities and lives that
        are not repaired, by name."""
        repaired = self._repaired
        return sorted(map(str, repaired._fixed)), sorted(
            map(str, repaired._lives)
        )

    def _refuse_unrepaired(self, name: str) -> None:
        """Raise if the analysis ``name`` of a tree of repaired events
        does not take its events that are not repaired: the long run, a
        life's (which has none), and the repairable diagram, all of
        them (whose components are repaired)."""
        fixed, lives = self._unrepaired()
        if lives and name in ("system_failure_frequency", "long run"):
            raise NotImplementedError(
                f"Event(s) {lives} are lives that are not repaired, so the "
                "tree has no long run: once such an event has occurred, "
                "it stays. Ask for its values over a window, "
                "mean_unavailability(t) and expected_failures(t), or "
                "give each a component spec ('reliability' and "
                "'repairability') to have it repaired."
            )
        if name == "to_repairable_rbd" and (fixed or lives):
            raise NotImplementedError(
                "A RepairableRBD's components are repaired, and event(s) "
                f"{fixed + lives} are fixed probabilities or lives that are "
                "not: the tree's own methods (point_unavailability, "
                "mean_unavailability, failure_frequency, ...) work it out "
                "exactly. To convert it, give each a component spec "
                "('reliability' and 'repairability')."
            )

    def _require_integrable(self) -> None:
        """Raise unless every dynamic gate can be integrated: each an
        independent module, its inputs sharing nothing; or, over repaired
        events, followed by its Markov chain."""
        if self._repairs is not None:
            self._repairs.solved  # raises where there is no chain
            return
        held = self._dynamic.needs_simulation() if self._dynamic else []
        if held:
            raise NotImplementedError(
                "The tree's dynamic gates cannot all be integrated: those "
                "in the part(s) of the tree under "
                f"{[str(g) for g in held]} share events with the rest of "
                "the tree or with each other, so they are not independent "
                "modules. Ask for "
                "method='simulate', which simulates those parts and keeps "
                "the rest exact."
            )

    def _probabilities(
        self, t, method: str, mc_samples, seed, what: str
    ) -> Tuple[np.ndarray, np.ndarray, tuple]:
        """The probabilities that the top event has not occurred and that
        it has, by the times ``t``, and their shape: exactly, or with the
        dynamic gates simulated (``method="simulate"``)."""
        one_of("method", method, ("exact", "simulate"))
        times, shape = self._times(t)
        runs = self._dynamic_runs(method, mc_samples, seed, what)
        if self._dynamic is not None:
            works, fails = self._dynamic.probabilities(times, *runs)
        else:
            works, fails = self._sf_and_ff(times)
        return works, fails, shape

    def _dynamic_runs(self, method: str, mc_samples, seed, what: str) -> tuple:
        """How ``what``'s ``method`` works out the dynamic gates: whether
        they are simulated, in how many simulations and from what entropy.
        Refused where there is no such way: a tree without dynamic gates
        has none to simulate, and one that is no independent module cannot
        be integrated."""
        if method == "exact":
            simulation_options(
                f"{what}()", {"mc_samples": mc_samples, "seed": seed}
            )
            self._require_integrable()
            return False, 0, None
        if self._dynamic is None and self._repairs is None:
            raise Refused(
                "method='simulate' simulates the dynamic gates of a tree, "
                "and this tree has none: method='exact' works it out."
            )
        size = (
            100_000
            if mc_samples is None
            else whole_number(mc_samples, "mc_samples")
        )
        return True, size, np.random.SeedSequence(checked_seed(seed)).entropy

    def _require_time_varying(self) -> None:
        """Raise if no event's probability depends on time, so that the
        time to a reliability is undefined."""
        if self.is_fixed:
            raise Refused(
                "The top event probability does not vary with time (every "
                "event is a fixed probability); the time to a reliability "
                "is undefined. Give the events that fail with time a "
                "lifetime model."
            )

    def _require_varying_lifetimes(
        self, what: str = "lifetimes to average"
    ) -> None:
        """Raise if every event is a probability: the top event then
        occurs at the start or never, so the system has no lifetimes (no
        ``what``: none to average, no failures over time)."""
        if self.is_fixed:
            raise Refused(
                "The top event probability does not vary with time (every "
                f"event is a fixed probability): the system has no {what}. "
                "Give the events that fail with time a lifetime model."
            )

    def _require_failures(self) -> None:
        """Raise if no event occurs as time goes on, so that none can bring
        the top event about."""
        self._require_varying_lifetimes(
            "lifetimes, so no failures over time to share out"
        )

    def _require_lifetimes(self) -> None:
        """Raise unless the exact mean time to the top event is defined:
        its probability must vary with time, and hold over whole
        lifetimes, which common-cause groups that split a probability do
        not (as ``NonRepairableRBD.mean`` refuses them)."""
        self._require_varying_lifetimes()
        if any(g.model.basis == "probability" for g in self.ccf_groups):
            raise NotImplementedError(
                "The exact mean time to the top event does not account for "
                "common-cause (CCF) groups that split a failure "
                "probability (the default basis): their models assume it "
                "is small (see CCFGroup), while over a whole lifetime it "
                "runs to 1. Split the failure rate instead "
                "(BetaFactor(beta, basis='rate'), or MGL(..., "
                "basis='rate')), which holds over the whole life; the "
                "diagram of the tree, to_rbd(), estimates the MTTF with "
                "the common cause left out, mean(method='simulate')."
            )

    def _event_model(self, event: Hashable) -> Any:
        """An event's model: as given, a probability as the
        ``FixedEventProbability`` of it (as ``to_rbd`` draws it), whose
        one parameter, ``p``, is its lever."""
        from surpyval import FixedEventProbability

        two_state = self._leaves if event in self._leaves else self.events
        model = two_state[event]
        if isinstance(model, float):
            return FixedEventProbability.from_params(model)
        return model

    def _as_event(self, event: Hashable, model: Any) -> Any:
        """A moved ``model`` of ``event`` as the event is given: the
        probability of a ``FixedEventProbability`` for an event given as
        one (see ``with_levers``)."""
        if isinstance(self.events[event], float):
            return float(np.ravel(model.params)[0])
        return model

    def _lifetime_models(self) -> list:
        """The events' lifetime models (a probability has none)."""
        return [m for m in self._leaves.values() if not isinstance(m, float)]

    @property
    def _init_args(self) -> dict:
        """The constructor's arguments, as ``with_levers`` rebuilds the
        tree from them."""
        return {
            "gates": self.gates,
            "events": dict(self.events),
            "top": self.top,
            "ccf_groups": list(self.ccf_groups) or None,
            "repair_crews": self.repair_crews,
        }

    def _rbd(self) -> "NonRepairableRBD":
        """The diagram of the tree (``to_rbd``), converted once: the
        uncertainty analyses draw the events' models through it, its
        nodes being the events (a repeated event's later places repeats of
        its node) and its common-cause groups the tree's own."""
        rbd = self.__dict__.get("_rbd_cache")
        if rbd is None:
            rbd = self.__dict__["_rbd_cache"] = self.to_rbd()
        return rbd

    @property
    def gates(self) -> Dict[Hashable, tuple]:
        """``{gate name: gate}`` as given: ``("or", inputs)``, ``("and",
        inputs)``, ``("vote", k, inputs)``, ``("not", [input])``,
        ``("pand", inputs)``, ``("spare", inputs)`` (or ``("spare",
        dormancy, inputs)`` for a warm or hot spare), ``("seq", inputs)``
        or ``("fdep", trigger, dependents)``."""
        return {name: g.written() for name, g in self._given.items()}

    def __repr__(self) -> str:
        unit = "" if self.unit is None else f", unit {self.unit!r}"
        return (
            f"FaultTree(top={self.top!r}, {len(self._given)} gates, "
            f"{len(self.events)} events{unit})"
        )

    # -- structure ---------------------------------------------------------

    def _post_order(self, top: Hashable) -> list:
        """The gates and events below the gate ``top`` (and it, the last),
        each after its inputs; a ValueError if the gates form a loop."""
        order: list = []
        state: Dict[Hashable, int] = {}  # 1: being visited, 2: done
        stack: list = [(top, False)]
        while stack:
            x, expanded = stack.pop()
            if expanded:
                state[x] = 2
                order.append(x)
                continue
            if state.get(x) == 2:
                continue
            if state.get(x) == 1:
                raise ValueError(f"The gates form a loop through {x!r}.")
            if x in self._leaves:
                state[x] = 2
                order.append(x)
                continue
            state[x] = 1
            stack.append((x, True))
            for c in reversed(self._gates[x].inputs):
                if state.get(c) != 2:
                    stack.append((c, False))
        return order

    def _structure(self, gate: Hashable) -> Any:
        """The structure of ``gate`` as the top event of the gates and
        events below it, worked out once: the exact engine's decomposition,
        or its counterpart for a tree with NOT gates; over a tree's levels,
        asked in their own probabilities (see ``_ft_levels.Stepped``)."""
        if gate not in self._structures:
            order = self._post_order(gate)
            structure: Any
            if self.is_coherent:
                structure = self._decompose(order)
            else:
                from repyability._ft_logic import NonCoherent

                structure = NonCoherent(
                    {
                        name: (g.kind, g.k, g.inputs)
                        for name, g in self._gates.items()
                    },
                    self._leaves,
                    gate,
                    order,
                    DIAGRAM_LIMIT,
                )
            if self._levels:
                structure = _ft_levels.Stepped(structure, self._levels)
            self._structures[gate] = structure
        return self._structures[gate]

    def _decompose(self, order: list) -> Decomposition:
        """The gates and events of ``order`` (a gate's, see
        ``_post_order``) as the exact engine's decomposition, over the
        system *working* (no event occurring): each gate below which
        nothing is shared with the rest of them is a module; the rest, if
        any, is a core given by its decision diagram, built from the gates
        over the terms they share (see ``_core``)."""
        gates, events = self._gates, self._leaves
        below = set(order)
        # A gate is self-contained when everything below it has one parent.
        own: Dict[Hashable, bool] = {}
        for x in order:
            if x in gates:
                own[x] = all(
                    len(below.intersection(self._parents[c])) == 1
                    and (c in events or own[c])
                    for c in gates[x].inputs
                )
        terms: list = []
        position: Dict[Hashable, int] = {}
        for x in order:
            if x in events:
                position[x] = len(terms)
                terms.append((NODE, x))
                continue
            if not own[x]:
                continue
            children = [position[c] for c in gates[x].inputs]
            n = len(children)
            working = n - gates[x].k + 1  # inputs that must not occur
            if n == 1:
                position[x] = children[0]
                continue
            position[x] = len(terms)
            if working == n:
                terms.append((SERIES, tuple(children)))
            elif working == 1:
                terms.append((PARALLEL, tuple(children)))
            else:
                terms.append((KOON, tuple(children), working))
        # Terms of self-contained gates below a shared one stay unused: drop
        # them, keeping the order (children before parents).
        if own[order[-1]]:
            return _pruned(terms, [position[order[-1]]])
        steps, root = self._core(order, position)
        return _pruned(
            terms, sorted({pivot for pivot, _, _ in steps}), (steps, root)
        )

    def _core(
        self, order: list, position: Dict[Hashable, int]
    ) -> Tuple[list, int]:
        """The decision diagram of the last gate of ``order`` not
        occurring, over the terms of the events and self-contained gates the
        shared gates are built from (``position``), as a plan (see
        ``modular``): a gate does
        not occur while at least ``n - k + 1`` of its ``n`` inputs do not.
        The terms are decided in the order a walk down the tree from the
        top first meets them, which keeps a shared event's gates together.
        Listing the core's minimal path sets instead (before #171) took
        minutes for an OR of fifty ANDs over twenty-five shared events, as
        they multiply with the shared events; the diagram is found in a
        fraction of a second."""
        gates = self._gates
        variable: Dict[int, int] = {}
        stack, seen = [order[-1]], set()
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            if x in position:
                variable.setdefault(position[x], len(variable))
                continue
            stack.extend(reversed(gates[x].inputs))
        term_of = {v: term for term, v in variable.items()}
        diagrams = OrderedBDD(
            limit=DIAGRAM_LIMIT,
            message=(
                "The repeated events tie together too much of the fault tree "
                f"to work it out exactly (its decision diagram has more than "
                f"{DIAGRAM_LIMIT:,} nodes): convert it with to_rbd() and "
                "simulate the diagram, NonRepairableRBD.random or "
                "mean(method='simulate')."
            ),
        )
        works: Dict[Hashable, int] = {}
        for x in order:
            if x in position:
                if position[x] in variable:
                    works[x] = diagrams.node(variable[position[x]], 0, 1)
                continue
            if x not in seen:
                continue
            gate = gates[x]
            inputs = [works[c] for c in gate.inputs]
            needed = len(inputs) - gate.k + 1
            if needed == len(inputs):
                works[x] = diagrams.conjunction(inputs)
            elif needed == 1:
                works[x] = diagrams.disjunction(inputs)
            else:
                works[x] = diagrams.at_least(inputs, needed)
        steps, (root,) = diagrams.plan(
            [works[order[-1]]], lambda v: term_of[v]
        )
        return steps, root

    # -- evaluation --------------------------------------------------------

    def _times(self, t) -> Tuple[np.ndarray, tuple]:
        """The times ``t`` as a row (1-d), and their shape: ``()`` for a
        number, which ``_out`` gives a float back for. None stands for any
        time (1.0) when no event's probability depends on time."""
        if t is None:
            if not self.is_fixed:
                raise ValueError(
                    "t is required: this fault tree is time-varying (an "
                    "event's probability depends on time)."
                )
            t = 1.0
        times = real_array(t, "t")
        if self.is_repairable and (times < 0.0).any():
            raise ValueError(
                "t must be 0 or more: the repaired events are new at 0."
            )
        return times.reshape(-1), times.shape

    def _event_probabilities(self, t: np.ndarray) -> Tuple[dict, dict]:
        """Each event's probability of not having occurred (``p``) and of
        having occurred (``q``) by each of the times ``t``; for repaired
        events, of not being down and of being down at them, each worked
        out in its own right (see ``rbd._event_curves.down_at``); a
        common-cause group's members', from its chain (see
        ``_tabled``)."""
        if self._repaired is not None and self.ccf_groups:
            grouped_p, grouped_q, _ = self._joint_states(t)
            return grouped_p, grouped_q
        p: dict = {}
        q: dict = {}
        if self._repaired is not None:
            from repyability.rbd._event_curves import down_at

            q = down_at(self._repaired, t)
            for e, value in self._repaired._fixed.items():
                q[e] = np.full(len(t), value)
            return {e: 1.0 - value for e, value in q.items()}, q
        for name, model in self._leaves.items():
            if isinstance(model, float):
                q[name] = np.full(len(t), model)
                spared = self._levels.better.get(name, 1.0 - model)
                p[name] = np.full(len(t), spared)
                continue
            p[name] = np.broadcast_to(
                np.asarray(model.sf(t), dtype=float), t.shape
            ).copy()
            if hasattr(model, "ff"):
                q[name] = np.broadcast_to(
                    np.asarray(model.ff(t), dtype=float), t.shape
                ).copy()
            else:
                q[name] = 1.0 - p[name]
        return p, q

    def _joint_states(self, t: np.ndarray) -> Tuple[dict, dict, list]:
        """For a tree of repaired events with common-cause groups, at the
        times ``t``: each event's probability of not being down and of
        being down (a member's from its group's chain), and each group's
        members' joint states then."""
        from repyability.rbd._event_curves import grouped_at

        q, tables = grouped_at(self._repaired, t)
        for e, value in self._repaired._fixed.items():
            q[e] = np.full(len(t), value)
        return {e: 1.0 - value for e, value in q.items()}, q, tables

    def _tabled(
        self, t: np.ndarray, structure: Optional[Decomposition] = None
    ) -> Tuple[dict, dict, Any]:
        """The events' probabilities of ``_joint_states``, and the tree's
        evaluation over the groups' joint states, each group conditioned on
        within the smallest module holding its members, as the repairable
        diagram's measures over time take them (see
        ``_ccf_groups._ccf_tabled``); over ``structure`` (the dual, for
        the path sets) in place of the decomposition."""
        from repyability.rbd import _ccf_groups

        p, q, tables = self._joint_states(t)
        evaluation = _ccf_groups._ccf_tabled(
            self._repaired, p, q, tables, structure
        )
        return p, q, evaluation

    def _grouped_inputs(
        self, t: np.ndarray, structure: Optional[Decomposition] = None
    ) -> Tuple[dict, dict, Any]:
        """The events' probabilities of not having occurred and of having
        occurred by the times ``t``, and, with common-cause groups, the
        tree's evaluation with them (see ``_evaluation``, or ``_tabled``
        for repaired events'), over ``structure`` if given (not
        expanded); None without groups."""
        if self._repaired is not None and self.ccf_groups:
            return self._tabled(t, structure)
        p, q = self._event_probabilities(t)
        if not self.ccf_groups:
            return p, q, None
        if structure is None:
            return p, q, self._evaluation(p, q, len(t))
        return (
            p,
            q,
            self._evaluation(p, q, len(t), expand=False, structure=structure),
        )

    def _outcomes(self, p: dict, q: dict, evaluation) -> list:
        """Each common-cause group's outcomes (see
        ``_ccf_modules.expected_product``): its model's split of the
        members' probabilities, or a repaired group's combinations from
        its chain (``evaluation`` a ``Tabled``)."""
        from repyability.rbd._ccf_modules import Tabled, group_outcomes

        if isinstance(evaluation, Tabled):
            return evaluation.outcomes_of_tables()
        return group_outcomes(self.ccf_groups, p, q, self._ccf_check)

    def _top(self, p: dict, q: dict, size: int) -> np.ndarray:
        """The top event probability from the events' probabilities, with
        the common-cause groups."""
        if not self.ccf_groups:
            return self._independent_top(p, q, size)
        _, total = self._evaluation(p, q, size).system()
        return np.broadcast_to(np.asarray(total, dtype=float), (size,))

    def _top_of(self, p: dict, q: dict, size: int, evaluation) -> np.ndarray:
        """The top event probability from the events' probabilities, with
        the common-cause groups' ``evaluation`` (see ``_grouped_inputs``)
        where there is one."""
        if evaluation is None:
            return self._independent_top(p, q, size)
        _, total = evaluation.system()
        return np.broadcast_to(np.asarray(total, dtype=float), (size,))

    def _independent_top(self, p: dict, q: dict, size: int) -> np.ndarray:
        """The top event probability of independent events."""
        _, fails = self._decomposition.probabilities(
            p, q, shape=size, works=False, fails=True
        )
        return np.broadcast_to(np.asarray(fails, dtype=float), (size,))

    @staticmethod
    def _out(values, shape: tuple):
        """``values`` (a row per time, or a dict of rows) shaped as the
        times were (see ``_times``): a float for a number."""

        def shaped(row):
            row = np.asarray(row, dtype=float).reshape(-1)
            if shape == ():
                return float(row[0])
            size = int(np.prod(shape, dtype=np.int64))
            if row.size != size:
                row = np.broadcast_to(row, (size,)).copy()
            return row.reshape(shape)

        if isinstance(values, dict):
            return {k: shaped(v) for k, v in values.items()}
        return shaped(values)

    def top_event_probability(
        self,
        t: Optional[ArrayLike] = None,
        method: str = "exact",
        *,
        mc_samples: Optional[int] = None,
        seed=None,
    ):
        """The probability that the top event has occurred.

        Exact, repeated events included. With lifetime models it is the
        probability that the top event has occurred by time ``t``: the
        unreliability of the system the tree describes. With NOT gates it
        is exact too, from the tree's decision diagram; with dynamic gates
        (PAND, SPARE, SEQ) each is integrated over its inputs'
        distributions (see the guide's
        [dynamic gates](../guide/fault-trees.md#dynamic-gates)). With
        repaired (or tested) events it is the probability that the top
        event is in effect at ``t``, ``point_unavailability``, dynamic
        gates over them followed by a Markov chain of their states.

        Parameters
        ----------
        t : array_like, optional
            Time/s, a number or an array. May be left out when no event's
            probability depends on time.
        method : str, optional
            ``"exact"`` (the default) or ``"simulate"``, for a tree with
            dynamic gates: exact integrates every dynamic gate (each must
            be an independent module) or, over repaired events, follows
            its Markov chain (their lives and repairs must be exponential),
            ``"simulate"`` simulates them (the smallest independent part of
            the tree holding each), keeping the static part exact. So for a
            tree with too few ``repair_crews``, simulated whole. A tree with
            neither is exact and refuses ``"simulate"``.
        mc_samples : int, optional
            With ``method="simulate"``, the number of simulations, by
            default 100_000: a probability ``Q`` found so has a standard
            error of at most about ``sqrt(Q (1 - Q) / mc_samples)``.
        seed : int, optional
            With ``method="simulate"``, seeds the simulations, by default
            None.

        Returns
        -------
        float or numpy.ndarray
            The probability, a float for a number ``t`` and an array for an
            array.

        Raises
        ------
        ValueError
            If ``t`` is left out and an event's probability depends on
            time, or ``method`` is unknown.
        NotImplementedError
            With ``method="exact"``, if a dynamic gate is not an
            independent module, so cannot be integrated; or, over repaired
            events, if a life or repair time is not exponential.

        Examples
        --------
        A power supply shared by two redundant channels (a repeated event).
        Treating its two appearances as independent would give 0.0119, too
        low: one supply failure takes out both channels.

        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {
        ...         "no output": ("and", ["channel A", "channel B"]),
        ...         "channel A": ("or", ["supply", "pump A"]),
        ...         "channel B": ("or", ["supply", "pump B"]),
        ...     },
        ...     {"supply": 0.01, "pump A": 0.1, "pump B": 0.1},
        ... )
        >>> round(tree.top_event_probability(), 4)  # 0.01 + 0.99 * 0.1 ** 2
        0.0199
        """
        if self._repairs is not None:
            return self._followed_gates(
                t, method, mc_samples, seed, "top_event_probability"
            )[self.top]
        if self._dynamic is not None or (method, mc_samples, seed) != (
            "exact",
            None,
            None,
        ):
            _, fails, shape = self._probabilities(
                t, method, mc_samples, seed, "top_event_probability"
            )
            return self._out(fails, shape)
        t, shape = self._times(t)
        if self._repaired is not None and self.ccf_groups:
            # Repaired events' groups: their chains' (as
            # ``point_unavailability``).
            return self._out(self._repaired.point_unavailability(t), shape)
        p, q = self._event_probabilities(t)
        return self._out(self._top(p, q, len(t)), shape)

    def gate_probabilities(
        self,
        t: Optional[ArrayLike] = None,
        method: str = "exact",
        *,
        mc_samples: Optional[int] = None,
        seed=None,
    ) -> Dict[Hashable, Any]:
        """The probability of every gate: that it has occurred, as
        ``top_event_probability`` gives the top event's.

        Each gate is worked out exactly, as the top event of the gates and
        events below it: with the events that are repeated there and the
        common causes that strike there, and nothing else. In a tree of
        repaired events it is the probability that the gate is in effect at
        ``t``.

        Parameters
        ----------
        t : array_like, optional
            Time/s, a number or an array. May be left out when no event's
            probability depends on time.
        method : str, optional
            As for ``top_event_probability``: ``"exact"`` (the default)
            integrates every dynamic gate (or follows its Markov chain),
            ``"simulate"`` simulates the parts of the tree that hold them.
        mc_samples : int, optional
            As for ``top_event_probability``.
        seed : int, optional
            As for ``top_event_probability``.

        Returns
        -------
        dict
            ``{gate: probability}`` in the order the gates were given (an
            FDEP gate, which has no output, left out): floats for a number
            ``t``, arrays for an array.

        Raises
        ------
        ValueError
            If ``t`` is left out and an event's probability depends on
            time, or ``method`` is unknown.
        NotImplementedError
            With ``method="exact"``, as for ``top_event_probability``.

        Examples
        --------
        Either channel fails with its pump or with the supply they share,
        which takes out both:

        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {
        ...         "no output": ("and", ["channel A", "channel B"]),
        ...         "channel A": ("or", ["supply", "pump A"]),
        ...         "channel B": ("or", ["supply", "pump B"]),
        ...     },
        ...     {"supply": 0.01, "pump A": 0.1, "pump B": 0.1},
        ... )
        >>> {g: round(p, 4) for g, p in tree.gate_probabilities().items()}
        {'no output': 0.0199, 'channel A': 0.109, 'channel B': 0.109}
        """
        self._refuse("gate_probabilities")
        if self._repairs is not None:
            found = self._followed_gates(
                t, method, mc_samples, seed, "gate_probabilities"
            )
            return {
                name: found[name]
                for name, gate in self._given.items()
                if gate.kind != "fdep"
            }
        one_of("method", method, ("exact", "simulate"))
        times, shape = self._times(t)
        runs = self._dynamic_runs(
            method, mc_samples, seed, "gate_probabilities"
        )
        if self._dynamic is not None:
            found = self._dynamic.gate_probabilities(times, *runs)
        else:
            found = self._gates_at(times)
        return self._out(
            {
                name: found[name]
                for name, gate in self._given.items()
                if gate.kind != "fdep"
            },
            shape,
        )

    def _followed_gates(
        self, t, method: str, mc_samples, seed, what: str
    ) -> Dict[Hashable, Any]:
        """For the analysis ``what`` of a tree whose repaired events do not
        stand alone: the probability of each gate at the times ``t`` (shaped
        as they are), from its Markov chain or, with ``method="simulate"``,
        its simulation (see ``_ft_repairs``)."""
        one_of("method", method, ("exact", "simulate"))
        times, shape = self._times(t)
        simulate, *runs = self._dynamic_runs(method, mc_samples, seed, what)
        return self._out(
            (
                self._repairs.simulated(times, *runs)
                if simulate
                else self._repairs.gate_probabilities(times)
            ),
            shape,
        )

    def _gates_at(self, t: np.ndarray) -> Dict[Hashable, Any]:
        """Each static gate's probability at the times ``t``, from the
        events' probabilities (and the common-cause groups') then, worked
        out once."""
        size = len(t)
        if self._repaired is not None and self.ccf_groups:
            from repyability.rbd import _ccf_groups

            p, q, tables = self._joint_states(t)
            return {
                gate: _ccf_groups._ccf_tabled(
                    self._repaired, p, q, tables, self._structure(gate)
                ).system()[1]
                for gate in self._gates
            }
        p, q = self._event_probabilities(t)
        if self.ccf_groups:
            return {
                gate: self._evaluation(p, q, size, gate=gate).system()[1]
                for gate in self._gates
            }
        return {
            gate: self._structure(gate).probabilities(
                p, q, shape=size, works=False, fails=True
            )[1]
            for gate in self._gates
        }

    def ff(
        self,
        t: Optional[ArrayLike] = None,
        method: str = "exact",
        *,
        mc_samples: Optional[int] = None,
        seed=None,
    ):
        """The probability that the top event has occurred by ``t``: the
        unreliability of the system the tree describes, by the name an
        RBD's ``ff`` has (the same as ``top_event_probability``).

        Parameters
        ----------
        t : array_like, optional
            Time/s, as for ``top_event_probability``.
        method : str, optional
            As for ``top_event_probability``.
        mc_samples : int, optional
            As for ``top_event_probability``.
        seed : int, optional
            As for ``top_event_probability``.

        Returns
        -------
        float or numpy.ndarray
            The probability.
        """
        self._refuse("ff")
        return self.top_event_probability(
            t, method, mc_samples=mc_samples, seed=seed
        )

    def sf(
        self,
        t: Optional[ArrayLike] = None,
        method: str = "exact",
        *,
        mc_samples: Optional[int] = None,
        seed=None,
    ):
        """The probability that the top event has not occurred by ``t``: the
        reliability of the system the tree describes, as an RBD's ``sf``
        gives it. Worked out in its own right, not as one less ``ff``, so a
        small one keeps its precision.

        Parameters
        ----------
        t : array_like, optional
            Time/s, as for ``top_event_probability``.
        method : str, optional
            As for ``top_event_probability``.
        mc_samples : int, optional
            As for ``top_event_probability``.
        seed : int, optional
            As for ``top_event_probability``.

        Returns
        -------
        float or numpy.ndarray
            The probability.

        Examples
        --------
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("and", ["a", "b"])}, {"a": 0.1, "b": 0.2}
        ... )
        >>> round(tree.sf(), 4), round(tree.ff(), 4)
        (0.98, 0.02)
        """
        self._refuse("sf")
        if self._dynamic is not None or (method, mc_samples, seed) != (
            "exact",
            None,
            None,
        ):
            works, _, shape = self._probabilities(
                t, method, mc_samples, seed, "sf"
            )
            return self._out(works, shape)
        t, shape = self._times(t)
        p, q = self._event_probabilities(t)
        size = len(t)
        if self.ccf_groups:
            total, _ = self._evaluation(p, q, size).system()
        else:
            total, _ = self._decomposition.probabilities(
                p, q, shape=size, works=True, fails=False
            )
        values = np.broadcast_to(np.asarray(total, dtype=float), (size,))
        return self._out(values, shape)

    def _sf_and_ff(self, times: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The probabilities that the top event has not occurred and that
        it has by the ``times``, each worked out in its own right (so a
        small one keeps its precision), from one evaluation."""
        if self._repaired is not None and self.ccf_groups:
            # Repaired events' groups: their chains' values (see
            # ``point_unavailability``).
            return (
                self._repaired.point_availability(times),
                self._repaired.point_unavailability(times),
            )
        return self._sf_and_ff_at(*self._event_probabilities(times))

    def _sf_and_ff_at(self, p: dict, q: dict) -> Tuple[np.ndarray, np.ndarray]:
        """What ``_sf_and_ff`` gives, at the events' probabilities of not
        having occurred ``p`` and of having ``q`` (arrays alike)."""
        size = len(next(iter(p.values())))
        if self.ccf_groups:
            works, fails = self._evaluation(p, q, size).system()
        else:
            works, fails = self._decomposition.probabilities(
                p, q, shape=size, works=True, fails=True
            )
        return (
            np.broadcast_to(np.asarray(works, dtype=float), (size,)),
            np.broadcast_to(np.asarray(fails, dtype=float), (size,)),
        )

    def _system_values(self) -> "SystemValues":
        """What the measures over time need of the tree (see
        ``NonRepairableRBD._system_values``)."""
        from repyability.rbd._measures import SystemValues

        def importances(p, q) -> Tuple[dict, np.ndarray, np.ndarray]:
            size = len(next(iter(p.values())))
            if self.ccf_groups:
                works, top, found = self._evaluation(p, q, size).slopes()
            else:
                works, top, found, _, _ = self._critical_at(size, p, q, None)
            none = np.zeros(size)
            return found, none + works, none + top

        return SystemValues(
            self._event_probabilities,
            self._sf_and_ff_at,
            importances,
            tuple(tuple(group.members) for group in self.ccf_groups),
        )

    def Hf(self, t: Optional[ArrayLike] = None):
        """The cumulative hazard ``H(t) = -ln R(t)`` of the system the tree
        describes, ``R`` its [`sf`][repyability.FaultTree.sf]: exact (so
        it honours the common-cause groups), ``+inf`` where the top event
        is certain. While the top event is less likely than not it is
        ``-log1p(-F(t))`` from its probability ``F``, so that a small one
        keeps its precision, as ``NonRepairableRBD.Hf`` has it.

        Parameters
        ----------
        t : array_like, optional
            Time/s, a number or an array. May be left out when no event's
            probability depends on time.

        Returns
        -------
        float or numpy.ndarray
            The cumulative hazard: a float for a number ``t``, an array
            for an array.

        Raises
        ------
        ValueError
            If ``t`` is left out and an event's probability depends on
            time.

        Examples
        --------
        One exponential event's cumulative hazard is its rate times ``t``:

        >>> import surpyval as surv
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("or", ["c"])},
        ...     {"c": surv.Exponential.from_params([0.01])},
        ... )
        >>> round(tree.Hf(50), 6)
        0.5
        """
        self._refuse("Hf")
        from repyability.rbd._measures import cumulative_hazard

        times, shape = self._times(t)
        return self._out(cumulative_hazard(*self._sf_and_ff(times)), shape)

    def _density(self, times: np.ndarray, dx: float) -> np.ndarray:
        """The density of the time to the top event at ``times``: the sum
        of the events' parts in it (see ``df``)."""
        from repyability.rbd._measures import system_density

        return system_density(self._rate_parts(times, dx))

    def df(self, t: Optional[ArrayLike] = None, dx: float = 1e-6):
        """The density of the time to the top event, ``f(t) = -dR/dt``.

        Each event's failure density, its model's own, times the
        probability that the top event waits for that event alone at ``t``
        (its
        [`birnbaum_importance`][repyability.FaultTree.birnbaum_importance]),
        added up over the events. A small density so keeps its precision,
        beside events that occur at the start or never do, too. A
        common-cause group's part is how often each of its causes strikes
        then, times the probability that the top event occurs by it. At the
        instant an event's life starts (its offset) it is the density just
        after. A tree of probabilities alone has a density of 0.

        Where an event's model gives no density (a life at covariates,
        say), the event's is a finite difference of its probability, over
        ``dx`` of the time (at 0, of its typical life) from ``t`` on, which
        assumes that it is smooth there. A non-parametric fit goes in steps:
        its density is its change over the width ``dx * t`` either side of
        ``t``, for you to choose.

        Parameters
        ----------
        t : array_like, optional
            Time/s, a number or an array. May be left out when no event's
            probability depends on time.
        dx : float, optional
            The relative step of a difference, where one is taken, by
            default 1e-6.

        Returns
        -------
        float or numpy.ndarray
            The density: a float for a number ``t``, an array for an
            array.

        Raises
        ------
        ValueError
            If ``t`` is left out and an event's probability depends on
            time.

        Examples
        --------
        One exponential event: ``f(t) = rate * exp(-rate * t)``.

        >>> import surpyval as surv
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("or", ["c"])},
        ...     {"c": surv.Exponential.from_params([0.01])},
        ... )
        >>> round(tree.df(50), 6)
        0.006065
        """
        self._refuse("df")
        times, shape = self._times(t)
        return self._out(self._density(times, dx), shape)

    def hf(self, t: Optional[ArrayLike] = None, dx: float = 1e-6):
        """The hazard rate of the top event, ``h(t) = f(t) / R(t)``: the
        density of [`df`][repyability.FaultTree.df] over the exact
        [`sf`][repyability.FaultTree.sf] (both honour the common-cause
        groups), ``+inf`` where the top event is certain.

        Parameters
        ----------
        t : array_like, optional
            Time/s, a number or an array. May be left out when no event's
            probability depends on time.
        dx : float, optional
            The relative step of a difference, where ``df`` takes one, by
            default 1e-6.

        Returns
        -------
        float or numpy.ndarray
            The hazard rate: a float for a number ``t``, an array for an
            array.

        Raises
        ------
        ValueError
            If ``t`` is left out and an event's probability depends on
            time.

        Examples
        --------
        One exponential event has a constant hazard rate:

        >>> import surpyval as surv
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("or", ["c"])},
        ...     {"c": surv.Exponential.from_params([0.01])},
        ... )
        >>> round(tree.hf(50), 6)
        0.01
        """
        self._refuse("hf")
        from repyability.rbd._measures import hazard_rate

        times, shape = self._times(t)
        sf, _ = self._sf_and_ff(times)
        return self._out(hazard_rate(self._density(times, dx), sf), shape)

    def mean(
        self,
        method: str = "exact",
        *,
        mc_samples: Optional[int] = None,
        seed=None,
    ) -> float:
        """The mean time to the top event: the MTTF of the system the tree
        describes.

        The area under the probability
        that the top event has not occurred, ``integral from 0 to infinity
        of R(t) dt`` with ``R`` the exact [`sf`][repyability.FaultTree.sf],
        integrated by adaptive quadrature on pieces that start at the
        events' models' kinks, as ``NonRepairableRBD.mean`` integrates the
        diagram's (it is as exact as the events' models' own
        probabilities: see ``analysis_routes``). ``inf`` if the top event
        may never occur (an event of a limited failure population). An
        event given as a probability has occurred, or not, from the start
        and for good, as ``sf`` takes it. A common-cause group that splits
        the failure rate (``basis="rate"``) is included; one splitting a
        probability is refused, as the diagram refuses it.

        ``method="simulate"`` estimates it from ``mc_samples`` lifetimes
        of the tree's diagram ([`random`][repyability.FaultTree.random]):
        the draws are the diagram's, ``to_rbd().mean(method="simulate")``.

        Parameters
        ----------
        method : str, optional
            ``"exact"`` (the default) or ``"simulate"``.
        mc_samples : int, optional
            With ``method="simulate"``, the number of simulated lifetimes,
            by default 100_000.
        seed : int, optional
            With ``method="simulate"``, seeds the draws, by default None.

        Returns
        -------
        float
            The mean time to the top event (``inf`` if it may never
            occur).

        Raises
        ------
        ValueError
            If every event is a probability, so that the top event has no
            time; if ``method`` is unknown, or ``mc_samples`` or ``seed``
            is given with ``method="exact"``.
        NotImplementedError
            With a common-cause group that splits a failure probability
            (the default basis): its model assumes it is small (see
            [`CCFGroup`][repyability.CCFGroup]), while over a whole
            lifetime it runs to 1.

        Examples
        --------
        Either of two exponential events, with rates 0.01 and 0.03, is a
        failure rate of 0.04: a mean time of 25.

        >>> import surpyval as surv
        >>> from repyability import FaultTree
        >>> E = surv.Exponential.from_params
        >>> tree = FaultTree(
        ...     {"top": ("or", ["a", "b"])}, {"a": E([0.01]), "b": E([0.03])}
        ... )
        >>> round(tree.mean(), 8)
        25.0
        >>> round(tree.mean(method="simulate", mc_samples=10_000, seed=1), 1)
        25.3
        """
        self._refuse("mean")
        from repyability.rbd._mean_lifetime import (
            mean_lifetime,
            model_kinks,
            model_knots,
        )

        one_of("method", method, ("exact", "simulate"))
        if method == "simulate":
            return self._rbd().mean(
                method="simulate", mc_samples=mc_samples, seed=seed
            )
        simulation_options("mean()", {"mc_samples": mc_samples, "seed": seed})
        self._require_lifetimes()
        models = self._lifetime_models()
        return mean_lifetime(
            lambda t: self.sf(t),
            [model_knots(m) for m in models],
            [model_kinks(m) for m in models],
        )

    def random(self, size: int, seed=None) -> np.ndarray:
        """``size`` random times to the top event (Monte-Carlo): the
        lifetimes of the tree's diagram,
        [`NonRepairableRBD.random`][repyability.NonRepairableRBD.random]
        of ``to_rbd()`` (converted once), so the draws are the diagram's
        (an event given as a probability occurs at the start, with its
        probability, or never; a common-cause group that splits a
        probability is left out, as there). A tree with dynamic gates is
        simulated in its own right: each event's life drawn from its
        model, the spares aged at their dormancy, the sequences and the
        priorities followed.

        Parameters
        ----------
        size : int
            The number of lifetimes.
        seed : int, optional
            Seeds the draws, by default None.

        Returns
        -------
        numpy.ndarray
            ``size`` times to the top event (``inf`` where it never
            occurs).

        Raises
        ------
        ValueError
            If ``size`` is not a positive integer.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import FaultTree
        >>> E = surv.Exponential.from_params
        >>> tree = FaultTree(
        ...     {"top": ("or", ["a", "b"])}, {"a": E([0.01]), "b": E([0.03])}
        ... )
        >>> times = tree.random(5, seed=1)
        >>> times.shape, bool((times == tree.to_rbd().random(5, seed=1)).all())
        ((5,), True)
        """
        self._refuse("random")
        if self._dynamic is not None:
            size = whole_number(size, "size")
            entropy = np.random.SeedSequence(checked_seed(seed)).entropy
            return self._dynamic.simulate(self.top, size, entropy)
        return self._rbd().random(size, seed=seed)

    def compare(
        self,
        other: "FaultTree",
        t: Optional[float] = None,
        mc_samples: int = 100_000,
        seed=None,
        *,
        quantity: Optional[str] = None,
        confidence: float = 0.95,
        method: Optional[str] = None,
    ) -> "ConfidenceInterval":
        """How much later (or sooner) this tree's top event occurs than
        ``other``'s on average, or how much more likely it is by ``t``:
        exactly where both are worked out, and otherwise by simulation
        with common random numbers, as
        [`NonRepairableRBD.compare`][repyability.NonRepairableRBD.compare]
        compares two diagrams.

        ``quantity="mean"`` (the default for trees with a time to the top
        event, given no ``t``) is the difference of the mean times to the
        top event: exact where ``mean`` works out both, and otherwise (a
        tree with dynamic gates, say), or with ``method="simulate"``, the
        mean of ``mc_samples`` paired differences of the trees' simulated
        times, an event of the same name in both drawing the same random
        numbers (the same quantile of its own model). A static tree's
        times are its diagram's (``to_rbd()``), so the comparison is the
        diagrams' on the same seed; a tree with dynamic gates simulates
        its own. ``quantity="top_event_probability"`` (the default given
        ``t``, or for a tree of probabilities or of repaired events) is
        the exact difference of the top event probabilities at ``t``.

        Parameters
        ----------
        other : FaultTree
            The tree to compare with.
        t : float, optional
            The time of the top event probabilities, for
            ``quantity="top_event_probability"``; left out for a tree
            whose probabilities do not depend on time.
        mc_samples : int, optional
            Simulated, the number of times of each tree, by default
            100_000.
        seed : int, optional
            Simulated, the seed, by default None.
        quantity : str, optional
            ``"mean"`` or ``"top_event_probability"``; by default as above.
        confidence : float, optional
            The confidence level of the interval, by default 0.95.
        method : str, optional
            None (the default): exact where both values are, else
            simulated. ``"exact"``: refused where a value is not exact.
            ``"simulate"``: simulated whatever (the mean only).

        Returns
        -------
        ConfidenceInterval
            This tree's value minus ``other``'s: exact (``method="exact"``
            in the result, with no error), or the mean of the paired
            differences (``"simulated"``), with its standard error and a
            normal interval.

        Raises
        ------
        TypeError
            If ``other`` is not a ``FaultTree``: convert a diagram with
            ``FaultTree.from_rbd`` (or the tree with ``to_rbd``).
        ValueError
            If ``mc_samples``, ``confidence``, ``method`` or ``quantity``
            is not valid, ``t`` is left out for a tree whose probabilities
            depend on time, or ``method="simulate"`` is asked of the top
            event probability.
        NotImplementedError
            Where the trees refuse the quantity (the mean of a tree with
            NOT gates, say).

        Examples
        --------
        Either of two exponential events, the second's rate cut from 0.03
        to 0.02: the mean time to the top event rises from 25 to 33.3.

        >>> import surpyval as surv
        >>> from repyability import FaultTree
        >>> E = surv.Exponential.from_params
        >>> def tree(rate):
        ...     events = {"a": E([0.01]), "b": E([rate])}
        ...     return FaultTree({"top": ("or", ["a", "b"])}, events)
        >>> gain = tree(0.02).compare(tree(0.03))
        >>> round(gain.estimate, 4), gain.method
        (8.3333, 'exact')
        >>> tree(0.02).compare(tree(0.03), 10.0).method
        'exact'
        """
        from repyability.rbd import _paired

        self._refuse("compare")
        _paired.check(method, mc_samples, confidence)
        _paired.same_kind(
            self,
            other,
            "convert a diagram with FaultTree.from_rbd(), or the tree with "
            "to_rbd(), to compare it with a NonRepairableRBD",
        )
        quantity = self._compare_quantity(t, quantity)
        other._refuse("compare")
        other._compare_quantity(t, quantity)
        if quantity == "top_event_probability":
            if method == "simulate":
                raise ValueError(
                    "The top event probabilities are compared exactly: "
                    "method='simulate' compares the mean times to the top "
                    "event (quantity='mean')."
                )
            return _paired.exact(
                float(self.top_event_probability(t))
                - float(other.top_event_probability(t)),
                confidence,
            )
        if method != "simulate":
            try:
                exact = _paired.between_means(self.mean(), other.mean())
            except (NotImplementedError, ValueError):
                if method == "exact":
                    raise
            else:
                return _paired.exact(exact, confidence)
        key = _paired.key(seed)
        with np.errstate(invalid="ignore"):  # (both may last for ever)
            differences = self._keyed_lifetimes(
                mc_samples, key
            ) - other._keyed_lifetimes(mc_samples, key)
        return _paired.simulated(differences, confidence)

    def _compare_quantity(self, t, quantity: Optional[str]) -> str:
        """The quantity ``compare`` takes: ``quantity`` as given, or by
        default the top event probability given ``t`` or for a tree with
        no time to its top event, else the mean; raising what refuses
        it."""
        one_of("quantity", quantity, (None, "mean", "top_event_probability"))
        if quantity is None:
            timed = t is None and self._times_to_top()
            quantity = "mean" if timed else "top_event_probability"
        if quantity == "top_event_probability":
            if t is None and not self.is_fixed:
                raise Refused(
                    "compare() of the top event probabilities needs the time "
                    "t: an event's probability depends on time"
                    + (
                        "."
                        if self._times_to_top()
                        else ", and the tree has no time to its top event "
                        "to compare the means of."
                    )
                )
            return quantity
        if t is not None:
            raise ValueError(
                "t is the time of the top event probability, which the mean "
                "time to the top event does not take: leave t out, or ask "
                "for quantity='top_event_probability'."
            )
        self._refuse(self._gives_times)
        self._require_varying_lifetimes()
        return quantity

    @property
    def _gives_times(self) -> str:
        """The analysis that a tree with times to its top event gives:
        ``random``, which a tree with dynamic gates gives without a mean;
        with level gates, ``mean``, which it gives without drawing."""
        return "mean" if self._levels else "random"

    def _times_to_top(self) -> bool:
        """Whether the tree has times to its top event to compare (see
        ``_gives_times``)."""
        try:
            self._refuse(self._gives_times)
            self._require_varying_lifetimes()
        except (NotImplementedError, ValueError):
            return False
        return True

    def _keyed_lifetimes(self, n: int, key: int) -> np.ndarray:
        """``n`` times to the top event, each event drawing its uniforms
        from its own stream keyed by ``key`` and its name (common random
        numbers, see ``compare``): the diagram's, or with dynamic gates
        the tree's own simulation."""
        from repyability.rbd import _paired

        if self._dynamic is not None:
            return self._dynamic.simulate(
                self.top,
                n,
                None,
                lambda event: _paired.element(key, event, 0, n),
            )
        return self._rbd()._keyed_lifetimes(n, key)

    def time_to_reliability(self, target, upper_bound: Optional[float] = None):
        """The time at which the probability that the top event has not
        occurred falls to ``target``: the inverse of
        [`sf`][repyability.FaultTree.sf] (so it honours the common-cause
        groups), the first time it is there, found as
        [`NonRepairableRBD.time_to_reliability`][repyability.NonRepairableRBD.time_to_reliability]
        finds the diagram's.

        Parameters
        ----------
        target : float or array_like
            The reliability to solve for, in (0, 1), or several.
        upper_bound : float, optional
            A time at which the reliability is down to ``target``; by
            default found by doubling.

        Returns
        -------
        float or numpy.ndarray
            The time at which ``sf(t) == target``: an array of one for
            each target, if several are given.

        Raises
        ------
        ValueError
            If ``target`` is not in (0, 1); if every event is a
            probability (the reliability is constant in time); if
            ``target`` exceeds the reliability at ``t = 0``, or the
            reliability never falls so far, so that it is never reached; or
            if the reliability at ``upper_bound`` is still above
            ``target``.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("or", ["c"])},
        ...     {"c": surv.Weibull.from_params([100, 2])},
        ... )
        >>> round(tree.time_to_reliability(0.9), 2)
        32.46
        """
        self._refuse("time_to_reliability")
        from repyability.rbd._measures import reliability_level

        return self._time_to(reliability_level(target), upper_bound)

    def _time_to(self, level, upper_bound: Optional[float]):
        """The time the reliability falls to each of a ``level``'s
        (``_measures.Level``)."""
        from repyability.rbd._measures import rounding, time_to

        self._require_time_varying()
        close = rounding(self._leaves.values())
        return time_to(self.sf, self.ff, level, upper_bound, close)

    def bx_life(self, x, upper_bound: Optional[float] = None):
        """The Bx life: the time by which the top event has occurred in
        ``x`` percent of systems, found as ``time_to_reliability`` finds the
        time to ``1 - x / 100``. ``bx_life(10)`` is the B10 life.

        Parameters
        ----------
        x : float or array_like
            The percentage in which the top event has occurred (10 for the
            B10 life, not a fraction), in
            (0, 100), or several.
        upper_bound : float, optional
            As for ``time_to_reliability``.

        Returns
        -------
        float or numpy.ndarray
            The time (one for each ``x``, if several are given).

        Raises
        ------
        ValueError
            If ``x`` is not in (0, 100), or as for
            ``time_to_reliability``.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("or", ["c"])},
        ...     {"c": surv.Weibull.from_params([100, 2])},
        ... )
        >>> round(tree.bx_life(10), 2)
        32.46
        """
        self._refuse("bx_life")
        from repyability.rbd._measures import percent_failed

        return self._time_to(percent_failed(x), upper_bound)

    # -- repaired and tested events --------------------------------------

    def _simulation(self) -> Any:
        """The tree of repaired events as it is simulated, every event and
        gate of it (see ``_ft_repairs``); raise if it has common-cause
        groups."""
        from repyability._ft_repairs import Repairs

        if self.ccf_groups:
            raise NotImplementedError(
                "availability() simulates each event on its own, without "
                "the common-cause groups: simulate the tree's diagram, "
                "to_repairable_rbd().availability(), or ask for the exact "
                "values (point_unavailability, mean_unavailability, ...)."
            )
        return self._repairs or Repairs(self)

    def _solved(self) -> Tuple["FaultTree", Any]:
        """The tree the values over repaired events are worked out on, its
        events independent, and those events as a diagram's components:
        the tree itself, or the static tree above its dynamic gates (or
        its repair crews), each part of it that holds them one event with
        its own Markov chain (see ``_ft_repairs``)."""
        tree = self if self._repairs is None else self._repairs.solved
        return tree, tree._repaired

    def _repaired_times(self, t, name: str) -> Tuple[np.ndarray, tuple]:
        """The times ``t`` of the analysis ``name`` of repaired events,
        checked (see ``_times``), once the analysis applies."""
        self._refuse(name)
        return self._times(t)

    def point_unavailability(self, t: ArrayLike):
        """The probability that the top event is in effect at ``t``,
        ``Q(t)``, its events repaired (or tested) and new at 0.

        Each event is down at ``t`` with its probability as a
        ``RepairableRBD``'s component is (in closed form for an
        exponential life and repair, ``lambda / (lambda + mu) (1 -
        exp(-(lambda + mu) t))``, else from its renewal or test cycle's
        curve), independently of the others, and the top event's
        probability follows from the tree's decision diagram, repeated
        events, VOTE and NOT gates included. An event given as a
        probability is down with it at every time, and one given as a
        lifetime model is not repaired: down from its end on, ``F(t)``.
        With common-cause groups, each group's members are down together
        as its chain gives them, conditioned on within the smallest part
        of the tree holding them. Dynamic gates, and events that wait for
        one of too few ``repair_crews``, are followed together as a Markov
        chain of their states, one event of the static tree above (by the
        guide's
        [rules](../guide/fault-trees.md#dynamic-gates-over-repaired-events)).
        It is worked out as itself, not as one less an availability, so a
        small one keeps its digits. The same as ``top_event_probability``
        for such a tree.

        Parameters
        ----------
        t : array_like
            Time/s, 0 or more: a number or an array.

        Returns
        -------
        float or numpy.ndarray
            ``Q(t)``, a float for a number ``t`` and an array for an
            array.

        Raises
        ------
        ValueError
            If the tree's events are not repaired (a ``Refused``), or a
            time is negative.
        NotImplementedError
            For dynamic gates, or too few ``repair_crews``, over events
            whose lives or repair times are not exponential, or that are
            tested (``availability`` simulates them).

        Examples
        --------
        Two pumps, each failing at rate 0.01 and repaired at rate 0.5,
        both needed to fail: ``Q(t) = q(t) ** 2``, ``q(t) = (1 / 51) (1 -
        exp(-0.51 t))``.

        >>> import surpyval as surv
        >>> from repyability import FaultTree
        >>> pump = {
        ...     "reliability": surv.Exponential.from_params([0.01]),
        ...     "repairability": surv.Exponential.from_params([0.5]),
        ... }
        >>> tree = FaultTree(
        ...     {"no flow": ("and", ["pump 1", "pump 2"])},
        ...     {"pump 1": pump, "pump 2": pump},
        ... )
        >>> f"{tree.point_unavailability(10.0):.6e}"
        '3.797938e-04'
        """
        times, shape = self._repaired_times(t, "point_unavailability")
        tree, repaired = self._solved()
        if self.ccf_groups:
            # The groups' chains, conditioned on module by module.
            return self._out(repaired.point_unavailability(times), shape)
        p, q = tree._event_probabilities(times)
        return self._out(tree._top(p, q, len(times)), shape)

    def mean_unavailability(self, t: Optional[ArrayLike] = None):
        """The average of the top event's probability of being in effect
        over ``[0, t]``, its events repaired (or tested) and new at 0; with
        ``t`` left out, its long-run value.

        Over a window, ``Q(t)`` (see ``point_unavailability``) is
        integrated on the pieces between its events' curves' bends,
        halved until the quadrature agrees with its halves', to its own
        size (so a small average keeps its digits), as
        [`mission_unavailability`][repyability.RepairableRBD.mission_unavailability]
        integrates a diagram's. In the long run it is the steady state
        (each event's ``MTTR / (MTTF + MTTR)``), or with tested events
        the average over the tests' common period (each event's ``1 -
        exp(-lambda u)`` at a time ``u`` since its test), as
        [`mean_unavailability`][repyability.RepairableRBD.mean_unavailability]
        gives a diagram's: the PFDavg of a safety function.

        Parameters
        ----------
        t : array_like, optional
            The window/s' ends, 0 or more: a number or an array. By
            default None: the long-run value.

        Returns
        -------
        float or numpy.ndarray
            The average, a float for a number ``t`` (or none) and an array
            for an array.

        Raises
        ------
        ValueError
            If the tree's events are not repaired (a ``Refused``), or a
            time is negative.
        NotImplementedError
            In the long run, for a tested event whose tests take time,
            as the diagram's long-run values refuse it, or a life that is
            not repaired (which has no long run); and as for
            ``point_unavailability``.

        Examples
        --------
        A unit failing at rate 0.001, its failures hidden until a test
        every 100 hours (taking no time): its average unavailability over
        the interval is ``1 - (1 - exp(-0.1)) / 0.1``, about 0.04837.

        >>> import surpyval as surv
        >>> from repyability import FaultTree
        >>> sensor = {
        ...     "reliability": surv.Exponential.from_params([0.001]),
        ...     "repairability": "instant",
        ...     "inspection": {"interval": 100.0},
        ... }
        >>> tree = FaultTree({"no trip": ("or", ["sensor"])},
        ...                  {"sensor": sensor})
        >>> round(tree.mean_unavailability(100.0), 5)
        0.04837
        >>> round(tree.mean_unavailability(), 5)
        0.04837
        """
        if t is None:
            self._refuse("mean_unavailability")
            self._refuse_unrepaired("long run")
            _, repaired = self._solved()
            return float(repaired.mean_unavailability())
        times, shape = self._repaired_times(t, "mean_unavailability")
        _, repaired = self._solved()
        return self._out(repaired.mission_unavailability(times), shape)

    def failure_frequency(self, t: ArrayLike):
        """The top event's failure frequency at ``t``, ``w(t)``: its
        expected occurrences per unit time then, its events repaired (or
        tested) and new at 0.

        An event's failure starts the top event when the event is
        critical then: when the top event is not in effect with it up and
        is with it down. The events failing and being repaired
        independently, that is so with probability ``I_B^i(t)``, its
        Birnbaum importance at the events' probabilities of being down
        then, so

        ```text
        w(t) = sum_i I_B^i(t) w_i(t)
        ```

        ``w_i(t)`` the event's failure intensity: ``lambda (1 - q_i(t))``
        for one of constant failure rate (it fails only while it works),
        else its life's density at ``t`` and the failures of the units
        that have followed the first by then, from its renewal equation
        on a grid. With common-cause groups over the
        repaired events, the events outside the groups count so, their
        importance taken over the groups' joint states at ``t`` (from the
        groups' chains), and each of the groups' causes (a member's own
        included) adds its rate times the rise in the top event's
        probability its strike makes then. Dynamic gates, and events that
        wait for one of too few ``repair_crews``, are one event each part,
        whose intensity is its Markov chain's rate into the states in which
        the part is in effect. Its integral is
        ``expected_failures``, and its long-run value
        ``system_failure_frequency``. A failure at an exact time (a unit
        dead on arrival, a life known exactly) has no rate: it is counted
        by ``expected_failures``, not here.

        Where an event's own rate starts infinite as it starts to be
        critical (two alike Weibull lives of shape under 1 side by side,
        at 0), it is the limit just after, and ``nan`` where that cannot
        be told.

        Parameters
        ----------
        t : array_like
            Time/s, 0 or more: a number or an array.

        Returns
        -------
        float or numpy.ndarray
            ``w(t)``, a float for a number ``t`` and an array for an
            array.

        Raises
        ------
        ValueError
            If the tree's events are not repaired (a ``Refused``), or a
            time is negative.
        NotImplementedError
            For a tree with NOT gates, whose top event can also start
            when an event is repaired (but with too few ``repair_crews``,
            whose chain counts those starts); with common-cause groups whose
            chains do not cover their members (lives that are not
            exponential); and as for ``point_unavailability``.

        Examples
        --------
        Either of two events, failing at rates 0.01 and 0.02 and repaired
        at rate 0.5, in the long run: ``w = (1 - q2) w1 + (1 - q1) w2``,
        ``w_i = lambda_i (1 - q_i)``.

        >>> import surpyval as surv
        >>> from repyability import FaultTree
        >>> E = surv.Exponential.from_params
        >>> tree = FaultTree(
        ...     {"top": ("or", ["a", "b"])},
        ...     {"a": {"reliability": E([0.01]), "repairability": E([0.5])},
        ...      "b": {"reliability": E([0.02]), "repairability": E([0.5])}},
        ... )
        >>> round(tree.failure_frequency(1000.0), 6)
        0.028281
        >>> round(tree.system_failure_frequency(), 6)
        0.028281
        """
        times, shape = self._repaired_times(t, "failure_frequency")
        _, repaired = self._solved()
        return self._out(repaired.failure_frequency(times), shape)

    def expected_failures(self, t: ArrayLike):
        """The expected number of times the top event starts in ``[0,
        t)``, its events repaired (or tested) and new at 0: the integral
        of ``failure_frequency``, as
        [`expected_failures`][repyability.RepairableRBD.expected_failures]
        counts a diagram's system failures (each event's expected
        failures from its renewal equation, weighed by its Birnbaum
        importance over time, and extended exactly once the events'
        curves have settled).

        Parameters
        ----------
        t : array_like
            The window/s' ends, 0 or more: a number or an array.

        Returns
        -------
        float or numpy.ndarray
            The expected count, a float for a number ``t`` and an array for
            an array.

        Raises
        ------
        ValueError
            If the tree's events are not repaired (a ``Refused``), or a
            time is negative.
        NotImplementedError
            For a tree with NOT gates (see ``failure_frequency``).

        Examples
        --------
        One event failing at rate 0.01, repaired at rate 0.5: ``(lambda mu
        / (lambda + mu)) t + (lambda / (lambda + mu)) ** 2 (1 - exp(-(lambda
        + mu) t))``.

        >>> import surpyval as surv
        >>> from repyability import FaultTree
        >>> E = surv.Exponential.from_params
        >>> tree = FaultTree(
        ...     {"top": ("or", ["a"])},
        ...     {"a": {"reliability": E([0.01]), "repairability": E([0.5])}},
        ... )
        >>> round(tree.expected_failures(100.0), 5)
        0.98078
        """
        times, shape = self._repaired_times(t, "expected_failures")
        _, repaired = self._solved()
        return self._out(repaired.expected_failures(times), shape)

    def system_failure_frequency(self) -> float:
        """The top event's long-run failure frequency: its expected
        occurrences per unit time once its repaired (or tested) events
        have settled, ``sum_i I_B^i w_i`` at their long-run values (see
        ``failure_frequency``), as
        [`system_failure_frequency`][repyability.RepairableRBD.system_failure_frequency]
        gives a diagram's.

        Returns
        -------
        float
            Expected occurrences per unit time, in the long run.

        Raises
        ------
        ValueError
            If the tree's events are not repaired (a ``Refused``).
        NotImplementedError
            For a tree with NOT gates (see ``failure_frequency``), or a
            life that is not repaired (which has no long run).

        Examples
        --------
        Both of two events, failing at rates 0.01 and 0.02 and repaired
        at rate 0.5: ``q1 w2 + q2 w1``.

        >>> import surpyval as surv
        >>> from repyability import FaultTree
        >>> E = surv.Exponential.from_params
        >>> tree = FaultTree(
        ...     {"top": ("and", ["a", "b"])},
        ...     {"a": {"reliability": E([0.01]), "repairability": E([0.5])},
        ...      "b": {"reliability": E([0.02]), "repairability": E([0.5])}},
        ... )
        >>> f"{tree.system_failure_frequency():.6e}"
        '7.541478e-04'
        """
        self._refuse("system_failure_frequency")
        _, repaired = self._solved()
        return float(repaired.system_failure_frequency())

    def vesely_rate(self, t: Optional[ArrayLike] = None):
        """How often the top event occurs per unit of time at ``t``, given
        that it is not in effect then (the Vesely rate, or conditional
        failure intensity); with ``t`` left out, in the long run.

        It is the failure frequency over the probability that the top event
        is not in effect, ``lambda_V(t) = w(t) / (1 - Q(t))`` (see
        ``failure_frequency`` and ``point_unavailability``), as
        [`vesely_rate`][repyability.RepairableRBD.vesely_rate] gives a
        diagram's, which says how it differs from a hazard rate.

        Parameters
        ----------
        t : array_like, optional
            Time/s, 0 or more: a number or an array. By default None: the
            long-run rate.

        Returns
        -------
        float or numpy.ndarray
            Expected occurrences per unit of the time the top event is not
            in effect: a float for a number ``t`` (or none), an array for an
            array; ``nan``, with a warning, where the chance that it is not
            in effect (below some 1e-12) is lost in rounding.

        Raises
        ------
        ValueError
            If the tree's events are not repaired (a ``Refused``; its
            hazard rate is ``hf``), or a time is negative.
        NotImplementedError
            As for ``failure_frequency``; in the long run, as for
            ``system_failure_frequency``.

        Examples
        --------
        Two pumps that fail at rate 0.1 and are repaired at rate 1, the top
        event both down: in the long run ``2 * 0.1**2 / (1 + 2 * 0.1)``.

        >>> import surpyval as surv
        >>> from repyability import FaultTree
        >>> E = surv.Exponential.from_params
        >>> pump = {"reliability": E([0.1]), "repairability": E([1.0])}
        >>> tree = FaultTree(
        ...     {"no flow": ("and", ["a", "b"])}, {"a": pump, "b": pump}
        ... )
        >>> round(tree.vesely_rate(), 5), round(tree.vesely_rate(1.0), 5)
        (0.01667, 0.01144)
        """
        if t is None:
            self._refuse("vesely_rate")
            self._refuse_unrepaired("long run")
            _, repaired = self._solved()
            return repaired.vesely_rate()
        times, shape = self._repaired_times(t, "vesely_rate")
        _, repaired = self._solved()
        return self._out(repaired.vesely_rate(x=times), shape)

    def availability(
        self,
        t_simulation: float,
        mc_samples: int = 10_000,
        seed=None,
    ) -> "AvailabilityResult":
        """Simulate the tree over ``[0, t_simulation]``, its events
        repaired and new at 0: when the top event starts and stops, and how
        long it is in effect, history by history.

        Each event's lives and repair times are drawn from its models,
        whatever they are, and every gate is followed through them, dynamic
        gates included, with the events waiting for a crew where
        ``repair_crews`` are too few (by the guide's
        [rules](../guide/fault-trees.md#dynamic-gates-over-repaired-events)).
        An event given as a probability is down for good, or never, in each
        history; one given as a lifetime model fails once. The exact values
        over time (``point_unavailability``, ``mean_unavailability``,
        ``expected_failures``, ...) are the means of what is simulated
        here, where the tree gives them.

        Parameters
        ----------
        t_simulation : float
            The length of the window each history covers.
        mc_samples : int, optional
            The number of histories, by default 10,000.
        seed : int, optional
            Seeds a reproducible run, by default None. An event draws the
            numbers a [`RepairableRBD`][repyability.RepairableRBD]'s
            component of its name does.

        Returns
        -------
        AvailabilityResult
            As a diagram's (see
            [`AvailabilityResult`][repyability.AvailabilityResult]): the
            system is up while the top event is not in effect, its failures
            are the top event's occurrences and its nodes the events. It
            has no ``criticalities``.

        Raises
        ------
        ValueError
            If the tree's events are not repaired (a ``Refused``), or
            ``t_simulation`` or ``mc_samples`` is not positive.
        NotImplementedError
            For common-cause groups, an event that is a Markov component, a
            model that cannot be drawn from its quantile function, or tests
            that take time, can miss a failure, or are of an event that may
            wait for a crew or is a unit of a SPARE gate.

        Examples
        --------
        A standby pump takes over while the duty pump is repaired; lives
        that wear out, and repairs of a fixed length. In 2000 years the
        flow stops 112 times, for 0.71 h a year:

        >>> import surpyval as surv
        >>> from repyability import FaultTree
        >>> pump = {
        ...     "reliability": surv.Weibull.from_params([1000, 2]),
        ...     "repairability": surv.ExactEventTime.from_params(24),
        ... }
        >>> tree = FaultTree(
        ...     {"no flow": ("spare", ["duty", "standby"])},
        ...     {"duty": pump, "standby": pump},
        ... )
        >>> result = tree.availability(8760.0, mc_samples=2000, seed=1)
        >>> result.system_failures, round(result.system_downtime / 2000, 2)
        (112, 0.71)
        """
        self._refuse("availability")
        return self._simulation().availability(
            simulation_window(t_simulation),
            whole_number(mc_samples, "mc_samples"),
            entropy_of(seed),
        )

    def occurs(self, events: Collection[Hashable]) -> bool:
        """Whether the top event occurs when exactly ``events`` have.

        Parameters
        ----------
        events : Collection[Hashable]
            The basic events that have occurred; every other has not. A
            component that level gates ask about is named with the level it
            is at, or worse than: ``("pump", 60.0)``.

        Returns
        -------
        bool
            Whether the top event occurs.

        Raises
        ------
        ValueError
            If an event is unknown.

        Examples
        --------
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("vote", 2, ["a", "b", "c"])},
        ...     {"a": 0.1, "b": 0.1, "c": 0.1},
        ... )
        >>> tree.occurs({"a"}), tree.occurs({"a", "c"})
        (False, True)
        """
        self._refuse("occurs")
        # A bare string is one event's name, not its characters (#225).
        occurred: set = {events} if isinstance(events, str) else set(events)
        unknown = occurred - set(self._leaves)
        if unknown:
            raise ValueError(
                f"Unknown event(s) {sorted(map(str, unknown))}."
                + self._levels.names(unknown)
            )
        return not self._decomposition.works(
            {e: e not in occurred for e in self._leaves}
        )

    # -- cut sets ----------------------------------------------------------

    def minimal_cut_sets(
        self, max_order: Optional[int] = None
    ) -> List[frozenset]:
        """The minimal cut sets: the smallest sets of basic events whose
        joint occurrence makes the top event occur.

        Parameters
        ----------
        max_order : int, optional
            List those of at most this many events (a cut set's *order*):
            1 the single points of failure, 2 the pairs too. The larger
            ones are dropped as they grow past it, so a tree with too many
            cut sets to list still gives its small ones. By default all.

        Returns
        -------
        list of frozenset
            The minimal cut sets, smallest first (then by name).

        Raises
        ------
        ValueError
            If ``max_order`` is not a whole number of at least 1.

        Examples
        --------
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("vote", 2, ["a", "b", "c"])},
        ...     {"a": 0.1, "b": 0.1, "c": 0.1},
        ... )
        >>> [sorted(c) for c in tree.minimal_cut_sets()]
        [['a', 'b'], ['a', 'c'], ['b', 'c']]
        """
        self._refuse("minimal_cut_sets")
        if max_order is not None:
            max_order = whole_number(max_order, "max_order")
            return sorted(
                self._decomposition.cut_sets(max_order), key=_sort_key
            )
        if self._cut_sets is None:
            self._cut_sets = sorted(
                self._decomposition.cut_sets(), key=_sort_key
            )
        return list(self._cut_sets)

    def get_min_cut_sets(self) -> set:
        """The minimal cut sets as a set, as an RBD's ``get_min_cut_sets``
        gives them (``minimal_cut_sets`` lists them).

        Returns
        -------
        set of frozenset
            The minimal cut sets.
        """
        self._refuse("get_min_cut_sets")
        return set(self.minimal_cut_sets())

    def get_min_path_sets(self) -> set:
        """The minimal path sets as a set, as an RBD's
        ``get_min_path_sets(include_in_out_nodes=False)`` gives them
        (``minimal_path_sets`` lists them).

        Returns
        -------
        set of frozenset
            The minimal path sets.
        """
        self._refuse("get_min_path_sets")
        return set(self.minimal_path_sets())

    def minimal_path_sets(self) -> List[frozenset]:
        """The minimal path sets: the smallest sets of basic events whose
        not occurring keeps the top event from occurring.

        Returns
        -------
        list of frozenset
            The minimal path sets, smallest first (then by name).

        Examples
        --------
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("or", ["a", "both"]), "both": ("and", ["b", "c"])},
        ...     {"a": 0.1, "b": 0.1, "c": 0.1},
        ... )
        >>> [sorted(p) for p in tree.minimal_path_sets()]
        [['a', 'b'], ['a', 'c']]
        """
        self._refuse("minimal_path_sets")
        return sorted(self._decomposition.path_sets(), key=_sort_key)

    def prime_implicants(self) -> List["PrimeImplicant"]:
        """The prime implicants: the smallest combinations of basic events
        occurring, and of events not occurring, that make the top event
        occur.

        For a tree with NOT gates (non-coherent) they take the place of the
        minimal cut sets, which such a tree does not have: an event not
        occurring can be what brings the top event about. For a tree
        without, they are the minimal cut sets, with no event required not
        to occur. Found from the tree's binary decision diagram, by the
        recursion of Coudert and Madre, every one of them (including those
        that the gates do not spell out, the consensus of two others).

        Returns
        -------
        list of PrimeImplicant
            Each with the events that ``occurred`` and those that
            ``not_occurred`` (see
            [`PrimeImplicant`][repyability.PrimeImplicant]), smallest
            first (then by name).

        Raises
        ------
        NotImplementedError
            For a tree with dynamic gates, or common-cause groups.

        Examples
        --------
        The top event occurs if ``a`` and ``b`` do, or ``c`` does while
        ``a`` does not; then also whenever ``b`` and ``c`` both do,
        whatever ``a`` does:

        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {
        ...         "top": ("or", ["ab", "not a, c"]),
        ...         "ab": ("and", ["a", "b"]),
        ...         "not a, c": ("and", ["not a", "c"]),
        ...         "not a": ("not", ["a"]),
        ...     },
        ...     {"a": 0.1, "b": 0.2, "c": 0.3},
        ... )
        >>> for i in tree.prime_implicants():
        ...     print(sorted(i.occurred), sorted(i.not_occurred))
        ['a', 'b'] []
        ['b', 'c'] []
        ['c'] ['a']
        """
        from repyability._ft_logic import NonCoherent
        from repyability.rbd.results import PrimeImplicant

        self._refuse("prime_implicants")
        if self.ccf_groups:
            raise NotImplementedError(
                "prime_implicants() does not take common-cause groups: "
                "minimal_cut_sets() lists the tree's cut sets, and "
                "ranked_cut_sets() their probabilities with the groups."
            )
        logic = self._decomposition
        if not isinstance(logic, NonCoherent):
            logic = NonCoherent(
                {n: (g.kind, g.k, g.inputs) for n, g in self._gates.items()},
                self.events,
                self.top,
                self._post_order(self.top),
                DIAGRAM_LIMIT,
            )
        found = [
            PrimeImplicant(occurred=a, not_occurred=b)
            for a, b in logic.prime_implicants()
        ]
        return sorted(
            found,
            key=lambda i: (
                len(i.occurred) + len(i.not_occurred),
                sorted(map(str, i.occurred)),
                sorted(map(str, i.not_occurred)),
            ),
        )

    def ranked_cut_sets(
        self,
        t: Optional[float] = None,
        count: Optional[int] = None,
        *,
        max_order: Optional[int] = None,
    ) -> List["RankedCutSet"]:
        """The minimal cut sets with their probabilities, most likely first.

        A cut set's probability is that all its events occur: the product
        of theirs, or with common-cause groups, as the groups' shared
        causes add to it (a cut set of two members of a group is often the
        largest). The largest say which combinations of failures dominate
        the top event, and each one's ``share`` by how much: its
        probability over the top event's (its Fussell-Vesely share).

        Parameters
        ----------
        t : float, optional
            The time, a single number. May be left out when no event's
            probability depends on time.
        count : int, optional
            Give this many, the most likely ones. By default all.
        max_order : int, optional
            Rank those of at most this many events, the larger ones left
            out of the listing as ``minimal_cut_sets`` leaves them. By
            default all.

        Returns
        -------
        list of RankedCutSet
            In decreasing probability (ties smallest first), each the pair
            ``(events, probability)`` with its ``share`` and its ``order``
            (see [`RankedCutSet`][repyability.RankedCutSet]).

        Raises
        ------
        ValueError
            If ``t`` is not a single number, or is left out and an event's
            probability depends on time, or if ``count`` or ``max_order``
            is not a whole number of at least 1.

        Examples
        --------
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("or", ["valve", "flow"]),
        ...      "flow": ("and", ["pump 1", "pump 2"])},
        ...     {"pump 1": 0.1, "pump 2": 0.1, "valve": 0.005},
        ... )
        >>> [(sorted(c), round(p, 4)) for c, p in tree.ranked_cut_sets()]
        [(['pump 1', 'pump 2'], 0.01), (['valve'], 0.005)]
        >>> [round(c.share, 4) for c in tree.ranked_cut_sets()]
        [0.6689, 0.3344]
        """
        self._refuse("ranked_cut_sets")
        if t is not None and np.ndim(t) != 0:
            raise ValueError("t must be a single number.")
        from repyability.rbd._ccf_modules import expected_product
        from repyability.rbd.results import RankedCutSet

        if count is not None:
            count = whole_number(count, "count")
        cut_sets = self.minimal_cut_sets(max_order)
        times, _ = self._times(t)
        p, q, evaluation = self._grouped_inputs(times)
        outcomes = self._outcomes(p, q, evaluation)
        top = self._top_of(p, q, len(times), evaluation)
        ranked = []
        for events in cut_sets:
            together = np.broadcast_to(
                expected_product(events, q, outcomes), top.shape
            )
            with np.errstate(invalid="ignore"):
                share = together / top
            ranked.append(
                RankedCutSet(events, float(together[0]), float(share[0]))
            )
        # The listing is smallest first, which a tie keeps.
        ranked.sort(key=lambda cut_set: -cut_set.probability)
        return ranked[:count]

    # -- importance --------------------------------------------------------

    def _conditioned(self, times: np.ndarray) -> Tuple[Any, Any, dict]:
        """The probabilities that the top event has not occurred and that
        it has at ``times``; and for each event, first where it has not
        occurred and then where it has, the chance of that (a group
        member's, in its group) and the two probabilities given it."""
        return self._conditioned_at(len(times), *self._grouped_inputs(times))

    def _conditioned_at(
        self,
        size: int,
        p: dict,
        q: dict,
        evaluation,
        hold: Optional[Callable] = None,
    ) -> Tuple[Any, Any, dict]:
        """What ``_conditioned`` gives, from the events' ``size``
        probabilities of not having occurred ``p`` and of having ``q``, and
        the groups' ``evaluation`` at them (see ``_grouped_inputs``).
        ``hold`` gives the events' probabilities with one of them not
        occurred and occurred, by default those given that
        (``Levels.given``)."""
        given: Dict[Hashable, Any] = {}
        if evaluation is None:
            at = functools.partial(
                self._decomposition.probabilities, shape=size
            )
            for e in self._leaves:
                spared, failed = (hold or self._levels.given)(p, q, e)
                given[e] = (p[e], *at(*spared)), (q[e], *at(*failed))
            return (*at(p, q), given)
        # With common-cause groups, as the diagram's measures: a member's
        # occurrence says something of the others', so the top event's
        # probability given it is a sum over its group's shock outcomes,
        # each weighed by the member's chance of that state in it, the
        # other groups conditioned on within their modules (#219); an event
        # outside the groups is held, as without them. Repaired events'
        # groups are their chains' combinations at the times.
        for e in self._leaves:
            states = evaluation.given((e,))
            spared, failed = states[True,], states[False,]
            if e not in evaluation.group_of:
                spared, failed = (p[e], *spared[1:]), (q[e], *failed[1:])
            given[e] = spared, failed
        return (*evaluation.system(), given)

    def _critical(
        self, times: np.ndarray
    ) -> Tuple[Any, Any, Dict[Hashable, Any], dict, dict]:
        """The probabilities that the top event has not occurred and that
        it has at ``times``; each event's Birnbaum importance; and its
        probabilities of not having occurred and of having (a group
        member's, in its group).

        An importance is the structure's own derivative, as the diagram's.
        With common-cause groups or NOT gates it is how much more likely
        the top event is given the event than without it, or how much less
        likely not to have occurred where that is the smaller of the two:
        so a small one keeps its precision where the top event is all but
        certain too."""
        return self._critical_at(len(times), *self._grouped_inputs(times))

    def _critical_at(
        self, size: int, p: dict, q: dict, evaluation
    ) -> Tuple[Any, Any, Dict[Hashable, Any], dict, dict]:
        """What ``_critical`` gives, from what ``_conditioned_at`` takes."""
        birnbaum: Dict[Hashable, Any] = {}
        if evaluation is None and self.is_coherent:
            works, top, waits = self._decomposition.value_and_gradient(
                p, q, shape=size
            )
            none = np.zeros(size)
            for e in self._leaves:
                birnbaum[e] = none + waits.get(e, none)
            return works, top, birnbaum, p, q
        works, top, given = self._conditioned_at(
            size, p, q, evaluation, self._levels.beside
        )
        p, q = {}, {}
        for e, (spared, failed) in given.items():
            p[e], works_spared, top_spared = spared
            q[e], works_failed, top_failed = failed
            birnbaum[e] = np.where(
                top <= works,
                top_failed - top_spared,
                works_spared - works_failed,
            )
        return works, top, birnbaum, p, q

    def conditional_probabilities(
        self, t: Optional[ArrayLike] = None
    ) -> "ConditionalProbabilities":
        """The top event's probability, and for each basic event the top
        event's probability given that the event has occurred and given
        that it has not.

        Every importance measure of a basic event is made of these and the
        event's own probability (Birnbaum's is the difference of the two
        conditionals, but at a level of a component that has several: see
        [`ConditionalProbabilities`][repyability.ConditionalProbabilities]):
        use them for a measure of your own, or for several measures from
        one pass. With common-cause groups, a member's occurrence says
        something of the other members', so the top event's probability
        given it is summed over its group's outcomes, as the importance
        measures take it.

        Parameters
        ----------
        t : array_like, optional
            Time/s, a number or an array. May be left out when no event's
            probability depends on time.

        Returns
        -------
        ConditionalProbabilities
            ``top``, ``given_occurred`` and ``given_not_occurred`` (see
            [`ConditionalProbabilities`][repyability.ConditionalProbabilities]):
            floats for a number ``t``, arrays for an array.

        Examples
        --------
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("or", ["valve", "flow"]),
        ...      "flow": ("and", ["pump 1", "pump 2"])},
        ...     {"pump 1": 0.1, "pump 2": 0.1, "valve": 0.05},
        ... )
        >>> given = tree.conditional_probabilities()
        >>> round(given.given_occurred["pump 1"], 4)
        0.145
        >>> round(given.given_not_occurred["pump 1"], 4)
        0.05
        """
        self._refuse("conditional_probabilities")
        from repyability.rbd.results import ConditionalProbabilities

        times, shape = self._times(t)
        _, top, given = self._conditioned(times)
        not_occurred, occurred = (
            {e: states[i][2] for e, states in given.items()} for i in (0, 1)
        )
        return ConditionalProbabilities(
            top=self._out(top, shape),
            given_occurred=self._out(occurred, shape),
            given_not_occurred=self._out(not_occurred, shape),
        )

    def importances(
        self, t: Optional[ArrayLike] = None, *, simulate: bool = False
    ) -> "ImportanceTable":
        """Every importance measure in one table.

        Calls each importance method of this model in turn (Birnbaum,
        improvement potential, risk achievement and reduction worth,
        criticality, Fussell-Vesely, differential, joint, Barlow-Proschan
        and structural, those the model has) with the arguments given, and
        gathers what they return. Each entry of ``measures`` is exactly
        the method's own result; nothing is computed a second way. A
        measure this model cannot work out is named under ``refused`` with
        the reason its method gives (as
        [`analysis_routes`][repyability.FaultTree.analysis_routes] has it), and
        a measure only a simulation gives is listed there as simulated
        unless ``simulate=True``.

        Parameters
        ----------
        t : array_like, optional
            The time/s, as for each measure. May be left out when no
            event's probability depends on time.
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

        Examples
        --------
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("or", ["valve", "flow"]),
        ...      "flow": ("and", ["pump 1", "pump 2"])},
        ...     {"pump 1": 0.1, "pump 2": 0.1, "valve": 0.05},
        ... )
        >>> table = tree.importances()
        >>> sorted(table.measures)[:2]
        ['birnbaum_importance', 'criticality_importance']
        >>> sorted(table.refused)
        ['barlow_proschan_importance']
        >>> table.rows()[2]["component"]
        'valve'
        """
        from repyability.rbd import _importances

        calls = {
            name: (lambda name: lambda: getattr(self, name)(t))(name)
            for name in _importances.MEASURES
            if name != "structural_importance"
        }
        calls["structural_importance"] = self.structural_importance
        return _importances.table(self, calls, simulate)

    def birnbaum_importance(self, t: Optional[ArrayLike] = None) -> dict:
        """Birnbaum importance of each basic event.

        In the guide's Greeks it is *delta*: how far the system moves with each
        basic event (see [Sensitivities: the Greeks](../guide/greeks.md)).

        ``P(top | e occurred) - P(top | e did not)``: how much the top event
        probability depends on the event, the rate at which it rises with
        the event's probability.

        Of a component at several levels, the event ``(component, level)``
        has the importance of the level itself (Griffith, 1980):
        ``P(top | component at level) - P(top | component one level
        better)``, of the levels that the tree asks about. (Given only that
        the component is at the level or worse, it may be worse: see
        [`conditional_probabilities`][repyability.FaultTree.conditional_probabilities].)

        Parameters
        ----------
        t : array_like, optional
            Time/s, a number or an array. May be left out when no event's
            probability depends on time.

        Returns
        -------
        dict
            ``{event: importance}``: floats for a number ``t``, arrays for
            an array.

        Examples
        --------
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("or", ["valve", "flow"]),
        ...      "flow": ("and", ["pump 1", "pump 2"])},
        ...     {"pump 1": 0.1, "pump 2": 0.1, "valve": 0.05},
        ... )
        >>> {e: round(v, 4) for e, v in tree.birnbaum_importance().items()}
        {'pump 1': 0.095, 'pump 2': 0.095, 'valve': 0.99}
        """
        self._refuse("birnbaum_importance")
        times, shape = self._times(t)
        _, _, birnbaum, _, _ = self._critical(times)
        return self._out(birnbaum, shape)

    def criticality_importance(
        self, t: Optional[ArrayLike] = None, kind: str = "failure"
    ) -> dict:
        """Criticality importance of each basic event.

        ``kind="failure"`` (the default): ``I_B(e) * P(e) / P(top)``, the
        probability that the event has occurred and is critical, given
        that the top event has occurred, so the share of the top event it
        accounts for; ``nan`` where the top event cannot occur.
        ``kind="success"``: ``I_B(e) * (1 - P(e)) / (1 - P(top))``, the
        probability that the event has not occurred and is critical, given
        that the top event has not, as
        [`NonRepairableRBD.criticality_importance`][repyability.NonRepairableRBD.criticality_importance]
        defines both forms; ``nan`` where the top event is certain.

        Parameters
        ----------
        t : array_like, optional
            Time/s, a number or an array. May be left out when no event's
            probability depends on time.
        kind : str, optional
            ``"failure"`` (the default) or ``"success"``.

        Returns
        -------
        dict
            ``{event: importance}``: floats for a number ``t``, arrays for
            an array.

        Raises
        ------
        ValueError
            If ``kind`` is neither "failure" nor "success", or ``t`` is
            left out and an event's probability depends on time.

        Examples
        --------
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("or", ["valve", "flow"]),
        ...      "flow": ("and", ["pump 1", "pump 2"])},
        ...     {"pump 1": 0.1, "pump 2": 0.1, "valve": 0.05},
        ... )
        >>> {e: round(v, 4) for e, v in tree.criticality_importance().items()}
        {'pump 1': 0.1597, 'pump 2': 0.1597, 'valve': 0.8319}
        """
        self._refuse("criticality_importance")
        one_of("kind", kind, ("failure", "success"))
        times, shape = self._times(t)
        works, top, birnbaum, p, q = self._critical(times)
        system, member = (works, p) if kind == "success" else (top, q)
        return self._out(
            _measures.criticality_importance(birnbaum, member, system), shape
        )

    def risk_achievement_worth(self, t: Optional[ArrayLike] = None) -> dict:
        """Risk achievement worth of each basic event.

        ``P(top | e occurred) / P(top)``: how many times more likely the top
        event is once the event has occurred.

        Parameters
        ----------
        t : array_like, optional
            Time/s, a number or an array. May be left out when no event's
            probability depends on time.

        Returns
        -------
        dict
            ``{event: importance}``: floats for a number ``t``, arrays for
            an array.

        Examples
        --------
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("or", ["valve", "flow"]),
        ...      "flow": ("and", ["pump 1", "pump 2"])},
        ...     {"pump 1": 0.1, "pump 2": 0.1, "valve": 0.05},
        ... )
        >>> {e: round(v, 2) for e, v in tree.risk_achievement_worth().items()}
        {'pump 1': 2.44, 'pump 2': 2.44, 'valve': 16.81}
        """
        self._refuse("risk_achievement_worth")
        times, shape = self._times(t)
        _, top, given = self._conditioned(times)
        occurred = {e: failed[2] for e, (_, failed) in given.items()}
        return self._out(
            _measures.risk_achievement_worth(occurred, top), shape
        )

    def risk_reduction_worth(self, t: Optional[ArrayLike] = None) -> dict:
        """Risk reduction worth of each basic event.

        ``P(top) / P(top | e did not occur)``: the factor by which the top
        event would be less likely if the event could not occur.

        Parameters
        ----------
        t : array_like, optional
            Time/s, a number or an array. May be left out when no event's
            probability depends on time.

        Returns
        -------
        dict
            ``{event: importance}``: floats for a number ``t``, arrays for
            an array (``inf`` where preventing the event would make the top
            event impossible).

        Examples
        --------
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("or", ["valve", "flow"]),
        ...      "flow": ("and", ["pump 1", "pump 2"])},
        ...     {"pump 1": 0.1, "pump 2": 0.1, "valve": 0.05},
        ... )
        >>> {e: round(v, 3) for e, v in tree.risk_reduction_worth().items()}
        {'pump 1': 1.19, 'pump 2': 1.19, 'valve': 5.95}
        """
        self._refuse("risk_reduction_worth")
        times, shape = self._times(t)
        _, top, given = self._conditioned(times)
        not_occurred = {e: spared[2] for e, (spared, _) in given.items()}
        return self._out(
            _measures.risk_reduction_worth(top, not_occurred), shape
        )

    def fussell_vesely(
        self,
        t: Optional[ArrayLike] = None,
        fv_type: str = "c",
        method: str = "exact",
    ) -> dict:
        """Fussell-Vesely importance of each basic event.

        The share of the top event probability carried by the minimal cut
        sets that contain the event: the probability that one of them has
        occurred (every event in it), over the top event probability, as
        ``NonRepairableRBD.fussell_vesely`` computes it. It is exact, and
        between 0 and 1, by default; ``method="rare_event"`` sums the cut
        sets' probabilities instead (the rare-event approximation of their
        union, as many PRA tools report it), which can exceed 1 when the
        events are not rare. ``nan`` where the top event cannot occur.
        With ``fv_type="p"`` the minimal path sets (see
        [`minimal_path_sets`][repyability.FaultTree.minimal_path_sets])
        take the place of the cut sets, as the diagram's ``fv_type="p"``
        does: the probability that every event of some path set
        containing the event has occurred.

        Parameters
        ----------
        t : array_like, optional
            Time/s, a number or an array. May be left out when no event's
            probability depends on time.
        fv_type : str, optional
            ``"c"`` (the cut sets, the default) or ``"p"`` (the path
            sets).
        method : str, optional
            ``"exact"`` (the default) or ``"rare_event"``.

        Returns
        -------
        dict
            ``{event: importance}``: floats for a number ``t``, arrays for
            an array.

        Raises
        ------
        ValueError
            If ``fv_type`` is not "c" or "p", ``method`` is not "exact" or
            "rare_event", or ``t`` is left out and an event's probability
            depends on time.

        Examples
        --------
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("or", ["valve", "flow"]),
        ...      "flow": ("and", ["pump 1", "pump 2"])},
        ...     {"pump 1": 0.1, "pump 2": 0.1, "valve": 0.05},
        ... )
        >>> {e: round(v, 4) for e, v in tree.fussell_vesely().items()}
        {'pump 1': 0.1681, 'pump 2': 0.1681, 'valve': 0.8403}
        """
        self._refuse("fussell_vesely")
        if fv_type not in ("c", "p"):
            raise ValueError(
                "fv_type must be either 'c' (cut-set) or 'p' (path-set), "
                f"fv_type={fv_type!r} was given."
            )
        if fv_type == "p" and self._levels:
            raise NotImplementedError(
                "fussell_vesely(fv_type='p') is not available for a tree with "
                "level gates, whose path sets are not worked out. Leave "
                "fv_type out, for the cut sets'."
            )
        one_of("method", method, ("exact", "rare_event"))
        from repyability.rbd._ccf_modules import expected_product

        times, shape = self._times(t)
        p, q, evaluation = self._grouped_inputs(times)
        size = len(times)
        top = self._top_of(p, q, size, evaluation)
        share = {e: np.zeros(size) for e in self._leaves}
        # The common-cause groups each conditioned on within the smallest
        # module holding its members (#219). The path sets are the dual
        # structure's cut sets.
        if method == "exact":
            structure = self._decomposition
            if fv_type == "p":
                structure = structure.dual()
            failed = (
                self._grouped_inputs(times, structure)[2].failed_cut_sets()
                if self.ccf_groups
                else structure.failed_cut_sets(p, q, shape=size)
            )
            for e, probability in failed.items():
                share[e] = share[e] + probability
        else:
            outcomes = self._outcomes(p, q, evaluation)
            sets = (
                self.minimal_cut_sets()
                if fv_type == "c"
                else self.minimal_path_sets()
            )
            for members in sets:
                probability = expected_product(members, q, outcomes)
                for e in self._levels.within(members):
                    share[e] = share[e] + probability
        return self._out(_measures.fussell_vesely(share, top), shape)

    def differential_importance(
        self,
        t: Optional[ArrayLike] = None,
        *,
        change: str = "uniform",
        kind: str = "failure",
        groups: Optional[Mapping[Hashable, Collection[Hashable]]] = None,
    ) -> dict:
        """Each basic event's share of the change in the top event
        probability when they all change together: the differential
        importance measure (DIM, Borgonovo & Apostolakis, 2001).

        In the guide's Greeks it is *DIM*, the shares of a change (see
        [Sensitivities: the Greeks](../guide/greeks.md)).

        ``DIM_e = dP/dq_e dq_e / sum_f dP/dq_f dq_f``, with ``q_e`` the
        events' probabilities, so the shares add up to 1, and a group's
        share is the sum of its members' (``groups``): what share of a
        possible gain lies in the pumps, say. ``change="uniform"`` moves
        every probability by as much, which shares out the Birnbaum
        importance; ``"proportional"`` each by the same fraction of
        itself, which shares out the criticality importance. With
        common-cause groups, a member's measures are conditioned through
        the groups' outcomes, as ``birnbaum_importance`` and
        ``criticality_importance`` work them out. NaN where the shares'
        total is 0 (the top event cannot occur, or cannot be helped).

        Parameters
        ----------
        t : array_like, optional
            Time/s, a number or an array. May be left out when no event's
            probability depends on time.
        change : str, optional
            ``"uniform"`` (the default) or ``"proportional"``.
        kind : str, optional
            With ``change="proportional"``, the criticality importance
            shared out: ``"failure"`` (the default) or ``"success"`` (see
            ``criticality_importance``), as
            ``NonRepairableRBD.differential_importance`` takes it.
        groups : dict, optional
            ``{name: events}``: each group's share, the sum of its events',
            instead of each event's.

        Returns
        -------
        dict
            ``{event: share}``, or ``{group: share}`` with ``groups``:
            floats for a number ``t``, arrays for an array.

        Raises
        ------
        ValueError
            If ``change`` is not "uniform" or "proportional", ``kind`` is
            not "failure" or "success", a group names an unknown event, or
            ``t`` is left out and an event's probability depends on time.

        Examples
        --------
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("or", ["valve", "flow"]),
        ...      "flow": ("and", ["pump 1", "pump 2"])},
        ...     {"pump 1": 0.1, "pump 2": 0.1, "valve": 0.05},
        ... )
        >>> shares = tree.differential_importance(
        ...     groups={"pumps": ["pump 1", "pump 2"], "valve": ["valve"]}
        ... )
        >>> {g: round(v, 4) for g, v in shares.items()}
        {'pumps': 0.161, 'valve': 0.839}
        """
        self._refuse("differential_importance")
        from repyability.rbd._differential import CHANGES, shares

        if change not in CHANGES:
            raise ValueError(
                f"change must be 'uniform' (every event's probability moved "
                f"by as much) or 'proportional' (each by the same fraction "
                f"of itself), got {change!r}."
            )
        one_of("kind", kind, ("failure", "success"))
        if change == "uniform":
            values = self.birnbaum_importance(t)
        else:
            values = self.criticality_importance(t, kind=kind)
        return shares(values, groups, scalar=t is None or np.ndim(t) == 0)

    def joint_importance(self, t: Optional[ArrayLike] = None) -> dict:
        """The joint (second-order) importance of each pair of basic events:
        whether preventing the two together is worth more than
        preventing each.

        In the guide's Greeks it is *gamma*: complements or substitutes (see
        [Sensitivities: the Greeks](../guide/greeks.md)).

        ``JRI(e, f) = -d2P / dq_e dq_f``, ``P`` the top event probability
        and ``q`` the events' probabilities: how much event ``f``'s
        Birnbaum importance falls when event ``e`` goes from occurring to
        not. It is the joint importance of the diagram the tree describes
        (see ``to_rbd``), in its reliability. Positive, the two are
        complements, as under an OR gate: preventing either makes
        preventing the other worth more. Negative, they are substitutes, as
        under an AND gate: either one prevented keeps the gate from
        occurring. Exact, from the top event probability with both events
        held, as the tree is multilinear in the events. With common-cause
        groups, the top event probability given each of the pair occurring
        and not is conditioned on their states, as ``birnbaum_importance``
        conditions on one (two members of one group on their joint state),
        and an event outside the groups is held.

        Parameters
        ----------
        t : array_like, optional
            Time/s, a number or an array. May be left out when no event's
            probability depends on time.

        Returns
        -------
        dict
            ``{(e, f): JRI}`` for each pair once, its events' names in
            order as text, and found either way round (the measure is
            symmetric): floats for a number ``t``, arrays for an array.

        Raises
        ------
        ValueError
            If ``t`` is left out and an event's probability depends on
            time.

        Examples
        --------
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("or", ["valve", "flow"]),
        ...      "flow": ("and", ["pump 1", "pump 2"])},
        ...     {"pump 1": 0.1, "pump 2": 0.1, "valve": 0.05},
        ... )
        >>> joint = tree.joint_importance()
        >>> round(joint[("pump 1", "pump 2")], 4)  # substitutes
        -0.95
        >>> round(joint[("pump 1", "valve")], 4)  # complements
        0.1
        """
        self._refuse("joint_importance")
        from repyability.rbd.rbd import Pairs

        times, shape = self._times(t)
        p, q, evaluation = self._grouped_inputs(times)
        size = len(times)
        events = list(self._leaves)
        if evaluation is not None:
            from repyability.rbd._ccf_modules import joint_importance

            pairs = Pairs.of(
                events, lambda e, f: joint_importance(evaluation, e, f)
            )
            return Pairs(self._out(pairs, shape))

        def importance(p_: dict, q_: dict, of: list) -> dict:
            out = {}
            for f in of:
                (p_not, q_not), (p_f, q_f) = self._levels.beside(p_, q_, f)
                occurred = self._top(p_f, q_f, size)
                out[f] = occurred - self._top(p_not, q_not, size)
            return out

        pairs = Pairs()
        for k, e in enumerate(events):
            rest = events[k + 1 :]  # noqa: E203
            if not rest:
                continue
            (p_not, q_not), (p_e, q_e) = self._levels.beside(p, q, e)
            occurring = importance(p_e, q_e, rest)
            prevented = importance(p_not, q_not, rest)
            for f in rest:
                pairs[Pairs.oriented(e, f)] = prevented[f] - occurring[f]
        return Pairs(self._out(pairs, shape))

    def structural_importance(self) -> Dict[Hashable, float]:
        """The structural importance of each basic event: the fraction of
        the states of the other events in which it is pivotal, the top
        event occurring when it has and not when it has not.

        It is the Birnbaum importance with every event's probability at
        1/2, so it depends on the gates alone, not on the events' models
        or the common-cause groups: useful at design time, before any
        data. It is the diagram's ``structural_importance`` (see
        ``to_rbd``).

        Returns
        -------
        dict
            ``{event: importance}``, each in [0, 1].

        Examples
        --------
        The valve is pivotal unless both pumps have failed (three states
        of four), and a pump when the other has failed and the valve has
        not (one of four):

        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("or", ["valve", "flow"]),
        ...      "flow": ("and", ["pump 1", "pump 2"])},
        ...     {"pump 1": 0.1, "pump 2": 0.1, "valve": 0.05},
        ... )
        >>> tree.structural_importance()
        {'pump 1': 0.25, 'pump 2': 0.25, 'valve': 0.75}
        """
        self._refuse("structural_importance")
        even = self._levels.even(self._leaves)
        _, _, given = self._conditioned_at(
            1,
            {e: 1.0 - q for e, q in even.items()},
            even,
            None,
            self._levels.beside,
        )
        return {
            e: float(np.ravel(failed[2] - spared[2])[0])
            for e, (spared, failed) in given.items()
        }

    def improvement_potential(self, t: Optional[ArrayLike] = None) -> dict:
        """The improvement potential of each basic event: ``P(top) - P(top
        | e did not occur)``, how far the top event probability would fall
        if the event could not occur. It is ``I_B(e) * q_e``, the Birnbaum
        importance times the event's probability, and is worked out as
        that product, so a small one keeps its precision; with common-cause
        groups, a member's is conditioned through the groups' outcomes, as
        ``birnbaum_importance`` is.

        Parameters
        ----------
        t : array_like, optional
            Time/s, a number or an array. May be left out when no event's
            probability depends on time.

        Returns
        -------
        dict
            ``{event: potential}``: floats for a number ``t``, arrays for
            an array.

        Raises
        ------
        ValueError
            If ``t`` is left out and an event's probability depends on
            time.

        Examples
        --------
        A valve that could not fail would take the top event from 0.0595
        to the pumps' 0.01:

        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("or", ["valve", "flow"]),
        ...      "flow": ("and", ["pump 1", "pump 2"])},
        ...     {"pump 1": 0.1, "pump 2": 0.1, "valve": 0.05},
        ... )
        >>> {e: round(v, 4) for e, v in tree.improvement_potential().items()}
        {'pump 1': 0.0095, 'pump 2': 0.0095, 'valve': 0.0495}
        """
        self._refuse("improvement_potential")
        times, shape = self._times(t)
        _, _, birnbaum, p, q = self._critical(times)
        own = _measures.improvement_potential(birnbaum, q)
        return self._out(self._levels.potentials(own, birnbaum, p, q), shape)

    def _rate_parts(
        self, t: np.ndarray, dx: float = 1e-6
    ) -> Dict[Any, np.ndarray]:
        """Each event's part in the rate of change of the probability that
        the top event has not occurred, at the times ``t``, and each
        common-cause group's under the tuple of its members (see
        ``NonRepairableRBD.reliability_rate`` and ``rate_parts``): a
        probability has no density, so no part. ``dx`` is the relative step
        of the density of an event whose model gives none."""
        from repyability.rbd._measures import density as model_density
        from repyability.rbd._measures import rate_parts

        def density(event, x: np.ndarray) -> np.ndarray:
            model = self._leaves[event]
            if isinstance(model, float):
                return np.zeros(x.shape)
            return model_density(model, x, dx)

        return rate_parts(self._system_values(), density, t)

    def barlow_proschan_importance(
        self, t: Optional[ArrayLike] = None
    ) -> dict:
        """Each basic event's Barlow-Proschan importance: the probability
        that the top event is caused by the event's occurring (Barlow &
        Proschan, 1975), given that it has occurred by ``t``, or ever.

        In the guide's Greeks it is *theta*, integrated: who caused the
        failures (see [Sensitivities: the Greeks](../guide/greeks.md)).

        An event's occurring causes the top event when the event is
        critical then, so the probability that the top event has occurred
        by ``t`` through event ``e`` is ``integral_0^t I_B^e(s) dF_e(s)``,
        its Birnbaum importance integrated (numerically) against its
        occurring, ``F_e`` its probability of having occurred. Its share of
        the sum over the events is its importance: the shares add up to 1.
        A common-cause group's part is its members' together, under the
        tuple of their names. An event given as a probability occurs at the
        start or never, so it has no share; with every event one, the
        measure is refused. It is worked out as
        [`NonRepairableRBD.barlow_proschan_importance`][repyability.NonRepairableRBD.barlow_proschan_importance]
        works out the diagram's.

        Parameters
        ----------
        t : array_like, optional
            Time/s by which the top event has occurred, a number or an
            array; by default over the whole life.

        Returns
        -------
        dict
            ``{event: share}`` (and each common-cause group's): floats for
            a number ``t`` or the whole life, arrays for an array. NaN
            where the top event cannot have occurred.

        Raises
        ------
        ValueError
            For a negative time, or if every event is a probability (the
            system then has no lifetimes).

        Examples
        --------
        Either of two exponential events, with rates 1 and 3: the second
        causes three quarters of the top events.

        >>> import surpyval as surv
        >>> from repyability import FaultTree
        >>> E = surv.Exponential.from_params
        >>> tree = FaultTree(
        ...     {"top": ("or", ["a", "b"])}, {"a": E([1.0]), "b": E([3.0])}
        ... )
        >>> shares = tree.barlow_proschan_importance()
        >>> {e: round(v, 6) for e, v in shares.items()}
        {'a': 0.25, 'b': 0.75}
        """
        self._refuse("barlow_proschan_importance")
        from repyability.rbd import _barlow_proschan

        self._require_failures()
        lives = {
            event: model
            for event, model in self.events.items()
            if not isinstance(model, float)
        }
        return _barlow_proschan.shares(self._system_values(), lives, t)

    def parameter_sensitivity(
        self, t: Optional[ArrayLike] = None, rel_step: Optional[float] = None
    ) -> Dict[Any, Dict[str, Any]]:
        """The sensitivity of the probability that the top event has not
        occurred (``sf``) to each parameter of the events' models.

        In the guide's Greeks it is the levers' *deltas* (see
        [Sensitivities: the Greeks](../guide/greeks.md)).

        For event ``e`` with parameter ``theta``, ``d sf / d theta =
        I_B(e) * d sf_e(t; theta) / d theta``: its Birnbaum importance
        times how far its model's reliability moves with the parameter,
        the latter by differences over smaller and smaller changes of the
        parameter, to no change, until they agree to 0.1% or better, as
        ``NonRepairableRBD.parameter_sensitivity`` works out the diagram's
        (one-sided at the end of the parameter's range; nan, with a
        warning, where they do not agree). An event given as a probability
        has one parameter, ``p``, the probability (as a
        ``FixedEventProbability`` names it). The members of a common-cause
        group carry one model, so its parameters are reported once, under
        the tuple of the members, each moved for every member at once, and
        so are the group's own (``"ccf_beta"``, and an
        [`MGL`][repyability.MGL] model's ``"ccf_gamma"``, ...), each
        differenced in the same way on the exact probabilities with the
        groups. ``levers()`` lists the parameters, with their values and
        ranges, and ``with_levers`` builds the tree with them moved.

        Parameters
        ----------
        t : array_like, optional
            Time/s, a number or an array. May be left out when no event's
            probability depends on time.
        rel_step : float, optional
            The first and largest change of each parameter, as a share of
            its size (its value; 1 for the log of a time; for one at 0 the
            end of its range, or 1), by default 0.01. The slopes do not
            turn on it.

        Returns
        -------
        dict
            ``{event: {parameter: sensitivity}}``, by surpyval's parameter
            names, a common-cause group's under the tuple of its members:
            floats for a number ``t``, arrays for an array.

        Raises
        ------
        ValueError
            If ``t`` is left out and an event's probability depends on
            time.

        Examples
        --------
        One exponential event: ``R = exp(-rate t)``, so ``dR/d rate = -t
        exp(-rate t)``, about -9.048 at ``t = 10`` with rate 0.01:

        >>> import surpyval as surv
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("or", ["c"])},
        ...     {"c": surv.Exponential.from_params([0.01])},
        ... )
        >>> sens = tree.parameter_sensitivity(10)
        >>> {name: round(v, 3) for name, v in sens["c"].items()}
        {'failure_rate': -9.048}
        """
        self._refuse("parameter_sensitivity")
        from repyability.rbd import _sensitivity, _slopes
        from repyability.rbd.ccf import CCFGroup

        first = _slopes.first_step(rel_step)
        times, shape = self._times(t)
        size = len(times)
        _, _, birnbaum, _, _ = self._critical(times)
        p, q = self._event_probabilities(times)
        groups = list(self.ccf_groups)
        group_of = {m: g for g in groups for m in g.members}

        found: Dict[Any, Dict[str, np.ndarray]] = {}
        for event in self.events:
            model = self._event_model(event)

            def alone(model, which=..., event=event):
                return _sensitivity._outcomes(event, model, times[which])

            if event not in group_of:
                if _ft_levels.is_distribution(model):
                    continue  # the levels' probabilities are no levers
                # Its parameters move every event the tree has in its place.
                moved = [
                    _sensitivity._element_slopes(
                        birnbaum[leaf],
                        model,
                        lambda model, which=..., at=at: alone(
                            at(model), which
                        ),
                        first,
                    )
                    for leaf, at in self._levels.asked(event).items()
                ]
                found[event] = {
                    name: sum((slopes[name] for slopes in moved), np.zeros(()))
                    for name in moved[0]
                }
                continue
            group = group_of[event]
            if event != group.members[0]:
                continue
            index = next(i for i, g in enumerate(groups) if g is group)

            def system(members=None, model=None, group=group, index=index):
                given, failing = p, q
                if members is not None:
                    works, fails = members
                    given = {**p, **{m: works for m in group.members}}
                    failing = {**q, **{m: fails for m in group.members}}
                trial = groups
                if model is not None:
                    trial = list(groups)
                    trial[index] = CCFGroup(group.members, model)
                up, down = self._evaluation(
                    given, failing, size, groups=trial
                ).system()
                return (
                    np.broadcast_to(np.asarray(up, dtype=float), (size,)),
                    np.broadcast_to(np.asarray(down, dtype=float), (size,)),
                )

            found[tuple(group.members)] = _sensitivity._group_slopes(
                system, group, model, alone, first
            )
        out = {
            key: {name: self._out(v, shape) for name, v in slopes.items()}
            for key, slopes in found.items()
            if slopes
        }
        _slopes.warn_undefined(out, np.reshape(times, shape), "t")
        return out

    def levers(self) -> List["Lever"]:
        """The parameters ``parameter_sensitivity`` moves, in the order it
        reports them: each event's model's, by surpyval's names (``p``
        for an event given as a probability), and each common-cause
        group's under the tuple of its members (the one model its members
        carry, then its own, ``"ccf_beta"``, ...), each a
        [`Lever`][repyability.Lever] with its value and range, as a
        diagram's ``levers()`` lists them. Nothing is worked out;
        [`with_levers`][repyability.FaultTree.with_levers] sets them. The
        levers are the events' models' own parameters: those of the units
        inside a composite model (a ``StandbyModel``, a
        ``LoadSharingModel``, a ``DegradingNode``) or of a nested diagram
        are not reached (see the guide's Greeks).

        Returns
        -------
        list of Lever
            The levers, in ``parameter_sensitivity``'s order.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("or", ["c", "d"])},
        ...     {"c": surv.Weibull.from_params([100, 2]), "d": 0.05},
        ... )
        >>> for lever in tree.levers():
        ...     print(lever.key, lever.name, lever.value, lever.bounds)
        c alpha 100.0 (0.0, inf)
        c beta 2.0 (0.0, inf)
        d p 0.05 (0.0, 1.0)
        """
        self._refuse("levers")
        from repyability.rbd import _sensitivity

        return _sensitivity.public_levers(self)

    def with_levers(self, values) -> "FaultTree":
        """A copy of this tree with parameters at new values, each moved
        as ``parameter_sensitivity`` moves it: an event's model rebuilt
        with the parameter changed (an event given as a probability keeps
        being one), a common-cause group's members' one model for every
        member, a group's own (``"ccf_beta"``, ...) in its model.
        ``levers()`` lists the parameters.

        Parameters
        ----------
        values : dict
            Each parameter's new value, by its
            [`Lever`][repyability.Lever] (from ``levers()``) or by its
            ``(key, name)``, as ``parameter_sensitivity`` reports it.

        Returns
        -------
        FaultTree
            The new tree, built as this one was with the parameters
            moved; this one is unchanged. It carries this one's
            ``uncertainty`` but for the events moved, whose numbers were
            uncertain about where they were.

        Raises
        ------
        ValueError
            For a parameter the tree does not have (with the closest
            name), or a value its model refuses (one outside the lever's
            ``bounds``).
        TypeError
            If ``values`` is not a dict, a lever is neither a ``Lever``
            nor a ``(key, name)``, or a value is not a number.

        Examples
        --------
        Twice the Weibull scale: at 100 the top event has not occurred
        with probability ``exp(-(100 / 200) ** 2)``, about 0.7788, where
        it had ``exp(-1)``:

        >>> import surpyval as surv
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("or", ["c"])},
        ...     {"c": surv.Weibull.from_params([100, 2])},
        ... )
        >>> longer = tree.with_levers({("c", "alpha"): 200.0})
        >>> round(longer.sf(100), 4)
        0.7788
        """
        self._refuse("with_levers")
        from repyability.rbd import _sensitivity
        from repyability.rbd.uncertainty import names_under

        changed = _sensitivity.with_levers(self, values)
        if self.uncertainty:
            keys = [_sensitivity._named(lever)[0] for lever in values]
            changed.uncertainty = self._carried_without(
                {
                    event
                    for key in keys
                    for event in names_under(key, self.events)
                }
            )
        return changed

    def tornado(
        self,
        t: Optional[float] = None,
        *,
        quantity: str = "top_event_probability",
        ranges: Optional[dict] = None,
        relative: float = 0.1,
    ) -> "TornadoResult":
        """The numbers of a tornado chart: the top event probability at
        ``t`` with each parameter at its low and at its high, every other
        at its value, the parameters sorted by how far they swing it.

        Where ``parameter_sensitivity`` gives each parameter's slope, this
        gives what a range of it does: each end is the tree rebuilt with
        the parameter there (as ``with_levers`` builds it), its top event
        probability worked out as ``top_event_probability`` works it out
        by default. A parameter's range is ``ranges[lever]`` where given,
        and otherwise a share ``relative`` of its scale either way: of its
        value, or for a parameter on a log scale (a LogNormal's ``mu``) of
        1. A range is cut to the parameter's range of values
        (``Lever.bounds``: a probability's to ``[0, 1]``), and its row
        says so. A parameter at 0 has no relative change, so without a
        range it is listed in ``skipped``, as is one whose tree cannot be
        built or worked out at an end, with the reason.

        Parameters
        ----------
        t : float, optional
            One time. May be left out when no event's probability depends
            on time.
        quantity : str, optional
            ``"top_event_probability"``, the one quantity.
        ranges : dict, optional
            ``{lever: (low, high)}``, each lever by its
            [`Lever`][repyability.Lever] (from ``levers()``) or its
            ``(key, name)``.
        relative : float, optional
            The share of each parameter's scale it moves either way where
            no range is given, in ``(0, 1)``; by default 0.1.

        Returns
        -------
        TornadoResult
            The base probability, a
            [`TornadoRow`][repyability.TornadoRow] for each parameter, the
            largest swing first, and those skipped.

        Raises
        ------
        ValueError
            If ``t`` is not one time (or is left out for a tree whose
            probabilities depend on time), or a range or share is not
            valid.
        NotImplementedError
            Where ``top_event_probability`` or ``levers`` refuses the
            tree (a tree of repaired events: ask its
            ``to_repairable_rbd()``).

        Examples
        --------
        Either of two events, with probabilities 0.1 and 0.2: the top
        event's is ``1 - 0.9 x 0.8 = 0.28``, and a tenth more or less on
        the second's swings it the more:

        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("or", ["a", "b"])}, {"a": 0.1, "b": 0.2}
        ... )
        >>> result = tree.tornado()
        >>> round(result.base_value, 4)
        0.28
        >>> for row in result.rows:
        ...     print(row.key, round(row.value_low, 4),
        ...           round(row.value_high, 4))
        b 0.262 0.298
        a 0.272 0.288
        """
        self._refuse("tornado")
        from repyability.rbd import _sensitivity

        one_of("quantity", quantity, ("top_event_probability",))
        if t is not None and (np.ndim(t) != 0 or not is_number(t)):
            raise ValueError(
                "tornado takes one time t (its rows are sorted by the swing "
                f"there), got {t!r}: call it once for each time."
            )

        def evaluate(tree) -> float:
            return float(np.ravel(tree.top_event_probability(t))[0])

        return _sensitivity._tornado(
            self, evaluate, quantity, ranges, relative
        )

    # -- uncertainty -------------------------------------------------------

    def top_event_probability_uncertainty(
        self,
        t: Optional[ArrayLike] = None,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
    ) -> "UncertaintyResult":
        """The top event probability over plausible event models
        (parameter uncertainty): its mean, its median and its 5th and
        95th percentiles, as a probabilistic risk assessment reports it.

        Each of the ``n_draws`` draws gives every uncertain event a
        plausible model, as
        [`sf_uncertainty`][repyability.FaultTree.sf_uncertainty] draws
        them, and the top event probability is worked out exactly for the
        draw, in its own right, so that a small one keeps its precision.
        Events that rest on one number (pumps of one type, whose failure
        probability is one estimate) are given together, in a tuple, and
        share its draws: that makes the mean of the top event probability
        larger than its value at the events' means, by as much as they
        fail together in a cut set. The mean comes with its standard error
        (``mean_se``), which more draws make smaller. With wide error
        factors it rests on the few draws that come out large, and a
        warning says when they are too few to go by.

        Parameters
        ----------
        t : array_like, optional
            Time/s, a number or an array. May be left out when every
            event's probability, drawn or not, is fixed.
        uncertainty : dict, optional
            ``{event or tuple of events: uncertainty}``, and ``{CCFGroup:
            uncertainty}``, as for ``sf_uncertainty``: a lognormal error
            factor is ``{"p": error_factor(3, mean=1e-3)}`` (see
            [`error_factor`][repyability.error_factor]). By default what
            the tree carries (``uncertainty``), and every other event
            whose model is a surpyval fit with a parameter covariance, as
            ``"fit"``.
        n_draws : int, optional
            The number of draws, by default 1000.
        seed : int, optional
            Seeds the draws, for reproducible results.
        sampling : str, optional
            ``"random"`` (the default), or ``"sobol"`` for the points of a
            scrambled Sobol sequence.

        Returns
        -------
        UncertaintyResult
            The top event probability of every draw (``samples``), its
            value with the events' own models (``nominal``), and
            summaries: ``mean`` with its standard error ``mean_se``,
            ``median``, ``percentile(95)`` and ``interval`` (see
            [`UncertaintyResult`][repyability.UncertaintyResult]).

        Raises
        ------
        ValueError
            As for ``sf_uncertainty``.
        NotImplementedError
            For a tree with dynamic or NOT gates, or repaired events, as
            for ``sf_uncertainty``.

        Examples
        --------
        A supply fails with a probability of 1e-4 (a mean, with an error
        factor of 10), and either of two pumps of one type with one of
        1e-2 (a mean, error factor 3). Both pumps must fail:

        >>> from repyability import FaultTree, error_factor
        >>> tree = FaultTree(
        ...     {"no flow": ("or", ["supply", "pumps"]),
        ...      "pumps": ("and", ["pump 1", "pump 2"])},
        ...     {"supply": 1e-4, "pump 1": 1e-2, "pump 2": 1e-2},
        ...     uncertainty={
        ...         "supply": {"p": error_factor(10, mean=1e-4)},
        ...         ("pump 1", "pump 2"): {"p": error_factor(3, mean=1e-2)},
        ...     },
        ... )
        >>> band = tree.top_event_probability_uncertainty(
        ...     n_draws=2**12, seed=1, sampling="sobol"
        ... )
        >>> f"{band.nominal:.3g} {band.mean:.3g}"
        '0.0002 0.000256'
        >>> [f"{x:.2g}" for x in band.interval(0.9)]
        ['2.6e-05', '0.00083']
        """
        from repyability.rbd.uncertainty import warn_if_few

        self._refuse("top_event_probability_uncertainty")
        result = self._probability_uncertainty(
            "ff", t, uncertainty, n_draws, seed, sampling
        )
        warn_if_few(result.samples, "top event probability")
        return result

    def _probability_uncertainty(
        self, of: str, t, uncertainty, n_draws: int, seed, sampling: str
    ) -> "UncertaintyResult":
        """The top event probability (``of="ff"``), or the probability
        that it has not occurred (``"sf"``), over draws: the diagram's."""
        if t is not None:
            times, shape = self._times(t)
            t = times.reshape(shape)
        return self._rbd()._probability_uncertainty(
            of,
            t,
            self._to_draw(uncertainty),
            n_draws,
            seed,
            sampling,
            argument="t",
        )

    def sf_uncertainty(
        self,
        t: Optional[ArrayLike] = None,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
    ) -> "UncertaintyResult":
        """The probability that the top event has not occurred, over
        plausible event models (parameter uncertainty).

        As ``NonRepairableRBD.sf_uncertainty`` does for a diagram's
        reliability (see there for the kinds of uncertainty): each of the
        ``n_draws`` draws gives every uncertain event a plausible model,
        from the normal approximation of its surpyval fit (``"fit"``),
        from distributions over named parameters, or from a list of
        models, and the probability at ``t`` is worked out exactly for the
        draw, with the common-cause groups (whose models may be drawn too,
        the [`CCFGroup`][repyability.CCFGroup] given as a key). The draws
        are the diagram's of the tree (``to_rbd``, converted once): the
        events are its nodes, so they are keyed as its nodes are, events
        of one population together in a tuple, and a group's members
        together. An event given as a probability has no fit, so it is
        not drawn by default; its ``p`` may be given a distribution.

        Parameters
        ----------
        t : array_like, optional
            Time/s, a number or an array. May be left out when every
            event's probability, drawn or not, is fixed.
        uncertainty : dict, optional
            ``{event or tuple of events: uncertainty}``, and ``{CCFGroup:
            uncertainty}``, as for ``NonRepairableRBD.sf_uncertainty``. By
            default what the tree carries (``uncertainty``), and every
            other event whose model is a surpyval fit with a parameter
            covariance, as ``"fit"``.
        n_draws : int, optional
            The number of draws, by default 1000.
        seed : int, optional
            Seeds the draws, for reproducible results.
        sampling : str, optional
            ``"random"`` (the default), or ``"sobol"`` for the points of a
            scrambled Sobol sequence.

        Returns
        -------
        UncertaintyResult
            The probability of every draw (``samples``), the nominal value
            with the events' own models, and summaries such as
            ``interval`` (see
            [`UncertaintyResult`][repyability.UncertaintyResult]).

        Raises
        ------
        ValueError
            As for ``NonRepairableRBD.sf_uncertainty``: an unknown event
            or parameter, an uncertainty that cannot be drawn, a group's
            members not given together, or ``t`` left out for lifetime
            models.

        Examples
        --------
        Cooling is lost if both pumps fail or the valve does. The pumps
        are of one type, whose exponential failure rate is known only to
        lie between 1 and 3 per 1000 h, so they share the one draw:

        >>> import scipy.stats as st
        >>> import surpyval as surv
        >>> from repyability import FaultTree
        >>> pump = surv.Exponential.from_params([0.002])
        >>> tree = FaultTree(
        ...     {"no cooling": ("or", ["no flow", "valve"]),
        ...      "no flow": ("and", ["pump 1", "pump 2"])},
        ...     {"pump 1": pump, "pump 2": pump, "valve": 0.01},
        ... )
        >>> rate = {"failure_rate": st.uniform(0.001, 0.002)}
        >>> result = tree.sf_uncertainty(
        ...     500, {("pump 1", "pump 2"): rate}, n_draws=10_000, seed=1
        ... )
        >>> round(result.nominal, 4)
        0.5944
        >>> lower, upper = result.interval(0.9)
        >>> round(lower, 3), round(upper, 3)
        (0.409, 0.813)
        """
        self._refuse("sf_uncertainty")
        return self._probability_uncertainty(
            "sf", t, uncertainty, n_draws, seed, sampling
        )

    def time_to_reliability_uncertainty(
        self,
        target: ArrayLike,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
        upper_bound: Optional[float] = None,
    ) -> "UncertaintyResult":
        """The time at which the probability that the top event has not
        occurred falls to ``target``, over plausible event models
        (parameter uncertainty).

        As [`sf_uncertainty`][repyability.FaultTree.sf_uncertainty] draws
        the events' models (the draws are those of the tree's diagram,
        ``to_rbd``), and each draw's time is found as
        [`time_to_reliability`][repyability.FaultTree.time_to_reliability]
        finds it, from the draw's exact probability, the common-cause
        groups in it.

        Parameters
        ----------
        target : float or array_like
            The reliability level, in (0, 1), or levels: each a row of
            draws, from the same parameter draws.
        uncertainty : dict, optional
            ``{event or tuple of events: uncertainty}``, and ``{CCFGroup:
            uncertainty}``, as for ``sf_uncertainty`` (by default, what the
            tree carries, and every other fitted event).
        n_draws : int, optional
            The number of draws, by default 1000.
        seed : int, optional
            Seeds the draws, for reproducible results.
        sampling : str, optional
            ``"random"`` (the default), or ``"sobol"`` for the points of a
            scrambled Sobol sequence.
        upper_bound : float, optional
            An upper bound for each draw's search, at which its
            probability is below ``target``; found by doubling if None.

        Returns
        -------
        UncertaintyResult
            The time of every draw (``samples``), the time with the
            events' own models (``nominal``), and summaries such as
            ``interval`` (see
            [`UncertaintyResult`][repyability.UncertaintyResult]).

        Raises
        ------
        ValueError
            If ``target`` is not in (0, 1), every event is a probability
            (the reliability is constant in time), a draw's reliability
            starts below ``target`` or cannot be bracketed, or as for
            ``sf_uncertainty``.
        NotImplementedError
            For a tree with dynamic or NOT gates, or repaired events, as
            for ``time_to_reliability``.

        Examples
        --------
        >>> import scipy.stats as st
        >>> import surpyval as surv
        >>> from repyability import FaultTree
        >>> pump = surv.Exponential.from_params([0.002])
        >>> tree = FaultTree(
        ...     {"no flow": ("and", ["pump 1", "pump 2"])},
        ...     {"pump 1": pump, "pump 2": pump},
        ... )
        >>> rate = {"failure_rate": st.uniform(0.001, 0.002)}
        >>> result = tree.time_to_reliability_uncertainty(
        ...     0.9, {("pump 1", "pump 2"): rate}, n_draws=500, seed=1
        ... )
        >>> round(result.nominal, 1)
        190.1
        >>> lower, upper = result.interval(0.9)
        >>> round(lower, 1), round(upper, 1)
        (130.7, 344.2)
        >>> result.band
        'given'
        """
        self._refuse("time_to_reliability_uncertainty")
        self._require_time_varying()
        return self._rbd().time_to_reliability_uncertainty(
            target,
            self._to_draw(uncertainty),
            n_draws=n_draws,
            seed=seed,
            sampling=sampling,
            upper_bound=upper_bound,
        )

    def bx_life_uncertainty(
        self,
        x: ArrayLike,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
        upper_bound: Optional[float] = None,
    ) -> "UncertaintyResult":
        """The Bx life, the time by which the top event has occurred in
        ``x`` percent of systems (the B10 life for ``x = 10``), over
        plausible event models (parameter uncertainty), as
        ``time_to_reliability_uncertainty`` gives the time to ``1 - x /
        100``.

        Parameters
        ----------
        x : float or array_like
            The percentage in which the top event has occurred, in
            (0, 100), or percentages: each a row of draws, from the same
            parameter draws.
        uncertainty : dict, optional
            As for ``time_to_reliability_uncertainty``.
        n_draws : int, optional
            The number of draws, by default 1000.
        seed : int, optional
            Seeds the draws, for reproducible results.
        sampling : str, optional
            ``"random"`` (the default) or ``"sobol"``.
        upper_bound : float, optional
            As for ``time_to_reliability_uncertainty``.

        Returns
        -------
        UncertaintyResult
            The Bx life of every draw, the nominal one, and their
            summaries.

        Raises
        ------
        ValueError
            If ``x`` is not in (0, 100), or as for
            ``time_to_reliability_uncertainty``.
        NotImplementedError
            As for ``time_to_reliability_uncertainty``.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("or", ["c"])},
        ...     {"c": surv.Weibull.from_params([100, 2])},
        ... )
        >>> b10 = tree.bx_life_uncertainty(
        ...     10, {"c": [surv.Weibull.from_params([100, 2])]}, n_draws=3
        ... )
        >>> round(b10.nominal, 2)  # the tree's B10 life
        32.46
        """
        self._refuse("bx_life_uncertainty")
        self._require_time_varying()
        return self._rbd().bx_life_uncertainty(
            x,
            self._to_draw(uncertainty),
            n_draws=n_draws,
            seed=seed,
            sampling=sampling,
            upper_bound=upper_bound,
        )

    def mean_uncertainty(
        self,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
    ) -> "UncertaintyResult":
        """The mean time to the top event over plausible event models
        (parameter uncertainty).

        As [`sf_uncertainty`][repyability.FaultTree.sf_uncertainty] does
        for the probability: each draw gives every uncertain event a
        plausible model, and the mean time to the top event is worked out
        exactly for the draw, as [`mean`][repyability.FaultTree.mean]
        works it out. The draws are the diagram's of the tree (``to_rbd``,
        converted once), as for ``sf_uncertainty``.

        Parameters
        ----------
        uncertainty : dict, optional
            ``{event or tuple of events: uncertainty}``, and ``{CCFGroup:
            uncertainty}``, as for ``sf_uncertainty``. By default what the
            tree carries, and every other event whose model is a surpyval
            fit with a parameter covariance, as ``"fit"``.
        n_draws : int, optional
            The number of draws, by default 1000.
        seed : int, optional
            Seeds the draws, for reproducible results.
        sampling : str, optional
            ``"random"`` (the default), or ``"sobol"``.

        Returns
        -------
        UncertaintyResult
            The mean time of every draw (``samples``; ``inf`` for a draw
            in which the top event may never occur), the exact mean with
            the events' own models (``nominal``), and summaries such as
            ``interval``.

        Raises
        ------
        ValueError
            As for ``sf_uncertainty``, or if every event is a probability
            (the top event has no time).
        NotImplementedError
            With a common-cause group that splits a failure probability,
            as for ``mean``.

        Examples
        --------
        Two pumps of one type, both of which must fail, whose exponential
        failure rate is known only to lie between 1 and 3 per 1000 h:

        >>> import scipy.stats as st
        >>> import surpyval as surv
        >>> from repyability import FaultTree
        >>> pump = surv.Exponential.from_params([0.002])
        >>> tree = FaultTree(
        ...     {"no flow": ("and", ["pump 1", "pump 2"])},
        ...     {"pump 1": pump, "pump 2": pump},
        ... )
        >>> rate = {"failure_rate": st.uniform(0.001, 0.002)}
        >>> result = tree.mean_uncertainty(
        ...     {("pump 1", "pump 2"): rate}, seed=1
        ... )
        >>> round(result.nominal, 6)  # 1.5 / 0.002
        750.0
        >>> lower, upper = result.interval(0.9)
        >>> round(lower), round(upper)
        (515, 1352)
        """
        self._refuse("mean_uncertainty")
        self._require_lifetimes()
        return self._rbd().mean_uncertainty(
            self._to_draw(uncertainty),
            n_draws=n_draws,
            seed=seed,
            sampling=sampling,
        )

    # -- how each analysis is computed ---------------------------------------

    def analysis_routes(self) -> Dict[str, AnalysisRoute]:
        """How each analysis of this tree is computed, found without
        running it: exactly, numerically, by simulation, or not at all.

        As a diagram's
        [`analysis_routes`][repyability.NonRepairableRBD.analysis_routes]:
        the gates are always evaluated exactly, but a value is only as
        exact as the events' probabilities it is made of, so an event
        whose model's reliability is numerical makes the analyses built
        on it numerical, and one with no reliability makes them refuse. A
        refusal is found by the check the method itself runs, and its
        reason is the message it would raise.

        Returns
        -------
        dict[str, AnalysisRoute]
            For each public analysis, by method name: its ``route``
            (``"exact"``, ``"numerical"``, ``"simulated"`` or
            ``"refused"``), the ``reason``, and the ``events`` that decide
            it, as ``nodes`` (see
            [`AnalysisRoute`][repyability.AnalysisRoute]).

        Examples
        --------
        A tree of probabilities has no time to the top event:

        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("and", ["a", "b"])}, {"a": 0.1, "b": 0.2}
        ... )
        >>> routes = tree.analysis_routes()
        >>> routes["top_event_probability"].route
        'exact'
        >>> routes["mean"].route
        'refused'
        >>> routes["sf_uncertainty"].route
        'simulated'
        """
        from repyability.rbd import routes as r

        if self._repaired is not None:
            from repyability.rbd._event_curves import down_routes

            events = down_routes(self._routed_events())
        else:
            events = {
                e: (
                    (r.EXACT, "a probability")
                    if isinstance(m, float)
                    else (r.model_route(m))
                )
                for e, m in self._leaves.items()
            }
        out: Dict[str, AnalysisRoute] = {}

        def give(names, route) -> None:
            for name in names:
                out[name] = route

        def built(route, reason):
            return r.with_nodes(route, reason, events, "probabilities")

        grouped = bool(self.ccf_groups)
        summed = (
            ", summed over the common-cause groups' outcomes."
            if grouped
            else "."
        )
        through = (
            " A common-cause group's member is conditioned on through the "
            "groups' outcomes."
            if grouped
            else ""
        )
        give(
            ("top_event_probability", "ff", "sf", "Hf"),
            built(
                r.EXACT,
                "The gates over the events' probabilities, exactly" + summed,
            ),
        )
        give(
            ("gate_probabilities",),
            built(
                r.EXACT,
                "Each gate as the top event of the gates and events below "
                "it, over the events' probabilities, exactly" + summed,
            ),
        )
        lives = {
            e: m
            for e, m in self._leaves.items()
            if not isinstance(m, (float, dict))
        }
        give(("df", "hf"), built(*r.density_route("event", lives, grouped)))
        fixed = r.refusal(self._require_time_varying)
        give(
            ("time_to_reliability", "bx_life"),
            (
                r.refused(fixed)
                if fixed
                else built(
                    r.NUMERICAL,
                    "The exact top event probability, inverted by "
                    "root-finding.",
                )
            ),
        )
        give(
            (
                "birnbaum_importance",
                "improvement_potential",
                "risk_achievement_worth",
                "risk_reduction_worth",
                "criticality_importance",
                "conditional_probabilities",
            ),
            built(
                r.EXACT,
                "The exact top event probability, with each event occurred "
                "and not." + through,
            ),
        )
        give(
            ("ranked_cut_sets",),
            built(
                r.EXACT,
                "Each minimal cut set's exact probability of its events "
                "occurring together" + summed,
            ),
        )
        give(
            ("fussell_vesely",),
            built(
                r.EXACT,
                "The exact probability that a minimal cut set (fv_type='p': "
                "path set) containing each event has occurred, over the top "
                "event probability (method='rare_event' sums the sets' "
                "probabilities instead)" + summed,
            ),
        )
        give(
            ("joint_importance",),
            built(
                r.EXACT,
                "Each event's exact Birnbaum importance with the other "
                "event held not occurring, less with it held occurring."
                + through,
            ),
        )
        give(
            ("differential_importance",),
            built(
                r.EXACT,
                "The exact Birnbaum importance of each event (or, for a "
                "proportional change, its criticality importance), shared "
                "out." + through,
            ),
        )
        out["structural_importance"] = AnalysisRoute(
            r.EXACT, "From the gates alone."
        )
        failures = r.refusal(self._require_failures)
        out["barlow_proschan_importance"] = (
            r.refused(failures)
            if failures
            else built(
                r.NUMERICAL,
                "Each event's Birnbaum importance, integrated against its "
                "own occurring over time.",
            )
        )
        out["parameter_sensitivity"] = built(
            r.NUMERICAL,
            "The exact Birnbaum importance times the slope of the event's own "
            "probability in each parameter, by differences."
            + (
                " A common-cause group's parameters, and its model's, by "
                "differences of the exact top event probability."
                if grouped
                else ""
            ),
        )
        lifetimes = r.refusal(self._require_lifetimes)
        out["mean"] = (
            r.refused(lifetimes)
            if lifetimes
            else built(
                r.NUMERICAL,
                "The exact probability that the top event has not occurred, "
                "integrated over time by adaptive quadrature; "
                "method='simulate' takes the mean of the "
                "diagram's simulated lifetimes.",
            )
        )
        out["random"] = AnalysisRoute(
            r.SIMULATED,
            "Monte-Carlo lifetimes of the tree's diagram (to_rbd), each "
            "event's drawn from its model.",
        )
        drawn = (
            " The common-cause groups are in each draw, and their models "
            "may be drawn too."
            if grouped
            else ""
        )
        give(
            ("sf_uncertainty", "top_event_probability_uncertainty"),
            built(
                r.SIMULATED,
                "The events' model parameters drawn from their uncertainty, "
                "and the exact top event probability for each draw." + drawn,
            ),
        )
        for name in ("time_to_reliability_uncertainty", "bx_life_uncertainty"):
            out[name] = (
                r.refused(fixed)
                if fixed
                else built(
                    r.SIMULATED,
                    "The events' model parameters drawn from their "
                    "uncertainty, and the time found for each draw by "
                    "inverting its exact probability that the top event has "
                    "not occurred." + drawn,
                )
            )
        out["mean_uncertainty"] = (
            r.refused(lifetimes)
            if lifetimes
            else built(
                r.SIMULATED,
                "The events' model parameters drawn from their uncertainty, "
                "and the exact mean time to the top event for each draw "
                "(the area under its probability of not having occurred)."
                + drawn,
            )
        )
        if self.is_dynamic or not self.is_coherent:
            self._gate_routes(out, built)
        top = out["top_event_probability"]
        out["tornado"] = (
            top
            if top.route == r.REFUSED
            else dataclasses.replace(
                top,
                reason="The top event probability with each parameter at "
                "its low and at its high, the tree rebuilt: " + top.reason,
            )
        )
        if self._repaired is None:  # whose groups' chains have their own
            many = self._too_many_outcomes()
            sets = self._too_many_outcomes(conditioned=True)
            if many is not None:
                draws = [name for name in out if name.endswith("uncertainty")]
                r.refused_but(out, many, ("structural_importance",), draws)
            elif sets is not None:
                out["fussell_vesely"] = r.refused(sets)
        self._repaired_routes(out, built)
        out["compare"] = self._compare_route(out)
        return with_importances(out)

    def _compare_route(self, out: dict) -> AnalysisRoute:
        """The route of ``compare(other)`` with no ``t``, from those of
        the quantity it takes: the top event probability's, or the mean's
        where that is worked out, else simulated."""
        from repyability.rbd import routes as r

        refused = r.refusal(lambda: self._refuse("compare")) or r.refusal(
            lambda: self._compare_quantity(None, None)
        )
        if refused:
            return r.refused(refused)
        if not self._times_to_top():
            top = out["top_event_probability"]
            return (
                top
                if top.route == r.REFUSED
                else dataclasses.replace(
                    top,
                    reason="The difference of the two trees' top event "
                    "probabilities: " + top.reason,
                )
            )
        mean = out["mean"]
        if mean.route != r.REFUSED:
            return dataclasses.replace(
                mean,
                reason="The difference of the two trees' mean times to the "
                "top event (see mean), where the other's is worked out too; "
                "otherwise, or with method='simulate', simulated times to "
                "it, with common random numbers.",
            )
        return AnalysisRoute(
            r.SIMULATED,
            "Simulated times to the top event of both trees, an event of "
            "the same name drawing the same random numbers in both (common "
            "random numbers).",
        )

    def _routed_events(self) -> Any:
        """The components whose values the routes over repaired events are
        made of: those of ``_solved``, or, where it refuses (and so do the
        values), the events themselves."""
        from repyability.rbd import routes as r

        return self._repaired if r.refusal(self._solved) else self._solved()[1]

    def _repaired_routes(self, out: dict, built) -> None:
        """The routes of the analyses of repaired events, in ``out``:
        refused for a tree without them; for a tree of them, how each is
        worked out, and what the tree refuses."""
        from repyability.rbd import routes as r

        for name in (_REPAIRED_OWN - {"to_repairable_rbd"}) | set(out):
            reason = r.refusal(functools.partial(self._refuse, name))
            if reason:
                out[name] = r.refused(reason)
        if self._repaired is None:
            return
        from repyability.rbd._event_curves import intensity_routes

        if self.ccf_groups:
            self._grouped_routes(out)
        followed = "" if self._repairs is None else self._repairs.followed
        if "point_unavailability" not in out:
            out["point_unavailability"] = built(
                r.EXACT,
                "The tree's decision diagram over the events' probabilities "
                "of being down at t, each worked out in its own right."
                + followed,
            )
        point = out["point_unavailability"]
        out["top_event_probability"] = point
        if point.route == r.REFUSED:
            out["gate_probabilities"] = point
        elif out["gate_probabilities"].route != r.REFUSED:
            out["gate_probabilities"] = dataclasses.replace(
                point,
                reason="Each gate as the top event of the gates and events "
                "below it: " + point.reason,
            )
        if "availability" not in out:
            out["availability"] = AnalysisRoute(
                r.SIMULATED,
                "Simulated histories of the tree, each event's lives and "
                "repair times drawn from its models and every gate followed "
                "through them.",
            )
        if "mean_unavailability" not in out:
            _, lives = self._unrepaired()
            out["mean_unavailability"] = built(
                r.NUMERICAL,
                "The point unavailability integrated over the window, on "
                "pieces between the events' curves' bends, to its own "
                "size; with t left out, the long run, exactly from the "
                "events' long-run values"
                + (
                    f" (refused: event(s) {lives} are lives that are not "
                    "repaired, so there is none)."
                    if lives
                    else "."
                )
                + followed,
            )
        for name, reason in (
            (
                "failure_frequency",
                "Each event's failure intensity times its Birnbaum "
                "importance from the tree's decision diagram, summed.",
            ),
            (
                "expected_failures",
                "Each event's expected failures weighed by its Birnbaum "
                "importance over time, integrated on pieces between the "
                "events' curves' bends, and extended "
                "exactly once they have settled.",
            ),
            (
                "system_failure_frequency",
                "Each event's long-run failure frequency times its "
                "Birnbaum importance at the long-run values, summed.",
            ),
        ):
            if name in out:
                continue
            route = r.with_nodes(
                r.NUMERICAL if name == "expected_failures" else r.EXACT,
                reason + followed,
                intensity_routes(self._routed_events(), name),
                "failure intensities",
            )
            out[name] = route
        if "vesely_rate" not in out:
            out["vesely_rate"] = dataclasses.replace(
                out["failure_frequency"],
                reason="The failure frequency over the probability that the "
                "top event is not in effect; with t left out, the long run, "
                "from system_failure_frequency. "
                + out["failure_frequency"].reason,
            )

    def _grouped_routes(self, out: dict) -> None:
        """The routes of a tree of repaired events with common-cause
        groups, in ``out``: its values over time and in the long run are
        its diagram's (``_event_curves.Structured``), the groups' chains
        conditioned on module by module, and so are its measures at a
        time."""
        from repyability.rbd import _curves, _long_run
        from repyability.rbd import routes as r

        over = _curves._over_time(
            self._repaired,
            "The tree's decision diagram at its events' values at each "
            "time, each common-cause group conditioned on within the "
            "smallest module holding its members; the other events' "
            "curves solved on grids where they have no "
            "closed form.",
        )
        for name in ("point_unavailability", "expected_failures"):
            if name not in out:
                out[name] = over
        if "mean_unavailability" not in out:
            out["mean_unavailability"] = dataclasses.replace(
                over,
                reason=over.reason
                + " Integrated over the window; with t left out, the "
                "long run, exactly over the groups' chains' long-run "
                "states.",
            )
        if "system_failure_frequency" not in out:
            long_run = _long_run._long_run_route(self._repaired)
            out["system_failure_frequency"] = (
                long_run
                if long_run.route == r.REFUSED
                else dataclasses.replace(
                    long_run,
                    reason="Each event's and each common cause's long-run "
                    "failure frequency times the Birnbaum importance of what "
                    "it fails, the groups conditioned on module by module. "
                    + long_run.reason,
                )
            )
        if "failure_frequency" not in out:
            out["failure_frequency"] = dataclasses.replace(
                over,
                reason=over.reason + " Each event outside the groups' "
                "failure intensity times its Birnbaum importance over the "
                "groups' joint states at t, and each common cause's rate "
                "times the rise in the top event's probability its strike "
                "makes then, summed.",
            )
        conditioned = dataclasses.replace(
            over,
            reason=over.reason + " Each event held occurred and not (a "
            "group's member conditioned on its state, through its group's "
            "joint states at t from its chain), as the repairable "
            "diagram's measures at a time take them.",
        )
        for name in (
            "birnbaum_importance",
            "improvement_potential",
            "risk_achievement_worth",
            "risk_reduction_worth",
            "criticality_importance",
            "conditional_probabilities",
            "ranked_cut_sets",
            "fussell_vesely",
            "joint_importance",
            "differential_importance",
        ):
            if out[name].route != r.REFUSED:
                out[name] = conditioned

    def _gate_routes(self, out: dict, built) -> None:
        """The routes of a tree with dynamic or NOT gates, in ``out``:
        what they refuse, and how the rest is worked out."""
        from repyability.rbd import routes as r

        for name in list(out):
            reason = r.refusal(functools.partial(self._refuse, name))
            if reason:
                out[name] = r.refused(reason)
        top = ("top_event_probability", "gate_probabilities", "ff", "sf")
        if not self.is_dynamic:
            for name in top:
                out[name] = built(
                    r.EXACT,
                    "The tree's binary decision diagram, NOT gates "
                    "included, over the events' probabilities, exactly.",
                )
            for name in ("birnbaum_importance", "conditional_probabilities"):
                out[name] = built(
                    r.EXACT,
                    "The exact top event probability, from the tree's "
                    "decision diagram, with each event occurred and not.",
                )
            return
        held = r.refusal(self._require_integrable)
        for name in top:
            out[name] = (
                r.refused(held)
                if held
                else built(
                    r.NUMERICAL,
                    "Each dynamic gate integrated over its inputs' "
                    "distributions (a PAND by Stieltjes sums, a SPARE or "
                    "SEQ by carrying the measure of each unit's failure "
                    "to the next), and the static gates "
                    "exactly; method='simulate' simulates the dynamic "
                    "gates instead.",
                )
            )
        out["random"] = AnalysisRoute(
            r.SIMULATED,
            "Monte-Carlo times to the top event, the tree simulated in its "
            "own right: each event's life drawn from its model, the spares "
            "aged at their dormancy, the sequences and priorities "
            "followed.",
        )

    # -- conversion --------------------------------------------------------

    def to_rbd(self) -> "NonRepairableRBD":
        """The reliability block diagram of the same system.

        The diagram says when the system works: an OR gate becomes a series
        block of its inputs, an AND gate a parallel block, and a VOTE gate
        needing ``k`` of ``n`` failures a block needing ``n - k + 1`` of its
        ``n`` inputs working, through a perfect junction node. Each event
        becomes a node with the event's model (a probability ``p`` becomes a
        ``FixedEventProbability`` of ``p``); junctions are
        ``PerfectReliability`` nodes named after their gates.

        An event or gate that feeds several gates is drawn once for each
        place: an event's later appearances are repeated nodes (named
        ``"event (2)"``, ...), which the diagram treats as the one
        component. So every tree converts exactly.

        Returns
        -------
        NonRepairableRBD
            The diagram, from input node ``"input"`` to output node
            ``"output"`` (renamed if an event has that name).

        Examples
        --------
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"top": ("or", ["valve", "flow"]),
        ...      "flow": ("and", ["pump 1", "pump 2"])},
        ...     {"pump 1": 0.1, "pump 2": 0.1, "valve": 0.05},
        ... )
        >>> rbd = tree.to_rbd()
        >>> round(rbd.sf(), 4), round(1 - tree.top_event_probability(), 4)
        (0.9405, 0.9405)
        """
        self._refuse("to_rbd")
        from repyability.rbd.non_repairable_rbd import NonRepairableRBD

        edges, models, k, source, sink = self._drawn()
        return NonRepairableRBD(
            edges,
            models,
            k=k or None,
            input_node=source,
            output_node=sink,
            ccf_groups=self.ccf_groups or None,
        )

    def to_repairable_rbd(self) -> "RepairableRBD":
        """The repairable block diagram of the same system, for a tree of
        repaired (or tested) events: drawn as ``to_rbd`` draws a tree,
        each event a component with its spec. Its values over time are
        the tree's, and it takes what the tree does not: costs, spares,
        crews, maintenance (give its components the fuller specs) and
        simulation (``simulate_timelines``, ``availability``).

        A ``RepairableRBD`` holds each component in one place, so a tree
        whose event (or gate) feeds several gates is refused: its own
        methods (``point_unavailability``, ``failure_frequency``, ...)
        work it out exactly.

        Returns
        -------
        RepairableRBD
            The diagram, from input node ``"input"`` to output node
            ``"output"`` (renamed if an event has that name).

        Raises
        ------
        ValueError
            If the tree's events are not repaired (a ``Refused``: use
            ``to_rbd``).
        NotImplementedError
            For a tree with NOT gates, or with a repeated event or gate.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import FaultTree
        >>> E = surv.Exponential.from_params
        >>> pump = {"reliability": E([0.01]), "repairability": E([0.5])}
        >>> tree = FaultTree(
        ...     {"top": ("or", ["valve", "flow"]),
        ...      "flow": ("and", ["pump 1", "pump 2"])},
        ...     {"pump 1": pump, "pump 2": pump,
        ...      "valve": {"reliability": E([0.001]),
        ...                "repairability": E([0.1])}},
        ... )
        >>> rbd = tree.to_repairable_rbd()
        >>> abs(rbd.mean_unavailability() - tree.mean_unavailability()) < 1e-15
        True
        """
        self._refuse("to_repairable_rbd")
        if not self.is_coherent:
            raise NotImplementedError(
                "A block diagram cannot hold a NOT gate: the tree's own "
                "point_unavailability and mean_unavailability work it out "
                "exactly."
            )
        from repyability.rbd.repairable_rbd import RepairableRBD

        edges, models, k, source, sink = self._drawn(repairable=True)
        return RepairableRBD(
            edges,
            models,
            k=k or None,
            input_node=source,
            output_node=sink,
            ccf_groups=self.ccf_groups or None,
            repair_crews=self.repair_crews,
        )

    def _drawn(self, repairable: bool = False) -> tuple:
        """The tree drawn as a block diagram (see ``to_rbd``): its edges,
        its nodes' models, the votes' ``k``, and its input and output
        nodes. With ``repairable``, each event's spec, drawn once (an
        event drawn again refuses)."""
        from surpyval import FixedEventProbability

        from repyability.rbd.helper_classes import PerfectReliability

        taken = set(self._gates) | set(self.events)

        def fresh(base) -> Any:
            name = base
            while name in taken:
                name = f"{name}'"
            taken.add(name)
            return name

        edges: list = []
        models: dict = {}
        k: dict = {}
        seen: Dict[Hashable, int] = {}

        def place(event) -> Hashable:
            count = seen.get(event, 0)
            seen[event] = count + 1
            model = self._leaves[event]
            if isinstance(model, float):
                model = FixedEventProbability.from_params(model)
            if count == 0:
                models[event] = model
                return event
            if repairable:
                raise NotImplementedError(
                    f"Event {event!r} feeds more than one gate, and a "
                    "RepairableRBD holds each component in one place, so "
                    "the tree cannot be drawn as one. The tree's own "
                    "point_unavailability, mean_unavailability, "
                    "failure_frequency and expected_failures work it out "
                    "exactly, repeated events included."
                )
            node = fresh(f"{event} ({count + 1})")
            models[node] = event  # a repeat of the event's node
            return node

        def junction(label) -> Hashable:
            node = fresh(label)
            models[node] = PerfectReliability
            return node

        def join(exits: list, label) -> Hashable:
            # One node for a block's exits, so that a vote counts blocks.
            if len(exits) == 1:
                return exits[0]
            node = junction(label)
            edges.extend((x, node) for x in exits)
            return node

        def block(x) -> Tuple[list, list]:
            # The block's entry and exit nodes (drawn afresh at each use), in
            # the inputs' order: the diagram's nodes, and so its draws, are
            # in it.
            if x in self.events:
                node = place(x)
                return [node], [node]
            gate = self._gates[x]
            parts = [block(c) for c in gate.inputs]
            n = len(parts)
            working = n - gate.k + 1
            if working == n:  # in series
                for (_, before), (after, _) in zip(parts[:-1], parts[1:]):
                    edges.extend((u, v) for u in before for v in after)
                return parts[0][0], parts[-1][1]
            entries = [node for starts, _ in parts for node in starts]
            if working == 1:  # in parallel
                return entries, [node for _, ends in parts for node in ends]
            vote = junction(f"{x} (vote)")
            k[vote] = working
            for i, (_, ends) in enumerate(parts):
                edges.append((join(ends, f"{x} ({i + 1})"), vote))
            return entries, [vote]

        entries, exits = block(self.top)
        source, sink = fresh("input"), fresh("output")
        edges.extend((source, v) for v in entries)
        edges.extend((u, sink) for u in exits)
        return edges, models, k, source, sink

    @classmethod
    def from_rbd(cls, rbd) -> "FaultTree":
        """The fault tree of a reliability block diagram.

        The top event is the system failing. The diagram's modules become
        gates (a series block an OR gate, a parallel block an AND gate, a
        block needing ``k`` of ``n`` members working a VOTE gate on
        ``n - k + 1`` failures), and a part that is not series-parallel
        (e.g. a bridge) an OR gate over its minimal cut sets, each an AND
        gate. The nodes' models become the events' (a node's failure by
        time ``t`` is the event). Gates are named ``"TOP"`` and ``"G1"``,
        ``"G2"``, ... (renamed if a node has that name). Nodes that cannot
        affect the system are left out, but for a member of a common-cause
        group with one that can: the tree keeps it, for the group's causes
        to strike it with the others, as an event its logic makes
        irrelevant (the top event ``OR(G, AND(G, member))``, which is
        ``G``).

        Parameters
        ----------
        rbd : NonRepairableRBD
            The diagram.

        Returns
        -------
        FaultTree
            The tree: its top event probability is the diagram's
            unreliability.

        Raises
        ------
        TypeError
            If ``rbd`` is not a ``NonRepairableRBD``.
        ValueError
            If the diagram cannot fail (a direct input-to-output edge).

        Warns
        -----
        UserWarning
            If the diagram has node capacities, which the tree leaves out
            (a tree has no capacity analysis).

        Examples
        --------
        >>> from surpyval import FixedEventProbability
        >>> from repyability import FaultTree, NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "p1"), ("s", "p2"), ("p1", "v"), ("p2", "v"),
        ...      ("v", "t")],
        ...     {
        ...         "p1": FixedEventProbability.from_params(0.1),
        ...         "p2": FixedEventProbability.from_params(0.1),
        ...         "v": FixedEventProbability.from_params(0.05),
        ...     },
        ... )
        >>> tree = FaultTree.from_rbd(rbd)
        >>> tree.gates
        {'G1': ('and', ['p1', 'p2']), 'TOP': ('or', ['G1', 'v'])}
        >>> round(tree.top_event_probability(), 4), round(1 - rbd.sf(), 4)
        (0.0595, 0.0595)
        """
        from repyability.rbd.helper_classes import PerfectReliability
        from repyability.rbd.non_repairable_rbd import NonRepairableRBD

        if not isinstance(rbd, NonRepairableRBD):
            raise TypeError(
                "from_rbd takes a NonRepairableRBD, got "
                f"{type(rbd).__name__}."
            )
        decomposition = rbd._decomposition()
        if decomposition.always_works:
            raise ValueError(
                "The diagram cannot fail (its input joins its output "
                "directly), so it has no top event."
            )
        if rbd.capacity:
            warnings.warn(
                "The diagram's node capacities are left out of the fault "
                "tree: its top event is the system failing, with no "
                "capacity analysis (the diagram keeps its own).",
                stacklevel=outside_level(),
            )
        taken = set(rbd.reliabilities)

        def fresh(base) -> Any:
            name = base
            while name in taken:
                name = f"{name}'"
            taken.add(name)
            return name

        terms = decomposition.terms
        # The gates as made, each referred to by its _Made until the ones
        # below the top event are named: a module whose members cannot
        # affect the system (absorbed by the logic around it) gets a gate
        # that nothing uses, which is left out (#170).
        made: List[tuple] = []

        def over(inputs: list, needed: int) -> Any:
            # A gate that occurs when ``needed`` of ``inputs`` occur, or
            # None if fewer than that can ever occur.
            if needed > len(inputs):
                return None
            if len(inputs) == 1:
                return inputs[0]
            if needed == 1:
                made.append(("or", inputs))
            elif needed == len(inputs):
                made.append(("and", inputs))
            else:
                made.append(("vote", needed, inputs))
            return _Made(len(made) - 1)

        # Each term's event or gate, or None for one that can never fail,
        # such as a PerfectReliability junction: it drops out of the tree.
        label: Dict[int, Any] = {}
        for i, term in enumerate(terms):
            if term[0] == NODE:
                perfect = rbd.reliabilities[term[1]] is PerfectReliability
                label[i] = None if perfect else term[1]
                continue
            # The failed members that fail the module.
            n = len(term[1])
            if term[0] == SERIES:
                needed = 1
            elif term[0] == PARALLEL:
                needed = n
            else:
                needed = n - term[2] + 1
            members = [label[c] for c in term[1] if label[c] is not None]
            label[i] = over(members, needed)
        if decomposition.root is not None:
            top_label = label[decomposition.root]
        else:
            branches = [
                over([label[c] for c in cut if label[c] is not None], len(cut))
                for cut in decomposition.core_cut_sets()
            ]
            top_label = over([b for b in branches if b is not None], 1)
        if top_label is None:
            raise ValueError(
                "The diagram cannot fail: every way it could needs a node "
                "that never fails."
            )
        # A single node is a top event of its own failure.
        top_gate = (
            made[top_label.place]
            if isinstance(top_label, _Made)
            else ("or", [top_label])
        )
        below = set()
        pending = [x for x in top_gate[-1] if isinstance(x, _Made)]
        while pending:
            ref = pending.pop()
            if ref.place not in below:
                below.add(ref.place)
                pending += [
                    x for x in made[ref.place][-1] if isinstance(x, _Made)
                ]
        names = {i: fresh(f"G{n}") for n, i in enumerate(sorted(below), 1)}
        top = fresh("TOP")

        def named(gate: tuple) -> tuple:
            inputs = [
                names[x.place] if isinstance(x, _Made) else x for x in gate[-1]
            ]
            return (*gate[:-1], inputs)

        gates: Dict[Hashable, tuple] = {
            names[i]: named(made[i]) for i in sorted(below)
        }
        gates[top] = named(top_gate)
        used = {x for g in gates.values() for x in g[-1]}
        events = {
            node: rbd.reliabilities[node] for node in rbd.nodes if node in used
        }
        groups, irrelevant = [], []
        for group in rbd.ccf_groups:
            left_out = [m for m in group.members if m not in events]
            if len(left_out) == len(group.members):
                continue  # none can affect the system, nor can the group
            # A member the logic makes irrelevant (b in a OR (a AND b))
            # stays an event of the tree, for the group's shared causes to
            # strike it with the others (#237).
            irrelevant += [m for m in left_out if m not in irrelevant]
            groups.append(group)
        if irrelevant:
            # TOP = OR(G, AND(G, members)) is G: the members are in the
            # tree without changing it.
            inner, kept = fresh(f"G{len(names) + 1}"), fresh(
                f"G{len(names) + 2}"
            )
            gates[inner] = gates.pop(top)
            gates[kept] = ("and", [inner, *irrelevant])
            gates[top] = ("or", [inner, kept])
            events.update((m, rbd.reliabilities[m]) for m in irrelevant)
        return cls(gates, events, top=top, ccf_groups=groups or None)

    # -- saving ------------------------------------------------------------

    def to_dict(self) -> dict:
        """The tree as a JSON-compatible dict (see ``from_dict``).

        Returns
        -------
        dict
            The gates, the events (probabilities as numbers, models as
            RePyability serialises them), the top event and any
            common-cause groups (as a diagram saves them). A tree that
            carries an ``uncertainty`` saves it too, as version 2 of the
            form: its distributions must be surpyval's. One with
            ``repair_crews`` is version 3, and one with level gates, or an
            event given by its levels, version 4.
        """
        from repyability._version import __version__
        from repyability.rbd.serialisation import (
            _ccf_to_list,
            _serialise_component,
            _uncertainty_to_list,
            serialise_model,
        )

        events: List[Dict[str, Any]] = []
        for name, model in self.events.items():
            if isinstance(model, float):
                events.append({"event": name, "probability": model})
            elif is_distribution(model):
                events.append(
                    {"event": name, "levels": [list(x) for x in model.items()]}
                )
            elif isinstance(model, dict):
                events.append(
                    {"event": name, "component": _serialise_component(model)}
                )
            else:
                events.append({"event": name, "model": serialise_model(model)})
        out = {
            "repyability_version": __version__,
            "type": "FaultTree",
            "top": self.top,
            "gates": [
                {
                    "gate": name,
                    "kind": g.kind,
                    "k": g.k,
                    "inputs": list(g.inputs),
                    **({"dormancy": g.dormancy} if g.kind == "spare" else {}),
                    **({"level": g.level} if g.kind == "level" else {}),
                }
                for name, g in self._given.items()
            ],
            "events": events,
        }
        if self.ccf_groups:
            out["ccf_groups"] = _ccf_to_list(self.ccf_groups)
        if self.uncertainty:
            out["version"] = UNCERTAIN_VERSION
            out["uncertainty"] = _uncertainty_to_list(
                self.uncertainty, self.events, self.ccf_groups
            )
        if self.repair_crews is not None:
            out["version"] = CREWS_VERSION
            out["repair_crews"] = self.repair_crews
        if self._levels or any(
            is_distribution(m) for m in self.events.values()
        ):
            out["version"] = LEVELS_VERSION
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "FaultTree":
        """Rebuild a tree from ``to_dict``'s output.

        Parameters
        ----------
        d : dict
            As ``to_dict`` returns.

        Returns
        -------
        FaultTree
            The tree.

        Raises
        ------
        ValueError
            If ``d`` is not a fault tree's dict, or is of a version a
            later release saves.
        """
        from repyability.rbd.serialisation import (
            _ccf_from_list,
            _deserialise_component,
            _node_name,
            _uncertainty_from_list,
            deserialise_model,
        )

        if d.get("type") != "FaultTree":
            raise ValueError(f"Not a fault tree: type {d.get('type')!r}.")
        version = d.get("version", 1)
        if not isinstance(version, int) or version > LEVELS_VERSION:
            raise ValueError(
                "This fault tree was saved by a later version (format "
                f"{version!r}); upgrade RePyability to read it."
            )
        gates: Dict[Hashable, tuple] = {}
        for g in d["gates"]:
            inputs = [_node_name(x) for x in g["inputs"]]
            if g["kind"] == "vote":
                gates[_node_name(g["gate"])] = (g["kind"], g["k"], inputs)
            elif g["kind"] == "level":
                gates[_node_name(g["gate"])] = ("level", g["level"], inputs)
            elif g["kind"] == "fdep":
                gates[_node_name(g["gate"])] = ("fdep", inputs[0], inputs[1:])
            elif g["kind"] == "spare":
                gates[_node_name(g["gate"])] = (
                    "spare",
                    g.get("dormancy", 0.0),
                    inputs,
                )
            else:
                gates[_node_name(g["gate"])] = (g["kind"], inputs)
        events = {
            _node_name(e["event"]): (
                e["probability"]
                if "probability" in e
                else (
                    dict(e["levels"])
                    if "levels" in e
                    else (
                        _deserialise_component(e["component"])
                        if "component" in e
                        else deserialise_model(e["model"])
                    )
                )
            )
            for e in d["events"]
        }
        groups = _ccf_from_list(d.get("ccf_groups"))
        return cls(
            gates,
            events,
            top=_node_name(d["top"]),
            ccf_groups=groups,
            repair_crews=d.get("repair_crews"),
            uncertainty=_uncertainty_from_list(d.get("uncertainty"), groups),
        )

    def to_json(self, fp=None, **json_kwargs) -> Optional[str]:
        """The tree as a JSON document (see ``to_dict``): returned, or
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
        """
        from repyability.utils.json_io import write_json

        return write_json(json.dumps(self.to_dict(), **json_kwargs), fp)

    def to_open_psa(
        self, t: Optional[float] = None, name: str = "fault-tree"
    ) -> str:
        """The tree as an Open-PSA Model Exchange Format (MEF) document, the
        XML that PRA tools (SCRAM, XFTA, RiskSpectrum's importer, ...)
        read.

        What the format holds is exported: the OR, AND, VOTE (``atleast``)
        and NOT gates, an FDEP gate as its static equivalent (each event
        it forces an OR of the event and its triggers), events given as
        probabilities, exponential and Weibull lives as expressions of the
        mission time, common-cause groups splitting a probability (a
        ``BetaFactor``, an ``MGL`` and an ``AlphaFactor`` as the format's
        beta-factor, MGL and alpha-factor models), and repaired and tested
        events of exponential lives and repairs as ``GLM`` and
        ``periodic-test`` expressions. The ``uncertainty`` the tree
        carries is written as random deviates: a surpyval ``LogNormal``
        (an error factor) as a ``lognormal-deviate``, and a ``Normal``,
        ``Uniform``, ``Gamma`` or ``Beta`` as the deviate of its name,
        each in the place of the number it is of, and once, as a
        ``parameter``, for events drawn together. A name that is not an
        MEF identifier is made one, the name as given kept as its
        ``label``.

        Parameters
        ----------
        t : float, optional
            A time at which to export every event's probability (a
            repaired event's unavailability), for events whose models the
            format has no expression for, each a number without its
            uncertainty; by default None: each event as its model.
        name : str, optional
            The fault tree's name in the document, by default
            ``"fault-tree"``.

        Returns
        -------
        str
            The document.

        Raises
        ------
        NotImplementedError
            For a tree with dynamic gates (PAND, SPARE, SEQ), which the
            format has no gates for; for an event whose model it has no
            expression for (a repaired event's life or repair that is not
            exponential, a test time that is not fixed, an inspection's
            other options), unless ``t`` is given; and for a common-cause
            group splitting the failure rate, an ``MGL`` or ``AlphaFactor``
            of three or more members whose shared causes exclude each other
            (the format's are independent: ``shocks="independent"``), and
            a group of another model. For an uncertainty the format has no
            deviate for (``"fit"``, a list of models, another
            distribution, an ``AlphaFactor``'s), or of a number that is
            not its distribution's mean, which is the value the format gives
            a deviate, unless ``t`` is given.

        Examples
        --------
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"no cooling": ("or", ["valve", "no flow"]),
        ...      "no flow": ("and", ["pump 1", "pump 2"])},
        ...     {"pump 1": 0.1, "pump 2": 0.1, "valve": 0.05},
        ... )
        >>> line = tree.to_open_psa().splitlines()[3]
        >>> line.startswith('    <define-gate name="no_cooling"><label>')
        True
        """
        from repyability._ft_open_psa import to_open_psa

        if t is not None:
            if np.ndim(t) != 0:
                raise ValueError("t must be a single number.")
            t = float(real_array(t, "t"))
        return to_open_psa(self, t, name)

    @classmethod
    def from_open_psa(
        cls,
        source,
        tree: Optional[str] = None,
        mission_time: Optional[float] = None,
        *,
        top: Optional[str] = None,
    ) -> "FaultTree":
        """Read a fault tree from an Open-PSA Model Exchange Format (MEF)
        document: the inverse of ``to_open_psa``, and a way in for trees
        that other PRA tools write.

        Read are the gates ``or``, ``and``, ``atleast``, ``not``, and
        ``nand``, ``nor`` and ``xor`` (of two inputs) through NOT gates; a
        formula nested in a gate becomes a gate of its own, named after
        it (``"gate/1"``, ...). Basic events read as probabilities, as
        surpyval ``Exponential`` and ``Weibull`` lives where their
        expression is an ``exponential`` or ``Weibull`` of the mission time
        (so the tree keeps its time dependence), or as the value of any
        other expression (``float``, ``parameter``, arithmetic) at
        ``mission_time``. House events read as probabilities 0 and 1, a
        common-cause group of the ``beta-factor``, ``MGL``,
        ``alpha-factor`` or ``phi-factor`` model as a ``CCFGroup`` of a
        ``BetaFactor``, an ``MGL`` or an ``AlphaFactor``, and a ``GLM`` or
        ``periodic-test`` of the mission time as a repaired or tested
        event's component spec, where it is one. A name the writer made an
        identifier comes back from its ``label``; names read as text.

        A ``lognormal-deviate``, ``normal-deviate``, ``uniform-deviate``,
        ``gamma-deviate`` or ``beta-deviate`` reads as its mean, the value
        the format gives it, and the tree carries its distribution as its
        ``uncertainty``, ready for
        [`top_event_probability_uncertainty`][repyability.FaultTree.top_event_probability_uncertainty]:
        for an event's whole probability, a parameter of its life or
        repair, and the factors of a beta-factor or MGL group. Events that
        use one ``parameter`` are drawn together, as the format draws it
        once.

        Parameters
        ----------
        source : str, os.PathLike or file
            The document: its text, a path to a file holding it, or a file
            opened for reading.
        tree : str, optional
            The name of the ``define-fault-tree`` to read; by default the
            document's only one.
        mission_time : float, optional
            The time at which to read an event's probability that is an
            expression of the mission time other than an exponential or
            Weibull life; by default None: such an event is refused.
        top : str, optional
            The top event, a gate (keyword only); by default the one gate
            that is no gate's input. Only what is below it is read.

        Returns
        -------
        FaultTree
            The tree.

        Raises
        ------
        ValueError
            For a document that declares a document type or an entity
            (refused before it is parsed, as the input is untrusted), that
            is not well-formed MEF, that defines several fault trees and no
            ``tree``, or whose gates form a loop or name an input it does
            not define.
        NotImplementedError
            For what is not read, named with the reason: a ``GLM`` or
            ``periodic-test`` that is not a repaired or tested event's (a
            failure on demand, a test that misses failures, ...), a
            ``phi-factor`` group whose members' sets do not add up to their
            probability, the ``iff``, ``imply`` and ``cardinality``
            formulas, a random deviate inside arithmetic or of another
            kind (a ``histogram``), and event trees (which
            [`EventTree.from_open_psa`][repyability.EventTree.from_open_psa]
            reads).

        Examples
        --------
        >>> from repyability import FaultTree
        >>> tree = FaultTree(
        ...     {"no cooling": ("or", ["valve", "no flow"]),
        ...      "no flow": ("and", ["pump 1", "pump 2"])},
        ...     {"pump 1": 0.1, "pump 2": 0.1, "valve": 0.05},
        ... )
        >>> again = FaultTree.from_open_psa(tree.to_open_psa())
        >>> again.gates == tree.gates
        True
        >>> round(again.top_event_probability(), 4)
        0.0595
        """
        from repyability._ft_open_psa import from_open_psa

        return from_open_psa(cls, source, tree, mission_time, top)

    @classmethod
    def from_json(cls, s) -> "FaultTree":
        """Rebuild a tree from ``to_json``'s output.

        Parameters
        ----------
        s : str, os.PathLike or file
            The JSON document: its text, a path to a file holding it, or a
            file opened for reading.

        Returns
        -------
        FaultTree
            The tree.
        """
        from repyability.utils.json_io import read_json

        return cls.from_dict(json.loads(read_json(s)))


def _refuse_beside_levels(
    given: Dict[Hashable, _Gate], ccf_groups, repair_crews, uncertainty
) -> None:
    """Raise if a tree with level gates is given what they are not worked
    out with."""
    dynamic = {g.kind for g in given.values()} & set(DYNAMIC_KINDS)
    for what, there, instead in (
        (
            "dynamic gates (PAND, SPARE, SEQ)",
            dynamic,
            "ask a tree of the part under them for its "
            "top_event_probability and give that as an event, if the part "
            "shares no event with the rest",
        ),
        (
            "common-cause groups",
            ccf_groups,
            "write each shared cause as an event of its own, under an OR "
            "gate with each event it causes",
        ),
        (
            "repair_crews",
            repair_crews is not None,
            "leave repair_crews out, for a crew for each event",
        ),
        (
            "an uncertainty",
            uncertainty,
            "build a tree for each draw of the uncertain numbers and ask it",
        ),
    ):
        if there:
            raise NotImplementedError(
                f"Level gates and {what} in one tree are not supported: "
                f"{instead}."
            )


def _without_levels(
    given: Dict[Hashable, _Gate], events: Mapping[Hashable, Any]
) -> Tuple[Dict[Hashable, _Gate], _ft_levels.Levels]:
    """The gates with each level gate written out: as the AND of its
    component's steps to the level (see ``_ft_levels``), as is a component
    that level gates ask about used as an input itself, which has failed
    (``AtLevel``); an FDEP gate that forces such a component forces every
    step. With them, what the gates ask of which components."""
    asked: Dict[Hashable, set] = {}
    for name, gate in given.items():
        if gate.kind != "level":
            continue
        (event,) = gate.inputs
        if event not in events:
            raise ValueError(
                f"Level gate {name!r} asks at what level a basic event's "
                f"component is, and {event!r} is a gate."
            )
        levels = _ft_levels.levels_of(event, events[event])
        if tidy(gate.level) not in levels[1:]:
            raise ValueError(
                f"Level gate {name!r}: event {event!r} has no level "
                f"{gate.level:g} below its highest. Ask about one of "
                f"{', '.join(f'{level:g}' for level in levels[1:])}."
            )
        asked.setdefault(event, set()).add(tidy(gate.level))
    # What each other gate takes to have occurred: a component, failed.
    used = {
        name: gate.inputs[:1] if gate.kind == "fdep" else gate.inputs
        for name, gate in given.items()
        if gate.kind != "level"
    }
    for inputs in used.values():
        for event in asked.keys() & set(inputs):
            asked[event].add(0.0)
    leaves = {
        event: tuple((event, level) for level in sorted(found, reverse=True))
        for event, found in asked.items()
    }
    out: Dict[Hashable, _Gate] = {}

    def place(x: Hashable) -> Hashable:
        steps = leaves.get(x, (x,))
        if len(steps) == 1:
            return steps[0]
        failed = AtLevel(x, 0.0, len(steps))
        out[failed] = _Gate("and", len(steps), steps)
        return failed

    for name, gate in given.items():
        if gate.kind == "level":
            (event,) = gate.inputs
            k = leaves[event].index((event, tidy(gate.level))) + 1
            out[name] = _Gate("and", k, leaves[event][:k])
            continue
        inputs = tuple(place(x) for x in used[name])
        for forced in gate.inputs[len(inputs) :]:  # noqa: E203
            inputs += leaves.get(forced, (forced,))
        out[name] = gate._replace(inputs=inputs)
    named = {step for steps in leaves.values() for step in steps}
    clash = (named | (set(out) - set(given))) & (set(given) | set(events))
    if clash:
        raise ValueError(
            f"Name(s) {sorted(map(str, clash))} are what the tree calls a "
            "component at a level, (event, level): rename the gate(s) or "
            "event(s)."
        )
    return out, _ft_levels.Levels(leaves, events)


def _without_fdep(given: Dict[Hashable, _Gate], events) -> dict:
    """The gates with each functional dependency written out: a basic
    event an FDEP gate forces is replaced, wherever it is an input, by an
    OR gate (named ``Forced(event)``) of itself and its triggers, so it
    occurs at the first of its own occurrence and theirs. The FDEP gates
    themselves, which have no output, are left out."""
    triggers: Dict[Hashable, List[Hashable]] = {}
    for name, gate in given.items():
        if gate.kind != "fdep":
            continue
        trigger, *dependents = gate.inputs
        for d in dependents:
            if d not in events:
                raise ValueError(
                    f"FDEP gate {name!r}: the dependent {d!r} must be a "
                    "basic event."
                )
            if trigger not in triggers.setdefault(d, []):
                triggers[d].append(trigger)
    if not triggers:
        return dict(given)
    for name, gate in given.items():
        held = gate.inputs[1:] if gate.kind == "spare" else gate.inputs
        if gate.kind in ("spare", "seq") and set(held) & set(triggers):
            raise NotImplementedError(
                f"{gate.kind.upper()} gate {name!r}: an event an FDEP gate "
                f"forces ({sorted(map(str, set(held) & set(triggers)))}) as a "
                + ("spare" if gate.kind == "spare" else "member of a sequence")
                + " is not supported, and RePyability has no other way to it "
                "yet. A trigger that fails every unit of the gate can go "
                "above it instead: an OR gate of the trigger and the gate."
            )

    def place(x):
        return Forced(x) if x in triggers else x

    out: Dict[Hashable, _Gate] = {
        name: gate._replace(inputs=tuple(place(x) for x in gate.inputs))
        for name, gate in given.items()
        if gate.kind != "fdep"
    }
    for d, ts in triggers.items():
        out[Forced(d)] = _Gate("or", 1, (d, *(place(t) for t in ts)))
    return out


def _pruned(
    terms: list, roots: List[int], plan: Optional[Tuple[list, int]] = None
) -> Decomposition:
    """The decomposition over the terms under ``roots`` (renumbered, kept in
    order): the one root's, or the core's decision diagram, ``plan``, its
    pivots renumbered too."""
    keep: set = set()
    stack = list(roots)
    while stack:
        v = stack.pop()
        if v in keep:
            continue
        keep.add(v)
        if terms[v][0] != NODE:
            stack.extend(terms[v][1])
    position: Dict[int, int] = {}
    tree: list = []
    for v, term in enumerate(terms):
        if v not in keep:
            continue
        position[v] = len(tree)
        if term[0] == NODE:
            tree.append(term)
        else:
            children = tuple(position[c] for c in term[1])
            tree.append((term[0], children, *term[2:]))
    if plan is None:
        return Decomposition(tree, root=position[roots[0]])
    steps, root = plan
    if root == 1:  # the top never occurs
        return Decomposition([])
    return Decomposition(
        tree, plan=([(position[p], a, b) for p, a, b in steps], root)
    )


def _fixed_probability(model) -> float:
    """An event's probability that does not change with time (a float,
    or a model whose ``sf`` is constant): of having occurred."""
    if isinstance(model, float):
        return model
    return float(np.ravel(np.asarray(model.ff(1.0), dtype=float))[0])


def _model_is_fixed(model) -> bool:
    from repyability.rbd.non_repairable_rbd import NonRepairableRBD

    return NonRepairableRBD._model_is_fixed(model)
