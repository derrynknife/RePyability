"""A ``RepairableRBD``'s inputs, checked: the keys a component's spec may
carry and the rules each takes (preventive maintenance, inspection,
standby groups, imperfect repair, costs), the maintenance groups and the
common-cause groups. The constructor calls these; the keys are also the
class's attributes (``RepairableRBD.PREVENTIVE_KEYS``, ...).
"""

import math
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Hashable,
    NamedTuple,
    Optional,
    Tuple,
)

import numpy as np

from repyability.rbd import _requirements, _shelves
from repyability.rbd._covariate_schedule import is_scheduled
from repyability.rbd._degradation import (
    is_degradation,
)
from repyability.rbd._model_utils import is_mixture
from repyability.rbd._repair_delay import fixed_time

if TYPE_CHECKING:
    pass
from repyability.rbd._events import (
    GROUP_KINDS,
    _Imperfect,
    _Inspection,
    _MaintenanceGroup,
    _Preventive,
    _Restoration,
    _Standby,
    _Upgrade,
)
from repyability.utils.checks import (
    is_number,
    no_distribution,
    number_or_nan,
    one_of,
    positive,
    real_array,
    unfitted_distribution,
    whole_number,
)

#: Optional per-component cost fields accepted in a component spec dict.
COST_KEYS = ("repair_cost", "replace_cost", "downtime_cost")

#: The costs charged per failure, which may also be given as a
#: distribution of the cost (drawn afresh at each failure).
PER_FAILURE_COST_KEYS = ("repair_cost", "replace_cost")

#: Every key a component spec dict may carry.
COMPONENT_SPEC_KEYS = (
    ("reliability", "repairability", "repair_delay")
    + COST_KEYS
    + (
        "preventive",
        "inspection",
        "acquisition_cost",
        "priority",
        "standby",
        "load_sharing",
        "identical",
        "group",
        "repair",
        "replace_after",
        "duty",
        "covariates",
        "upgrade",
        "salvage",
        "escalation",
        "retire_at",
        "spares",
        "demand_rate",
        "demand_times",
        "demand_plan",
        "demand_basis",
        "demand",
    )
)

#: The keys of a component's own money, taken by a valuation
#: (``expected_npv``) as its arguments of the same names for the node.
VALUATION_KEYS = ("salvage", "escalation", "retire_at")

#: The keys of a component's ``"spares"`` spec: its shelf of spares
#: (see ``_shelves``).
SPARES_KEYS = _shelves.SPEC_KEYS

#: The keys of a component's ``"upgrade"`` spec.
UPGRADE_KEYS = ("at", "reliability", "cost", "replace_in_service")

#: The models of imperfect repair a spec's ``"repair"`` can name.
REPAIR_MODELS = ("kijima1", "kijima2")

#: The keys of a component's ``"preventive"`` spec.
PREVENTIVE_KEYS = (
    "interval",
    "policy",
    "duration",
    "cost",
    "threshold",
    "inspection_cost",
    "opportunity",
    "level",
    "calendar",
    "restoration",
    "restore_to",
    "replace_every",
    "replacement_cost",
    "shutdown",
    "older_than",
    "basis",
    "replace_at",
)

#: The keys of a ``"preventive"`` spec that make its task restore the unit
#: only partly (Kijima), and replace it as new at every so many tasks.
RESTORATION_KEYS = (
    "restoration",
    "restore_to",
    "replace_every",
    "replacement_cost",
)

#: The policies a ``"preventive"`` spec can name: replacement at an
#: age, on a calendar (block), on the condition an inspection finds, or
#: on a ``CalendarPolicy``'s threshold at each time (#319).
PREVENTIVE_POLICIES = ("age", "block", "condition", "calendar")

#: The keys of a maintenance group's options.
GROUP_KEYS = ("setup_cost", "system_down")

#: The keys of a component's ``"inspection"`` spec.
INSPECTION_KEYS = (
    "interval",
    "duration",
    "cost",
    "offset",
    "coverage",
    "full_test",
    "shutdown",
    "basis",
)

#: The keys of a component's ``"standby"`` spec.
STANDBY_KEYS = ("units", "k", "dormancy_factor", "switching_probability")

#: The keys of a component's ``"load_sharing"`` spec.
LOAD_SHARING_KEYS = ("units", "k", "load")

#: The keys of a component's ``"identical"`` spec.
IDENTICAL_KEYS = ("units", "k")

#: The spec keys that make a component a group of units (see
#: ``_events._Standby``).
GROUP_KEYS_OF_UNITS = ("standby", "load_sharing", "identical")

#: The spec keys a load-sharing group or a block of identical units does
#: not take yet, and what each is.
_NOT_FOR_UNITS = (
    ("preventive", "a preventive schedule"),
    ("inspection", "an inspection"),
    ("group", "a maintenance group"),
    ("repair", "an imperfect repair"),
    ("replace_after", "an imperfect repair"),
    ("duty", "a duty"),
    ("covariates", "a covariate schedule"),
    ("upgrade", "an upgrade"),
)

#: The costs charged per action (per failure, per preventive
#: replacement or per inspection), which may be distributions.
_PER_ACTION_COST_KEYS = PER_FAILURE_COST_KEYS + (
    "preventive_cost",
    "inspection_cost",
    "replacement_cost",
)


#: The share of its interval below which a test offset is taken as 0: the
#: first test at the interval, not one at the start of a new unit (#237).
_TINY_OFFSET = 1e-9


def _mean_cost(cost) -> float:
    """A declared cost's expected value: the number itself, or the mean of a
    cost distribution."""
    if isinstance(cost, float):
        return cost
    return float(np.ravel(cost.mean())[0])


def own_copy(rbd):
    """A ``RepairableRBD`` built again from ``rbd``'s arguments, its
    own nested diagrams copied too: the same sub-system with a
    simulation state of its own, for a second node drawn with it."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    args = dict(rbd._init_args)
    args["components"] = {
        name: own_copy(c) if isinstance(c, RepairableRBD) else c
        for name, c in args["components"].items()
    }
    return RepairableRBD(**args)


def _validate_ccf_groups(rbd, ccf_groups) -> list:
    """The common-cause groups, checked: each a ``CCFGroup`` of
    components of this RBD (not a nested RBD or a standby group), each
    component in one group at most, the members of a group identical
    (the same life and repair models, compared through their saved
    form)."""
    if not ccf_groups:
        return []
    from repyability.rbd.ccf import checked_groups
    from repyability.rbd.repairable_rbd import RepairableRBD
    from repyability.rbd.serialisation import serialise_model

    def check_member(member, group):
        if member not in rbd.components:
            raise _requirements._not_a_component(
                rbd, member, f"common-cause group {list(group.members)}"
            )
        if (
            isinstance(rbd.components[member], RepairableRBD)
            or member in rbd._standby
        ):
            if member in rbd._standby and rbd._standby[member].key == "markov":
                raise ValueError(
                    f"CCF group member {member!r} is a Markov component, "
                    "which fails by its own chain's moves, not at a "
                    "failure rate a shared cause takes a share of: write "
                    "the shared cause as a component in series, or give "
                    "the member a life and a repair."
                )
            raise ValueError(
                f"CCF group member {member!r} is a nested RBD or a "
                "standby group: a group's members are single "
                "components."
            )

    def saved(member):
        component = rbd.components[member]
        return (
            serialise_model(component.reliability),
            serialise_model(component.time_to_replace),
        )

    return checked_groups(
        ccf_groups,
        check_member,
        saved,
        lambda group: (
            f"The members of a CCF group, {list(group.members)}, "
            "must be identical components, with the same life and "
            "repair models."
        ),
        shocks=True,
    )


def _validate_imperfect(rbd, node, spec: dict) -> Optional[_Imperfect]:
    """A component spec's imperfect repair (``"repair"`` and
    ``"replace_after"``), validated; None if it is renewed by every
    repair, as by default (a restoration factor of 0)."""
    repair, limit = spec.get("repair"), spec.get("replace_after")
    if repair is None and limit is None:
        return None
    q, model, process = 0.0, "", None
    if isinstance(repair, dict) and repair.get("model") == "process":
        process = _validate_process(node, spec)
        model, q = "process", 1.0
    elif repair is not None:
        model, q = _kijima_factor(node, repair, "repair", "is minimal repair")
    if limit is not None:
        if (
            isinstance(limit, bool)
            or not isinstance(limit, (int, np.integer))
            or limit < 1
        ):
            raise ValueError(
                f"Component {node!r}: replace_after must be a whole "
                f"number of failures of at least 1, got {limit!r}."
            )
        if q == 0.0:
            raise ValueError(
                f"Component {node!r}: replace_after needs imperfect "
                "repair (a 'repair' with q above 0): renewed by every "
                "repair, the unit is as new after each failure anyway."
            )
        limit = int(limit)
    if q == 0.0:
        return None
    if spec.get("standby") is not None:
        raise ValueError(
            f"Component {node!r} is a standby group, whose units are "
            "renewed by their repairs, so it cannot be repaired "
            "imperfectly."
        )
    preventive = spec.get("preventive")
    if isinstance(preventive, dict) and preventive.get("policy") == (
        "condition"
    ):
        raise ValueError(
            f"Component {node!r} is replaced on condition, judged by its "
            "age as new, so it cannot be repaired imperfectly."
        )
    life = spec["reliability"]
    if process is not None:
        if isinstance(preventive, dict) and (
            preventive.get("restoration") is not None
            or preventive.get("restore_to")
        ):
            raise ValueError(
                f"Component {node!r} is repaired by its fitted "
                f"{process.kind} model's own rule, which a task restoring "
                "it partly cannot be put together with: give its "
                "preventive maintenance no 'restoration' (a task then "
                "replaces it)."
            )
        return _Imperfect(model, q, limit, process)
    if not (
        is_mixture(life)
        or is_scheduled(life)
        or (hasattr(life, "Hf") and hasattr(life, "qf"))
    ):
        raise ValueError(
            f"Component {node!r}: an imperfectly repaired unit's lives "
            "are drawn given its virtual age, which needs a lifetime "
            "model with a cumulative hazard (Hf) and quantiles (qf), "
            "such as a surpyval distribution."
        )
    return _Imperfect(model, q, limit)


def _validate_process(node, spec: dict):
    """The fitted renewal process of a ``"repair"`` of ``{"model":
    "process", "process": model}`` (see ``_processes``), checked: a
    surpyval renewal process whose repairs are not Kijima's, given with
    its own life from new as the spec's ``"reliability"``."""
    from repyability.rbd._processes import first_life, is_renewal_process

    repair = spec["repair"]
    process = repair.get("process")
    if (
        set(repair) != {"model", "process"}
        or not is_renewal_process(process)
        or str(process.kind) == "Generalized Renewal"
    ):
        raise ValueError(
            f"Component {node!r}: a 'process' repair is a dict of 'model' "
            "('process') and 'process', a fitted surpyval G1, ARA or ARI "
            f"model, got {repair!r}. Give the fitted model as the "
            "component's 'reliability' instead, with no 'repair'."
        )
    life, own = spec["reliability"], first_life(process)
    probe = np.asarray(own.qf(np.array([0.1, 0.5, 0.9])), dtype=float)
    if not np.allclose(
        np.asarray(life.sf(probe), dtype=float),
        np.asarray(own.sf(probe), dtype=float),
        rtol=1e-12,
        atol=0.0,
    ):
        raise ValueError(
            f"Component {node!r}: its reliability is not the life from new "
            f"of its fitted {process.kind} model. Give the fitted model as "
            "the component's 'reliability' instead, with no 'repair'."
        )
    return process


def _kijima_factor(
    node, given, what: str, at_one: str, also: str = "", harmful=False
) -> Tuple[str, float]:
    """A Kijima ``(model, q)`` given as a dict of a ``"model"`` and its
    restoration factor ``"q"``, checked: ``what`` names it ("repair",
    "the preventive restoration"), ``at_one`` says what ``q = 1`` is,
    and ``also`` what else it may be given as. ``q`` is in [0, 1], or,
    with ``harmful`` (a preventive task's restoration), any finite number
    from 0: above 1, a task that leaves the unit older than it was
    (harmful or invasive maintenance)."""
    if (
        not isinstance(given, dict)
        or set(given) != {"model", "q"}
        or given["model"] not in REPAIR_MODELS
    ):
        raise ValueError(
            f"Component {node!r}: {what} must be a dict of a "
            f"'model' ({' or '.join(map(repr, REPAIR_MODELS))}) "
            f"and its restoration factor 'q'{also}, got {given!r}."
        )
    q = given["q"]
    number = not isinstance(q, bool) and isinstance(q, (int, float, np.number))
    most = math.inf if harmful else 1.0
    if not (number and 0.0 <= float(q) <= most and math.isfinite(float(q))):
        if harmful:
            raise ValueError(
                f"Component {node!r}: the restoration factor q must be "
                f"a finite number, 0 or more (0 renews the unit, 1 "
                f"{at_one}, above 1 leaves it older: harmful "
                f"maintenance), got {q!r}."
            )
        raise ValueError(
            f"Component {node!r}: the restoration factor q must be "
            f"a number in [0, 1] (0 renews the unit, 1 {at_one}), "
            f"got {q!r}. Only a preventive task's restoration may be "
            "above 1 (harmful maintenance): a repair cannot leave a unit "
            "older than it was."
        )
    return given["model"], float(q)


#: A ``_Restoration``'s ``kijima`` for a task that restores the unit to
#: a virtual age (``"restore_to"``), whose ``q`` is the age.
TO_AGE = "to_age"


def _restore_to(node, preventive: dict) -> Optional[float]:
    """A ``"preventive"`` spec's ``"restore_to"``, checked: the virtual
    age a task leaves the unit at (0 renews it), or None."""
    to = preventive.get("restore_to")
    if to is None:
        return None
    age = number_or_nan(to)
    if not (age >= 0.0 and math.isfinite(age)):
        raise ValueError(
            f"Component {node!r}: restore_to is the virtual age a task "
            "leaves the unit at, in the models' unit: a finite number, 0 "
            f"or more (0 renews it); got {to!r}."
        )
    return age


def _validate_restoration(
    node,
    spec: dict,
    schedule: Optional[_Preventive],
    imperfect: Optional[_Imperfect],
) -> Tuple[Optional[_Restoration], Any]:
    """A component's preventive task that restores it only partly (the
    ``"preventive"`` spec's ``"restoration"``, ``"replace_every"`` and
    ``"replacement_cost"``), validated: the restoration, and the cost of a
    task that replaces (None for the task's own). None for a task that
    renews the unit, as by default: no restoration, or one exactly as new
    (``q = 0`` under Kijima II, or under Kijima I when the unit's repairs
    renew it, so that its virtual age is 0 at every task)."""
    preventive = spec.get("preventive")
    if not isinstance(preventive, dict):
        return None, None
    given = preventive.get("restoration")
    every = preventive.get("replace_every")
    cost = preventive.get("replacement_cost")
    to = _restore_to(node, preventive)
    if to is not None and given is not None:
        raise ValueError(
            f"Component {node!r}: a task restores the unit by a Kijima "
            "factor ('restoration') or to an age ('restore_to'), not both: "
            "give one."
        )
    if to:
        # To a virtual age (0 renews the unit: the default, below).
        given = to
    if cost is not None and every is None:
        raise ValueError(
            f"Component {node!r}: a replacement_cost is the cost of the "
            "task that replaces the unit, so it needs replace_every."
        )
    if given is None:
        if every is not None:
            raise ValueError(
                f"Component {node!r}: replace_every needs a restoration "
                "with q above 0: without one, every task renews the unit "
                "anyway."
            )
        return None, None
    if to:
        model, q = TO_AGE, to
    else:
        model, q = _kijima_factor(
            node,
            given,
            "the preventive restoration",
            "leaves it as old as it was",
            ", or a fitted surpyval GeneralizedRenewal (Kijima I or II)",
            harmful=True,
        )
    if every is not None:
        if (
            isinstance(every, bool)
            or not isinstance(every, (int, np.integer))
            or every < 1
        ):
            raise ValueError(
                f"Component {node!r}: replace_every must be a whole "
                f"number of tasks of at least 2, got {every!r}."
            )
        if every == 1:
            raise ValueError(
                f"Component {node!r}: a replace_every of 1 replaces the "
                "unit at every task, which is preventive maintenance "
                "that renews it, the default: give no restoration and "
                "no replace_every."
            )
        if q == 0.0:
            raise ValueError(
                f"Component {node!r}: replace_every needs a restoration "
                "with q above 0."
            )
        every = int(every)
    if cost is not None:
        cost = _validate_component_cost(node, "replacement_cost", cost)
    policy = preventive.get("policy", "age")
    if policy == "calendar":
        raise ValueError(
            f"Component {node!r}: a restoration applies under the 'age', "
            "'block' and 'condition' policies. A 'calendar' policy is "
            "worked out for a unit put in as new at each replacement: "
            "give it no restoration, or schedule the task by age or "
            "block."
        )
    if preventive.get("level") is not None:
        raise ValueError(
            f"Component {node!r}: a restoration takes away part of the "
            "unit's virtual age, and a measured degradation level is not "
            "one: judge the unit by its age (a threshold), or give no "
            "restoration."
        )
    if preventive.get("opportunity") is not None:
        raise ValueError(
            f"Component {node!r}: a restoration is not taken with an "
            "opportunity yet (an early task at a stop of its maintenance "
            "group renews the unit): give one or the other."
        )
    if spec.get("standby") is not None:
        raise ValueError(
            f"Component {node!r} is a standby group, whose units are "
            "renewed by their tasks, so its task cannot restore it partly."
        )
    if schedule is None or (
        q == 0.0 and (model == "kijima2" or imperfect is None)
    ):
        # No task, or one that renews the unit.
        return None, None
    life = spec["reliability"]
    if not (
        is_mixture(life)
        or is_scheduled(life)
        or (hasattr(life, "Hf") and hasattr(life, "qf"))
    ):
        raise ValueError(
            f"Component {node!r}: a unit restored partly draws its lives "
            "given its virtual age, which needs a lifetime model with a "
            "cumulative hazard (Hf) and quantiles (qf), such as a "
            "surpyval distribution."
        )
    return _Restoration(model, q, every), cost


def _validate_groups(
    rbd, options: Optional[dict]
) -> Dict[Hashable, _MaintenanceGroup]:
    """The maintenance groups (#108), from the components' ``"group"``
    and the options given for each, checked; and the members that can
    be renewed early (``_early_members``: those with an opportunity, but
    not one alone in its group, which has no stop but its own)."""
    members: Dict[Hashable, list] = {}
    for node, group in rbd._member_group.items():
        try:
            hash(group)
        except TypeError:
            raise ValueError(
                f"Component {node!r}: a group is named by a hashable "
                f"value, got {group!r}."
            ) from None
        for spec_key, what in (
            ("_inspection", "hidden failures"),
            ("_standby", "a standby group"),
        ):
            if node in getattr(rbd, spec_key):
                raise ValueError(
                    f"Component {node!r} has {what}, so it cannot be in "
                    "a maintenance group."
                )
        members.setdefault(group, []).append(node)
    early = [
        node
        for node, schedule in rbd._preventive.items()
        if schedule.opportunity < schedule.interval
    ]
    for node in early:
        if node not in rbd._member_group:
            raise ValueError(
                f"Component {node!r} has an opportunity, but no "
                "maintenance group to give it one: add a 'group'."
            )
    options = dict(options or {})
    unknown = set(options) - set(members)
    if unknown:
        raise ValueError(
            f"maintenance_groups names group(s) "
            f"{sorted(map(str, unknown))} that no component is in."
        )
    out: Dict[Hashable, _MaintenanceGroup] = {}
    for group, nodes in members.items():
        given = options.get(group) or {}
        if not isinstance(given, dict) or set(given) - set(GROUP_KEYS):
            raise ValueError(
                f"Maintenance group {group!r}: its options must be a "
                f"dict of {', '.join(GROUP_KEYS)}, got {given!r}."
            )
        setup = given.get("setup_cost")
        setup = (
            0.0
            if setup is None
            else _validate_cost(group, "setup_cost", setup)
        )
        system_down = given.get("system_down", False)
        if not isinstance(system_down, bool):
            raise ValueError(
                f"Maintenance group {group!r}: system_down must be True "
                f"or False, got {system_down!r}."
            )
        out[group] = _MaintenanceGroup(tuple(nodes), setup, system_down)
    rbd._early_members = set()
    for node in early:
        group = out[rbd._member_group[node]]
        if len(group.members) > 1 or group.system_down:
            rbd._early_members.add(node)
    return out


def _unknown_component(node, component) -> str:
    """Why ``component`` cannot be node ``node``: it is none of the
    kinds a node can be."""
    from repyability.rbd.joint_node import NOT_REPAIRABLE, is_joint
    from repyability.repairable import Repairable

    kinds = (
        "Give a spec dict with 'reliability' and 'repairability', a "
        "NonRepairable, a MarkovComponent, or a nested RepairableRBD (or, "
        "for a junction "
        "that never fails, such as a k-out-of-n vote point, "
        "PerfectReliability)."
    )
    if is_joint(component):
        return f"Component {node!r}: {NOT_REPAIRABLE}"
    if isinstance(component, Repairable):
        return (
            f"Component {node!r} is a Repairable, which models the "
            "minimal or imperfect repair of a single unit: it cannot be "
            "a node, whose repairs renew it as new. " + kinds
        )
    spec = (
        "{'reliability': <its life>, 'repairability': <its repair "
        "times, or 'instant'>}"
    )
    distribution = unfitted_distribution(component)
    if distribution is not None:
        return (
            f"Component {node!r} is surpyval's {distribution} "
            f"distribution itself: fit it to data "
            f"(surv.{distribution}.fit(times)) or give its parameters "
            f"(surv.{distribution}.from_params([...])), and give it "
            f"with its repairs, as {spec}."
        )
    if callable(getattr(component, "sf", None)):
        return (
            f"Component {node!r} is a model of a life alone (a "
            f"{type(component).__name__}); a repairable component needs "
            f"its repairs too: give {spec}."
        )
    return f"Component {node!r} is a {type(component).__name__}. " + kinds


def _validate_component_spec(node, spec: dict) -> None:
    """Reject unknown keys in a component spec.

    A mistyped cost key (``repair_costs``) would otherwise be silently
    ignored and priced at zero, which is a quiet way to get the money
    wrong; surface it at construction instead.
    """
    unknown = set(spec) - set(COMPONENT_SPEC_KEYS)
    if unknown:
        raise ValueError(
            f"Component {node!r} has unknown key(s) "
            f"{sorted(map(str, unknown))}. A component spec takes "
            f"{', '.join(COMPONENT_SPEC_KEYS)}."
        )
    for key, what in (
        ("reliability", "its lives (time to failure)"),
        ("repairability", "its repair times"),
    ):
        if key not in spec:
            raise ValueError(
                f"Component {node!r} needs a {key!r}: the "
                f"distribution of {what}."
            )
        value = spec[key]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            mean = "MTTF" if key == "reliability" else "MTTR"
            instant = (
                ", or 'instant' for a repair in zero time"
                if key == "repairability"
                else ""
            )
            raise TypeError(
                f"Component {node!r}: {key} is the number {value!r}, "
                f"not a distribution of {what}. For an {mean} of "
                f"{value:g}, give e.g. "
                f"surpyval.Exponential.from_params([1 / {value:g}]); "
                "for a fixed time, "
                f"surpyval.ExactEventTime.from_params([{value:g}])"
                f"{instant}."
            )


def demand_probability(node, spec: dict) -> Optional[float]:
    """The probability ``p`` that a demand fails a component whose spec
    says when demands come (see ``_demands.demand_probability``), or None
    for a spec with none."""
    from repyability.rbd import _demands

    return _demands.demand_probability(node, spec)


def on_demand(components: dict) -> dict:
    """The components, each spec that says when demands come on a
    probability of failing per demand given the life they make (see
    ``_demands.on_demand``): at a ``"demand_rate"`` ``d``, an exponential
    life of rate ``d p``; at set times (``"demand_times"``), a life that
    ends only at them; on a ``"demand_plan"`` that changes, an
    exponential life in demands on the plan's clock. One life for each
    probability and plan, so that components sharing them share it. The
    specs as given keep the probability and the demands, for saving and
    levers."""
    from repyability.rbd import _demands

    built: dict = {}
    return {
        name: (
            _demands.on_demand(name, component, built)
            if isinstance(component, dict)
            else component
        )
        for name, component in components.items()
    }


def _saved_name(saved: dict) -> str:
    """A model's saved form in a few words, for a message."""
    if saved.get("kind") == "surpyval":
        model = saved["model"]
        return f"{model.get('distribution')} {model.get('params')}"
    return str(saved.get("kind"))


def _validate_calendar(node, spec: dict, policy: str, life):
    """A ``"calendar"`` policy's ``CalendarPolicy`` (#319), checked: given
    under that policy and no other, with no interval (its thresholds say
    when) and no cost (its calendar's prices are charged), and worked out
    for the component's own ``life`` (the policy carries the saved form
    of the life it was worked out for; one that does not save passes)."""
    from repyability.maintenance import CalendarPolicy
    from repyability.rbd.serialisation import serialise_model

    given = spec.get("calendar")
    if policy != "calendar":
        if given is not None:
            raise ValueError(
                f"Component {node!r}: a calendar applies only to the "
                "'calendar' policy."
            )
        return None
    from repyability.maintenance import ShutdownPolicy

    if isinstance(given, ShutdownPolicy):
        _check_site_policy(node, given)
    elif not isinstance(given, CalendarPolicy):
        raise ValueError(
            f"Component {node!r}: the 'calendar' policy needs a calendar, "
            "the CalendarPolicy or ShutdownPolicy of "
            f"NonRepairable.optimal_opportunity_policy; got {given!r}."
        )
    for key, why in (
        ("interval", "its policy's thresholds say when to replace"),
        ("cost", "its calendar's price at each opportunity is charged"),
    ):
        if spec.get(key) is not None:
            raise ValueError(
                f"Component {node!r}: a 'calendar' policy takes no {key}: "
                f"{why}."
            )
    if given.life is not None:
        try:
            saved = serialise_model(life)
        except (NotImplementedError, TypeError, ValueError):
            saved = None
        if saved is not None and saved != given.life:
            raise ValueError(
                f"Component {node!r}: its calendar policy was worked out "
                f"for another life ({_saved_name(given.life)}), not the "
                f"life of the component ({_saved_name(saved)}): work the "
                "policy out for it, "
                "NonRepairable(life, ...).optimal_opportunity_policy(...)."
            )
    return given


def _check_site_policy(node, policy) -> None:
    """A site's policy (``ShutdownPolicy``) on a diagram: its clock must
    be the diagram's, calendar time from the policy's ``now`` (a diagram's
    outages come from the same site, ``Opportunities.on_diagram``)."""
    layout = policy._layout
    if layout.plan is not None:
        raise ValueError(
            f"Component {node!r}: its policy was worked out on an operating "
            "plan, and a diagram's clock is calendar time: work the policy "
            "out with no plan (a life in calendar time) to use it here."
        )
    if layout.now is None:
        raise ValueError(
            f"Component {node!r}: its policy has no dates (no now=), so its "
            "shuts cannot be put on the diagram's clock: work it out with "
            "now=, the diagram's time 0."
        )


def _validate_preventive(
    node, spec, life=None, shutdowns: Optional[dict] = None
) -> Tuple[_Preventive, Any, Any]:
    """A component's ``"preventive"`` spec, validated: its schedule,
    and the cost of each replacement and of each inspection (None if
    it prices nothing); ``life`` is the component's life model, which a
    ``"level"`` needs to be a degradation process (#271). A task done at
    one of the diagram's ``shutdowns`` (its ``"shutdown"``) is the
    schedule the shut gives it (see ``_shutdowns.bound_preventive``)."""
    if not isinstance(spec, dict):
        raise ValueError(
            f"Component {node!r}: preventive must be a dict with "
            f"{', '.join(PREVENTIVE_KEYS)}, got {spec!r}."
        )
    if spec.get("rule") is not None:
        raise ValueError(
            f"Component {node!r}: its preventive task is on a recurrence "
            "rule (OnRule), whose dates need a calendar: build the diagram "
            "on one, CalendarContext(usage).diagram(edges, components), "
            "or give a UnitPlan's analyses a CalendarContext."
        )
    unknown = set(spec) - set(PREVENTIVE_KEYS)
    if unknown:
        raise ValueError(
            f"Component {node!r} has unknown preventive key(s) "
            f"{sorted(map(str, unknown))}. A preventive spec takes "
            f"{', '.join(PREVENTIVE_KEYS)}."
        )
    bound: dict = {}
    if spec.get("shutdown") is not None:
        from repyability.rbd import _shutdowns

        if spec.get("replace_at") is not None:
            raise ValueError(
                f"Component {node!r}: its preventive task is done at "
                f"shutdown {spec['shutdown']!r}, whose times apply, so it "
                "takes no replace_at: give the times to the shutdown."
            )
        spec, bound = _shutdowns.bound_preventive(node, spec, shutdowns or {})
    elif spec.get("older_than") is not None:
        raise ValueError(
            f"Component {node!r}: older_than replaces the unit at a "
            "shutdown if it is that old, so it needs a shutdown."
        )
    if spec.get("replace_at") is not None:
        spec, bound = _replaced_at(node, spec)
    policy = spec.get("policy", "age")
    if policy not in PREVENTIVE_POLICIES:
        raise ValueError(
            f"Component {node!r}: the preventive policy must be 'age', "
            f"'block', 'condition' or 'calendar', got {policy!r}."
        )
    calendar = _validate_calendar(node, spec, policy, life)
    if calendar is not None:
        interval = math.inf
    else:
        try:
            interval = number_or_nan(spec["interval"])
        except KeyError:
            raise ValueError(
                f"Component {node!r}: a preventive spec needs an interval."
            ) from None
    if not interval > 0.0:
        raise ValueError(
            f"Component {node!r}: the preventive interval must be a "
            f"positive number (inf for none), got {spec['interval']!r}."
        )
    threshold = 0.0
    level = _validate_level(node, spec, policy, life)
    if policy == "condition" and level is None:
        if spec.get("threshold") is None:
            raise ValueError(
                f"Component {node!r}: the 'condition' policy needs a "
                "threshold: the probability of failing before the next "
                "inspection above which the unit is replaced (or, for "
                "a degradation process, a level)."
            )
        threshold = spec["threshold"]
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float, np.number))
            or not 0.0 <= float(threshold) <= 1.0
        ):
            raise ValueError(
                f"Component {node!r}: the threshold must be a "
                f"probability, in [0, 1], got {threshold!r}."
            )
        threshold = float(threshold)
    elif policy != "condition":
        for key in ("threshold", "inspection_cost"):
            if spec.get(key) is not None:
                raise ValueError(
                    f"Component {node!r}: {key} applies only to the "
                    "'condition' policy, which inspects the unit."
                )
    opportunity = math.inf
    if spec.get("opportunity") is not None:
        if policy not in ("age", "calendar"):
            raise ValueError(
                f"Component {node!r}: an opportunity applies only to "
                "the 'age' and 'calendar' policies (a unit renewed early "
                "at a stop of its maintenance group)."
            )
        opportunity = spec["opportunity"]
        # Under a calendar policy (no single interval, #349): any age.
        within = (
            "at least 0"
            if policy == "calendar"
            else f"from 0 to the interval ({interval:g})"
        )
        if (
            isinstance(opportunity, bool)
            or not isinstance(opportunity, (int, float, np.number))
            or not 0.0 <= float(opportunity) <= interval
        ):
            raise ValueError(
                f"Component {node!r}: the opportunity must be an age "
                f"{within}, got {opportunity!r}."
            )
        opportunity = float(opportunity)
    duration = _duration(
        node, "preventive duration", "time-to-maintain", spec.get("duration")
    )
    costs = []
    for key, name in (
        ("cost", "preventive_cost"),
        ("inspection_cost", "inspection_cost"),
    ):
        cost = spec.get(key)
        if cost is not None:
            cost = _validate_component_cost(node, name, cost)
            if isinstance(cost, float) and cost == 0.0:
                cost = None
        costs.append(cost)
    schedule = _Preventive(
        interval,
        policy,
        duration,
        threshold,
        opportunity,
        level,
        calendar,
        **bound,
    )
    return schedule, costs[0], costs[1]


def _replaced_at(node, spec: dict) -> Tuple[dict, dict]:
    """A ``"preventive"`` spec with a plan (its ``"replace_at"``: the
    times, from 0, at which the unit is replaced if it is up, and after
    the last no more), checked, as the block replacement it is: the spec
    with that policy and an interval (the shortest gap between the times,
    which only sizes the simulation's streams: the times place the
    replacements), and the ``_Preventive``'s ``times``."""
    given = spec["replace_at"]
    policy = spec.get("policy", "block")
    if policy != "block":
        raise ValueError(
            f"Component {node!r}: replace_at replaces the unit at each of "
            "its times if it is up, which is the 'block' policy at given "
            f"times, so its policy cannot be {policy!r}: leave the policy "
            "out, or give that policy an interval and no replace_at."
        )
    if spec.get("interval") is not None:
        raise ValueError(
            f"Component {node!r}: give its preventive task an interval "
            "(replaced every so often, for ever) or replace_at (replaced "
            "at those times and no more), not both."
        )
    try:
        times = np.atleast_1d(real_array(given, "replace_at"))
    except (TypeError, ValueError):
        times = np.array([math.nan])
    if (
        times.ndim != 1
        or not times.size
        or not np.all(np.isfinite(times))
        or not times[0] > 0.0
        or np.any(np.diff(times) <= 0.0)
    ):
        raise ValueError(
            f"Component {node!r}: replace_at must be the times at which "
            "the unit is replaced, in the diagram's time from 0: positive, "
            f"finite and increasing, got {given!r}."
        )
    gaps = np.diff(np.concatenate(([0.0], times)))
    view = {key: value for key, value in spec.items() if key != "replace_at"}
    view["policy"] = policy
    view["interval"] = float(gaps.min())
    return view, {"times": tuple(float(t) for t in times)}


def _validate_level(node, spec: dict, policy: str, life) -> Optional[float]:
    """A ``"preventive"`` spec's ``"level"`` (#271), checked: a
    number below the failure threshold of the degradation process the
    component's life is, under the ``"condition"`` policy and in
    place of its ``"threshold"``; None if not given."""
    level = spec.get("level")
    if level is None:
        return None
    if policy != "condition":
        raise ValueError(
            f"Component {node!r}: level applies only to the "
            "'condition' policy, whose inspections measure it."
        )
    if not is_degradation(life):
        raise ValueError(
            f"Component {node!r}: a level is the measured degradation "
            "level at which an inspection replaces the unit, so its "
            "life must be a surpyval Wiener or gamma degradation "
            "process; replace on its age with a threshold instead."
        )
    if spec.get("threshold") is not None:
        raise ValueError(
            f"Component {node!r}: give the condition policy a level "
            "(of the measured degradation) or a threshold (a "
            "probability of failing by the next inspection), not both."
        )
    level = number_or_nan(level)
    if not level < float(life.threshold):
        raise ValueError(
            f"Component {node!r}: the level must be a number below the "
            "degradation process's failure threshold, "
            f"{float(life.threshold):g}, got {spec['level']!r}."
        )
    return level


def _validate_upgrade(node, spec: dict) -> _Upgrade:
    """A component spec's ``"upgrade"``, validated: the time (in the
    diagram's time from 0) from which its units have another life, that
    life, the capital cost charged then, and whether the unit in service
    then stays in service (``replace_in_service`` False). An upgraded
    component takes block or age replacement on its own interval, or
    tests, and no other task."""
    from repyability.utils.checks import no_distribution

    upgrade = spec["upgrade"]
    if not isinstance(upgrade, dict):
        raise ValueError(
            f"Component {node!r}: upgrade must be a dict of "
            f"{', '.join(UPGRADE_KEYS)}, got {upgrade!r}."
        )
    unknown = set(upgrade) - set(UPGRADE_KEYS)
    if unknown:
        raise ValueError(
            f"Component {node!r}: unknown upgrade key(s) "
            f"{sorted(map(str, unknown))}; it takes "
            f"{', '.join(UPGRADE_KEYS)}."
        )
    task = spec.get("preventive")
    if task is not None and not (
        isinstance(task, dict)
        and (task.get("policy") or "age") in ("block", "age")
        and not any(
            task.get(key) is not None
            for key in (
                "shutdown",
                "replace_at",
                "restoration",
                "restore_to",
                "replace_every",
                "basis",
            )
        )
    ):
        raise ValueError(
            f"Component {node!r} has an upgrade and a preventive task "
            "other than block replacement on its own interval ('policy': "
            "'block') or age replacement ('policy': 'age'), which are not "
            "taken together yet: give it one of those, or one or the "
            "other."
        )
    for key, what in (
        ("standby", "standby units"),
        ("repair", "an imperfect repair"),
        ("replace_after", "an imperfect repair"),
        ("group", "a maintenance group"),
        ("duty", "a duty"),
        ("covariates", "a covariate schedule"),
    ):
        if spec.get(key) is not None:
            raise ValueError(
                f"Component {node!r} has an upgrade and {what} ({key!r}), "
                "which are not taken together yet: give it one or the "
                "other."
            )
    for key in ("at", "reliability"):
        if key not in upgrade:
            raise ValueError(
                f"Component {node!r}: an upgrade needs {key!r}: the time "
                "from which its units have the new life (at), and that "
                "life (reliability)."
            )
    at = number_or_nan(upgrade["at"])
    if not (at > 0.0 and math.isfinite(at)):
        raise ValueError(
            f"Component {node!r}: the upgrade's time (at) must be a "
            "positive, finite number, in the diagram's time from 0, got "
            f"{upgrade['at']!r}."
        )
    life = upgrade["reliability"]
    no_distribution(life, f"Component {node!r}: the upgrade's reliability")
    if not (hasattr(life, "sf") and hasattr(life, "ff")):
        raise ValueError(
            f"Component {node!r}: the upgrade's reliability must be a "
            "lifetime model (such as a fitted surpyval distribution), got "
            f"{life!r}."
        )
    cost = 0.0
    if upgrade.get("cost") is not None:
        cost = _validate_cost(node, "the upgrade's cost", upgrade["cost"])
    replace = upgrade.get("replace_in_service", True)
    if not isinstance(replace, (bool, np.bool_)):
        raise ValueError(
            f"Component {node!r}: the upgrade's replace_in_service must be "
            "True (the unit in service at the upgrade is replaced then, "
            "the default) or False (it stays until its next failure or "
            f"due replacement), got {replace!r}."
        )
    return _Upgrade(at, life, cost, not bool(replace))


def _group_key(spec: dict) -> Optional[str]:
    """The key that makes a component spec a group of units
    (``"standby"``, ``"load_sharing"`` or ``"identical"``), or None;
    raise if it has more than one."""
    given = [key for key in GROUP_KEYS_OF_UNITS if spec.get(key) is not None]
    if len(given) > 1:
        raise ValueError(
            f"A component is one group of units at most: give one of "
            f"{', '.join(map(repr, given))}."
        )
    return given[0] if given else None


def _whole_count(node, key: str, name: str, value) -> int:
    """A group's count (its ``units`` or ``k``), checked: a whole number,
    1 or more."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or int(value) != value
        or value < 1
    ):
        raise ValueError(
            f"Component {node!r}: {key} {name} must be a whole "
            f"number, 1 or more; got {value!r}."
        )
    return int(value)


def _validate_units_group(node, spec: dict) -> Optional[Tuple[_Standby, Any]]:
    """A component spec's ``"load_sharing"`` or ``"identical"``,
    validated: the group of units it makes the component (see
    ``_StandbyGroup``), and the life each unit draws (a load-sharing
    unit's baseline, its life at no acceleration); None for a spec with
    neither."""
    try:
        key = _group_key(spec)
    except ValueError as error:
        raise ValueError(f"Component {node!r}: {error}") from None
    if key not in ("load_sharing", "identical"):
        return None
    given = spec[key]
    keys = LOAD_SHARING_KEYS if key == "load_sharing" else IDENTICAL_KEYS
    if not isinstance(given, dict):
        raise ValueError(
            f"Component {node!r}: {key} must be a dict of "
            f"{', '.join(keys)}, got {given!r}."
        )
    unknown = set(given) - set(keys)
    if unknown:
        raise ValueError(
            f"Component {node!r}: unknown {key} key(s) "
            f"{sorted(map(str, unknown))}; it takes {', '.join(keys)}."
        )
    what = GROUP_KINDS[key]
    for refused, words in _NOT_FOR_UNITS:
        if spec.get(refused) is not None:
            raise ValueError(
                f"Component {node!r} is {what}, which takes no {words} "
                f"({refused!r}) yet."
            )
    if _repaired_at_once(node, spec):
        raise ValueError(
            f"Component {node!r} is {what}, whose units need a repair "
            "time: repaired instantly, its units would never be down."
        )
    if key == "identical" and not {"units", "k"} <= set(given):
        raise ValueError(
            f"Component {node!r}: a block of identical units needs its "
            "'units' and its 'k', how many of them must work: 'k' equal "
            "to 'units' for units in series, 1 for units in parallel."
        )
    units = _whole_count(node, key, "units", given.get("units", 2))
    k = _whole_count(node, key, "k", given.get("k", 1))
    if k > units:
        raise ValueError(
            f"Component {node!r}: {key} k ({k}) cannot be more than its "
            f"units ({units})."
        )
    if key == "identical":
        return (
            _Standby(units, k, 0.0, 1.0, (1.0,) * units, key),
            spec["reliability"],
        )
    return _load_sharing(node, spec, given, units, k)


def _load_sharing(
    node, spec: dict, given: dict, units: int, k: int
) -> Tuple[_Standby, Any]:
    """A ``"load_sharing"`` group: the rate at which each unit ages while
    ``s`` of them share the ``load`` (its life's ``phi(load / s)``), and
    the life at no acceleration that each unit draws (see
    ``LoadSharingModel``)."""
    from repyability.rbd.load_sharing_node import _AFT_KIND, _baseline

    life = spec["reliability"]
    if getattr(life, "kind", None) != _AFT_KIND:
        raise ValueError(
            f"Component {node!r} is a load-sharing group, whose "
            "reliability must be a fitted accelerated-failure-time model "
            "with the load as its one covariate (such as surpyval's "
            f"WeibullAFT.fit(x, Z=load)); got {type(life).__name__}."
        )
    if "load" not in given:
        raise ValueError(
            f"Component {node!r}: a load-sharing group needs its 'load', "
            "the total its operating units share."
        )
    load = given["load"]
    if not is_number(load) or not 0.0 < float(load) < math.inf:
        raise ValueError(
            f"Component {node!r}: load_sharing load must be a positive, "
            f"finite number; got {load!r}."
        )
    rates = []
    for s in range(1, units + 1):
        rate = float(np.ravel(life.phi(np.atleast_2d(float(load) / s)))[0])
        if not 0.0 < rate < math.inf:
            raise ValueError(
                f"Component {node!r}: its life ages at {rate!r} times its "
                f"baseline's rate under a load of {float(load) / s:g} "
                f"(shared by {s}); a load-sharing group needs a positive, "
                "finite rate."
            )
        rates.append(rate)
    arrangement = _Standby(units, k, 0.0, 1.0, tuple(rates), "load_sharing")
    return arrangement, _baseline(life)


def _validate_standby(node, spec: dict) -> _Standby:
    """A component spec's ``"standby"``, validated: the group of
    units it makes the component (see ``_StandbyGroup``)."""
    standby = spec["standby"]
    if not isinstance(standby, dict):
        raise ValueError(
            f"Component {node!r}: standby must be a dict of "
            f"{', '.join(STANDBY_KEYS)}, got {standby!r}."
        )
    unknown = set(standby) - set(STANDBY_KEYS)
    if unknown:
        raise ValueError(
            f"Component {node!r}: unknown standby key(s) "
            f"{sorted(map(str, unknown))}; it takes "
            f"{', '.join(STANDBY_KEYS)}."
        )
    for key in ("preventive", "inspection"):
        if spec.get(key) is not None:
            raise ValueError(
                f"Component {node!r} is a standby group, which takes no "
                f"{key!r} schedule."
            )
    if _repaired_at_once(node, spec):
        raise ValueError(
            f"Component {node!r} is a standby group, whose units need a "
            "repair time: repaired instantly, a spare would never be "
            "needed."
        )
    counts = {"units": standby.get("units", 2), "k": standby.get("k", 1)}
    for key, value in counts.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float, np.integer, np.floating))
            or int(value) != value
            or value < 1
        ):
            raise ValueError(
                f"Component {node!r}: standby {key} must be a whole "
                f"number, 1 or more; got {value!r}."
            )
    units, k = int(counts["units"]), int(counts["k"])
    if k >= units:
        raise ValueError(
            f"Component {node!r}: a standby group needs a spare, so k "
            f"must be less than units; got k={k} and units={units}."
        )
    fractions = {
        "dormancy_factor": standby.get("dormancy_factor", 0.0),
        "switching_probability": standby.get("switching_probability", 1.0),
    }
    for key, value in fractions.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not 0.0 <= value <= 1.0
        ):
            raise ValueError(
                f"Component {node!r}: standby {key} must be a number in "
                f"[0, 1]; got {value!r}."
            )
    return _Standby(
        units,
        k,
        float(fractions["dormancy_factor"]),
        float(fractions["switching_probability"]),
    )


def _validate_markov(node, component) -> None:
    """Raise if a ``MarkovComponent`` cannot be a repairable component:
    it has no way back from its failed states."""
    if not component.repairable:
        raise ValueError(
            f"Component {node!r} is a Markov component with no way back "
            "from its failed states: it has a lifetime, not repairs of "
            "its own. Give it as the life of a spec, {'reliability': "
            "<it>, 'repairability': <its repair times, or 'instant'>}, "
            "or give the transitions that restore it."
        )


#: The keys a Markov component's spec may carry: itself and its prices.
MARKOV_SPEC_KEYS = ("reliability",) + COST_KEYS + ("acquisition_cost",)


def _refuse_life_capacities(node, spec: dict, capacity) -> None:
    """Raise if a spec's life is a Markov component with a capacity in
    each state and the node has no capacity of its own: its states are
    not followed through its repairs."""
    from repyability.rbd.markov_node import MarkovComponent

    life = spec.get("reliability")
    if (
        isinstance(life, MarkovComponent)
        and life.capacity is not None
        and node not in (capacity or {})
    ):
        raise ValueError(
            f"Component {node!r}: its life is a Markov component with a "
            "capacity in each state, which is not followed through the "
            "repairs of a spec's 'repairability'. Give the node a "
            "capacity (capacity={node: level}), or write the repair into "
            "the chain (a transition back from its failed states) and "
            "give it as the component."
        )


def _markov_spec(component) -> bool:
    """Whether a component is a spec dict of a repairable Markov
    component (``{"reliability": MarkovComponent(...), ...}``): the
    component with its prices, and no repairs but its own transitions."""
    from repyability.rbd.markov_node import MarkovComponent

    if not isinstance(component, dict):
        return False
    life = component.get("reliability")
    return isinstance(life, MarkovComponent) and life.repairable


def _validate_markov_spec(node, spec: dict) -> None:
    """Raise if a Markov component's spec has more than it takes: it is
    restored by its own transitions, so it has no repair times,
    maintenance, tests, spares or group."""
    unknown = sorted(map(str, set(spec) - set(MARKOV_SPEC_KEYS)))
    if unknown:
        raise ValueError(
            f"Component {node!r} is a Markov component that is restored "
            f"by its own transitions, so its spec takes no {unknown}: "
            f"only {', '.join(MARKOV_SPEC_KEYS)}. Write a repair, a task "
            "or a test as states and transitions of its chain; or, for "
            "a component repaired at the times of a model, leave out "
            "the transitions back from its failed states and give "
            "'repairability'."
        )


def _validate_inspection(
    node, spec, shutdowns: Optional[dict] = None
) -> Tuple[_Inspection, Any]:
    """A component's ``"inspection"`` spec, validated: its schedule, and
    its cost (None if it prices nothing). Tests done at one of the
    diagram's ``shutdowns`` take the shut's calendar and duration (see
    ``_shutdowns.bound_inspection``)."""
    if not isinstance(spec, dict):
        raise ValueError(
            f"Component {node!r}: inspection must be a dict with "
            f"{', '.join(INSPECTION_KEYS)}, got {spec!r}."
        )
    unknown = set(spec) - set(INSPECTION_KEYS)
    if unknown:
        raise ValueError(
            f"Component {node!r} has unknown inspection key(s) "
            f"{sorted(map(str, unknown))}. An inspection spec takes "
            f"{', '.join(INSPECTION_KEYS)}."
        )
    bound: dict = {}
    if spec.get("shutdown") is not None:
        from repyability.rbd import _shutdowns

        spec, bound = _shutdowns.bound_inspection(node, spec, shutdowns or {})
    try:
        interval = number_or_nan(spec["interval"])
    except KeyError:
        raise ValueError(
            f"Component {node!r}: an inspection spec needs an interval."
        ) from None
    if not (interval > 0.0 and np.isfinite(interval)):
        why = "A hidden failure is found only by an inspection."
        if interval == np.inf:
            why = (
                "Never tested, a component is failed for good in the long "
                "run: ask for the values with it among the broken_nodes. "
                "Over a window, give an interval longer than the window."
            )
        raise ValueError(
            f"Component {node!r}: the inspection interval must be a "
            f"positive, finite number, got {spec['interval']!r}. ({why})"
        )
    duration = _duration(
        node, "inspection duration", "time-to-test", spec.get("duration")
    )
    cost = spec.get("cost")
    if cost is not None:
        cost = _validate_component_cost(node, "inspection_cost", cost)
        if isinstance(cost, float) and cost == 0.0:
            cost = None
    offset = number_or_nan(spec.get("offset", 0.0))
    if not 0.0 <= offset < interval:
        raise ValueError(
            f"Component {node!r}: the inspection offset, the time of its "
            "first test, must be at least 0 and less than its interval, "
            f"{interval:g}, got {spec['offset']!r}."
        )
    if offset <= _TINY_OFFSET * interval:
        # An offset of 0 puts the first test at the interval; one this
        # close to 0 (a share of the interval worked out as nearly 0,
        # say) is taken as 0, not as a test at the start (#237).
        offset = 0.0
    coverage = number_or_nan(spec.get("coverage", 1.0))
    if not 0.0 <= coverage <= 1.0:
        raise ValueError(
            f"Component {node!r}: the inspection coverage, the chance "
            "that a test finds a failure, must be from 0 to 1, got "
            f"{spec['coverage']!r}."
        )
    full_test = spec.get("full_test")
    if full_test is not None:
        given = full_test
        full_test = number_or_nan(full_test)
        count = full_test / interval
        if not (
            np.isfinite(count)
            and round(count) >= 1
            and abs(count - round(count)) <= 1e-9 * count
        ):
            raise ValueError(
                f"Component {node!r}: the full_test interval must be a "
                f"whole multiple of its inspection interval, {interval:g} "
                f"(every so many tests is a full one), got {given!r}."
            )
        full_test = round(count) * interval
    elif coverage < 1.0:
        raise ValueError(
            f"Component {node!r}: with a coverage below 1, the failures "
            "its tests miss are found only by a full test: give its "
            "full_test interval, a whole multiple of its inspection "
            "interval (the mission time, say, after which it is "
            "renewed)."
        )
    schedule = _Inspection(
        interval, duration, offset, coverage, full_test, **bound
    )
    return schedule, cost


def _duration(node, what: str, model: str, duration):
    """A time given as ``what`` (a preventive or inspection task's
    duration, or the delay before a repair): ``None`` for ``'instant'``
    (the default) or 0, a fixed time for a number (a point mass,
    surpyval's ``ExactEventTime``), else a model of the time."""
    if duration is None or (
        isinstance(duration, str) and duration == "instant"
    ):
        return None
    if isinstance(duration, (int, float, np.number)) and not isinstance(
        duration, (bool, np.bool_)
    ):
        value = float(duration)
        if not (math.isfinite(value) and value >= 0.0):
            raise ValueError(
                f"Component {node!r}: the {what} must be a time 0 or more "
                f"(a fixed time in the models' unit), a {model} model, or "
                f"'instant'; got {duration!r}."
            )
        return fixed_time(value) if value else None
    if not hasattr(duration, "random"):
        raise ValueError(
            f"Component {node!r}: the {what} must be a {model} model (such "
            "as a fitted surpyval distribution), a fixed time (a number), "
            f"or 'instant', got {duration!r}."
        )
    return duration


def _repair_delay(node, spec: dict):
    """A component's ``"repair_delay"``, as ``_duration`` gives it."""
    return _duration(node, "repair_delay", "delay", spec.get("repair_delay"))


def _repaired_at_once(node, spec: dict) -> bool:
    """Whether a component is back as soon as it fails: repaired
    ``"instant"``ly, and with no delay before."""
    instant = isinstance(spec["repairability"], str)
    return instant and _repair_delay(node, spec) is None


def _validate_valuation(node, spec: dict) -> Dict[str, Any]:
    """A component's own money (``VALUATION_KEYS``), checked: a salvage a
    finite number or a function of age, an escalation a finite growth
    rate, a retirement a time more than 0."""
    out: Dict[str, Any] = {}
    salvage = spec.get("salvage")
    if salvage is not None:
        if not callable(salvage):
            number = number_or_nan(salvage)
            if not math.isfinite(number):
                raise ValueError(
                    f"The salvage of component {node!r} must be a finite "
                    "number (what the unit is worth at the end; negative "
                    "for a cost of disposal) or a function of its age; got "
                    f"{salvage!r}."
                )
            salvage = number
        out["salvage"] = salvage
    escalation = spec.get("escalation")
    if escalation is not None:
        number = number_or_nan(escalation)
        if not math.isfinite(number):
            raise ValueError(
                f"The escalation of component {node!r} must be a finite "
                "growth rate per unit time of the models (continuous; 3% "
                "a year with models in hours is math.log(1.03) / 8760); "
                f"got {escalation!r}."
            )
        out["escalation"] = number
    retire_at = spec.get("retire_at")
    if retire_at is not None:
        number = number_or_nan(retire_at)
        if not (math.isfinite(number) and number > 0.0):
            raise ValueError(
                f"The retire_at of component {node!r} must be a time more "
                f"than 0 (when the unit is retired); got {retire_at!r}."
            )
        out["retire_at"] = number
    return out


def _validate_cost(node, key: str, value) -> float:
    """Coerce a cost to a finite, non-negative float."""
    if hasattr(value, "qf"):
        raise ValueError(
            f"{node!r}: {key} must be a number, not a distribution. Only "
            "the costs charged per action (repair_cost, replace_cost and "
            "the preventive and inspection costs) may be distributions."
        )
    if not is_number(value):
        # Text that reads as a number, and a bool, are refused (#233).
        raise ValueError(f"{node!r}: {key} must be a number, got {value!r}.")
    cost = float(value)
    if not np.isfinite(cost) or cost < 0.0:
        raise ValueError(
            f"{node!r}: {key} must be finite and non-negative, got "
            f"{value!r}."
        )
    return cost


def _validate_crew_cost(value, crews: Optional[int]) -> float:
    """``crew_cost_rate``, validated: a finite, non-negative number, and
    above 0 only with a number of ``crews`` to pay."""
    rate = _validate_cost("<system>", "crew_cost_rate", value)
    if rate and crews is None:
        raise ValueError(
            f"crew_cost_rate ({rate:g}) prices each repair crew per unit "
            "time, but repair_crews is None: as many crews as are needed, "
            "which cannot be priced. Give repair_crews, the number of "
            "crews paid, or leave crew_cost_rate out."
        )
    return rate


#: The keys of a ``crew_delay`` and of ``crew_hours``, and what a delay is
#: taken by (see ``RepairableRBD``).
CREW_DELAY_KEYS = ("time", "per")
CREW_HOURS_KEYS = ("period", "on", "run_over")
DELAY_PER = ("job", "call")


class _CrewDelay(NamedTuple):
    """The delay before a crew starts work on a repair: its time (a
    number for a fixed one, or a model), and whether it comes with every
    job (``"job"``) or only with a call to an idle crew (``"call"``)."""

    time: Any
    per: str


def _crew_time(value, name: str):
    """A crew's delay, given as ``name``: a fixed time, as a float, or a
    model of the time, as given."""
    if isinstance(value, (str, bool, np.bool_)) or not (
        is_number(value) or hasattr(value, "random")
    ):
        raise ValueError(
            f"{name} must be a time 0 or more (a fixed time in the models' "
            "unit) or a model of the time (such as a fitted surpyval "
            f"distribution); got {value!r}."
        )
    if not is_number(value):
        no_distribution(value, name)
        return value
    if not (math.isfinite(value) and value >= 0.0):
        raise ValueError(
            f"{name} must be a time 0 or more and finite; got {value!r}."
        )
    return float(value)


def _time_model(time):
    """A crew's delay as a model of the time: a fixed one's a point
    mass (surpyval's ``ExactEventTime``)."""
    if not isinstance(time, float):
        return time
    from surpyval import ExactEventTime

    return ExactEventTime.from_params([time])


def _validate_crew_delay(value, crews: Optional[int]) -> Optional[_CrewDelay]:
    """``crew_delay``, validated: None (or 0) for none, a time (a number
    or a model), or a dict with the ``"time"`` and what it is ``"per"``,
    given with a number of ``crews``."""
    if value is None:
        return None
    per = DELAY_PER[0]
    if isinstance(value, dict):
        unknown = [key for key in value if key not in CREW_DELAY_KEYS]
        if unknown or "time" not in value:
            raise ValueError(
                "crew_delay takes a time, or a dict with 'time' (a number "
                "or a model of it) and optionally 'per' ('job' or 'call'); "
                f"got the keys {sorted(map(str, value))}."
            )
        per = value.get("per", per)
        one_of("crew_delay's 'per'", per, DELAY_PER)
        value = value["time"]
    time = _crew_time(value, "crew_delay")
    if isinstance(time, float) and time == 0.0:
        return None
    if crews is None:
        raise ValueError(
            "crew_delay is the time before one of the repair_crews crews "
            "starts work, but repair_crews is None: as many crews as are "
            "needed. Give repair_crews, or leave crew_delay out and count "
            "the delay in each component's repairability."
        )
    return _CrewDelay(time, per)


class _CrewHours(NamedTuple):
    """The crews' working hours: the shifts ``on``, each a start and an
    end in ``[0, period]``, repeating every ``period`` from the diagram's
    0, and whether work under way at a shift's end runs over it."""

    period: float
    on: Tuple[Tuple[float, float], ...]
    run_over: bool


def _validate_crew_hours(value, crews: Optional[int]) -> Optional[_CrewHours]:
    """``crew_hours``, validated: None, or a dict with the ``"period"``,
    the shifts ``"on"`` and optionally ``"run_over"``, given with a
    number of ``crews``."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(
            "crew_hours must be a dict with the keys "
            f"{', '.join(map(repr, CREW_HOURS_KEYS))}, or None; got "
            f"{value!r}."
        )
    unknown = [key for key in value if key not in CREW_HOURS_KEYS]
    if unknown or "period" not in value or "on" not in value:
        raise ValueError(
            "crew_hours takes 'period' (when the pattern repeats: 24 for a "
            "day in hours), 'on' (the shifts in it, each a start and an "
            "end) and optionally 'run_over'; got the keys "
            f"{sorted(map(str, value))}."
        )
    period = positive(value["period"], "crew_hours' 'period'")
    try:
        on = tuple(
            (number_or_nan(start), number_or_nan(end))
            for start, end in value["on"]
        )
    except (TypeError, ValueError):
        on = ()
    ends = [0.0, *(edge for shift in on for edge in shift), period]
    if (
        not on
        or not all(start < end for start, end in on)
        or not all(a <= b for a, b in zip(ends, ends[1:]))
    ):
        raise ValueError(
            "crew_hours' 'on' must list the shifts in order, each a start "
            f"and a later end between 0 and the period ({period:g}), none "
            "starting before the one before it ends (a night shift is two: "
            "(0, 6) and (22, 24) in a day of 24 hours); got "
            f"{value['on']!r}."
        )
    run_over = value.get("run_over", False)
    if not isinstance(run_over, (bool, np.bool_)):
        raise ValueError(
            "crew_hours' 'run_over' must be True (work under way at the "
            "end of a shift goes on until it is done) or False (it stops, "
            f"and goes on in the next shift); got {run_over!r}."
        )
    if crews is None:
        raise ValueError(
            "crew_hours are the working hours of the repair_crews crews, "
            "but repair_crews is None: as many crews as are needed, at any "
            "hour. Give repair_crews (as many as there are components, if "
            "none waits for another), or leave crew_hours out."
        )
    return _CrewHours(period, on, bool(run_over))


#: The keys of a ``call_out`` (see ``RepairableRBD``).
CALL_OUT_KEYS = ("when_waiting", "fee", "rate", "delay")


class _CallOut(NamedTuple):
    """A call-out crew: how many waiting jobs call it, its fee each time
    it comes, its cost per unit time while engaged, and how long it takes
    to come (None: as the crews do, see ``_CrewDelay``)."""

    when_waiting: int
    fee: float
    rate: float
    delay: Any = None


def _validate_call_out(value, crews: Optional[int]) -> Optional[_CallOut]:
    """``call_out``, validated: None, or a dict with ``"when_waiting"``
    (a whole number of jobs, 1 or more) and optionally a ``"fee"`` and a
    ``"rate"`` (finite, non-negative numbers) and a ``"delay"`` (a time,
    or a model of it), given with a number of ``crews`` for jobs to wait
    for."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(
            "call_out must be a dict with the keys "
            f"{', '.join(map(repr, CALL_OUT_KEYS))}, or None; got {value!r}."
        )
    unknown = [key for key in value if key not in CALL_OUT_KEYS]
    if unknown or "when_waiting" not in value:
        raise ValueError(
            "call_out takes 'when_waiting' (how many waiting jobs call the "
            "crew) and optionally 'fee', 'rate' and 'delay'; got the keys "
            f"{sorted(map(str, value))}."
        )
    when = whole_number(value["when_waiting"], "call_out's 'when_waiting'")
    fee = _validate_cost("<system>", "call_out's 'fee'", value.get("fee", 0.0))
    rate = _validate_cost(
        "<system>", "call_out's 'rate'", value.get("rate", 0.0)
    )
    delay = value.get("delay")
    if delay is not None:
        delay = _crew_time(delay, "call_out's 'delay'")
    if crews is None:
        raise ValueError(
            "call_out brings a crew more when jobs wait for the "
            "repair_crews crews, but repair_crews is None: as many crews "
            "as are needed, so that no job waits. Give repair_crews, or "
            "leave call_out out."
        )
    return _CallOut(when, fee, rate, delay)


def _validate_component_cost(node, key: str, value):
    """Validate a per-component cost: a number (coerced to float) or, for
    the per-action costs, a distribution of the cost -- anything with
    ``qf`` and ``mean``, such as a fitted surpyval model.

    A distribution must have a finite mean and put no more than 1e-12
    probability on a negative cost.
    """
    if key not in _PER_ACTION_COST_KEYS or not hasattr(value, "qf"):
        return _validate_cost(node, key, value)
    mean = _mean_cost(value)
    if not np.isfinite(mean):
        raise ValueError(
            f"{node!r}: the {key} distribution must have a finite mean, "
            f"got {mean:g}."
        )
    lowest = float(np.ravel(value.qf(np.array([1e-12])))[0])
    if not lowest >= 0.0:
        raise ValueError(
            f"{node!r}: the {key} distribution puts appreciable "
            f"probability on a negative cost (its 1e-12 quantile is "
            f"{lowest:g}). Use one on [0, inf), such as a LogNormal, "
            "Gamma or Weibull."
        )
    return value
