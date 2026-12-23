"""A ``RepairableRBD``'s availability by its named kinds
(``RepairableRBD.availability_kinds``, UC-130 of
``repyability/maintenance/README.md``): inherent, achieved and
operational, in the long run.

The kinds differ in the downtime they count: the repairs alone; the
repairs and the planned work; or all of it, with everything a job waits
for before work on it starts. Each is the long-run availability of a
diagram, worked out by the methods that already do: the diagram as it is
(operational), or built again with what the kind leaves out taking no time
(``_diagrams``), so that a component fails, and its tasks come due, as they
do. A system's follows from its structure over its components' of the same
kind.
"""

import dataclasses
from functools import partial
from typing import Any, Dict, Hashable

import numpy as np

from repyability.rbd import (
    _ccf_groups,
    _crews,
    _long_run,
    _shutdowns,
)
from repyability.rbd.results import (
    AvailabilityKinds,
    ItemAvailability,
    UpAndDownTimes,
)
from repyability.rbd.routes import (
    NUMERICAL,
    REFUSED,
    AnalysisRoute,
    refusal,
    refused,
)

#: What each kind is, and where from.
DEFINITIONS = {
    "inherent": (
        "The share of the time it is up if its repairs are its only "
        "downtime, each started at once: MTBF / (MTBF + MTTR). Planned work "
        "is done, in no time. (MIL-HDBK-338B, 1998, section 5.7.1 "
        "(intrinsic) and eq. 10.18; DoD 3235.1-H, 1982, eq. 4.2.)"
    ),
    "achieved": (
        "The share of the time it is up if its repairs and its planned "
        "work are its only downtime, each started at once: MTBM / (MTBM + "
        "M), with MTBM the mean up time between outages of either kind and "
        "M the mean time working on one. (MIL-HDBK-338B, 1998, eq. 10.21; "
        "DoD 3235.1-H, 1982, eq. 4.5.)"
    ),
    "operational": (
        "The share of the time it is up, all its downtime counted: its "
        "repairs and planned work, and what they wait for before work "
        "starts, MTBM / (MTBM + MDT). (MIL-HDBK-338B, 1998, eq. 10.22, with "
        "no ready time; DoD 3235.1-H, 1982, eq. 4.4.)"
    ),
}


def _rebuilt(rbd, changed):
    """``rbd`` built again from its arguments as ``changed`` gives them, its
    nested RBDs in turn: itself, where nothing changes."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    given = rbd._init_args
    args = changed(given)
    args["components"] = {
        node: (
            _rebuilt(spec, changed)
            if isinstance(spec, RepairableRBD)
            else spec
        )
        for node, spec in args["components"].items()
    }
    return rbd if args == given else RepairableRBD(**args)


def _less(given, *keys):
    """A spec without these ``keys``; anything else as it is."""
    if not isinstance(given, dict):
        return given
    return {key: value for key, value in given.items() if key not in keys}


def _nothing_waits(args: dict) -> dict:
    """A diagram's arguments with nothing to wait for before work starts:
    no component's ``"repair_delay"``, a crew for every job, at once and at
    any hour, and a hidden failure found as it happens (no tests)."""
    components = {
        node: _less(spec, "repair_delay", "inspection")
        for node, spec in args["components"].items()
    }
    return {**args, **_crews.UNLIMITED, "components": components}


def _planned_in_no_time(args: dict) -> dict:
    """A diagram's arguments with its planned work done in no time."""
    components = {
        node: (
            {**spec, "preventive": _less(spec["preventive"], "duration")}
            if isinstance(spec, dict) and "preventive" in spec
            else spec
        )
        for node, spec in args["components"].items()
    }
    shutdowns = args["shutdowns"] and {
        name: {**shut, "duration": 0.0}
        for name, shut in _shutdowns.as_specs(args["shutdowns"]).items()
    }
    return {**args, "components": components, "shutdowns": shutdowns}


def _require_tests_in_no_time(rbd) -> None:
    """Refuse a component whose tests take time of their own, which no
    diagram has without the wait for them to find a failure."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    for node, component in rbd.components.items():
        if isinstance(component, RepairableRBD):
            _require_tests_in_no_time(component)
            continue
        tests = rbd._inspection.get(node)
        if (
            tests is not None
            and tests.duration is not None
            and tests.shutdown is None
        ):
            raise NotImplementedError(
                f"Component {node!r} has tests that take time, and its "
                "achieved availability, with those tests but each failure "
                "found as it happens, is not worked out: give the tests no "
                "time ('duration': 'instant'), or take the operational "
                "availability alone, mean_availability()."
            )


def _diagrams(rbd) -> Dict[str, Any]:
    """The diagram whose long run each kind is."""
    achieved = _rebuilt(rbd, _nothing_waits)
    inherent = _rebuilt(achieved, _planned_in_no_time)
    return {"inherent": inherent, "achieved": achieved, "operational": rbd}


#: What the two kinds that are not this diagram's own long run are, where
#: one is refused.
_REFUSED = {
    "achieved": (
        "The achieved availability is this diagram's with nothing to wait "
        "for (no tests, repair delays or limited crews, their own delay "
        "and hours included), which is not worked out. "
    ),
    "inherent": (
        "The inherent availability is this diagram's with nothing to wait "
        "for and its planned work in no time, which is not worked out. "
    ),
}


def route(rbd) -> AnalysisRoute:
    """How ``availability_kinds`` is worked out, or why it is refused: as
    the long run of each kind's diagram is, this one's first."""
    meshed = rbd._too_meshed()
    if meshed is not None:
        return refused(meshed)
    own = _long_run._long_run_route(rbd)
    if own.route == REFUSED:
        return own
    why = refusal(
        partial(_ccf_groups._require_ccf_frequencies, rbd)
    ) or refusal(partial(_require_tests_in_no_time, rbd))
    if why:
        return refused(why)
    diagrams = _diagrams(rbd)
    routes = {own.route}
    for kind, what in _REFUSED.items():
        how = _long_run._long_run_route(diagrams[kind])
        if how.route == REFUSED:
            return refused(what + how.reason, how.nodes)
        routes.add(how.route)
    return dataclasses.replace(
        own,
        route=NUMERICAL if NUMERICAL in routes else own.route,
        reason="The long-run availability and outages per unit time of this "
        "diagram, and of it with nothing to wait for and with its planned "
        "work in no time. " + own.reason,
    )


def _node_unavailability(rbd) -> Dict[Hashable, float]:
    """Each component's long-run unavailability, worked out as itself."""
    if rbd._crews_couple():
        _, down, weights = _long_run._long_run_unavailabilities(
            rbd, None, None
        )
    else:
        times, weights = _long_run._long_run_grid(rbd)
        down = _long_run._unavailabilities_at(rbd, times)
    return {node: float(weights @ down[node]) for node in rbd.components}


def _outages(rbd, node, availability: float) -> float:
    """A component's outages per unit time in the long run
    (``availability`` its own): its failures, and the planned work that
    takes it off line."""
    if _shutdowns.holding(rbd, node):
        return sum(_long_run._outage_frequencies(_alone(rbd, node)))
    if rbd._crews_couple() and node in _crews._crew_chain_rates(rbd):
        return _crews._crew_failure_rate(rbd, node) * availability
    failures, _, planned = _long_run._node_frequencies(rbd, node)
    return failures + planned


def _alone(rbd, node):
    """A component as the only one of a diagram, with the shutdowns that
    hold it off line."""
    args = rbd._init_args
    shuts = {
        name: {**shut, "scope": None, "opportunistic": None}
        for name, shut in _shutdowns.as_specs(args["shutdowns"]).items()
        if node in _shutdowns.scope(rbd, rbd._shutdowns[name])
    }
    return type(rbd)(
        [(rbd.input_node, node), (node, rbd.output_node)],
        {node: args["components"][node]},
        input_node=rbd.input_node,
        output_node=rbd.output_node,
        shutdowns=shuts,
    )


def _times(
    availability: float, unavailability: float, outages: float
) -> UpAndDownTimes:
    """A component's availability and the mean up and down times it is made
    of, from its ``outages`` per unit time, as the system's
    ``mean_up_time`` and ``mean_down_time`` are."""
    if outages > 0.0:
        up, down = availability / outages, unavailability / outages
    else:
        up = np.inf if availability > 0.0 else 0.0
        down = np.inf if unavailability > 0.0 else 0.0
    return UpAndDownTimes(
        float(availability), float(unavailability), float(up), float(down)
    )


def _of(rbd) -> Dict[Any, UpAndDownTimes]:
    """The long-run availability and times of the system (under None) and
    of each component."""
    unavailability = _node_unavailability(rbd)
    out: Dict[Any, UpAndDownTimes] = {
        node: _times(up, unavailability[node], _outages(rbd, node, up))
        for node, up in rbd.node_availability().items()
    }
    out[None] = UpAndDownTimes(
        rbd.mean_availability(),
        rbd.mean_unavailability(),
        rbd.mean_up_time(),
        rbd.mean_down_time(),
    )
    return out


def availability_kinds(rbd) -> AvailabilityKinds:
    """See ``RepairableRBD.availability_kinds``."""
    asked = route(rbd)
    if asked.route == REFUSED:
        raise NotImplementedError(asked.reason)
    diagrams = _diagrams(rbd)
    # Kinds that leave nothing more out share one diagram, worked out once.
    worked: Dict[int, Dict[Any, UpAndDownTimes]] = {}
    for diagram in diagrams.values():
        if id(diagram) not in worked:
            worked[id(diagram)] = _of(diagram)
    items = {
        item: ItemAvailability(
            **{
                kind: worked[id(diagram)][item]
                for kind, diagram in diagrams.items()
            }
        )
        for item in (None, *rbd.components)
    }
    return AvailabilityKinds(
        system=items.pop(None), nodes=items, definitions=dict(DEFINITIONS)
    )
