"""Parameter sensitivity of a repairable diagram (#192): how its
availability (in the long run, at times or over a window) and its cost
rate move with each lever.

The levers are each component's life and repair models' parameters, its
scheduled replacement and its tests (their intervals, durations, coverage,
...), its standby group's, its imperfect repair's, a life at a usage
rate's rate (``"rate"``: starts per hour, say), a common-cause group's
model (its members' together, under the tuple of their names, and its
beta, ...), and the repair crews. A continuous lever's derivative is the
slope that differences of the system's own value settle on as their step
shrinks (``_slopes.settled_slope``), the diagram rebuilt from its
constructor's arguments with the changed spec (see ``Lever``). A discrete
lever (one more standby unit, one more repair crew) reports the change one
more makes.

Over time with independent components, a component's lever moves its own
curve alone, and the system's availability is linear in each component's
(the structure function is multilinear): its derivative at a time is the
component's Birnbaum importance then times the slope of its own point
unavailability, worked out on a diagram of the component alone
(``_Apart``); over a window, the same summed on the window's quadrature
points (see ``_importance_time.window_points``). That is exact and a
fraction of the cost of rebuilding the system, except for a lever that
moves the curve's breaks (a replacement or test interval, offset or
threshold), which over a window is differenced on the system, whose
quadrature follows them.

In the long run the same holds for a component whose own unavailability is
the same at every time and whatever the others do (``_constant``): the
slope is its own, weighted by its long-run Birnbaum importance, which keeps
the digits that a difference of the system's whole value loses to
cancellation. Components that wait for the repair crews move the
unavailability through the rates that drive the crews' chain, and one more
solution of it gives the slope in every rate at once (``_Waiting``). Where
components are coupled in another way (common-cause or maintenance groups), or
the component varies over a calendar, the system is rebuilt and differenced.

The elements of a network, a fault or event tree and a non-repairable
diagram are taken apart in the same way: an element's importance times the
slope of its own probability (``_element_slopes``), and a common-cause
group's members through theirs (``_group_slopes``).

The levers are public (#244): ``levers()`` lists them as ``Lever``
results, each with its value, its range and whether it is discrete or
moves a shared calendar, and ``with_levers`` builds the diagram with them
at other values, as the sensitivities rebuild it. A non-repairable
diagram's levers, its nodes' models' parameters and its common-cause
groups', are listed and set here too.
"""

import math
import warnings
from collections.abc import Mapping
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    Hashable,
    List,
    NamedTuple,
    Optional,
    Tuple,
)

import numpy as np

from repyability.rbd import _curves, _long_run
from repyability.utils.checks import is_number, is_whole, number_or_nan
from repyability.utils.wrappers import outside_level

from . import _crews, _importance_time, _tied_chain
from ._model_utils import (
    MODEL_ERRORS,
    CovariateSpec,
    UsageSpec,
    is_fixed_probability,
    is_nudging,
    is_repaired,
    lever_spec,
    nudged,
    nudging,
    parametric_spec,
)
from ._slopes import (
    ON_ITS_GRID,
    ROUNDING,
    first_step,
    settled_slope,
    size_of,
    slopes_at,
    warn_undefined,
)
from .dependencies import Cascade, as_dependencies
from .markov_node import MarkovComponent

#: What the sensitivities can be of.
QUANTITIES = ("availability", "cost_rate")
#: The maintenance options a lever moves, by spec key.
_PREVENTIVE = ("interval", "threshold", "opportunity", "older_than")
_INSPECTION = ("interval", "coverage", "offset")
#: The levers of a plan's times are ``preventive.replace_at.0``, ..., and
#: that of an upgrade's time this.
_PLAN_TIME = "preventive.replace_at."
_UPGRADE_TIME = "upgrade.at"
#: The levers that move the times a curve breaks at: how often and when
#: things are done, and how long a repair, a test or a replacement of a fixed
#: length (``repairability.T``, ...) or its fixed delay takes.
_MOVES_BREAKS = {
    "preventive.interval",
    "preventive.threshold",
    "preventive.opportunity",
    "preventive.older_than",
    "inspection.interval",
    "inspection.offset",
    "repair_delay",
    "crew_delay",
    "call_out.delay",
    _UPGRADE_TIME,
}


def _moves_breaks(name: str) -> bool:
    """Whether the lever ``name`` moves the times that a curve breaks at,
    which a window's quadrature has to follow: over a window it is
    differenced on the system."""
    return (
        name in _MOVES_BREAKS
        or name.startswith((_PLAN_TIME, "shutdown."))
        or name.endswith(".T")
    )


def _least_slope(name: str) -> float:
    """The least slope in the lever ``name`` told from none (see
    ``_slopes``): the grid of its component's curve goes with its breaks."""
    return ON_ITS_GRID if _moves_breaks(name) else ROUNDING


#: The range of a probability, a fraction or a share.
_UNIT = (0.0, 1.0)


class _Lever(NamedTuple):
    """One lever: whose (a node, a common-cause group's members, or None
    for the system), its name, its value, whether it is discrete (one
    more), the constructor's arguments with it at a value (``build``),
    the node whose curve alone it moves (None if it moves more), the
    range of its values (see ``Lever``), and what a proportional change
    moves it by, per unit of the change (see ``_proportional_scale``)."""

    key: Hashable
    name: str
    value: float
    discrete: bool
    build: Callable[[float], dict]
    node: Optional[Hashable]
    bounds: Tuple[float, float]
    scale: Optional[float]


def _model_bounds(given) -> List[Tuple[float, float]]:
    """The range of each of a surpyval model's parameters, as its
    distribution bounds them (``from_params`` refuses a value outside),
    ``-inf`` and ``inf`` where it does not."""
    return [
        (
            -math.inf if low is None else float(low),
            math.inf if high is None else float(high),
        )
        for low, high in given
    ]


def _model_levers(prefix: str, model, rebuild) -> List[tuple]:
    """``(name, value, set, bounds, scale)`` for each parameter of a
    parametric ``model``, named ``prefix.<parameter>`` (or the parameter's
    own name, without a prefix), ``set(v)`` giving ``rebuild`` of the model
    with it at ``v``: a parametric model's parameters, or a regression
    node's covariates (#272); ``scale`` as ``_proportional_scale``."""
    spec = lever_spec(model)
    if spec is None:
        return []
    ranges = _model_bounds(spec.bounds)
    out = []
    for j, name in enumerate(spec.names):

        def moved(v, j=j):
            trial = list(spec.params)
            trial[j] = v
            return rebuild(nudged(spec.build(trial), model))

        named = f"{prefix}.{name}" if prefix else name
        scale = _proportional_scale(spec, name, spec.params[j])
        out.append((named, spec.params[j], moved, ranges[j], scale))
    return out


#: Parameters on a log scale, by distribution: the log of a time (a
#: LogNormal's ``mu``, Galton its other name) or of a rate (a Cox-Lewis
#: process's ``alpha``). Changing the unit of time adds to them, so they
#: have no zero to be a fraction of.
_LOG_SCALE = {"LogNormal": {"mu"}, "Galton": {"mu"}, "Cox-Lewis": {"alpha"}}


def _proportional_scale(spec, name: str, value: float) -> Optional[float]:
    """What a proportional change of a model's parameter moves it by, per
    unit of the change, so that it does not depend on the units of time
    or of a covariate: its value (a scale, a rate, a shape, a time); 1 for
    a parameter on a log scale (``_LOG_SCALE``), whose change moves the
    time it is the log of by that fraction; None for a regression node's
    covariate, whose zero is its unit's (0 degrees C is not 0 K), so that a
    proportional change of it means nothing."""

    if isinstance(spec, CovariateSpec):
        return None
    if isinstance(spec, UsageSpec):
        # A usage rate has a true zero (no starts), unlike a covariate.
        return float(value)
    if name in _LOG_SCALE.get(getattr(spec.cls, "name", ""), ()):
        return 1.0
    return float(value)


def _option_bounds(key: str, option: str, options: dict) -> tuple:
    """The range of a maintenance option (as the constructor checks it):
    an interval past its offset or opportunity, an offset or opportunity
    within the interval (any age under a calendar policy, which has
    none), a coverage or threshold a probability."""
    if option == "interval":
        floor = number_or_nan(
            options.get("offset" if key == "inspection" else "opportunity")
        )
        return (0.0 if math.isnan(floor) else floor, math.inf)
    if option in ("offset", "opportunity"):
        return (0.0, float(options.get("interval", math.inf)))
    if option == "older_than":
        return (0.0, math.inf)
    return _UNIT


def _spec_levers(spec: dict) -> List[tuple]:
    """``(name, value, set, discrete, bounds)`` for each lever of a
    component's spec dict, ``set(v)`` giving the spec with it at ``v``."""
    out: List[tuple] = []
    for key in ("reliability", "repairability", "repair_delay"):
        model = spec.get(key)
        if model is None or isinstance(model, str):
            continue
        if key == "repair_delay" and is_number(model):
            # A fixed delay, given as its length.

            def moved_delay(v):
                return {**spec, "repair_delay": v}

            delay = float(model)
            out.append(
                (key, delay, moved_delay, False, (0.0, math.inf), delay)
            )
            continue
        if key == "reliability" and spec.get("covariates") is not None:
            # A regression run on a covariate schedule: its parameters
            # are no distribution's, and only simulations take it.
            continue
        for name, value, moved, bounds, scale in _model_levers(
            key, model, lambda m, key=key: {**spec, key: m}
        ):
            out.append((name, value, moved, False, bounds, scale))
    for key, numeric in (
        ("preventive", _PREVENTIVE),
        ("inspection", _INSPECTION),
    ):
        options = spec.get(key)
        if not isinstance(options, dict):
            continue
        for option in numeric:
            value = options.get(option)
            if isinstance(value, bool) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                continue

            def moved(v, key=key, option=option, options=options):
                changed = {**options, option: v}
                full = options.get("full_test")
                if option == "interval" and full is not None:
                    # A full test every so many tests, as before.
                    changed["full_test"] = full * (v / options["interval"])
                return {**spec, key: changed}

            out.append(
                (
                    f"{key}.{option}",
                    float(value),
                    moved,
                    False,
                    _option_bounds(key, option, options),
                    float(value),
                )
            )
        plan = options.get("replace_at") if key == "preventive" else None
        if plan is not None:
            # Each time of a plan, between the times either side of it.
            times = [float(t) for t in np.atleast_1d(plan)]
            edges = [0.0] + times + [math.inf]
            for k, time in enumerate(times):

                def moved_time(v, k=k, times=times, key=key, options=options):
                    changed = times[:k] + [float(v)] + times[k + 1 :]  # noqa
                    return {**spec, key: {**options, "replace_at": changed}}

                out.append(
                    (
                        f"{_PLAN_TIME}{k}",
                        time,
                        moved_time,
                        False,
                        (edges[k], edges[k + 2]),
                        time,
                    )
                )
        restoration = options.get("restoration")
        if isinstance(restoration, dict) and "q" in restoration:
            # The restoration factor of a task that restores partly.

            def moved_restoration(v, key=key, options=options):
                restored = {**options["restoration"], "q": v}
                return {**spec, key: {**options, "restoration": restored}}

            q = float(restoration["q"])
            out.append(
                (
                    f"{key}.restoration.q",
                    q,
                    moved_restoration,
                    False,
                    # Above 1, a task that ages the unit (harmful).
                    (0.0, math.inf),
                    q,
                )
            )
        duration = options.get("duration")
        if duration is not None and not isinstance(duration, str):
            for name, value, moved, bounds, scale in _model_levers(
                f"{key}.duration",
                duration,
                lambda m, key=key, options=options: {
                    **spec,
                    key: {**options, "duration": m},
                },
            ):
                out.append((name, value, moved, False, bounds, scale))
    upgrade = spec.get("upgrade")
    if isinstance(upgrade, dict) and is_number(upgrade.get("at")):
        # When the component is upgraded.

        def moved_upgrade(v, upgrade=upgrade):
            return {**spec, "upgrade": {**upgrade, "at": v}}

        at = float(upgrade["at"])
        out.append(
            (_UPGRADE_TIME, at, moved_upgrade, False, (0.0, math.inf), at)
        )
    standby = spec.get("standby")
    if isinstance(standby, dict):
        for option in ("dormancy_factor", "switching_probability"):
            if option in standby:

                def moved(v, option=option):
                    return {**spec, "standby": {**standby, option: v}}

                out.append(
                    (
                        f"standby.{option}",
                        float(standby[option]),
                        moved,
                        False,
                        _UNIT,
                        float(standby[option]),
                    )
                )

        def more(v):
            return {**spec, "standby": {**standby, "units": int(v)}}

        # A group needs a spare: more units than must work.
        spare = (float(standby.get("k", 1)) + 1.0, math.inf)
        out.append(
            (
                "standby.units",
                float(standby.get("units", 2)),
                more,
                True,
                spare,
                float(standby.get("units", 2)),
            )
        )
    rate: Any = spec.get("demand_rate")
    if is_number(rate):
        # The demands per unit of time on a probability of failing per
        # demand (the probability is the reliability's lever).

        def moved_rate(v):
            return {**spec, "demand_rate": v}

        d = float(rate)
        out.append(("demand_rate", d, moved_rate, False, (0.0, math.inf), d))
    demand = spec.get("demand")
    if isinstance(demand, dict):
        # A demand mode beside the life: the probability that a demand
        # fails the unit, and the demands' rate.
        for option, bounds in (
            ("probability", _UNIT),
            ("rate", (0.0, math.inf)),
        ):
            if is_number(demand.get(option)):

                def moved_demand(v, option=option):
                    return {**spec, "demand": {**demand, option: v}}

                value = float(demand[option])
                out.append(
                    (
                        f"demand.{option}",
                        value,
                        moved_demand,
                        False,
                        bounds,
                        value,
                    )
                )
    repair = spec.get("repair")
    if isinstance(repair, dict) and "q" in repair:

        def moved_q(v):
            return {**spec, "repair": {**repair, "q": v}}

        q = float(repair["q"])
        out.append(("repair.q", q, moved_q, False, _UNIT, q))
    return out


def _as_spec(component) -> Optional[dict]:
    """A component as a spec dict, or None if it has no levers here (a
    nested RBD, a junction)."""
    if isinstance(component, dict):
        return component
    reliability = getattr(component, "reliability", None)
    repair = getattr(component, "time_to_replace", None)
    if isinstance(component, MarkovComponent):
        # Its rates are its levers, and it has no repair but its own.
        return {"reliability": component}
    if reliability is None or repair is None:
        return None
    return {"reliability": reliability, "repairability": repair}


def _levers(rbd) -> List[_Lever]:
    """Every lever of a repairable ``rbd`` (see ``_Lever``), in the order
    of its components, then its common-cause groups, its shutdowns, its
    cascades and its repair crews."""
    from .ccf import CCFGroup
    from .ccf import parameter_bounds as ccf_parameter_bounds
    from .ccf import parameters as ccf_parameters
    from .ccf import with_parameters as with_ccf_parameters

    args = rbd._init_args
    components = dict(args["components"])
    groups = list(args.get("ccf_groups") or [])
    members = {m for group in groups for m in group.members}
    out: List[_Lever] = []
    for node, component in components.items():
        if node in members:
            continue
        spec = _as_spec(component)
        if spec is None:
            continue
        for name, value, moved, discrete, bounds, scale in _spec_levers(spec):

            def build(v, node=node, moved=moved):
                return {**args, "components": {**components, node: moved(v)}}

            out.append(
                _Lever(node, name, value, discrete, build, node, bounds, scale)
            )
    for g, group in enumerate(groups):
        names = tuple(group.members)
        # Each member's own levers, by name: a lever the members hold at
        # one value is the group's, moved in each member's own spec (so
        # that what else differs between them, an offset, is kept); a
        # member's test offset, its own place on the calendar, and a
        # lever whose values differ between them, are each member's own,
        # listed after the group's (the sensitivities report by key).
        own: Dict[Hashable, Dict[str, tuple]] = {}
        members_own: List[_Lever] = []
        for member in names:
            spec = _as_spec(components[member])
            own[member] = (
                {}
                if spec is None
                else {lever[0]: lever for lever in _spec_levers(spec)}
            )
        order = dict.fromkeys(name for m in names for name in own[m])
        for name in order:
            each = {m: own[m][name] for m in names if name in own[m]}
            values = {lever[1] for lever in each.values()}
            if (
                name == "inspection.offset"
                or len(each) < len(names)
                or len(values) > 1
            ):
                for member, (
                    _,
                    value,
                    moved,
                    discrete,
                    bounds,
                    scale,
                ) in each.items():

                    def build_member(v, member=member, moved=moved):
                        return {
                            **args,
                            "components": {**components, member: moved(v)},
                        }

                    members_own.append(
                        _Lever(
                            member,
                            name,
                            value,
                            discrete,
                            build_member,
                            None,
                            bounds,
                            scale,
                        )
                    )
                continue

            def build_group(v, each=each):
                changed = dict(components)
                for member, (_, _, moved, _, _, _) in each.items():
                    changed[member] = moved(v)
                return {**args, "components": changed}

            _, value, _, discrete, _, scale = each[names[0]]
            bounds = (
                max(lever[4][0] for lever in each.values()),
                min(lever[4][1] for lever in each.values()),
            )
            out.append(
                _Lever(
                    names,
                    name,
                    value,
                    discrete,
                    build_group,
                    None,
                    bounds,
                    scale,
                )
            )
        for letter, value in ccf_parameters(group.model).items():

            def build_ccf(v, g=g, letter=letter, group=group):
                model = with_ccf_parameters(group.model, {letter: v})
                changed = list(groups)
                changed[g] = CCFGroup(group.members, model)
                return {**args, "ccf_groups": changed}

            out.append(
                _Lever(
                    names,
                    f"ccf_{letter}",
                    value,
                    False,
                    build_ccf,
                    None,
                    ccf_parameter_bounds(group.model, letter),
                    value,
                )
            )
        # By member, as the sensitivities report them (a Shocks group's
        # members may differ in more than one).
        out += sorted(members_own, key=lambda lever: names.index(lever.key))
    out += _shutdown_levers(args)
    out += _cascade_levers(args)
    crews = args.get("repair_crews")
    if crews is not None:

        def more_crews(v):
            return {**args, "repair_crews": int(v)}

        out.append(
            _Lever(
                None,
                "repair_crews",
                float(crews),
                True,
                more_crews,
                None,
                (1.0, math.inf),
                float(crews),
            )
        )
        if rbd._crew_delay is not None:

            def crew_delay(time):
                return {
                    **args,
                    "crew_delay": {"time": time, "per": rbd._crew_delay.per},
                }

            out += _delay_levers(
                "crew_delay", rbd._crew_delay.time, crew_delay
            )
        if rbd._call_out is not None and rbd._call_out.delay is not None:

            def call_out_delay(time):
                return {
                    **args,
                    "call_out": {**args["call_out"], "delay": time},
                }

            out += _delay_levers(
                "call_out.delay", rbd._call_out.delay, call_out_delay
            )
    return out


def _delay_levers(name: str, time, rebuild) -> List[_Lever]:
    """The levers of a crew's delay ``name``: a fixed ``time`` itself, or
    its model's parameters. ``rebuild(time)`` gives the constructor's
    arguments with another."""
    found = (
        [(name, time, rebuild, (0.0, math.inf), time)]
        if isinstance(time, float)
        else _model_levers(name, time, rebuild)
    )
    return [
        _Lever(None, own, value, False, build, None, bounds, scale)
        for own, value, build, bounds, scale in found
    ]


def _cascade_levers(args: dict) -> List[_Lever]:
    """The factor of each of a diagram's cascades (the system's, key None),
    by its place among the ``dependencies``."""
    given = as_dependencies(args.get("dependencies"))
    out: List[_Lever] = []
    for i, cascade in enumerate(given):
        if not isinstance(cascade, Cascade):
            continue

        def build(v, i=i, cascade=cascade):
            changed = list(given)
            changed[i] = cascade._with_factor(v)
            return {**args, "dependencies": changed}

        name, value = f"dependencies.{i}.factor", cascade.factor
        bounds = (0.0, math.inf)
        out.append(
            _Lever(None, name, value, False, build, None, bounds, value)
        )
    return out


def _nonrepairable_levers(rbd) -> List[_Lever]:
    """Every lever of a non-repairable ``rbd``, as its
    ``parameter_sensitivity`` reports them: each node's model's parameters,
    by their own names, and a common-cause group's (its members' one
    model's, then its own, ``ccf_beta``, ...) under the tuple of its
    members, at its first member's place, in the order of the nodes."""
    # (A shock's rate is the lever of the cause written for it.)
    args = rbd._init_args if rbd.shock_groups else rbd._as_given()
    return _model_levers_of(
        args, "reliabilities", rbd.reliabilities, rbd.ccf_groups
    )


def _fault_tree_levers(tree) -> List[_Lever]:
    """Every lever of a fault ``tree``, as its ``parameter_sensitivity``
    reports them (as ``_nonrepairable_levers`` lists a diagram's): each
    event's model's parameters, an event given as a probability having
    the one, ``p``, and a common-cause group's under the tuple of its
    members; a moved model goes back into the tree as the event was given
    (``_as_event``: a probability stays one)."""
    return _model_levers_of(
        tree._init_args,
        "events",
        {event: tree._event_model(event) for event in tree.events},
        tree.ccf_groups,
        tree._as_event,
    )


def _mission_levers(mission) -> List[_Lever]:
    """Every lever of a phased ``mission``, as its ``parameter_sensitivity``
    reports them: each component's model's parameters, by their own names
    (the model replaced in every phase's diagram that uses it, or in the
    one diagram of a mission drawn so), a common-cause group's under the
    tuple of its members where its first member comes (its members' one
    model's, then its own, ``ccf_beta``, ..., as a diagram's), a repaired
    block's repair model's after its life's, as ``repairability.<name>``,
    then each phase's duration, under
    ``None`` as ``phase.<name>.duration``. ``build`` gives the arguments
    ``PhasedMission._from_args`` takes."""
    import dataclasses

    from .ccf import CCFGroup, Shocks
    from .ccf import parameter_bounds as ccf_parameter_bounds
    from .ccf import parameters as ccf_parameters
    from .ccf import with_parameters as with_ccf_parameters

    args = mission._init_args

    def build_duration(value, j) -> dict:
        phases = list(args["phases"])
        if "rbd" in args:
            phases[j] = dataclasses.replace(phases[j], duration=value)
        else:
            name, _, rbd = phases[j]
            phases[j] = (name, value, rbd)
        return {**args, "phases": phases}

    out: List[_Lever] = []
    groups = mission.ccf_groups
    grouped = {
        member: g for g, group in enumerate(groups) for member in group.members
    }
    listed: set = set()

    def group_levers(g: int) -> None:
        """A group's levers, under the tuple of its members: its
        members' one model's (each member's own, for shocks at a rate of
        their own, whose members' models may differ), then its own."""
        group = groups[g]
        names = tuple(group.members)
        shared = not isinstance(group.model, Shocks)
        for member in names[:1] if shared else names:
            for name, value, moved, bounds, scale in _model_levers(
                "", mission._given[member], lambda m: m
            ):

                def build(v, moved=moved, member=member) -> dict:
                    life = {"reliability": moved(v)}
                    return mission._args_with(
                        dict.fromkeys(names if shared else [member], life)
                    )

                key = names if shared else member
                out.append(
                    _Lever(key, name, value, False, build, None, bounds, scale)
                )
        for letter, value in ccf_parameters(group.model).items():

            def build_ccf(v, g=g, letter=letter, group=group) -> dict:
                model = with_ccf_parameters(group.model, {letter: v})
                changed = list(groups)
                changed[g] = CCFGroup(group.members, model)
                return mission._args_with({}, changed)

            out.append(
                _Lever(
                    names,
                    f"ccf_{letter}",
                    value,
                    False,
                    build_ccf,
                    None,
                    ccf_parameter_bounds(group.model, letter),
                    value,
                )
            )

    for node, model in mission._given.items():
        if node in grouped:
            if grouped[node] not in listed:
                listed.add(grouped[node])
                group_levers(grouped[node])
            continue
        for name, value, moved, bounds, scale in _model_levers(
            "", model, lambda m: m
        ):

            def build(v, moved=moved, node=node) -> dict:
                return mission._args_with({node: {"reliability": moved(v)}})

            out.append(
                _Lever(node, name, value, False, build, node, bounds, scale)
            )
        if node in mission.repairability:
            for name, value, moved, bounds, scale in _model_levers(
                "repairability", mission.repairability[node], lambda m: m
            ):

                def build_repair(v, moved=moved, node=node) -> dict:
                    return mission._args_with(
                        {node: {"repairability": moved(v)}}
                    )

                out.append(
                    _Lever(
                        node,
                        name,
                        value,
                        False,
                        build_repair,
                        None,
                        bounds,
                        scale,
                    )
                )
    for j, phase in enumerate(mission.phases):

        def build_phase(v, j=j) -> dict:
            return build_duration(v, j)

        out.append(
            _Lever(
                None,
                f"phase.{phase.name}.duration",
                phase.duration,
                False,
                build_phase,
                None,
                (0.0, math.inf),
                phase.duration,
            )
        )
    return out


def _own_levers(model) -> List[tuple]:
    """``(name, value, set, bounds, scale)`` for each lever of the
    ``model`` of a network's element or an event tree's event: its
    parameters, by their own names, or, for a repaired one (a spec), its
    life's, repair's and tests', as a diagram's component's
    (``reliability.<name>``, ...)."""
    if isinstance(model, dict):
        return [
            (name, value, moved, bounds, scale)
            for name, value, moved, _, bounds, scale in _spec_levers(model)
        ]
    return _model_levers("", model, lambda m: m)


def _alone(name, spec, repair_crews=None, crew_delay=None):
    """The repairable diagram of the one component ``name`` alone, its
    ``spec`` as a diagram's constructor takes it, with the repair crews and
    their delay that a standby group's units may have."""
    from .repairable_rbd import RepairableRBD

    start, end = ("in", name), ("out", name)
    return RepairableRBD(
        [(start, name), (name, end)],
        {name: spec},
        input_node=start,
        output_node=end,
        repair_crews=repair_crews,
        crew_delay=crew_delay,
    )


def _outcomes(name, model, times) -> Tuple[np.ndarray, np.ndarray]:
    """The probabilities, at ``times``, that the element ``name`` works
    with ``model`` for its model, and that it has failed (for a repaired
    one, whose model is its spec, that it is down), each to its own
    precision."""
    if is_repaired(model):
        down = np.asarray(_alone(name, model).point_unavailability(times))
        return 1.0 - down, down
    from .non_repairable_rbd import _model_ff

    return (
        np.asarray(model.sf(times), dtype=float),
        np.asarray(_model_ff(model, times), dtype=float),
    )


def _own_slopes(model, alone, first) -> Dict[str, np.ndarray]:
    """The slope of an element's probability of having failed in each lever
    of its ``model`` (``_own_levers``), by the lever's name:
    ``alone(model)`` gives the probabilities that it works and that it has
    failed (``_outcomes``), at every time asked for, and
    ``alone(model, which)`` at some of them. A slope is ``slopes_at``'s of
    the smaller of the two, which keeps its digits, but where it has a
    closed form."""
    works, fails = alone(model)
    if is_fixed_probability(model):
        return {name: np.ones_like(fails) for name, *_ in _own_levers(model)}
    spec = None if isinstance(model, dict) else parametric_spec(model)
    if spec is not None and spec.has_shares:
        # F = f0 (1 - F0) + p F0, of the life's own F0: the shares are most
        # of F while F0 is small, and a difference of the whole would lose
        # the digits of its slope.
        life, p, f0 = spec.without_shares()
        works, fails = alone(life)
        slopes = {
            name: (p - f0) * slope
            for name, slope in _own_slopes(life, alone, first).items()
        }
        own = {"lfp_p": fails, "f0": works}
        return {**slopes, **{n: own[n] for n in spec.names if n in own}}
    rare = fails <= works
    slopes = {}
    for name, value, moved, bounds, scale in _own_levers(model):

        def at(v, which, moved=moved):
            try:
                working, failed = alone(moved(v), which)
            except MODEL_ERRORS:
                return None
            return np.where(rare[which], failed, working)

        slope = slopes_at(
            at,
            value,
            size_of(value, scale, bounds),
            np.where(rare, fails, works),
            first,
            _least_slope(name),
        )
        slopes[name] = np.where(rare, slope, -slope)
    return slopes


def _element_slopes(worth, model, alone, first) -> Dict[str, np.ndarray]:
    """The slope of a system's reliability in each lever of one element's
    ``model``: the element's importance, ``worth``, times how its own
    probability of working moves (see ``_own_slopes``). An element that
    does not matter moves nothing, whatever its own does."""
    worth = np.asarray(worth, dtype=float)
    return {
        name: np.where(worth == 0.0, 0.0, -worth * slope) + 0.0
        for name, slope in _own_slopes(model, alone, first).items()
    }


def _group_slopes(system, group, model, alone, first) -> Dict[str, np.ndarray]:
    """The slope of a system's reliability in each lever of a common-cause
    ``group``: its members' one ``model``'s, each moved for every member at
    once, and its own model's, named ``ccf_beta``, ``ccf_gamma``, ....

    ``system(members=None, model=None)`` gives the probabilities that the
    system works and that it fails, with the members' probabilities of
    working and of having failed at ``members``, or the group's model
    replaced by ``model``; the smaller of the two is differenced. The
    members' levers move it through their one probability of having failed,
    whose own slopes are ``_own_slopes``'s (``alone(model)`` as there)."""
    from .ccf import parameters as ccf_parameters
    from .ccf import with_parameters as with_ccf_parameters

    works, fails = system()
    rare = fails <= works

    def slope(at, value, size) -> np.ndarray:
        """That of the reliability, of ``at(v)``, the system's two."""

        def smaller(v):
            found = at(v)
            return None if found is None else np.where(rare, *found[::-1])

        found = settled_slope(
            smaller, value, size, np.where(rare, fails, works), first
        )
        return np.where(rare, -found, found)

    out: Dict[str, np.ndarray] = {}
    own = _own_slopes(model, alone, first)
    if own:
        working, failed = alone(model)
        low = failed <= working
        chance = np.where(low, failed, working)

        def members(v):
            inside = np.clip(v, 0.0, 1.0)
            other = 1.0 - inside
            given = np.where(low, other, inside), np.where(low, inside, other)
            valid = inside == v
            return [np.where(valid, x, np.nan) for x in system(members=given)]

        # A chance of 0 has no size of its own.
        moved = slope(members, chance, np.where(chance > 0.0, chance, 1.0))
        by = np.where(low, moved, -moved)
        out = {
            name: np.where(by == 0.0, 0.0, by * each) + 0.0
            for name, each in own.items()
        }
    for letter, value in ccf_parameters(group.model).items():

        def lettered(v, letter=letter):
            try:
                changed = with_ccf_parameters(group.model, {letter: v})
            except ValueError:
                return None
            return system(model=changed)

        out[f"ccf_{letter}"] = (
            slope(lettered, value, size_of(value, value, _UNIT)) + 0.0
        )
    return out


def _network_levers(net) -> List[_Lever]:
    """Every lever of a ``net``work, as its ``parameter_sensitivity``
    reports them: each link's and failing node's own (``_own_levers``), in
    the order of ``net.models`` (the links, then the nodes). A moved model
    goes back into the link or node it belongs to."""
    args = net._init_args
    out: List[_Lever] = []
    for name, model in net.models.items():
        is_link = name in net.links
        for parameter, value, moved, bounds, scale in _own_levers(model):

            def build(v, name=name, moved=moved, is_link=is_link):
                changed = moved(v)
                if is_link:
                    u, w, _ = args["links"][name]
                    return {
                        **args,
                        "links": {**args["links"], name: (u, w, changed)},
                    }
                return {**args, "nodes": {**args["nodes"], name: changed}}

            out.append(
                _Lever(
                    name, parameter, value, False, build, name, bounds, scale
                )
            )
    return out


def _markov_levers(model) -> List[_Lever]:
    """A Markov model's (``MarkovModel``): each transition's rate, by its
    ``(from, to)``."""
    args = model._init_args

    def moved(move):
        return lambda rate: {**args, "rates": {**model.rates, move: rate}}

    return [
        _Lever(
            move, "rate", rate, False, moved(move), None, (0.0, math.inf), rate
        )
        for move, rate in model.rates.items()
    ]


def _event_tree_levers(tree) -> List[_Lever]:
    """Every lever of an event ``tree``, as its ``parameter_sensitivity``
    reports them: the initiating event's frequency, under ``None``, where
    it is a number, then each event's own (``_own_levers``), in the order
    of ``tree.events``. A moved model goes into every heading that has the
    event."""
    out: List[_Lever] = []
    if tree._has_own_frequency:
        out.append(
            _Lever(
                None,
                "frequency",
                tree.frequency,
                False,
                lambda v: tree._moved(None, v),
                None,
                (0.0, math.inf),
                tree.frequency,
            )
        )
    for event in tree.events:
        for name, value, moved, bounds, scale in _own_levers(
            tree._event_model(event)
        ):

            def build(v, event=event, moved=moved):
                return tree._moved(event, moved(v))

            out.append(
                _Lever(event, name, value, False, build, event, bounds, scale)
            )
    return out


def _model_levers_of(
    args: dict, field: str, models: Mapping, groups, entry=lambda key, m: m
) -> List[_Lever]:
    """The levers of a structure built from ``args``, its constructor's
    arguments, whose ``args[field]`` holds its nodes' ``models`` (the
    diagram's ``reliabilities``, or a tree's events as models): each
    node's model's parameters, by their own names, and a common-cause
    group's (its members' one model's, then its own, ``ccf_beta``, ...)
    under the tuple of its members, at its first member's place, in the
    order of the nodes. ``entry(key, model)`` is a moved model as the
    constructor takes it."""
    from .ccf import CCFGroup
    from .ccf import parameters as ccf_parameters
    from .ccf import with_parameters as with_ccf_parameters

    given = dict(args[field])
    groups = list(groups)
    group_of = {m: g for g, group in enumerate(groups) for m in group.members}
    out: List[_Lever] = []
    for node, model in models.items():
        g = group_of.get(node)
        if g is not None and node != groups[g].members[0]:
            continue
        members = (node,) if g is None else tuple(groups[g].members)
        key = node if g is None else members
        for name, value, moved, bounds, scale in _model_levers(
            "", model, lambda m: m
        ):

            def build(v, moved=moved, members=members):
                changed = moved(v)
                return {
                    **args,
                    field: {
                        **given,
                        **{m: entry(m, changed) for m in members},
                    },
                }

            out.append(
                _Lever(
                    key,
                    name,
                    value,
                    False,
                    build,
                    node if g is None else None,
                    bounds,
                    scale,
                )
            )
        if g is None:
            continue
        group = groups[g]
        for letter, value in ccf_parameters(group.model).items():

            def build_ccf(v, g=g, letter=letter, group=group):
                model = with_ccf_parameters(group.model, {letter: v})
                changed = list(groups)
                changed[g] = CCFGroup(group.members, model)
                return {**args, "ccf_groups": changed}

            out.append(
                _Lever(
                    key,
                    f"ccf_{letter}",
                    float(value),
                    False,
                    build_ccf,
                    None,
                    _UNIT,
                    float(value),
                )
            )
    return out


def _shutdown_levers(args: dict) -> List[_Lever]:
    """The levers of a diagram's shutdowns (the system's, key None): each
    one's period, offset, duration and cost, as given, with the ranges
    the constructor checks (an offset and a duration within the period, a
    duration within the gaps between given times)."""
    out: List[_Lever] = []
    for name, spec in (args.get("shutdowns") or {}).items():
        period = spec.get("period")
        times = spec.get("times")
        gap = math.inf
        if times is not None:
            starts = np.atleast_1d(np.asarray(times, dtype=float))
            if starts.size > 1:
                gap = float(np.diff(starts).min())
        bounds = {
            "period": (
                max(
                    float(spec.get("offset", 0.0)),
                    float(spec.get("duration", 0.0)),
                ),
                math.inf,
            ),
            "offset": (0.0, math.inf if period is None else float(period)),
            "duration": (0.0, gap if period is None else float(period)),
            "cost": (0.0, math.inf),
        }
        for option, (low, high) in bounds.items():
            value = spec.get(option)
            if not is_number(value):
                continue

            def build(v, name=name, option=option):
                changed = dict(args["shutdowns"])
                changed[name] = {**changed[name], option: v}
                return {**args, "shutdowns": changed}

            out.append(
                _Lever(
                    None,
                    f"shutdown.{name}.{option}",
                    float(value),
                    False,
                    build,
                    None,
                    (low, high),
                    float(value),
                )
            )
    return out


def _levers_of(rbd) -> List[_Lever]:
    """``rbd``'s levers, repairable or not, or a fault tree's, an event
    tree's, a network's, a phased mission's or a Markov model's."""
    from repyability.event_tree import EventTree
    from repyability.fault_tree import FaultTree
    from repyability.markov_model import MarkovModel
    from repyability.network import Network

    from .non_repairable_rbd import NonRepairableRBD
    from .phased_mission import PhasedMission

    if isinstance(rbd, FaultTree):
        return _fault_tree_levers(rbd)
    if isinstance(rbd, EventTree):
        return _event_tree_levers(rbd)
    if isinstance(rbd, PhasedMission):
        return _mission_levers(rbd)
    if isinstance(rbd, Network):
        return _network_levers(rbd)
    if isinstance(rbd, MarkovModel):
        return _markov_levers(rbd)
    if isinstance(rbd, NonRepairableRBD):
        return _nonrepairable_levers(rbd)
    return _levers(rbd)


def public_levers(rbd) -> list:
    """``rbd``'s levers as the ``Lever`` results its ``levers()`` gives."""
    from .results import Lever

    return [
        Lever(
            key=lever.key,
            name=lever.name,
            value=lever.value,
            discrete=lever.discrete,
            bounds=lever.bounds,
            calendar=_calendar_lever(rbd, lever),
        )
        for lever in _levers_of(rbd)
    ]


class _Asked(NamedTuple):
    """What is asked: the times ``x``, a row of them, or the ``window`` (or
    neither: the long run), from ``state``, with the nodes held."""

    x: Optional[np.ndarray]
    window: Optional[float]
    state: Any
    working: set
    broken: set


def _value(rbd, quantity: str, asked: _Asked) -> np.ndarray:
    """``rbd``'s value of ``quantity``: its unavailability (whose
    derivative is the availability's, negated; worked out in its own right,
    so a small one keeps its precision), or its cost per unit time."""
    working, broken = asked.working, asked.broken
    if quantity == "availability":
        if asked.x is not None:
            value = rbd.point_unavailability(
                asked.x, working, broken, state=asked.state
            )
        elif asked.window is not None:
            value = rbd.mission_unavailability(
                asked.window, working, broken, state=asked.state
            )
        else:
            value = rbd.mean_unavailability(working, broken)
    elif asked.window is not None:
        cost = rbd.expected_cost(
            asked.window, working, broken, state=asked.state
        )
        value = np.asarray(cost.mean, dtype=float) / asked.window
    else:
        value = rbd.expected_cost_rate(working, broken)
    return np.atleast_1d(np.asarray(value, dtype=float))


def _change(
    at: Callable,
    lever: _Lever,
    base,
    first: float,
    whole: float = 1.0,
    settled: Callable = settled_slope,
):
    """The slope in ``lever`` of ``at(v)``, a value with the lever at ``v``
    (None where that is not a valid value), from ``base``, its value as the
    lever is, by ``settled`` (``_slopes.settled_slope``, or ``slopes_at``
    for the values at several times; see ``size_of`` for ``whole``); for a
    discrete lever, the change that one more makes."""
    if lever.discrete:
        more = at(lever.value + 1.0)
        return np.full_like(base, np.nan) if more is None else more - base
    size = size_of(lever.value, lever.scale, lever.bounds, whole)
    least = _least_slope(lever.name)
    low, high = lever.bounds

    def valid(v, *which):
        return at(v, *which) if low <= v <= high else None

    return settled(valid, lever.value, size, base, first, least)


#: What a diagram keeps that a diagram rebuilt with a lever moved reuses
#: for the components it shares (see ``_rebuilt``): the cycles and tested
#: units keyed by their models' identities and their own schedules, and the
#: states of the repair crews' chains, which are the same whatever the rates.
_REUSED = (
    "age_cycles",
    "block_cycles",
    "settled_curves",
    "tested_lives",
    "tested_units",
    "crew_moves",
)


def _rebuilt(rbd, lever: _Lever, value: float):
    """The diagram (or mission) with the lever at ``value``, as ``_built``
    builds it, or None if that is not a valid value."""
    try:
        return _built(rbd, lever, value)
    except (ValueError, TypeError):
        return None


def _in_stages(rbd, over_time: bool) -> bool:
    """Whether how far lives and repairs have gone is followed in ``rbd``, of
    components that affect one another: in the long run, or ``over_time``."""
    if rbd._crews_couple():
        return _crews._wears(rbd, over_time=over_time)
    return any(_tied_chain.wears(rbd, group) for group in rbd._joint_groups)


#: How close the slopes are of values that follow how far lives and repairs
#: have gone (``_followed_alike``), as a share of the value (an availability's
#: of the chance of being down); and how close one is that nothing is said of,
#: as a share of itself.
_STAGED, _UNSAID = 1e-4, 1e-3


def _off_by(lever: _Lever, slope, value) -> float:
    """How far off the ``slope`` of a ``value`` in a ``lever`` may be, as a
    share of what the value moves by it, or of a hundredth of the value."""
    moves = abs(slope) * size_of(lever.value, lever.scale, lever.bounds)
    with np.errstate(all="ignore"):
        off = _STAGED / np.maximum(moves / abs(value), 0.01)
    return float(np.max(off[np.isfinite(off)], initial=0.0))


def _warn_small(found: Dict[str, List[Tuple[_Lever, float]]]) -> None:
    """One warning for each quantity of the slopes ``found`` (its levers, and
    how far off each may be as a share of itself) that are what is left of
    larger parts."""
    for quantity, levers in found.items():
        named = [
            f"{lever.name!r}"
            + ("" if lever.key is None else f" of {lever.key!r}")
            for lever, _ in levers
        ]
        what, of = {
            "availability": ("availability", "chance of being down"),
            "cost_rate": ("cost rate", "cost rate"),
        }[quantity]
        warnings.warn(
            f"The {what} hardly moves with {', '.join(named)}: what it gains "
            "and what it loses by a change all but cancel. What is left, the "
            f"slope, may be {max(off for _, off in levers):.1g} of itself, "
            f"or of a hundredth of the {of}, off. tornado() says what a "
            "change of a size you choose does.",
            stacklevel=outside_level(),
        )


def _followed_alike(
    rbd, lever: _Lever, first: float, *over_time: bool
) -> Tuple[Any, bool]:
    """The diagram that a slope in ``lever`` starts from, and whether how far
    its lives and repairs have gone is followed, in the long run or
    ``over_time``, as it is or with the lever moved.

    It is then another than ``rbd``, which keeps the way that the first of the
    slope's values is followed in for the others (``_worn_chain.Ways``). And
    it is followed so even where ``rbd`` does without, as it is (a repair's
    rate that is the others' too, a time of a whole number of stages): each of
    the two ways is right to an error of its own, and the step from the one to
    the other would pass for a jump."""
    from .rbd import _Cache
    from .repairable_rbd import RepairableRBD

    if lever.discrete or not isinstance(rbd, RepairableRBD):
        return rbd, False
    if not (rbd._crews_couple() or rbd._joint_groups):
        return rbd, False
    low, high = lever.bounds
    step = first * size_of(lever.value, lever.scale, lever.bounds)
    tried = [
        _rebuilt(rbd, lever, v)
        for v in (lever.value + step, lever.value - step)
        if low <= v <= high
    ]
    staged = [
        any(_in_stages(each, when) for each in tried if each is not None)
        for when in over_time
    ]
    if not any(staged):
        return rbd, False
    out = rbd._shallow_copy(*_Cache.__slots__)
    out._in_stages = any(
        moved and not _in_stages(rbd, when)
        for moved, when in zip(staged, over_time)
    )
    return out, True


def _hand_curves(rbd, lever: _Lever, changed) -> None:
    """Give ``changed``, ``rbd`` with ``lever`` moved, the curves ``rbd``
    keeps of the components a lever of one node leaves as they are
    (``_curves._kept_for``); none for a lever of the system or a group,
    which may be every component's."""
    if lever.node is not None:
        changed._curve_keep = _curves._kept_for(rbd, changed)


def _system_at(
    rbd, lever: _Lever, quantities, asked: _Asked, moved: bool = False
):
    """``at(value)`` for each quantity: the rebuilt system's value; and
    ``at(value, which)``, with the times ``which`` alone asked for. ``moved``,
    the lever counts as moved at its own value too."""
    cache: Dict[float, Optional[dict]] = {}

    def values(v):
        if moved and not is_nudging():
            with nudging():
                return values(v)
        if v not in cache:
            changed = _rebuilt(rbd, lever, v)
            if changed is None:
                cache[v] = None
            else:
                try:
                    cache[v] = {
                        q: _value(changed, q, asked) for q in quantities
                    }
                except (ValueError, NotImplementedError):
                    cache[v] = None
        return cache[v]

    def at(quantity):
        def one(v, which=...):
            if which is not ... and asked.x is not None:
                some = asked._replace(x=asked.x[which])
                here = _system_at(rbd, lever, (quantity,), some, moved)
                return here(quantity)(v)
            found = values(v)
            return None if found is None else found[quantity]

        return one

    return at


def _outnumbers(rbd, lever: _Lever) -> bool:
    """Whether one more of what a discrete lever of a component counts (a
    standby unit) can make a job wait for a repair crew behind another
    component's, where none can now: the component is then no longer apart
    from the others."""
    changed = _rebuilt(rbd, lever, lever.value + 1.0)
    return changed is not None and changed._crews_couple()


def _calendar_lever(rbd, lever: _Lever) -> bool:
    """Whether the lever moves the period of its component's calendar (a
    block replacement's or a test's interval) that others share: the
    long-run values jump as it leaves their common calendar, and are
    averaged over a common period that it would make too long to follow
    (see ``_common._common_period``). An event tree's values are at a time,
    never in the long run; a network's are those of the diagram of its
    repaired elements."""
    from repyability.event_tree import EventTree
    from repyability.network import Network

    if lever.name not in ("preventive.interval", "inspection.interval"):
        return False
    if isinstance(rbd, EventTree):
        return False
    if isinstance(rbd, Network):
        rbd = rbd._repaired
    members = set(lever.key) if isinstance(lever.key, tuple) else {lever.key}
    calendar = set(_long_run._block_nodes(rbd)) | set(rbd._inspection)
    return bool(members & calendar) and bool(calendar - members)


def _constant(rbd) -> set:
    """The components whose probability of being down in the long run is one
    number, the same at every time and whatever the others do. The system's
    unavailability is linear in it, by the component's Birnbaum importance
    (averaged over the others' calendars). None is with repair crews that
    components wait for, common-cause groups, shutdowns, or a structure too
    meshed to work out; nor is one renewed or tested on a calendar, or in a
    maintenance group."""
    if rbd._crews_couple() or rbd._too_meshed():
        return set()
    if rbd._joint_groups or rbd._shutdowns:
        return set()
    varying = set(rbd._inspection) | set(_long_run._block_nodes(rbd))
    return set(rbd.components) - varying - set(rbd._member_group)


class _Apart:
    """The components taken apart from each other: the part of the system's
    value that moves with one component alone, from a diagram of that
    component alone (with the system's repair crews, which a standby
    group's units share).

    That part is the component's Birnbaum importance times its own
    unavailability, as the structure function is linear in each
    component's: at the times asked, or at the window's quadrature points,
    summed; or in the long run, where it is the system's change itself for
    components independent and constant in time (``_constant``), and for a
    calendar lever (``_calendar_lever``) the change with the others'
    schedules averaged out against the component's. A cost rate's is the
    component's own cost rate (its repairs, replacements, tests and down
    time) plus the system's downtime cost of that."""

    def __init__(self, rbd, asked: _Asked):
        self.rbd, self.asked = rbd, asked
        self.times = self.weights = None
        when = {}
        if asked.x is not None or asked.window is not None:
            if asked.window is None:
                self.times = asked.x
            else:
                self.times, self.weights = self._window_points()
            when = {"x": self.times, "state": asked.state}
        self.birnbaum = rbd.birnbaum_importance(
            asked.working, asked.broken, **when
        )

    def _window_points(self):
        from ._curves import _MISSION_POINTS

        rbd, asked = self.rbd, self.asked
        assert asked.window is not None
        forced = asked.working | asked.broken
        states = _curves._states(rbd, asked.state, forced)
        curves = _curves._availability_curves(
            rbd, asked.window, forced, state=states
        )

        def integrands(x):
            p, q = _importance_time._independent(
                rbd, curves, x, asked.working, asked.broken
            )
            importance, works, _, _, _ = rbd._importances(p, q)
            return {
                "up": works,
                **{("b", n): v for n, v in importance.items()},
            }

        return _importance_time.window_points(
            list(curves.values()), asked.window, integrands, _MISSION_POINTS
        )

    def at(self, node, quantity: str, args: dict, which=...):
        """The part of ``quantity`` that moves with the component ``node``,
        with the diagram's arguments ``args`` (at the times ``which`` alone);
        None for a value that is not valid, or for the cost of a component in
        a maintenance group, whose set-ups it shares."""
        spec = args["components"][node]
        if quantity == "cost_rate" and isinstance(spec, dict):
            if spec.get("group") is not None:
                return None
        try:
            alone = _alone(
                node, spec, args.get("repair_crews"), args.get("crew_delay")
            )
            # (Its curve as it is, for the slopes' base, is kept.)
            alone._curve_keep = _curves._kept_for(self.rbd, alone)
            if self.times is None:
                return self._long_run(alone, node, quantity)
            state = self.asked.state
            if isinstance(state, dict):
                state = {node: state[node]} if node in state else None
            down = alone.point_unavailability(self.times[which], state=state)
        except (ValueError, TypeError, NotImplementedError):
            return None
        part = np.ravel(self.birnbaum[node])[which] * np.ravel(down)
        if self.weights is None:
            return part
        assert self.asked.window is not None  # what the weights are of
        return np.atleast_1d(self.weights @ part / float(self.asked.window))

    def _long_run(self, alone, node, quantity: str) -> np.ndarray:
        part = float(self.birnbaum[node]) * float(alone.mean_unavailability())
        if quantity == "cost_rate":
            own = alone.expected_cost_rate() if alone.has_costs else None
            rate = float(self.rbd.downtime_cost_rate or 0.0)
            part = float(own or 0.0) + rate * part
        return np.atleast_1d(part)


class _Waiting:
    """The slopes of the long-run unavailability in the levers of components
    that wait for the repair crews.

    Such a lever moves it through the rates that drive the crews' chain
    alone. So its slope is how fast each of them moves with the lever, by
    differences of the rate, times how fast the unavailability moves with the
    rate, which one more solution of the chain gives for all of them
    (``CrewChain.slopes``)."""

    def __init__(self, rbd, asked: _Asked):
        self.rbd, self.held = rbd, (asked.working, asked.broken)
        self.queue = _crews._queue(rbd, *self.held)
        up, down, _ = _long_run._long_run_unavailabilities(rbd, *self.held)
        self.slopes = _crews._crew_chain(rbd, *self.held).slopes(
            rbd._system_unreliability(up, down)
        )

    def slope(self, lever: _Lever, first: float) -> Optional[np.ndarray]:
        """The slope in ``lever``; None for one that moves more than the
        rates of the chain."""
        beside = lever.key in self.rbd.components  # the crews' own work
        if lever.discrete or beside and lever.key not in self.queue.nodes:
            return None
        rates = self.queue.driving()
        # (That of a repair made at once is no rate.)
        finite = np.isfinite(rates)
        alike = self.queue.alike()
        moved = False

        def at(v):
            nonlocal moved
            changed = _rebuilt(self.rbd, lever, v)
            if changed is None:
                return None
            if not _crews._wears(changed):
                queue = _crews._queue(changed, *self.held)
                if queue.alike() == alike:
                    return queue.driving()[finite]
            moved = True
            return None

        change = _change(at, lever, rates[finite], first)
        if moved:
            return None
        return np.atleast_1d(self.slopes[finite] @ change)


def sensitivity(
    rbd,
    *,
    x,
    window,
    state,
    working_nodes,
    broken_nodes,
    rel_step: Optional[float],
    of,
    unit_costs: Optional[dict],
) -> dict:
    """``RepairableRBD.parameter_sensitivity``: see there."""
    from repyability.utils.checks import nonnegative_times

    quantities = (of,) if isinstance(of, str) else tuple(of)
    if not quantities or any(q not in QUANTITIES for q in quantities):
        raise ValueError(
            f"of must be 'availability', 'cost_rate' or a tuple of them, "
            f"got {of!r}."
        )
    if x is not None and window is not None:
        raise ValueError(
            "Give the times x or a window's length, not both: x evaluates "
            "the sensitivity at each time, window over [0, window)."
        )
    if x is not None and "cost_rate" in quantities:
        raise ValueError(
            "The cost rate's sensitivity is of its long-run value, or of the "
            "mean cost per unit time over a window: give window, not x."
        )
    if state is not None and x is None and window is None:
        raise ValueError(
            "state is where the components start from, for a sensitivity at "
            "times (x) or over a window (window): give one of them. The "
            "long-run sensitivity does not depend on it."
        )
    timed = x is not None or window is not None
    first = first_step(rel_step)
    times = None if x is None else np.ravel(nonnegative_times(x))
    if window is not None:
        if (
            isinstance(window, bool)
            or not isinstance(window, (int, float, np.integer, np.floating))
            or not (math.isfinite(window) and window > 0.0)
        ):
            raise ValueError(
                f"window must be a positive, finite length, got {window!r}."
            )
        window = float(window)
    working, broken = rbd._held_nodes(working_nodes, broken_nodes)
    held = working | broken
    asked = _Asked(times, window, state, working, broken)
    found = _levers(rbd)
    if unit_costs is not None:
        known = {(lever.key, lever.name) for lever in found}
        unknown = [key for key in unit_costs if key not in known]
        if unknown:
            raise ValueError(
                f"unit_costs names {unknown!r}, which are not levers of "
                "this diagram: give them as (node, lever), the node as "
                "parameter_sensitivity reports it (None for the crews')."
            )
    base = {q: _value(rbd, q, asked) for q in quantities}
    # Over time independent components can be taken apart; in the long run,
    # those that are constant in time.
    independent = not rbd._crews_couple() and not rbd._joint_groups
    constant = set() if timed else _constant(rbd)
    junctions = rbd._junctions()
    parts: Optional[_Apart] = None
    own: Dict[Tuple[Hashable, str], Any] = {}
    small: Dict[str, List[Tuple[_Lever, float]]] = {}
    waiting = None
    if (
        "availability" in quantities
        and not timed
        and rbd._crews_couple()
        and not _crews._wears(rbd)
    ):
        waiting = _Waiting(rbd, asked)

    def taken_apart(lever: _Lever, quantity: str) -> bool:
        """Whether the lever moves the ``quantity`` through its component
        alone. (A junction is no component of the structure, and has no
        importance: it moves nothing, as the system says.)"""
        if lever.node is None or lever.node in junctions:
            return False
        if lever.discrete and _outnumbers(rbd, lever):
            return False
        if timed:
            # A lever that moves the curve's breaks is differenced on the
            # system over a window, whose quadrature follows them.
            return (
                quantity == "availability"
                and independent
                and (x is not None or not _moves_breaks(lever.name))
            )
        return lever.node in constant or _calendar_lever(rbd, lever)

    out: Dict[str, Dict[Any, Dict[str, Any]]] = {q: {} for q in quantities}
    for lever in found:
        if (
            unit_costs is not None
            and (lever.key, lever.name) not in unit_costs
        ):
            continue
        pinned = lever.key in held or (
            isinstance(lever.key, tuple) and bool(held & set(lever.key))
        )
        if (
            timed
            and lever.name == "repair.q"
            and lever.value >= 1.0
            and rbd._imperfect[lever.node].kijima == "kijima2"
        ):
            # Minimal repair (q = 1) is the one Kijima II repair the
            # values over time take: there is none beside it to take the
            # slope in q from, so the lever is left out of the report.
            continue
        system, staged = None, False
        for quantity in quantities:
            if pinned:
                change = np.zeros_like(base[quantity])
            elif (
                not timed
                and lever.node is None
                and _calendar_lever(rbd, lever)
            ):
                # A common-cause group's: the groups' chains follow
                # their members' schedules together with the others'.
                change = np.full_like(base[quantity], np.nan)
            elif taken_apart(lever, quantity):
                if parts is None:
                    parts = _Apart(rbd, asked)

                def at(
                    v, which=..., lever=lever, quantity=quantity, parts=parts
                ):
                    args = lever.build(v)
                    return parts.at(lever.node, quantity, args, which)

                mine = (lever.node, quantity)
                if mine not in own:
                    own[mine] = parts.at(*mine, rbd._init_args)
                change = (
                    np.full_like(base[quantity], np.nan)
                    if own[mine] is None
                    else _change(
                        at, lever, own[mine], first, settled=slopes_at
                    )
                )
            else:
                slope = None
                if waiting is not None and quantity == "availability":
                    slope = waiting.slope(lever, first)
                if slope is None:
                    if system is None:
                        start, staged = _followed_alike(
                            rbd, lever, first, timed
                        )
                        system = _system_at(
                            start, lever, quantities, asked, staged
                        )
                    at_base = base[quantity]
                    if staged:
                        at_base = system(quantity)(lever.value)
                    if at_base is None:
                        at_base = np.full_like(base[quantity], np.nan)
                    slope = _change(
                        system(quantity),
                        lever,
                        at_base,
                        first,
                        settled=slopes_at,
                    )
                    if staged:
                        off = _off_by(lever, slope, at_base)
                        if off > _UNSAID:
                            small.setdefault(quantity, []).append((lever, off))
                change = slope
            if quantity == "availability":
                change = -change
            if unit_costs is not None:
                change = change / float(unit_costs[(lever.key, lever.name)])
            out[quantity].setdefault(lever.key, {})[lever.name] = (
                float(np.ravel(change)[0])
                if x is None or np.ndim(x) == 0
                else np.asarray(change + 0.0).reshape(np.shape(x))
            )
    for report in out.values():
        warn_undefined(report, x)
    _warn_small(small)
    if isinstance(of, str):
        return out[of]
    return out


def _named(lever) -> Tuple[Hashable, str]:
    """A lever given to ``with_levers``, by its ``Lever`` or its ``(key,
    name)``, as ``(key, name)``."""
    from . import results

    if isinstance(lever, results.Lever):
        return lever.key, lever.name
    if isinstance(lever, tuple) and len(lever) == 2:
        key, name = lever
        if isinstance(name, str):
            return key, name
    raise TypeError(
        "with_levers takes each lever by its Lever (from levers()) or as "
        f"(key, name), as parameter_sensitivity reports it, got {lever!r}."
    )


def _no_lever(rbd, key, name: str, found: dict) -> ValueError:
    """The error for a lever ``rbd`` does not have, with the closest name
    if one is close (#232): of the levers of ``key``, or else of the keys,
    which are named by the kind of diagram."""
    from repyability.event_tree import EventTree
    from repyability.fault_tree import FaultTree
    from repyability.markov_model import MarkovModel
    from repyability.network import Network

    from .rbd import _close_name
    from .repairable_rbd import RepairableRBD

    names = [n for k, n in found if k == key]
    if names:
        close = _close_name(name, names)
        hint = "" if close is None else f" Did you mean {close!r}?"
        return ValueError(
            f"{key!r} has no lever {name!r}.{hint} Its levers are: {names}."
        )
    keys = list(dict.fromkeys(k for k, _ in found))
    close = _close_name(key, keys)
    hint = "" if close is None else f" Did you mean {close!r}?"
    from .phased_mission import PhasedMission

    if isinstance(rbd, FaultTree):
        holders = "event with a model or common-cause group"
    elif isinstance(rbd, EventTree):
        holders = "event with a model, or the initiating event (None)" + (
            ""
            if rbd._has_own_frequency
            else " where its frequency is a number, not a fault tree's"
        )
    elif isinstance(rbd, PhasedMission):
        holders = "component with a model, or the phases' durations (None)"
    elif isinstance(rbd, Network):
        holders = "link or node with a model"
    elif isinstance(rbd, MarkovModel):
        holders = "transition (from, to) with a rate"
    elif isinstance(rbd, RepairableRBD):
        holders = (
            "node with a model or common-cause group, nor the system's own "
            "(None: its repair crews, shutdowns and cascades)"
        )
    else:
        holders = "node with a model or common-cause group"
    return ValueError(
        f"{key!r} has no levers: it is no {holders}.{hint} The keys with "
        f"levers are: {keys}."
    )


def _construct(rbd, args: dict) -> Any:
    """A model of ``rbd``'s class built from its constructor's arguments
    ``args`` (a phased mission's through ``_from_args``, as it may be
    drawn as one diagram)."""
    from .phased_mission import PhasedMission

    if isinstance(rbd, PhasedMission):
        return PhasedMission._from_args(args)
    return type(rbd)(**args)


def with_levers(rbd, values) -> Any:
    """``RepairableRBD.with_levers``, ``NonRepairableRBD.with_levers`` and
    the others': see there."""
    if not isinstance(values, Mapping):
        raise TypeError(
            "with_levers takes a dict of new values, by Lever (from "
            "levers()) or by (key, name) as parameter_sensitivity reports "
            f"them, got {type(values).__name__}."
        )
    changes = [(_named(lever), value) for lever, value in values.items()]
    changed = rbd
    for (key, name), value in changes:
        found = {
            (lever.key, lever.name): lever for lever in _levers_of(changed)
        }
        if (key, name) not in found:
            raise _no_lever(rbd, key, name, found)
        lever = found[(key, name)]
        if not is_number(value):
            raise TypeError(
                f"The lever {name!r} of {key!r} must be given a number, got "
                f"{value!r}."
            )
        if lever.discrete and not is_whole(value):
            raise ValueError(
                f"The lever {name!r} of {key!r} counts, so its value is a "
                f"whole number, got {value!r}."
            )
        try:
            changed = _construct(rbd, lever.build(float(value)))
        except (ValueError, TypeError) as error:
            low, high = lever.bounds
            raise ValueError(
                f"The lever {name!r} of {key!r} cannot be {value!r} (its "
                f"values lie between {low:g} and {high:g}): {error}"
            ) from error
    if changed is rbd:
        # A copy, as with no levers changed.
        changed = _construct(rbd, getattr(rbd, "_given_args", rbd._init_args))
    return changed


def parameter_sensitivity(
    rbd,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    *,
    x,
    window,
    state,
    rel_step: Optional[float],
    of,
    unit_costs: Optional[dict],
) -> dict:
    """See ``RepairableRBD.parameter_sensitivity``."""
    # Over time, the diagrams rebuilt with a lever moved share the curves
    # of the components it leaves as they are.
    with rbd._keeping_curves():
        return sensitivity(
            rbd,
            x=x,
            window=window,
            state=state,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            rel_step=rel_step,
            of=of,
            unit_costs=unit_costs,
        )


#: What ``tornado`` moves a lever by, by default: a share of its scale.
TORNADO_RELATIVE = 0.1


def _tornado_ranges(rbd, ranges) -> Dict[Tuple[Hashable, str], tuple]:
    """``ranges`` as ``{(key, name): (low, high)}``, each a lever of
    ``rbd`` given two numbers in order, a counting lever's whole."""
    if ranges is None:
        return {}
    if not isinstance(ranges, Mapping):
        raise TypeError(
            "ranges takes a dict of (low, high) by lever, each by its Lever "
            "(from levers()) or as (key, name), got "
            f"{type(ranges).__name__}."
        )
    found = {(lever.key, lever.name): lever for lever in _levers_of(rbd)}
    out = {}
    for given, span in ranges.items():
        key, name = _named(given)
        if (key, name) not in found:
            raise _no_lever(rbd, key, name, found)
        if not (
            isinstance(span, (tuple, list))
            and len(span) == 2
            and all(is_number(v) and math.isfinite(v) for v in span)
            and float(span[0]) <= float(span[1])
        ):
            raise ValueError(
                f"ranges[{(key, name)!r}] must be (low, high), two finite "
                f"numbers with low <= high, got {span!r}."
            )
        if found[(key, name)].discrete and not all(map(is_whole, span)):
            raise ValueError(
                f"The lever {name!r} of {key!r} counts, so its range is of "
                f"whole numbers, got {span!r}."
            )
        out[(key, name)] = (float(span[0]), float(span[1]))
    return out


def _tornado_span(lever: _Lever, given, relative: float):
    """``(low, high)`` of ``lever``: the range given, else for a counting
    lever one fewer and one more, else ``relative`` of its scale either
    way (see ``_proportional_scale``); or the reason it has none."""
    if given is not None:
        return given
    if lever.discrete:
        return lever.value - 1.0, lever.value + 1.0
    if lever.scale is None:
        return (
            "a covariate, whose zero is its unit's (0 degrees C is not "
            "0 K), so a relative range of it depends on the unit it is "
            "given in: give its range in ranges"
        )
    step = relative * abs(lever.scale)
    if step == 0.0:
        return (
            "its value is 0, so a relative range of it is empty: give its "
            "range in ranges"
        )
    return lever.value - step, lever.value + step


def _built(rbd, lever: _Lever, value: float):
    """``rbd`` built with ``lever`` at ``value`` (raising what its
    constructor raises), reusing what a repairable diagram has worked out
    for the components the lever leaves as they are (``_REUSED``, the
    curves it keeps of them, ``_curves._kept_for``, and its joint groups'
    long-run states, for a component's own lever: one that is a member of a
    group has none), and a phased mission's decision diagrams
    (``PhasedMission._rebuilt``)."""
    from .phased_mission import PhasedMission
    from .repairable_rbd import RepairableRBD

    if isinstance(rbd, PhasedMission):
        return rbd._rebuilt(lever.build(value))
    changed = type(rbd)(**lever.build(value))
    if isinstance(rbd, RepairableRBD):
        changed._in_stages = rbd._in_stages
        tied = {node for group in rbd._joint_groups for node in group.members}
        apart = lever.node is not None and lever.node not in tied
        reused = (*_REUSED, "ccf_tables") if apart else _REUSED
        changed.__dict__["_kept"] = rbd._cache.copied(*reused)
        if is_nudging():
            # (Not with those far from it, as of a tornado.)
            changed._cache.worn_ways = rbd._cache.kept("worn_ways")
        _hand_curves(rbd, lever, changed)
    return changed


def _tornado(
    rbd,
    evaluate: Callable[[Any], float],
    quantity: str,
    ranges,
    relative,
):
    """The tornado data of ``rbd`` (a diagram, or a fault or event tree):
    for each lever, ``evaluate`` of the diagram rebuilt with the lever at its
    low and at its high, every other lever at its value; sorted by the
    swing, the levers with no range listed as skipped."""
    from .results import TornadoResult, TornadoRow

    if not (is_number(relative) and 0.0 < float(relative) < 1.0):
        raise ValueError(
            "relative must be a number in (0, 1), the share of each "
            f"lever's scale it is moved by either way, got {relative!r}."
        )
    given = _tornado_ranges(rbd, ranges)
    base_value = float(evaluate(rbd))
    rows, skipped = [], []
    for lever in _levers_of(rbd):
        span = _tornado_span(
            lever, given.get((lever.key, lever.name)), float(relative)
        )
        if isinstance(span, str):
            skipped.append(
                {"key": lever.key, "name": lever.name, "reason": span}
            )
            continue
        lower, upper = lever.bounds
        low, high = max(span[0], lower), min(span[1], upper)
        if low > high:
            skipped.append(
                {
                    "key": lever.key,
                    "name": lever.name,
                    "reason": f"the range {span} lies outside its values, "
                    f"between {lower:g} and {upper:g}",
                }
            )
            continue
        values: List[float] = []
        failed = None
        for end in (low, high):
            if end == lever.value:
                values.append(base_value)
                continue
            try:
                values.append(float(evaluate(_built(rbd, lever, end))))
            except (ValueError, TypeError, NotImplementedError) as error:
                failed = f"at {end:g}: {error}"
                break
        if failed is not None:
            skipped.append(
                {"key": lever.key, "name": lever.name, "reason": failed}
            )
            continue
        rows.append(
            TornadoRow(
                key=lever.key,
                name=lever.name,
                base=lever.value,
                low=low,
                high=high,
                value_low=values[0],
                value_high=values[1],
                swing=abs(values[1] - values[0]),
                cut=(low, high) != (span[0], span[1]),
            )
        )
    # Stable: levers of one swing keep the levers' order.
    rows.sort(key=lambda row: -row.swing)
    return TornadoResult(
        quantity=quantity, base_value=base_value, rows=rows, skipped=skipped
    )


def tornado(
    rbd,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    *,
    x,
    window,
    state,
    quantity: str,
    ranges,
    relative,
):
    """See ``RepairableRBD.tornado``."""
    from repyability.utils.checks import one_of

    one_of("quantity", quantity, QUANTITIES)
    if x is not None and window is not None:
        raise ValueError(
            "Give the time x or a window's length, not both: x is the "
            "availability at that time, window over [0, window)."
        )
    if x is not None:
        if np.ndim(x) != 0:
            raise ValueError(
                "tornado takes one time x (its rows are sorted by the swing "
                f"there), got {x!r}: call it once for each time."
            )
        if quantity == "cost_rate":
            raise ValueError(
                "The cost rate is in the long run, or the mean cost per "
                "unit time over a window: give window, not x."
            )
        if not (is_number(x) and math.isfinite(x) and x >= 0.0):
            raise ValueError(f"x must be a time, 0 or more, got {x!r}.")
    if window is not None and not (
        is_number(window) and math.isfinite(window) and window > 0.0
    ):
        raise ValueError(
            f"window must be a positive, finite length, got {window!r}."
        )
    if state is not None and x is None and window is None:
        raise ValueError(
            "state is where the components start from, for the values at a "
            "time (x) or over a window (window): give one of them. The "
            "long-run values do not depend on it."
        )
    working, broken = rbd._held_nodes(working_nodes, broken_nodes)
    asked = _Asked(
        None if x is None else np.array([float(x)]),
        None if window is None else float(window),
        state,
        working,
        broken,
    )

    def evaluate(diagram) -> float:
        value = float(_value(diagram, quantity, asked)[0])
        # _value gives the unavailability, for its precision.
        return 1.0 - value if quantity == "availability" else value

    # Over time, the diagrams rebuilt with a lever at an end of its range
    # share the curves of the components it leaves as they are.
    with rbd._keeping_curves():
        return _tornado(rbd, evaluate, quantity, ranges, relative)
