"""The checks a ``RepairableRBD``'s analyses refuse through
(``_require_*``), which ``analysis_routes`` calls too so that its
reasons are the methods' own messages, and the tested units' terms
(``_tested_*``: the life between tests, the rate and phase of the
tests) that the checks and the exact methods share.
"""

import math
import weakref
from functools import partial
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Tuple,
)

import numpy as np

from repyability.non_repairable import NonRepairable
from repyability.rbd import (
    _long_run,
    _shutdowns,
)
from repyability.rbd._block_replacement import (
    _Duration,
    live_units,
)
from repyability.rbd._common import (
    MOST_INTERVALS,
    _common_period,
    _constant_rate,
    _sf_values,
)
from repyability.rbd._covariate_schedule import ClockLife
from repyability.rbd._hidden_life import TestedLife
from repyability.rbd._hidden_life import check as check_life
from repyability.rbd._hidden_tests import TestedUnit
from repyability.rbd._hidden_tests import check as check_tested
from repyability.rbd._hidden_tests import shares
from repyability.rbd._measures import life_edges
from repyability.rbd._model_utils import (
    failure_time_scale,
    is_fixed_probability,
    model_mean,
    never_fails,
)
from repyability.rbd.load_sharing_node import LoadSharingModel
from repyability.rbd.rbd import _close_name
from repyability.rbd.routes import Refused
from repyability.rbd.standby_node import StandbyModel


def _mean_lives(rbd) -> List[float]:
    """The components' mean lives (their failure-time scales), against
    which an endless horizon's discount rate is judged (#231): on a duty
    plan that changes over time, when its plan has run its life in
    operating time from 0. NaN for a life that only simulations take, which
    has none worked out: an analysis that needs it refuses it itself."""
    from repyability.rbd._demands import (
        DemandTimesLife,
        LifeWithPlannedDemands,
    )
    from repyability.rbd._duty import PlannedLife

    def scale(life) -> float:
        if isinstance(life, PlannedLife):
            return life.inverse(failure_time_scale(life.model))
        if isinstance(life, (DemandTimesLife, LifeWithPlannedDemands)):
            return life.time_scale()
        if getattr(life, "is_simulated", False):
            return math.nan
        return failure_time_scale(life)

    return [
        scale(component.reliability)
        for component in rbd.components.values()
        if isinstance(component, NonRepairable)
    ]


def _require_component(rbd, node, given: str) -> None:
    """Raise if ``node``, given in ``given``, is not a component (see
    ``_not_a_component``)."""
    if node not in rbd.components:
        raise _not_a_component(rbd, node, given)


def _not_a_component(rbd, node, given: str) -> ValueError:
    """The error for ``node``, given in ``given``, that is not a
    component: a junction, which never fails, or an unknown name, with
    the closest component's name if one is close (#232), and those
    that are (#222)."""
    if node in rbd._junction_nodes:
        return ValueError(
            f"Node {node!r} given in {given} is a junction "
            "(PerfectReliability): it never fails, so it is no component "
            "to fail, repair, maintain or stock spares for."
        )
    close = _close_name(node, rbd.components)
    hint = "" if close is None else f" Did you mean {close!r}?"
    return ValueError(
        f"Unknown node {node!r} given in {given}; it is not a component "
        f"of the RBD.{hint} Its components are: {list(rbd.components)}."
    )


def _require_costs(rbd) -> None:
    """Raise (``Refused``) if nothing is priced, not even an acquisition
    cost (see ``has_costs``): the cost analyses have no cost model to
    work on. (With an ``acquisition_cost`` alone they have the one-off
    purchase, and no running cost, exactly.)"""
    if not (rbd.has_costs or rbd.acquisition_cost):
        raise Refused(
            "Nothing is priced: give the components a repair_cost, "
            "replace_cost, downtime_cost or acquisition_cost, their "
            "maintenance or tests a cost, a maintenance group a "
            "setup_cost, the system a downtime_cost_rate, or its repair "
            "crews a crew_cost_rate or a call_out with a fee or a rate."
        )


def _require_one_inspected(rbd) -> None:
    """Raise if more than one component has hidden failures, when no
    intervals are given to choose from (``optimal_inspection_intervals``
    with ``allowed=None``)."""
    if len(rbd._inspection) > 1:
        raise Refused(
            "More than one component has hidden failures: give the "
            "intervals to choose from in allowed (tests are made on "
            "a calendar, and the long-run values depend on how the "
            "schedules line up)."
        )


def _markov_levels(rbd) -> dict:
    """``{node: levels}`` for the Markov components that take their
    capacity from their states (no capacity of their own in the
    diagram): each state's level, in the order of its states, which
    the availability simulation follows (``_tally._CapacityRecorder``)."""
    from repyability.rbd.markov_node import MarkovComponent

    return {
        node: tuple(float(model.capacity[s]) for s in model.states)
        for node, model in rbd._capacity_models().items()
        if isinstance(model, MarkovComponent)
        and model.repairable
        and model.capacity is not None
    }


def _require_capacities_given(rbd, working=()) -> None:
    """Raise if a node takes its capacity from its model (a
    ``DegradingNode``'s stages, a Markov life's states or a nested RBD's
    capacities), which the availability simulation does not follow. The
    states of a Markov component restored by its own transitions it follows
    (``_markov_levels``), unless it is held ``working``, which says nothing of
    the state it is in."""
    own = set(rbd._capacity_models()) - set(_markov_levels(rbd))
    if own:
        raise NotImplementedError(
            f"Node(s) {sorted(own, key=str)} take their capacity from "
            "their models (a DegradingNode's stages, a life of a "
            "MarkovComponent's states, or a nested RBD's capacities), "
            "which the simulation does not follow. Give "
            "them a capacity, or use capacity_distribution() for the "
            "long run."
        )
    held = set(_markov_levels(rbd)) & set(working)
    if held:
        raise NotImplementedError(
            f"Markov component(s) {sorted(held, key=str)} are held working, "
            "which does not say in which of their states, each with a "
            "capacity of its own, and the simulation follows the state they "
            "are in. Give them a capacity in the diagram, or use "
            "mission_capacity(), which weighs the states they work in."
        )


def _require_reliabilities(rbd, node) -> None:
    """Raise, as the model itself does, if a component's life or repair
    model has no exact or numerical reliability: a ``StandbyModel`` or
    ``LoadSharingModel`` that only simulations take (#149), or a life
    under a covariate schedule; or one that draws on a shelf of spares
    (see ``_require_no_shelf``)."""
    _require_no_shelf(rbd, node)
    component = rbd.components[node]
    for model in (
        getattr(component, "reliability", None),
        getattr(component, "time_to_replace", None),
    ):
        if (
            isinstance(model, (StandbyModel, LoadSharingModel, ClockLife))
            and model.is_simulated
        ):
            raise model._no_reliability()


def _require_no_shelf(rbd, node) -> None:
    """Raise if a component draws on a shelf of spares (its spec's
    ``"spares"``, see ``_shelves``): a repair that finds it empty waits
    for a spare, which only the simulations take. The one check every
    exact method refuses a shelf by: through the checks of a component's
    models (``_require_reliabilities``, ``_require_times``,
    ``_require_perfect_repair``), each unit's curve over time
    (``_curves._node_curve``), and, for the values worked out for every
    component together, ``_require_no_shelves`` (the long-run grid, the
    repair crews' and the common-cause groups' chains)."""
    from repyability.rbd import _shelves

    if _shelves.held(rbd, node):
        raise NotImplementedError(
            f"Component {node!r} draws on a shelf of spares (its "
            "'spares'), whose waits for a spare the exact methods do not "
            "take: simulate it (availability(), cost(), "
            "simulate_timelines() or spares_demand(method='simulate')), "
            "or leave 'spares' out of its spec for the exact values with a "
            "spare always at hand."
        )


def _require_no_shelves(rbd) -> None:
    """Raise if any component draws on a shelf of spares (see
    ``_require_no_shelf``), for the exact methods that work out every
    component's values together (the long-run grid, the repair crews'
    and the common-cause groups' chains)."""
    for node in rbd.components:
        _require_no_shelf(rbd, node)


def _require_time_models(rbd, node) -> None:
    """Raise if a component's life or repair model is a probability,
    not a distribution of times: its long-run and time-dependent values
    then have no exact value (its mean is no mean time). (First, if
    one has no reliability: see ``_require_reliabilities``.)"""
    _require_reliabilities(rbd, node)
    _require_times(rbd, node)


def _require_times(rbd, node) -> None:
    """Raise if a component's life or repair model is a probability,
    not a distribution of times: it has no mean time, nor a value over
    time (see ``_require_time_models``); or if it draws on a shelf of
    spares (see ``_require_no_shelf``)."""
    _require_no_shelf(rbd, node)
    component = rbd.components[node]
    for what, model in [
        ("reliability", getattr(component, "reliability", None)),
        ("repairability", getattr(component, "time_to_replace", None)),
    ]:
        if is_fixed_probability(model):
            raise NotImplementedError(
                f"Component {node!r}: its {what} model is a probability, "
                "not a distribution of times, so it has no mean time or "
                "availability over time: a unit fails at once with that "
                "probability, or never. "
                + (
                    "For a probability of failing per demand, give its "
                    "spec a demand_rate (the demands per unit of time), "
                    "which makes its failures a life; or estimate the "
                    "system by simulation, with availability()."
                    if what == "reliability"
                    else "Estimate the system by simulation, with "
                    "availability()."
                )
            )


def _require_a_long_run(rbd, node) -> None:
    """Raise if a component has no long-run values: its models are not of
    times (see ``_require_times``), or two of the times it goes through in
    turn (its life, its repair and its replacement at an age) have infinite
    means, so that which of them takes more of the time never settles.
    (Where only one has, the long run is all spent in that one; and one
    that may never end is, in the end, for good: see
    ``NonRepairable.mean_availability``.)"""
    _require_times(rbd, node)
    component = rbd.components[node]
    schedule = rbd._preventive.get(node)
    if (
        not isinstance(component, NonRepairable)
        or node in rbd._inspection
        or (schedule is not None and schedule.policy != "age")
    ):
        return
    repair = component.time_to_replace
    if not math.isinf(model_mean(repair)):
        return
    if schedule is None:
        what, other = "life", component.reliability
        if never_fails(other) > 0.0 or never_fails(repair) > 0.0:
            return
    else:
        what, other = "replacement time", schedule.duration
    if other is not None and math.isinf(model_mean(other)):
        raise NotImplementedError(
            f"Component {node!r}: its mean {what} and its mean repair time "
            "are both infinite (their tails are too heavy), so which of them "
            "takes more of the time never settles, and it has no long-run "
            "values: ask for those over a window (point_availability and "
            "mission_availability), or give a repair model whose mean is "
            "finite."
        )


def _shock_rate(rbd, node) -> float:
    """The rate at which the shocks of a ``Shocks`` group strike a
    component that is up: the sum of the rates of the causes that fail it
    (see ``Shocks.causes``); 0 for one in no such group."""
    from repyability.rbd.ccf import Shocks

    return sum(
        rate
        for group in rbd.ccf_groups
        if node in group.members and isinstance(group.model, Shocks)
        for struck, rate in group.model.causes(group.members)
        if node in struck
    )


def _own_failures(rbd, node, simulate: str, states: Optional[dict] = None):
    """The diagram a component's own values are worked out on: ``rbd``,
    but for a component whose own life does not give its failures. One
    tied to others by dependencies has them from their Markov chain (see
    ``_tied_chain.seen_alone``), over time from their ``states``; and a
    member of a ``Shocks`` group is
    failed by its shocks too. A member of an
    exponential life fails then as a unit of the exponential life at its
    total rate, its own and that of every shock that can fail it (a shock
    strikes it only while it is up, and its life and the shocks are
    memoryless): a view of ``rbd`` with that unit in its place and the
    group left out. Raise, saying ``simulate`` (what to run instead), for
    a member of any other life."""
    from surpyval import Exponential

    from repyability.non_repairable import NonRepairable
    from repyability.rbd import _tied_chain
    from repyability.rbd._common import _constant_rate
    from repyability.rbd.ccf import Shocks
    from repyability.rbd.rbd import _Cache

    tied = _tied_chain.group_of(rbd, node)
    if tied is not None:
        return _tied_chain.seen_alone(rbd, tied, node, states)
    for group in rbd.ccf_groups:
        if node not in group.members or not isinstance(group.model, Shocks):
            continue
        component = rbd.components[node]
        own = (
            _constant_rate(component.reliability)
            if isinstance(component, NonRepairable)
            else None
        )
        if own is None and _tied_chain.built_here(rbd, group):
            return _tied_chain.seen_alone(rbd, group, node, states)
        if own is None:
            raise NotImplementedError(
                f"Component {node!r} is in common-cause group "
                f"{list(group.members)}, whose shocks fail it too, at a "
                "rate of their own, so its own life does not give its "
                "failures (it would, with the shocks, for an exponential "
                f"life, and its is not): {simulate}"
            )
        total = own + _shock_rate(rbd, node)
        view = rbd._shallow_copy(*_Cache.__slots__)
        view.components = {
            **rbd.components,
            node: component._with_life(Exponential.from_params([total])),
        }
        view.ccf_groups = [
            other for other in rbd.ccf_groups if other is not group
        ]
        return view
    return rbd


def _require_unscheduled_stages(rbd, node) -> None:
    """Raise if the stages of a degrading component (a ``DegradingNode``
    for its life, or a ``MarkovComponent`` with a capacity in each state) are
    not followed: maintained or inspected on a schedule, its long-run time in
    each has no exact value; nor are they where a repair does not start them
    again, or where the component is tied to others. (A Markov component
    restored by its own transitions has a chain of its own.)"""
    from repyability.rbd import _crews

    if _crews._markov(rbd, node):
        return
    if node in rbd._preventive or node in rbd._inspection:
        raise NotImplementedError(
            f"Component {node!r} degrades through stages and is "
            "maintained or inspected on a schedule: its long-run time in "
            "each stage has no exact value here. Give it a capacity "
            "instead."
        )
    if node in rbd._standby:
        why = f"is {rbd._standby[node].what}"
    elif node in rbd._imperfect or node in rbd._restoring:
        why = "is repaired or maintained imperfectly"
    elif any(node in group.members for group in rbd.ccf_groups):
        why = "is in a common-cause group"
    elif rbd._crews_couple():
        why = "can wait for a repair crew"
    else:
        return
    raise NotImplementedError(
        f"Component {node!r} degrades through stages and {why}, with which "
        "its stages are not followed: give it a capacity instead "
        "(capacity={node: level})."
    )


def _imperfect_phrase(rbd, node) -> str:
    """How a component is repaired imperfectly, in words."""
    imperfect = rbd._imperfect[node]
    if imperfect.process is not None:
        phrase = f"by its fitted {imperfect.process.kind} model's own rule"
    else:
        kind = "I" if imperfect.kijima == "kijima1" else "II"
        phrase = f"Kijima {kind}, q = {imperfect.q:g}"
    if imperfect.replace_after is not None:
        phrase += (
            f", replaced at failure {imperfect.replace_after} since it "
            "was renewed"
        )
    return phrase


def _rate_blocker(rbd, node) -> Optional[str]:
    """Why a component's failures over time have no rate at an instant
    (they are counted on a grid too coarse to be differentiated to 0.1%, or
    come at set times), in words after its name; None where they have one.
    A nested RBD's is its first component's."""
    from repyability.rbd import _clock_renewal, _demands, _duty

    component = rbd.components[node]
    if hasattr(component, "components"):  # a nested RBD
        blockers = _rate_blockers(component)
        return next(iter(blockers.values()), None)
    if _clock_renewal.on_its_clock(rbd, node):
        return None
    if _duty.planned_life(rbd, node) is not None:
        return _rate_blocker(_duty.time_changed_unit(rbd, node), node)
    schedule = rbd._preventive.get(node)
    if schedule is not None and schedule.policy != "age":
        why = "is replaced, or inspected, on a calendar"
    elif node in rbd._imperfect and _repairs_take_time(component):
        why = "is repaired but not renewed, in repairs that take time"
    elif node in rbd._standby and _long_run._standby_by_cycle(rbd, node):
        why = "is a standby pair whose lives or repairs are not exponential"
    elif (
        _demands.demand_times_life(rbd, node) is not None
        or _demands.planned_demands_life(rbd, node) is not None
    ):
        why = "is called on at set times, or on a plan that changes"
    else:
        return None
    return f"Component {node!r} {why}"


def _rate_blockers(rbd, forced=frozenset()) -> dict:
    """Each component's ``_rate_blocker`` that has one, but for those held
    (``forced``)."""
    found = {
        node: _rate_blocker(rbd, node)
        for node in rbd.components
        if node not in forced
    }
    return {node: why for node, why in found.items() if why is not None}


def _require_failure_rates(rbd, forced=frozenset()) -> None:
    """Raise if a component's failures over time have no rate at an instant
    (see ``_rate_blocker``), unless it is held (``forced``)."""
    for why in _rate_blockers(rbd, forced).values():
        raise NotImplementedError(
            f"{why}: its failures over time are counted, and their rate at "
            "an instant is not worked out. For the mean rate between two "
            "times around it, take the difference of expected_failures "
            "there over the time between them; the long-run rate is "
            "system_failure_frequency()."
        )


def _repairs_take_time(component) -> bool:
    """Whether a component's repairs take time (some of them, at least):
    its repair time's survival function is above 0 at 0."""
    repair = component.time_to_replace
    return float(np.ravel(_sf_values(repair.sf, np.zeros(1)))[0]) > 0.0


def _restoration_phrase(rbd, node) -> str:
    """How a component's preventive maintenance restores it, in words."""
    restoration = rbd._restoring[node]
    if restoration.kijima == "to_age":
        # (As given: a duty of one share puts its own on the clock.)
        spec = rbd._init_args["components"][node]["preventive"]
        phrase = f"to a virtual age of {float(spec['restore_to']):g}"
    else:
        kind = "I" if restoration.kijima == "kijima1" else "II"
        phrase = f"Kijima {kind}, q = {restoration.q:g}"
    if restoration.replace_every is not None:
        phrase += (
            f", replaced at task {restoration.replace_every} since it was "
            "renewed"
        )
    return phrase


def _served(rbd, node):
    """How the planned tasks of a component that its maintenance restores only
    partly leave it (``_partial_maintenance.Tasks``)."""
    from repyability.rbd._partial_maintenance import Tasks

    restoration = rbd._restoring[node]
    interval = float(rbd._preventive[node].interval)
    return Tasks(interval, *restoration)


def _served_blocker(rbd, node, over_time: bool) -> Optional[str]:
    """Why the long-run values of a component that its maintenance restores
    only partly, or with ``over_time`` those over a window, are not those of
    its phases between the tasks (``_partial_maintenance``), in words; None
    when they are: its tasks go by its operating time since the last, and its
    failures renew it."""
    from repyability.rbd import _duty
    from repyability.rbd._common import _cdf_values
    from repyability.rbd._from_zero import some_dead
    from repyability.rbd._point_availability import _atoms, knots

    schedule = rbd._preventive[node]
    if node in rbd._imperfect:
        return "its repairs do not renew it either"
    if schedule.shutdown is not None:
        return "its tasks are done at a shutdown"
    if schedule.policy != "age":
        return "its tasks fall on the calendar, whenever it was last put right"
    if node in rbd._upgrades:
        return "it is upgraded"
    if node in rbd._inspection:
        return "its failures are hidden until a test"
    if _duty.planned_life(rbd, node) is not None:
        return "its duty changes with time"
    if not over_time:
        return None
    life = rbd.components[node].reliability
    if _atoms(partial(_cdf_values, life), knots(life), np.inf):
        return "its life may end at an exact time"
    if rbd._restoring[node].replace_every and some_dead(
        life, schedule.interval
    ):
        return "a task that replaces it may put in a unit dead on arrival"
    return None


def _require_served(rbd, node, over_time: bool = False) -> None:
    """Raise if a component's preventive maintenance restores it only partly
    and its long-run values, or with ``over_time`` those over a window, are
    not worked out (see ``_served_blocker``)."""
    if node not in rbd._restoring:
        return
    why = _served_blocker(rbd, node, over_time)
    if why is None:
        return
    if _served_blocker(rbd, node, False) is None:
        what = (
            "its values over time are not worked out (its long-run ones are: "
            "mean_availability(), expected_cost_rate())"
        )
    else:
        what = (
            "its availability and costs have no exact value here (they have "
            "where its tasks fall by its age, 'policy': 'age', and a failure "
            "renews it)"
        )
    raise NotImplementedError(
        f"Component {node!r} is restored only partly by its preventive "
        f"maintenance ({_restoration_phrase(rbd, node)}), and {why}: {what}. "
        "Estimate them by simulation, with availability(), cost(), "
        "simulate_timelines() or cost_by_window()."
    )


def _require_perfect_repair(rbd, node) -> None:
    """Raise if a component is repaired imperfectly (a spec's
    ``"repair"``): a repair does not renew it, so its long-run values
    are known only by simulation (its values over time, only by
    simulation too, but for minimal repair and Kijima I: see
    ``_require_minimal_repair``); or if its maintenance restores it only
    partly in a way that is not worked out (``_require_served``). First, if
    it draws on a shelf of spares (see ``_require_no_shelf``)."""
    _require_no_shelf(rbd, node)
    _require_served(rbd, node)
    if node in rbd._imperfect and _minimal_cycle_blocker(rbd, node) is None:
        # Replaced, a renewal cycle (#402); or its age settles.
        _minimal_cycle_model(rbd, node)  # raises if it may never end
        return
    if node in rbd._imperfect:
        if _minimal_repair_blocker(rbd, node) is not None:
            over_time = "nor its values over time"
        elif (
            _repairs_take_time(rbd.components[node])
            or rbd._imperfect[node].q < 1.0
        ):
            over_time = (
                "its values over a window from new are numerical, its "
                "operating age followed on a grid"
            )
        else:
            over_time = (
                "its values over a window from new are exact, as it fails "
                "as often as its life's cumulative hazard"
            )
        raise NotImplementedError(
            f"Component {node!r} is repaired imperfectly "
            f"({_imperfect_phrase(rbd, node)}), so a repair does not "
            f"renew it: its long-run values have no exact value here "
            f"({over_time}). Estimate them by simulation, with "
            "availability() or cost()."
        )


def _minimal_cycle_blocker(rbd, node) -> Optional[str]:
    """Why an imperfectly repaired component has no replacement cycle
    worked out exactly or numerically, or None if it has (#402): when
    it is repaired by a Kijima model (minimally with ``q = 1``, as a fitted
    Poisson process is) and replaced at its ``replace_after``-th failure or
    at an operating age (age replacement), or both, with no tests, and a
    life with a cumulative hazard that works at 0. Each replacement then
    renews it, and its failures between are a non-homogeneous Poisson
    process in its operating age (see ``_minimal_cycle``), or with ``q``
    below 1 a chain in it (see ``_virtual_age``). Under Kijima II with ``q``
    below 1 the chain is in its virtual age, which settles where it is never
    replaced, and does not tell when it reaches an operating age."""
    from repyability.rbd._model_utils import is_mixture

    imperfect = rbd._imperfect[node]
    component = rbd.components[node]
    if imperfect.process is not None:
        return (
            "its fitted model's repairs are followed only by the "
            "simulation, failure by failure"
        )
    if node in rbd._inspection:
        return "its failures are found only by its tests"
    settles = imperfect.q < 1.0 and imperfect.kijima == "kijima2"
    schedule = rbd._preventive.get(node)
    if schedule is not None and schedule.policy != "age":
        return f"it is maintained on a {schedule.policy} policy"
    if node in rbd._early_members:
        return "it is renewed early at the stops of its maintenance group"
    age = math.inf if schedule is None else float(schedule.interval)
    if settles and math.isfinite(age):
        return (
            "it is replaced at an age, which its age after a Kijima II "
            "repair does not tell the time left to"
        )
    if (
        imperfect.replace_after is None
        and not math.isfinite(age)
        and not settles
    ):
        return "it is never replaced, so it has no renewal cycle"
    life = component.reliability
    if (
        is_mixture(life)
        or isinstance(life, ClockLife)
        or not callable(getattr(life, "Hf", None))
    ):
        return "its life has no cumulative hazard to count its failures by"
    if float(np.ravel(_sf_values(life.sf, np.zeros(1)))[0]) < 1.0:
        return "its life may end at 0 (dead on arrival)"
    return None


#: By life, the ages at which so many failures are expected of it (a search
#: over ages of replacement asks for the same one each time).
_DUE: "weakref.WeakKeyDictionary[Any, Dict[int, float]]" = (
    weakref.WeakKeyDictionary()
)


def _due(life, hazard, n: int) -> float:
    """The age at which ``n`` failures are expected of a minimally repaired
    unit of ``life``, kept while the life is."""
    from repyability.rbd._minimal_cycle import time_at

    try:
        kept = _DUE.setdefault(life, {})
    except TypeError:  # not weakly referenced
        kept = {}
    if n not in kept:
        kept[n] = time_at(hazard, float(n))
    return kept[n]


def _minimal_cycle_model(rbd, node):
    """The replacement cycle of an imperfectly repaired component (see
    ``_minimal_cycle_blocker``) in its operating time, a
    ``_minimal_cycle.Cycle``, kept; raise ``NotImplementedError`` if it
    may never end."""
    from repyability.rbd import _minimal_cycle, _virtual_age

    component = rbd.components[node]
    imperfect = rbd._imperfect[node]
    schedule = rbd._preventive.get(node)
    age = math.inf if schedule is None else float(schedule.interval)
    life = component.reliability
    cache = rbd._cache.kept("minimal_cycles")
    limit, q = imperfect.replace_after, imperfect.q
    key = (node, id(life), imperfect.kijima, q, limit, age)
    if key not in cache:

        def hazard(t: float) -> float:
            with np.errstate(all="ignore"):
                return float(np.ravel(life.Hf(np.array([float(t)])))[0])

        try:
            if q < 1.0:
                cache[key] = _virtual_age.cycle(
                    life, imperfect.kijima, q, limit, age
                )
            else:
                cache[key] = _minimal_cycle.cycle(
                    hazard,
                    limit,
                    age,
                    _minimal_cycle.power_law(life),
                    lambda: _due(life, hazard, limit),  # type: ignore
                )
        except NotImplementedError as error:
            cache[key] = error
    kept = cache[key]
    if isinstance(kept, NotImplementedError) and q < 1.0:
        raise NotImplementedError(
            f"Component {node!r} is repaired imperfectly "
            f"({_imperfect_phrase(rbd, node)}), but {kept}, so its long-run "
            "values are not worked out. Estimate them by simulation, with "
            "availability() or cost()."
        )
    if isinstance(kept, NotImplementedError):
        raise NotImplementedError(
            f"Component {node!r} is repaired minimally and replaced at its "
            f"failure {imperfect.replace_after}, but {kept}, so its "
            "replacement cycle has no long-run value. Give it an age at "
            "which it is replaced too, or estimate it by simulation, with "
            "availability() or cost()."
        )
    return kept


def _minimal_repair_blocker(rbd, node) -> Optional[str]:
    """Why an imperfectly repaired component's values over time have no
    exact or numerical value, or None if they have: when it is minimally
    repaired (Kijima, ``q = 1``) or by Kijima I, with no ``replace_after``,
    preventive maintenance or tests, and a life that works at 0. Its
    failures are then a process in its operating time that its repairs'
    lengths do not touch: minimally repaired, a non-homogeneous Poisson
    process whose intensity is its life's hazard at its age, the time it has
    been up; by Kijima I, a chain in that time (see ``_virtual_age``).
    Repaired in no time it is up throughout and fails as often as that has
    it, and with repairs that take time its operating age is followed on a
    grid (see ``_minimal_repair``)."""
    imperfect = rbd._imperfect[node]
    component = rbd.components[node]
    if imperfect.process is not None:
        return (
            "its fitted model's repairs are followed only by the "
            "simulation, failure by failure"
        )
    if imperfect.q < 1.0 and imperfect.kijima == "kijima2":
        return (
            "the age a Kijima II repair leaves it does not follow from the "
            "time it has run"
        )
    if imperfect.replace_after is not None:
        return (
            f"it is replaced at its failure {imperfect.replace_after} "
            "since it was renewed"
        )
    if node in rbd._preventive:
        return "it has preventive maintenance"
    if node in rbd._inspection:
        return "its failures are found only by its tests"
    life = component.reliability
    if float(np.ravel(_sf_values(life.sf, np.zeros(1)))[0]) < 1.0:
        return "its life may end at 0 (dead on arrival)"
    return None


def _require_minimal_repair(rbd, node) -> None:
    """Raise unless an imperfectly repaired component's values over time
    are exact or numerical: minimal repair or Kijima I (see
    ``_minimal_repair_blocker``)."""
    blocker = _minimal_repair_blocker(rbd, node)
    if blocker is not None:
        raise NotImplementedError(
            f"Component {node!r} is repaired imperfectly "
            f"({_imperfect_phrase(rbd, node)}), and {blocker}: its "
            "availability over time has no exact value here (it has "
            "for Kijima I, minimal repair included, with no "
            "replace_after, maintenance or tests). Estimate it by "
            "simulation, with "
            "availability() or cost()."
        )


def _require_no_opportunities(rbd, node) -> None:
    """Raise if a component can be renewed early at the stops of its
    maintenance group (an ``"opportunity"`` below its interval): when
    depends on the other members, so its long-run values and its
    availability over time are known only by simulation. So too a
    component on a ``"calendar"`` policy (#319)."""
    schedule = rbd._preventive.get(node)
    if schedule is not None and schedule.policy == "calendar":
        raise NotImplementedError(
            f"Component {node!r} is replaced on a calendar policy, at "
            "times that depend on when each unit was put in, so its "
            "long-run values and its availability over time have no "
            "exact value here. Estimate them by simulation, with "
            "availability() or cost()."
        )
    if node in rbd._early_members:
        raise NotImplementedError(
            f"Component {node!r} is renewed early at the stops of its "
            f"maintenance group {rbd._member_group[node]!r}, which "
            "depend on the other members, so its long-run values and "
            "its availability over time have no exact value here. "
            "Estimate them by simulation, with availability() or cost()."
        )


def _require_separate_setups(rbd) -> None:
    """Raise if two members of a maintenance group with a set-up cost
    can be replaced at the same instants, again and again: on block
    schedules, or never failing before an age replacement in zero time.
    Such replacements share one stop, and its set-up, which the exact
    cost rate, charging a set-up for each member's failures and
    replacements, does not count."""
    for group, spec in rbd._maintenance.items():
        if not spec.setup_cost:
            continue
        clocked = [node for node in spec.members if _on_a_clock(rbd, node)]
        if len(clocked) > 1:
            raise NotImplementedError(
                f"Components {clocked} of maintenance group {group!r} "
                "are replaced on a clock (on block schedules, or never "
                "failing before an age replacement in zero time), so "
                "their replacements can fall at the same instants and "
                "share a set-up, which the exact cost rate does not "
                "count: estimate it by simulation, with cost()."
            )


def _on_a_clock(rbd, node) -> bool:
    """Whether a component's replacements fall on a fixed lattice of
    times: under block replacement, or under age replacement in zero
    time without a failure before it."""
    schedule = rbd._preventive.get(node)
    if schedule is None or not math.isfinite(schedule.interval):
        return False
    if schedule.policy == "block":
        return True
    if schedule.policy != "age" or schedule.duration is not None:
        return False
    if node in rbd._restoring:
        return _long_run._served_cycle(rbd, node).failures == 0.0
    survives = rbd.components[node].reliability_function(schedule.interval)
    return bool(np.ravel(survives)[0] >= 1.0)


def _planned(rbd) -> list:
    """The components replaced at the times of a plan (a
    ``"replace_at"``)."""
    return [
        node
        for node, schedule in rbd._preventive.items()
        if schedule.plan is not None
    ]


def _upgraded(rbd) -> str:
    """The first upgraded component, in words, for a refusal."""
    node, upgrade = next(iter(rbd._upgrades.items()))
    return f"Component {node!r} is upgraded at {upgrade.at:g}"


def _upgrade_kind(rbd, node) -> Optional[str]:
    """How an upgraded component's values over a horizon are worked out
    (None if it is not upgraded): ``"plan"``, as the stretches of a plan
    (an upgrade alone, or with block replacement, see
    ``_curves._plan_curve``); ``"age"``, under age replacement, its
    renewal equation on each side of the upgrade, and ``"tests"``, with
    tests, its tests' model on each side (see
    ``_curves._upgraded_curve``); ``"kept"``, the unit in service kept
    past the upgrade (``replace_in_service`` False): each unit with the
    life in service when it is put in, with no task, under age or block
    replacement, or with tests (see ``_require_upgrade_followed``)."""
    upgrade = rbd._upgrades.get(node)
    if upgrade is None:
        return None
    if upgrade.kept:
        return "kept"
    if node in rbd._inspection:
        return "tests"
    if rbd._preventive[node].policy == "age":
        return "age"
    return "plan"


def _kept_task(rbd, node) -> Optional[str]:
    """The task of an upgraded component that keeps the unit in service
    (see ``_upgrade_kind``): ``"tests"``, ``"age"`` (age replacement),
    ``"block replacement"``, or None for none."""
    if node in rbd._inspection:
        return "tests"
    schedule = rbd._preventive.get(node)
    if schedule is None or schedule.times == ():
        return None
    return "age" if schedule.policy == "age" else "block replacement"


def _instant_tests_found(rbd, node) -> bool:
    """Whether a component's tests and repairs take no time and its tests
    find every failure."""
    return _instant_tests(rbd, node) and not rbd._inspection[node].partial


def _require_upgrade_followed(rbd, node) -> None:
    """Raise unless an upgraded component's values over a horizon are
    worked out (see ``_upgrade_kind``): with tests, on a period of their
    own, and the tested unit's model taking each life (``TestedUnit``,
    see ``_hidden_tests.check``) where its tests or repairs take time or
    its tests miss failures."""
    kind = _upgrade_kind(rbd, node)
    if kind not in ("tests", "kept") or node not in rbd._inspection:
        return
    simulate = (
        "estimate them by simulation, with availability() or cost() (or "
        "npv_distribution())."
    )
    inspection = rbd._inspection[node]
    if inspection.times is not None or inspection.clock is not None:
        raise NotImplementedError(
            f"Component {node!r} has tests and is upgraded at a time, "
            "whose values over a horizon are worked out for tests on a "
            f"period of their own: {simulate}"
        )
    component = rbd.components[node]
    lives = (component.reliability, rbd._upgrades[node].life)
    if _instant_tests_found(rbd, node):
        for life in lives:
            check_life(life, node)
        return
    for life in lives:
        check_tested(
            life,
            component.time_to_replace,
            inspection.duration,
            inspection.interval,
            node,
            simulate[0].upper() + simulate[1:],
            upgraded=True,
        )


def _require_no_plans(rbd) -> None:
    """Raise if a component is replaced at the times of a plan, which
    ends, or upgraded at a time: the diagram has then no long run (nor a
    long-run state)."""
    if rbd._upgrades:
        raise NotImplementedError(
            f"{_upgraded(rbd)} (its units have another life from then), "
            "so the diagram has no long run with it: ask for its values "
            "over a horizon (expected_npv(horizon), expected_cost(T), "
            "mission_availability(T), point_availability(t)); the "
            "long-run methods (mean_availability(), expected_cost_rate() "
            "and the others) give the long run once upgraded."
        )
    from ._shutdowns import require_no_several

    require_no_several(rbd)
    planned = _planned(rbd)
    if planned:
        raise NotImplementedError(
            f"Component {planned[0]!r} is replaced at the times of a plan "
            "(replace_at), which ends, so the diagram has no long run "
            "with it: ask for its values over a horizon "
            "(expected_npv(horizon), expected_cost(T), "
            "mission_availability(T), point_availability(t)), or give the "
            "component an interval, block replacement for ever, for the "
            "long run."
        )


def _check_plan_state(rbd, node, state) -> None:
    """Refuse a state that a component replaced at the times of a plan
    cannot be given: a ``since_scheduled`` (its plan's times, from now,
    place its replacements) and the long-run state (it has none). An
    upgraded component with tests has no long-run state either, but its
    tests' calendar is its own (a since_scheduled places it)."""
    if node in rbd._upgrades and node in rbd._inspection:
        if state.stationary:
            raise ValueError(
                f"Component {node!r} is upgraded at a time, so it has no "
                "long-run state: give its age now (NodeState(age=...)), or "
                "leave it out (new)."
            )
        return
    schedule = rbd._preventive.get(node)
    if schedule is None or (
        schedule.plan is None and node not in rbd._upgrades
    ):
        return
    what = "is replaced at the times of a plan (replace_at), which ends"
    whose = "is replaced at the times of its plan (replace_at)"
    places = "which place its replacements"
    if node in rbd._upgrades:
        what = "is upgraded at a time"
        whose = "is upgraded at the time of its upgrade (at)"
        places = "which places it"
    if state.stationary:
        raise ValueError(
            f"Component {node!r} {what}, so it has no long-run state: give "
            "its age now (NodeState(age=...)), or leave it out (new)."
        )
    if state.since_scheduled is not None:
        raise ValueError(
            f"Component {node!r} {whose}, counted from now, {places}: "
            "leave its since_scheduled out."
        )


def _check_moved(rbd, node, state) -> None:
    """Refuse a planned replacement moved (a state's ``due_in``) for a
    component that has none at an age or on block dates of its own, or
    whose dates are counted another way."""
    if state.due_in is None:
        return
    schedule = rbd._preventive.get(node)
    if schedule is None or schedule.policy not in ("age", "block"):
        raise ValueError(
            f"Component {node!r} is not replaced at an age or on block "
            "dates, whose next planned replacement a due_in moves: leave "
            "it out."
        )
    if schedule.times is not None or schedule.shutdown is not None:
        raise ValueError(
            f"Component {node!r} is replaced at given times or at a "
            "shutdown, counted from now: give those times as they now are, "
            "and no due_in."
        )
    for has, why in (
        (node in rbd._upgrades, "is upgraded at a time"),
        (schedule.clock is not None, "is on a duty plan that changes"),
        (node in rbd._imperfect, "is repaired imperfectly"),
        (node in rbd._restoring, "is restored partly by its maintenance"),
    ):
        if has:
            raise NotImplementedError(
                f"Component {node!r} {why}, and a planned replacement of "
                "its moved (due_in) is not followed with that: leave the "
                "due_in out."
            )
    if schedule.policy == "age" and not (
        state.alive and np.ndim(state.due_in) == 0
    ):
        raise ValueError(
            f"Component {node!r} is replaced at an age, so only the unit in "
            "service now has a planned replacement to move: give due_in one "
            "time, and none for a component that is down (got "
            f"{state.due_in!r})."
        )


def _require_block_models(rbd, node) -> None:
    """Raise unless the exact block-replacement values cover the
    component's models (the checks ``block_cycle`` makes first); replaced
    on condition by its level, those of ``_level_replacement``."""
    from ._level_replacement import check_models

    component = rbd.components[node]
    schedule = rbd._preventive[node]
    if schedule.level is not None:
        check_models(
            component.reliability,
            component.time_to_replace,
            schedule.duration,
            schedule.level,
            schedule.interval,
            node,
        )
        return
    repair = component.time_to_replace
    live_units(component.reliability, repair, node, schedule.interval)
    _Duration(schedule.duration, "replacement", node)


def _require_calendars(rbd) -> None:
    """Raise if the exact long-run values cannot average over the
    components' calendars (block replacement and inspection): a nested
    RBD's calendar with another here, intervals with no common period,
    or one repeating too often in it (before any computation)."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    nested = [
        node
        for node, c in rbd.components.items()
        if isinstance(c, RepairableRBD) and _long_run._has_calendar(c)
    ]
    blocks = _long_run._block_nodes(rbd)
    if nested and len(nested) + len(rbd._inspection) + len(blocks) > 1:
        raise NotImplementedError(
            f"Node(s) {sorted(nested, key=str)} are RBDs with hidden "
            "failures or block replacement, and other nodes' inspections "
            "or block replacements here fall at the same times: "
            "estimate the long-run values by simulation, with "
            "availability() or cost()."
        )
    intervals = {rbd._preventive[node].interval for node in blocks}
    intervals |= {rbd._inspection[node].interval for node in rbd._inspection}
    _shutdowns.require_exact(rbd)
    intervals |= {shut.period for shut in _shutdowns.timed(rbd)}
    if not intervals:
        return
    period = _common_period(intervals)
    if any(
        round(period / interval) > MOST_INTERVALS for interval in intervals
    ):
        if blocks:
            raise NotImplementedError(
                f"The block-replacement and inspection intervals "
                f"{sorted(intervals)} repeat together only after too many "
                "intervals to average over: estimate the long-run values "
                "by simulation, with availability() or cost()."
            )
        raise NotImplementedError(
            f"The inspection intervals {sorted(intervals)} repeat "
            "together only after too many inspections to average "
            "over: estimate the long-run values by simulation, with "
            "availability() or cost()."
        )


def _instant_tests(rbd, node) -> bool:
    """Whether a component with hidden failures is tested, and
    repaired, in no time."""
    return (
        rbd._inspection[node].duration is None
        and model_mean(rbd.components[node].time_to_replace) == 0.0
    )


def _tested_kind(rbd, node) -> str:
    """How a component with hidden failures' values are worked out:
    ``"closed"``, closed forms, for a constant failure rate and tests
    and repair in no time; ``"life"``, summed over the test intervals
    (``TestedLife``, #144), for any other life with those and tests
    that find every failure, whose units all fail in the end; and
    ``"unit"``, its renewal cycle followed test by test on a grid
    (``TestedUnit``, #159), for tests or repairs that take time, tests that
    can miss a failure of a life that is not exponential, or a life that
    some units have no end to."""
    instant = _instant_tests(rbd, node)
    if instant and _constant_rate(rbd.components[node].reliability):
        return "closed"
    if (
        instant
        and not rbd._inspection[node].partial
        and shares(rbd.components[node].reliability)[2] == 0.0
    ):
        return "life"
    return "unit"


def _require_tested_exact(rbd, node, window: bool = False) -> None:
    """Raise unless a component with hidden failures has exact or
    numerical values (long-run, or over a ``window``): with tests and
    repair in no time, any life that ends (#144; over a window, or does
    not) but a fixed time; with tests or
    repairs that take time, tests that can miss a failure, or units that
    never fail, a surpyval parametric life with a density or a mixture of
    them, and repair and test times that end, the tests within the interval
    (#159)."""
    kind = _tested_kind(rbd, node)
    component = rbd.components[node]
    if kind == "life":
        check_life(component.reliability, node, window)
    if kind != "unit":
        return
    inspection = rbd._inspection[node]
    check_tested(
        component.reliability,
        component.time_to_replace,
        inspection.duration,
        inspection.interval,
        node,
    )


def _require_tested_settle(rbd) -> None:
    """Raise unless every tested component has a long run (see
    ``_require_tested_exact``), for what looks ahead with no end."""
    for node in rbd._inspection:
        _require_tested_exact(rbd, node)


def _inspected_rate(rbd, node) -> Tuple[float, float]:
    """The constant failure rate and the inspection interval of a
    component with hidden failures, for the closed forms of an
    exponential life tested and repaired in no time (see
    ``_tested_life`` and ``_tested_unit`` for the others)."""
    _require_tested_exact(rbd, node)
    if _tested_kind(rbd, node) != "closed":
        raise NotImplementedError(
            f"Component {node!r} has hidden failures, and a life that is "
            "not exponential or tests or repairs that take time, which "
            "this does not take: estimate it by simulation, with "
            "availability() or cost()."
        )
    rate = _constant_rate(rbd.components[node].reliability)
    assert rate is not None
    return rate, rbd._inspection[node].interval


def _tested_life(rbd, node, horizon=math.inf) -> Optional[TestedLife]:
    """For a component with hidden failures, a life other than
    exponential, and tests and repair in no time that find every
    failure, its long run under its tests (see ``_hidden_life``),
    worked out once; None for any other (see ``_tested_kind``). Over a
    window to a ``horizon``, no further than its tests by then."""
    _require_tested_exact(rbd, node, window=math.isfinite(horizon))
    if _tested_kind(rbd, node) != "life":
        return None
    component = rbd.components[node]
    interval = float(rbd._inspection[node].interval)
    cache = rbd._cache.kept("tested_lives")
    # (By powers of two, for windows of about a length to share.)
    tests = float(np.exp2(np.ceil(np.log2(horizon / interval + 2.0))))
    key = (node, id(component.reliability), interval, tests)
    if key not in cache:
        cache[key] = TestedLife(component.reliability, interval, tests)
    return cache[key]


def _tested_unit(rbd, node, any_kind: bool = False) -> Optional[TestedUnit]:
    """For a component with hidden failures whose tests or repairs
    take time, or whose tests can miss a failure of a life that is not
    exponential, its values under its tests (see ``_hidden_tests``),
    worked out once; None for any other (see ``_tested_kind``), but
    with ``any_kind``, for its spares (whose tests the caller has
    checked)."""
    if not any_kind:
        if _tested_kind(rbd, node) != "unit":
            return None
        _require_tested_exact(rbd, node)
    component = rbd.components[node]
    inspection = rbd._inspection[node]
    cache = rbd._cache.kept("tested_units")
    key = (
        node,
        id(component.reliability),
        id(component.time_to_replace),
        id(inspection.duration),
        float(inspection.interval),
        float(inspection.coverage),
        inspection.per_full_test,
        inspection.offset,
    )
    if key not in cache:
        cache[key] = TestedUnit(
            component.reliability,
            component.time_to_replace,
            inspection.duration,
            inspection.interval,
            inspection.coverage,
            inspection.per_full_test,
            node,
            _constant_rate(component.reliability),
            inspection.offset or None,
        )
    return cache[key]


def _unit_phase(rbd, node, times: np.ndarray) -> np.ndarray:
    """The time since a tested component's last full test at each of
    ``times`` on its calendar (its full tests at its offset and every
    full test's interval from it): where its long run's profile is
    read (see ``TestedLongRun``)."""
    inspection = rbd._inspection[node]
    position = times - inspection.offset if inspection.offset else times
    period = inspection.period
    return position - period * np.floor(position / period)


def _tested_rate(rbd, node) -> float:
    """How fast a tested component's long-run availability falls
    between tests: its failure rate, or for any other life the rate of
    its profile's mean decay (see ``TestedLife.rate``), or its failures
    per unit of up time (``TestedLongRun.rate``), for the long-run
    grid's spacing."""
    unit = _tested_unit(rbd, node)
    if unit is not None:
        return unit.long_run.rate
    life = _tested_life(rbd, node)
    return _inspected_rate(rbd, node)[0] if life is None else life.rate


def _tested_phase(rbd, node, times: np.ndarray) -> np.ndarray:
    """The time since a tested component's last test at each of
    ``times`` on its calendar (its tests at its offset and every
    interval from it)."""
    inspection = rbd._inspection[node]
    position = times - inspection.offset if inspection.offset else times
    interval = inspection.interval
    return position - interval * np.floor(position / interval)


def _tested_failed(
    rbd, node, middle: np.ndarray, apart: np.ndarray
) -> np.ndarray:
    """A tested component's long-run failures since the last test before the
    ``middle`` of each cell of the long run's calendar, by each of the times
    ``apart`` from it (a row each, from the cell's start to its end), for a
    life that is not exponential."""
    interval = rbd._inspection[node].interval
    since = _tested_phase(rbd, node, middle)[:, None] + apart
    # A cell that starts or ends within a rounding of a test, or of when a
    # unit renewed at one starts to fail, does so at it: units may fail from
    # then at a rate with no bound, so that enough do within a rounding to
    # show.
    rounded = 4.0 * np.finfo(float).eps * interval
    near = np.maximum(0.5 * _long_run.APART * middle, rounded)
    starts = life_edges(rbd.components[node].reliability)
    within = np.mod([] if starts is None else starts, interval)
    for end in 0, -1:
        for at in 0.0, interval, *within:
            close = np.abs(since[:, end] - at) < near
            since[:, end] = np.where(close, at, since[:, end])
    unit = _tested_unit(rbd, node)
    if unit is not None:
        return unit.long_run.failed(_unit_phase(rbd, node, middle), since)
    life = _tested_life(rbd, node)
    assert life is not None  # an exponential life has its rate
    return life.failed(since)
