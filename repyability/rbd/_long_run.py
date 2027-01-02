"""A ``RepairableRBD``'s long-run values: each component's availability
and failure frequency in the long run, exact or numerical (renewal
cycles, block replacement's calendar grid, tested units' cycles), and
the system's (``mean_availability``, ``system_failure_frequency``,
``mean_time_between_failures``, ``mean_up_time``, ``mean_down_time``,
``node_availability``). The methods of ``RepairableRBD`` of those names
call these.
"""

import functools
import math
from functools import partial
from typing import (
    Any,
    Collection,
    Dict,
    Hashable,
    List,
    NamedTuple,
    NoReturn,
    Optional,
    Tuple,
)

import numpy as np

from repyability.non_repairable import NonRepairable
from repyability.rbd import (
    _ccf_groups,
    _crews,
    _in_step,
    _repair_delay,
    _requirements,
    _shutdowns,
    _standby_chain,
    _tied_chain,
)
from repyability.rbd._block_replacement import (
    BlockCycle,
    block_cycle,
)
from repyability.rbd._common import (
    _common_period,
    _constant_rate,
)
from repyability.rbd._condition_replacement import (
    condition_cycle,
)
from repyability.rbd._events import (
    _Inspection,
    _Preventive,
)
from repyability.rbd._level_replacement import level_model
from repyability.rbd._measures import life_edges
from repyability.rbd._model_utils import (
    has_density,
    model_mean,
)
from repyability.rbd._point_availability import Atoms, BlockCurve
from repyability.rbd.results import ReplacementCycle
from repyability.rbd.routes import AnalysisRoute
from repyability.utils.checks import (
    structure_method,
)

#: How the values of a component with hidden failures whose tests or
#: repairs take time, or whose tests can miss a failure of a life that is
#: not exponential, are found (#159).
_TESTED_CYCLE = (
    "hidden failures with tests or repairs that take time, tests that miss, "
    "or units that never fail: the cycle from one test that finds a failure "
    "to the next, followed test by test on a grid"
)


def _failed_by(component: NonRepairable, age: float) -> float:
    """The probability that a component's unit fails before ``age``: from
    its model's own ``ff``, which keeps a small one's precision."""
    return float(np.ravel(component.reliability.ff(age))[0])


def _log_kept(rate: float, inspection: "_Inspection") -> float:
    """``log(rho)``, ``rho = 1 - (1 - c) (1 - exp(-rate * interval))``: the
    chance that a unit with hidden failures, up after a test, is up after
    the next one or had its failure found by it (a coverage ``c``)."""
    missed = (1.0 - inspection.coverage) * -math.expm1(
        -rate * inspection.interval
    )
    return math.log1p(-missed)


def _tests_in(inspection: "_Inspection", period: float) -> list:
    """The times of an inspection's tests in ``[0, period)`` that are not
    multiples of its interval (those of a schedule with an offset), on a
    calendar that repeats every ``period``."""
    if not inspection.offset:
        return []
    count = int(round(period / inspection.interval))
    times = inspection.offset + inspection.interval * np.arange(count)
    return list(np.where(times >= period, times - period, times))


def mean_unavailability(
    rbd,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    method: str,
) -> float:
    """See ``RepairableRBD.mean_unavailability``."""
    _shutdowns.require_exact(rbd)
    method = structure_method(method)
    working_nodes, broken_nodes = rbd._held_nodes(working_nodes, broken_nodes)
    if _ccf_groups._own_chains(rbd):
        # Each group conditioned on within its module (#218).
        _, weights, inputs = _ccf_groups._ccf_long_run(
            rbd, working_nodes, broken_nodes
        )
        return float(
            weights @ _ccf_groups._ccf_tabled(rbd, *inputs).system()[1]
        )
    availability, unavailability, weights = _long_run_unavailabilities(
        rbd, working_nodes, broken_nodes
    )
    system = rbd._system_unreliability(availability, unavailability)
    return float(weights @ system)


def _node_long_run(rbd, node) -> Tuple[str, str]:
    """How a component's long-run values are found: the route, and a
    phrase saying how (the message it raises, if refused)."""
    from repyability.rbd import routes as r
    from repyability.rbd.repairable_rbd import RepairableRBD

    component = rbd.components[node]
    if isinstance(component, RepairableRBD):
        inner = _long_run_route(component)
        if inner.route == r.REFUSED:
            return r.REFUSED, inner.reason
        return (
            inner.route,
            f"a nested RBD's long-run values, {inner.route}",
        )
    tied = _tied_chain.group_of(rbd, node) is not None
    if tied and rbd._crews_couple():
        # (Refused, if it is, with the whole chain: _crew_chain_route.)
        return (
            r.NUMERICAL if _crews._wears(rbd) else r.EXACT
        ), "the long run of the repair crews' Markov chain"
    for check in (
        partial(_requirements._require_perfect_repair, rbd),
        partial(_requirements._require_a_long_run, rbd),
        partial(_shocked, rbd),
    ):
        message = r.refusal(partial(check, node))
        if message:
            return r.REFUSED, message
    for group in rbd._joint_groups:
        if node in group.members and _tied_chain.built_here(rbd, group):
            return (
                r.NUMERICAL if _tied_chain.wears(rbd, group) else r.EXACT
            ), f"the long run of {_tied_chain.how(rbd, group)}"
    if node in rbd._upgrades:
        # Another life from a time: no long run of its own (the
        # long-run methods ask the diagram after its upgrades).
        return r.REFUSED, str(
            r.refusal(partial(_requirements._require_no_plans, rbd))
        )
    rbd = _shocked(rbd, node)
    if node in rbd._imperfect:
        # Passed _require_perfect_repair: replaced, a renewal cycle (#402),
        # or of an age that settles.
        cycle = _requirements._minimal_cycle_model(rbd, node)
        imperfect = rbd._imperfect[node]
        if imperfect.q < 1.0 and imperfect.kijima == "kijima1":
            return (
                r.NUMERICAL,
                "its replacement cycle with Kijima I repairs: its failures "
                "a chain in the time it has run, one step a failure, on a "
                "grid",
            )
        if imperfect.q < 1.0:
            how = (
                "Kijima II repairs: the ages it fails at, a chain of one "
                "step a failure"
            )
            if cycle.route == r.EXACT:
                return r.EXACT, how + ", in closed form for a Weibull life"
            return r.NUMERICAL, how + ", on a grid"
        how = (
            "its replacement cycle with minimal repairs: the failures "
            "of a Poisson process in its operating age"
        )
        if cycle.route == r.EXACT:
            return r.EXACT, how + ", in closed form"
        return r.NUMERICAL, how + ", its operating time by quadrature"
    if node in rbd._standby:
        if not r.refusal(
            partial(functools.partial(_standby_rates, rbd), node)
        ):
            if rbd._standby[node].key == "markov":
                return r.EXACT, "the long-run distribution of its Markov chain"
            return r.EXACT, f"the Markov chain of {rbd._standby[node].what}"
        message = r.refusal(
            partial(functools.partial(_require_standby_long_run, rbd), node)
        )
        if message:
            return r.REFUSED, message
        if _standby_in_stages(rbd, node):
            return r.NUMERICAL, _IN_STAGES
        if rbd._standby[node].dormancy_factor != 0.0:
            if _standby_crews(rbd) != 1:
                return (
                    r.NUMERICAL,
                    "the Markov renewal process of a warm standby pair "
                    "with both units repaired at once, on grids of its "
                    "operating unit's used life and of a repair's time "
                    "left",
                )
            return (
                r.NUMERICAL,
                "the Markov renewal process of a warm standby pair with "
                "one repair at a time, on a grid of its operating unit's "
                "used life",
            )
        if _standby_crews(rbd) == 1:
            return (
                r.NUMERICAL,
                "the regeneration cycle of a cold standby pair with one "
                "repair at a time, by quadrature",
            )
        return (
            r.NUMERICAL,
            "the Markov renewal process of a cold standby pair with both "
            "units repaired at once, on a grid of the other unit's "
            "elapsed repair",
        )
    if node in rbd._inspection:
        message = r.refusal(
            partial(_requirements._require_tested_exact, rbd, node)
        )
        if message:
            return r.REFUSED, message
        kind = _requirements._tested_kind(rbd, node)
        if kind == "unit":
            return r.NUMERICAL, _TESTED_CYCLE
        if kind == "life":
            return (
                r.NUMERICAL,
                "hidden failures, renewed at the tests, summed over the "
                "test intervals",
            )
        return r.EXACT, "hidden failures at a constant rate"
    schedule = rbd._preventive.get(node)
    if schedule is None:
        message = r.refusal(component.mean_availability)
        if message:
            return r.REFUSED, message
        life, how = r.mean_route(component.reliability)
        if life == r.EXACT:
            return r.EXACT, "its mean life and mean repair time"
        return life, f"its mean life, {how}"
    message = r.refusal(
        partial(_requirements._require_no_opportunities, rbd, node)
    )
    if message:
        return r.REFUSED, message
    life, how = r.model_route(component.reliability)
    if life == r.REFUSED:
        return life, how
    if schedule.policy in ("block", "condition"):
        message = r.refusal(
            partial(_requirements._require_block_models, rbd, node)
        )
        if not message and (
            schedule.plan is not None
            or schedule.shuts is not None
            or schedule.upgrade_at is not None
        ):
            message = r.refusal(partial(_requirements._require_no_plans, rbd))
        if message:
            return r.REFUSED, message
        if schedule.level is not None:
            return (
                r.NUMERICAL,
                "replacement on condition by level: its levels at the "
                "inspections, followed from new on a grid of levels until "
                "they repeat",
            )
        if schedule.older_than is not None:
            return (
                r.NUMERICAL,
                "replacement at a shutdown once older than older_than: its "
                "renewal cycle, followed from one shut to the next on a "
                "grid, the units kept by age",
            )
        if schedule.policy == "condition":
            return (
                r.NUMERICAL,
                "replacement on condition: its renewal cycle, followed "
                "from one inspection to the next on a grid",
            )
        return (
            r.NUMERICAL,
            "block replacement: its renewal cycle, solved on a grid",
        )
    if life == r.SIMULATED:
        return life, f"age replacement of a life from {how}"
    if node in rbd._restoring:
        return (
            r.NUMERICAL,
            "tasks at an age that restore it partly: its phases from one "
            "to the next, each from a known virtual age, by quadrature",
        )
    return r.NUMERICAL, "age replacement: its mean up time, by quadrature"


def _shocked(rbd, node):
    """The diagram a component's long-run values are worked out on: for a
    member of a ``Shocks`` group, a view in which it fails as it does in
    the group (see ``_own_failures``), else ``rbd``; raise for a member
    whose failures have no exact form there."""
    return _requirements._own_failures(
        rbd,
        node,
        "estimate its availability by simulation, with availability() "
        "(the run's node_uptime and node_downtime).",
    )


def _long_run_nodes(rbd) -> Dict[Any, Tuple[str, str]]:
    """Each component's long-run route (see ``_node_long_run``)."""
    return {node: _node_long_run(rbd, node) for node in rbd.components}


def _long_run_route(rbd, groups: bool = True) -> "AnalysisRoute":
    """How the exact long-run values are found (see
    ``analysis_routes``); without ``groups``, the components' own, as
    ``node_availability`` gives them (the common-cause groups change
    only which are down together)."""
    from repyability.rbd import routes as r

    shut = r.refusal(partial(_shutdowns.require_exact, rbd))
    if shut:
        return r.refused(shut)
    if rbd._crews_couple():
        # (Their chain takes the common-cause groups in, or refuses.)
        return _crew_chain_route(rbd)
    chains = (
        r.refusal(partial(_ccf_groups._require_ccf_long_run, rbd))
        if groups
        else None
    )
    if chains:
        return r.refused(chains)
    calendars = r.refusal(partial(_requirements._require_calendars, rbd))
    if calendars:
        return r.refused(calendars)
    nodes = _long_run_nodes(rbd)
    refusals = {
        n: how for n, (route, how) in nodes.items() if route == r.REFUSED
    }
    if refusals:
        return r.refused(next(iter(refusals.values())), tuple(refusals))
    return r.with_nodes(
        r.EXACT,
        "The structure function over the components' long-run "
        "availabilities, exactly"
        + (
            ", and over each common-cause group's members' joint states "
            "(a Markov chain"
            + (
                "; its members' tests and repairs of a general length "
                "followed on pieces of the time since each test, each at "
                "constant rates"
                if _ccf_groups._timings_vary(rbd)
                else ""
            )
            + (
                "; how far each life and each repair has gone with them, "
                "where these are not exponential and no test finds a failure"
                if any(
                    _tied_chain.built_here(rbd, group)
                    for group in rbd.ccf_groups
                )
                else ""
            )
            + ")."
            if rbd.ccf_groups and groups
            else "."
        )
        + (
            _tied_chain.jointly(rbd) + "."
            if rbd._tied_groups and groups
            else ""
        )
        + (_shutdowns.HELD if _shutdowns.timed(rbd) else ""),
        nodes,
        "long-run values",
    )


def _crew_chain_route(rbd) -> "AnalysisRoute":
    """How the exact long-run values are found with limited repair
    crews: from their Markov chain, and nested RBDs' own values."""
    from repyability.rbd import routes as r
    from repyability.rbd.repairable_rbd import RepairableRBD

    chain = r.refusal(partial(_crews._require_crew_chain, rbd))
    if chain:
        return r.refused(chain)
    nested = {
        node: _node_long_run(rbd, node)
        for node, component in rbd.components.items()
        if isinstance(component, RepairableRBD)
    }
    refusals = {
        n: how for n, (route, how) in nested.items() if route == r.REFUSED
    }
    if refusals:
        return r.refused(next(iter(refusals.values())), tuple(refusals))
    wears, left_out = _crews._wears(rbd), _crews.left_out(rbd)
    return r.with_nodes(
        r.NUMERICAL if wears or left_out else r.EXACT,
        (
            "The long-run distribution of the components' states and the "
            f"repair queue, {_crews.WEARING}, and the system's values "
            "averaged over them."
            if wears
            else "The long-run distribution of the Markov chain of the "
            "components' states and the repair queue"
            + ("" if left_out else ", solved exactly")
            + ", and the system's values averaged over its states."
            + left_out
        )
        + (
            " A common-cause group's shared causes strike in the chain: "
            "the members up fail at once and join the queue in the "
            "diagram's order."
            if rbd.ccf_groups
            else ""
        )
        + (
            " A component whose life others change (dependencies) has its "
            "rate in each state."
            if rbd._tied_groups
            else ""
        ),
        nested,
        "long-run values",
    )


def mean_availability(
    rbd,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    method: str,
) -> float:
    """See ``RepairableRBD.mean_availability``."""
    _shutdowns.require_exact(rbd)
    # Good reference on the Availability of a system
    # https://www.diva-portal.org/smash/get/diva2:986067/FULLTEXT01.pdf
    working_nodes, broken_nodes = rbd._held_nodes(working_nodes, broken_nodes)

    if _ccf_groups._own_chains(rbd):
        # Each group conditioned on within its module (#218).
        method = structure_method(method)
        _, weights, inputs = _ccf_groups._ccf_long_run(
            rbd, working_nodes, broken_nodes
        )
        up, down = _ccf_groups._ccf_tabled(rbd, *inputs).system()
        return float(weights @ (up if method == "p" else 1.0 - down))
    # Over one period of the inspection schedules, if any (see
    # _long_run_grid), or over the states of the repair crews' Markov
    # chain; otherwise at one point, as the node availabilities are
    # constant.
    availability, weights = _long_run_probabilities(
        rbd, working_nodes, broken_nodes
    )
    system = rbd.system_probability(availability, method=method)
    return float(weights @ system)


def node_availability(rbd) -> dict[Hashable, float]:
    """See ``RepairableRBD.node_availability``. A node a shutdown holds
    off line is down inside its windows: averaged over the long run's
    grid, which has their edges."""
    _shutdowns.require_exact(rbd)
    out = {node: _node_availability(rbd, node) for node in rbd.components}
    held = _shutdowns.held_nodes(rbd)
    if held:
        times, weights = _long_run_grid(rbd)
        values = _availabilities_at(rbd, times)
        for node in held:
            out[node] = float(weights @ values[node])
    return out


def _require_not_upgraded(rbd, node) -> None:
    """Raise for an upgraded component: it has no long run of its own
    (see ``after_upgrades``)."""
    if node in rbd._upgrades:
        _requirements._require_no_plans(rbd)


def _node_availability(rbd, node) -> float:
    """A component's long-run availability (see ``node_availability``):
    with limited repair crews, its long-run probability of being up in
    their Markov chain, or a nested RBD's own, as it has crews of its
    own."""
    _require_not_upgraded(rbd, node)
    _requirements._require_perfect_repair(rbd, node)
    _requirements._require_a_long_run(rbd, node)
    if rbd._crews_couple():
        chain = _crews._crew_chain(rbd)
        if node in chain.nodes:
            return chain.availability(node)
        return float(rbd.components[node].mean_availability())
    rbd = _shocked(rbd, node)
    if node in rbd._imperfect:
        terms = _minimal_cycle_terms(rbd, node)
        return _share(terms.up, terms.length)
    if node in rbd._standby:
        return _standby_long_run(rbd, node).availability
    if node in rbd._inspection:
        unit = _requirements._tested_unit(rbd, node)
        if unit is not None:
            return unit.long_run.availability
        life = _requirements._tested_life(rbd, node)
        if life is not None:
            return life.availability
        rate, interval = _requirements._inspected_rate(rbd, node)
        inspection = rbd._inspection[node]
        if inspection.partial:
            # Up with probability rho ** k * exp(-rate * u) (see
            # _tested_profile): averaged over a full test's cycle,
            # (1 - rho ** m) / ((1 - coverage) * rate * full_test).
            kept = _log_kept(rate, inspection)
            return float(
                -np.expm1(inspection.per_full_test * kept)
                / ((1.0 - inspection.coverage) * rate * inspection.period)
            )
        return float(-np.expm1(-rate * interval) / (rate * interval))
    schedule = rbd._preventive.get(node)
    if schedule is None:
        component = rbd.components[node]
        return float(np.atleast_1d(component.mean_availability())[0])
    up, cycle, _, _ = _maintenance_cycle(rbd, node, schedule)
    return _share(up, cycle)


def _node_unavailability(rbd, node) -> float:
    """A component's long-run unavailability, as ``_node_availability``
    gives its availability, but worked out in its own right (from a
    standby group's down states, or the mean down time over a cycle),
    so that a small one keeps its precision. For a component whose
    value is constant over the long-run grid, and while the crews do
    not couple the components (see ``_long_run_unavailabilities``)."""
    _requirements._require_perfect_repair(rbd, node)
    _requirements._require_a_long_run(rbd, node)
    rbd = _shocked(rbd, node)
    if node in rbd._imperfect:
        terms = _minimal_cycle_terms(rbd, node)
        return _share(terms.failed + terms.planned, terms.length)
    if node in rbd._standby:
        return _standby_long_run(rbd, node).unavailability
    component = rbd.components[node]
    schedule = rbd._preventive.get(node)
    if schedule is None:
        return float(np.atleast_1d(component.mean_unavailability())[0])
    # Down for each failure's repair (before the age, its probability from
    # the model's own ff), and for the maintenance.
    _, cycle, fails, survives = _maintenance_cycle(rbd, node, schedule)
    down = _spent(fails, component.time_to_replace) + _spent(
        survives, schedule.duration
    )
    return _share(down, cycle)


def _node_failed(rbd, node) -> float:
    """A component's long-run probability of having failed (in a repair,
    or failed unseen: down unplanned, see ``_unplanned``), for one whose
    value is constant over the long-run grid: all its unavailability,
    but under age replacement the share of its cycle in a repair after a
    failure (its maintenance, the rest, is planned); a nested RBD's own
    unplanned unavailability."""
    from repyability.rbd import _unplanned
    from repyability.rbd.repairable_rbd import RepairableRBD

    component = rbd.components[node]
    if isinstance(component, RepairableRBD):
        return _unplanned.long_run_split(component, set(), set())[1]
    if node in rbd._imperfect:
        _requirements._require_perfect_repair(rbd, node)
        terms = _minimal_cycle_terms(rbd, node)
        return _share(terms.failed, terms.length)
    schedule = rbd._preventive.get(node)
    if schedule is None or schedule.duration is None:
        return _node_unavailability(rbd, node)
    assert schedule.policy == "age", "a calendar's profile, not a constant"
    _, cycle, fails, _ = _maintenance_cycle(rbd, node, schedule)
    return _share(_spent(fails, component.time_to_replace), cycle)


def _failed_at(rbd, times: np.ndarray) -> dict:
    """Every node's long-run probability of having failed (see
    ``_node_failed``) at each of ``times`` (see ``_long_run_grid``), as
    ``_unavailabilities_at`` gives its unavailability, but not held off
    line by a shut (held, it is down for planned work), nor, for a
    component with hidden failures, off line for a test of it working, nor,
    for one replaced on a calendar, in a replacement (planned)."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    out = {node: np.zeros(len(times)) for node in rbd.in_or_out}
    blocks = set(_block_nodes(rbd))
    for node, component in rbd.components.items():
        tested = node in rbd._inspection
        unit = _requirements._tested_unit(rbd, node) if tested else None
        if unit is not None:
            out[node] = unit.long_run.failed_profile(
                _requirements._unit_phase(rbd, node, times)
            )
        elif tested:
            out[node] = _node_at(rbd, node, times)[1]
        elif node in blocks:
            out[node] = _block_profile(rbd, node, times, "failed")
        elif isinstance(component, RepairableRBD) or node in rbd._preventive:
            out[node] = np.full(len(times), _node_failed(rbd, node))
        else:
            out[node] = _node_at(rbd, node, times)[1]
    return out


def _block_nodes(rbd) -> list:
    """The components renewed on a calendar, whose long-run values vary
    with it: under block replacement, or replaced on condition at
    inspections (#145)."""
    return [
        node
        for node, schedule in rbd._preventive.items()
        if schedule.policy in ("block", "condition")
    ]


def _block_cycle(rbd, node) -> BlockCycle:
    """The renewal cycle of a component under block replacement (see
    ``_block_replacement``) or replaced on condition (see
    ``_condition_replacement``, or by its level: ``_level_replacement``,
    whose cycle is one inspection interval of the long run), computed
    once and kept. A unit its tasks restore only partly has none."""
    _requirements._require_served(rbd, node)
    component = rbd.components[node]
    schedule = rbd._preventive[node]
    if (
        schedule.plan is not None
        or schedule.shuts is not None
        or schedule.upgrade_at is not None
    ):
        _requirements._require_no_plans(rbd)
    if schedule.level is not None:
        return level_model(rbd, node).cycle()
    cache = rbd._cache.kept("block_cycles")
    key = (
        node,
        id(component.reliability),
        id(component.time_to_replace),
        float(schedule.interval),
        id(schedule.duration),
        schedule.policy,
        schedule.threshold,
        schedule.older_than,
    )
    if key not in cache:
        if schedule.policy == "condition":
            cache[key] = condition_cycle(
                component.reliability,
                component.time_to_replace,
                schedule.duration,
                schedule.interval,
                float(schedule.threshold),
                node,
                older_than=schedule.older_than,
            )
        else:
            cache[key] = block_cycle(
                component.reliability,
                component.time_to_replace,
                schedule.duration,
                schedule.interval,
                node,
            )
    return cache[key]


def _settled_curve(rbd, node) -> BlockCurve:
    """A component replaced on a calendar, in the long run, from one of its
    block times (or inspections) on, made once for each cycle and kept (with
    the cycle, whose identity it is kept by)."""
    cycle = _block_cycle(rbd, node)
    kept = rbd._cache.kept("settled_curves")
    if id(cycle) not in kept:
        kept[id(cycle)] = cycle, BlockCurve(cycle.settled)
    return kept[id(cycle)][1]


def _replaced_nodes_refusal(rbd, node) -> None:
    """Raise (``routes.Refused``) unless ``node`` is under block
    replacement or replaced on condition (see ``_block_nodes``): only
    such a component has a renewal cycle of fixed length."""
    from repyability.rbd.routes import Refused

    replaced = _block_nodes(rbd)
    if node in replaced:
        return
    if not replaced:
        raise Refused(
            "No component here is under block replacement or replaced on "
            "condition, so none has a replacement cycle: give a "
            "component a preventive schedule with policy 'block' or "
            "'condition'."
        )
    raise Refused(
        f"Component {node!r} is not under block replacement or replaced "
        "on condition, so it has no replacement cycle; the components "
        f"that are: {replaced}."
    )


def replacement_cycle(rbd, node) -> ReplacementCycle:
    """See ``RepairableRBD.replacement_cycle``."""
    _requirements._require_component(rbd, node, "replacement_cycle")
    _replaced_nodes_refusal(rbd, node)
    # The checks _node_long_run makes, in its order.
    _requirements._require_perfect_repair(rbd, node)
    _requirements._require_times(rbd, node)
    rbd = _shocked(rbd, node)
    _requirements._require_no_opportunities(rbd, node)
    _requirements._require_block_models(rbd, node)
    cycle = _block_cycle(rbd, node)
    return ReplacementCycle(
        up=float(cycle.up),
        length=float(cycle.length),
        failures=float(cycle.failures),
        phase=np.asarray(cycle.phase, dtype=float),
        availability=np.asarray(cycle.availability, dtype=float),
        failure_rate=np.asarray(cycle.failure_rate, dtype=float),
        before=float(cycle.before),
        after=float(cycle.after),
    )


def _replacement_cycle_route(rbd) -> AnalysisRoute:
    """How ``replacement_cycle`` is found for the first component under
    block replacement or replaced on condition (see ``analysis_routes``):
    as its long-run values are; refused when there is none."""
    from repyability.rbd import routes as r

    replaced = _block_nodes(rbd)
    if not replaced:
        return r.refused(
            r.refusal(partial(_replaced_nodes_refusal, rbd, None)) or ""
        )
    node = replaced[0]
    route, how = _node_long_run(rbd, node)
    if route == r.REFUSED:
        return r.refused(how, (node,))
    return AnalysisRoute(
        route,
        f"The renewal cycle of each component under block replacement or "
        f"replaced on condition ({node!r}: {how}).",
    )


def _has_calendar(rbd) -> bool:
    """Whether a component here, or in a nested RBD, is inspected or
    replaced on a calendar: its long-run availability then varies with
    the time of the schedule."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    return (
        bool(rbd._inspection)
        or bool(_block_nodes(rbd))
        or any(
            isinstance(c, RepairableRBD) and _has_calendar(c)
            for c in rbd.components.values()
        )
    )


def _unit_nodes(rbd) -> list:
    """The components with hidden failures whose values are worked out
    on a grid (see ``_tested_kind``)."""
    return [
        node
        for node in rbd._inspection
        if _requirements._tested_kind(rbd, node) == "unit"
    ]


#: The share of a time within which two times on the long run's calendar are
#: one.
APART = 1e-12


class _Cells(NamedTuple):
    """Cells over one ``period`` of what is done on a calendar, between
    ``edges``, on each of which everything is smooth, taken at as many
    Gauss-Legendre points as its ``order``."""

    edges: np.ndarray
    order: int
    period: float

    @classmethod
    def between(cls, edges: np.ndarray, order: int, period: float) -> "_Cells":
        """The cells between ``edges``, in any order: those within ``APART``
        of themselves are one, or a time between them could be one of them,
        where a density may have no bound."""
        edges = np.unique(edges)
        apart = np.diff(edges, prepend=-1.0) > APART * edges
        return cls(edges[apart], order, period)

    @property
    def middles(self) -> Tuple[np.ndarray, np.ndarray]:
        """Each cell's middle, and half its width."""
        a, b = self.edges[:-1], self.edges[1:]
        return 0.5 * (a + b), 0.5 * (b - a)

    def grid(self) -> Tuple[np.ndarray, np.ndarray]:
        """The points' times, a cell's together, and their weights, which
        sum to 1."""
        points, shares = np.polynomial.legendre.leggauss(self.order)
        middle, half = self.middles
        times = middle[:, None] + half[:, None] * points
        return times.ravel(), (half[:, None] * shares).ravel() / self.period


def _calendar_cells(rbd, blocks: list, units: Optional[list] = None) -> _Cells:
    """``_long_run_cells`` with components under block replacement, or
    tested on a grid (``units``): cells over one common period of the block
    and inspection intervals. The cells' edges are those of every
    block-replaced component's profile (its long-run availability over its
    interval, cell by cell), of every such tested component's (its grid's
    points across each test interval, and where its test's and its repair's
    CDFs bend), the block and inspection times, where the replacements that
    take time end, and enough points in between for an inspected component's
    availability to vary little across a cell; so each cell lies in one cell
    of every profile, and the mean over the cells is as exact as the
    profiles."""
    intervals = {rbd._preventive[node].interval for node in blocks}
    intervals |= {rbd._inspection[node].interval for node in rbd._inspection}
    # The shutdowns' windows, on their periods (see _shutdowns).
    intervals |= {shut.period for shut in _shutdowns.timed(rbd)}
    schedules = list(rbd._inspection.values())
    period = _common_period(intervals | {s.period for s in schedules})

    def too_long() -> NoReturn:
        raise NotImplementedError(
            f"The block-replacement and inspection intervals "
            f"{sorted(intervals)} repeat together only after too long a "
            "time to average over finely enough: estimate the long-run "
            "values by simulation, with availability() or cost()."
        )

    # The grid's size, before it is built: a common period of many
    # repeats of the profiles (near-equal intervals, say) would not fit
    # in memory.
    size = 0
    for node in blocks:
        phase = _block_cycle(rbd, node).phase
        size += int(round(period / phase[-1])) * len(phase)
    for node in units or ():
        unit = _requirements._tested_unit(rbd, node).long_run  # type: ignore
        size += int(round(period / unit.period)) * len(unit.edges())
    for node in rbd._inspection:
        interval = rbd._inspection[node].interval
        per_interval = np.ceil(
            256.0 * _requirements._tested_rate(rbd, node) * interval
        )
        size += int(per_interval) * int(round(period / interval))
    if size > 4_000_000:
        too_long()
    pieces = [np.array([0.0, period])]
    for interval in intervals:
        pieces.append(interval * np.arange(int(round(period / interval))))
    for schedule in schedules:
        pieces.append(np.array(sorted(_tests_in(schedule, period))))
    for node in blocks:
        curve = _settled_curve(rbd, node)
        repeats = int(round(period / curve.interval))
        # The grid's points, and where its replacements may end.
        within = np.union1d(curve.grid, curve.breaks(0.0, curve.interval))
        edges = (
            rbd._preventive[node].offset
            + curve.interval * np.arange(repeats)[:, None]
            + within[None, :]
        ).ravel()
        pieces.append(edges - period * np.floor(edges / period))
    pieces += _shutdowns.long_run_edges(rbd, period)
    for node in units or ():
        tested = _requirements._tested_unit(rbd, node)
        long_run = tested.long_run  # type: ignore
        repeats = int(round(period / long_run.period))
        edges = (
            rbd._inspection[node].offset
            + long_run.period * np.arange(repeats)[:, None]
            + long_run.edges()[None, :]
        ).ravel()
        pieces.append(edges - period * np.floor(edges / period))
    for node in rbd._inspection:
        rate = _requirements._tested_rate(rbd, node)
        interval = rbd._inspection[node].interval
        per_interval = int(np.ceil(256.0 * rate * interval))
        pieces.append(
            np.linspace(
                0.0,
                period,
                1 + per_interval * int(round(period / interval)),
            )
        )
        life = _requirements._tested_life(rbd, node)
        if life is not None:
            pieces.append(_closing_in(rbd._inspection[node], life, period))
    edges = np.concatenate(pieces)
    if len(edges) > 4_000_000:
        too_long()
    # Between its grid's points a profile bends with the repairs and the
    # replacements begun at exact times, as their distributions do (a test
    # of hours, say): three Gauss-Legendre points a cell, exact for the
    # profiles' linear grid values, and to the cell's sixth power for the
    # rest (two points, to its fourth, left a product of two units' repairs
    # 1e-8 off).
    return _Cells.between(edges, 3 if units or blocks else 1, period)


def _block_profile(rbd, node, times: np.ndarray, profile: str):
    """A component replaced on a calendar: its long-run ``unavailability`` at
    each of ``times``, as itself, its probability of being in a repair
    (``failed``) or its ``failure_rate``, but for the failures at exact times
    (at the times of ``_long_run_cells``, three to a cell)."""
    curve = _settled_curve(rbd, node)
    # On a shutdown's calendar, its interval starts at the shut's offset.
    times = times - rbd._preventive[node].offset
    phase = times - curve.interval * np.floor(times / curve.interval)
    if profile == "failed":
        return curve.failed_at(phase)
    if profile == "unavailability":
        return curve.down_at(phase)
    # The slope at a cell's three points of the quartic through the expected
    # failures by each of them and by its ends: units replaced at one time,
    # say, fail in the first cell after it at a rate that starts from 0.
    points, _ = np.polynomial.legendre.leggauss(3)
    ends = np.array([-1.0, *points, 1.0])
    powers = np.arange(5)
    slopes = powers * points[:, None] ** np.maximum(powers - 1, 0)
    slopes = slopes @ np.linalg.inv(ends[:, None] ** powers)
    cells = phase.reshape(-1, 3)
    half = (cells[:, 2:] - cells[:, :1]) / (points[2] - points[0])
    at = cells[:, 1:2] + half * ends
    counts = curve.gradual_failures(at.ravel()).reshape(at.shape)
    return (counts @ slopes.T / half).ravel()


class _OnCalendar:
    """A node in its long run, as its events at exact times are counted
    with the other nodes' (see ``_exact_terms``): its probabilities of
    being up and down at each time on its calendar, and its events there: a
    replacement at a block time that takes time, a test that takes time,
    and a unit put in dead on arrival, by a replacement or a test in no time
    or at a fixed time after one."""

    settle, period = 0.0, None

    def __init__(self, rbd, node):
        self.rbd, self.node = rbd, node

    def at(self, x: np.ndarray) -> np.ndarray:
        return _node_at(self.rbd, self.node, x)[0]

    def down_at(self, x: np.ndarray) -> np.ndarray:
        return _node_at(self.rbd, self.node, x)[1]

    def atoms(self, stop: float) -> Atoms:
        rbd, node = self.rbd, self.node
        if node in _block_nodes(rbd):
            replaced = rbd._preventive[node]
            own = _settled_curve(rbd, node).atoms(replaced.interval)
            happens = (own.planned > 0.0) | (own.arriving > 0.0)
            begins = _each(replaced.offset, replaced.interval, stop)
            times = np.add.outer(begins, own.times[happens]).ravel()
            each = (np.tile(of[happens], len(begins)) for of in own[1:])
            return Atoms(times, *each)
        schedule: Any = rbd._inspection.get(node)
        if schedule is None:
            return Atoms.none()
        planned, arriving = np.zeros(1), [(0.0, 0.0)]
        off_line = planned
        unit = _requirements._tested_unit(rbd, node)
        life = _requirements._tested_life(rbd, node)
        if unit is not None:
            arriving = unit.long_run.arrivals()
            planned, off_line = unit.long_run.stopped, unit.long_run.off_line
        elif life is not None:
            arriving = [(0.0, life.arriving)]
        parts = [Atoms.none()]
        if planned.any():
            times = _each(schedule.offset, schedule.interval, stop)
            place = np.arange(len(times)) % len(planned)
            stops, falls = planned[place], off_line[place]
            zero = np.zeros(len(times))
            parts.append(Atoms(times, zero, stops, zero, falls, zero))
        period = schedule.interval * len(planned)
        for at, dead in arriving:
            if dead > 0.0:
                times = _each(schedule.offset + at, period, stop)
                zero = np.zeros(len(times))
                parts.append(Atoms(times, zero, zero, zero, zero, zero + dead))
        return Atoms(*(np.concatenate(each) for each in zip(*parts)))


def _each(first: float, period: float, stop: float) -> np.ndarray:
    """The times ``first``, and every ``period`` after, before ``stop``."""
    return first + period * np.arange(
        max(math.ceil((stop - first) / period), 0)
    )


def _exact_terms(
    rbd, working_nodes, broken_nodes
) -> Tuple[List[Tuple[Any, float]], float]:
    """The system's long-run failures and planned outages per unit time at
    the exact times of its calendars (as ``_outage_terms`` gives them): a
    replacement at its block time or a test, where they take time, and a
    shutdown's start each take units that work off line, and a unit put in
    at a test may be dead on arrival. They are counted as over a window
    (``_windows._atom_groups``), over the second of two common periods of
    the calendars, so that each has what came before it."""
    from repyability.rbd import _windows

    left_out = {m for group in rbd._joint_groups for m in group.members}
    left_out |= set(working_nodes or ()) | set(broken_nodes or ())
    curves = _shutdowns.masked_curves(
        rbd,
        {
            node: _OnCalendar(rbd, node)
            for node in rbd.components
            if node not in left_out
        },
    )
    intervals = {rbd._preventive[n].interval for n in _block_nodes(rbd)}
    intervals |= {schedule.period for schedule in rbd._inspection.values()}
    intervals |= {shut.period for shut in _shutdowns.timed(rbd)}
    if not intervals:
        return [], 0.0
    period = _common_period(intervals)
    stop = (2.0 - 1e-9) * period
    held = set(working_nodes or ()), set(broken_nodes or ())
    groups = None
    if rbd._joint_groups:
        groups = _ccf_groups._settled_system(rbd, *held)
    instants = _windows._instants(rbd, curves, stop, groups)
    atoms = {node: curve.atoms(stop) for node, curve in curves.items()}
    jumps = _windows._atom_groups(
        rbd,
        curves,
        instants.joined(atoms),
        instants,
        *held,
        groups,
        causes=True,
    )
    counted = jumps.times > (1.0 - 1e-9) * period
    assert jumps.caused is not None
    terms = [
        (node, float(np.sum(values[counted])) / period)
        for node, values in jumps.caused.items()
        if values.any()
    ]
    return terms, float(np.sum(jumps.planned[counted])) / period


def _closing_in(inspection: "_Inspection", life, period: float) -> np.ndarray:
    """Times over ``period`` at and closing in on those at which a unit
    renewed at a test starts to fail: then (it may not age smoothly from
    it: a Weibull life's survival, say), or as its ``life`` (a
    ``TestedLife``) with an offset does. Its rate of failing may have no
    bound there."""
    interval = inspection.interval
    tests = inspection.offset + interval * np.arange(round(period / interval))
    edges = life_edges(life.model)
    after = np.append(0.0, [] if edges is None else edges)
    closing = np.append(0.0, interval * 2.0 ** -np.arange(48.0, 1.0, -1.0))
    times = tests[:, None, None] + after[:, None] + closing
    return np.mod(times, period).ravel()


def _long_run_grid(rbd) -> Tuple[np.ndarray, np.ndarray]:
    """The times, and their weights (which sum to 1), that the exact
    long-run values average over: the points of ``_long_run_cells``, or one
    time where nothing varies."""
    cells = _long_run_cells(rbd)
    if cells is None:
        return np.zeros(1), np.ones(1)
    return cells.grid()


def _tested_failures(
    rbd, node, cells: _Cells, availability, importance
) -> float:
    """The mean of ``importance`` over a tested component's failures in the
    long run, times how often it fails, from its ``availability`` and the
    ``importance`` at the points of ``cells``. An exponential life fails at
    its rate whenever it is up. For any other, the importance is integrated
    against the component's failures ``F`` and not their rate, which may
    have no bound where the life starts.

    Over a cell, the importance is the polynomial ``p`` through its values
    at the points, and the integral of ``p dF`` is ``p`` at the cell's end
    times the cell's failures, less the integral of ``p'`` times those so
    far. So an importance of 1 gives the failures themselves."""
    times, weights = cells.grid()
    importance = np.broadcast_to(importance, times.shape)
    rate = _requirements._constant_rate(rbd.components[node].reliability)
    if rate is not None:
        return float(weights @ (importance * (rate * availability)))
    points, shares = np.polynomial.legendre.leggauss(cells.order)
    middle, half = cells.middles
    apart = half[:, None] * np.concatenate(([-1.0], points, [1.0]))
    failed = _requirements._tested_failed(rbd, node, middle, apart)
    so_far = failed[:, 1:] - failed[:, :1]
    # The polynomials that are 1 at one point and 0 at the others, as
    # Legendre's: their values at the end, and their slopes at the points.
    legendre = np.polynomial.legendre
    by_order = np.arange(cells.order) + 0.5
    basis = by_order[:, None] * (
        legendre.legvander(points, cells.order - 1).T * shares
    )
    slopes = legendre.legval(points, legendre.legder(basis))
    p = importance.reshape(-1, cells.order)
    whole = (p @ basis.sum(axis=0)) * so_far[:, -1]
    within = ((p @ slopes) * so_far[:, :-1]) @ shares
    return float(np.sum(whole - within)) / cells.period


def _long_run_cells(rbd) -> Optional[_Cells]:
    """The cells that the exact long-run values are averaged over, or None
    where nothing varies.

    Components with hidden failures are up with a probability that falls
    between inspections and is restored at each one, and components
    inspected at the same times are down together, so the system's
    long-run values are averages over one period of the inspection
    schedules: by Gauss-Legendre quadrature between consecutive
    inspections, on pieces short enough (a failure rate times their
    length at most 1) for it to be exact to rounding. With no such
    components they are constant. A nested RBD with hidden failures
    enters through its own long-run values, which is exact only if
    nothing else varies with the inspections. With a component whose
    profile is on a grid (block-replaced, or tested with tests or repairs
    that take time: see ``_calendar_cells``), the grids' cells.
    """
    _shutdowns.require_exact(rbd)
    _requirements._require_no_shelves(rbd)
    _crews._require_unlimited_crews(rbd)
    _requirements._require_calendars(rbd)
    _in_step.warn(rbd)
    blocks = _block_nodes(rbd)
    units = _unit_nodes(rbd)
    shut = bool(_shutdowns.timed(rbd))
    if blocks or units or (shut and not rbd._inspection):
        return _calendar_cells(rbd, blocks, units)
    if not rbd._inspection:
        return None
    rates = {
        node: (
            _requirements._tested_rate(rbd, node),
            rbd._inspection[node].interval,
        )
        for node in rbd._inspection
    }
    intervals = {interval for _, interval in rates.values()}
    schedules = list(rbd._inspection.values())
    shut_periods = {shut.period for shut in _shutdowns.timed(rbd)}
    period = _common_period(
        intervals | {s.period for s in schedules} | shut_periods
    )
    breaks = {0.0, period}
    for interval in intervals:
        count = int(round(period / interval))
        breaks.update(k * interval for k in range(1, count))
    for schedule in schedules:
        breaks.update(_tests_in(schedule, period))
    for edges in _shutdowns.long_run_edges(rbd, period):
        breaks.update(float(e) for e in edges)
    fastest = max(rate for rate, _ in rates.values())
    cells = []
    for node, schedule in rbd._inspection.items():
        life = _requirements._tested_life(rbd, node)
        if life is None:
            continue
        count = int(round(period / schedule.interval))
        starts = schedule.offset + schedule.interval * np.arange(count)
        starts = np.where(starts >= period, starts - period, starts)
        # Where its life bends within an interval (a threshold, say).
        bends = (starts[:, None] + life.bends[None, :]).ravel()
        cells.append(np.mod(bends, period))
        cells.append(_closing_in(schedule, life, period))
    tests = np.array(sorted(breaks))
    for a, b in zip(tests[:-1], tests[1:]):
        cells.append(
            np.linspace(a, b, max(1, math.ceil((b - a) * fastest)) + 1)
        )
    return _Cells.between(np.concatenate(cells), 16, period)


def _tested_profile(
    rbd, node, times: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """A component with hidden failures: its probabilities of being up
    and down at each of ``times``, in the long run.

    Tested at ``offset`` and every ``interval`` after it, it is up with
    probability ``exp(-rate * u)``, ``u`` the time since its last test.
    A test that can miss a failure (a ``coverage`` ``c`` below 1) finds
    what it can: up just after the ``k``-th test since a full one with
    probability ``rho ** k``, where ``rho = 1 - (1 - c) * (1 -
    exp(-rate * interval))`` keeps the units that were up or whose
    failure it found; so up with probability ``rho ** k * exp(-rate *
    u)``. Down is worked out in its own right, by ``expm1``. Any other
    life's profile is its ``TestedLife``'s (#144), and with tests or
    repairs that take time, or tests that can miss a failure of a life
    that is not exponential, its ``TestedLongRun``'s (#159)."""
    unit = _requirements._tested_unit(rbd, node)
    if unit is not None:
        return unit.long_run.profile(
            _requirements._unit_phase(rbd, node, times)
        )
    life = _requirements._tested_life(rbd, node)
    if life is not None:
        return life.profile(_requirements._tested_phase(rbd, node, times))
    rate, interval = _requirements._inspected_rate(rbd, node)
    inspection = rbd._inspection[node]
    position = times - inspection.offset if inspection.offset else times
    if not inspection.partial:
        since = position - interval * np.floor(position / interval)
        return np.exp(-rate * since), -np.expm1(-rate * since)
    cycle = inspection.period
    within = position - cycle * np.floor(position / cycle)
    tests = np.clip(
        np.floor(within / interval), 0, inspection.per_full_test - 1
    )
    exponent = tests * _log_kept(rate, inspection) - rate * (
        within - tests * interval
    )
    return np.exp(exponent), -np.expm1(exponent)


def _states_at(rbd, times: np.ndarray) -> Tuple[dict, dict]:
    """Every node's availability and its unavailability at each of ``times``
    (see ``_long_run_grid`` and ``_node_at``). A node a shutdown holds off
    line is down inside its windows."""
    found = {node: _node_at(rbd, node, times) for node in rbd.components}
    up = {node: each[0] for node, each in found.items()}
    down = {node: each[1] for node, each in found.items()}
    for node in rbd.in_or_out:
        up[node], down[node] = np.ones(len(times)), np.zeros(len(times))
    return (
        _shutdowns.mask(rbd, up, times),
        _shutdowns.mask(rbd, down, times, down=True),
    )


def _availabilities_at(rbd, times: np.ndarray) -> dict:
    """The availabilities of ``_states_at``."""
    return _states_at(rbd, times)[0]


def _unavailabilities_at(rbd, times: np.ndarray) -> dict:
    """The unavailabilities of ``_states_at``."""
    return _states_at(rbd, times)[1]


def _node_at(rbd, node, times: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """A component's availability and its unavailability at each of ``times``
    in the long run, whether or not a shutdown holds it: those of its
    calendar for one tested or replaced on one, and constant for any other.
    The unavailability is worked out in its own right, so that a small one
    keeps its precision: ``1 - exp(-lambda * u)`` by ``expm1`` at a time
    ``u`` since a test, for a component with hidden failures; for one
    replaced on a calendar, the sum of the ways it is down (see
    ``BlockCurve.down_at``), which its availability is one less; and
    ``_node_unavailability`` for one whose value is constant."""
    if node in rbd._inspection:
        return _tested_profile(rbd, node, times)
    if node in _block_nodes(rbd):
        down = _block_profile(rbd, node, times, "unavailability")
        return 1.0 - down, down
    return (
        np.full(len(times), _node_availability(rbd, node)),
        np.full(len(times), _node_unavailability(rbd, node)),
    )


def _long_run_unavailabilities(
    rbd, working_nodes, broken_nodes, each: bool = False
) -> Tuple[dict, dict, np.ndarray]:
    """``_long_run_probabilities``, with every node's unavailability
    too (at each time of ``_long_run_grid``, or in each state of the
    repair crews' Markov chain), each worked out in its own right, so
    that the system's unavailability keeps a small one's precision.
    (``each`` of the chain's states is asked for: ``_crews._crew_chain``.)"""
    probabilities, failures, weights, _ = _long_run_points(
        rbd, working_nodes, broken_nodes, each
    )
    return probabilities, failures, weights


def _long_run_points(
    rbd, working_nodes, broken_nodes, each: bool = False
) -> Tuple[dict, dict, np.ndarray, Optional[np.ndarray]]:
    """``_long_run_unavailabilities``, and each point's time's position
    in ``_long_run_grid``, or None in the states of the repair crews'
    chain. (With components tied together by dependencies, a point is a
    time and a combination of their states.)"""
    if rbd._crews_couple():
        probabilities, weights = _crews._chain_probabilities(
            rbd, working_nodes, broken_nodes, each
        )
        forced = set(working_nodes or ()) | set(broken_nodes or ())
        chain = _crews._crew_chain(
            rbd, working_nodes or (), broken_nodes or (), each=each
        )
        # In each state a node in the chain, or held working or broken,
        # is up or down for certain: one less it is exact.
        failures = {node: 1.0 - value for node, value in probabilities.items()}
        for node, component in rbd.components.items():
            if node not in forced and node not in chain.nodes:
                failures[node] = np.full(
                    len(weights), float(component.mean_unavailability())
                )
        return probabilities, failures, weights, None
    times, weights = _long_run_grid(rbd)
    up, down = _states_at(rbd, times)
    probabilities = rbd._probabilities_with_overrides(
        up, working_nodes, broken_nodes
    )
    failures = rbd._failures_with_overrides(down, working_nodes, broken_nodes)
    # (Common-cause groups are conditioned on module by module, see
    # _ccf_tabled, by every method that would come here with them, and so
    # are the components that dependencies tie together, by every one but
    # pfd_breakdown.)
    assert not rbd.ccf_groups
    if rbd._tied_groups:
        _ccf_groups._require_free_groups(rbd, working_nodes, broken_nodes)
        points = _ccf_groups._with_ccf_groups(
            rbd,
            times,
            probabilities,
            failures,
            weights,
            what="pfd_breakdown()",
        )
        assert points[1] is not None  # as its failures were given
        return points[0], points[1], points[2], points[3]
    return probabilities, failures, weights, np.arange(len(times))


def _long_run_probabilities(
    rbd, working_nodes, broken_nodes
) -> Tuple[dict, np.ndarray]:
    """The node availabilities the long-run values are evaluated at
    (with the forced nodes held at 1 or 0), over the times of
    ``_long_run_grid``, and those times' weights; or, with limited
    repair crews, over the states of their Markov chain (see
    ``_chain_probabilities``). Each value is then a ratio of averages
    of system quantities."""
    if rbd._crews_couple():
        return _crews._chain_probabilities(rbd, working_nodes, broken_nodes)
    times, weights = _long_run_grid(rbd)
    probabilities = rbd._probabilities_with_overrides(
        _availabilities_at(rbd, times), working_nodes, broken_nodes
    )
    return probabilities, weights


def _group_repair(rbd, node):
    """How long a unit of a standby group is down once a crew takes it: its
    repair, and the crews' delay before it where that is a part of each."""
    repair = rbd.components[node].time_to_replace
    delay = _crews._delay_in_repair(rbd, node)
    if delay is None:
        return repair
    # Kept with the diagram, as what is worked out for a model is with it.
    return rbd._delayed_repairs.setdefault(
        node, _repair_delay.time_down(delay, repair)
    )


def _standby_rates(rbd, node) -> Tuple[float, float]:
    """A standby group's units' failure and repair rates, for its exact
    long-run values; raise if their lives and repair times are not
    exponential."""
    component = rbd.components[node]
    if rbd._standby[node].key == "markov":
        # Its chain is its own, at the rates given (see _group_chain).
        return math.nan, math.nan
    life = _constant_rate(component.reliability)
    repair = _constant_rate(_group_repair(rbd, node))
    delays = _crews._delays_crews(rbd, node)
    if life is None or repair is None or delays:
        raise NotImplementedError(
            f"Component {node!r} is {rbd._standby[node].what}, whose "
            "exact long-run values come from a Markov chain of its units, "
            "which needs their lives and repair times exponential"
            + (", with no repair_delay before a limited crew" * delays)
            + ": simulate it with availability() or cost()."
        )
    return life, repair


def _group_chain(rbd, node) -> "_standby_chain.StandbyChain":
    """The Markov chain of a group of exponential units (see
    ``_standby_chain.chain``), or a Markov component's own: its states,
    generator and long-run distribution, and in each state whether it
    is up and the rates of its failures and of the repairs it pays for
    (a Markov component's failures, each one)."""
    life, repair = _standby_rates(rbd, node)
    arrangement = rbd._standby[node]
    if arrangement.key == "markov":
        component = rbd.components[node]
        failures = component._failures
        return _standby_chain.StandbyChain(
            list(component.states),
            component._generator,
            component._steady,
            component._up,
            failures,
            failures,
        )
    return _standby_chain.chain(
        arrangement.units,
        arrangement.k,
        life,
        repair,
        arrangement.dormancy_factor,
        arrangement.switching_probability,
        rbd.repair_crews if _crews._crews_limited(rbd) else None,
        arrangement.rates,
    )


def _standby_crews(rbd) -> Optional[int]:
    """How many of a standby group's units can be repaired at once in its
    long-run values (None: all; see ``_standby_long_run``)."""
    return rbd.repair_crews if _crews._crews_limited(rbd) else None


def _standby_cycle_blocker(
    rbd, node, over_time: bool = False
) -> Optional[str]:
    """Why a standby group with lives or repairs that are not exponential
    has no long-run values from its cycle (``_standby_cycle``, or
    ``_standby_both`` with both units repaired at once), as the refusal's
    message, or None. With ``over_time``, why it has no values over time
    from its cycle's renewal equation."""
    from repyability.rbd import _standby_cycle
    from repyability.rbd._covariate_schedule import ClockLife

    arrangement = rbd._standby[node]
    reason = _standby_cycle.why_not(arrangement)
    component = rbd.components[node]
    if reason is None and _crews._delays_crews(rbd, node):
        reason = (
            "its repairs wait out a delay (its repair_delay) before they "
            "ask for one of the limited repair crews"
        )
    warm = reason is None and arrangement.dormancy_factor != 0.0
    if warm and over_time and arrangement.switching_probability != 1.0:
        reason = (
            "its spare ages while it waits (a warm spare), which is followed "
            "over time with a sure switch"
        )
    if reason is None and any(
        isinstance(m, ClockLife)
        or not callable(getattr(m, "df", None))
        or (warm and not callable(getattr(m, "qf", None)))
        for m in (component.reliability, _group_repair(rbd, node))
    ):
        reason = "its life or repair is not a distribution of times"
    if reason is None and (over_time or warm or _standby_crews(rbd) == 1):
        # The long run of a cold pair both repaired at once needs none.
        if not has_density(component.reliability):
            reason = "its life is a fixed time (it has no density)"
        elif over_time and not has_density(_group_repair(rbd, node)):
            reason = _fixed_repair_blocker(rbd, node)
    if reason is None:
        return None
    if over_time:
        return (
            f"Component {node!r} is {rbd._standby[node].what}, whose "
            "values over time come from a Markov chain of its units, "
            "which needs their lives and repair times exponential, or (a "
            "standby pair, one needed: cold, or warm with a sure switch) from "
            f"its cycle's renewal equation; {reason}: "
            "simulate it with availability() or cost()."
        )
    return (
        f"Component {node!r} is {rbd._standby[node].what}, whose exact "
        "long-run values come from a Markov chain of its units, which "
        "needs their lives and repair times exponential, or (a standby "
        f"pair, one needed) from its cycle; {reason}: simulate it with "
        "availability() or cost()."
    )


def _fixed_repair_blocker(rbd, node) -> Optional[str]:
    """Why a standby pair whose repair has no density is not followed over
    time, or None: a cold one with one repair at a time is, where every repair
    is as long and no unit is dead on arrival (see ``_standby_cycle``)."""
    lengths = _repair_delay._lengths(_group_repair(rbd, node))
    if (
        len(lengths) != 1
        or _standby_crews(rbd) != 1
        or rbd._standby[node].dormancy_factor != 0.0
    ):
        return (
            "its repair takes a fixed time (it has no density), which is "
            "followed over time for a cold spare with one repair at a time "
            "(repair_crews=1), where every repair takes as long"
        )
    if float(rbd.components[node].reliability.ff(np.zeros(1))[0]) > 0.0:
        return (
            "its repair takes a fixed time (it has no density) and some of "
            "its units are dead on arrival"
        )
    return None


def _standby_by_cycle(rbd, node) -> bool:
    """Whether a standby group's units are not exponential, so that its
    values come from its cycle if at all (see ``_standby_cycle``)."""
    try:
        _standby_rates(rbd, node)
    except NotImplementedError:
        return True
    return False


#: How a group is worked out in stages, in words.
_IN_STAGES = (
    "the chain of its units, each life and repair in a few stages, followed "
    "closer and closer until two levels in a row agree to 1e-3 (with a "
    "warning where they do not)"
)


def _standby_in_stages(rbd, node, over_time: bool = False) -> bool:
    """Whether a standby group whose units are not exponential is worked out
    from their chain in stages (``_standby_stages``): where its cycle does
    not give its values (``_standby_cycle_blocker``). Raise if neither
    does."""
    from repyability.rbd import _standby_stages

    message = _standby_cycle_blocker(rbd, node, over_time)
    if message is None:
        return False
    why = _standby_stages.why_not(rbd, node, over_time)
    if rbd._standby[node].key == "identical" and _standby_crews(rbd) is None:
        # (Each goes its own way, which its own curve has more closely.)
        why = (
            "its units do not affect each other (draw them out as components "
            "of their own, whose values are worked out)"
        )
    if why is None:
        return True
    ends = ": simulate it with availability() or cost()."
    raise NotImplementedError(
        message.removesuffix(ends)
        + f". Nor is it followed as a chain of its units in stages, as {why}"
        + ends
    )


def _require_standby_over_time(rbd, node) -> None:
    """Raise if a standby group has no values over time: its units are
    not exponential, and neither its cycle's renewal equation nor their
    chain in stages gives them."""
    if _standby_by_cycle(rbd, node):
        _standby_in_stages(rbd, node, over_time=True)


def _require_standby_long_run(rbd, node) -> None:
    """Raise if a standby group has no long-run values: its units are not
    exponential, and neither its cycle nor their chain in stages gives
    them."""
    if _standby_by_cycle(rbd, node):
        _standby_in_stages(rbd, node)


def _standby_long_run(rbd, node) -> "_standby_chain.StandbyLongRun":
    """A standby group's long-run values, from its Markov chain (see
    ``_standby_chain``), or with lives or repairs that are not
    exponential, for a cold standby pair, from its cycle with one repair
    at a time (``_standby_cycle``) and from the Markov renewal process
    on the other unit's elapsed repair with both repaired at once
    (``_standby_both``), and for a warm pair with one repair at a time
    from the one on its operating unit's used life
    (``_standby_warm``); and for any other group from its units' chain in
    stages (``_standby_stages``). The crews do not tie it to other
    nodes here (see ``_crews_couple``): its units' repairs wait only for
    each other, with ``repair_crews`` crews when they are the crews' only
    jobs."""
    from repyability.rbd import (
        _standby_both,
        _standby_cycle,
        _standby_stages,
        _standby_warm,
        _standby_warm_both,
    )

    try:
        life, repair = _standby_rates(rbd, node)
    except NotImplementedError:
        if _standby_in_stages(rbd, node):
            return _standby_stages.long_run(
                _standby_stages.group_of(rbd, node)
            )
        component = rbd.components[node]
        repair = _group_repair(rbd, node)
        if math.isinf(model_mean(component.reliability)):
            # Sooner or later a unit that never fails operates, for good, or
            # its units' lives are, on average, without end beside a repair.
            return _standby_chain.StandbyLongRun(1.0, 0.0, 0.0, 0.0)
        if rbd._standby[node].dormancy_factor != 0.0:
            if _standby_crews(rbd) != 1:
                return _standby_warm_both.long_run(
                    component.reliability,
                    repair,
                    rbd._standby[node].dormancy_factor,
                    rbd._standby[node].switching_probability,
                )
            return _standby_warm.long_run(
                component.reliability,
                repair,
                rbd._standby[node].dormancy_factor,
                rbd._standby[node].switching_probability,
            )
        pair = _standby_cycle if _standby_crews(rbd) == 1 else _standby_both
        return pair.long_run(
            component.reliability,
            repair,
            rbd._standby[node].switching_probability,
        )
    arrangement = rbd._standby[node]
    if arrangement.key == "markov":
        # Its own chain's: the unavailability summed over its failed
        # states, as itself.
        group = _group_chain(rbd, node)
        steady = group.probabilities
        return _standby_chain.StandbyLongRun(
            float(steady @ group.up),
            float(steady @ group.failures),
            float(steady @ group.unit_failures),
            float(steady @ (1.0 - group.up)),
        )
    return _standby_chain.long_run(
        arrangement.units,
        arrangement.k,
        life,
        repair,
        arrangement.dormancy_factor,
        arrangement.switching_probability,
        rbd.repair_crews if _crews._crews_limited(rbd) else None,
        arrangement.rates,
    )


def _node_frequencies(rbd, node) -> Tuple[float, float, float]:
    """A component's long-run failures, preventive replacements and
    planned outages, per unit time: recursive for a nested
    RepairableRBD (whose own preventive replacements are not this RBD's
    to count), ``1 / (MTTF + MTTR)`` failures for a NonRepairable, and
    from its renewal cycle for one under age replacement."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    _require_not_upgraded(rbd, node)
    _requirements._require_perfect_repair(rbd, node)
    _requirements._require_a_long_run(rbd, node)
    rbd = _shocked(rbd, node)
    component = rbd.components[node]
    if isinstance(component, RepairableRBD):
        failures, planned = _outage_frequencies(component)
        return failures, 0.0, planned
    if node in rbd._imperfect:
        terms = _minimal_cycle_terms(rbd, node)
        maintained = terms.maintained / terms.length
        schedule = rbd._preventive.get(node)
        timed = schedule is not None and schedule.duration is not None
        planned = maintained if timed else 0.0
        return terms.failures / terms.length, maintained, planned
    if node in rbd._standby:
        return _standby_long_run(rbd, node).failure_frequency, 0.0, 0.0
    if node in rbd._inspection:
        # At most one failure per inspection interval: the unit, down
        # from its failure, is renewed at the inspection that finds it.
        unit = _requirements._tested_unit(rbd, node)
        if unit is not None:
            # Its tests that take it off line, working, are planned
            # outages.
            long_run = unit.long_run
            return long_run.failures, 0.0, long_run.planned
        life = _requirements._tested_life(rbd, node)
        if life is not None:
            return life.failures, 0.0, 0.0
        rate, interval = _requirements._inspected_rate(rbd, node)
        if rbd._inspection[node].partial:
            # It fails at its constant rate while it is up.
            return rate * _node_availability(rbd, node), 0.0, 0.0
        return float(-np.expm1(-rate * interval) / interval), 0.0, 0.0
    schedule = rbd._preventive.get(node)
    if schedule is None:
        return component.failure_frequency(), 0.0, 0.0
    _, cycle, failures, maintenances = _maintenance_cycle(rbd, node, schedule)
    maintained = maintenances / cycle
    planned = 0.0 if schedule.duration is None else maintained
    return failures / cycle, maintained, planned


class _MinimalTerms(NamedTuple):
    """An imperfectly repaired component's replacement cycle on the
    diagram's clock (see ``_minimal_cycle_terms``)."""

    up: float
    length: float
    failures: float
    replaced: float
    maintained: float
    #: Its mean time in a repair after a failure (the replacing one's
    #: too): unplanned.
    failed: float
    #: Its mean time in the replacement at its age: planned.
    planned: float


def _minimal_cycle_terms(rbd, node) -> _MinimalTerms:
    """An imperfectly repaired component's replacement cycle (#402; see
    ``_minimal_cycle`` and ``_virtual_age``): its operating time, then its
    length, adding a repair's mean time for each failure (the one at
    ``replace_after``, which replaces it, takes a repair's time too, as in
    the simulation) and the replacement's mean time at its age; its mean
    failures, and the chances that it ends at a failure or at the age."""
    _requirements._require_perfect_repair(rbd, node)
    cycle = _requirements._minimal_cycle_model(rbd, node)
    component = rbd.components[node]
    schedule = rbd._preventive.get(node)
    failed = _spent(cycle.failures, component.time_to_replace)
    planned = _spent(
        cycle.maintained, None if schedule is None else schedule.duration
    )
    return _MinimalTerms(
        cycle.up,
        cycle.up + failed + planned,
        cycle.failures,
        cycle.replaced,
        cycle.maintained,
        failed,
        planned,
    )


def _spent(times: float, model) -> float:
    """The mean time a cycle spends on work of a time's ``model`` (None for
    none) that it has a mean of ``times`` in: none on work it never has,
    however long that takes."""
    if model is None or not times > 0.0:
        return 0.0
    return times * model_mean(model)


def _share(part: float, cycle: float) -> float:
    """The share of the time that a cycle spends in a ``part`` of it: all of
    it in one whose mean is infinite (no more than one is: see
    ``_require_a_long_run``), and none in the others then."""
    return 1.0 if math.isinf(part) else min(1.0, part / cycle)


def _maintenance_cycle(
    rbd, node, schedule: _Preventive
) -> Tuple[float, float, float, float]:
    """A component's renewal cycle under preventive maintenance: its mean
    up time, mean length, mean number of failures and mean number of
    preventive replacements.

    Under age replacement a cycle ends at a failure or at a preventive
    replacement, whichever comes first. Under block replacement it runs
    from one block time at which the unit is up (and replaced) to the
    next, with any failures and repairs in between (see
    ``_block_replacement``); replaced on condition, from one inspection
    that replaces the unit to the next (see ``_condition_replacement``).
    Restored only partly at an age, it runs through many such tasks, up to a
    failure or to the task that replaces it (see ``_partial_maintenance``).
    It is computed once and kept."""
    _requirements._require_no_opportunities(rbd, node)
    _requirements._require_perfect_repair(rbd, node)
    component = rbd.components[node]
    if node in rbd._restoring:
        served = _served_cycle(rbd, node)
        length = (
            served.up
            + _spent(served.failures, component.time_to_replace)
            + _spent(served.tasks, schedule.duration)
        )
        return served.up, length, served.failures, served.tasks
    if schedule.policy == "block":
        block = _block_cycle(rbd, node)
        return block.up, block.length, block.failures, 1.0
    if schedule.policy == "condition":
        kept = _block_cycle(rbd, node)
        return kept.up, kept.length, kept.failures, kept.replaced
    # Kept by interval, as a search over intervals revisits them.
    cache = rbd._cache.kept("age_cycles")
    key = (
        node,
        id(component.reliability),
        id(component.time_to_replace),
        float(schedule.interval),
        id(schedule.duration),
    )
    if key in cache:
        return cache[key]
    up = float(component.avg_replacement_time(schedule.interval))
    survives = float(
        np.ravel(component.reliability_function(schedule.interval))[0]
    )
    fails = _failed_by(component, schedule.interval)
    cycle = (
        up
        + _spent(fails, component.time_to_replace)
        + _spent(survives, schedule.duration)
    )
    cache[key] = (up, cycle, fails, survives)
    return cache[key]


def _served_cycle(rbd, node):
    """The cycle, in its operating time, of a component that its planned tasks
    restore only partly (``_partial_maintenance.Cycle``)."""
    from repyability.rbd._partial_maintenance import Cycle, cycle

    life = rbd.components[node].reliability
    tasks = _requirements._served(rbd, node)
    # Kept by the life and the tasks, as a search over intervals revisits
    # them.
    cache = rbd._cache.kept("age_cycles")
    key = node, id(life), tasks
    if key not in cache:
        if math.isfinite(tasks.interval):
            cache[key] = cycle(life, tasks)
        else:  # (none is ever done, as an interval chosen may be)
            part, never = rbd.components[node], tasks.interval
            mean = float(part.avg_replacement_time(never))
            cache[key] = Cycle(mean, _failed_by(part, never), 0.0, 0.0)
    return cache[key]


def system_failure_frequency(
    rbd,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
) -> float:
    """See ``RepairableRBD.system_failure_frequency``."""
    return _outage_frequencies(rbd, working_nodes, broken_nodes)[0]


def _outage_frequencies(
    rbd,
    working_nodes: Optional[Collection[Hashable]] = None,
    broken_nodes: Optional[Collection[Hashable]] = None,
) -> Tuple[float, float]:
    """The system's long-run failures and planned outages per unit time:
    ``sum_i I_B(i) * omega_i`` over the nodes' failures, and the same
    over their planned outages (a node's outage takes the system down
    when the node is critical, which it is with probability
    ``I_B(i)``): the sum of ``_outage_terms``."""
    terms, planned = _outage_terms(rbd, working_nodes, broken_nodes)
    failures = 0.0
    for _, term in terms:
        failures += term
    return failures, planned


def _outage_terms(
    rbd,
    working_nodes: Optional[Collection[Hashable]] = None,
    broken_nodes: Optional[Collection[Hashable]] = None,
) -> Tuple[List[Tuple[Any, float]], float]:
    """The system's long-run failures per unit time, as the terms of
    their sum, each with what causes it (a node, or a common-cause
    group's members together, for its causes that strike more than one
    of them), and its planned outages per unit time (see
    ``_outage_frequencies``). With limited repair crews, see
    ``_chain_outage_terms``; with common-cause groups,
    ``_ccf_outage_terms``."""
    _shutdowns.require_exact(rbd)
    if rbd._crews_couple():
        return _crews._chain_outage_terms(rbd, working_nodes, broken_nodes)
    if rbd._joint_groups:
        return _ccf_groups._ccf_outage_terms(rbd, working_nodes, broken_nodes)
    times, weights = _long_run_grid(rbd)
    up, down = _states_at(rbd, times)
    availability = rbd._probabilities_with_overrides(
        up, working_nodes, broken_nodes
    )
    unavailability = rbd._failures_with_overrides(
        down, working_nodes, broken_nodes
    )
    forced = (set() if working_nodes is None else set(working_nodes)) | (
        set() if broken_nodes is None else set(broken_nodes)
    )
    # Each node's Birnbaum importance, from the nodes' unavailabilities
    # as well as their availabilities, so that a small one (a node
    # backed up by reliable redundancy) keeps its precision.
    birnbaum = rbd._birnbaum_importance(
        availability, node_failures=unavailability
    )
    # A node a shut holds off line changes nothing then.
    for node in _shutdowns.held_nodes(rbd):
        if node in birnbaum:
            birnbaum[node] = np.where(
                _shutdowns.held_long_run(rbd, node, times),
                0.0,
                np.asarray(birnbaum[node], dtype=float),
            )
    terms: List[Tuple[Any, float]] = []
    planned = 0.0
    blocks = set(_block_nodes(rbd))
    cells = _long_run_cells(rbd)
    for node in rbd.components:
        if node in forced:
            # A forced node never changes state, so it contributes no
            # system failures.
            continue
        importance = np.asarray(birnbaum[node])
        if node in rbd._inspection:
            assert cells is not None  # it is tested
            failing = _tested_failures(
                rbd, node, cells, availability[node], importance
            )
            terms.append((node, failing))
            continue
        if node in blocks:
            # Its failure intensity varies over its block interval; its
            # replacements fall at exact times (counted below).
            node_failures: Any = _block_profile(
                rbd, node, times, "failure_rate"
            )
            node_planned: Any = 0.0
        else:
            node_failures, _, node_planned = _node_frequencies(rbd, node)
        terms.append((node, float(weights @ (importance * node_failures))))
        planned += float(weights @ (importance * node_planned))
    exact, stopped = _exact_terms(rbd, working_nodes, broken_nodes)
    return terms + exact, planned + stopped


def mean_time_between_failures(
    rbd,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
) -> float:
    """See ``RepairableRBD.mean_time_between_failures``."""
    omega = rbd.system_failure_frequency(working_nodes, broken_nodes)
    return 1.0 / omega if omega > 0.0 else float("inf")


def mean_up_time(
    rbd,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
) -> float:
    """See ``RepairableRBD.mean_up_time``."""
    availability = rbd.mean_availability(working_nodes, broken_nodes)
    omega = sum(_outage_frequencies(rbd, working_nodes, broken_nodes))
    if omega > 0.0:
        return float(availability) / omega
    return float("inf") if availability > 0.0 else 0.0


def mean_down_time(
    rbd,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
) -> float:
    """See ``RepairableRBD.mean_down_time``."""
    unavailability = rbd.mean_unavailability(working_nodes, broken_nodes)
    omega = sum(_outage_frequencies(rbd, working_nodes, broken_nodes))
    if omega > 0.0:
        return unavailability / omega
    return 0.0 if unavailability <= 0.0 else float("inf")


#: The long-run methods a diagram with upgrades answers as the diagram
#: after them (see ``after_upgrades``): those that are long-run values,
#: or are by default (no ``x``, ``window`` or ``state`` given).
#: ``parameter_sensitivity`` and ``tornado`` are not: their levers are
#: the diagram's own (the upgrade's time, the old life), which the diagram
#: after the upgrades has not; the long-run values they ask for are those
#: once upgraded all the same (``ROUTED_AFTER_UPGRADES``).
AFTER_UPGRADES = (
    "availability_allocation",
    "availability_kinds",
    "barlow_proschan_importance",
    "birnbaum_importance",
    "capacity_distribution",
    "criticality_importance",
    "differential_importance",
    "expected_cost_rate",
    "expected_cost_rate_uncertainty",
    "fussell_vesely",
    "improvement_potential",
    "joint_importance",
    "mean_availability",
    "mean_availability_uncertainty",
    "mean_down_time",
    "mean_time_between_failures",
    "mean_unavailability",
    "mean_up_time",
    "mttf_mttr_allocation",
    "node_action_rates",
    "node_availability",
    "pfd_breakdown",
    "replacement_cycle",
    "risk_achievement_worth",
    "risk_reduction_worth",
    "system_failure_frequency",
    "uncertainty_importance",
    "vesely_rate",
)

#: The methods whose routes are those of the diagram after the upgrades.
ROUTED_AFTER_UPGRADES = AFTER_UPGRADES + ("parameter_sensitivity", "tornado")

#: The arguments that ask one of those methods for values over time.
_OVER_TIME = ("x", "window", "state")


def after_upgrades(rbd):
    """The diagram as it is once its upgrades are done, for its long run:
    each upgraded component with the upgrade's life in place of its own,
    and no upgrade (its time and capital cost dropped; a block
    replacement on its own interval kept). Built once and kept."""
    twin = getattr(rbd, "_upgraded_twin", None)
    if twin is None:
        components = dict(rbd._init_args["components"])
        for node in rbd._upgrades:
            spec = dict(components[node])
            upgrade = spec.pop("upgrade")
            spec["reliability"] = upgrade["reliability"]
            components[node] = spec
        twin = type(rbd)(**{**rbd._init_args, "components": components})
        rbd._upgraded_twin = twin
    return twin


def before_upgrades(rbd):
    """The diagram as it is until its upgrades: each upgraded component
    with its own life and no upgrade (its tasks and tests kept), for its
    values up to an upgrade (see ``_curves._upgraded_curve``). Built
    once and kept."""
    twin = getattr(rbd, "_unupgraded_twin", None)
    if twin is None:
        components = dict(rbd._init_args["components"])
        for node in rbd._upgrades:
            spec = dict(components[node])
            spec.pop("upgrade")
            components[node] = spec
        twin = type(rbd)(**{**rbd._init_args, "components": components})
        rbd._unupgraded_twin = twin
    return twin


def follows_upgrades(method):
    """A long-run method of ``RepairableRBD`` (one of ``AFTER_UPGRADES``):
    on a diagram with upgrades, and not asked over time, the long run is
    that after the upgrades, the earlier stretch ignored, so the method
    is asked of ``after_upgrades``."""
    import inspect

    signature = inspect.signature(method)
    timed = [name for name in _OVER_TIME if name in signature.parameters]

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        if self._upgrades:
            given = signature.bind(self, *args, **kwargs).arguments
            if all(given.get(name) is None for name in timed):
                twin = after_upgrades(self)
                answer = getattr(twin, method.__name__)(*args, **kwargs)
                if hasattr(twin, "res"):  # an allocation's solver's result
                    self.res = twin.res
                return answer
        return method(self, *args, **kwargs)

    return wrapper
