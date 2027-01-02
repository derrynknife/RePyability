"""The report of how each analysis is computed (``analysis_routes``).

Every method must do what the report says, on diagrams of every kind:
refused, it raises the message the report gives; exact or numerical, it
gives the same result every time; simulated, it gives the same result for
the same seed. And the report covers every public analysis.
"""

import inspect
import re
import warnings

import numpy as np
import pytest
import scipy.stats as st
import surpyval as surv

from repyability import (
    AnalysisRoute,
    Campaign,
    DegradingNode,
    DemandSchedule,
    FaultTree,
    LoadSharingModel,
    MarkovComponent,
    MissionProgramme,
    Network,
    NonRepairableRBD,
    PhasedMission,
    RepairableRBD,
    RepeatedNode,
    RepeatedStandbyNode,
    StandbyModel,
    Timeline,
    network,
)
from repyability.rbd import _repairable_uncertainty, phased_mission, routes
from repyability.rbd._model_utils import parametric_spec
from repyability.tests.catalogue import (
    EDGES,
    E,
    W,
    campaign_kinds,
    fault_tree_kinds,
    mission_kinds,
    nonrepairable_kinds,
    only_simulated,
    programme_kinds,
    repairable_kinds,
)
from repyability.tests.repository import source
from repyability.tests.test_simulation_engines import identical

X = 30.0


def outside_groups(rbd) -> set:
    """The nodes of no common-cause group."""
    members = {m for g in rbd.ccf_groups for m in g.members}
    return {node for node in rbd.nodes if node not in members}


def uncertain_node(rbd):
    """A node's life scale known to within 5%: the first node, outside
    the common-cause groups, whose model has parameters."""
    free = outside_groups(rbd)
    for node, model in rbd.reliabilities.items():
        spec = parametric_spec(model)
        if spec is not None and node in free:
            name, value = spec[2][0], spec[1][0]
            return {node: {name: st.uniform(0.95 * value, 0.1 * value)}}
    raise AssertionError("No node's model has parameters.")


def copied(rbd):
    """A node to give copies: 'b', unless only a BetaFactor group's member
    could be (an MGL group's refuses, its letters for a larger group being
    unknown)."""
    for group in rbd.ccf_groups:
        if "b" in group.members and type(group.model).__name__ != "BetaFactor":
            return "c"
    return "b"


def probabilities(rbd):
    """Each node's probability of working, for the methods that take
    them."""
    return {node: 0.9 for node in rbd.nodes}


NONREPAIRABLE_CALLS = {
    **{
        name: (lambda name: lambda rbd: getattr(rbd, name)(X))(name)
        for name in (
            "sf",
            "ff",
            "reliability",
            "unreliability",
            "Hf",
            "df",
            "hf",
            "node_sf",
            "node_ff",
            "birnbaum_importance",
            "improvement_potential",
            "risk_achievement_worth",
            "risk_reduction_worth",
            "criticality_importance",
            "fussell_vesely",
            "differential_importance",
            "joint_importance",
            "reliability_rate",
            "barlow_proschan_importance",
            "parameter_sensitivity",
            "tornado",
            "capacity_distribution",
        )
    },
    "cs": lambda rbd: rbd.cs(X, 10.0),
    "time_to_reliability": lambda rbd: rbd.time_to_reliability(0.5),
    "bx_life": lambda rbd: rbd.bx_life(10),
    "qf": lambda rbd: rbd.qf(0.5),
    "remaining_life": lambda rbd: rbd.remaining_life(0.5, state={}),
    "mean_residual_life": lambda rbd: rbd.mean_residual_life(state={}),
    "sf_given_state": lambda rbd: rbd.sf_given_state(X, state={}),
    "importances_given_state": lambda rbd: rbd.importances_given_state(
        X, state={}
    ),
    "structural_importance": lambda rbd: rbd.structural_importance(),
    "importances": lambda rbd: rbd.importances(X),
    "random": lambda rbd: rbd.random(200, seed=1),
    "random_block": lambda rbd: rbd.random_block(1, seed=1),
    "unreliability_interval": lambda rbd: rbd.unreliability_interval(
        X, relative_tolerance=0.5, max_samples=40_000, seed=1
    ),
    "mean": lambda rbd: rbd.mean(),
    "mean_time_to_failure": lambda rbd: rbd.mean_time_to_failure(),
    "mean_time_to_failure_interval": (
        lambda rbd: rbd.mean_time_to_failure_interval(2000, seed=1)
    ),
    "compare": lambda rbd: rbd.compare(rbd, 2000, seed=1),
    "node_mttf": lambda rbd: rbd.node_mttf(),
    "allocate_redundancy": lambda rbd: rbd.allocate_redundancy(
        {copied(rbd): 1.0}, budget=2, t=X
    ),
    "system_probability": lambda rbd: rbd.system_probability(
        {node: 0.9 for node in rbd.reliabilities}
    ),
    "importance": lambda rbd: rbd.importance(
        "birnbaum_importance", probabilities(rbd)
    ),
    "redundancy_front": lambda rbd: rbd.redundancy_front(
        {copied(rbd): 1.0}, budget=3, t=X
    ),
    "allocate_reliability_redundancy": (
        lambda rbd: rbd.allocate_reliability_redundancy(
            {"c": lambda r, n: n * (1.0 + 10.0 * r)},
            budget=30.0,
            bounds=(0.5, 0.99),
            t=X,
        )
    ),
    "sf_uncertainty": lambda rbd: rbd.sf_uncertainty(
        X, uncertain_node(rbd), n_draws=2, seed=1
    ),
    "mean_uncertainty": lambda rbd: rbd.mean_uncertainty(
        uncertain_node(rbd), n_draws=2, seed=1
    ),
    "time_to_reliability_uncertainty": (
        lambda rbd: rbd.time_to_reliability_uncertainty(
            0.5, uncertain_node(rbd), n_draws=2, seed=1
        )
    ),
    "bx_life_uncertainty": lambda rbd: rbd.bx_life_uncertainty(
        10, uncertain_node(rbd), n_draws=2, seed=1
    ),
    "uncertainty_importance": lambda rbd: rbd.uncertainty_importance(
        X, uncertain_node(rbd)
    ),
}


def uncertain(rbd):
    """A component's life scale known to within 5%: the first node, outside
    the common-cause groups, whose life has parameters."""
    members = {m for g in rbd.ccf_groups for m in g.members}
    for node in rbd.components:
        life = _repairable_uncertainty._models(rbd, node).get("reliability")
        spec = None if life is None else parametric_spec(life)
        if spec is not None and node not in members:
            name, value = spec[2][0], spec[1][0]
            spread = st.uniform(0.95 * value, 0.1 * value)
            return {node: {"reliability": {name: spread}}}
    raise AssertionError("No component's life has parameters.")


def held_back(rbd):
    """A component that may be given copies: of no common-cause group, not
    a nested diagram, whose costs are its own, and not tied to others by
    dependencies."""
    free = outside_groups(rbd)
    free -= {m for group in rbd._tied_groups for m in group.members}
    return next(
        node
        for node, component in rbd.components.items()
        if node in free and not isinstance(component, RepairableRBD)
    )


def quiet_logs(rbd):
    """Each component's log over [0, 100]: up throughout (a Markov
    component's naming the state it is in at the end)."""
    return {
        node: Timeline(
            [],
            end=100.0,
            end_state=(
                component.up[0]
                if isinstance(component, MarkovComponent)
                else None
            ),
        )
        for node, component in rbd.components.items()
    }


def a_little_better(rbd):
    """A system availability a little above the current one."""
    try:
        now = rbd.mean_availability()
    except (NotImplementedError, ValueError):
        return 0.5  # the allocation refuses as the long run does
    return now + 0.01 * (1.0 - now)


def stepped(rbd):
    """One simulation stepped through by hand, from numpy's seeded global
    generator."""
    np.random.seed(1)
    rbd.initialize_event_queue(200.0)
    changes = [rbd.next_event()]
    while changes[-1][0] < 200.0:
        changes.append(rbd.next_event())
    return changes


def replaced(rbd):
    """The first component under block replacement or replaced on
    condition, or else the first component (which has no replacement
    cycle)."""
    for node, schedule in rbd._preventive.items():
        if schedule.policy in ("block", "condition"):
            return node
    return next(iter(rbd.components))


def drawn_components(rbd):
    """Every component, those of a sub-system each as ``(node,
    component)``."""
    for node, component in rbd.components.items():
        if isinstance(component, RepairableRBD):
            yield from ((node, c) for c in drawn_components(component))
        else:
            yield node


def echelon_parts(rbd):
    """Every component a part repaired at its base or at a depot."""
    return {
        node: {
            "price": 1.0 + i,
            "base_repair_fraction": 0.4,
            "base_repair_time": 5.0,
            "depot_repair_time": 40.0,
            "ship_time": 8.0,
        }
        for i, node in enumerate(drawn_components(rbd))
    }


def levels_of_parts(rbd):
    """Every component a part that either level can repair, or thrown
    away."""
    costs = {
        "base_repair_cost": 2.0,
        "depot_repair_cost": 1.0,
        "lead_time": 60.0,
        "base_needs": ["bench"],
    }
    return {
        node: {**spec, **costs} for node, spec in echelon_parts(rbd).items()
    }


REPAIRABLE_CALLS = {
    **{
        name: (lambda name: lambda rbd: getattr(rbd, name)())(name)
        for name in (
            "mean_availability",
            "mean_unavailability",
            "node_availability",
            "system_failure_frequency",
            "vesely_rate",
            "mean_time_between_failures",
            "mean_up_time",
            "mean_down_time",
            "birnbaum_importance",
            "improvement_potential",
            "risk_achievement_worth",
            "risk_reduction_worth",
            "criticality_importance",
            "fussell_vesely",
            "differential_importance",
            "joint_importance",
            "barlow_proschan_importance",
            "pfd_breakdown",
            "parameter_sensitivity",
            "tornado",
            "expected_cost_rate",
            "capacity_distribution",
            "optimal_replacement_intervals",
            "optimal_inspection_intervals",
            "structural_importance",
            "importances",
        )
    },
    "total_cost": lambda rbd: rbd.total_cost(1000.0),
    "spares_demand": lambda rbd: rbd.spares_demand(200.0),
    "spares_stock": lambda rbd: rbd.spares_stock(50.0, fill_rate=0.9),
    "spares_front": lambda rbd: rbd.spares_front(
        {"north": 3, "south": 2}, echelon_parts(rbd), budget=6.0
    ),
    "spares_allocation": lambda rbd: rbd.spares_allocation(
        {"north": 3, "south": 2}, echelon_parts(rbd), budget=6.0
    ),
    "repair_levels": lambda rbd: rbd.repair_levels(
        {"north": 3, "south": 2},
        levels_of_parts(rbd),
        1000.0,
        equipment={"bench": {"price": 100.0}},
    ),
    "first_failure_sf": (
        lambda rbd: rbd.first_failure_sf([10.0, 200.0], rtol=1e-2)
    ),
    "first_failure_bounds": (
        lambda rbd: rbd.first_failure_bounds([10.0, 200.0])
    ),
    "mean_time_to_first_failure_bound": (
        lambda rbd: rbd.mean_time_to_first_failure_bound()
    ),
    "mean_time_to_first_failure": (
        lambda rbd: rbd.mean_time_to_first_failure(rtol=1e-2)
    ),
    "point_availability": lambda rbd: rbd.point_availability([10.0, 200.0]),
    "point_unavailability": (
        lambda rbd: rbd.point_unavailability([10.0, 200.0])
    ),
    "availability_rate": lambda rbd: rbd.availability_rate([10.0, 200.0]),
    "mission_availability": lambda rbd: rbd.mission_availability(200.0),
    "mission_unavailability": (lambda rbd: rbd.mission_unavailability(200.0)),
    "failure_frequency": lambda rbd: rbd.failure_frequency([10.0, 200.0]),
    "expected_failures": lambda rbd: rbd.expected_failures([10.0, 200.0]),
    "expected_events": lambda rbd: rbd.expected_events(200.0),
    "expected_cost": lambda rbd: rbd.expected_cost(200.0),
    "expected_npv": lambda rbd: rbd.expected_npv(
        200.0, discount_rate=0.01, value_rate=1.0, periods=2
    ),
    "plan_vs_actual": lambda rbd: rbd.plan_vs_actual(
        quiet_logs(rbd), 100.0, 200.0, discount_rate=0.01, value_rate=1.0
    ),
    "value_now": lambda rbd: rbd.value_now([], 100.0, 200.0, value_rate=1.0),
    "next_actions": lambda rbd: rbd.next_actions(
        [], 100.0, 200.0, defer_by=20.0, value_rate=1.0
    ),
    "npv_distribution": lambda rbd: rbd.npv_distribution(
        200.0, discount_rate=0.01, value_rate=1.0, mc_samples=20, seed=1
    ),
    "best_switch_time": lambda rbd: rbd.best_switch_time(
        {"a": [[1.0], [2.0]]}, [1.0, 2.0], 200.0, mc_samples=20, seed=1, scan=3
    ),
    "least_spend_for_downtime": lambda rbd: rbd.least_spend_for_downtime(
        200.0, 10.0, mc_samples=20, seed=1
    ),
    "compare_npv": lambda rbd: rbd.compare_npv(
        rbd, 200.0, discount_rate=0.01, value_rate=1.0, mc_samples=20, seed=1
    ),
    "expected_events_by_window": lambda rbd: rbd.expected_events_by_window(
        width=100.0, count=2
    ),
    "cost_by_window": lambda rbd: rbd.cost_by_window(
        width=100.0, count=2, mc_samples=20, seed=1
    ),
    "point_capacity": lambda rbd: rbd.point_capacity([10.0, 200.0]),
    "mission_capacity": lambda rbd: rbd.mission_capacity(200.0),
    "delivery": lambda rbd: rbd.delivery(
        DemandSchedule([0.0, 10.0], [5.0, 12.0], 24.0),
        200.0,
        mc_samples=20,
        seed=1,
    ),
    "availability": lambda rbd: rbd.availability(200.0, mc_samples=20, seed=1),
    "simulate_chunk": lambda rbd: rbd.simulate_chunk(200.0, 10, 30, seed=1),
    "shards": lambda rbd: rbd.shards(200.0, 40, seed=1, size=8),
    "availability_from_chunks": lambda rbd: rbd.availability_from_chunks(
        rbd.simulate_chunk(200.0, 10, 30, seed=1), allow_gaps=True
    ),
    "simulate_timelines": lambda rbd: rbd.simulate_timelines(
        200.0, mc_samples=20, seed=1
    ),
    "cost": lambda rbd: rbd.cost(200.0, mc_samples=20, seed=1),
    "compare": lambda rbd: rbd.compare(rbd, 200.0, mc_samples=20, seed=1),
    "mean_availability_uncertainty": (
        lambda rbd: rbd.mean_availability_uncertainty(
            uncertain(rbd), n_draws=2, seed=1
        )
    ),
    "point_availability_uncertainty": (
        lambda rbd: rbd.point_availability_uncertainty(
            [10.0, 200.0], uncertain(rbd), n_draws=2, seed=1
        )
    ),
    "mission_availability_uncertainty": (
        lambda rbd: rbd.mission_availability_uncertainty(
            200.0, uncertain(rbd), n_draws=2, seed=1
        )
    ),
    "expected_cost_rate_uncertainty": (
        lambda rbd: rbd.expected_cost_rate_uncertainty(
            uncertain(rbd), n_draws=2, seed=1
        )
    ),
    "expected_npv_uncertainty": (
        lambda rbd: rbd.expected_npv_uncertainty(
            200.0,
            uncertain(rbd),
            discount_rate=0.01,
            value_rate=1.0,
            n_draws=2,
            seed=1,
        )
    ),
    "uncertainty_importance": lambda rbd: rbd.uncertainty_importance(
        uncertainty=uncertain(rbd)
    ),
    "system_probability": lambda rbd: rbd.system_probability(
        probabilities(rbd)
    ),
    "importance": lambda rbd: rbd.importance(
        "birnbaum_importance", probabilities(rbd)
    ),
    "allocate_redundancy": lambda rbd: rbd.allocate_redundancy(
        1000.0, nodes=[held_back(rbd)], max_units=2
    ),
    "availability_allocation": lambda rbd: rbd.availability_allocation(
        a_little_better(rbd)
    ),
    "mttf_mttr_allocation": lambda rbd: rbd.mttf_mttr_allocation(
        a_little_better(rbd)
    ),
    "initialize_event_queue": stepped,
    "next_event": stepped,
    "node_action_rates": lambda rbd: rbd.node_action_rates(),
    "availability_kinds": lambda rbd: rbd.availability_kinds(),
    "crew_states": lambda rbd: rbd.crew_states(),
    "replacement_cycle": lambda rbd: rbd.replacement_cycle(replaced(rbd)),
    "simulation_samples": lambda rbd: rbd.simulation_samples(
        200.0, 20, seed=1
    ),
    "maintenance_effect": lambda rbd: rbd.maintenance_effect(
        200.0, mc_samples=20, seed=1
    ),
}
# What the two classes share: the methods on node probabilities.
for calls in (NONREPAIRABLE_CALLS, REPAIRABLE_CALLS):
    calls.update(
        {
            "path_set_probabilities": lambda rbd: rbd.path_set_probabilities(
                probabilities(rbd)
            ),
            "system_capacity": lambda rbd: rbd.system_capacity(
                probabilities(rbd)
            ),
            "agree_allocation": lambda rbd: rbd.agree_allocation(
                0.95, dict.fromkeys(rbd.nodes, 10), 100.0
            ),
            "feasibility_allocation": lambda rbd: rbd.feasibility_allocation(
                0.95, dict.fromkeys(rbd.nodes, (5, 5, 5, 5)), 100.0
            ),
            "equal_allocation": lambda rbd: rbd.equal_allocation(0.95),
            "simple_allocation": lambda rbd: rbd.simple_allocation(0.95),
            **{
                name: (
                    lambda name: lambda rbd: getattr(rbd, name)(
                        0.95, probabilities(rbd)
                    )
                )(name)
                for name in (
                    "improvement_allocation",
                    "minimum_effort_allocation",
                    "cost_based_allocation",
                )
            },
        }
    )


def behaves_as_reported(route: AnalysisRoute, call) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if route.route == routes.REFUSED:
            with pytest.raises((NotImplementedError, ValueError)) as error:
                call()
            assert str(error.value) == route.reason
        else:
            try:
                first = call()
            except (NotImplementedError, routes.Refused) as error:
                # Only a route that says when it may refuse does.
                assert route.may_refuse, f"{route} refused: {error}"
                return
            identical(first, call())


@pytest.mark.parametrize("name", sorted(nonrepairable_kinds()))
def test_every_nonrepairable_method_does_what_the_report_says(name):
    rbd = nonrepairable_kinds()[name]
    report = rbd.analysis_routes()
    for method, call in NONREPAIRABLE_CALLS.items():
        behaves_as_reported(report[method], lambda: call(rbd))


@pytest.mark.parametrize("name", sorted(repairable_kinds()))
def test_every_repairable_method_does_what_the_report_says(name):
    rbd = repairable_kinds()[name]
    report = rbd.analysis_routes()
    for method, call in REPAIRABLE_CALLS.items():
        behaves_as_reported(report[method], lambda: call(rbd))


@pytest.mark.parametrize(
    "kinds, calls",
    [
        (nonrepairable_kinds, NONREPAIRABLE_CALLS),
        (repairable_kinds, REPAIRABLE_CALLS),
    ],
)
def test_every_analysis_is_called(kinds, calls):
    # The checks above call every analysis the report gives a route (#239).
    report = next(iter(kinds().values())).analysis_routes()
    assert set(calls) == set(report)


# -- networks (#315) --------------------------------------------------------


def uncertain_element(net):
    """A link's first parameter known to within 5% (none for a network
    of repaired links, which refuses the analyses that take it)."""
    if net.is_repairable:
        return None
    for name, model in net.models.items():
        spec = parametric_spec(model)
        if spec is not None:
            parameter, value = spec.names[0], spec.params[0]
            return {name: {parameter: st.uniform(0.95 * value, 0.1 * value)}}
    raise AssertionError("No element's model has parameters.")


def uncertain_repair(net):
    """A repaired element whose life is one of two (None for a network
    without one, which refuses the analyses that take it)."""
    for name, model in net.models.items():
        if isinstance(model, dict):
            lives = [E([0.004]), E([0.006])]
            return {name: {"reliability": lives}}
    return None


NETWORK_CALLS = {
    **{
        name: (lambda name: lambda net: getattr(net, name)(X))(name)
        for name in (
            "sf",
            "ff",
            "Hf",
            "df",
            "hf",
            "parameter_sensitivity",
            "tornado",
            "birnbaum_importance",
            "improvement_potential",
            "risk_achievement_worth",
            "risk_reduction_worth",
            "criticality_importance",
            "fussell_vesely",
            "differential_importance",
            "joint_importance",
            "barlow_proschan_importance",
        )
    },
    "structural_importance": lambda net: net.structural_importance(),
    "importances": lambda net: net.importances(X),
    "cut_sets": lambda net: net.cut_sets(),
    "path_sets": lambda net: net.path_sets(),
    "minimal_cut_sets": lambda net: net.minimal_cut_sets(),
    "minimal_path_sets": lambda net: net.minimal_path_sets(),
    "mean": lambda net: net.mean(),
    "time_to_reliability": lambda net: net.time_to_reliability(0.5),
    "bx_life": lambda net: net.bx_life(10),
    "random": lambda net: net.random(200, seed=1),
    "compare": lambda net: net.compare(net, mc_samples=2000, seed=1),
    "sf_uncertainty": lambda net: net.sf_uncertainty(
        X, uncertain_element(net), n_draws=20, seed=1
    ),
    "mean_uncertainty": lambda net: net.mean_uncertainty(
        uncertain_element(net), n_draws=5, seed=1
    ),
    "time_to_reliability_uncertainty": (
        lambda net: net.time_to_reliability_uncertainty(
            0.5, uncertain_element(net), n_draws=2, seed=1
        )
    ),
    "bx_life_uncertainty": lambda net: net.bx_life_uncertainty(
        10, uncertain_element(net), n_draws=2, seed=1
    ),
    # A network of repaired links' own.
    **{
        name: (lambda name: lambda net: getattr(net, name)(X))(name)
        for name in (
            "point_availability",
            "point_unavailability",
            "mission_availability",
            "mission_unavailability",
            "failure_frequency",
            "expected_failures",
            "vesely_rate",
        )
    },
    "mean_availability": lambda net: net.mean_availability(),
    "mean_unavailability": lambda net: net.mean_unavailability(),
    "system_failure_frequency": lambda net: net.system_failure_frequency(),
    **{
        f"{name}_availability_uncertainty": (
            lambda name: lambda net: getattr(
                net, f"{name}_availability_uncertainty"
            )(X, uncertain_repair(net), n_draws=3, seed=1)
        )(name)
        for name in ("point", "mission")
    },
    "mean_availability_uncertainty": (
        lambda net: net.mean_availability_uncertainty(
            uncertain_repair(net), n_draws=3, seed=1
        )
    ),
    # Simulated, and the first loss.
    "availability": lambda net: net.availability(X, mc_samples=200, seed=1),
    "first_failure_sf": lambda net: net.first_failure_sf(X),
    "mean_time_to_first_failure": lambda net: net.mean_time_to_first_failure(),
    # With link capacities: at a time (in the long run, repaired), and
    # over time.
    "capacity_distribution": lambda net: net.capacity_distribution(
        None if net.is_repairable and net.capacity else X
    ),
    "point_capacity": lambda net: net.point_capacity(X),
    "mission_capacity": lambda net: net.mission_capacity(X),
    "capacity_importance": lambda net: net.capacity_importance(2, X),
}

BRIDGE_LINKS = {
    "a": ("s", "x"),
    "b": ("s", "y"),
    "c": ("x", "y"),
    "d": ("x", "t"),
    "e": ("y", "t"),
}


def networks():
    """Networks of each kind: the bridge with lifetime models and a
    failing node, one of fixed probabilities, and the bridge with three
    terminals, with every node a terminal, and with its links one way;
    and the bridge with repaired links and a repaired node, between two
    terminals and between them all; and the bridge with capacities on
    its links, of lifetimes, repaired, and one way; and with links and a
    node at several levels, of lifetimes and repaired; and the bridge one
    way with three terminals, with all, and with a link back (a cycle)."""
    capacity = {"a": 3, "b": 2, "c": 1, "d": 2}
    lifetimes = {
        name: (u, v, W([100 + 10 * i, 1.5]))
        for i, (name, (u, v)) in enumerate(BRIDGE_LINKS.items())
    }
    repaired = {
        name: (
            u,
            v,
            {
                "reliability": W([100 + 10 * i, 1.5]) if i % 2 else E([0.01]),
                "repairability": E([0.5 + 0.1 * i]),
            },
        )
        for i, (name, (u, v)) in enumerate(BRIDGE_LINKS.items())
    }
    hub = {"reliability": E([0.001]), "repairability": W([5.0, 2.0])}
    wears = DegradingNode([(3, E([0.02])), (1, E([0.05]))])
    pump = MarkovComponent(
        ["new", "worn", "failed"],
        {
            ("new", "worn"): 0.03,
            ("worn", "new"): 0.2,
            ("worn", "failed"): 0.06,
            ("failed", "new"): 0.5,
        },
        capacity={"new": 2, "worn": 1, "failed": 0},
    )
    return {
        "bridge with levels": Network(
            {
                **lifetimes,
                "b": ("s", "y", {2: 0.7, 1: 0.2, 0: 0.1}),
                "e": ("y", "t", wears),
            },
            "s",
            "t",
            nodes={"x": E([0.01])},
            capacity={"a": 3, "x": {2: 0.6, 4: 0.4}},
        ),
        "repaired bridge with levels": Network(
            {
                **repaired,
                "b": ("s", "y", pump),
                "e": ("y", "t", {**repaired["e"][2], "reliability": wears}),
            },
            "s",
            "t",
            nodes={"x": hub},
            capacity={"a": 3, "x": {2: 0.6, 4: 0.4}},
        ),
        "capacity bridge": Network(
            lifetimes, "s", "t", nodes={"x": E([0.01])}, capacity=capacity
        ),
        "repaired capacity bridge": Network(
            repaired, "s", "t", nodes={"x": hub}, capacity=capacity
        ),
        "directed capacity bridge": Network(
            lifetimes, "s", "t", directed=True, capacity=capacity
        ),
        "repaired bridge": Network(repaired, "s", "t", nodes={"x": hub}),
        # Repaired links beside a probability and a life that is not
        # repaired (no long run), and beside a probability alone; a link
        # whose hidden failures are found by tests.
        "mixed bridge": Network(
            {**repaired, "c": ("x", "y", 0.05), "e": lifetimes["e"]},
            "s",
            "t",
            capacity=capacity,
        ),
        "repaired bridge with a probability": Network(
            {**repaired, "c": ("x", "y", 0.05)}, "s", "t", capacity=capacity
        ),
        "tested bridge": Network(
            {
                **repaired,
                "c": (
                    "x",
                    "y",
                    {
                        "reliability": E([0.002]),
                        "repairability": E([0.5]),
                        "inspection": {"interval": 40.0},
                    },
                ),
            },
            "s",
            "t",
        ),
        "repaired all terminals": Network(repaired, terminals="all"),
        "three terminals": Network(
            lifetimes, terminals=["s", "t", "x"], nodes={"x": E([0.01])}
        ),
        "all terminals": Network(
            lifetimes, terminals="all", nodes={"x": E([0.01])}
        ),
        "fixed all terminals": Network(
            {
                name: (u, v, 0.05 + 0.01 * i)
                for i, (name, (u, v)) in enumerate(BRIDGE_LINKS.items())
            },
            terminals="all",
        ),
        "directed": Network(
            lifetimes, "s", "t", nodes={"x": E([0.01])}, directed=True
        ),
        "directed three terminals": Network(
            lifetimes,
            source="s",
            terminals=["t", "y"],
            nodes={"x": E([0.01])},
            directed=True,
        ),
        "directed all terminals": Network(
            lifetimes, source="s", terminals="all", directed=True
        ),
        "directed with a cycle": Network(
            {**lifetimes, "back": ("y", "x", W([90, 1.5]))},
            "s",
            "t",
            nodes={"x": E([0.01])},
            directed=True,
        ),
        "repaired directed all terminals": Network(
            repaired, source="s", terminals="all", directed=True
        ),
        "bridge": Network(
            {
                name: (u, v, W([100 + 10 * i, 1.5]))
                for i, (name, (u, v)) in enumerate(BRIDGE_LINKS.items())
            },
            "s",
            "t",
            nodes={"x": E([0.01])},
        ),
        "fixed bridge": Network(
            {
                name: (u, v, 0.05 + 0.01 * i)
                for i, (name, (u, v)) in enumerate(BRIDGE_LINKS.items())
            },
            "s",
            "t",
        ),
    }


@pytest.mark.parametrize("name", sorted(networks()))
def test_every_network_method_does_what_the_report_says(name):
    net = networks()[name]
    report = net.analysis_routes()
    assert set(NETWORK_CALLS) == set(report)
    for method, call in NETWORK_CALLS.items():
        behaves_as_reported(report[method], lambda: call(net))


def test_the_network_report_covers_every_public_analysis():
    public = {
        name
        for name, _ in inspect.getmembers(Network, callable)
        if not name.startswith("_")
    }
    assert set(networks()["bridge"].analysis_routes()) == public - {
        "analysis_routes",
        "from_dict",
        "from_json",
        "levers",
        "to_dict",
        "to_json",
        "to_rbd",
        "with_levers",
    }


@pytest.mark.parametrize("cls", [NonRepairableRBD, RepairableRBD])
def test_the_report_covers_every_public_analysis(cls):
    # Everything public but building, saving and the structure itself.
    not_analyses = {
        "analysis_routes",
        "from_dict",
        "from_json",
        "to_dict",
        "to_json",
        "find_irrelevant_components",
        "get_all_path_sets",
        "get_min_cut_sets",
        "get_min_path_sets",
        "minimal_cut_sets",
        "minimal_path_sets",
        "structure_summary",
        "count_minimal_cut_sets",
        "count_minimal_path_sets",
        "core_structure",
        "junctions",
        "crew_jobs",
        "crews_couple",
        "get_non_analytic_nodes",
        "held_probabilities",
        "is_analytically_solvable",
        "is_system_working",
        "levers",
        "node_names",
        "spec",
        "system_timeline",
        "with_intervals",
        "with_levers",
    }
    public = {
        name
        for name, _ in inspect.getmembers(cls, callable)
        if not name.startswith("_")
    }
    rbd = next(
        iter(
            (
                nonrepairable_kinds()
                if cls is NonRepairableRBD
                else repairable_kinds()
            ).values()
        )
    )
    assert set(rbd.analysis_routes()) == public - not_analyses


def uncertain_block(mission):
    """A block's life known to within 5%: the first of its parameters,
    outside the common-cause groups."""
    lever = next(v for v in mission.levers() if v.key in mission.components)
    spread = st.uniform(0.95 * lever.value, 0.1 * lever.value)
    return {lever.key: {lever.name: spread}}


PHASED_CALLS = {
    **{
        name: (lambda name: lambda mission: getattr(mission, name)())(name)
        for name in (
            "reliability",
            "unreliability",
            "sf",
            "ff",
            "phase_failure_probabilities",
            "birnbaum_importance",
            "improvement_potential",
            "risk_achievement_worth",
            "risk_reduction_worth",
            "criticality_importance",
            "fussell_vesely",
            "differential_importance",
            "joint_importance",
            "barlow_proschan_importance",
            "parameter_sensitivity",
            "importances",
            "mean_time_to_failure",
            "tornado",
            "structural_importance",
        )
    },
    "df": lambda mission: mission.df([0.0, mission.duration]),
    "bx_life": lambda mission: mission.bx_life(1e-9),
    "reliability_interval": (
        lambda mission: mission.reliability_interval(200, seed=1)
    ),
    "expected_mission_time": (
        lambda mission: mission.expected_mission_time(mc_samples=200, seed=1)
    ),
    "reliability_over_time": (
        lambda mission: mission.reliability_over_time(
            [0.0, mission.duration], mc_samples=200, seed=1
        )
    ),
    "failure_drivers": (
        lambda mission: mission.failure_drivers(mc_samples=200, seed=1)
    ),
    "summary": lambda mission: mission.summary(mc_samples=200, seed=1),
    "compare": lambda mission: mission.compare(
        mission, mc_samples=2000, seed=1
    ),
    "sf_uncertainty": lambda mission: mission.sf_uncertainty(
        None, uncertain_block(mission), n_draws=2, seed=1
    ),
    "phase_failure_probabilities_uncertainty": (
        lambda mission: mission.phase_failure_probabilities_uncertainty(
            uncertain_block(mission), n_draws=2, seed=1
        )
    ),
    "bx_life_uncertainty": lambda mission: mission.bx_life_uncertainty(
        1e-9, uncertain_block(mission), n_draws=2, seed=1
    ),
    "mean_time_to_failure_uncertainty": (
        lambda mission: mission.mean_time_to_failure_uncertainty(
            uncertain_block(mission), n_draws=2, seed=1
        )
    ),
    "expected_mission_time_uncertainty": (
        lambda mission: mission.expected_mission_time_uncertainty(
            uncertain_block(mission), n_draws=2, seed=1
        )
    ),
    "uncertainty_importance": (
        lambda mission: mission.uncertainty_importance(
            None, uncertain_block(mission)
        )
    ),
}


def mission():
    """A mission of a bridge then a vote (see ``test_phased_mission``)."""
    from repyability.tests.test_phased_mission import BRIDGE, VOTE

    return PhasedMission([("up", 30.0, BRIDGE), ("on", 30.0, VOTE)])


@pytest.mark.parametrize(
    "limit, expected",
    [
        (None, {"exact", "numerical", "simulated"}),
        (5, {"refused", "simulated"}),
    ],
    ids=["worked out", "too large"],
)
def test_every_mission_method_does_what_the_report_says(
    limit, expected, monkeypatch
):
    # A mission's analyses are exact (numerical where integrated or
    # differenced), or refused once its decision diagram passes the
    # limit, and its interval simulated (#316).
    if limit is not None:
        monkeypatch.setattr(phased_mission, "MAX_NODES", limit)
    phased = mission()
    report = phased.analysis_routes()
    assert {route.route for route in report.values()} == expected
    for method, call in PHASED_CALLS.items():
        behaves_as_reported(report[method], lambda: call(phased))
    assert set(PHASED_CALLS) == set(report)


@pytest.mark.parametrize("name", sorted(mission_kinds()))
def test_every_mission_with_settings_does_what_the_report_says(name):
    # A mission drawn as one diagram: exact with blocks guaranteed, not
    # needed or at a phase's covariates; simulated with one on standby.
    phased = mission_kinds()[name]
    report = phased.analysis_routes()
    for method, call in PHASED_CALLS.items():
        behaves_as_reported(report[method], lambda: call(phased))
    assert set(PHASED_CALLS) == set(report)


def test_the_mission_report_covers_every_public_analysis():
    # Everything public but the report itself and the structure.
    public = {
        name
        for name, _ in inspect.getmembers(PhasedMission, callable)
        if not name.startswith("_")
    }
    assert set(mission().analysis_routes()) == public - {
        "analysis_routes",
        "from_diagram",
        "minimal_cut_sets",
        "from_dict",
        "from_json",
        "to_dict",
        "to_json",
        "levers",
        "with_levers",
    }


#: The rate of the campaigns' component c, known to within 5%.
KNOWN_RATE = {"c": {"failure_rate": st.uniform(0.00105, 0.00012)}}

CAMPAIGN_CALLS = {
    "completion": lambda campaign: campaign.completion(),
    "failures": lambda campaign: campaign.failures(),
    "states": lambda campaign: campaign.states(),
    "missions_completed": lambda campaign: campaign.missions_completed(),
    "hand_off": lambda campaign: campaign.hand_off(campaign.legs[0].name),
    "completion_uncertainty": lambda campaign: (
        campaign.completion_uncertainty(KNOWN_RATE, n_draws=2, seed=1)
    ),
    "missions_completed_uncertainty": lambda campaign: (
        campaign.missions_completed_uncertainty(KNOWN_RATE, n_draws=2, seed=1)
    ),
    "failures_uncertainty": lambda campaign: (
        campaign.failures_uncertainty(KNOWN_RATE, n_draws=2, seed=1)
    ),
}


@pytest.mark.parametrize("name", sorted(campaign_kinds()))
def test_every_campaign_method_does_what_the_report_says(name):
    campaign = campaign_kinds()[name]
    report = campaign.analysis_routes()
    for method, call in CAMPAIGN_CALLS.items():
        behaves_as_reported(report[method], lambda: call(campaign))
    assert set(CAMPAIGN_CALLS) == set(report)


def test_the_campaign_report_covers_every_public_analysis():
    public = {
        name
        for name, _ in inspect.getmembers(Campaign, callable)
        if not name.startswith("_")
    }
    report = campaign_kinds()["no stock"].analysis_routes()
    assert set(report) == public - {"analysis_routes"}


def test_a_campaign_s_routes_follow_its_stock():
    kinds = campaign_kinds()
    found = {
        name: {m: route.route for m, route in kind.analysis_routes().items()}
        for name, kind in kinds.items()
    }
    # A range over the lives' uncertainty is drawn where the value itself
    # is exact, and refused where that is.
    exact = {
        name: "simulated" if name.endswith("_uncertainty") else "exact"
        for name in CAMPAIGN_CALLS
    }
    uncompleted = {
        "completion": "refused",
        "completion_uncertainty": "refused",
    }
    assert found["no stock"] == found["periods"] == exact
    assert found["a part of its own in stock"] == {**exact, **uncompleted}
    assert found["a kit for several places"] == {
        **dict.fromkeys(CAMPAIGN_CALLS, "refused"),
        "hand_off": "exact",
    }
    assert found["repairs in their window"] == {**exact, **uncompleted}
    assert (
        found["repairs that can overrun"] == found["a kit for several places"]
    )


PROGRAMME_CALLS = {
    "spares_demand": lambda programme: programme.spares_demand(96.0),
    "simulate": lambda programme: (
        programme.simulate(96.0, mc_samples=4, seed=1)
    ),
    "spares_stock": lambda programme: (
        programme.spares_stock(96.0, flown=0.5, mc_samples=4, seed=1)
    ),
}


@pytest.mark.parametrize("name", sorted(programme_kinds()))
def test_every_programme_method_does_what_the_report_says(name):
    programme = programme_kinds()[name]
    report = programme.analysis_routes()
    for method, call in PROGRAMME_CALLS.items():
        behaves_as_reported(report[method], lambda: call(programme))
    assert set(PROGRAMME_CALLS) == set(report)


def test_the_programme_report_covers_every_public_analysis():
    public = {
        name
        for name, _ in inspect.getmembers(MissionProgramme, callable)
        if not name.startswith("_")
    }
    assert set(PROGRAMME_CALLS) == public - {"analysis_routes"}


def test_a_programme_s_routes_follow_what_hides_and_what_is_held():
    found = {
        name: tuple(
            kind.analysis_routes()[method].route for method in PROGRAMME_CALLS
        )
        for name, kind in programme_kinds().items()
    }
    unheld = ("exact", "simulated", "refused")
    held = ("refused", "simulated", "simulated")
    assert found == {
        "nothing lacking": unheld,
        "scheduled work": unheld,
        "hidden, checked each time": unheld,
        "crews and a shelf": ("exact", "simulated", "simulated"),
        "hidden, checked now and then": held,
        "standby": held,
    }


def test_nodes_are_routed_by_how_their_reliability_is_found():
    unit = W([100, 2])
    cases = [
        (unit, routes.EXACT),
        (StandbyModel([E([0.01])] * 3, k=2), routes.EXACT),
        (StandbyModel([unit, unit]), routes.NUMERICAL),
        (StandbyModel([unit] * 3, k=2), routes.NUMERICAL),
        (StandbyModel([unit] * 2, dormancy_factor=0.5), routes.NUMERICAL),
        (StandbyModel([unit] * 3, k=2, dormancy_factor=1.0), routes.EXACT),
        (StandbyModel([unit] * 3, k=2, dormancy_factor=0.5), routes.NUMERICAL),
        (only_simulated(), routes.REFUSED),
        (RepeatedStandbyNode(unit, 3), routes.NUMERICAL),
        (RepeatedNode(unit, 3, "series"), routes.EXACT),
        (DegradingNode([(1.0, unit), (0.5, unit)]), routes.NUMERICAL),
    ]
    for model, expected in cases:
        assert routes.model_route(model)[0] == expected, model


def test_a_node_with_no_reliability_is_named_and_the_rest_stay_exact():
    rbd = nonrepairable_kinds()["simulated standby"]
    report = rbd.analysis_routes()
    assert report["sf"].route == routes.REFUSED
    assert report["sf"].nodes == ("a",)
    assert "no exact or numerical reliability" in report["sf"].reason
    assert report["random"].route == routes.SIMULATED
    assert report["unreliability_interval"].route == routes.SIMULATED
    assert report["structural_importance"].route == routes.EXACT
    assert rbd.get_non_analytic_nodes() == {"a": "StandbyModel"}
    exact = nonrepairable_kinds()["convolved standby"]
    assert exact.analysis_routes()["sf"].route == routes.NUMERICAL
    assert exact.is_analytically_solvable()


def test_common_cause_groups_refuse_what_does_not_model_them():
    report = nonrepairable_kinds()["common cause"].analysis_routes()
    assert report["sf"].route == routes.EXACT
    assert report["birnbaum_importance"].route == routes.EXACT
    assert report["allocate_redundancy"].route == routes.EXACT
    assert report["parameter_sensitivity"].route == routes.NUMERICAL
    assert report["sf_given_state"].route == routes.REFUSED
    assert report["mean"].route == routes.REFUSED
    assert (
        "sampled independently"
        in report["mean_time_to_failure_interval"].reason
    )


def test_the_repairable_report_names_the_refusing_component(monkeypatch):
    from repyability.rbd import _compiled

    monkeypatch.setattr(_compiled, "available", lambda: True)
    report = repairable_kinds()[
        "tested, as long as the interval"
    ].analysis_routes()
    assert report["mean_availability"].route == routes.REFUSED
    assert report["mean_availability"].nodes == ("a",)
    assert report["availability"].route == routes.SIMULATED
    # numba's own loop simulates tests (#155), not imperfect repair.
    assert report["availability"].engine == "numba"
    imperfect = repairable_kinds()["imperfect repair"].analysis_routes()
    assert imperfect["availability"].engine == "python"
    assert "imperfect repair" in imperfect["availability"].engine_reason


def test_maintenance_makes_the_long_run_numerical():
    for name in (
        "age replacement, priced",
        "block replacement",
        "tested, Weibull",
    ):
        report = repairable_kinds()[name].analysis_routes()
        assert report["mean_availability"].route == routes.NUMERICAL
        assert report["mean_availability"].nodes == ("a",)
    report = repairable_kinds()["tested, constant rate"].analysis_routes()
    assert report["mean_availability"].route == routes.EXACT


def test_a_life_with_no_mean_refuses_the_long_run():
    report = repairable_kinds()["simulated standby life"].analysis_routes()
    assert report["mean_availability"].route == routes.REFUSED
    assert report["mean_availability"].nodes == ("a",)
    assert (
        "mean(method='simulate', mc_samples=..., seed=...)"
        in report["mean_availability"].reason
    )
    assert report["availability"].route == routes.SIMULATED


def test_the_engine_is_the_one_auto_would_run(monkeypatch):
    from repyability.rbd import _compiled

    plain = repairable_kinds()["koon"]
    monkeypatch.setattr(_compiled, "available", lambda: False)
    route = plain.analysis_routes()["availability"]
    assert route.engine == "python"
    assert "not installed" in route.engine_reason
    monkeypatch.setattr(_compiled, "available", lambda: True)
    assert plain.analysis_routes()["availability"].engine == "numba"
    with_capacities = repairable_kinds()["capacities"]
    capacities = with_capacities.analysis_routes()
    # numba's own loop follows capacities (#155).
    assert capacities["availability"].engine == "numba"
    priced = RepairableRBD(
        **{**with_capacities._init_args, "downtime_cost_rate": 1.0}
    )
    assert priced.analysis_routes()["cost"].engine == "numba"


def test_a_load_sharing_group_is_simulated_only_where_many_may_be_lost():
    rng = np.random.default_rng(0)
    load = rng.uniform(0.5, 2.0, size=400)
    x = rng.exponential(scale=100.0 / np.exp(0.6 * (load - 1.0)), size=400)
    exponential = surv.ExponentialAFT.fit(x + 1e-3, Z=load.reshape(-1, 1))
    weibull = surv.WeibullAFT.fit(
        rng.weibull(2.0, size=400) * 80.0 / np.exp(0.4 * (load - 1)) + 1e-3,
        Z=load.reshape(-1, 1),
    )
    closed = LoadSharingModel([exponential] * 2, load=2.0)
    identical = LoadSharingModel([weibull] * 2, load=2.0)
    unlike = exponential.with_params([0.005, 1.0])
    chain = LoadSharingModel([exponential] * 4 + [unlike], load=2.0)
    different = LoadSharingModel([weibull, exponential], load=2.0)
    several = LoadSharingModel([weibull] * 5 + [exponential], load=2.0)
    many = LoadSharingModel([weibull] * 6 + [exponential], load=2.0)
    assert routes.model_route(closed)[0] == routes.EXACT
    assert routes.model_route(identical)[0] == routes.NUMERICAL
    assert routes.model_route(chain)[0] == routes.EXACT
    assert routes.model_route(different)[0] == routes.NUMERICAL
    assert routes.model_route(several)[0] == routes.NUMERICAL
    assert routes.model_route(many)[0] == routes.REFUSED


def test_a_route_reads_as_a_sentence():
    route = AnalysisRoute(
        routes.SIMULATED, "A simulation.", engine="python", engine_reason="x"
    )
    assert str(route) == "simulated: A simulation. Engine: python (x)."


def test_the_guide_s_table_agrees_with_the_report():
    # The saving guide's table gives each method's route on a diagram of
    # plain components: the report must give the same, for each class
    # the method is on.
    guide = source("docs/guide/saving.md")
    section = guide.read_text().split("## What is exact and what is simulated")
    table = section[1].split("\n## ")[0]
    life, repair = W([500, 1.5]), E([0.5])
    capacity = {"a": 5.0, "b": 5.0, "c": 10.0}
    plain = {
        NonRepairableRBD: nonrepairable_kinds()["capacities"],
        RepairableRBD: RepairableRBD(
            EDGES,
            {n: {"reliability": life, "repairability": repair} for n in "abc"},
            capacity=capacity,
            downtime_cost_rate=1.0,  # priced: the cost analyses refuse else
        ),
    }
    reports = {cls: rbd.analysis_routes() for cls, rbd in plain.items()}
    # Refused where downtime is priced and a system can do without a part,
    # as the table says: the route of a system that needs them all.
    series = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {"a": {"reliability": life, "repairability": repair}},
        downtime_cost_rate=1.0,
    )
    assert reports[RepairableRBD]["repair_levels"].route == routes.REFUSED
    reports[RepairableRBD]["repair_levels"] = series.analysis_routes()[
        "repair_levels"
    ]
    checked = 0
    for line in table.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 3 or cells[1] not in routes._RANK:
            continue
        for name in re.findall(r"`(\w+)`", cells[0]):
            for cls, report in reports.items():
                if hasattr(cls, name):
                    assert report[name].route == cells[1], (cls, name)
                    checked += 1
    assert checked >= 30


def test_the_readme_says_what_is_simulated():
    # The README's table of what is simulated: each situation it lists is
    # routed as it says, on a diagram of that kind. When a route changes
    # (say, warm standby made exact), the README must change with it.
    readme = source("README.md").read_text()
    nonrepairable, repairable = nonrepairable_kinds(), repairable_kinds()
    missions, campaigns = mission_kinds(), campaign_kinds()
    programmes, trees = programme_kinds(), fault_tree_kinds()

    def alone(node):
        return NonRepairableRBD([("s", "a"), ("a", "t")], {"a": node})

    unit = W([100, 2])
    rng = np.random.default_rng(0)
    load = rng.uniform(0.5, 2.0, size=400)
    weibull = surv.WeibullAFT.fit(
        rng.weibull(2.0, size=400) * 80.0 / np.exp(0.4 * (load - 1)) + 1e-3,
        Z=load.reshape(-1, 1),
    )
    x = rng.exponential(scale=100.0 / np.exp(0.6 * (load - 1.0)), size=400)
    exponential = surv.ExponentialAFT.fit(x + 1e-3, Z=load.reshape(-1, 1))
    pair = LoadSharingModel([weibull, exponential], load=2.0)
    several = LoadSharingModel([weibull] * 5 + [exponential], load=2.0)
    sharing = LoadSharingModel([weibull] * 6 + [exponential], load=2.0)
    unlike = [W([80 + 5 * i, 1.5]) for i in range(6)]
    plain, ccf = nonrepairable["plain"], nonrepairable["common cause"]
    crew = repairable["one repair crew, exponential"]
    group = repairable["standby group"]
    replaced = repairable["imperfect repair, replaced at its failures"]
    settles = repairable["imperfect repair that settles"]
    minimal = repairable["minimal repair in no time"]
    timed_minimal = repairable["minimal repair, repairs that take time"]
    tested_group = repairable["common cause, tested"]
    revealed_group = repairable["common cause, revealed"]
    timed_group = repairable["common cause, timed tests and repairs"]
    general_group = repairable["common cause, tests and repairs of any length"]
    # A unit dead on arrival, repaired and block replaced in no time (#322).
    dead_on_arrival = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": W([100, 2], f0=0.1),
                "repairability": "instant",
                "preventive": {"interval": 60.0, "policy": "block"},
            }
        },
    )
    # Six units that wear, each in its own way, side by side.
    crowd = RepairableRBD(
        [("s", unit) for unit in "abcdef"]
        + [(unit, "t") for unit in "abcdef"],
        {
            unit: {
                "reliability": W([100.0 + i, 2.0]),
                "repairability": W([10.0 + i, 2.0]),
            }
            for i, unit in enumerate("abcdef")
        },
    )
    claims = {
        "Sampled lifetimes or histories, and distributions or percentiles "
        "of an outcome over a window": [
            (plain, "random", "simulated"),
            (repairable["costed_pairs"], "availability", "simulated"),
            (repairable["costed_pairs"], "simulate_timelines", "simulated"),
            (repairable["maintained"], "simulate_timelines", "simulated"),
            (repairable["costed_pairs"], "expected_events", "numerical"),
            (repairable["costed_pairs"], "expected_cost", "numerical"),
            (repairable["capacities"], "mission_capacity", "numerical"),
        ],
        "The reliability and mean time to the first failure of a "
        "repairable system with maintenance on condition, in groups or at "
        "shutdowns, or with too many lives and repairs that are not "
        "exponential in one redundant part": [
            (rbd, analysis, route)
            for rbd in (
                repairable["replaced on condition"],
                repairable["grouped block replacements"],
                crowd,
            )
            for analysis, route in (
                ("first_failure_sf", "refused"),
                ("mean_time_to_first_failure", "refused"),
                ("first_failure_bounds", "numerical"),
                ("mean_time_to_first_failure_bound", "numerical"),
            )
        ]
        + [
            (repairable[name], analysis, "numerical")
            for name in (
                "identical units, parallel",
                "common cause, revealed",
                "standby group",
                "fitted life",
                "koon",
                "instrument air",
                "inspected",
                "block replacement",
                "age replacement, priced",
            )
            for analysis in ("first_failure_sf", "mean_time_to_first_failure")
        ],
        "Comparing two designs (`compare`)": [
            (plain, "compare", "numerical"),
            (repairable["costed_pairs"], "compare", "numerical"),
            (nonrepairable["simulated standby"], "compare", "simulated"),
            (settles, "compare", "simulated"),
            (repairable["imperfect repair"], "compare", "numerical"),
        ],
        "What is delivered against a demand that varies over time "
        "(`delivery`)": [
            (repairable["capacities"], "delivery", "numerical"),
            (repairable["repair crews on shifts"], "delivery", "simulated"),
            (repairable["maintained"], "delivery", "refused"),
        ],
        "The uncertainty from fitted component parameters "
        "(`sf_uncertainty`, `mean_uncertainty`, `bx_life_uncertainty`, "
        "`time_to_reliability_uncertainty`; for a repairable system "
        "`mean_availability_uncertainty`, `point_availability_uncertainty`, "
        "`mission_availability_uncertainty`, "
        "`expected_cost_rate_uncertainty`; for a mission `sf_uncertainty`, "
        "`phase_failure_probabilities_uncertainty`, `bx_life_uncertainty`, "
        "`mean_time_to_failure_uncertainty`, "
        "`expected_mission_time_uncertainty`; for a campaign "
        "`completion_uncertainty`, `missions_completed_uncertainty`, "
        "`failures_uncertainty`)": [
            (plain, name, "simulated")
            for name in (
                "sf_uncertainty",
                "mean_uncertainty",
                "bx_life_uncertainty",
                "time_to_reliability_uncertainty",
            )
        ]
        + [
            (repairable["costed_pairs"], name, "simulated")
            for name in (
                "mean_availability_uncertainty",
                "point_availability_uncertainty",
                "mission_availability_uncertainty",
                "expected_cost_rate_uncertainty",
            )
        ]
        + [
            (missions[kind], name, route)
            for kind, route in (
                ("standby_repair_exact", "simulated"),
                ("standby_repair", "refused"),
            )
            for name in (
                "sf_uncertainty",
                "phase_failure_probabilities_uncertainty",
                "bx_life_uncertainty",
                "mean_time_to_failure_uncertainty",
                "expected_mission_time_uncertainty",
            )
        ]
        + [
            (campaigns[kind], name, route)
            for kind, route in (
                ("no stock", "simulated"),
                ("a kit for several places", "refused"),
            )
            for name in (
                "completion_uncertainty",
                "missions_completed_uncertainty",
                "failures_uncertainty",
            )
        ],
        "Small failure probabilities, with a node only simulations take": [
            (nonrepairable["simulated standby"], "ff", "refused"),
            (
                nonrepairable["simulated standby"],
                "unreliability_interval",
                "simulated",
            ),
            (plain, "ff", "exact"),
        ],
        "Standby with four or more units operating and more than five spares"
        " that differ, of non-exponential units, and load sharing of "
        "different units of which more than five can be lost": [
            (nonrepairable["simulated standby"], "sf", "refused"),
            (nonrepairable["simulated standby"], "random", "simulated"),
            (nonrepairable["numerical warm standby"], "sf", "numerical"),
            (
                alone(StandbyModel([unit] * 2, dormancy_factor=0.5)),
                "sf",
                "numerical",
            ),
            (
                alone(StandbyModel([unit] * 2, dormancy_factor=1.0)),
                "sf",
                "exact",
            ),
            (
                alone(StandbyModel([unit] * 3 + unlike[:5], k=3)),
                "sf",
                "numerical",
            ),
            (alone(StandbyModel([unit] * 4 + unlike, k=4)), "sf", "refused"),
            (alone(StandbyModel([unit] * 3 + unlike, k=3)), "sf", "numerical"),
            (alone(StandbyModel([unit] * 2 + unlike, k=2)), "sf", "numerical"),
            (alone(StandbyModel([unit] * 3, k=2)), "sf", "numerical"),
            (
                alone(
                    StandbyModel([unit, W([80, 1.5]), unit, W([90, 3])], k=3)
                ),
                "sf",
                "numerical",
            ),
            (
                alone(
                    StandbyModel([unit, W([80, 1.5]), unit, W([90, 3])], k=2)
                ),
                "sf",
                "numerical",
            ),
            (
                alone(
                    StandbyModel(
                        [unit] * 3 + [W([80, 1.5])], k=2, dormancy_factor=0.5
                    )
                ),
                "sf",
                "numerical",
            ),
            (alone(sharing), "sf", "refused"),
            (alone(sharing), "random", "simulated"),
            (alone(pair), "sf", "numerical"),
            (alone(several), "sf", "numerical"),
        ],
        "Anything such a node is part of": [
            (nonrepairable["nested"], "sf", "refused"),
            (nonrepairable["nested"], "random", "simulated"),
        ],
        "Common-cause groups: analyses given ages for members of different "
        "ages or a group splitting a failure probability, and the MTTF of "
        "such a group": [
            (nonrepairable["common cause by rate"], "sf_given_state", "exact"),
            (
                nonrepairable["common cause by rate"],
                "remaining_life",
                "numerical",
            ),
            (ccf, "sf", "exact"),
            (ccf, "birnbaum_importance", "exact"),
            (ccf, "fussell_vesely", "exact"),
            (ccf, "allocate_redundancy", "exact"),
            (ccf, "parameter_sensitivity", "numerical"),
            (ccf, "sf_uncertainty", "simulated"),
            (nonrepairable["common cause by rate"], "mean", "numerical"),
            (
                nonrepairable["common cause by rate"],
                "mean_uncertainty",
                "simulated",
            ),
            (nonrepairable["common cause by rate"], "random", "simulated"),
        ]
        + [
            (ccf, name, "refused")
            for name in ("mean", "mean_uncertainty", "sf_given_state")
        ],
        "Phased missions and networks too large for their decision "
        "diagrams": [],
        "Phased missions with blocks repaired during their phases, or on "
        "standby": [
            (missions["repair_exact"], "reliability", "exact"),
            (missions["repair_exact"], "birnbaum_importance", "exact"),
            (missions["repair_exact"], "fussell_vesely", "refused"),
            (missions["repair"], "reliability", "refused"),
            (missions["repair"], "reliability_interval", "simulated"),
            (missions["repair"], "summary", "simulated"),
            (missions["standby_exact"], "reliability", "exact"),
            (missions["standby"], "reliability", "refused"),
            (missions["standby"], "summary", "simulated"),
        ],
        "Campaigns: legs that swap failed components from a stock or "
        "repair them between missions": [
            (campaigns["no stock"], "completion", "exact"),
            (campaigns["no stock"], "failures", "exact"),
            (campaigns["no stock"], "states", "exact"),
            (campaigns["periods"], "completion", "exact"),
            (campaigns["a part of its own in stock"], "completion", "refused"),
            (campaigns["a part of its own in stock"], "failures", "exact"),
            (campaigns["a part of its own in stock"], "states", "exact"),
            (campaigns["a kit for several places"], "completion", "refused"),
            (campaigns["a kit for several places"], "failures", "refused"),
            (campaigns["a kit for several places"], "states", "refused"),
            (campaigns["repairs in their window"], "completion", "refused"),
            (campaigns["repairs in their window"], "failures", "exact"),
            (
                campaigns["repairs in their window"],
                "missions_completed",
                "exact",
            ),
            (campaigns["repairs that can overrun"], "failures", "refused"),
        ],
        "Mission programmes: a fleet's missions over time, its ground work "
        "and its spares": [
            (programmes["nothing lacking"], "spares_demand", "exact"),
            (programmes["scheduled work"], "spares_demand", "exact"),
            (
                programmes["hidden, checked each time"],
                "spares_demand",
                "exact",
            ),
            (
                programmes["hidden, checked now and then"],
                "spares_demand",
                "refused",
            ),
            (programmes["standby"], "spares_demand", "refused"),
            (programmes["nothing lacking"], "simulate", "simulated"),
            (programmes["crews and a shelf"], "simulate", "simulated"),
            (programmes["crews and a shelf"], "spares_stock", "simulated"),
        ],
        "Fault trees whose repaired events are under dynamic gates, or wait "
        "for a repair crew": [
            (trees["repaired, dynamic"], "point_unavailability", "numerical"),
            (trees["repaired, dynamic"], "system_failure_frequency", "exact"),
            (trees["repaired, dynamic"], "availability", "simulated"),
            (trees["repaired, one crew"], "expected_failures", "numerical"),
            (trees["repaired, one crew"], "system_failure_frequency", "exact"),
            *(
                (trees["repaired, dynamic, other lives"], analysis, route)
                for analysis, route in (
                    ("point_unavailability", "refused"),
                    ("system_failure_frequency", "refused"),
                    ("availability", "simulated"),
                )
            ),
        ],
        "Block diagrams too meshed for their decision diagrams": [
            (nonrepairable["too meshed"], "random", "simulated"),
            (
                nonrepairable["too meshed"],
                "mean_time_to_failure_interval",
                "simulated",
            ),
            (nonrepairable["too meshed"], "sf", "refused"),
            (repairable["too meshed"], "availability", "simulated"),
            (repairable["too meshed"], "cost", "simulated"),
            (repairable["too meshed"], "simulate_timelines", "simulated"),
            (repairable["too meshed"], "mean_availability", "refused"),
            (repairable["too meshed"], "point_availability", "refused"),
        ],
        "Common-cause groups in a repairable diagram": [
            (repairable["shocks, revealed"], "availability", "simulated"),
            *(
                (repairable[kind], name, "numerical")
                for kind in (
                    "shocks, revealed",
                    "common cause, log-normal repairs",
                )
                for name in (
                    "mean_availability",
                    "birnbaum_importance",
                    "point_availability",
                )
            ),
            (
                repairable["common cause, log-normal repairs"],
                "expected_cost",
                "numerical",
            ),
            (repairable["shocks, tested"], "availability", "simulated"),
            (repairable["shocks, tested"], "point_availability", "refused"),
            (timed_group, "mean_availability", "numerical"),
            (timed_group, "birnbaum_importance", "numerical"),
            (timed_group, "point_availability", "numerical"),
            (timed_group, "system_failure_frequency", "numerical"),
            (timed_group, "availability", "simulated"),
            (general_group, "mean_availability", "numerical"),
            (general_group, "point_availability", "numerical"),
            (general_group, "availability", "simulated"),
            (tested_group, "mean_availability", "exact"),
            (tested_group, "system_failure_frequency", "exact"),
            (tested_group, "birnbaum_importance", "exact"),
            (tested_group, "allocate_redundancy", "exact"),
            (tested_group, "availability_allocation", "exact"),
            (tested_group, "point_availability", "numerical"),
            (tested_group, "expected_cost", "numerical"),
            (tested_group, "availability", "simulated"),
            (tested_group, "simulate_timelines", "simulated"),
            (revealed_group, "mission_availability", "numerical"),
            (tested_group, "cost", "simulated"),
            (revealed_group, "availability", "simulated"),
            (
                repairable["common cause, Weibull"],
                "mean_availability",
                "refused",
            ),
            (repairable["common cause, Weibull"], "availability", "refused"),
        ],
        "Shared repair crews": [
            (crew, "mean_availability", "exact"),
            (crew, "birnbaum_importance", "exact"),
            (crew, "point_availability", "numerical"),
            (crew, "expected_cost", "numerical"),
            (crew, "point_capacity", "numerical"),
            (crew, "allocate_redundancy", "exact"),
            (crew, "availability_allocation", "refused"),
            *(
                (repairable["one repair crew"], analysis, "numerical")
                for analysis in (
                    "mean_availability",
                    "birnbaum_importance",
                    "point_availability",
                    "expected_cost",
                )
            ),
            *(
                (repairable["a repair crew with a delay"], analysis, route)
                for analysis, route in (
                    ("mean_availability", "exact"),
                    ("birnbaum_importance", "exact"),
                    ("point_availability", "numerical"),
                )
            ),
            *(
                (repairable["repair crews on shifts"], analysis, route)
                for analysis, route in (
                    ("mean_availability", "refused"),
                    ("point_availability", "refused"),
                    ("availability", "simulated"),
                )
            ),
            (
                repairable["a delay before a limited crew"],
                "mean_availability",
                "refused",
            ),
            (
                repairable["a delay before a limited crew"],
                "availability",
                "simulated",
            ),
            (
                repairable["common cause, one repair crew"],
                "mean_availability",
                "exact",
            ),
            (
                repairable["common cause, one repair crew"],
                "point_availability",
                "numerical",
            ),
        ],
        "Standby groups (a duty unit and its spares, repaired)": [
            (group, "mean_availability", "exact"),
            (group, "birnbaum_importance", "exact"),
            (group, "point_availability", "numerical"),
            (group, "expected_cost", "numerical"),
            (
                repairable["standby group, Weibull"],
                "mean_availability",
                "numerical",
            ),
            (
                repairable["standby group, Weibull"],
                "point_availability",
                "numerical",
            ),
            (
                repairable["warm standby pair, Weibull, failing switch"],
                "point_availability",
                "numerical",
            ),
        ]
        + [
            (
                repairable["standby group of three, two needed, gamma"],
                name,
                "numerical",
            )
            for name in (
                "mean_availability",
                "point_availability",
                "first_failure_sf",
            )
        ],
        "Markov components (states and the rates between them)": [
            (repairable["Markov component"], name, route)
            for name, route in (
                ("mean_availability", "exact"),
                ("birnbaum_importance", "exact"),
                ("system_failure_frequency", "exact"),
                ("point_availability", "numerical"),
                ("expected_events", "numerical"),
                ("expected_cost", "numerical"),
                ("availability", "simulated"),
                ("first_failure_sf", "numerical"),
                ("first_failure_bounds", "numerical"),
                ("spares_demand", "numerical"),
                ("spares_stock", "numerical"),
            )
        ]
        + [
            (repairable["Markov component, capacities"], name, route)
            for name, route in (
                ("capacity_distribution", "exact"),
                ("point_capacity", "numerical"),
                ("mission_capacity", "numerical"),
                ("availability", "simulated"),
            )
        ]
        + [
            (
                repairable["Markov component beside one repair crew"],
                name,
                route,
            )
            for name, route in (
                ("mean_availability", "exact"),
                ("point_availability", "numerical"),
                ("first_failure_sf", "numerical"),
                ("availability", "simulated"),
            )
        ],
        "Components that stop or fail for want of others "
        "(`FunctionalDependency`), or wear faster without them "
        "(`Cascade`)": [
            (repairable[kind], name, route)
            for kind in (
                "dependents that stop",
                "dependents that fail, one repair crew",
                "failures that load others",
                "failures that load others, one repair crew",
            )
            for name, route in (
                ("mean_availability", "exact"),
                ("birnbaum_importance", "exact"),
                ("system_failure_frequency", "exact"),
                ("point_availability", "numerical"),
                ("expected_events", "numerical"),
                ("expected_cost", "numerical"),
                ("first_failure_sf", "numerical"),
                ("availability", "simulated"),
            )
        ]
        + [
            (repairable[kind], name, route)
            for kind in (
                "dependents that fail, Weibull",
                "failures that load others, Weibull",
                "failures that load others, Weibull, one repair crew",
            )
            for name, route in (
                ("mean_availability", "numerical"),
                ("birnbaum_importance", "numerical"),
                ("point_availability", "numerical"),
                ("first_failure_sf", "numerical"),
                ("availability", "simulated"),
                ("cost", "simulated"),
            )
        ]
        + [
            (repairable["dependents that run on"], name, route)
            for name, route in (
                ("mean_availability", "exact"),
                ("point_availability", "numerical"),
                ("availability", "simulated"),
            )
        ]
        + [
            (nonrepairable["dependencies"], name, route)
            for name, route in (
                ("sf", "exact"),
                ("mean", "numerical"),
                ("birnbaum_importance", "exact"),
            )
        ],
        "Opportunistic maintenance (renewals at a group's stops)": [
            (
                repairable["opportunistic maintenance"],
                "mean_availability",
                "refused",
            ),
        ],
        "Imperfect repair (Kijima), with or without replacement at the "
        "*N*-th failure": [
            (repairable["imperfect repair"], "mean_availability", "refused"),
            (repairable["imperfect repair"], "expected_failures", "numerical"),
            (
                repairable["imperfect repair"],
                "point_availability",
                "numerical",
            ),
            (repairable["imperfect repair"], "expected_cost", "numerical"),
            (replaced, "mean_availability", "numerical"),
            (replaced, "expected_cost_rate", "numerical"),
            (replaced, "expected_failures", "refused"),
            (settles, "mean_availability", "exact"),
            (settles, "expected_cost_rate", "exact"),
            (settles, "expected_failures", "refused"),
            (
                repairable["imperfect repair, replaced and maintained"],
                "mean_availability",
                "refused",
            ),
            (minimal, "expected_failures", "numerical"),
            (minimal, "point_availability", "numerical"),
            (minimal, "expected_cost", "numerical"),
            (minimal, "mean_availability", "refused"),
            (timed_minimal, "expected_failures", "numerical"),
            (timed_minimal, "point_availability", "numerical"),
            (timed_minimal, "expected_cost", "numerical"),
            (timed_minimal, "mean_availability", "refused"),
        ],
        "Preventive maintenance that restores a unit only partly (Kijima), "
        "with or without replacement at every *N*-th task": [
            (repairable[name], analysis, route)
            for name in (
                "maintenance restores partly, by age",
                "maintenance restores partly, by age, each third replaces",
            )
            for analysis, route in (
                ("mean_availability", "numerical"),
                ("point_availability", "numerical"),
                ("expected_cost", "numerical"),
                ("birnbaum_importance", "numerical"),
                ("optimal_replacement_intervals", "numerical"),
                ("first_failure_sf", "refused"),
                ("availability", "simulated"),
                ("simulate_timelines", "simulated"),
            )
        ]
        + [
            (repairable[name], analysis, route)
            for name in (
                "imperfect repair, maintenance restores partly",
                "maintenance restores partly, every third replaces",
                "maintenance restores partly, on condition",
            )
            for analysis, route in (
                ("mean_availability", "refused"),
                ("point_availability", "refused"),
                ("expected_cost", "refused"),
                ("availability", "simulated"),
                ("cost", "simulated"),
                ("simulate_timelines", "simulated"),
            )
        ],
        "Shutdowns: outages that hold the system or some blocks off line "
        "for a fixed time, the blocks' work done in them": [
            (repairable[name], analysis, route)
            for name, analysis, route in (
                (
                    "shutdown of the line, tasks at it",
                    "mean_availability",
                    "numerical",
                ),
                (
                    "shutdown of the line, tasks at it",
                    "point_availability",
                    "numerical",
                ),
                (
                    "shutdown of the line, tasks at it",
                    "expected_npv",
                    "numerical",
                ),
                (
                    "shutdown of the line, tasks at it",
                    "availability",
                    "simulated",
                ),
                (
                    "shutdown of the line, tasks at it",
                    "birnbaum_importance",
                    "refused",
                ),
                (
                    "shutdown of some blocks, idle ones paused",
                    "expected_cost",
                    "numerical",
                ),
                (
                    "shutdowns at given times, restoring",
                    "mean_availability",
                    "refused",
                ),
                (
                    "shutdowns at given times, restoring",
                    "expected_cost",
                    "refused",
                ),
                ("shutdowns at given times, restoring", "cost", "simulated"),
                (
                    "outages at given times, renewing",
                    "expected_npv",
                    "numerical",
                ),
                (
                    "outages at given times, renewing",
                    "mean_availability",
                    "refused",
                ),
            )
        ],
        "Planned against unplanned downtime, and the failures a plan "
        "avoids (`maintenance_effect`)": [
            (
                repairable["planned outages, nested and in a pair"],
                "maintenance_effect",
                "numerical",
            ),
            (
                repairable["shutdown of the line, tasks at it"],
                "maintenance_effect",
                "numerical",
            ),
            (
                repairable["planned outages, one repair crew"],
                "maintenance_effect",
                "simulated",
            ),
            (
                repairable["common cause, timed tests and repairs"],
                "maintenance_effect",
                "simulated",
            ),
            (
                repairable["shutdowns at given times, restoring"],
                "maintenance_effect",
                "simulated",
            ),
            (
                repairable["outages at given times, renewing"],
                "maintenance_effect",
                "numerical",
            ),
        ],
        "Replacement on condition by a measured degradation level": [
            (repairable["replaced on condition by level"], name, route)
            for name, route in (
                ("mean_availability", "numerical"),
                ("point_availability", "numerical"),
                ("expected_cost", "numerical"),
                ("availability", "simulated"),
            )
        ],
        "An upgraded part (another life from a time)": [
            (repairable[name], analysis, route)
            for name in (
                "upgraded at a time",
                "upgraded at a time, block-replaced",
                "upgraded at a time, age-replaced",
                "upgraded at a time, tested",
                "upgraded at a time, the unit in service kept",
                "upgraded at a time, block-replaced, the unit in service "
                "kept",
                "upgraded at a time, tested, the unit in service kept",
                "upgraded at a time, tests that take time",
            )
            for analysis, route in (
                ("expected_npv", "numerical"),
                ("point_availability", "numerical"),
                ("availability", "simulated"),
            )
        ],
        "A load that changes with the clock (a covariate schedule or path), "
        "or a duty plan that changes and repairs that take time": [
            (repairable[name], analysis, route)
            for name in (
                "covariate schedule, accelerated failure time",
                "covariate path, proportional hazards",
                "on a duty plan that changes, repaired over a time",
            )
            for analysis, route in (
                ("point_availability", "numerical"),
                ("mission_availability", "numerical"),
                ("expected_events", "numerical"),
                ("failure_frequency", "numerical"),
                ("availability", "simulated"),
                ("mean_availability", "refused"),
            )
        ]
        + [
            (
                repairable["covariate path, proportional hazards"],
                "expected_cost",
                "numerical",
            )
        ]
        + [
            (repairable[name], "expected_events", "refused")
            for name in (
                "covariate schedule, proportional hazards, maintained",
                "on a duty plan that changes, maintained by running hours",
            )
        ],
        'A shelf of spares (a component\'s `"spares"`: a stock reordered '
        "one for one, each order arriving a lead time later)": [
            (repairable[name], analysis, route)
            for name in ("a shelf of spares", "a sub-system's shelf of spares")
            for analysis, route in (
                ("availability", "simulated"),
                ("simulate_timelines", "simulated"),
                ("least_spend_for_downtime", "simulated"),
                ("mean_availability", "refused"),
                ("mission_availability", "refused"),
                ("spares_demand", "refused"),
                ("structural_importance", "exact"),
            )
        ]
        + [
            (repairable["a shelf of spares"], "cost", "simulated"),
            (repairable["a shelf of spares"], "expected_cost", "refused"),
        ],
        "A probability of failing per demand (fail to start) in a "
        "repairable diagram": [
            (repairable["demand"], "mean_availability", "exact"),
            (repairable["demand"], "point_availability", "numerical"),
            (repairable["demand"], "availability", "simulated"),
            (repairable["fixed probability"], "mean_availability", "refused"),
            (repairable["fixed probability"], "availability", "simulated"),
            (repairable["demand times"], "point_availability", "numerical"),
            (repairable["demand times"], "mission_availability", "numerical"),
            (repairable["demand times"], "mean_availability", "refused"),
            (repairable["demand times"], "availability", "simulated"),
            (repairable["demand plan"], "point_availability", "numerical"),
            (repairable["demand plan"], "availability", "simulated"),
            (
                repairable["life with a demand mode"],
                "mean_availability",
                "exact",
            ),
            (
                repairable["life with a demand mode"],
                "point_availability",
                "numerical",
            ),
            (
                repairable["life with a demand mode"],
                "availability",
                "simulated",
            ),
            (
                repairable["life with demands at set times"],
                "mean_availability",
                "refused",
            ),
            (
                repairable["life with demands at set times"],
                "availability",
                "simulated",
            ),
            (
                repairable["life with demands at set times"],
                "mission_availability",
                "numerical",
            ),
            (
                repairable["life with a demand plan"],
                "point_availability",
                "numerical",
            ),
            (
                repairable["life with a demand plan"],
                "mean_availability",
                "refused",
            ),
            (
                repairable["life with a demand plan"],
                "availability",
                "simulated",
            ),
        ],
        "Spares with repair crews, standby groups, opportunistic "
        "maintenance, imperfect repair or partial restoration": [
            (crew, "spares_stock", "refused"),
            (
                repairable[
                    "maintenance restores partly, every third replaces"
                ],
                "spares_demand",
                "refused",
            ),
            (group, "spares_demand", "refused"),
            (
                repairable["opportunistic maintenance"],
                "spares_stock",
                "refused",
            ),
            (repairable["imperfect repair"], "spares_demand", "refused"),
            (repairable["block replacement"], "spares_stock", "numerical"),
            (repairable["tested, missing"], "spares_demand", "numerical"),
            (repairable["tested, missing"], "spares_stock", "numerical"),
            (repairable["tested, taking time"], "spares_demand", "numerical"),
            (repairable["tested, taking time"], "spares_stock", "numerical"),
            (repairable["block replacement"], "spares_demand", "numerical"),
            (
                repairable["block replacement, in no time"],
                "spares_stock",
                "numerical",
            ),
            (dead_on_arrival, "spares_stock", "numerical"),
            (dead_on_arrival, "spares_demand", "numerical"),
            (
                repairable["tested, constant rate"],
                "spares_demand",
                "numerical",
            ),
            (repairable["tested, Weibull"], "spares_stock", "numerical"),
        ],
    }
    rows = [
        line.split("|")[1].strip()
        for line in readme.split("## When is a simulation needed?")[1]
        .split("\n## ")[0]
        .splitlines()
        if line.startswith("| ") and not line.startswith("| **")
    ][1:]
    assert sorted(rows) == sorted(claims)
    for situation, checks in claims.items():
        for rbd, analysis, route in checks:
            found = rbd.analysis_routes()[analysis].route
            assert found == route, (situation, analysis, found)
    first_failure = repairable["koon"].analysis_routes()["first_failure_sf"]
    assert "NotSettled" in first_failure.may_refuse
    assert phased_mission.MAX_STATES == 200_000
    assert network.MAX_PATHS == 100_000
    assert network.MAX_STATES == 5_000_000


# -- fault trees (#314) -------------------------------------------------------


def uncertain_event(tree):
    """An event's model parameter known to within 5%: the first event,
    outside the common-cause groups, whose model has parameters (a
    probability's is ``p``; a repaired event's, its life's; the
    probabilities of a component's levels are none)."""
    members = {m for g in tree.ccf_groups for m in g.members}
    for event in tree.events:
        model = tree._event_model(event)
        if isinstance(model, dict):
            model = model.get("reliability")
        spec = parametric_spec(model)
        if spec is not None and event not in members:
            name, value = spec[2][0], spec[1][0]
            return {event: {name: st.uniform(0.95 * value, 0.1 * value)}}
    raise AssertionError("No event's model has parameters.")


FAULT_TREE_CALLS = {
    **{
        name: (lambda name: lambda tree: getattr(tree, name)(X))(name)
        for name in (
            "top_event_probability",
            "gate_probabilities",
            "sf",
            "ff",
            "Hf",
            "df",
            "hf",
            "ranked_cut_sets",
            "birnbaum_importance",
            "improvement_potential",
            "risk_achievement_worth",
            "risk_reduction_worth",
            "criticality_importance",
            "fussell_vesely",
            "differential_importance",
            "joint_importance",
            "barlow_proschan_importance",
            "parameter_sensitivity",
            "tornado",
            "conditional_probabilities",
            "point_unavailability",
            "mean_unavailability",
            "failure_frequency",
            "expected_failures",
            "vesely_rate",
        )
    },
    "system_failure_frequency": lambda tree: tree.system_failure_frequency(),
    "availability": lambda tree: tree.availability(
        50.0, mc_samples=20, seed=1
    ),
    "time_to_reliability": lambda tree: tree.time_to_reliability(0.5),
    "bx_life": lambda tree: tree.bx_life(10),
    "mean": lambda tree: tree.mean(),
    "random": lambda tree: tree.random(200, seed=1),
    "compare": lambda tree: tree.compare(tree, mc_samples=2000, seed=1),
    "structural_importance": lambda tree: tree.structural_importance(),
    "importances": lambda tree: tree.importances(X),
    "sf_uncertainty": lambda tree: tree.sf_uncertainty(
        X, uncertain_event(tree), n_draws=2, seed=1
    ),
    "top_event_probability_uncertainty": (
        lambda tree: tree.top_event_probability_uncertainty(
            X, uncertain_event(tree), n_draws=2, seed=1
        )
    ),
    "mean_uncertainty": lambda tree: tree.mean_uncertainty(
        uncertain_event(tree), n_draws=2, seed=1
    ),
    "time_to_reliability_uncertainty": (
        lambda tree: tree.time_to_reliability_uncertainty(
            0.5, uncertain_event(tree), n_draws=2, seed=1
        )
    ),
    "bx_life_uncertainty": lambda tree: tree.bx_life_uncertainty(
        10, uncertain_event(tree), n_draws=2, seed=1
    ),
}


@pytest.mark.parametrize("name", sorted(fault_tree_kinds()))
def test_every_fault_tree_method_does_what_the_report_says(name):
    tree = fault_tree_kinds()[name]
    report = tree.analysis_routes()
    for method, call in FAULT_TREE_CALLS.items():
        behaves_as_reported(report[method], lambda: call(tree))


def test_every_fault_tree_analysis_is_called():
    report = next(iter(fault_tree_kinds().values())).analysis_routes()
    assert set(FAULT_TREE_CALLS) == set(report)


def test_the_fault_tree_report_covers_every_public_analysis():
    # Everything public but building, saving, converting (Open-PSA too),
    # the logic at one state, the cut and path sets and prime implicants,
    # and the levers.
    not_analyses = {
        "analysis_routes",
        "from_dict",
        "from_json",
        "from_rbd",
        "to_dict",
        "to_json",
        "to_rbd",
        "to_repairable_rbd",
        "occurs",
        "get_min_cut_sets",
        "get_min_path_sets",
        "minimal_cut_sets",
        "minimal_path_sets",
        "prime_implicants",
        "to_open_psa",
        "from_open_psa",
        "levers",
        "with_levers",
    }
    public = {
        name
        for name, _ in inspect.getmembers(FaultTree, callable)
        if not name.startswith("_")
    }
    tree = next(iter(fault_tree_kinds().values()))
    assert set(tree.analysis_routes()) == public - not_analyses


def test_a_fault_tree_s_routes_follow_its_events_and_groups():
    kinds = fault_tree_kinds()
    fixed = kinds["fixed"].analysis_routes()
    assert fixed["top_event_probability"].route == routes.EXACT
    assert fixed["mean"].route == routes.REFUSED
    assert "does not vary with time" in fixed["mean"].reason
    assert fixed["bx_life"].route == routes.REFUSED
    assert fixed["sf_uncertainty"].route == routes.SIMULATED
    timed = kinds["lifetimes"].analysis_routes()
    assert timed["mean"].route == routes.NUMERICAL
    assert timed["bx_life"].route == routes.NUMERICAL
    assert timed["df"].route == routes.EXACT  # the lives' own densities
    assert "its failure density, its model's own" in timed["df"].reason
    assert timed["structural_importance"].route == routes.EXACT
    assert timed["barlow_proschan_importance"].route == routes.NUMERICAL
    assert timed["mean_uncertainty"].route == routes.SIMULATED
    grouped = kinds["common cause"].analysis_routes()
    assert grouped["sf"].route == routes.EXACT
    assert "common-cause" in grouped["sf"].reason
    assert grouped["df"].route == routes.EXACT  # through each cause
    assert "a common-cause group's part" in grouped["df"].reason
    assert grouped["mean"].route == routes.REFUSED
    assert "split a failure probability" in grouped["mean"].reason
    assert grouped["mean_uncertainty"].route == routes.REFUSED
    assert grouped["joint_importance"].route == routes.EXACT
    by_rate = kinds["common cause by rate"].analysis_routes()
    assert by_rate["mean"].route == routes.NUMERICAL
    assert by_rate["parameter_sensitivity"].route == routes.NUMERICAL
    for route in by_rate.values():
        assert route.to_dict()["route"] == route.route


def test_a_fault_in_a_check_is_raised_not_reported_as_a_refusal():
    # A refusal (NotImplementedError, or routes.Refused for a diagram with
    # nothing the analysis works on) is reported with its message; any
    # other error in a check is a fault, and is raised.
    def refused():
        raise routes.Refused("No node has a capacity.")

    def cannot():
        raise NotImplementedError("Not exactly.")

    def faulty():
        raise ValueError("operands could not be broadcast together")

    assert routes.refusal(refused) == "No node has a capacity."
    assert routes.refusal(cannot) == "Not exactly."
    assert routes.refusal(lambda: None) is None
    with pytest.raises(ValueError, match="broadcast"):
        routes.refusal(faulty)
