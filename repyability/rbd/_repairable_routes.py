"""A ``RepairableRBD``'s analysis routes: for each public analysis,
without running anything, whether it is exact, numerical, simulated or
refused, with the methods' own reasons (``routes``). The method
``RepairableRBD.analysis_routes`` calls this; ``test_analysis_routes``
checks it against the methods on every catalogue diagram.
"""

import dataclasses
import math
from functools import partial
from typing import (
    Dict,
    Hashable,
    Tuple,
)

from repyability.rbd import (
    _availability_kinds,
    _ccf_groups,
    _crews,
    _curves,
    _delivery,
    _echelons,
    _event_loop,
    _first_failure,
    _intervals,
    _long_run,
    _nested_costs,
    _npv,
    _npv_runs,
    _plan_actual,
    _repair_levels,
    _repairable_allocation,
    _repairable_capacity,
    _repairable_importance,
    _repairable_uncertainty,
    _requirements,
    _runs,
    _shutdowns,
    _spares,
    _switch_runs,
    _timeline_runs,
    _unplanned,
    _value_now,
)
from repyability.rbd._importances import with_importances
from repyability.rbd._runs import (  # noqa: E402,F401
    _UNSTREAMED,
    failure_criticality_index_per_component_failures,
    failure_criticality_index_per_system_failures,
    restoration_criticality_index_by_component,
    restoration_criticality_index_by_system,
)
from repyability.rbd.routes import AnalysisRoute

#: What is asked over time of the ranges' quantities.
_OVER_TIME = ("point_availability", "mission_availability", "expected_npv")


#: When what comes of components that wear and are followed together refuses.
_UNSETTLED = (
    "where how far their lives and repairs have gone cannot be followed "
    "closely enough, with the states there is room for, for two levels in a "
    "row to agree: many components, or unlike ones (NotSettled). Simulate "
    "with availability() or cost()."
)


def analysis_routes(rbd) -> Dict[str, "AnalysisRoute"]:
    """See ``RepairableRBD.analysis_routes``."""
    from repyability.rbd import routes as r

    out: Dict[str, r.AnalysisRoute] = {}

    def give(names, route) -> None:
        for name in names:
            out[name] = route

    long_run = _long_run._long_run_route(rbd)

    long_run_nodes = _long_run._long_run_nodes(rbd)
    left_out = ""
    if rbd._crews_couple() and long_run.route != r.REFUSED:
        left_out = _crews.left_out(rbd)

    def from_long_run(route, reason):
        """A method of ``route``, explained by ``reason``, built on the
        long-run values: refused as they are, and numerical or simulated
        as the components' are."""
        if long_run.route == r.REFUSED:
            return long_run
        if route == r.EXACT and left_out:
            route, reason = r.NUMERICAL, reason + left_out
        found = r.with_nodes(route, reason, long_run_nodes, "long-run values")
        if (found.route, long_run.route) == (r.EXACT, r.NUMERICAL):
            return r.AnalysisRoute(
                r.NUMERICAL,
                f"{reason} The long-run values: {long_run.reason}",
                long_run.nodes,
            )
        return found

    give(("mean_availability", "mean_unavailability"), long_run)
    out["node_availability"] = (
        _long_run._long_run_route(rbd, groups=False)
        if rbd._joint_groups
        else long_run
    )
    frequencies = (
        None
        if long_run.route == r.REFUSED
        else r.refusal(partial(_ccf_groups._require_ccf_frequencies, rbd))
    )
    give(
        (
            "system_failure_frequency",
            "mean_time_between_failures",
            "mean_up_time",
            "mean_down_time",
        ),
        r.refused(frequencies) if frequencies else long_run,
    )
    frequency = out["system_failure_frequency"]
    out["vesely_rate"] = (
        frequency
        if frequency.route == r.REFUSED
        else dataclasses.replace(
            frequency,
            reason="The system's long-run failure frequency over its "
            "availability (at times, x, failure_frequency over "
            "point_availability, worked out or refused as they are). "
            + frequency.reason,
        )
    )
    give(
        ("barlow_proschan_importance",),
        (
            r.refused(frequencies)
            if frequencies
            else (
                long_run
                if long_run.route == r.REFUSED
                else dataclasses.replace(
                    long_run,
                    reason="Each component's share of the system's "
                    "long-run failure frequency (the Birnbaum/Vesely "
                    "formula's terms). " + long_run.reason,
                )
            )
        ),
    )
    pfd_groups = r.refusal(
        partial(_repairable_importance._require_pfd_groups, rbd)
    )
    give(
        ("pfd_breakdown",),
        (
            r.refused(pfd_groups)
            if pfd_groups
            else (
                long_run
                if long_run.route == r.REFUSED
                else dataclasses.replace(
                    long_run,
                    reason="Each component's Aumann-Shapley share of the "
                    "long-run unavailability without the shared causes "
                    "(each cut-set term shared equally among its "
                    "components), and the common-cause groups' Shapley "
                    "shares of the rest, from the long-run values. "
                    + long_run.reason,
                )
            )
        ),
    )
    # The allocations of targets assume independent components, which
    # limited repair crews make them not (the redundancy allocation works
    # each design out from the crews' chain); the common-cause groups'
    # chains take theirs in.
    queued = _crews._with_copies(rbd, dict.fromkeys(rbd.components, math.inf))
    redundancy = (
        r.refusal(
            partial(_repairable_allocation._require_crewed_redundancy, queued)
        )
        if rbd._crews_couple()
        else r.refusal(partial(_ccf_groups._require_ccf_long_run, rbd))
    )
    # Crews enough for the diagram as it is may be too few for its copies:
    # where none of them is to spare, no copy is worked out without them.
    queued_redundancy = queued._crews_couple() and not rbd._crews_couple()
    unqueued = queued_redundancy and r.refusal(
        partial(_repairable_allocation._require_crewed_copies, rbd, queued)
    )
    if unqueued and rbd.repair_crews <= len(_crews._crew_served(rbd)):
        redundancy = unqueued
    allocation = r.refusal(
        partial(
            _crews._require_unlimited_crews,
            rbd,
            *_repairable_allocation._ALLOCATION_CREWS,
        )
    ) or r.refusal(partial(_ccf_groups._require_ccf_long_run, rbd))
    conditioned = long_run
    if rbd._joint_groups and long_run.route != r.REFUSED:
        conditioned = dataclasses.replace(
            long_run,
            reason=long_run.reason
            + (
                " A common-cause group's member is conditioned on its "
                "state at each time, as the shared causes tie the other "
                "members' to it."
                if rbd.ccf_groups
                else " A component tied to others by dependencies is "
                "conditioned on its state at each time, which says "
                "something of theirs."
            ),
        )
    if rbd._crews_couple() and long_run.route != r.REFUSED:
        conditioned = dataclasses.replace(
            long_run,
            reason=long_run.reason
            + " With the crews, Birnbaum's measure, the improvement "
            "potential, RAW and RRW hold each node working and failed "
            "in the chain, solved without it; the criticality and "
            "Fussell-Vesely measures are probabilities over its "
            "states.",
        )
    give(
        (
            "birnbaum_importance",
            "improvement_potential",
            "risk_achievement_worth",
            "risk_reduction_worth",
            "criticality_importance",
        ),
        conditioned,
    )
    give(
        ("joint_importance",),
        (
            conditioned
            if conditioned.route == r.REFUSED
            else dataclasses.replace(
                conditioned,
                reason=(
                    "The system's availability given each of the pair up "
                    "and down, the members of a group conditioned on "
                    "their states through the groups' chains. "
                    if _ccf_groups._own_chains(rbd)
                    else "Each component's Birnbaum importance with the "
                    "other held up, less with it held down. "
                )
                + conditioned.reason,
            )
        ),
    )
    give(
        ("differential_importance",),
        (
            conditioned
            if conditioned.route == r.REFUSED
            else dataclasses.replace(
                conditioned,
                reason="Birnbaum's measure (or, for a proportional "
                "change, the criticality importance), shared out; "
                "over='parameters', parameter_sensitivity's "
                "derivatives. " + conditioned.reason,
            )
        ),
    )
    give(
        ("fussell_vesely",),
        from_long_run(
            r.EXACT,
            "The exact probability that a minimal cut set containing "
            "each node is down, over the system's unavailability, from "
            "the exact long-run values (method='rare_event' sums the cut "
            "sets' probabilities instead).",
        ),
    )
    give(
        ("parameter_sensitivity",),
        from_long_run(
            r.NUMERICAL,
            "The slope of the long-run availability (or cost rate) in each "
            "lever, by differences: a component's own times its Birnbaum "
            "importance where it stands apart from the others, else the "
            "whole diagram's, rebuilt with the lever moved (or, of the "
            "availability, by the rates of the repair crews' chain, one more "
            "solution of which gives its slope in them all); at times or "
            "over a window, of the values over time.",
        ),
    )
    give(
        ("tornado",),
        from_long_run(
            r.EXACT,
            "The long-run availability (or cost rate) with each lever at "
            "its low and at its high, the diagram rebuilt; at a time or over "
            "a window, its values over time.",
        ),
    )
    # The cost analyses refuse a diagram with nothing priced (not even
    # an acquisition cost) first; with an acquisition cost alone there
    # is no running cost, exactly.
    unpriced = r.refusal(partial(_requirements._require_costs, rbd))
    acquisition_only = r.AnalysisRoute(
        r.EXACT,
        "No running cost is priced: the cost is the acquisition cost "
        "alone, exactly.",
    )
    # A nested diagram that carries costs, tied to this one (see
    # _nested_costs.refusal).
    tied = r.refusal(partial(_nested_costs.require, rbd))
    if unpriced:
        give(("expected_cost_rate", "total_cost"), r.refused(unpriced))
    elif not rbd.has_costs:
        give(("expected_cost_rate", "total_cost"), acquisition_only)
    elif tied:
        give(("expected_cost_rate", "total_cost"), r.refused(tied))
    else:
        setups = r.refusal(
            partial(_requirements._require_separate_setups, rbd)
        )
        give(
            ("expected_cost_rate", "total_cost"),
            (
                r.refused(setups)
                if setups
                else from_long_run(
                    r.EXACT,
                    "The long-run cost rate, from the exact long-run "
                    "values (total_cost multiplies it by the time).",
                )
            ),
        )
    capacity = (
        None
        if long_run.route == r.REFUSED
        else _repairable_capacity._capacity_refusal(rbd)
    )
    out["capacity_distribution"] = (
        r.refused(*capacity)
        if capacity
        else from_long_run(
            r.EXACT,
            "The exact long-run distribution of the system's capacity, "
            + (
                "averaged over the states of the repair crews' Markov "
                "chain."
                if rbd._crews_couple()
                else "from the components' long-run availabilities."
            ),
        )
    )
    no_capacity = r.refusal(rbd._require_numbered_capacities) or (
        r.refusal(rbd._require_capacity)
    )
    out["system_capacity"] = (
        r.refused(no_capacity)
        if no_capacity
        else r.AnalysisRoute(
            r.EXACT,
            "The exact distribution of the system's capacity from the "
            "node probabilities given.",
        )
    )
    give(
        (
            "point_availability",
            "mission_availability",
            "point_unavailability",
            "mission_unavailability",
        ),
        _curves._over_time(rbd),
    )
    give(
        ("availability_rate",),
        (
            _curves._crew_over_time(rbd, "rate")
            if rbd._crews_couple()
            else _curves._over_time(
                rbd,
                "Each component's renewal equation solved on a grid "
                "and differentiated on it, times its Birnbaum "
                "importance at the components' availabilities; the jumps "
                "at scheduled events split along the path between the "
                "values either side."
                + (
                    " A joint group's part is its chain's moves, "
                    "split by cause and by member repair, at the "
                    "system's availability with the group in each of "
                    "its states (exact); the jumps at a hidden group's "
                    "tests are split by the Shapley value of what jumps."
                    if rbd._joint_groups
                    else ""
                ),
            )
        ),
    )
    over_time_capacity = _repairable_capacity._capacity_refusal(rbd)
    give(
        ("point_capacity", "mission_capacity"),
        (
            r.refused(*over_time_capacity)
            if over_time_capacity
            else _curves._over_time(
                rbd,
                "Each component's renewal equation solved on a "
                "grid, a degrading component's stages through its "
                "renewals too, and the system's capacity distribution "
                "exactly at its components' at each time.",
                kind="capacity",
            )
        ),
    )
    window = _curves._over_time(
        rbd,
        "Each component's expected events from its renewal equation, "
        "solved on a grid, and the system's failures by "
        "the time-dependent Birnbaum/Vesely formula.",
        kind="window",
    )
    give(("expected_failures", "expected_events"), window)
    out["failure_frequency"] = _curves._over_time(
        rbd,
        "Each component's failures per unit of time (at its failure rate "
        "while it works, or by its life's density and its later units' "
        "failures from its renewal equation, on a grid), "
        "times its Birnbaum importance at the components' "
        "availabilities at each time.",
        kind="frequency",
    )
    # The first failure's bracket: the expected failures and the
    # unavailability, refused as either is.
    over_time = out["point_unavailability"]
    bounds = window
    if window.route != r.REFUSED:
        bounds = over_time
    if bounds.route != r.REFUSED:
        bounds = dataclasses.replace(
            window,
            reason="Bounds on the first failure from the unavailability and "
            "the expected system failures: " + window.reason,
        )
    give(("first_failure_bounds", "mean_time_to_first_failure_bound"), bounds)
    try:
        first_failure = _first_failure.exact_route(
            rbd, bounds.route != r.REFUSED
        )
    except (NotImplementedError, r.Refused) as error:
        first_failure = r.refused(str(error))
    give(("first_failure_sf", "mean_time_to_first_failure"), first_failure)
    # Its mean looks ahead with no end.
    unsettled = r.refusal(partial(_requirements._require_tested_settle, rbd))
    if bounds.route != r.REFUSED:
        out["mean_time_to_first_failure_bound"] = (
            r.refused(unsettled)
            if unsettled
            else dataclasses.replace(
                bounds, may_refuse=_first_failure.mean_bound_may_refuse(rbd)
            )
        )
    out["expected_cost"] = (
        r.refused(unpriced)
        if unpriced
        else (
            (r.refused(tied) if tied else window)
            if rbd.has_costs
            else acquisition_only
        )
    )
    # The net present value is the window's costs, discounted, less the
    # discounted expected time up: it is as exact as the worse of them.
    uptime = out["mission_availability"]
    if uptime.route == r.REFUSED:
        out["expected_npv"] = uptime
    elif rbd.has_costs:
        out["expected_npv"] = (
            out["expected_cost"]
            if out["expected_cost"].route == r.REFUSED
            or uptime.route == r.EXACT
            else (window if window.route == r.NUMERICAL else uptime)
        )
    else:
        out["expected_npv"] = uptime
    retiring = r.refusal(lambda: _npv.check_own_retirements(rbd))
    if retiring is not None:
        out["expected_npv"] = r.refused(retiring, tuple(rbd._valuation))
    unvalued = _nested_costs.refusal_unvalued(rbd)
    if unvalued is not None and out["expected_npv"].route != r.REFUSED:
        out["expected_npv"] = r.refused(unvalued)
    out["plan_vs_actual"] = _plan_actual.route(rbd, out["expected_npv"])
    out.update(_value_now.routes(rbd, out["expected_npv"]))
    # A group's members' MTTF and MTTR are their group's: the
    # availability allocations hold them, and a member's copies join its
    # group.
    held_members = (
        " A common-cause group's members keep their availability: "
        "their MTTF and MTTR are their group's."
        if rbd.ccf_groups
        else ""
    ) + (
        " Components tied together by dependencies keep their availability."
        if rbd._tied_groups
        else ""
    )
    out["allocate_redundancy"] = (
        r.refused(redundancy)
        if redundancy
        else from_long_run(
            r.EXACT,
            "A search over the exact long-run values of the candidates."
            + (
                " With limited repair crews each candidate's come from "
                "the crews' Markov chain of its components and their "
                "copies, which queue for the crews together."
                if rbd._crews_couple()
                else (
                    " Where max_units lets the copies outnumber the "
                    + (
                        "repair crews, refused: with a crew for each, the "
                        "components are independent."
                        if unqueued
                        else "repair crews, each candidate's come from the "
                        "crews' Markov chain."
                    )
                    if queued_redundancy
                    else ""
                )
            )
            + (
                " A common-cause group member's copies join its group, "
                "whose chain takes them in: a BetaFactor group's (an MGL "
                "or AlphaFactor group's member refuses)."
                if rbd.ccf_groups
                else ""
            )
            + (
                " A component tied to others by dependencies is given no "
                "copies (it refuses)."
                if rbd._tied_groups
                else ""
            ),
        )
    )
    out["availability_allocation"] = (
        r.refused(allocation)
        if allocation
        else from_long_run(
            r.EXACT,
            "A search over the exact long-run values of the candidates."
            + held_members,
        )
    )
    out["mttf_mttr_allocation"] = (
        r.refused(allocation)
        if allocation
        else from_long_run(
            r.NUMERICAL,
            "A solver for the components' MTTF and MTTR targets, over the "
            "exact long-run values." + held_members,
        )
    )
    if out["availability_allocation"].route != r.REFUSED:
        # Which components are allocated one follows from the diagram
        # (and fixed, which only holds more).
        none = r.refusal(
            partial(_repairable_allocation._allocated_levers, rbd, set())
        )
        if none:
            give(
                ("availability_allocation", "mttf_mttr_allocation"),
                r.refused(none),
            )
    # The optimisers, called for every node they can choose for.
    targets = r.refusal(
        partial(
            _intervals._interval_targets,
            rbd,
            None,
            None,
        )
    )
    interval_crews = r.refusal(
        partial(_intervals._require_interval_crews, rbd)
    )
    refusal = (
        r.refusal(partial(_intervals._maintained, rbd, None))
        or targets
        or interval_crews
    )
    out["optimal_replacement_intervals"] = (
        r.refused(refusal)
        if refusal
        else from_long_run(
            r.NUMERICAL,
            "An optimiser over the age-replacement intervals, with the "
            'exact long-run values at each (objective="eac": each '
            "component's renewal cycle discounted too, the system's "
            'terms at its long-run availability; objective="npv": '
            "expected_npv over the horizon at each).",
        )
    )
    refusal = (
        r.refusal(partial(_intervals._inspected, rbd, None))
        or targets
        or interval_crews
        or next(
            (
                message
                for message in (
                    r.refusal(
                        partial(
                            _requirements._require_tested_exact,
                            rbd,
                            node,
                        )
                    )
                    for node in rbd._inspection
                )
                if message
            ),
            None,
        )
        or r.refusal(partial(_requirements._require_one_inspected, rbd))
    )
    out["optimal_inspection_intervals"] = (
        r.refused(refusal)
        if refusal
        else from_long_run(
            r.NUMERICAL,
            "An optimiser over the inspection interval, with the exact "
            'long-run values at each (objective="eac": each '
            "component's renewal cycle discounted too, the system's "
            'terms at its long-run availability; objective="npv": '
            "expected_npv over the horizon at each).",
        )
    )
    # Spares: each component's replacements, counted as a renewal
    # process, in the order the methods check them.
    for name, long_run_count in (
        ("spares_demand", False),
        ("spares_stock", True),
    ):
        refusal = r.refusal(
            partial(
                _crews._require_unlimited_crews,
                rbd,
                *(
                    _spares._STOCK_CREWS
                    if long_run_count
                    else _spares._SPARES_CREWS
                ),
            )
        )
        which: Tuple[Hashable, ...] = ()
        for node in [] if refusal else _spares._spares_nodes(rbd, None):
            if refusal:
                break
            refusal = r.refusal(
                partial(_spares._replacements, rbd, node, long_run_count)
            )
            which = (node,)
        for node in [] if refusal else _spares._sub_systems(rbd, None, None):
            # A sub-system's components, through its own models.
            refusal = r.refusal(
                partial(
                    _spares.require_countable,
                    rbd.components[node],
                    long_run_count,
                )
            )
            which = (node,)
            if refusal:
                break
        out[name] = (
            r.refused(refusal, which)
            if refusal
            else r.AnalysisRoute(
                r.NUMERICAL,
                "Each component's replacements, a renewal process, "
                "counted on a grid: under block replacement, from one "
                "block interval to the next; with hidden failures, on its "
                "tests: exactly, tested "
                "and repaired in no time by tests that find every "
                "failure, and otherwise from the cycle between the tests "
                "that find failures, followed test by test (#159)."
                + (
                    " In a lead time, units block-replaced or tested on "
                    "the same dates, as a fleet's are, are counted "
                    "together, over where the lead time falls between "
                    "the dates."
                    if long_run_count
                    else ""
                )
                + (
                    " A Markov component's are counted along its own chain, "
                    "beside its state."
                    if any(_crews._markov(rbd, n) for n in rbd._standby)
                    else ""
                )
                + (
                    " The values for a stock are exact for units with one "
                    "constant failure rate replaced in no time, and an "
                    "approximation, which it warns of, for the others: "
                    'method="simulate" runs the shelf.'
                    " Where each unit's demand in a lead time is one or "
                    "more, its life wears out and stock-outs are common at "
                    "the margin, the stock is found with the shelf in the "
                    "runs instead (the result's method says so). With an "
                    "emergency_time, exact for units with one constant "
                    "failure rate replaced in no time; others are refused, "
                    'and simulated with method="simulate".'
                    if long_run_count
                    else ""
                )
                + (
                    " A sub-system's components are counted through its "
                    "own models, each as (node, component)."
                    if _spares._sub_systems(rbd, None, None)
                    else ""
                ),
            )
        )
    # The stock over echelons: each part's demand its components'
    # long-run replacements, a base's availability the diagram's.
    refusal = r.refusal(partial(_echelons.require, rbd))
    give(
        ("spares_front", "spares_allocation"),
        (
            r.refused(refusal)
            if refusal
            else r.AnalysisRoute(
                r.NUMERICAL,
                "Each part's demand its components' long-run replacement "
                "rates; the depot's pipeline Poisson (Palm's theorem), a "
                "base's a negative binomial of its mean and variance "
                '(VARI-METRIC; method="metric" a Poisson), and the stocks '
                "by marginal analysis on each part's convex hull of "
                "backorders against the count held (a part's modules "
                "stocked with it: MOD-METRIC); a part with emergency "
                "orders by Özkan, van Houtum and Serin's approximation "
                "(each base an Erlang loss system, the depot a birth and "
                "death process); a pool of bases that send each other a "
                "part as one shelf, how often each has one of its own by "
                "Axsäter's approximation; with cannibalise=True, the "
                "systems that "
                "a base's parts can make up, from the chances of each "
                "part's holes; with waiting_demand, each pipeline slowed as "
                "a machine repairman's is"
                + (
                    "."
                    if _echelons._every_part_needed(rbd)
                    else " or, by default here, of the availability its "
                    "holes cost, a base's availability the diagram's at "
                    "each part's chance of a hole, the holes taken as "
                    "independent."
                ),
            )
        ),
    )
    refusal = r.refusal(partial(_repair_levels.require, rbd))
    give(
        ("repair_levels",),
        (
            r.refused(refusal)
            if refusal
            else r.AnalysisRoute(
                r.NUMERICAL,
                "Each part's costs at each level from its components' "
                "long-run replacement rates, its spares the stock that "
                "costs the least with the waiting it leaves, by "
                "spares_front's backorders (METRIC's approximation, or "
                "VARI-METRIC's); the cheapest levels together, their "
                "equipment shared. Both searches are exact (branch and "
                "bound).",
            )
        ),
    )
    plan, streamed = _event_loop._stream_plan(rbd, 1.0, 0, False)
    paired = (
        ""
        if streamed
        else " Antithetic pairs are refused: some components' draws "
        "do not come from a stream."
    )
    groups = r.refusal(partial(_ccf_groups._require_groups_simulated, rbd))
    timelines_groups = groups
    # A run charges a nested diagram's costs from its own run alone (see
    # _nested_costs.refusal), which simulate_timelines does not.
    groups = groups or r.refusal(
        partial(_nested_costs.require, rbd, frozenset(), True)
    )
    given = r.refusal(partial(_requirements._require_capacities_given, rbd))
    engine, why = _runs._engine_choice(rbd, capacity=rbd._has_capacity())
    causes = (
        " Each common-cause group's shared causes strike as Poisson "
        "processes, each failing the members it names that are up."
        if _ccf_groups._has_ccf(rbd)
        else ""
    )
    out["availability"] = (
        r.refused(groups)
        if groups
        else (
            r.refused(given, tuple(rbd._capacity_models()))
            if given
            else r.AnalysisRoute(
                r.SIMULATED,
                "A discrete-event simulation of the components' failures, "
                "repairs and maintenance." + causes + paired,
                engine=engine,
                engine_reason=why,
            )
        )
    )
    out["simulate_chunk"] = out["availability"]
    unsaved = r.refusal(partial(_runs._shard_system, rbd))
    out["shards"] = (
        out["availability"]
        if out["availability"].route == r.REFUSED
        else (
            r.refused(unsaved)
            if unsaved
            else r.AnalysisRoute(
                r.SIMULATED,
                "The run's simulations as shards, to simulate anywhere "
                "with run_shard (see shards); availability_from_chunks "
                "merges their partials into its result.",
            )
        )
    )
    out["availability_from_chunks"] = (
        out["availability"]
        if given or groups
        else r.AnalysisRoute(
            r.SIMULATED,
            "Simulated chunks of a run (see simulate_chunk), merged into "
            "its result.",
        )
    )
    engine, why = _timeline_runs.engine_choice(rbd, plan)
    out["simulate_timelines"] = (
        r.refused(timelines_groups)
        if timelines_groups
        else r.AnalysisRoute(
            r.SIMULATED,
            "The simulations availability runs, their histories kept "
            "as timelines: recorded by the event loop as it runs." + paired,
            engine=engine,
            engine_reason=why,
        )
    )
    out["npv_distribution"] = _npv_runs.route(rbd, out["simulate_timelines"])
    out["best_switch_time"] = _switch_runs.route(rbd, out["npv_distribution"])
    out["compare_npv"] = _npv_runs.compare_route(out["npv_distribution"], rbd)
    out["least_spend_for_downtime"] = (
        out["availability"]
        if out["availability"].route == r.REFUSED
        else r.AnalysisRoute(
            r.SIMULATED,
            "Each design's availability runs on one seed, its downtime per "
            "run (planned and unplanned) taken against the limit by an "
            "upper bound on its risk measure; a step-by-step search over "
            "the levers, then every design that may be cheaper, where they "
            "are few.",
            engine=out["availability"].engine,
            engine_reason=out["availability"].engine_reason,
        )
    )
    engine, why = _runs._engine_choice(rbd, capacity=False)
    if unpriced:
        out["cost"] = r.refused(unpriced)
    elif not rbd.has_costs:
        out["cost"] = acquisition_only
    elif groups:
        out["cost"] = r.refused(groups)
    else:
        out["cost"] = r.AnalysisRoute(
            r.SIMULATED,
            "A discrete-event simulation of the components' failures, "
            "repairs and maintenance, and what they cost." + paired,
            engine=engine,
            engine_reason=why,
        )
    twin = _runs._twin_report(rbd)
    # The expected values over the window, where the methods over time
    # work them out, need no simulation, and a run takes them (#187).
    exact_means = ""
    slow = _curves.slow_over_time(rbd)
    if slow:
        exact_means = (
            " mission_availability, expected_events and expected_cost work "
            "out its expected values over the window, which may take a minute "
            "(how far lives and repairs have gone is followed): a run's means "
            "are not these."
        )
    elif all(
        out[name].route in (r.EXACT, r.NUMERICAL)
        for name in ("mission_availability", "expected_events")
        + (("expected_cost",) if rbd.has_costs else ())
    ):
        exact_means = (
            " Its expected values over the window need none: "
            "mission_availability, expected_events and expected_cost "
            "work them out, and by default a run's means are theirs, "
            "with no error, so a run to a tolerance stops at "
            "once. Simulate for their spread: each simulation's values, "
            "percentiles, the chance of no failure."
        )
    # Or a run's means are taken given its modules' histories (#189).
    if slow or not exact_means:
        modules = _runs._conditional_applies(rbd)
        if modules:
            names = ", ".join(map(repr, modules))
            exact_means += (
                " By default a run's means take each "
                "simulation's expected values given the histories of "
                f"{names}, the rest exact given their states, which "
                "vary less than its own; with conditional=True only "
                f"{names} are simulated, for those means at a fraction "
                "of the work, and no spread."
            )
    for name in ("availability", "cost"):
        if out[name].route == r.SIMULATED:
            out[name] = dataclasses.replace(
                out[name], reason=out[name].reason + exact_means, twin=twin
            )
    # The difference of exact expected values needs no simulation
    # (#236): where _exact_means works them out.
    needed = [out["mission_availability"]] + (
        [out["expected_cost"]] if rbd.has_costs else []
    )
    # A diagram too meshed to work out has no exact expected values,
    # so compare simulates it.
    if (
        rbd._too_meshed() is None
        and not slow
        and all(route.route in (r.EXACT, r.NUMERICAL) for route in needed)
    ):
        out["compare"] = r.AnalysisRoute(
            (
                r.NUMERICAL
                if any(route.route == r.NUMERICAL for route in needed)
                else r.EXACT
            ),
            "The difference of the two systems' expected values over "
            "the window (mission_availability, and expected_cost their "
            "costs), where the other's are worked out too (#236); "
            "otherwise, or with control_variate=False, the two systems "
            "simulated with common random numbers.",
        )
    elif groups:
        out["compare"] = r.refused(groups)
    elif streamed:
        out["compare"] = r.AnalysisRoute(
            r.SIMULATED,
            "The two systems simulated with common random numbers.",
            engine=engine,
            engine_reason=why,
        )
    else:
        out["compare"] = r.refused(_UNSTREAMED)
    stepped = groups or r.refusal(partial(_crews.require_stepped, rbd))
    give(
        ("initialize_event_queue", "next_event"),
        (
            r.refused(stepped)
            if stepped
            else r.AnalysisRoute(
                r.SIMULATED,
                "One simulation, stepped through event by event, drawing "
                "from numpy's global RNG.",
            )
        ),
    )
    out["structural_importance"] = r.AnalysisRoute(
        r.EXACT, "From the structure alone."
    )
    out["system_probability"] = r.AnalysisRoute(
        r.EXACT,
        "The structure function over the node probabilities given.",
    )
    out["importance"] = r.AnalysisRoute(
        r.EXACT,
        "The structure function's derivatives and values over the node "
        "probabilities given.",
    )
    out["path_set_probabilities"] = r.AnalysisRoute(
        r.EXACT, "From the node probabilities given."
    )
    allocation_by_probability = r.AnalysisRoute(
        r.NUMERICAL,
        "A solver over the exact system probability, from the node "
        "probabilities given (not the component models).",
    )
    give(
        (
            "improvement_allocation",
            "equal_allocation",
            "simple_allocation",
            "cost_based_allocation",
        ),
        allocation_by_probability,
    )
    series = r.refusal(rbd._require_series)
    out["minimum_effort_allocation"] = (
        r.refused(series) if series else allocation_by_probability
    )
    give(
        ("agree_allocation", "feasibility_allocation"),
        r.refused(series) if series else r.SHARED_OUT,
    )
    # Each component's own values, and the long-run costs but the
    # system's downtime, need no structure; nor the expected cost when
    # no running cost is priced.
    free = {
        "node_availability",
        "spares_demand",
        "spares_stock",
        "spares_front",
        "spares_allocation",
        "repair_levels",
    }
    if not rbd.downtime_cost_rate:
        free |= {"expected_cost_rate", "total_cost"}
    if not rbd.has_costs:
        free.add("expected_cost")
    meshed = rbd._too_meshed()
    if meshed is not None and rbd._has_capacity():
        # The simulations that follow the system's capacity do so
        # through its reduced diagram, which a structure too meshed has
        # not.
        for name in (
            "availability",
            "simulate_chunk",
            "availability_from_chunks",
            "shards",
            # Each design's availability runs.
            "least_spend_for_downtime",
        ):
            out[name] = r.refused(meshed)
    # A run of windows: the exact values over time (the window's own
    # route), and for the cost its spread simulated from one seeded run.
    out["expected_events_by_window"] = out["expected_events"]
    out["cost_by_window"] = out["cost"]
    if out["cost"].route != r.REFUSED:
        exact = meshed is None and out["expected_cost"].route in (
            r.EXACT,
            r.NUMERICAL,
        )
        out["cost_by_window"] = dataclasses.replace(
            out["cost"],
            reason=(
                "Each window's mean is the difference of expected_cost "
                "(exact); its spread comes"
                if exact
                else "expected_cost refuses the diagram, so each window's "
                "mean and spread come"
            )
            + " from the simulations cost runs, one seeded set of histories "
            "cut at every window's end.",
            twin="",
        )
    out = rbd._meshed_routes(out, free)
    # Parameter uncertainty (#200): each draw's diagram rebuilt and its
    # value worked out as the diagram's own, so refused where that is
    # (a structure too meshed included).
    ranged, varied = _repairable_uncertainty.route_notes(rbd)
    for name, method in (
        ("mean_availability_uncertainty", "mean_availability"),
        ("point_availability_uncertainty", "point_availability"),
        ("mission_availability_uncertainty", "mission_availability"),
        ("expected_cost_rate_uncertainty", "expected_cost_rate"),
        ("expected_npv_uncertainty", "expected_npv"),
    ):
        own = out[method]
        out[name] = (
            own
            if own.route == r.REFUSED
            else r.AnalysisRoute(
                r.SIMULATED,
                "The components' models drawn from their uncertainty, "
                f"and each draw's diagram's {method} worked out as its "
                f"own ({own.route})." + ranged,
                may_refuse=(
                    "a component of a life or repair that is followed as it "
                    "goes, with others' or its group's units', is refused if "
                    "its own models are drawn: "
                    + _repairable_uncertainty._AFRESH
                    if slow and method in _OVER_TIME
                    else ""
                ),
            )
        )
    sensitivity = out["parameter_sensitivity"]
    out["uncertainty_importance"] = (
        sensitivity
        if sensitivity.route == r.REFUSED
        else r.AnalysisRoute(
            r.NUMERICAL,
            "The delta method: parameter_sensitivity's derivatives in "
            "each uncertain parameter, with their covariance "
            "(method='sobol' estimates Sobol indices from draws "
            "instead)." + varied,
        )
    )
    # Each component's actions per unit time: from its own long-run
    # values (node_availability's), the common-cause groups' chains
    # first.
    frequencies_given = r.refusal(
        partial(_ccf_groups._require_ccf_frequencies, rbd)
    )
    own = out["node_availability"]
    out["node_action_rates"] = (
        r.refused(frequencies_given)
        if frequencies_given
        else (
            own
            if own.route == r.REFUSED
            else dataclasses.replace(
                own,
                reason="Each component's long-run failures and preventive "
                "replacements per unit time, from its renewal cycle and "
                "its long-run availability. " + own.reason,
            )
        )
    )
    out["availability_kinds"] = _availability_kinds.route(rbd)
    each = r.refusal(partial(_crews._require_each_state, rbd))
    out["crew_states"] = (
        r.refused(each) if each else _long_run._crew_chain_route(rbd)
    )
    out["replacement_cycle"] = _long_run._replacement_cycle_route(rbd)
    engine, why = _runs._engine_choice(rbd, capacity=False)
    out["simulation_samples"] = (
        r.refused(groups)
        if groups
        else (
            r.AnalysisRoute(
                r.SIMULATED,
                "Each simulation of a discrete-event simulation of the "
                "components' failures, repairs and maintenance, every "
                "draw from a stream named by its component (common random "
                "numbers).",
                engine=engine,
                engine_reason=why,
            )
            if streamed
            else r.refused(_UNSTREAMED)
        )
    )
    if rbd._shutdowns:
        # What does not take shutdowns in yet refuses them.
        for name in _shutdowns.NOT_TAKEN:
            out[name] = r.refused(
                r.refusal(partial(_shutdowns.refuse, rbd, name)) or ""
            )
        stepping = r.refusal(
            partial(_shutdowns.require_none, rbd, _shutdowns.STEPPING)
        )
        give(
            ("initialize_event_queue", "next_event"), r.refused(stepping or "")
        )
    # What the plan does (planned against unplanned, failures avoided):
    # from the routes above, the plan's and running to failure's.
    out["maintenance_effect"] = _unplanned.effect_route(rbd, out)
    # What is delivered against a demand over time: from the time at each
    # capacity, or the simulated histories.
    out["delivery"] = _delivery.route(rbd, out)
    if rbd._upgrades:
        # The long run is the diagram's after its upgrades: its methods
        # are asked of it (see _long_run.follows_upgrades).
        after = _long_run.after_upgrades(rbd).analysis_routes()
        for name in _long_run.ROUTED_AFTER_UPGRADES:
            route = after[name]
            if route.route != r.REFUSED:
                route = dataclasses.replace(
                    route,
                    reason="The long run once upgraded (each upgraded "
                    "component with its new life, the time before its "
                    f"upgrade ignored): {route.reason}",
                )
            out[name] = route
    if _curves.worn_together(rbd):
        for name, route in out.items():
            if (
                route.route == r.NUMERICAL
                and not route.may_refuse
                and route is not allocation_by_probability
            ):
                out[name] = dataclasses.replace(route, may_refuse=_UNSETTLED)
    return with_importances(out)
