"""The README's capability matrices, made from the code (see
``test_readme_capabilities.py``, which checks the README holds what this
makes).

The first says which analyses each model type has: a public method of
the class, or a gap. The others say, for each kind of node or component
a diagram can hold, how each family of analyses is worked out on a
diagram with it (``analysis_routes()`` on the catalogue's diagrams): a
refusal that the diagram has nothing the analysis works on
(``routes.Refused``: nothing priced, no capacities, ...) is no gap, and
is left out; one the analysis cannot work out (``NotImplementedError``)
is.

Run ``python -m repyability.tests.capabilities`` to write them into the
README, between its ``capabilities`` markers.
"""

import pathlib
import warnings
from typing import Dict, List, Tuple

from repyability import (
    Campaign,
    EventTree,
    FaultTree,
    MarkovModel,
    MissionProgramme,
    Network,
    NonRepairableRBD,
    PhasedMission,
    RepairableRBD,
    SafetyFunction,
)
from repyability.rbd import routes

START = "<!-- capabilities:start -->"
END = "<!-- capabilities:end -->"

MODELS = {
    "NonRepairableRBD": NonRepairableRBD,
    "RepairableRBD": RepairableRBD,
    "FaultTree": FaultTree,
    "Network": Network,
    "PhasedMission": PhasedMission,
    "EventTree": EventTree,
    "MarkovModel": MarkovModel,
}

#: The classes that build a model type's diagrams and take their results
#: from its methods: a row names such a class's method as ``Class.method``,
#: and it is shown under the model type the class builds.
BUILDERS = {
    "SafetyFunction": (SafetyFunction, "RepairableRBD"),
    "Campaign": (Campaign, "PhasedMission"),
    "MissionProgramme": (MissionProgramme, "PhasedMission"),
}

#: Each capability, by section: for each model type, the methods that give
#: it (the first a model has is shown), or none.
CAPABILITIES: List[Tuple[str, List[Tuple[str, Tuple[str, ...]]]]] = [
    (
        "Reliability and lifetime",
        [
            ("Reliability R(t)", ("sf", "reliability")),
            ("Unreliability F(t)", ("ff", "unreliability")),
            ("Density, hazard, cumulative hazard", ("df", "hf", "Hf")),
            ("Mean time to (first) failure", ("mean", "mean_time_to_failure")),
            (
                "Each node's own R(t), F(t) and MTTF",
                ("node_sf", "node_ff", "node_mttf"),
            ),
            (
                "B-life, time to a reliability",
                ("bx_life", "time_to_reliability", "qf"),
            ),
            ("Given the system's age", ("cs",)),
            ("Given the components' ages or states", ("sf_given_state",)),
            (
                "Mean residual and remaining life",
                ("mean_residual_life", "remaining_life"),
            ),
            ("Random lifetimes", ("random", "random_block")),
            ("Top event probability", ("top_event_probability",)),
            ("Every gate's probability", ("gate_probabilities",)),
            (
                "Each phase's failure probability",
                ("phase_failure_probabilities",),
            ),
            ("Reliability over a mission's time", ("reliability_over_time",)),
            (
                "Expected time a mission runs (to failure or its end)",
                ("expected_mission_time",),
            ),
            ("A mission's results from one run", ("summary",)),
        ],
    ),
    (
        "Availability and outages",
        [
            (
                "Reliability and mean time to the first failure",
                (
                    "first_failure_sf",
                    "first_failure_ff",
                    "mean_time_to_first_failure",
                    "first_failure_bounds",
                    "mean_time_to_first_failure_bound",
                ),
            ),
            ("Long-run availability", ("mean_availability",)),
            (
                "Inherent, achieved and operational availability",
                ("availability_kinds",),
            ),
            ("Each node's availability", ("node_availability",)),
            (
                "Availability over time",
                ("point_availability", "point_unavailability"),
            ),
            (
                "Over a mission",
                ("mission_availability", "mission_unavailability"),
            ),
            ("Unavailability (precise when small)", ("mean_unavailability",)),
            (
                "Failure frequency, MTBF",
                ("system_failure_frequency", "mean_time_between_failures"),
            ),
            ("Failure frequency at a time", ("failure_frequency",)),
            (
                "Vesely rate (conditional failure intensity)",
                ("vesely_rate",),
            ),
            ("Mean up and down times", ("mean_up_time", "mean_down_time")),
            (
                "Each state's probability, time in it and visits to it",
                ("state_probabilities", "steady_state", "expected_visits"),
            ),
            (
                "Expected failures and events in a window",
                (
                    "expected_events",
                    "expected_failures",
                    "expected_events_by_window",
                ),
            ),
            (
                "Simulated availability (distribution)",
                (
                    "availability",
                    "availability_from_chunks",
                    "simulate_chunk",
                    "shards",
                ),
            ),
            ("Simulated histories", ("simulate_timelines",)),
            (
                "Each simulation's values, common random numbers",
                ("simulation_samples",),
            ),
            (
                "Repair crews' jobs and chain",
                ("crew_jobs", "crew_states", "crews_couple"),
            ),
            ("Compare two designs", ("compare",)),
        ],
    ),
    (
        "Costs and spares",
        [
            ("Long-run cost rate", ("expected_cost_rate",)),
            ("Expected cost in a window", ("expected_cost",)),
            ("Expected net present value", ("expected_npv",)),
            ("A plan against what happened", ("plan_vs_actual",)),
            (
                "What a plan is worth now, and what each event did to it",
                ("value_now",),
            ),
            (
                "What each next planned replacement is worth now",
                ("next_actions",),
            ),
            (
                "Simulated net present value (distribution)",
                ("npv_distribution",),
            ),
            (
                "Best time to switch blocks' running (simulated NPV)",
                ("best_switch_time",),
            ),
            (
                "Two plans' net present values compared",
                ("compare_npv",),
            ),
            (
                "Least spend for a bad run's downtime (simulated)",
                ("least_spend_for_downtime",),
            ),
            ("Cost in each of a run of windows", ("cost_by_window",)),
            ("Simulated cost (distribution)", ("cost",)),
            ("Total cost of ownership", ("total_cost",)),
            (
                "Each component's actions per unit time",
                ("node_action_rates",),
            ),
            (
                "A replaced component's renewal cycle",
                ("replacement_cycle",),
            ),
            (
                "Planned and unplanned downtime, failures the plan avoids",
                ("maintenance_effect",),
            ),
            ("Spares demand and stock", ("spares_demand", "spares_stock")),
            (
                "Repairable spares over bases and a depot",
                ("spares_front", "spares_allocation"),
            ),
            (
                "Where each part is best repaired, or thrown away",
                ("repair_levels",),
            ),
        ],
    ),
    (
        "Structure",
        [
            (
                "Minimal path and cut sets",
                (
                    "minimal_cut_sets",
                    "cut_sets",
                    "minimal_path_sets",
                    "path_sets",
                    "get_min_cut_sets",
                    "get_min_path_sets",
                    "get_all_path_sets",
                ),
            ),
            (
                "Prime implicants (NOT gates)",
                ("prime_implicants",),
            ),
            ("Each path set's probability", ("path_set_probabilities",)),
            (
                "Cut sets ranked by probability, with their shares",
                ("ranked_cut_sets",),
            ),
            ("Irrelevant components", ("find_irrelevant_components",)),
            (
                "Structure sizes (counts, depth, core)",
                (
                    "structure_summary",
                    "count_minimal_path_sets",
                    "count_minimal_cut_sets",
                ),
            ),
            ("The core that does not reduce", ("core_structure",)),
            ("Junctions (drawing nodes)", ("junctions",)),
            (
                "Convert to and from an RBD",
                ("to_rbd", "from_rbd", "from_diagram", "to_repairable_rbd"),
            ),
            (
                "Capacity distribution",
                ("capacity_distribution", "system_capacity"),
            ),
            ("Capacity over time", ("point_capacity", "mission_capacity")),
            (
                "What each loss of capacity does to a demand",
                ("capacity_importance",),
            ),
            (
                "Delivered against a demand that varies over time",
                ("delivery",),
            ),
            (
                "How each analysis is computed",
                (
                    "analysis_routes",
                    "is_analytically_solvable",
                    "get_non_analytic_nodes",
                ),
            ),
            ("Rebuild it with a change to its arguments", ("spec",)),
            (
                "Save and load (dict, JSON)",
                ("to_dict", "to_json", "from_dict", "from_json"),
            ),
            ("Export to Open-PSA (MEF)", ("to_open_psa",)),
            ("Import from Open-PSA (MEF)", ("from_open_psa",)),
        ],
    ),
    (
        "Event trees (an initiating event through its barriers)",
        [
            (
                "Each sequence's probability and frequency",
                ("sequence_probabilities", "sequence_frequencies"),
            ),
            ("Each outcome's frequency", ("outcome_frequencies",)),
            (
                "Expected consequence (total risk), each outcome's share",
                ("expected_consequence",),
            ),
            (
                "Frequency of a consequence of N or more (F-N curve)",
                ("exceedance_frequencies",),
            ),
            (
                "Each sequence as one fault tree (its prime implicants)",
                ("sequence_tree",),
            ),
        ],
    ),
    (
        "Safety functions (voted channels, proof tests, diagnostics)",
        [
            (
                "PFDavg, and where it comes from",
                ("SafetyFunction.pfd_avg", "SafetyFunction.pfd_breakdown"),
            ),
            (
                "PFH (frequency of a dangerous failure)",
                ("SafetyFunction.pfh",),
            ),
            ("Spurious-trip rate", ("SafetyFunction.spurious_trip_rate",)),
            (
                "SIL band, safe failure fraction",
                ("SafetyFunction.sil", "SafetyFunction.safe_failure_fraction"),
            ),
            (
                "Architectural constraints: the SIL that may be claimed",
                ("SafetyFunction.architectural_constraints",),
            ),
            (
                "Every result in one call, votes in series",
                ("SafetyFunction.results", "SafetyFunction.series"),
            ),
            (
                "Votes of votes (2oo4 as 1oo2 of 2oo2)",
                ("SafetyFunction.vote",),
            ),
            (
                "A result over uncertain failure rates and betas",
                ("SafetyFunction.measure_uncertainty",),
            ),
            (
                "Levers: rates, repairs, proof tests and betas, set",
                ("SafetyFunction.levers", "SafetyFunction.with_levers"),
            ),
            (
                "Saving and loading (dict, JSON)",
                (
                    "SafetyFunction.to_dict",
                    "SafetyFunction.from_dict",
                    "SafetyFunction.to_json",
                    "SafetyFunction.from_json",
                ),
            ),
            (
                "IEC 61508-6's simplified formulas, to compare",
                ("SafetyFunction.simplified_formulas",),
            ),
            (
                "How each result is computed",
                ("SafetyFunction.analysis_routes",),
            ),
        ],
    ),
    (
        "Campaigns (legs of repeated missions or periods, a fleet, a kit)",
        [
            (
                "Each leg and the campaign completed",
                ("Campaign.completion",),
            ),
            (
                "Expected missions completed by leg",
                ("Campaign.missions_completed",),
            ),
            (
                "Expected failures and part demands by leg",
                ("Campaign.failures",),
            ),
            (
                "How sure each is, from the fits of the lives",
                (
                    "Campaign.completion_uncertainty",
                    "Campaign.missions_completed_uncertainty",
                    "Campaign.failures_uncertainty",
                ),
            ),
            (
                "The state at each leg's end, and handed on",
                ("Campaign.states", "Campaign.hand_off"),
            ),
            ("How each result is computed", ("Campaign.analysis_routes",)),
        ],
    ),
    (
        "Mission programmes (a fleet's missions over time, its ground work "
        "and spares)",
        [
            (
                "Missions flown, completed and lost, and time fit to fly",
                ("MissionProgramme.simulate",),
            ),
            (
                "Parts used by period, every mission flown",
                ("MissionProgramme.spares_demand",),
            ),
            (
                "Spares to hold for a share flown, completed or fit",
                ("MissionProgramme.spares_stock",),
            ),
            (
                "How each result is computed",
                ("MissionProgramme.analysis_routes",),
            ),
        ],
    ),
    (
        "Importance measures",
        [
            ("Birnbaum", ("birnbaum_importance",)),
            ("Structural", ("structural_importance",)),
            ("Improvement potential", ("improvement_potential",)),
            ("Risk achievement worth", ("risk_achievement_worth",)),
            ("Risk reduction worth", ("risk_reduction_worth",)),
            ("Criticality", ("criticality_importance",)),
            ("Fussell-Vesely", ("fussell_vesely",)),
            ("Differential (DIM)", ("differential_importance",)),
            ("Joint (second order)", ("joint_importance",)),
            ("Barlow-Proschan", ("barlow_proschan_importance",)),
            (
                "Shares of a safety function's PFDavg, common cause apart",
                ("pfd_breakdown",),
            ),
            (
                "Each block's part in each phase's failures",
                ("failure_drivers",),
            ),
            (
                "Rate of change over time",
                ("reliability_rate", "availability_rate"),
            ),
            ("Uncertainty importance", ("uncertainty_importance",)),
            ("Every measure in one call", ("importances",)),
            ("All measures given a state", ("importances_given_state",)),
            (
                "Top event given each event",
                ("conditional_probabilities",),
            ),
            (
                "Parameter sensitivity, levers",
                (
                    "parameter_sensitivity",
                    "levers",
                    "with_levers",
                    "with_rates",
                ),
            ),
            (
                "Tornado data (each lever at its low and high)",
                ("tornado",),
            ),
        ],
    ),
    (
        "Uncertainty",
        [
            (
                "Of the reliability or availability",
                (
                    "sf_uncertainty",
                    "mean_availability_uncertainty",
                    "reliability_interval",
                    "unreliability_interval",
                    "point_availability_uncertainty",
                    "mission_availability_uncertainty",
                ),
            ),
            (
                "Of the top event probability",
                ("top_event_probability_uncertainty",),
            ),
            (
                "Of the MTTF",
                (
                    "mean_uncertainty",
                    "mean_time_to_failure_uncertainty",
                    "mean_time_to_failure_interval",
                ),
            ),
            (
                "Of the B-life",
                ("bx_life_uncertainty", "time_to_reliability_uncertainty"),
            ),
            (
                "Of each phase's failure probability",
                ("phase_failure_probabilities_uncertainty",),
            ),
            (
                "Of the expected time a mission runs",
                ("expected_mission_time_uncertainty",),
            ),
            (
                "Of each sequence's and outcome's frequency",
                (
                    "sequence_frequencies_uncertainty",
                    "outcome_frequencies_uncertainty",
                ),
            ),
            (
                "Of the expected consequence",
                ("expected_consequence_uncertainty",),
            ),
            ("Of the cost rate", ("expected_cost_rate_uncertainty",)),
            (
                "Of the net present value",
                ("expected_npv_uncertainty",),
            ),
        ],
    ),
    (
        "Design and maintenance",
        [
            (
                "Reliability allocation",
                (
                    "simple_allocation",
                    "equal_allocation",
                    "cost_based_allocation",
                    "improvement_allocation",
                    "minimum_effort_allocation",
                    "agree_allocation",
                    "feasibility_allocation",
                ),
            ),
            (
                "Availability, MTTF and MTTR allocation",
                ("availability_allocation", "mttf_mttr_allocation"),
            ),
            ("Redundancy allocation", ("allocate_redundancy",)),
            (
                "Reliability-redundancy allocation",
                ("allocate_reliability_redundancy",),
            ),
            ("Cost-reliability front", ("redundancy_front",)),
            (
                "Optimal replacement intervals",
                ("optimal_replacement_intervals", "with_intervals"),
            ),
            (
                "Optimal proof-test intervals",
                ("optimal_inspection_intervals",),
            ),
        ],
    ),
]

#: Public methods that are not analyses: the structure evaluated at one
#: state, the event loop's steps and the node names.
NOT_ANALYSES = frozenset(
    {
        "held_probabilities",
        "importance",
        "initialize_event_queue",
        "is_system_working",
        "next_event",
        "node_names",
        "occurs",
        "system_probability",
        "system_timeline",
    }
)

#: The families of analyses the node tables give, by model type: the
#: methods of each.
FAMILIES: Dict[str, List[Tuple[str, Tuple[str, ...]]]] = {
    "NonRepairableRBD": [
        ("Reliability", ("sf", "ff")),
        ("MTTF", ("mean",)),
        ("B-life", ("bx_life", "time_to_reliability")),
        ("Given a state", ("sf_given_state", "mean_residual_life")),
        (
            "Importance",
            (
                "birnbaum_importance",
                "criticality_importance",
                "fussell_vesely",
                "risk_achievement_worth",
                "risk_reduction_worth",
                "improvement_potential",
                "differential_importance",
                "joint_importance",
                "barlow_proschan_importance",
            ),
        ),
        ("Sensitivity", ("parameter_sensitivity", "tornado")),
        ("Uncertainty", ("sf_uncertainty", "mean_uncertainty")),
        ("Allocation", ("allocate_redundancy", "simple_allocation")),
        ("Capacity", ("capacity_distribution",)),
        ("Simulation", ("random",)),
    ],
    "RepairableRBD": [
        ("Long run", ("mean_availability", "mean_unavailability")),
        (
            "Frequency",
            (
                "system_failure_frequency",
                "mean_up_time",
                "mean_down_time",
            ),
        ),
        (
            "Over time",
            ("point_availability", "mission_availability", "expected_events"),
        ),
        ("Costs", ("expected_cost_rate", "expected_cost", "expected_npv")),
        (
            "Importance",
            (
                "birnbaum_importance",
                "criticality_importance",
                "fussell_vesely",
                "risk_achievement_worth",
                "risk_reduction_worth",
                "improvement_potential",
                "differential_importance",
                "joint_importance",
                "barlow_proschan_importance",
                "availability_rate",
                "pfd_breakdown",
            ),
        ),
        ("Sensitivity", ("parameter_sensitivity", "tornado")),
        (
            "Uncertainty",
            (
                "mean_availability_uncertainty",
                "expected_cost_rate_uncertainty",
                "expected_npv_uncertainty",
            ),
        ),
        (
            "Allocation",
            ("allocate_redundancy", "availability_allocation"),
        ),
        (
            "Intervals",
            ("optimal_replacement_intervals", "optimal_inspection_intervals"),
        ),
        ("Spares", ("spares_demand", "spares_stock")),
        ("Capacity", ("capacity_distribution", "point_capacity")),
        ("Simulation", ("availability", "cost", "simulate_timelines")),
    ],
    "NonRepairable": [
        ("Failures over a window", ("failures",)),
        ("Long-run availability", ("mean_availability", "failure_frequency")),
        (
            "Best age, and its cost",
            (
                "optimal_replacement_policy",
                "cost_rate",
                "age_replacement_value",
            ),
        ),
        (
            "The next replacement",
            (
                "optimal_next_replacement",
                "skip_next_replacement",
                "compare_replacement_options",
                "delay_effect",
                "slack_effect",
                "renewal_forecast",
            ),
        ),
        (
            "Counts and costs by window",
            ("cost_distribution", "cost_by_window", "counts_by_window"),
        ),
        (
            "Policies on opportunities",
            ("optimal_opportunity_policy", "opportunity_policy_cost"),
        ),
    ],
}

#: The node tables' rows: a kind of node or component, and the catalogue's
#: diagram with one.
NODES: Dict[str, List[Tuple[str, str]]] = {
    "NonRepairable": [
        ("A surpyval model that wears out", "wearing"),
        ("An exponential life", "constant rate"),
        ("A life some units of which never fail", "some never fail"),
        ("A life with units dead on arrival", "some dead on arrival"),
        ("A fitted degradation process", "a degradation process"),
        ("A non-parametric estimate", "an estimate"),
        ("A nested RBD (a subassembly)", "a subassembly"),
        ("A standby or degrading life", "standby"),
        ("A standby life, only simulated", "standby, only simulated"),
        ("Replaced over a time, not at once", "replaced over a time"),
    ],
    "NonRepairableRBD": [
        ("A surpyval model", "plain"),
        ("A fitted model (with its covariance)", "fitted"),
        ("A fit with a cure share and zero-inflation", "fitted shares"),
        ("A probability per demand", "fixed"),
        ("A mixture (`MixtureModel`)", "mixture"),
        ("A regression node (covariates)", "regression"),
        ("A joint model's unit, given its readings", "joint"),
        ("A degrading node", "degrading"),
        ("A fitted degradation process", "degradation process"),
        ("Cold standby, units not exponential", "convolved standby"),
        ("Standby with no reliability of its own", "simulated standby"),
        ("A Markov component with a lifetime", "Markov life"),
        ("Load sharing", "load sharing"),
        ("A repeated node", "repeated"),
        ("A repeated standby node", "repeated standby"),
        ("A nested RBD", "nested, worked out"),
        ("A junction", "junction in series"),
        ("A beta-factor common-cause group", "common cause"),
        ("An MGL common-cause group", "common cause, MGL"),
        ("An alpha-factor common-cause group", "common cause, alpha factor"),
        ("Components that need others", "dependencies"),
        ("Capacities", "capacities"),
        ("A structure too meshed to work out", "too meshed"),
    ],
    "RepairableRBD": [
        ("Any life and repair", "costed_pairs"),
        ("A fitted life", "fitted life"),
        ("A fitted Crow-AMSAA process", "fitted Crow-AMSAA process"),
        ("A fitted G1, ARA or ARI process", "fitted ARA process"),
        ("A probability per demand", "fixed probability"),
        ("A probability per demand, with a demand rate", "demand"),
        ("A probability per demand, at set times", "demand times"),
        ("A probability per demand, on a demand plan", "demand plan"),
        ("A life with a demand mode beside it", "life with a demand mode"),
        (
            "A life with demands at set times beside it",
            "life with demands at set times",
        ),
        ("A life with a demand plan beside it", "life with a demand plan"),
        ("A mixture life", "mixture life"),
        ("A fitted degradation process life", "degradation process life"),
        ("Operated part of the time (duty)", "operated part of the time"),
        (
            "Tasks counted in running hours (duty)",
            "operated part of the time, maintained by running hours",
        ),
        (
            "A standby or load-sharing life, simulated",
            "simulated standby life",
        ),
        ("A delay before the repair", "a delay before the repair"),
        ("k-out-of-n", "koon"),
        ("A nested RBD", "nested_one_level"),
        ("A junction", "junction, bought"),
        ("Capacities", "capacities"),
        ("Age replacement", "age replacement, priced"),
        ("Block replacement", "block replacement"),
        ("Opportunistic maintenance", "opportunistic maintenance"),
        ("Replacement on condition", "replaced on condition"),
        (
            "Replacement on condition by level",
            "replaced on condition by level",
        ),
        ("Hidden failures, tested", "tested, Weibull"),
        ("Tests that take time", "tested, taking time"),
        ("Tests that can miss a failure", "tested, missing"),
        ("An upgrade (another life from a time)", "upgraded at a time"),
        ("An upgrade, age-replaced", "upgraded at a time, age-replaced"),
        ("An upgrade, tested", "upgraded at a time, tested"),
        (
            "An upgrade, the unit in service kept",
            "upgraded at a time, the unit in service kept",
        ),
        (
            "An upgrade, block-replaced, the unit in service kept",
            "upgraded at a time, block-replaced, the unit in service kept",
        ),
        (
            "An upgrade, tested, the unit in service kept",
            "upgraded at a time, tested, the unit in service kept",
        ),
        (
            "An upgrade, tests that take time",
            "upgraded at a time, tests that take time",
        ),
        (
            "An upgrade, tests of varying length",
            "upgraded at a time, tests of varying length",
        ),
        (
            "An upgrade, tests that take time, the unit in service kept",
            "upgraded at a time, tests that take time, the unit kept",
        ),
        ("A shelf of spares", "a shelf of spares"),
        ("Imperfect repair by Kijima I", "imperfect repair"),
        (
            "Imperfect repair by Kijima I, replaced at the *N*-th failure",
            "imperfect repair, replaced at its failures",
        ),
        ("Imperfect repair by Kijima II", "imperfect repair that settles"),
        ("Minimal repair", "minimal repair in no time"),
        (
            "Minimal repair, repairs that take time",
            "minimal repair, repairs that take time",
        ),
        ("Limited repair crews", "one repair crew"),
        (
            "Limited repair crews, lives that wear, repairs at one rate",
            "one repair crew, lives that wear",
        ),
        (
            "Limited repair crews, asked for after a delay",
            "a delay before a limited crew",
        ),
        (
            "Repair crews with a delay before they start",
            "a repair crew with a delay",
        ),
        ("Repair crews that work shifts", "repair crews on shifts"),
        ("A standby group", "standby group"),
        ("Components that stop for want of others", "dependents that stop"),
        (
            "Components that fail with others, limited repair crews",
            "dependents that fail, one repair crew",
        ),
        (
            "Components that fail with others, not exponential",
            "dependents that fail, Weibull",
        ),
        (
            "Components that run on without what they need",
            "dependents that run on",
        ),
        (
            "Components that wear faster while others are down",
            "failures that load others",
        ),
        (
            "Those, limited repair crews",
            "failures that load others, one repair crew",
        ),
        (
            "Those, not exponential",
            "failures that load others, Weibull",
        ),
        (
            "Those, not exponential, limited repair crews",
            "failures that load others, Weibull, one repair crew",
        ),
        ("A Markov component (states and rates)", "Markov component"),
        (
            "A Markov component with a capacity in each state",
            "Markov component, capacities",
        ),
        ("A beta-factor group, revealed failures", "common cause, revealed"),
        (
            "A beta-factor group, revealed failures, repairs not exponential",
            "common cause, log-normal repairs",
        ),
        ("A beta-factor group, tested", "common cause, tested"),
        (
            "An alpha-factor group, revealed failures",
            "common cause, alpha factor",
        ),
        (
            "A group whose tests take time",
            "common cause, timed tests and repairs",
        ),
        ("A structure too meshed to work out", "too meshed"),
    ],
}

SYMBOLS = {
    routes.EXACT: "E",
    routes.NUMERICAL: "N",
    routes.SIMULATED: "S",
}


def _model_table() -> str:
    names = list(MODELS)
    lines = [
        "| | " + " | ".join(f"`{n}`" for n in names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for section, rows in CAPABILITIES:
        lines.append(f"| **{section}** |" + " |" * len(names))
        for label, methods in rows:
            cells = []
            for name, cls in MODELS.items():
                have = [m for m in methods if _has(name, cls, m)]
                cells.append(f"`{have[0]}`" if have else "—")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _has(name: str, cls, method: str) -> bool:
    """Whether the model type ``name`` has ``method``: its own, or as
    ``Class.method`` that of a class that builds its diagrams (see
    ``BUILDERS``)."""
    builder, _, own = method.rpartition(".")
    if builder:
        built, model = BUILDERS[builder]
        return model == name and callable(getattr(built, own, None))
    return callable(getattr(cls, method, None))


def _gap_kind(call, rbd) -> bool:
    """Whether a refused analysis is a gap: the method raises
    ``NotImplementedError``, not ``routes.Refused`` (nothing to work on)."""
    try:
        call(rbd)
    except routes.Refused:
        return False
    except NotImplementedError:
        return True
    return True


def _node_table(model: str) -> str:
    from repyability.tests.catalogue import (
        nonrepairable_kinds,
        part_kinds,
        repairable_kinds,
    )
    from repyability.tests.test_analysis_routes import (
        NONREPAIRABLE_CALLS,
        REPAIRABLE_CALLS,
    )
    from repyability.tests.test_part_routes import PART_CALLS

    build, calls = {
        "NonRepairableRBD": (nonrepairable_kinds, NONREPAIRABLE_CALLS),
        "RepairableRBD": (repairable_kinds, REPAIRABLE_CALLS),
        "NonRepairable": (part_kinds, PART_CALLS),
    }[model]
    kinds = build()
    families = FAMILIES[model]
    lines = [
        "| | " + " | ".join(name for name, _ in families) + " |",
        "|---|" + "---|" * len(families),
    ]
    for label, kind in NODES[model]:
        rbd = kinds[kind]
        report = rbd.analysis_routes()
        cells = []
        for _, methods in families:
            seen, gaps = [], []
            for method in methods:
                route = report[method]
                if route.route != routes.REFUSED:
                    if SYMBOLS[route.route] not in seen:
                        seen.append(SYMBOLS[route.route])
                elif _gap_kind(calls[method], rbd):
                    gaps.append(method)
            seen.sort(key="ENS".index)
            cell = " ".join(seen)
            if gaps:
                if len(gaps) == len(methods):
                    refused = "✗"
                elif len(gaps) <= 2:
                    refused = "✗ " + ", ".join(f"`{m}`" for m in gaps)
                else:
                    refused = f"✗ {len(gaps)} of {len(methods)}"
                cell = f"{cell}; {refused}" if cell else refused
            cells.append(cell or "–")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def matrix() -> str:
    """The README's capability section, between its markers."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nonrepairable = _node_table("NonRepairableRBD")
        repairable = _node_table("RepairableRBD")
        part = _node_table("NonRepairable")
    return "\n".join(
        [
            START,
            "",
            "Which analyses each model type has (the method; — where it "
            "has none):",
            "",
            _model_table(),
            "",
            "How each family of analyses is worked out on a diagram with "
            "each kind of node or component: **E** exact, **N** numerical "
            "(to a stated accuracy), **S** simulated, **✗** refused as not "
            "worked out (naming the methods, or counting them, where only "
            "some are), – where the diagram has nothing the analysis works "
            "on. Made from `analysis_routes()` on the test "
            "catalogue's diagrams.",
            "",
            "<details><summary><code>NonRepairableRBD</code>, by node"
            "</summary>",
            "",
            nonrepairable,
            "",
            "</details>",
            "",
            "<details><summary><code>RepairableRBD</code>, by component"
            "</summary>",
            "",
            repairable,
            "",
            "</details>",
            "",
            "<details><summary><code>NonRepairable</code>, one part, by its "
            "life</summary>",
            "",
            part,
            "",
            "</details>",
            "",
            END,
        ]
    )


def write(path: pathlib.Path) -> None:
    """Put ``matrix()`` into the README at ``path``, between its markers."""
    text = path.read_text()
    start, end = text.index(START), text.index(END) + len(END)
    path.write_text(text[:start] + matrix() + text[end:])


if __name__ == "__main__":
    write(pathlib.Path(__file__).resolve().parents[2] / "README.md")
