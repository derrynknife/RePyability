"""Which of the package's results the accuracy check covers: every public
result there is (``results``), and those with no problem yet
(``NOT_YET``)."""

import inspect
from typing import FrozenSet, Set

import repyability
from repyability import maintenance, schedule
from repyability.tests import capabilities

#: Methods and functions that do not give a number that can be nearer the
#: right answer or further from it.
NOT_NUMBERS: FrozenSet[str] = frozenset(
    # How a result is worked out.
    "analysis_routes is_simulated is_analytically_solvable never_fails "
    "get_non_analytic_nodes crews_couple "
    # The model itself: saved, read, drawn or put together in another form.
    "to_dict to_json from_dict from_json from_open_psa to_open_psa to_rbd "
    "from_rbd to_repairable_rbd from_diagram from_spec spec diagram "
    "sequence_tree series vote levers with_levers with_intervals with_rates "
    "rate_names capacities task reset set_costs_planned_and_unplanned "
    "set_repair_and_overhaul_costs parallel k_out_of_n shutdown_spec "
    "shock_nodes process_spec model_parameters covariate_count npv_schema "
    "describe "
    # Its parts, listed or counted: right or wrong, not near.
    "core_structure structure_summary cut_sets path_sets get_all_path_sets "
    "get_min_cut_sets get_min_path_sets minimal_cut_sets minimal_path_sets "
    "prime_implicants find_irrelevant_components junctions "
    "count_minimal_cut_sets count_minimal_path_sets required_group_size "
    "group_size "
    # What a simulation draws, and its running.
    "shards run_shard simulate_chunk simulate_timelines simulation_samples "
    "random_block hand_off seed_entropy warm_up "
    # Other results, put together.
    "results summary".split()
)

#: The classes with results that are not in the README's table of
#: capabilities. (Functions are all found.)
CLASSES = (
    maintenance.UnitPlan,
    repyability.NonRepairable,
    repyability.Repairable,
    repyability.RepairOrReplace,
    repyability.StandbyModel,
    repyability.LoadSharingModel,
    repyability.DegradingNode,
    repyability.MarkovComponent,
    repyability.RegressionNode,
    repyability.JointNode,
    repyability.PosteriorPredictive,
    repyability.BetaFactor,
    repyability.MGL,
    repyability.AlphaFactor,
    repyability.Shocks,
    schedule.Task,
    schedule.UsageForecast,
)

#: The results with no problem yet. The list only gets shorter: a new
#: result comes with its problem.
NOT_YET: FrozenSet[str] = frozenset()


def results() -> Set[str]:
    """Every public result, as ``"Class.method"`` or a function's name."""
    found = set()
    for _, rows in capabilities.CAPABILITIES:
        for method in (m for _, methods in rows for m in methods):
            found |= {
                f"{name}.{method}"
                for name, cls in capabilities.MODELS.items()
                if hasattr(cls, method)
            } or {method}
    for cls in CLASSES:
        found |= {
            f"{cls.__name__}.{name}"
            for name, _ in inspect.getmembers(cls, inspect.isfunction)
            if not name.startswith("_")
        }
    for module in (repyability, schedule):
        found |= {
            name
            for name in module.__all__
            if inspect.isfunction(getattr(module, name))
        }
    return {name for name in found if name.split(".")[-1] not in NOT_NUMBERS}
