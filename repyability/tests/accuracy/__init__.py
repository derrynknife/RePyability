"""The accuracy standard's problems, and the check of the package on them.

``standard`` holds the promise's numbers, and what a problem is.
``chain`` works out right answers for systems that change over time. Each
of the other modules holds the problems of one family of results. Run them
with ``python -m repyability.tests.accuracy``.
"""

import importlib

#: The modules of problems. A new one is added here.
FAMILIES = (
    "any_life",
    "availability_kinds",
    "before_zero",
    "by_age",
    "calendar",
    "chains",
    "crews_between_many",
    "crews_buffers",
    "design",
    "diagrams",
    "dynamic",
    "engines",
    "event_trees",
    "failing_soon",
    "fault_trees",
    "first_failures_on_dates",
    "forecasts",
    "large",
    "levels",
    "markov_nodes",
    "mended",
    "missions",
    "missions_ranges",
    "missions_repairs",
    "money",
    "networks",
    "nonrepairable",
    "of_one_rate",
    "on_a_lattice",
    "on_the_clock",
    "other_lives",
    "paths_and_levers",
    "plan_choices",
    "played",
    "programmes",
    "repairable",
    "repairable_designs",
    "restored",
    "reviewed_parts",
    "reviewed_repairable",
    "reviewed_schedules",
    "reviewed_systems",
    "safety_functions",
    "schedules",
    "shared",
    "single_parts",
    "spares",
    "spares_sites",
    "standby_groups_that_wear",
    "standby_pairs",
    "system_results",
    "systems_by_month",
    "undone",
    "unit_plans",
    "unrepaired_designs",
    "upgraded",
    "value_now",
)


def load() -> dict:
    """Every problem, by name. (All of them or none: without mpmath, which
    many of their right answers take, it raises and says so.)"""
    digits = importlib.import_module(f"{__name__}.digits")
    digits.needed()
    for family in FAMILIES:
        importlib.import_module(f"{__name__}.{family}")
    from repyability.tests.accuracy.standard import PROBLEMS

    return PROBLEMS
