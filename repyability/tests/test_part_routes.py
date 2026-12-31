"""``analysis_routes()`` of a single part, a repaired unit, a fleet and a
life: each method does what the report says, on every kind of them in the
catalogue."""

import inspect

import numpy as np
import pytest

from repyability import (
    DegradingNode,
    JointNode,
    LoadSharingModel,
    MarkovComponent,
    NonRepairable,
    NonRepairableRBD,
    Opportunities,
    Opportunity,
    PosteriorPredictive,
    RegressionNode,
    Repairable,
    RepairOrReplace,
    RepeatedNode,
    RepeatedStandbyNode,
    StandbyModel,
)
from repyability.rbd import routes
from repyability.tests import catalogue
from repyability.tests.test_analysis_routes import behaves_as_reported
from repyability.utils.wrappers import numpy_seed

TIMES = [0.0, 30.0, 90.0]


def seeded(call):
    """``call`` with numpy's global RNG seeded, for draws that take no
    seed."""

    def run(what):
        with numpy_seed(1):
            return call(what)

    return run


def public(cls) -> set:
    """The names of a class's public methods."""
    return {
        name
        for name, _ in inspect.getmembers(cls, callable)
        if not name.startswith("_")
    }


# -- lives -------------------------------------------------------------------

LIFE_CLASSES = (
    StandbyModel,
    RepeatedStandbyNode,
    RepeatedNode,
    LoadSharingModel,
    DegradingNode,
    MarkovComponent,
    JointNode,
    RegressionNode,
    PosteriorPredictive,
)

LIFE_CALLS = {
    **{
        name: (lambda name: lambda life: getattr(life, name)(TIMES))(name)
        for name in (
            "sf",
            "ff",
            "df",
            "Hf",
            "hf",
            "point_availability",
            "point_unavailability",
            "stage_probabilities",
            "state_probabilities",
            "capacity_distribution",
        )
    },
    **{
        name: (lambda name: lambda life: getattr(life, name)())(name)
        for name in (
            "mean",
            "stage_fractions",
            "steady_state",
            "mean_availability",
            "mean_unavailability",
            "failure_frequency",
        )
    },
    "cs": lambda life: life.cs(20.0, 40.0),
    "qf": lambda life: life.qf([0.1, 0.5]),
    "random": seeded(lambda life: life.random(3)),
}

#: What a life has that is not an analysis of it.
NOT_OF_A_LIFE = {
    "analysis_routes",
    "from_dict",
    "rate_names",
    "to_dict",
    "with_rates",
}


@pytest.mark.parametrize("name", sorted(catalogue.life_kinds()))
def test_every_life_does_what_its_report_says(name):
    life = catalogue.life_kinds()[name]
    report = life.analysis_routes()
    assert set(report) == public(type(life)) - NOT_OF_A_LIFE
    for method, route in report.items():
        behaves_as_reported(route, lambda: LIFE_CALLS[method](life))


def test_the_catalogue_has_a_life_of_every_class():
    kinds = {type(life) for life in catalogue.life_kinds().values()}
    assert kinds == set(LIFE_CLASSES)


def test_a_life_s_routes_follow_what_it_is_made_of():
    found = {
        name: tuple(
            life.analysis_routes()[method].route for method in ("sf", "mean")
        )
        for name, life in catalogue.life_kinds().items()
    }
    refused = ("refused", "refused")
    assert found == {
        "standby, closed form": ("exact", "exact"),
        "standby, a chain": ("exact", "numerical"),
        "standby, hot": ("exact", "numerical"),
        "standby, one at a time": ("numerical", "numerical"),
        "standby, two running": ("numerical", "numerical"),
        "standby, two running, warm": ("numerical", "numerical"),
        "standby, two running, warm, spares that differ": (
            "numerical",
            "numerical",
        ),
        "standby, three running, spares that differ": (
            "numerical",
            "numerical",
        ),
        "standby, only simulated": refused,
        "standby of units only simulated": refused,
        "standby, hot, of standbys": ("numerical", "numerical"),
        "standby of fixed lives": ("numerical", "numerical"),
        "repeated standby": ("numerical", "numerical"),
        "repeated standby of units only simulated": refused,
        "repeated": ("exact", "numerical"),
        "repeated, of units only simulated": refused,
        "sharing a load, closed form": ("exact", "numerical"),
        "sharing a load, alike": ("numerical", "numerical"),
        "sharing a load, different": ("numerical", "numerical"),
        "sharing a load, different, a chain": ("exact", "numerical"),
        "sharing a load, different, three lost": ("numerical", "numerical"),
        "sharing a load, different and only simulated": refused,
        "degrading": ("numerical", "exact"),
        "degrading, one stage": ("exact", "exact"),
        "degrading, a stage only simulated": refused,
        "a chain, repaired": refused,
        "a chain, not repaired": ("exact", "exact"),
        "a joint model": ("numerical", "numerical"),
        "a regression": ("exact", "numerical"),
        "a regression along steps": ("exact", "numerical"),
        "a regression along a path": ("numerical", "numerical"),
        "a regression known on its data": ("exact", "refused"),
        "a Bayesian fit": ("exact", "exact"),
    }


def test_a_density_may_refuse_where_a_life_may_jump():
    kinds = catalogue.life_kinds()
    jumps = {
        name
        for name, life in kinds.items()
        if "df" in life.analysis_routes()
        and life.analysis_routes()["df"].may_refuse
    }
    assert jumps == {"standby of fixed lives"}
    with pytest.raises(NotImplementedError, match="ff, instead"):
        kinds["standby of fixed lives"].df(30.0)


def test_a_diagram_s_report_sees_into_its_nodes_units():
    # A standby whose own unit has no reliability has none either.
    rbd = NonRepairableRBD(
        [("s", "a"), ("a", "t")],
        {"a": catalogue.life_kinds()["standby of units only simulated"]},
    )
    report = rbd.analysis_routes()
    behaves_as_reported(report["sf"], lambda: rbd.sf(TIMES))
    assert report["sf"].route == routes.REFUSED
    assert report["sf"].nodes == ("a",)


# -- parts -------------------------------------------------------------------

#: One stop far apart, so that the policies on it are quick to work out.
STOPS = Opportunities([Opportunity("stop", period=80.0)], any_day=False)

PART_CALLS = {
    "failures": lambda part: part.failures([20.0, 60.0], age=10.0),
    "avg_replacement_time": lambda part: part.avg_replacement_time(50.0),
    "cost_rate": lambda part: part.cost_rate([50.0, 90.0]),
    "mean_availability": lambda part: part.mean_availability(),
    "mean_unavailability": lambda part: part.mean_unavailability(),
    "failure_frequency": lambda part: part.failure_frequency(),
    "find_optimal_replacement": lambda part: part.find_optimal_replacement(),
    "optimal_replacement_policy": lambda part: (
        part.optimal_replacement_policy()
    ),
    "optimal_next_replacement": lambda part: (
        part.optimal_next_replacement(20.0)
    ),
    "skip_next_replacement": lambda part: (
        part.skip_next_replacement(50.0, resets=True)
    ),
    "compare_replacement_options": lambda part: (
        part.compare_replacement_options(20.0, 10.0, 50.0)
    ),
    "delay_effect": lambda part: part.delay_effect(20.0, 10.0, 20.0),
    "cost_of_waiting_for_visit": lambda part: (
        part.cost_of_waiting_for_visit(20.0, 10.0, [15.0])
    ),
    "cost_of_missed_visit": lambda part: (
        part.cost_of_missed_visit(20.0, 10.0, 20.0, miss_probability=0.1)
    ),
    "slack_effect": lambda part: part.slack_effect(50.0, 10.0),
    "age_replacement_value": lambda part: (
        part.age_replacement_value(50.0, discount_rate=1e-3)
    ),
    "renewal_forecast": lambda part: (
        part.renewal_forecast(100.0, 50.0, resets=True)
    ),
    "cost_distribution": lambda part: part.cost_distribution(100.0),
    "cost_by_window": lambda part: part.cost_by_window([50.0, 100.0]),
    "counts_by_window": lambda part: part.counts_by_window([50.0, 100.0]),
    "optimal_opportunity_policy": lambda part: (
        part.optimal_opportunity_policy(STOPS, max_age=160.0)
    ),
    "opportunity_policy_cost": lambda part: (
        part.opportunity_policy_cost(STOPS, {"stop": 40.0}, max_age=160.0)
    ),
    "next_event": seeded(lambda part: (part.reset(), part.next_event())),
}

#: What sets a part up, and the prices worked out for one.
NOT_OF_A_PART = {
    "analysis_routes",
    "opportunity_prices",
    "reset",
    "set_costs_planned_and_unplanned",
}


@pytest.mark.parametrize("name", sorted(catalogue.part_kinds()))
def test_every_part_does_what_its_report_says(name):
    part = catalogue.part_kinds()[name]
    report = part.analysis_routes()
    assert set(PART_CALLS) == set(report)
    for method, call in PART_CALLS.items():
        behaves_as_reported(report[method], lambda: call(part))


def test_the_part_report_covers_every_public_analysis():
    # (``cost_rate`` is a function each part is given.)
    assert set(PART_CALLS) == public(NonRepairable) - NOT_OF_A_PART | {
        "cost_rate"
    }


def test_a_part_s_routes_follow_its_life_and_costs():
    kinds = catalogue.part_kinds()

    def refused(name):
        report = kinds[name].analysis_routes()
        return {m for m, route in report.items() if route.route == "refused"}

    assert not refused("wearing")
    on_one_life = {
        "optimal_next_replacement",
        "skip_next_replacement",
        "compare_replacement_options",
        "delay_effect",
        "cost_of_waiting_for_visit",
        "cost_of_missed_visit",
        "slack_effect",
        "renewal_forecast",
        "cost_distribution",
        "cost_by_window",
        "counts_by_window",
    }
    # (The windows' counts take an arrangement's life, worked out.)
    windows = {"cost_distribution", "cost_by_window", "counts_by_window"}
    assert refused("standby") == on_one_life - windows
    assert refused("an estimate") == on_one_life | {
        "failures",
        "mean_availability",
        "mean_unavailability",
        "failure_frequency",
    }
    assert refused("standby, only simulated") == set(PART_CALLS) - {
        "next_event"
    }
    assert refused("replaced over a time") == windows
    assert set(PART_CALLS) - refused("no costs") == {
        "failures",
        "avg_replacement_time",
        "mean_availability",
        "mean_unavailability",
        "failure_frequency",
        "counts_by_window",
        "next_event",
    }


def test_a_part_that_never_pays_to_replace_needs_no_search():
    for name in ("constant rate", "some never fail"):
        part = catalogue.part_kinds()[name]
        report = part.analysis_routes()
        assert report["find_optimal_replacement"].route == routes.EXACT
        assert part.find_optimal_replacement() == np.inf


def test_a_life_at_a_unit_s_covariates_is_simulated_over_a_window():
    # A regression's quantiles take one share or more, and a round of
    # draws may ask for none.
    part = NonRepairable(
        catalogue.life_at_load(), planned_cost=1.0, unplanned_cost=5.0
    )
    given = {"every": 300.0, "resets": True}
    exact = part.cost_distribution(600.0, **given)
    drawn = part.cost_distribution(
        600.0, **given, method="simulate", mc_samples=4000, seed=1
    )
    assert abs(drawn.mean - exact.mean) < 5.0 * drawn.standard_error


# -- repaired units and fleets ----------------------------------------------

UNIT_CALLS = {
    "cost": lambda unit: unit.cost(100.0, **DRAWN),
    "cost_rate": lambda unit: unit.cost_rate([50.0, 100.0], **DRAWN),
    "find_optimal_overhaul_interval": lambda unit: (
        unit.find_optimal_overhaul_interval(**DRAWN)
    ),
    "optimal_overhaul_policy": lambda unit: (
        unit.optimal_overhaul_policy(**DRAWN)
    ),
    "expected_time_to_nth_failure": lambda unit: (
        unit.expected_time_to_nth_failure(2, **DRAWN)
    ),
    "find_optimal_replacement_failure_count": lambda unit: (
        unit.find_optimal_replacement_failure_count(max_failures=5, **DRAWN)
    ),
    "optimal_failure_limit_policy": lambda unit: (
        unit.optimal_failure_limit_policy(max_failures=5, **DRAWN)
    ),
    "overhaul_replace_cost_rate": lambda unit: (
        unit.overhaul_replace_cost_rate(50.0, 2, 0.5, 10.0)
    ),
    "optimal_overhaul_replace_policy": lambda unit: (
        unit.optimal_overhaul_replace_policy(
            0.5, 10.0, max_cycles=3, max_failures=3
        )
    ),
}
DRAWN = {"mc_samples": 20, "seed": 1}


@pytest.mark.parametrize("name", sorted(catalogue.repaired_unit_kinds()))
def test_every_repaired_unit_does_what_its_report_says(name):
    unit = catalogue.repaired_unit_kinds()[name]
    report = unit.analysis_routes()
    assert set(UNIT_CALLS) == set(report)
    for method, call in UNIT_CALLS.items():
        behaves_as_reported(report[method], lambda: call(unit))


def test_the_repaired_unit_report_covers_every_public_analysis():
    assert set(UNIT_CALLS) == public(Repairable) - {
        "analysis_routes",
        "set_repair_and_overhaul_costs",
    }


def test_a_repaired_unit_s_routes_follow_its_process():
    found = {
        name: tuple(
            unit.analysis_routes()[method].route
            for method in (
                "cost_rate",
                "optimal_overhaul_policy",
                "expected_time_to_nth_failure",
                "overhaul_replace_cost_rate",
            )
        )
        for name, unit in catalogue.repaired_unit_kinds().items()
    }
    other = ("exact", "numerical", "numerical", "exact")
    assert found == {
        "minimal repair": ("exact", "numerical", "exact", "exact"),
        "minimal repair, no power law": other,
        "minimal repair, failures that die out": other,
        "imperfect repair": ("numerical", "numerical", "simulated", "refused"),
        "no costs": ("refused", "refused", "exact", "refused"),
    }


FLEET_CALLS = {
    "fleet_policy": lambda fleet: fleet.fleet_policy(**BANDS),
    "break_even_frailty": lambda fleet: (
        fleet.break_even_frailty(50.0, max_failures=5)
    ),
    "unit_decision": lambda fleet: (
        fleet.unit_decision(50.0, frailty=1.5, **BANDS)
    ),
    "unit_decisions": lambda fleet: fleet.unit_decisions({1: 50.0}, **BANDS),
}
BANDS = {"max_failures": 5, "mc_samples": 2, "seed": 1}


@pytest.mark.parametrize("name", sorted(catalogue.fleet_kinds()))
def test_every_fleet_does_what_its_report_says(name):
    fleet = catalogue.fleet_kinds()[name]
    report = fleet.analysis_routes()
    assert set(FLEET_CALLS) == set(report)
    for method, call in FLEET_CALLS.items():
        behaves_as_reported(report[method], lambda: call(fleet))
    known = name == "fitted"
    assert (report["unit_decisions"].route != routes.REFUSED) == known


def test_the_fleet_report_covers_every_public_analysis():
    assert set(FLEET_CALLS) == public(RepairOrReplace) - {"analysis_routes"}
