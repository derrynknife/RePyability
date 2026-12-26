"""Results that serialise and print predictably (#235): ``to_dict()`` on
every result, ready for ``json.dumps``; short reprs; the capacity's mean a
property, as the other results' values are; and no warning from a risk
reduction worth that is infinite."""

import dataclasses
import json
import math
import warnings

import numpy as np
import pytest
import surpyval as surv

from repyability import (
    ConditionalRun,
    ControlVariate,
    FaultTree,
    MarkovModel,
    NonRepairable,
    NonRepairableRBD,
    PlanEvent,
    RepairableRBD,
    SparesDemand,
    Timeline,
    total_cost_by_window,
)
from repyability.rbd.results import _ResultMapping

W, E = surv.Weibull.from_params, surv.Exponential.from_params
PAIR = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
# Tuple node names, which JSON cannot hold as keys.
TUPLES = [
    ("s", ("pump", 1)),
    ("s", ("pump", 2)),
    (("pump", 1), "t"),
    (("pump", 2), "t"),
]


def unit(**extra):
    return {
        "reliability": W([100, 2]),
        "repairability": E([0.5]),
        "repair_cost": 10.0,
        **extra,
    }


def as_json(result):
    """The result's ``to_dict()`` through JSON and back."""
    return json.loads(json.dumps(result.to_dict()))


def fields_of(result):
    return {field.name for field in dataclasses.fields(result)}


@pytest.fixture(scope="module")
def repairable():
    return RepairableRBD(PAIR, {"a": unit(), "b": unit()})


@pytest.fixture(scope="module")
def availability(repairable):
    return repairable.availability(1000.0, mc_samples=1000, seed=1)


def test_an_availability_result_goes_through_json(availability):
    out = as_json(availability)
    assert set(out) == fields_of(availability)
    assert out["n_simulations"] == 1000
    assert out["criticalities"]["iou"]["up"].keys() == {"a", "b"}
    assert len(out["timeline"]) == len(availability.timeline)
    assert out["cost"]["n_simulations"] == 1000
    assert isinstance(out["control_variate"], (dict, type(None)))


def test_the_results_of_the_exact_methods_go_through_json(repairable):
    results = [
        repairable.expected_events(1000.0),
        repairable.expected_cost(1000.0),
        repairable.availability_rate(100.0),
        repairable.pfd_breakdown(),
        repairable.spares_demand(300.0)["a"],
        repairable.spares_demand(300.0, parts={"p": ["a", "b"]})["p"],
        repairable.spares_stock(10.0, fill_rate=0.9)["a"],
        repairable.expected_npv(
            1000.0, discount_rate=1e-3, value_rate=1.0, periods=2
        ),
        repairable.plan_vs_actual(
            {
                "a": Timeline.from_outages([(100.0, 110.0)], end=400.0),
                "b": Timeline([], end=400.0),
            },
            400.0,
            1000.0,
            discount_rate=1e-3,
            value_rate=1.0,
        ),
        repairable.value_now(
            [PlanEvent(100.0, "failed", "a"), PlanEvent(110, "restored", "a")],
            400.0,
            1000.0,
            discount_rate=1e-3,
            value_rate=1.0,
        ),
        repairable.maintenance_effect(),
        repairable.maintenance_effect(1000.0),
        repairable.maintenance_effect(
            1000.0, method="simulate", mc_samples=50
        ),
        repairable.expected_events_by_window(width=500.0, count=2),
        repairable.availability_kinds(),
    ]
    for result in results:
        assert isinstance(result, _ResultMapping)
        assert set(as_json(result)) == fields_of(result)
    demand = as_json(results[4])
    assert demand["probabilities"] == pytest.approx(
        results[4].probabilities.tolist()
    )
    assert as_json(results[5])["members"] == ["a", "b"]


def test_a_safety_function_s_results_go_through_json():
    from repyability import SafetyChannel, SafetyFunction, sil_band

    channel = SafetyChannel(
        2e-6,
        3e-6,
        5e-6,
        repair=8.0,
        proof_test_interval=8760.0,
        element_type="B",
    )
    function = SafetyFunction({"a": channel, "b": channel}, 1, beta=0.1)
    result = function.results("low_demand")
    out = as_json(result)
    assert set(out) == fields_of(result)
    assert out["sil"]["sil"] == 3 and out["sil"]["measure"] == "pfd_avg"
    assert out["pfd_breakdown"]["pfd_avg"] == result.pfd_avg
    assert out["safe_failure_fraction"] == {"a": 0.8, "b": 0.8}
    # A PFH's band has no risk reduction factor.
    assert (
        as_json(sil_band(3e-8, "high_demand"))["risk_reduction_factor"] is None
    )
    formulas = as_json(function.simplified_formulas())
    assert len(formulas["down_times"]) == 2
    claim = function.architectural_constraints("1H", "low_demand")
    out = as_json(claim)
    assert set(out) == fields_of(claim)
    assert out["sil_reached"]["sil"] == 3 and out["sil_claimed"] == 2
    assert out["sil_allowed"] == {"('a', 'b')": 2}
    assert set(function.analysis_routes().to_dict()) == set(
        function.analysis_routes()
    )


def test_a_markov_model_s_results_go_through_json():
    model = MarkovModel(
        ["up", "down"],
        {("up", "down"): 0.01, ("down", "up"): 0.5},
        up=["up"],
        cost_rates={"down": 100.0},
        move_costs={("up", "down"): 20.0},
    )
    visits = model.expected_visits([0.0, 10.0])
    out = as_json(visits)
    assert set(out) >= fields_of(visits)
    assert out["time"]["down"] == list(visits.time["down"])
    assert out["moves"]["('up', 'down')"] == list(visits.moves["up", "down"])
    cost = model.expected_cost(10.0)
    assert set(as_json(cost)) >= fields_of(cost)
    assert as_json(cost)["by_state"] == {"down": cost.by_state["down"]}
    assert cost.cost_rate == cost.mean / 10.0


def test_a_reliability_allocation_goes_through_json():
    rbd = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {"a": W([100, 2]), "b": W([90, 2])},
    )
    need = rbd.agree_allocation(0.9, {"a": 1, "b": 2}, 10.0)
    out = as_json(need)
    assert set(out) == fields_of(need)
    assert out["reliability"] == need["reliability"] == need.reliability
    assert set(out["mttf"]) == {"a", "b"}


def test_the_single_unit_policies_go_through_json():
    from repyability import (
        FailureLimitPolicy,
        MaintenancePolicy,
        NonRepairable,
    )

    policy = NonRepairable(
        W([1000, 2.5]), planned_cost=1.0, unplanned_cost=5.0
    ).optimal_replacement_policy()
    assert isinstance(policy, MaintenancePolicy)
    limit = FailureLimitPolicy(7, 0.031)
    for result in (policy, limit):
        assert isinstance(result, _ResultMapping)
        out = as_json(result)
        assert set(out) == fields_of(result)
        assert out["cost_rate"] == result.cost_rate
        assert result["cost_rate"] == result.cost_rate
    assert as_json(policy)["interval"] == policy.interval
    assert as_json(limit)["failure_count"] == 7
    assert (
        repr(limit) == "FailureLimitPolicy(failure_count=7, cost_rate=0.031)"
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        policy.interval = 1.0


def test_how_sure_a_policy_s_interval_is_goes_through_json():
    from surpyval.recurrent import CrowAMSAA

    from repyability import (
        FailureFinding,
        MaintenancePolicy,
        NonRepairable,
        Repairable,
        optimal_failure_finding_interval,
    )

    unit = Repairable(
        CrowAMSAA.fit([245, 512, 703, 863, 1004, 1133, 1252, 1363])
    )
    unit.set_repair_and_overhaul_costs(cr=1.0, co=5.0)
    policy = unit.optimal_overhaul_policy(
        uncertainty="fit", n_draws=200, seed=1
    )
    # Some draws have no test interval: a trip off line 24 h for each.
    trip = NonRepairable(
        surv.Exponential.fit(
            [400_000, 700_000, 300_000, 600_000], c=[0, 0, 0, 1]
        )
    )
    with pytest.warns(UserWarning, match="have no interval"):
        finding = optimal_failure_finding_interval(
            trip,
            target_unavailability=0.01,
            test_duration=24.0,
            uncertainty="fit",
            n_draws=100,
            seed=1,
        )
    assert isinstance(policy, MaintenancePolicy)
    assert isinstance(finding, FailureFinding)
    assert np.any(np.isinf(policy.uncertainty["interval"].samples))
    assert finding.uncertainty["interval"].undefined > 0
    for result in (policy, finding):
        out = as_json(result)
        assert set(out) == fields_of(result)
        assert set(out["uncertainty"]) == set(result.uncertainty)
        for name, spread in result.uncertainty.items():
            said = out["uncertainty"][name]
            assert set(said) == fields_of(spread)
            np.testing.assert_array_equal(said["samples"], spread.samples)
            assert said["nominal"] == result[name]
            assert (said["n_draws"], said["band"]) == (
                spread.n_draws,
                "confidence",
            )
        assert len(repr(result)) < 1500


def test_counts_and_totals_by_window_go_through_json():
    part = NonRepairable(W([100, 2]), planned_cost=1.0, unplanned_cost=5.0)
    counts = part.counts_by_window([50.0, 90.0], 40.0, resets=True, units=3)
    spend = total_cost_by_window([part.cost_by_window([50.0, 90.0])] * 2)
    for result in (counts, spend):
        out = as_json(result)
        assert set(out) == fields_of(result)
        assert set(out["total"]) == fields_of(result.total)
        assert len(out["windows"]) == 2
        # A window prints short; its chances are in its arrays.
        assert len(repr(result.total)) < 400
        assert "array" not in repr(result.total)
    assert as_json(counts)["total"]["units"] == 3
    assert as_json(spend)["parts"] == 2


def test_a_simulated_cost_goes_through_json(repairable):
    cost = repairable.cost(1000.0, mc_samples=200, seed=1)
    out = as_json(cost)
    assert set(out) == fields_of(cost)
    assert len(out["samples"]) == 200


def test_a_capacity_distribution_goes_through_json():
    rbd = NonRepairableRBD(
        PAIR, {"a": W([100, 2]), "b": W([90, 2])}, capacity={"a": 1, "b": 2}
    )
    capacity = rbd.capacity_distribution(50.0)
    out = as_json(capacity)
    assert out["levels"] == capacity.levels.tolist()
    assert out["probabilities"] == pytest.approx(
        capacity.probabilities.tolist()
    )


def test_an_interval_goes_through_json():
    rbd = NonRepairableRBD(PAIR, {"a": W([100, 2]), "b": W([90, 2])})
    interval = rbd.mean_time_to_failure_interval(mc_samples=500, seed=1)
    out = as_json(interval)
    assert set(out) == fields_of(interval)
    assert out["lower"] <= out["estimate"] <= out["upper"]


def test_an_uncertainty_result_goes_through_json():
    lives = np.random.default_rng(2).weibull(2, 30) * 100
    rbd = NonRepairableRBD(
        PAIR, {"a": surv.Weibull.fit(lives), "b": W([90, 2])}
    )
    result = rbd.mean_uncertainty(n_draws=100, seed=1)
    assert len(as_json(result)["samples"]) == 100
    importance = rbd.uncertainty_importance(50.0, n_draws=100, seed=1)
    assert set(as_json(importance)) == fields_of(importance)


def test_node_names_that_are_tuples_become_text():
    rbd = RepairableRBD(TUPLES, {("pump", 1): unit(), ("pump", 2): unit()})
    result = rbd.availability(100.0, mc_samples=50, seed=1)
    up = as_json(result)["criticalities"]["iou"]["up"]
    assert set(up) == {"('pump', 1)", "('pump', 2)"}
    pairs = NonRepairableRBD(
        TUPLES, {("pump", 1): W([100, 2]), ("pump", 2): W([90, 2])}
    ).joint_importance(50.0)
    out = json.loads(json.dumps(pairs.to_dict()))
    first = out["('pump', 1)"]
    assert first["('pump', 2)"] == pytest.approx(
        float(pairs[("pump", 1), ("pump", 2)])
    )


def test_a_route_goes_through_json(repairable):
    routes = repairable.analysis_routes()
    out = json.loads(json.dumps({k: v.to_dict() for k, v in routes.items()}))
    assert (
        out["mean_availability"]["route"] == routes["mean_availability"].route
    )
    assert set(out["availability"]) == set(routes["availability"].to_dict())


def test_timelines_go_through_json(repairable):
    run = repairable.simulate_timelines(500.0, mc_samples=5, seed=1)
    out = as_json(run)
    assert set(out) == fields_of(run)
    assert len(out["system"]["timelines"]) == 5
    first = json.loads(json.dumps(run.system[0].to_dict()))
    assert first["end"] == 500.0
    assert first["changes"] == run.system[0].changes.tolist()
    assert first["changes"]  # the first history changes state


# -- short reprs --------------------------------------------------------------


def test_the_reprs_are_summaries(repairable, availability):
    assert len(repr(availability)) < 400
    cost = repairable.cost(1000.0, mc_samples=1000, seed=1)
    assert len(repr(cost)) < 300
    demand = SparesDemand(np.full(500, 1 / 500), 1e4, 1, "exact")
    assert len(repr(demand)) < 200
    assert "values>" in repr(demand)
    assert len(repr(repairable.availability)) < 200
    assert len(repr(repairable)) < 200


def test_a_control_variate_and_a_conditional_run_print_short():
    twin = np.linspace(0.0, 1.0, 10_000)
    control = ControlVariate(twin, exact=0.9, coefficient=1.0, correlation=1)
    assert len(repr(control)) < 200
    assert repr(control).endswith("n_simulations=10000)")
    run = ConditionalRun(
        modules=("m",),
        states=2,
        availability_square=0.5,
        whole=False,
        uptimes=np.ones((1000, 2)),
        costs=None,
    )
    assert len(repr(run)) < 200
    assert "n_simulations=1000" in repr(run)


# -- the capacity's mean, a property ------------------------------------------


def test_the_capacity_mean_is_a_property():
    rbd = NonRepairableRBD(
        PAIR, {"a": W([100, 2]), "b": W([90, 2])}, capacity={"a": 1, "b": 2}
    )
    capacity = rbd.capacity_distribution(50.0)
    expected = float(capacity.levels @ capacity.probabilities)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert capacity.mean == pytest.approx(expected)
        assert float(capacity.mean) == pytest.approx(expected)
    assert type(capacity.mean) is float


def test_spares_mean_is_still_a_property():
    demand = SparesDemand(np.array([0.5, 0.5]), 1.0, 1, "exact")
    assert demand.mean == 0.5


# -- a risk reduction worth that is infinite ----------------------------------


def test_an_infinite_risk_reduction_worth_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rbd = NonRepairableRBD(PAIR, {"a": W([100, 2]), "b": W([90, 2])})
        worth = rbd.risk_reduction_worth(50.0)
        repairable = RepairableRBD(PAIR, {"a": unit(), "b": unit()})
        repairable_worth = repairable.risk_reduction_worth()
        tree = FaultTree(
            {"T": ("and", ["a", "b"])}, {"a": 0.01, "b": 0.02}
        ).risk_reduction_worth()
    for values in (worth, repairable_worth, tree):
        assert all(math.isinf(float(v)) for v in values.values())
