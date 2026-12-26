"""A block inspected at a shutdown's given times and kept unless it is due
(``"older_than"``, or on condition with a threshold), valued stretch by
stretch over a horizon (``_condition_replacement.
condition_plan_availability``): against the same block at a shutdown on a
period when the times are equally spaced, against renewing it at every
outage (a threshold of 0) and against no task (an age past the horizon),
and against the simulation, from new and from a state."""

import numpy as np
import pytest
import surpyval as surv

from repyability import NodeState, RepairableRBD
from repyability.rbd import routes

E = surv.Exponential.from_params
W = surv.Weibull.from_params
LIFE = W([200.0, 2.0])
TIMES = [30.0, 90.0, 210.0, 240.0]
Z = 4.0


def unit(preventive=None, calendar=None, duration=10.0):
    """A wearing unit, repaired at rate 0.5, held by shutdown "line"."""
    spec = {
        "reliability": LIFE,
        "repairability": E([0.5]),
        "repair_cost": 4.0,
    }
    if preventive is not None:
        spec["preventive"] = {"shutdown": "line", "cost": 3.0, **preventive}
    shut = {"duration": duration, **(calendar or {"times": TIMES})}
    return RepairableRBD(
        [("s", "a"), ("a", "t")], {"a": spec}, shutdowns={"line": shut}
    )


def plain(**more):
    return dict(control_variate=False, conditional=False, **more)


def test_equally_spaced_times_are_the_shutdown_on_that_period():
    T = 300.0
    given = unit({"older_than": 100.0}, {"times": [20.0, 120.0, 220.0]})
    period = unit({"older_than": 100.0}, {"period": 100.0, "offset": 20.0})
    t = np.linspace(0.0, T, 61)
    np.testing.assert_allclose(
        given.point_availability(t), period.point_availability(t), atol=1e-7
    )
    assert given.expected_cost(T).mean == pytest.approx(
        period.expected_cost(T).mean, rel=1e-7
    )
    a, b = given.expected_events(T), period.expected_events(T)
    assert a.node_preventive["a"] == pytest.approx(
        b.node_preventive["a"], rel=1e-7
    )


def test_a_threshold_of_0_renews_at_every_outage():
    T = 300.0
    kept = unit({"policy": "condition", "threshold": 0.0})
    renewed = unit({})
    t = np.linspace(0.0, T, 61)
    np.testing.assert_allclose(
        kept.point_availability(t), renewed.point_availability(t), atol=1e-7
    )
    assert kept.expected_events(T).node_failures["a"] == pytest.approx(
        renewed.expected_events(T).node_failures["a"], rel=1e-7
    )


def test_an_age_past_the_horizon_renews_nothing(monkeypatch):
    """An age the unit never reaches: the same as no task, to the grids'
    errors.

    The two are worked out on grids of their own. The kept side's has
    ``N`` steps to a stretch (here every stretch is short beside the life's
    spread, so ``N`` is ``_block_replacement._MIN_STEPS``, 2,000), and its
    error is second order in the step. It is measured where the two differ
    most, at 115, against the unit's renewal equations solved apart from
    the package (by the trapezoidal rule, on steps of 0.04, 0.02 and 0.01
    extrapolated: 0.0091877387768 down): 4.8e-10 at ``N`` = 1,000, 1.2e-10
    at 2,000, 3.1e-11 at 4,000 and 8.6e-12 at 8,000, so ``N**2`` times it
    is 5e-4. The bound is that rounded up to its next power of ten, 1e-3.
    What is left between the two is the error of the unit with no task,
    whose grid is not ``N``'s: 3.1e-9 at most over the times, bounded in
    the same way.

    The order is checked too, from the errors at ``N`` and ``2 N``: a
    factor between 2 sqrt(2) and 4 sqrt(2) (an order between 3/2 and
    5/2)."""
    from repyability.rbd import _block_replacement

    T, C, at_115 = 300.0, 1e-3, 0.0091877387768135
    t = np.linspace(0.0, T, 61)
    never = {"older_than": 1e6}

    def error():
        return abs(unit(never).point_unavailability(115.0) - at_115)

    N = _block_replacement._MIN_STEPS
    kept, alone = (unit(task).point_availability(t) for task in (never, None))
    assert np.max(np.abs(kept - alone)) <= 1e-8
    coarse = error()
    assert coarse <= C / N**2
    assert unit(never).expected_events(T).node_preventive[
        "a"
    ] == pytest.approx(0.0, abs=1e-9)
    monkeypatch.setattr(_block_replacement, "_MIN_STEPS", 2 * N)
    fine = error()
    assert 2.0 * np.sqrt(2.0) * fine <= coarse <= 4.0 * np.sqrt(2.0) * fine


@pytest.mark.parametrize(
    "preventive",
    [{"older_than": 70.0}, {"policy": "condition", "threshold": 0.2}],
)
@pytest.mark.parametrize(
    "state", [None, {"a": NodeState(age=120.0)}, {"a": NodeState(alive=False)}]
)
def test_the_simulation_agrees(preventive, state):
    T, rbd = 300.0, unit(preventive)
    route = rbd.analysis_routes()["mission_availability"].route
    assert route in (routes.EXACT, routes.NUMERICAL)
    run = rbd.availability(
        T, mc_samples=20_000, seed=3, state=state, **plain()
    )
    interval = run.mean_availability_interval()
    exact = rbd.mission_availability(T, state=state)
    assert abs(interval.estimate - exact) <= Z * interval.standard_error
    cost = rbd.expected_cost(T, state=state).mean
    assert abs(run.cost.sample_mean - cost) <= Z * run.cost.sample_se


def test_a_test_at_given_times_is_still_simulated():
    rbd = unit()
    tested = RepairableRBD(
        rbd._init_args["edges"],
        {
            "a": {
                **rbd._init_args["components"]["a"],
                "inspection": {"shutdown": "line"},
            }
        },
        shutdowns=rbd._init_args["shutdowns"],
    )
    assert tested.analysis_routes()["expected_npv"].route == routes.REFUSED
    assert unit({"older_than": 70.0}).analysis_routes()[
        "expected_npv"
    ].route in (routes.EXACT, routes.NUMERICAL)
