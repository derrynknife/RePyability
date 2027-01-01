"""Duty plans that change over time, and the calendar an analysis runs on
(UC-64 of the schedule README).

A block's ``"duty"`` takes a share of the time or a ``DutySchedule``: on a
plan that changes, its life is drawn in operating hours and put on the
calendar through the plan (``_duty.PlannedLife``), and a task counted in
operating time falls when the plan reaches it. A unit whose repairs and
tasks take no time is then its operating-time process seen through the
plan, ``M(D(t))``: the exact methods follow it so (a
``TimeChangedCurve``), and the simulation is checked against the one-node
diagram with no duty.
"""

import math

import numpy as np
import pytest
import surpyval as surv

from repyability import NodeState, NonRepairable, RepairableRBD
from repyability.rbd import _compiled, _event_loop, _events, _timeline_runs
from repyability.rbd._duty import PlannedLife
from repyability.rbd.serialisation import rbd_from_json, rbd_to_json
from repyability.schedule import (
    CalendarContext,
    DutyPlan,
    DutySchedule,
    Recurrence,
    Shifts,
    UsageForecast,
    events_by_period,
    failures_by_period,
)

ONE = [("s", "a"), ("a", "t")]
W = surv.Weibull.from_params([400.0, 2.0])
PLAN = DutySchedule(
    "hours", (0.0, 1000.0, 2000.0, 3000.0), (1.0, 0.25, 0.0, 0.5)
)


def planned(**more):
    spec = {"reliability": W, "repairability": "instant", "repair_cost": 1.0}
    return RepairableRBD(ONE, {"a": {**spec, **more, "duty": PLAN}})


# -- the plan's clock -------------------------------------------------------


def test_the_operating_time_and_its_inverse():
    life = PlannedLife(W, PLAN, "a")
    t = np.array([0.0, 500.0, 1000.0, 1400.0, 2500.0, 3000.0, 3600.0])
    np.testing.assert_array_equal(
        life.operating(t), [0.0, 500.0, 1000.0, 1100.0, 1250.0, 1250.0, 1550.0]
    )
    # The first time each is reached: a stretch at no duty is passed over.
    assert [life.inverse(h) for h in (0.0, 1100.0, 1250.0, 1550.0)] == [
        0.0,
        1400.0,
        2000.0,
        3600.0,
    ]
    np.testing.assert_allclose(life.sf(t), W.sf(life.operating(t)))


def test_a_life_is_drawn_in_operating_hours_from_when_it_starts():
    life = PlannedLife(W, PLAN, "a")
    u = 0.3
    x = float(W.qf(np.array([u]))[0])
    # Put in at 1500 h (1125 operating hours), it fails when the plan
    # has run x more.
    assert life.life_left(1500.0, 0.0, u) == life.inverse(1125.0 + x) - 1500.0


def test_a_plan_of_one_share_is_that_duty_to_the_bit():
    one = DutySchedule("hours", (0.0,), (0.25,))
    spec = {
        "reliability": W,
        "repairability": surv.Exponential.from_params([0.1]),
    }
    by_plan = RepairableRBD(ONE, {"a": {**spec, "duty": one}})
    by_share = RepairableRBD(ONE, {"a": {**spec, "duty": 0.25}})
    assert by_plan.components["a"].reliability.params.tolist() == (
        by_share.components["a"].reliability.params.tolist()
    )
    a = by_plan.availability(2000.0, mc_samples=200, seed=4)
    b = by_share.availability(2000.0, mc_samples=200, seed=4)
    np.testing.assert_array_equal(a.availability, b.availability)


# -- the simulation against the operating-time process ----------------------


@pytest.mark.parametrize(
    "task",
    [
        None,
        {"policy": "block", "interval": 300.0},
        {"policy": "age", "interval": 300.0},
    ],
    ids=["run to failure", "block", "age"],
)
def test_a_unit_is_its_operating_process_seen_through_its_plan(task):
    more = (
        {} if task is None else {"preventive": {**task, "basis": "operating"}}
    )
    rbd = planned(**more)
    end = 4000.0
    hours = rbd.components["a"].reliability.operating(end)
    spec = {"reliability": W, "repairability": "instant", "repair_cost": 1.0}
    if task is not None:
        spec["preventive"] = dict(task)
    exact = RepairableRBD(ONE, {"a": spec}).expected_events_by_window(
        np.array([hours])
    )
    # The simulation alone (not the exact means it would take).
    run = rbd.cost(end, mc_samples=4000, seed=7, control_variate=False)
    # Bounds fixed before the run: four standard errors.
    assert abs(run.mean - exact.node_failures["a"][0]) < 4.0 * run.mean_se


# -- exact values through the plan ------------------------------------------


@pytest.mark.parametrize(
    "task",
    [
        None,
        {"policy": "block", "interval": 300.0},
        {"policy": "age", "interval": 300.0},
    ],
    ids=["run to failure", "block", "age"],
)
def test_the_exact_methods_follow_the_operating_process_through_the_plan(
    task,
):
    more = (
        {} if task is None else {"preventive": {**task, "basis": "operating"}}
    )
    rbd = planned(**more)
    ends = np.array([500.0, 1500.0, 2000.0, 2500.0, 4000.0])
    hours = rbd.components["a"].reliability.operating(ends)
    spec = {"reliability": W, "repairability": "instant", "repair_cost": 1.0}
    if task is not None:
        spec["preventive"] = dict(task)
    alone = RepairableRBD(ONE, {"a": spec})
    # The plan stands still from 2000 to 3000: 2500 h is 1250 operating
    # hours, as 2000 h is.
    reference = alone.expected_events_by_window(np.unique(hours))
    by_hours = {
        key: np.interp(
            hours,
            np.unique(hours),
            np.cumsum(getattr(reference, key)["a"]),
        )
        for key in ("node_failures", "node_preventive")
    }
    got = rbd.expected_events_by_window(ends)
    for key, want in by_hours.items():
        np.testing.assert_allclose(
            np.cumsum(getattr(got, key)["a"]), want, rtol=0.0, atol=1e-12
        )
    assert got.node_failures["a"][3] == 0.0  # no running, no failures
    assert rbd.analysis_routes()["expected_events"].route == "numerical"


def test_a_constant_rate_through_the_plan_against_the_closed_form():
    # An exponential life in operating hours, repaired at once: it fails
    # at its rate times the share run, so by t it has failed lam D(t)
    # times, and a repair cost c is worth c lam (integral of exp(-r s)
    # times the share at s) at 0.
    lam, c, r = 1.0 / 500.0, 80.0, 2e-4
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": surv.Exponential.from_params([lam]),
                "repairability": "instant",
                "repair_cost": c,
                "duty": PLAN,
            }
        },
    )
    ends = np.array([700.0, 1600.0, 2600.0, 3900.0])
    events = rbd.expected_events_by_window(ends)
    hours = rbd.components["a"].reliability.operating(ends)
    np.testing.assert_allclose(
        np.cumsum(events.node_failures["a"]), lam * hours, rtol=1e-7
    )
    times = np.array(PLAN.times + (3900.0,))
    shares = np.array(PLAN.shares)
    npv = (
        c
        * lam
        * float(
            np.sum(shares * (np.exp(-r * times[:-1]) - np.exp(-r * times[1:])))
            / r
        )
    )
    got = rbd.expected_cost(3900.0, discount_rate=r).mean
    assert math.isclose(got, npv, rel_tol=1e-7)
    assert math.isclose(
        rbd.expected_cost(3900.0).mean, c * lam * hours[-1], rel_tol=1e-7
    )


def test_counts_through_the_plan_are_taken_at_the_operating_time_itself():
    # An Erlang-2 life at rate lam in operating hours, repaired at once,
    # fails M(h) = lam h / 2 - 1/4 + exp(-2 lam h) / 4 times in h of them.
    # Its grid's points are in operating hours, and the times asked for
    # fall between them: on a line there the count was 1e-7 off at 500 h.
    lam = 1.0 / 200.0
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": surv.Gamma.from_params([2.0, lam]),
                "repairability": "instant",
                "duty": PLAN,
            }
        },
    )
    ends = np.array([500.0, 1500.0, 2500.0, 3700.0, 4000.0])
    hours = rbd.components["a"].reliability.operating(ends)
    exact = lam * hours / 2.0 - 0.25 + np.exp(-2.0 * lam * hours) / 4.0
    got = np.cumsum(rbd.expected_events_by_window(ends).node_failures["a"])
    np.testing.assert_allclose(got, exact, rtol=1e-7, atol=0.0)


def test_a_plan_that_changes_beside_a_unit_on_the_calendar():
    # A series pair, both repaired at once: the system fails whenever
    # either does, so its failures are theirs added up.
    rbd = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {
            "a": {"reliability": W, "repairability": "instant", "duty": PLAN},
            "b": {
                "reliability": surv.Exponential.from_params([1 / 900.0]),
                "repairability": "instant",
            },
        },
    )
    ends = np.array([1000.0, 2500.0, 4000.0])
    got = rbd.expected_events_by_window(ends)
    np.testing.assert_allclose(
        got.system_failures,
        got.node_failures["a"] + got.node_failures["b"],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        np.cumsum(got.node_failures["b"]), ends / 900.0, rtol=1e-7
    )


def test_a_usage_task_falls_where_the_forecast_reaches_it():
    frame = UsageForecast.calendar("2027-01-01", "2028-01-01")
    shifts = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00")).forecast(
        "2027-01-01", "2028-01-01"
    )
    context = CalendarContext(frame, {"a": shifts})
    spec = {
        "reliability": surv.Weibull.from_params([3000.0, 2.0]),
        "repairability": "instant",
        "preventive": {"interval": 4000.0, "basis": "operating"},
    }
    rbd = context.diagram(RepairableRBD(ONE, {"a": spec}))
    due = rbd._preventive["a"].due(0.0)
    expected = context.model_time([shifts.moment(4000.0)])[0]
    assert math.isclose(due, expected, rel_tol=0.0, abs_tol=1e-9)
    assert shifts.moment(4000.0).isoformat().startswith("2027-12-16T22:00")


def test_a_task_on_a_rule_is_replaced_at_its_dates():
    frame = UsageForecast.calendar("2027-01-01", "2028-01-01")
    context = CalendarContext(frame)
    rule = Recurrence.monthly(
        weekday="Monday", nth=1, every=3, anchor="2027-01-01"
    )
    spec = {
        "reliability": W,
        "repairability": "instant",
        "preventive": {"replace_at": context.rule_times(rule, at="06:00")},
    }
    rbd = context.diagram(RepairableRBD(ONE, {"a": spec}))
    # 4 January, 5 April, 5 July and 4 October, at 06:00.
    days = np.array([3, 94, 185, 276]) * 24.0 + 6.0
    np.testing.assert_allclose(rbd._preventive["a"].times, days)


@pytest.mark.parametrize("age", [None, 40.0])
def test_events_by_period_on_a_plan_that_changes(age):
    # Repairs that take time: worked out from new, simulated from an age.
    frame = UsageForecast.calendar("2027-01-01", "2027-04-01")
    shifts = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00")).forecast(
        "2027-01-01", "2027-04-01"
    )
    spec = {
        "reliability": surv.Weibull.from_params([300.0, 2.0]),
        "repairability": surv.Exponential.from_params([0.125]),
        "repair_cost": 100.0,
    }
    rbd = RepairableRBD(ONE, {"a": spec})
    months = events_by_period(
        rbd,
        CalendarContext(frame, {"a": shifts}),
        state=None if age is None else {"a": NodeState(age=age)},
        cost=True,
        discount=0.07,
        mc_samples=300,
        seed=2,
    )
    failures = months.events.node_failures["a"]
    if age is None:
        assert "mean cost is exact" in months.notes[0]
        np.testing.assert_allclose(months.cost.mean, failures * 100.0)
        # (A month's failures vary by less than a Poisson count would.)
        np.testing.assert_allclose(
            months.cost.simulated_mean,
            failures * 100.0,
            atol=5 * 100.0 * math.sqrt(failures.max() / 300),
        )
    else:
        assert "simulations' histories" in months.notes[0]
        np.testing.assert_allclose(
            months.cost.simulated_mean, failures * 100.0
        )
    assert np.all(months.expected_npv < months.cost.mean)


def test_events_by_period_through_a_plan_agrees_with_the_part_alone():
    # Repaired at once, the unit is its operating process seen through
    # the shifts: events_by_period is exact, and gives what the part's
    # own forecast through the same shifts gives.
    frame = UsageForecast.calendar("2027-01-01", "2027-07-01")
    shifts = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00")).forecast(
        "2027-01-01", "2027-07-01"
    )
    life = surv.Weibull.from_params([900.0, 2.0])
    spec = {"reliability": life, "repairability": "instant"}
    rbd = RepairableRBD(ONE, {"a": {**spec, "repair_cost": 100.0}})
    months = events_by_period(
        rbd,
        CalendarContext(frame, {"a": shifts}),
        cost=True,
        discount=0.07,
        mc_samples=200,
        seed=2,
    )
    assert not any("histories" in note for note in months.notes)
    part = failures_by_period(
        NonRepairable(life, unplanned_cost=100.0), shifts, discount=0.07
    )
    np.testing.assert_allclose(
        months.events.node_failures["a"], part.expected_failures, rtol=1e-6
    )
    assert part.expected_cost is not None
    np.testing.assert_allclose(months.cost.mean, part.expected_cost, rtol=1e-6)
    assert months.npv is not None and part.npv is not None
    assert part.npv_precision is not None
    assert abs(months.npv - part.npv) <= part.npv_precision


# -- saving and what is refused ---------------------------------------------


def test_saving_keeps_the_plan():
    rbd = planned()
    again = rbd_from_json(rbd_to_json(rbd))
    assert again._init_args["components"]["a"]["duty"] == PLAN
    a = rbd.availability(3000.0, mc_samples=100, seed=1).availability
    b = again.availability(3000.0, mc_samples=100, seed=1).availability
    np.testing.assert_array_equal(a, b)


def test_numba_runs_it_and_other_engines_hand_it_to_python():
    # numba's own loop puts each life and task on the calendar through
    # the plan (test_simulation_engines checks it to the bit); an engine
    # from another package keeps the plain components' contract.
    rbd = planned()
    plan = _event_loop._stream_plan(rbd, 1.0, 0, False)[0]
    assert _compiled.unsupported(rbd, plan, None, numba=True) is None
    reason = _compiled.unsupported(rbd, plan, None)
    assert reason == "the duty plan that changes over time of node 'a'"
    # With a virtual age, its lives are drawn given that age: Python's.
    kijima = planned(repair={"model": "kijima1", "q": 0.5})
    plan = _event_loop._stream_plan(kijima, 1.0, 0, False)[0]
    assert _compiled.unsupported(kijima, plan, None, numba=True) is not None


@pytest.mark.parametrize(
    "more, words",
    [
        (
            {
                "preventive": {
                    "policy": "condition",
                    "interval": 50.0,
                    "level": 5.0,
                }
            },
            "measured level",
        ),
    ],
)
def test_what_a_plan_that_changes_refuses(more, words):
    with pytest.raises(NotImplementedError, match=words):
        planned(**more)


@pytest.mark.parametrize(
    "more, words",
    [
        (
            {
                "repairability": surv.Exponential.from_params([0.1]),
                "preventive": {"interval": 300.0, "basis": "operating"},
            },
            "its repairs take time",
        ),
        (
            {"preventive": {"interval": 300.0}},
            "counted in calendar time",
        ),
        (
            {
                "preventive": {
                    "interval": 300.0,
                    "basis": "operating",
                    "duration": surv.Exponential.from_params([0.5]),
                }
            },
            "its preventive task takes time",
        ),
    ],
)
def test_the_exact_methods_refuse_what_takes_time(more, words):
    rbd = planned(**more)
    with pytest.raises(NotImplementedError, match=words):
        rbd.expected_events_by_window(np.array([1000.0]))
    route = rbd.analysis_routes()["expected_events"]
    assert route.route == "refused" and words in route.reason


def test_a_state_is_at_its_age_in_operating_time():
    rbd = planned()
    with pytest.raises(ValueError, match="cannot be up at age"):
        rbd.availability(
            1000.0,
            mc_samples=10,
            seed=1,
            state={"a": NodeState(age=1e9)},
        )


def test_a_plan_is_checked():
    with pytest.raises(ValueError, match="must start at 0"):
        RepairableRBD(
            ONE,
            {
                "a": {
                    "reliability": W,
                    "duty": DutySchedule("hours", (5.0, 9.0), (1.0, 0.5)),
                }
            },
        )
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        RepairableRBD(
            ONE,
            {
                "a": {
                    "reliability": W,
                    "duty": DutySchedule("hours", (0.0, 9.0), (1.0, 1.5)),
                }
            },
        )


# -- what keeps an age, on the plan's clock --------------------------------
#
# A unit whose repairs and tasks take no time is its operating-time
# process seen through the plan, so its simulation on the calendar
# against the one-node diagram with no duty run to D(end) (its own
# simulation, from another seed) checks that every age the loop keeps
# (a virtual age, an age replacement's, a stop's opportunity, a test's
# phase, a state's) is counted in operating time. Bounds fixed before the
# runs: four standard errors of the difference.


def against_operating_time(more, state=None, runs=4000, diagram=ONE):
    spec = {"reliability": W, "repairability": "instant", "repair_cost": 1.0}
    spec.update(more)
    nodes = [n for n in {e for edge in diagram for e in edge} if n not in "st"]
    groups = {"g": {}} if "group" in spec else None
    on_plan = RepairableRBD(
        diagram,
        {n: {**spec, "duty": PLAN} for n in nodes},
        maintenance_groups=groups,
    )
    alone = RepairableRBD(
        diagram, {n: spec for n in nodes}, maintenance_groups=groups
    )
    end = 4000.0
    hours = float(PlannedLife(W, PLAN).operating(end))
    states = None if state is None else {n: state for n in nodes}
    a = on_plan.cost(
        end, mc_samples=runs, seed=7, control_variate=False, state=states
    )
    b = alone.cost(
        hours, mc_samples=runs, seed=3, control_variate=False, state=states
    )
    assert abs(a.mean - b.mean) < 4.0 * math.hypot(a.mean_se, b.mean_se)
    return on_plan, alone, hours


@pytest.mark.parametrize(
    "more",
    [
        {"repair": {"model": "kijima1", "q": 0.5}},
        {"repair": {"model": "kijima2", "q": 0.3}},
        {
            "preventive": {
                "policy": "block",
                "interval": 300.0,
                "basis": "operating",
                "restoration": {"model": "kijima1", "q": 0.4},
            }
        },
        {
            "repair": {"model": "kijima1", "q": 0.5},
            "preventive": {
                "policy": "age",
                "interval": 300.0,
                "basis": "operating",
            },
        },
    ],
    ids=["kijima1", "kijima2", "restoring task", "kijima with age"],
)
def test_a_virtual_age_is_counted_in_operating_time(more):
    against_operating_time(more)


def test_minimal_repair_through_the_plan_against_the_closed_form():
    # Repaired to as bad as old at once: failures by t are H(D(t)), the
    # Weibull's (D(t) / 400) ** 2, exactly and in the simulation.
    more = {"repair": {"model": "kijima1", "q": 1.0}}
    rbd = planned(**more)
    ends = np.array([500.0, 1500.0, 2500.0, 4000.0])
    hand = (np.array([500.0, 1125.0, 1250.0, 1750.0]) / 400.0) ** 2
    got = np.cumsum(rbd.expected_events_by_window(ends).node_failures["a"])
    np.testing.assert_allclose(got, hand, rtol=1e-9)
    run = rbd.cost(4000.0, mc_samples=4000, seed=7, control_variate=False)
    assert abs(run.mean - hand[-1]) < 4.0 * run.mean_se


def test_tests_counted_in_operating_time_fall_where_the_plan_reaches_them():
    rbd = planned(inspection={"interval": 100.0, "basis": "operating"})
    tests = rbd._inspection["a"]
    # Every 100 operating hours: at 100 h, then at 1,400 h (1,100
    # operating hours at a quarter's duty), none from 2,000 to 3,000 h
    # (no running), the next at 3,100 h (1,300).
    assert tests.due(0.0) == 100.0
    assert tests.due(1000.0) == 1400.0
    assert tests.due(2500.0) == 3100.0
    # A failure at 2,000 h (1,250 operating hours) is found at 3,100 h.
    assert tests.finds(2000.0) == 3100.0
    assert tests.finds(1400.0) == 1400.0


@pytest.mark.parametrize(
    "inspection",
    [
        {"interval": 100.0, "basis": "operating"},
        {"interval": 100.0, "offset": 50.0, "basis": "operating"},
        {
            "interval": 100.0,
            "basis": "operating",
            "coverage": 0.7,
            "full_test": 300.0,
        },
    ],
    ids=["every 100 h", "offset", "partial"],
)
def test_tests_counted_in_operating_time_against_the_operating_process(
    inspection,
):
    against_operating_time({"inspection": inspection})


@pytest.mark.parametrize(
    "more, state",
    [
        ({}, NodeState(age=150.0)),
        (
            {"repair": {"model": "kijima1", "q": 0.5}},
            NodeState(age=100.0, virtual_age=200.0),
        ),
        (
            {
                "preventive": {
                    "policy": "age",
                    "interval": 300.0,
                    "basis": "operating",
                }
            },
            NodeState(age=250.0),
        ),
        (
            {
                "preventive": {
                    "policy": "block",
                    "interval": 300.0,
                    "basis": "operating",
                }
            },
            NodeState(age=250.0, since_scheduled=120.0),
        ),
        (
            {"inspection": {"interval": 100.0, "basis": "operating"}},
            NodeState(age=0.0, since_scheduled=40.0),
        ),
    ],
    ids=["age", "virtual age", "age replacement", "block phase", "tests"],
)
def test_a_state_is_in_operating_time(more, state):
    on_plan, alone, hours = against_operating_time(more, state)
    if not more or "preventive" in more and "age" in str(more):
        # Exact too, through the plan: the one-node diagram's count from
        # the same state at D(end).
        got = on_plan.expected_events_by_window(
            np.array([4000.0]), state={"a": state}
        ).node_failures["a"][0]
        want = alone.expected_events_by_window(
            np.array([hours]), state={"a": state}
        ).node_failures["a"][0]
        assert math.isclose(got, want, rel_tol=1e-12)


@pytest.mark.parametrize("interval", [350.0, math.inf])
def test_a_stops_opportunity_is_an_age_in_operating_time(interval):
    more = {
        "group": "g",
        "preventive": {
            "policy": "age",
            "interval": interval,
            "opportunity": 150.0,
            "basis": "operating",
            "cost": 0.5,
        },
    }
    against_operating_time(more, diagram=[("s", "a"), ("a", "b"), ("b", "t")])


# -- replacement on condition ----------------------------------------------


def test_condition_judges_the_risk_through_the_operating_time():
    # Inspected every 100 h of the calendar, replaced when the chance of
    # failing before the next inspection passes 0.1: 1 - R(a + D(next) -
    # D(now)) / R(a). At full duty the next 100 h are 100 operating hours
    # (replaced at the first inspection past an age of 30); at a quarter's
    # they are 25, so a unit renewed at 1,000 h waits to an operating age
    # of 325 (1,300 h of the calendar); with no running from 2,000 to
    # 3,000 h nothing is at risk and nothing is replaced.
    cond = {"policy": "condition", "interval": 100.0, "threshold": 0.1}
    rbd = planned(preventive=cond)
    _, counted = _timeline_runs.simulate(
        rbd, 4000.0, 500, 1, None, None, False, "python", None, 0, counted=True
    )
    events = counted["a"]
    tasks = (events.kinds & _events.TALLY_PREVENTIVE) != 0
    window = np.searchsorted(
        [1000.0, 2000.0, 3000.0], events.times[tasks], side="right"
    )
    per = np.zeros((500, 4))
    np.add.at(per, (events.history[tasks], window), 1.0)
    assert per[:, 0].max() == 9.0  # at full duty, as by its age alone
    assert per[:, 1].max() == 1.0  # by its age alone: up to 10
    assert np.all(per[:, 2] == 0.0)


def test_condition_on_the_plan_is_its_operating_process():
    # Inspected every 50 operating hours, repaired and replaced at once:
    # its operating-time process seen through the plan, so exact through
    # it (the one-node diagram with no duty at D(end), to 1e-12) and the
    # simulation on the calendar within four standard errors of it.
    cond = {
        "policy": "condition",
        "interval": 50.0,
        "threshold": 0.1,
        "basis": "operating",
        "cost": 0.3,
    }
    on_plan, alone, hours = against_operating_time({"preventive": cond})
    got = on_plan.expected_cost(np.array([4000.0])).mean[0]
    want = alone.expected_cost(np.array([hours])).mean[0]
    assert math.isclose(got, want, rel_tol=1e-12)


# -- a repair by a fitted process's own rule ---------------------------------


@pytest.mark.parametrize(
    "process",
    [
        surv.ARA.from_params([400.0, 2.0], 0.5),
        surv.ARI.from_params([400.0, 2.5], 0.5),
        surv.GeneralizedOneRenewal.from_params([400.0, 2.0], 0.3),
    ],
    ids=["ARA", "ARI", "G1"],
)
def test_a_fitted_process_runs_its_next_failure_on_through_the_plan(process):
    # Repaired at once by the process's own rule: each next failure is the
    # process's quantile in operating time, run on through the plan, so
    # the unit is its operating-time process seen through it, against the
    # one-node diagram with no duty at D(end) (its own simulation, from
    # another seed), within four standard errors.
    spec = {
        "reliability": process,
        "repairability": "instant",
        "repair_cost": 1.0,
    }
    on_plan = RepairableRBD(ONE, {"a": {**spec, "duty": PLAN}})
    alone = RepairableRBD(ONE, {"a": spec})
    hours = float(PlannedLife(W, PLAN).operating(4000.0))
    a = on_plan.cost(4000.0, mc_samples=4000, seed=7, control_variate=False)
    b = alone.cost(hours, mc_samples=4000, seed=3, control_variate=False)
    assert abs(a.mean - b.mean) < 4.0 * math.hypot(a.mean_se, b.mean_se)


# -- standby groups -----------------------------------------------------------


@pytest.mark.parametrize("end, hours", [(4000.0, 1750.0), (2500.0, 1250.0)])
@pytest.mark.parametrize(
    "standby, life",
    [
        ({"units": 2, "k": 1}, surv.Weibull.from_params([1500.0, 2.0])),
        (
            {
                "units": 2,
                "k": 1,
                "dormancy_factor": 0.5,
                "switching_probability": 0.8,
            },
            surv.Weibull.from_params([1500.0, 2.0]),
        ),
        (
            {"units": 3, "k": 2, "dormancy_factor": 0.3},
            surv.Exponential.from_params([1 / 1500.0]),
        ),
    ],
    ids=["cold", "warm, switching", "two of three, warm"],
)
def test_a_standby_group_ages_on_the_plans_clock(standby, life, end, hours):
    # Each unit's life is in operating time, used up at the plan's pace
    # while it operates and at its dormancy's share of it while it waits
    # (a cold spare not at all). Never repaired within the window, the
    # group's first failure is the standby arrangement's in operating
    # time: by D(end) (1,750 h by 4,000 h; 1,250 h by 2,500 h, in the
    # stretch with no running), StandbyModel's ff, within four standard
    # errors.
    from repyability import StandbyModel

    never = surv.Exponential.from_params([1e-9])
    spec = {"reliability": life, "repairability": never, "standby": standby}
    rbd = RepairableRBD(ONE, {"a": {**spec, "duty": PLAN}})
    runs = 8000
    run = rbd.availability(end, mc_samples=runs, seed=7, control_variate=False)
    model = StandbyModel(
        [life] * standby["units"],
        k=standby["k"],
        dormancy_factor=standby.get("dormancy_factor", 0.0),
        switching_probability=standby.get("switching_probability", 1.0),
    )
    want = float(model.ff(np.array([hours]))[0])
    got = run.system_failures / runs
    assert abs(got - want) < 4.0 * math.sqrt(want * (1.0 - want) / runs)


@pytest.mark.parametrize("task", [None, 300.0])
def test_its_availability_is_asked_for_alone(task):
    """Without its events: a unit renewed in no time is always up, so the
    system is up while its other component is, in closed form."""
    unit = {"reliability": surv.Weibull.from_params([1000.0, 2.0])}
    unit["repairability"] = "instant"
    unit["duty"] = PLAN
    if task is not None:
        unit["preventive"] = {"interval": task, "basis": "operating"}
    rbd = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {
            "a": unit,
            "b": {
                "reliability": surv.Exponential.from_params([0.01]),
                "repairability": surv.Exponential.from_params([0.1]),
            },
        },
    )
    x = np.array([5.0, 50.0, 700.0])
    np.testing.assert_allclose(
        rbd.point_availability(x),
        (0.1 + 0.01 * np.exp(-0.11 * x)) / 0.11,
        rtol=1e-12,
    )
