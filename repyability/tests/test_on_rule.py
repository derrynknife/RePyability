"""A unit plan's task on a recurrence rule (UC-71 of the schedule README):
put on the calendar's dates by ``CalendarContext.diagram``, refused
without a calendar."""

import numpy as np
import pytest
import surpyval as surv

from repyability import OnRule, RepairableRBD, UnitPlan
from repyability.schedule import CalendarContext, Recurrence, UsageForecast

ONE = [("input", "a"), ("a", "output")]
QUARTERLY = Recurrence.monthly(
    weekday="Monday", nth=1, every=3, anchor="2027-01-01"
)
YEAR = CalendarContext(UsageForecast.calendar("2027-01-01", "2028-01-01"))
# 4 January, 5 April, 5 July and 4 October 2027, at 06:00.
HAND = np.array([3, 94, 185, 276]) * 24.0 + 6.0


def plan(life=None, **task):
    return UnitPlan(
        life or surv.Weibull.from_params([3000.0, 2.0]),
        surv.Exponential.from_params([0.125]),
        tasks=(OnRule(QUARTERLY, at="06:00", cost=50.0, **task),),
        prices={"repair": 100.0},
    )


def given_times(unit_plan):
    spec = unit_plan.spec()
    task = {
        k: v for k, v in spec["preventive"].items() if k not in ("rule", "at")
    }
    spec["preventive"] = {**task, "replace_at": tuple(HAND)}
    return RepairableRBD(ONE, {"a": spec})


def test_the_task_falls_on_the_rules_dates():
    rbd = YEAR.diagram(ONE, {"a": plan()})
    np.testing.assert_array_equal(rbd._preventive["a"].times, HAND)
    np.testing.assert_array_equal(YEAR.rule_times(QUARTERLY, "06:00"), HAND)


def test_every_exact_value_is_the_diagram_given_the_times():
    unit = plan(duration=surv.Exponential.from_params([0.5]))
    on_rule = YEAR.diagram(ONE, {"a": unit})
    given = given_times(unit)
    t = np.linspace(0.0, 8760.0, 9)
    np.testing.assert_array_equal(
        on_rule.point_availability(t), given.point_availability(t)
    )
    assert on_rule.expected_cost(8760.0) == given.expected_cost(8760.0)
    a, b = on_rule.expected_events(8760.0), given.expected_events(8760.0)
    assert a.node_preventive == b.node_preventive
    assert a.node_failures == b.node_failures


def test_a_memoryless_unit_by_hand():
    # MTTF 2,000 h, repaired at once at 100: January is the task (50) and
    # 744 / 2,000 failures; February no task.
    unit = UnitPlan(
        surv.Exponential.from_params([1 / 2000.0]),
        "instant",
        tasks=(OnRule(QUARTERLY, at="06:00", cost=50.0),),
        prices={"repair": 100.0},
    )
    months = unit.events_by_period(YEAR, cost=True)
    np.testing.assert_allclose(
        months.events.node_preventive["unit"],
        [1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0],
    )
    np.testing.assert_allclose(months.cost.mean[:2], [87.2, 33.6], rtol=1e-7)
    np.testing.assert_allclose(
        unit.expected_cost(8760.0, calendar=YEAR).mean,
        200.0 + 100.0 * 8760.0 / 2000.0,
        rtol=1e-7,
    )


def test_the_plan_keeps_its_rule():
    unit = plan()
    assert UnitPlan.from_spec(unit.spec()) == unit
    back = UnitPlan.from_dict(unit.to_dict())
    assert back.tasks == unit.tasks
    assert unit.to_dict()["spec"]["preventive"]["at"] == "06:00"


def test_without_a_calendar_it_is_refused():
    with pytest.raises(ValueError, match="need a calendar"):
        plan().diagram()
    with pytest.raises(ValueError, match="need a calendar"):
        RepairableRBD(ONE, {"a": plan().spec()})
    with pytest.raises(ValueError, match="need a calendar"):
        plan().expected_npv(8760.0)


def test_a_rule_with_no_date_in_the_calendar_leaves_no_task():
    january = CalendarContext(
        UsageForecast.calendar("2027-01-05", "2027-02-01")
    )
    rbd = january.diagram(ONE, {"a": plan()})
    assert "a" not in rbd._preventive


# On the first of each month at 08:00, in hours from the calendar's start. From
# 4 January's midnight, 1 February is 28 days on, March 28 more, April 31 and
# May 30.
@pytest.mark.parametrize(
    "start, end, at, hours",
    [
        # Its last day ends before the clock time (1 June, at midnight) ...
        ("2027-01-04", "2027-06-01", "08:00", [680, 1352, 2096, 2816]),
        ("2027-01-04", "2027-06-01 07:59", "08:00", [680, 1352, 2096, 2816]),
        # ... or just as it comes, which is in it, as midnight's is.
        ("2027-02-01 08:00", "2027-04-01 08:00", "08:00", [672, 1416]),
        ("2027-02-01", "2027-04-01", None, [672, 1416]),
        # Its first day starts after the clock time (gone by), or before.
        ("2027-02-01 12:00", "2027-04-01", "08:00", [668]),
        ("2027-02-01 07:00", "2027-04-01 07:00", "08:00", [1, 673]),
        # Neither its first nor its last day has it.
        ("2027-02-01 12:00", "2027-03-01 07:00", "08:00", []),
    ],
)
def test_a_clock_time_outside_the_calendar_s_first_or_last_day(
    start, end, at, hours
):
    calendar = CalendarContext(UsageForecast.calendar(start, end))
    monthly = Recurrence.monthly(day=1)
    assert calendar.rule_times(monthly, at).tolist() == hours


def test_a_clock_time_past_the_end_of_a_site_s_last_day():
    # Sydney's clocks go back on 4 April: an hour more to 1 May.
    calendar = CalendarContext(
        UsageForecast.calendar(
            "2027-01-04", "2027-06-01", time_zone="Australia/Sydney"
        )
    )
    monthly = Recurrence.monthly(day=1)
    hours = calendar.rule_times(monthly, "08:00").tolist()
    assert hours == [680, 1352, 2096, 2817]
    unit = UnitPlan(
        surv.Exponential.from_params([1 / 2000.0]),
        "instant",
        tasks=(OnRule(monthly, at="08:00", cost=50.0),),
    )
    months = unit.events_by_period(calendar)
    np.testing.assert_allclose(
        months.events.node_preventive["unit"], [0, 1, 1, 1, 1]
    )


def test_a_sub_diagram_beside_a_unit_on_a_rule_is_kept_as_it_is():
    # A diagram has a spec() too: only a UnitPlan is read as its spec.
    part = {
        "reliability": surv.Exponential.from_params([0.01]),
        "repairability": surv.Exponential.from_params([0.5]),
    }
    inner = RepairableRBD([("s", "x"), ("x", "t")], {"x": part})
    edges = [("input", "a"), ("a", "sub"), ("sub", "output")]
    rbd = YEAR.diagram(edges, {"a": plan(), "sub": inner})
    assert rbd.spec()["components"]["sub"] is inner
    np.testing.assert_array_equal(rbd._preventive["a"].times, HAND)


def test_the_task_is_on_the_calendars_clock():
    spec = plan().spec()
    spec["preventive"]["basis"] = "operating"
    with pytest.raises(ValueError, match="basis cannot be 'operating'"):
        YEAR.diagram(ONE, {"a": spec})


def test_the_rule_must_be_a_recurrence():
    with pytest.raises(TypeError, match="must be a Recurrence"):
        OnRule("quarterly")
    with pytest.raises(ValueError):
        OnRule(QUARTERLY, at="25:00")


def test_diagram_takes_a_diagram_or_its_parts():
    rbd = YEAR.diagram(ONE, {"a": plan()})
    assert YEAR.diagram(rbd) is rbd
    with pytest.raises(TypeError, match="not both"):
        YEAR.diagram(rbd, {"a": plan()})
    with pytest.raises(TypeError, match="options"):
        YEAR.diagram(rbd, repair_crews=1)
