"""The work plan of several assets, each on its own duty (UC-101 of
``repyability/schedule/README.md``), a usage forecast from partway through
a day, and what is said where one starts after the dates asked for or ends
before them."""

from datetime import date

import pytest
from surpyval import Weibull

from repyability import NonRepairable
from repyability.schedule import (
    Continuous,
    DutyPlan,
    Package,
    Recurrence,
    Replaces,
    Shifts,
    Strategy,
    Task,
    Usage,
    failures_by_period,
    work_by_period,
)

START, END = "2027-01-01", "2027-06-30"


def service(name, reading):
    return Task(
        name,
        every=Usage(500, "hours"),
        last_done_reading=reading,
        duration=6,
        cost=900,
    )


@pytest.fixture(scope="module")
def usage():
    shifts = DutyPlan(Shifts("Mon-Fri", "07:00", "17:00"))
    return {
        "Pump A service": shifts.forecast(
            START, "2027-07-01", readings={"hours": 12_000}
        ),
        "Pump B service": DutyPlan(Continuous()).forecast(
            START, "2027-07-01", readings={"hours": 8_000}
        ),
    }


@pytest.fixture(scope="module")
def tasks():
    return [
        service("Pump A service", 11_800),
        service("Pump B service", 7_900),
        Task(
            "Lubrication round",
            every=Recurrence.monthly(weekday="Monday", nth=1),
            duration=2,
        ),
    ]


def test_each_asset_on_its_own_hours(tasks, usage):
    work = work_by_period(tasks, "month", START, END, usage=usage)
    assert work.count == (2, 4, 2, 3, 3, 2)
    assert work.hours == (8, 20, 8, 14, 14, 8)
    assert work.cost == (900, 2700, 900, 1800, 1800, 900)
    assert work.by_task == {
        "Pump A service": (0, 1, 0, 1, 0, 0),
        "Pump B service": (1, 2, 1, 1, 2, 1),
        "Lubrication round": (1, 1, 1, 1, 1, 1),
    }
    assert [(name, str(day)) for m in work.tasks for name, day in m] == [
        ("Lubrication round", "2027-01-04"),
        ("Pump B service", "2027-01-17"),
        ("Lubrication round", "2027-02-01"),
        ("Pump B service", "2027-02-07"),
        ("Pump A service", "2027-02-11"),
        ("Pump B service", "2027-02-28"),
        ("Lubrication round", "2027-03-01"),
        ("Pump B service", "2027-03-21"),
        ("Lubrication round", "2027-04-05"),
        ("Pump B service", "2027-04-11"),
        ("Pump A service", "2027-04-22"),
        ("Pump B service", "2027-05-01"),
        ("Lubrication round", "2027-05-03"),
        ("Pump B service", "2027-05-22"),
        ("Lubrication round", "2027-06-07"),
        ("Pump B service", "2027-06-12"),
    ]
    assert work.notes == ()


def test_it_is_each_task_on_its_own_forecast(tasks, usage):
    work = work_by_period(
        tasks, "quarter", START, END, usage=usage, discount=0.07
    )
    alone = [
        work_by_period(
            [t], "quarter", START, END, usage=usage.get(t.name), discount=0.07
        )
        for t in tasks
    ]
    for name in ("count", "hours", "cost"):
        summed = [sum(x) for x in zip(*(getattr(w, name) for w in alone))]
        assert list(getattr(work, name)) == summed
    assert work.npv == pytest.approx(
        [sum(x) for x in zip(*(w.npv for w in alone))], rel=1e-14
    )
    # One forecast for all is that forecast for each.
    shared = usage["Pump A service"]
    one = work_by_period(tasks, "month", START, END, usage=shared)
    each = {t.name: shared for t in tasks}
    assert one == work_by_period(tasks, "month", START, END, usage=each)


def test_a_forecast_for_every_task_by_use_and_for_no_other(tasks, usage):
    with pytest.raises(
        ValueError,
        match=(
            "Task 'Pump B service' falls due by use, and usage has no "
            "forecast for it: add one by its name"
        ),
    ):
        given = {"Pump A service": usage["Pump A service"]}
        work_by_period(tasks, "month", START, END, usage=given)
    with pytest.raises(
        ValueError,
        match="usage has a forecast for 'Pump C', which is none of the tasks",
    ):
        given = {**usage, "Pump C": usage["Pump A service"]}
        work_by_period(tasks, "month", START, END, usage=given)
    with pytest.raises(ValueError, match="'Pump B service' .* give usage="):
        work_by_period(
            tasks, "month", START, END, usage={**usage, "Pump B service": 3}
        )


# ------------------------------------------ a forecast that ends early


SAID = (
    "The usage forecast ends at 2027-07-01 00:00, before 2027-09-30 is over: "
    "what falls due by use after that is not counted. Forecast to 2027-10-01 "
    "to count it."
)


def test_a_forecast_that_ends_before_the_dates_do_is_said(tasks, usage):
    pump, other, lubrication = tasks
    for end, notes in (("2027-06-30", ()), ("2027-09-30", (SAID,))):
        due = pump.due(START, end, usage=usage[pump.name])
        assert [str(d) for d in due.dates] == ["2027-02-11", "2027-04-22"]
        assert due.notes == notes
    work = work_by_period(tasks, "month", START, "2027-09-30", usage=usage)
    assert work.count == (2, 4, 2, 3, 3, 2, 1, 1, 1)
    assert work.notes == (f"Pump A service, Pump B service: {SAID}",)
    # A task by the calendar alone needs no forecast, and none is said.
    assert (
        lubrication.due(START, "2027-09-30", usage=usage[pump.name]).notes
        == ()
    )
    package = Package(
        "Service", every=Usage(500, "hours"), last_done_reading=11_800
    )
    for end, said in (("2027-06-30", False), ("2027-09-30", True)):
        plan = Strategy([package]).visits(START, end, usage[pump.name])
        assert (SAID in plan.notes) is said


# ------------------------------------ a forecast that starts mid-day, or late

DAYTIME = DutyPlan(Shifts("Mon-Fri", "07:00", "17:00"))


def test_a_forecast_from_partway_through_a_day():
    # 1,000 h at 08:00 on Monday 4 January, and a service overdue since
    # 950: done that day, the next is at 1,250 h. Nine hours are left of
    # that Monday, so 1,249 h is five weeks' end, Friday 5 February, and
    # 1,250 h the Monday after, at 08:00; then every fifth Monday.
    usage = DAYTIME.forecast(
        "2027-01-04 08:00", "2027-07-01", readings={"hours": 1_000.0}
    )
    dates = ["02-08", "03-15", "04-19", "05-24", "06-28"]
    service = Task("Service", every=Usage(250), last_done_reading=700.0)
    due = service.due("2027-01-04", "2027-06-30", usage=usage)
    assert due.overdue and due.done[0] == date(2027, 1, 4)
    assert [f"{d:%m-%d}" for d in due.dates[1:]] == dates
    assert due.readings[1:] == (1_250.0, 1_500.0, 1_750.0, 2_000.0, 2_250.0)
    assert len(due.notes) == 1 and "Overdue" in due.notes[0]
    # The same where the calendar sets the first day's.
    service = Task(
        "Service",
        every=Usage(250),
        also=Recurrence.every(3, "months", "2026-10-04"),
        last_done_reading=900.0,
    )
    due = service.due("2027-01-04", "2027-06-30", usage=usage)
    assert not due.overdue and due.limits[:2] == ("also", "every")
    assert [f"{d:%m-%d}" for d in due.dates] == ["01-04", *dates]
    # And in a strategy.
    package = Package("Service", every=Usage(250), last_done_reading=700.0)
    plan = Strategy([package]).visits("2027-01-04", "2027-06-30", usage)
    assert [f"{v.due:%m-%d}" for v in plan.visits["Service"][1:]] == dates


def test_a_part_replaced_when_a_service_overdue_at_08_00_is_done():
    # The part's clock runs the same hours from the forecast's start,
    # whatever the time of day: read at 08:00 an hour into the shift, or at
    # 07:00 with an hour less to come.
    part = NonRepairable(
        Weibull.from_params([400.0, 3.0]), planned_cost=100, unplanned_cost=900
    )
    service = Task("Service", every=Usage(250), last_done_reading=700.0)
    totals = []
    for start, end in (
        ("2027-01-04 08:00", "2027-07-01"),
        ("2027-01-04 07:00", "2027-06-30 16:00"),
    ):
        usage = DAYTIME.forecast(start, end, readings={"hours": 1_000.0})
        result = failures_by_period(
            Replaces(part), usage, "month", task=service, age=300.0
        )
        assert result.expected_planned.sum() == pytest.approx(6.0)
        totals.append(result.expected_failures.sum())
    assert totals[0] == pytest.approx(totals[1], rel=1e-9)


def test_a_forecast_that_starts_after_the_dates_do_is_said():
    usage = DAYTIME.forecast(
        "2027-02-01", "2027-07-01", readings={"hours": 1_000.0}
    )
    said = (
        "The usage forecast starts at 2027-02-01 00:00, after 2027-01-04: "
        "what the meters read before that is not known, and what is done "
        "before it counts on from the readings there. Forecast from "
        "2027-01-04 to know them."
    )
    service = Task("Service", every=Usage(250), last_done_reading=700.0)
    due = service.due("2027-01-04", "2027-06-30", usage=usage)
    assert [str(d) for d in due.done] == [
        "2027-01-04",
        "2027-03-05",
        "2027-04-09",
        "2027-05-14",
        "2027-06-18",
    ]
    assert due.notes[1:] == (said,)
    work = work_by_period(
        [service], "month", "2027-01-04", "2027-06-30", usage=usage
    )
    assert f"Service: {said}" in work.notes
    package = Package("Service", every=Usage(250), last_done_reading=700.0)
    plan = Strategy([package]).visits("2027-01-04", "2027-06-30", usage)
    assert said in plan.notes


def test_a_forecast_to_the_last_date_ends_as_that_day_starts():
    # 31 December is asked for, both ends included; a forecast to it ends
    # at its midnight, so a service due that day is out of it.
    plan = DutyPlan(Continuous())
    task = Task("s", every=Usage(8748, "hours"), last_done_reading=0)
    short = plan.forecast("2027-01-01", "2027-12-31", readings={"hours": 0})
    long = plan.forecast("2027-01-01", "2028-01-01", readings={"hours": 0})
    a = task.due("2027-01-01", "2027-12-31", usage=short)
    b = task.due("2027-01-01", "2027-12-31", usage=long)
    assert a.count == 0 and "Forecast to 2028-01-01" in a.notes[0]
    assert [str(m) for m in b.moments] == ["2027-12-31 12:00:00"]
    assert b.notes == ()
