"""Rules that end, ``until=`` (repyability.schedule, UC-108 of
``repyability/schedule/README.md``): the hand-worked dates of a job done
often at first and seldom after, and random rules cut at their last date."""

import json
from datetime import date, timedelta

import numpy as np
import pytest
import surpyval as surv

from repyability import NonRepairable, Opportunity
from repyability.schedule import (
    Continuous,
    DutyPlan,
    Package,
    PackageTask,
    Recurrence,
    Replaces,
    Season,
    Shifts,
    Strategy,
    Task,
    Usage,
    failures_by_period,
    task_value,
    work_by_period,
)
from repyability.schedule._recurrence import _read_rrule

from .test_schedule_recurrence import iso, on_pattern, random_rule
from .test_schedule_working_days import moved_off, random_exclusions

DAY = timedelta(days=1)
MONDAYS = Recurrence.weekly("Monday", anchor="2027-01-04", until="2027-03-31")


# ---------------------------------------------------------------- hand-worked


def test_every_monday_for_three_months_then_monthly():
    check = Task(
        "Check the gearbox",
        every=MONDAYS,
        also=Recurrence.monthly(weekday="Mon", nth=1, anchor="2027-04-01"),
        duration=0.5,
    )
    due = check.due("2027-01-01", "2027-12-31")
    assert iso(due.dates) == (
        ["2027-01-04", "2027-01-11", "2027-01-18", "2027-01-25"]
        + ["2027-02-01", "2027-02-08", "2027-02-15", "2027-02-22"]
        + ["2027-03-01", "2027-03-08", "2027-03-15", "2027-03-22"]
        + ["2027-03-29", "2027-04-05", "2027-05-03", "2027-06-07"]
        + ["2027-07-05", "2027-08-02", "2027-09-06", "2027-10-04"]
        + ["2027-11-01", "2027-12-06"]
    )
    assert due.limits == ("every",) * 13 + ("also",) * 9
    assert due.hours == 11.0 and due.notes == ()
    assert check.due("2028-01-01", "2028-12-31").count == 12
    work = work_by_period(
        [check], "quarter", start="2027-01-01", end="2028-03-31"
    )
    assert work.count == (13, 3, 3, 3, 3)


def test_every_two_weeks_for_three_months_then_every_three():
    # The shorter interval comes first while it lasts; the longer one then
    # counts from the last sample taken.
    oil = Task(
        "Sample the oil",
        every=Recurrence.every(2, "weeks", "2027-01-04", until="2027-03-31"),
        also=Recurrence.every(3, "months", "2027-01-04"),
        last_done="2027-01-04",
    )
    due = oil.due("2027-01-05", "2027-12-31")
    assert iso(due.dates) == (
        ["2027-01-18", "2027-02-01", "2027-02-15", "2027-03-01"]
        + ["2027-03-15", "2027-03-29", "2027-06-29", "2027-09-29"]
        + ["2027-12-29"]
    )
    assert due.limits == ("every",) * 6 + ("also",) * 3
    # A sample taken late moves the next, and not the end.
    late = Task("oil", every=oil.every, last_done="2027-03-20")
    assert late.due("2027-03-21", "2027-12-31").dates == ()
    late = Task("oil", every=oil.every, last_done="2027-03-17")
    assert iso(late.due("2027-03-18", "2027-12-31").dates) == ["2027-03-31"]


def test_its_last_date_is_included_and_none_comes_after():
    rule = Recurrence.monthly(day=31, until="2027-05-31")
    assert iso(rule.dates("2027-03-01", "2027-12-31")) == [
        "2027-03-31",
        "2027-04-30",
        "2027-05-31",
    ]
    assert rule.on_or_after("2027-05-31") == date(2027, 5, 31)
    assert rule.after("2027-05-31") is None
    assert rule.on_or_after("2027-06-01") is None
    assert not rule.includes("2027-06-30")
    assert MONDAYS.number("2027-12-31") == 13
    # A date kept off a holiday may come after the end; one day more of the
    # rule would not be moved, but gone.
    moved = Recurrence.monthly(
        day=31, until="2027-01-31", excluding=["Sat-Sun"], moved="after"
    )
    assert iso(moved.dates("2027-01-02", "2027-12-31")) == ["2027-02-01"]
    assert (
        moved.notes("2027-01-02", "2027-12-31")
        .text[0]
        .endswith("moved to 1 Feb 2027.")
    )


def test_done_late_after_the_last_date_it_was_due():
    # Due on 25 June, while it lasted: overdue, and the last one.
    oil = Task(
        "oil",
        every=Recurrence.every(1, "month", "2027-01-15", until="2027-06-30"),
        last_done="2027-05-25",
    )
    due = oil.due("2027-07-10", "2027-12-31")
    assert due.overdue and iso(due.done) == ["2027-07-10"]
    assert iso(due.dates) == ["2027-06-25"]


def test_visits_that_end():
    reading = Task(
        "reading",
        every=Recurrence.monthly(day=15),
        visits=Recurrence.weekly("Tue", until="2027-03-31"),
    )
    due = reading.due("2027-01-01", "2027-12-31")
    assert iso(due.done) == ["2027-01-19", "2027-02-16", "2027-03-16"]
    assert due.unvisited == date(2027, 4, 15)
    note = (
        "Due on 2027-04-15, and the visits end on 2027-03-31: not counted, "
        "nor anything due after it."
    )
    assert due.notes == (note,)
    work = work_by_period([reading], "month", "2027-01-01", "2027-06-30")
    assert work.count == (1, 1, 1, 0, 0, 0)
    assert work.notes == (f"reading: {note}",)
    # Visits on given dates end too, and one period within them says
    # nothing.
    given = ["2027-01-19", "2027-02-16", "2027-03-16"]
    booked = Task("reading", every=reading.every, visits=Recurrence.on(given))
    due = booked.due("2027-01-01", "2027-12-31")
    assert iso(due.done) == given
    assert "the visits end on 2027-03-16" in due.notes[0]
    within = booked.due("2027-01-01", "2027-03-31")
    assert within.notes == () and within.unvisited is None


def test_a_package_whose_visits_end():
    first = Package("Run-in", every=MONDAYS, tasks=[PackageTask("Look")])
    then = Package(
        "Monthly",
        every=Recurrence.monthly(weekday="Mon", nth=1, anchor="2027-04-01"),
        tasks=[PackageTask("Look")],
    )
    both = Strategy([first, then])
    visits = both.visits("2027-01-01", "2027-12-31")
    held = {name: len(each) for name, each in visits.visits.items()}
    assert held == {"Run-in": 13, "Monthly": 9}
    back = Strategy.from_dict(json.loads(json.dumps(both.to_dict())))
    assert back.visits("2027-01-01", "2027-12-31") == visits


# ---------------------------------------------------------- the definition


def test_random_rules_cut_at_their_last_date():
    # The rule's own dates to the last one it may fall on, each then left
    # out or moved off the excluded days, wherever that takes it.
    rng = np.random.default_rng(108)
    origin = date(2026, 1, 1)
    checked = cut = 0
    for _ in range(1_000):
        plain = random_rule(rng, origin)
        given, excluded = random_exclusions(rng, origin)
        how = str(rng.choice(["skip", "before", "after", "nearest"]))
        until = origin + int(rng.integers(0, 2200)) * DAY
        data = {**plain.to_dict(), "until": until.isoformat()}
        if given:
            data.update(excluding=given, moved=how)
        try:
            rule = Recurrence.from_dict(data)
        except ValueError as error:
            if "falls only on" in str(error):
                assert how == "skip"
            else:
                assert "it would give no dates" in str(error)
                span = (until - plain.anchor).days + 1
                assert not any(
                    on_pattern(plain, plain.anchor + k * DAY)
                    for k in range(max(span, 0))
                )
            continue
        start = origin + int(rng.integers(100, 1800)) * DAY
        end = start + int(rng.integers(0, 900)) * DAY
        raw, day = [], start - 90 * DAY
        while day <= min(end + 90 * DAY, until):
            if on_pattern(plain, day):
                raw.append(day)
            day += DAY
        if given and how != "skip":
            kept = {moved_off(d, excluded, how) for d in raw}
        else:
            kept = {d for d in raw if not excluded(d)}
        want = tuple(sorted(d for d in kept if start <= d <= end))
        assert rule.dates(start, end) == want, rule
        assert rule.on_or_after(start) == (want or (None,))[0] or not want
        checked += len(want)
        cut += until < end and bool(want)
        if not rule.days_off and rule.moved == "skip":
            text = rule.to_rrule(start=start)
            assert _read_rrule(text, start, end) == want, text
    assert checked > 5000 and cut > 60


def test_months_with_no_such_day_are_not_missed_past_the_end():
    rule = Recurrence.monthly(day=31, short_months="skip", until="2027-05-01")
    notes = rule.notes("2027-01-01", "2027-12-31")
    assert notes.missing_months == ("2027-02", "2027-04")


# ------------------------------------------------- words, saving, refusals


def test_the_end_in_words():
    assert MONDAYS.describe() == (
        "every Monday, from 4 Jan 2027, until 31 Mar 2027"
    )
    rule = Recurrence.yearly(
        month=7,
        day=1,
        until="2030-07-01",
        excluding=["Sat-Sun"],
        moved="after",
    )
    assert rule.describe() == (
        "1 July, every year, until 1 Jul 2030, except Saturdays and Sundays "
        "(moved to the day after)"
    )
    assert "in April to June only" in (
        Recurrence.every(
            1,
            "week",
            "2027-01-04",
            until="2027-05-31",
            season=Season(months=[4, 5, 6]),
        ).describe()
    )


def test_the_end_as_icalendar_text():
    rule = Recurrence.weekly(
        "Mon",
        anchor="2027-01-04",
        until="2027-01-31",
        excluding=["2027-01-11", "2027-02-08"],
    )
    assert rule.to_rrule() == (
        "DTSTART:20270104T000000\n"
        "RRULE:FREQ=WEEKLY;UNTIL=20270131T000000;BYDAY=MO\n"
        "EXDATE:20270111T000000"
    )


def test_an_end_is_saved_so_that_an_earlier_release_refuses_it():
    data = json.loads(json.dumps(MONDAYS.to_dict()))
    assert data["version"] == 2 and data["until"] == "2027-03-31"
    assert Recurrence.from_dict(data) == MONDAYS
    plain = Recurrence.weekly("Monday", anchor="2027-01-04")
    assert plain.to_dict()["version"] == 1 and "until" not in plain.to_dict()
    assert plain != MONDAYS
    task = Task("check", every=MONDAYS)
    assert Task.from_dict(json.loads(json.dumps(task.to_dict()))) == task


def test_a_first_reading_is_saved_so_that_an_earlier_release_refuses_it():
    # It would read "every 250 hours" and pass over the first at 50.
    oil = Task("oil", every=Usage(250, "hours", first=50))
    kit = Package("kit", every=oil.every, tasks=[PackageTask("oil")])
    for made in (oil, kit):
        data = json.loads(json.dumps(made.to_dict()))
        assert data["version"] == 2
        assert type(made).from_dict(data) == made
    also = Task("oil", every=Recurrence.every(1, "year", "2027-01-01"))
    assert also.to_dict()["version"] == 1
    also = Task("oil", every=also.every, also=oil.every)
    assert also.to_dict()["version"] == 2


@pytest.mark.parametrize(
    "make, error, match",
    [
        (
            lambda: Recurrence.weekly(
                "Mon", anchor="2027-04-01", until="2027-04-02"
            ),
            ValueError,
            r"ends on 2 Apr 2027 \(until=\), before it first falls from 1 "
            r"Apr 2027 \(anchor=\)",
        ),
        (
            lambda: Recurrence.every(
                1, "week", "2027-04-01", until="2027-03-31"
            ),
            ValueError,
            "it would give no dates",
        ),
        (
            lambda: Recurrence.monthly(day=1, until="March"),
            ValueError,
            "until must be a date",
        ),
        (
            lambda: Recurrence.on(["2027-01-01"], until="2027-03-31"),
            TypeError,
            "until",
        ),
    ],
)
def test_an_end_is_checked(make, error, match):
    with pytest.raises(error, match=match):
        make()


# ------------------------------------------------------- what goes on after


def test_a_task_that_ends_has_no_value_for_ever():
    check = Task("check", every=MONDAYS, cost=100.0)
    with pytest.raises(
        ValueError,
        match="is on dates, which end on 2027-03-31: "
        r"due\(2027-01-01, 2027-03-31, discount=...\) gives its whole",
    ):
        check.long_run_value("2027-01-01", discount=0.08)
    with pytest.raises(ValueError, match="nothing is left of it from then"):
        check.long_run_value("2027-04-01", discount=0.08)
    visited = Task(
        "check", every=Recurrence.monthly(day=1), visits=MONDAYS, cost=100.0
    )
    with pytest.raises(ValueError, match="is done at visits on dates, which"):
        visited.long_run_value("2027-01-01", discount=0.08)
    # Beside a rule that goes on it has: its own dates' value, and the
    # other's after them.
    monthly = Recurrence.monthly(weekday="Mon", nth=1, anchor="2027-04-01")
    both = Task("check", every=MONDAYS, also=monthly, cost=100.0)
    whole = both.long_run_value("2027-01-01", discount=0.08).npv
    then = Task("check", every=monthly, cost=100.0)
    apart = then.long_run_value("2027-01-01", discount=0.08).npv
    first = check.due("2027-01-01", "2027-03-31", discount=0.08).npv
    assert whole == pytest.approx(first + apart, rel=1e-8)


def test_a_part_changed_on_a_rule_that_ends():
    # Changed each quarter in its first year, and then left to run.
    part = NonRepairable(
        surv.Weibull.from_params([12_000.0, 2.5]),
        planned_cost=200.0,
        unplanned_cost=3_000.0,
    )
    quarterly = Recurrence.monthly(day=1, every=3, anchor="2027-01-01")
    ends = Recurrence.monthly(
        day=1, every=3, anchor="2027-01-01", until="2027-12-31"
    )
    dates = Recurrence.on(quarterly.dates("2027-01-01", "2027-12-31"))
    usage = DutyPlan(Continuous()).forecast("2027-01-01", "2029-01-01")
    worked = [
        task_value(Task("change", every=rule), Replaces(part), usage).total
        for rule in (ends, dates, quarterly)
    ]
    assert worked[0] == worked[1]
    assert worked[0]["with_task"] != worked[2]["with_task"]


def test_a_duty_that_ends():
    # Extra Saturdays until the end of March.
    extra = Recurrence.weekly("Sat", until="2027-03-31")
    plan = DutyPlan(
        Shifts([("Mon-Fri", "06:00", "14:00"), (extra, "06:00", "14:00")])
    )
    hours = plan.forecast("2027-01-01", "2028-01-01")
    # 2027 has 261 weekdays, and 13 Saturdays to 27 March (from 2 January).
    assert hours.at("2028-01-01")["hours"] == 8.0 * (261 + 13)
    # Past a forecast's end the same year is taken to come again, which it
    # does once the rule is over, and does not while it is yet to end.
    later = plan.forecast("2027-04-01", "2028-04-01", {"hours": 0.0})
    whole = plan.forecast("2027-01-01", "2027-03-01", {"hours": 0.0})
    part = NonRepairable(
        surv.Weibull.from_params([9_000.0, 2.0]), unplanned_cost=1_000.0
    )
    beyond = failures_by_period(
        part, later, "year", discount=0.08, for_ever=True
    )
    assert beyond.total["npv_beyond"] > 0.0
    with pytest.raises(ValueError, match="change after it"):
        failures_by_period(part, whole, "year", discount=0.08, for_ever=True)


def test_a_shutdown_on_a_rule_that_ends_is_given_by_its_dates():
    with pytest.raises(
        ValueError,
        match=r"Opportunity 'Monday': its rule ends on 2027-03-31.*"
        r"dates=rule.dates\(start, '2027-03-31'\)",
    ):
        Opportunity("Monday", rule=MONDAYS)
    given = Opportunity(
        "Monday", dates=MONDAYS.dates("2027-01-01", "2027-03-31")
    )
    assert len(given.dates) == 13
