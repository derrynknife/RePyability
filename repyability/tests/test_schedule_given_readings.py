"""Jobs at given readings of a meter, each once, or on a date where that
comes first (UC-110 of ``repyability/schedule/README.md``): the hand-worked
dates and costs, a job done late, early or before the forecast, the saved
form and the refusals. ``test_schedule_walked.py`` walks random ones."""

import json
from datetime import date, datetime

import pytest
from surpyval import Weibull

from repyability import NonRepairable
from repyability.maintenance import Opportunity
from repyability.schedule import (
    DutyPlan,
    Package,
    PackageTask,
    Recurrence,
    Replaces,
    Shifts,
    Strategy,
    Task,
    Usage,
    failures_by_period,
    work_by_period,
)

START, END = "2027-01-04", "2027-12-31"
RUN_IN = Task("Run-in service", every=Usage.at(50, by="2027-02-04"), cost=900)
WARRANTY = Task(
    "Warranty inspection",
    every=Usage.at([500, 2000], by=["2027-04-04", "2028-01-04"]),
    cost=600,
)
SERVICE = Task("Service", every=Usage(250, first=300), cost=450)


@pytest.fixture(scope="module")
def main():
    """The compressor of UC-110: 50 h a week from new."""
    return DutyPlan(Shifts("Mon-Fri", "07:00", "17:00")).forecast(
        START, "2028-01-01", readings={"hours": 0}
    )


@pytest.fixture(scope="module")
def standby():
    """Its standby, run for 5 h on Mondays."""
    return DutyPlan(Shifts("Mon", "07:00", "12:00")).forecast(
        START, "2028-02-01", readings={"hours": 0}
    )


def said(days):
    return [f"{d:%a} {d.day} {d:%b %Y}" for d in days]


# ---------------------------------------------------------------- hand-worked


def test_the_compressor_gets_to_its_readings_first(main):
    run_in = RUN_IN.due(START, END, usage=main)
    assert run_in.moments == (datetime(2027, 1, 8, 17),)
    assert (run_in.readings, run_in.cost, run_in.notes) == ((50.0,), 900, ())
    assert not run_in.resets
    due = WARRANTY.due(START, END, usage=main)
    assert said(due.dates) == ["Fri 12 Mar 2027", "Fri 8 Oct 2027"]
    assert due.readings == (500.0, 2000.0)
    work = work_by_period(
        [RUN_IN, WARRANTY, SERVICE], "year", START, END, usage=main
    )
    assert work.count == (1 + 2 + 10,)
    assert work.cost == (900 + 2 * 600 + 10 * 450,)


def test_the_standby_gets_to_its_dates_first(standby):
    # 25 h by 4 February, 65 h by 4 April and 265 h by the next January.
    due = RUN_IN.due(START, "2028-01-31", usage=standby)
    assert said(due.dates) == ["Thu 4 Feb 2027"]
    assert due.moments == (datetime(2027, 2, 4),)
    assert due.readings == (None,)
    due = WARRANTY.due(START, "2028-01-31", usage=standby)
    assert said(due.dates) == ["Sun 4 Apr 2027", "Tue 4 Jan 2028"]


def test_once_done_only_what_is_left(main, standby):
    # The first inspection done two days late, by its date.
    left = Task("Inspection", every=WARRANTY.every, last_done="2027-04-06")
    due = left.due("2027-04-07", "2028-01-31", usage=standby)
    assert said(due.dates) == ["Tue 4 Jan 2028"]
    # On the date itself, and early, at 70 h: the first is then still due.
    for last, dates in (
        ("2027-04-04", ["Tue 4 Jan 2028"]),
        ("2027-04-03", ["Sun 4 Apr 2027", "Tue 4 Jan 2028"]),
    ):
        left = Task("Inspection", every=WARRANTY.every, last_done=last)
        due = left.due("2027-04-04", "2028-01-31", usage=standby)
        assert said(due.dates) == dates
    # Done at 500 h: only the one at 2,000 h; done at 2,005 h: neither.
    for reading, dates in ((500, ["Fri 8 Oct 2027"]), (2_005, [])):
        left = Task(
            "Inspection", every=WARRANTY.every, last_done_reading=reading
        )
        assert said(left.due(START, END, usage=main).dates) == dates


def test_a_job_that_a_late_one_has_passed_is_met():
    # At visits every 13 weeks, the job due at 500 h is done at 750 h, past
    # the one at 700 h: one visit does both.
    usage = DutyPlan(Shifts("Mon-Fri", "07:00", "17:00")).forecast(
        START, "2028-01-01", readings={"hours": 0}
    )
    visits = Recurrence.every(15, "weeks", START)
    job = Task("Check", every=Usage.at([500, 700, 900]), visits=visits)
    due = job.due(START, END, usage=usage)
    assert said(due.done) == ["Mon 19 Apr 2027", "Mon 2 Aug 2027"]
    assert due.readings == (500.0, 900.0)


def test_beside_another_limit_each_job_keeps_to_its_own(main):
    # Every 250 h, and at 600 h: the job at 500 h does not do the one at
    # 600 h, which the interval counts on from.
    both = Task(
        "Service", every=Usage(250), also=Usage.at(600), last_done_reading=0
    )
    due = both.due(START, "2027-07-01", usage=main)
    assert due.readings == (250.0, 500.0, 600.0, 850.0, 1_100.0)
    assert due.limits == ("every", "every", "also", "every", "every")


def test_overdue_from_new():
    # Read at 60 h on 1 March: past the first reading, and its date.
    usage = DutyPlan(Shifts("Mon-Fri", "07:00", "17:00")).forecast(
        "2027-03-01", "2028-01-01", readings={"hours": 60}
    )
    due = RUN_IN.due("2027-03-01", END, usage=usage)
    assert due.overdue and due.dates == (date(2027, 2, 4),)
    assert due.done == (date(2027, 3, 1),)
    assert due.notes == (
        "Overdue at 2027-03-01: due on 2027-02-04, and never done; assumed "
        "done on 2027-03-01.",
    )


def test_a_date_after_the_forecast_ends_still_counts(standby):
    due = Task("Overhaul", every=Usage.at(5_000, by="2029-06-29"))
    due = due.due(START, "2029-12-31", usage=standby)
    assert said(due.dates) == ["Fri 29 Jun 2029"]
    assert "The usage forecast ends at 2028-02-01 00:00" in due.notes[0]


def test_whole_runs_lost():
    # Each reading's moment is ``when``'s own, its median, and each job is
    # done once.
    plan = DutyPlan(
        Shifts("Mon-Fri", "07:00", "17:00"), utilisation=0.8, lost="runs"
    )
    usage = plan.forecast(START, "2028-01-01", readings={"hours": 0})
    readings = [50, 95, 500, 1_000]
    due = Task("Check", every=Usage.at(readings)).due(START, END, usage=usage)
    assert due.readings == (50.0, 95.0, 500.0, 1_000.0)
    assert list(due.moments) == [usage.when(hours=x).moment for x in readings]
    # Monday's run is made or lost: 10 h more likely than not, 8 h expected.
    # The crew on Tuesday finds both of Monday's jobs due, and does both.
    # (The 50th run made is as likely as not by the 62nd day, a Tuesday.)
    crew = Recurrence.weekly("Tue")
    due = Task("Check", every=Usage.at([5, 9.5, 500]), visits=crew)
    due = due.due(START, END, usage=usage)
    assert said(due.done) == ["Tue 5 Jan 2027", "Tue 30 Mar 2027"]


# ------------------------------------------------------ in the other answers


def test_when_the_meter_gets_to_them(main):
    due = main.due(Usage.at([500, 2000]))
    assert due.every is None and due.count == 2
    assert due.moments == (
        main.when(hours=500).moment,
        main.when(hours=2000).moment,
    )
    assert main.due(Usage.at([500, 2000]), 500).readings == (2_000.0,)
    assert main.due(Usage.at([500, 2000]), 2_000).readings == ()


def test_a_package_with_a_run_in_visit_of_its_own(main):
    plan = Strategy(
        [
            Package(
                "Run-in",
                every=Usage.at(50, by="2027-02-04"),
                tasks=[PackageTask("Flush the oil", cost=900)],
            ),
            Package(
                "Service",
                every=Usage(250, first=300),
                tasks=[PackageTask("Change the oil", cost=450)],
            ),
        ]
    )
    plan = Strategy.from_dict(json.loads(json.dumps(plan.to_dict())))
    visits = plan.visits(START, END, main).visits
    assert said([v.date for v in visits["Run-in"]]) == ["Fri 8 Jan 2027"]
    assert len(visits["Service"]) == 10


def test_a_part_replaced_at_given_readings(main):
    # Belts at 600 h and 1,500 h: each month's failures are those of the
    # same dates given, but for the time of day (the readings come at
    # 17:00, a given date at midnight before its shift).
    part = NonRepairable(
        Weibull.from_params([900, 3]), planned_cost=80, unplanned_cost=700
    )
    at = Task("Belts", every=Usage.at([600, 1_500]))
    days = at.due(START, END, usage=main).dates
    nights = [date.fromordinal(d.toordinal() + 1) for d in days]
    given = Task("Belts", every=Recurrence.on(nights))
    one, other = (
        failures_by_period(Replaces(part), main, "month", task=task)
        for task in (at, given)
    )
    assert one.expected_planned.sum() == pytest.approx(2)
    assert one.expected_failures == pytest.approx(
        other.expected_failures, rel=1e-9
    )


# --------------------------------------------------- saving, and refusals


@pytest.mark.parametrize(
    "limit, words",
    [
        (Usage.at(50), "at 50 hours"),
        (Usage.at([500, 2000], "starts"), "at 500 and 2,000 starts"),
        (Usage.at([1, 2, 3]), "at 1, 2 and 3 hours"),
        (Usage.at(50, by="2027-02-04"), "at 50 hours or on 4 Feb 2027"),
        (
            WARRANTY.every,
            "at 500 hours or on 4 Apr 2027, and at 2,000 hours or on 4 Jan "
            "2028",
        ),
    ],
)
def test_words_and_saved_form(limit, words):
    assert limit.describe() == words
    task = Task("t", every=limit, last_done_reading=0)
    saved = json.loads(json.dumps(task.to_dict()))
    # A form an earlier release refuses, saying to upgrade.
    assert saved["version"] == 2
    again = Task.from_dict(saved)
    assert again.every == limit and again.to_dict() == saved


@pytest.mark.parametrize(
    "make, words",
    [
        (lambda: Usage.at([]), "readings must be a meter reading, or a list"),
        (lambda: Usage.at("50"), "readings must be a meter reading, or a"),
        (lambda: Usage.at(None), "readings must be a meter reading, or a"),
        (lambda: Usage.at([0, 5]), "Each of the readings must be a number m"),
        (lambda: Usage.at([5, 5]), "readings must be in order, each after"),
        (
            lambda: Usage.at([1, 2], by=["2027-02-01", "2027-01-01"]),
            "by must be in order, each after the one before; got 2027-02-01",
        ),
        (
            lambda: Usage.at([1, 2], by="2027-01-01"),
            "by gives 1 dates for 2 readings: give each reading's",
        ),
        (lambda: Usage.at(5, by="soon"), "by must be a date"),
        (lambda: Usage.at(5, ""), "meter must name a meter"),
        (
            lambda: Opportunity("Shut", every=Usage.at([500, 900])),
            r"given readings \(at 500 and 900 hours\) are no interval: give "
            r"the dates they are reached on, dates=\[...\]",
        ),
    ],
)
def test_refusals_say_what_to_do(make, words):
    with pytest.raises(ValueError, match=words):
        make()


def test_refusals_of_the_forecast(main, standby):
    with pytest.raises(ValueError, match=r"dates of its own \(by=\) is a ta"):
        main.due(Usage.at(50, by="2027-02-04"))
    # At 70 h, was the first inspection done, by its date?
    left = Task("Inspection", every=WARRANTY.every, last_done_reading=70)
    with pytest.raises(
        ValueError,
        match=r"last done at 70 hours, .* due on 2027-04-04 \(by=\) at the "
        "latest: give last_done=, the date, too",
    ):
        left.due("2027-04-07", "2028-01-31", usage=standby)
    # Before that date there is no question.
    due = left.due("2027-04-04", "2028-01-31", usage=standby)
    assert said(due.dates) == ["Sun 4 Apr 2027", "Tue 4 Jan 2028"]
    # Two meters, and the reading of one alone.
    two = Task(
        "t",
        every=Usage(250),
        also=Usage.at(30, "starts"),
        last_done_reading={"hours": 0},
    )
    with pytest.raises(ValueError, match="the reading of 'starts' when it"):
        two.due(START, END, usage=main)
    with pytest.raises(ValueError, match="follows a usage forecast"):
        RUN_IN.long_run_value(START, 0.07)
