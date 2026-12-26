"""How a rule starts and ends (repyability.schedule, UC-190 to UC-192 of
``repyability/schedule/README.md``): a first due point of the task's own, so
many times, whichever limit comes last, and the nearest day not excluded. The
random tasks that have them are in ``test_schedule_walked.py``."""

import json
from datetime import date, timedelta
from itertools import islice

import numpy as np
import pytest

from repyability.schedule import (
    DutyPlan,
    Package,
    PackageTask,
    Rate,
    Recurrence,
    Season,
    Strategy,
    Task,
    Usage,
)

from .test_schedule_recurrence import iso, on_pattern, random_rule
from .test_schedule_working_days import moved_off, random_exclusions

DAY = timedelta(days=1)
FIRST_MONDAY = Recurrence.monthly(weekday="Mon", nth=1)


def running(a_day, reading, end="2029-01-01"):
    plan = DutyPlan(Rate(a_day, per="day"))
    return plan.forecast("2027-01-01", end, readings={"hours": reading})


def dues(task, usage=None, start="2027-01-01", end="2027-12-31"):
    return task.due(start, end, usage=usage)


def saved(thing):
    return json.loads(json.dumps(thing.to_dict()))


# ------------------------------------------------------- the first due point


def test_first_at_a_reading_then_every_so_many_so_many_times():
    engine = running(20, 4_010)
    thousand = Usage(1_000, "hours", count=4)
    due = dues(Task("Overhaul", every=thousand, first_due=5_000), engine)
    assert iso(due.dates) == [
        "2027-02-19",
        "2027-04-10",
        "2027-05-30",
        "2027-07-19",
    ]
    assert due.readings == (5_000, 6_000, 7_000, 8_000)
    # As the limit's own first reading says it, and by the meter's name.
    same = Usage(1_000, "hours", count=4, first=5_000)
    assert dues(Task("Overhaul", every=same), engine).moments == due.moments
    named = Task("Overhaul", every=thousand, first_due={"hours": 5_000})
    assert dues(named, engine) == due
    # Two of them done, at 6,010 hours: two are left.
    done = Task("Overhaul", every=same, last_done_reading=6_010)
    assert dues(done, engine).readings == (7_010, 8_010)
    # (The forecast's own list of them.)
    assert engine.due(same).readings == (5_000, 6_000, 7_000, 8_000)
    until = Usage(1_000, "hours", first=5_000, until="2027-05-30")
    assert engine.due(until).readings == (5_000, 6_000, 7_000)
    ends = dues(Task("Overhaul", every=until), engine)
    assert ends.readings == (5_000, 6_000, 7_000)


def test_first_on_a_date_then_a_pattern_or_an_interval():
    crane = Task("Crane", every=FIRST_MONDAY, first_due="2027-03-10")
    due = dues(crane, end="2027-06-30")
    assert iso(due.dates) == [
        "2027-03-10",
        "2027-04-05",
        "2027-05-03",
        "2027-06-07",
    ]
    oil = Task("Oil", every=Usage(500), first_due="2027-02-01")
    due = dues(oil, running(20, 4_010), end="2027-04-10")
    assert iso(due.dates) == ["2027-02-01", "2027-02-26", "2027-03-23"]
    assert due.readings == (None, 5_130, 5_630)  # 4,630 h on 1 February
    # A second limit waits for the first visit too, and counts from it.
    both = Task(
        "Oil",
        every=Usage(500),
        also=Recurrence.every(1, "months", "2027-01-05"),
        first_due="2027-02-01",
    )
    due = dues(both, running(15, 0), end="2027-04-10")
    assert iso(due.dates) == ["2027-02-01", "2027-03-01", "2027-04-01"]
    assert due.limits == ("every", "also", "also")


def test_a_reading_first_and_then_the_calendar():
    check = Task(
        "Check",
        every=Recurrence.every(6, "months", "2027-01-01"),
        first_due={"hours": 5_000},
    )
    due = dues(check, running(20, 4_010))
    assert iso(due.dates) == ["2027-02-19", "2027-08-19"]


def test_a_first_visit_before_the_period():
    rounds = Package(
        "Round",
        every=Recurrence.every(4, "weeks", "2026-01-01"),
        first_due="2026-12-15",
        tasks=[PackageTask("Every third", every_nth=3, first=3)],
    )
    plan = Strategy([rounds]).visits("2027-01-01", "2027-02-28")
    visits = plan.visits["Round"]
    assert [(v.number, str(v.date)) for v in visits] == [
        (2, "2027-01-12"),
        (3, "2027-02-09"),
    ]
    assert [v.tasks for v in visits] == [(), ("Every third",)]
    assert any("taken as done when it was due" in n for n in plan.notes)
    # A reading passed before the period, of work never done, is overdue.
    late = Task("Overhaul", every=Usage(1_000), first_due=4_000)
    due = dues(late, running(20, 4_010), end="2027-03-01")
    assert due.overdue and iso(due.done) == ["2027-01-01", "2027-02-20"]


def test_once_done_the_rule_alone_counts():
    task = Task(
        "Overhaul", every=Usage(1_000), first_due=5_000, last_done_reading=4900
    )
    assert dues(task, running(20, 4_950)).readings[0] == 5_900
    task = Task(
        "Crane",
        every=FIRST_MONDAY,
        first_due="2027-03-10",
        last_done="2027-01-10",
    )
    assert iso(dues(task, end="2027-02-28").dates) == ["2027-02-01"]


# ------------------------------------------------------------- so many times


def test_random_rules_that_end_after_so_many_dates():
    rng = np.random.default_rng(190)
    origin = date(2026, 1, 1)
    checked = 0
    for _ in range(500):
        plain = random_rule(rng, origin)
        if plain.anchor is None:
            continue
        given, excluded = random_exclusions(rng, origin)
        how = str(rng.choice(["skip", "before", "after", "nearest"]))
        count = int(rng.integers(1, 9))
        data = {**plain.to_dict(), "count": count}
        if given:
            data.update(excluding=given, moved=how)
        try:
            rule = Recurrence.from_dict(data)
        except ValueError as error:
            assert "falls only on" in str(error)
            continue
        want, day = [], plain.anchor
        while len(want) < count and day < date(2110, 1, 1):
            if on_pattern(plain, day) and not (
                how == "skip" and excluded(day)
            ):
                to = moved_off(day, excluded, how) if given else day
                want += [] if want and want[-1] == to else [to]
            day += DAY
        assert rule.dates("2020-01-01", "2109-12-31") == tuple(want), rule
        if not want:  # out of every year's reach
            continue
        middle = want[len(want) // 2]
        assert rule.on_or_after(middle) == middle
        assert rule.after(want[-1]) is None
        assert rule.number("2109-12-31") == count
        checked += count
    assert checked > 800


def test_a_task_so_many_times():
    # Done at the visits, each time counts on from the visit: five times all
    # the same, and then the other limit's.
    task = Task(
        "Check",
        every=Recurrence.every(1, "weeks", "2027-01-04", count=5),
        also=Recurrence.every(3, "months", "2027-01-04"),
        visits=Recurrence.every(10, "days", "2027-01-01"),
    )
    due = dues(task, end="2027-09-30")
    assert due.limits == ("every",) * 5 + ("also", "also")
    # Two done already: three are left.
    done = Task("Check", every=task.every, last_done="2027-01-11")
    assert dues(done).count == 3
    with pytest.raises(ValueError, match="which end on 2027-02-01"):
        Task("Check", every=task.every, cost=1).long_run_value(
            "2027-01-01", 0.07
        )


def test_so_many_times_in_icalendar():
    # COUNT there counts the dates EXDATE then takes out: the last date is
    # written instead.
    rule = Recurrence.weekly(
        "Mon", anchor="2027-01-04", count=3, excluding=["2027-01-11"]
    )
    dates = list(islice(rule._finals(date(2027, 1, 1)), 9))
    assert iso(dates) == ["2027-01-04", "2027-01-18", "2027-01-25"]
    assert "UNTIL=20270125" in rule.to_rrule()


# ----------------------------------------------------- whichever comes last


@pytest.mark.parametrize(
    "a_day, dates, limits",
    [
        (2, ["2027-09-08"], ("every",)),
        (5, ["2027-07-01", "2028-01-01"], ("also", "also")),
    ],
)
def test_whichever_comes_last(a_day, dates, limits):
    task = Task(
        "Change the filter",
        every=Usage(500),
        also=Recurrence.every(6, "months", "2027-01-01"),
        which="last",
        last_done="2027-01-01",
        last_done_reading=0,
    )
    due = dues(task, running(a_day, 0), end="2028-02-01")
    assert iso(due.dates) == dates and due.limits == limits
    assert "always reached before the other limit" in due.notes[0]
    package = Package.from_dict(
        {
            **saved(task),
            "kind": "package",
            "tasks": [PackageTask("Filter").to_dict()],
        }
    )
    plan = Strategy([package]).visits(
        "2027-01-01", "2028-02-01", running(a_day, 0)
    )
    assert iso(v.due for v in plan.visits[task.name]) == dates


def test_a_limit_that_has_ended_never_comes():
    task = Task(
        "t",
        every=Recurrence.every(1, "months", "2027-01-01", count=2),
        also=Recurrence.every(1, "weeks", "2027-01-01"),
        which="last",
    )
    assert iso(dues(task).dates) == ["2027-01-01", "2027-02-01"]


# --------------------------------------------------------------- the nearest


def test_moved_to_the_nearest_working_day():
    def dates(*holidays):
        rule = Recurrence.monthly(
            day=15, excluding=["Sat-Sun", *holidays], moved="nearest"
        )
        return rule.dates("2027-05-01", "2027-08-31")

    assert [d.day for d in dates()] == [14, 15, 15, 16]
    assert [d.day for d in dates("2027-05-14")] == [13, 15, 15, 16]  # a tie


# ------------------------------------------------- words, saving, refusals


@pytest.mark.parametrize(
    "task, text",
    [
        (
            Task("t", every=Usage(1000, count=4), first_due=5000),
            "every 1,000 hours, 4 times; first due at 5,000 hours",
        ),
        (
            Task(
                "t",
                every=Usage(500, until="2027-12-31"),
                also=Recurrence.every(6, "months", "2027-01-01", count=1),
                which="last",
                first_due="2027-03-10",
            ),
            "every 500 hours, until 31 Dec 2027, and every 6 months from 1 "
            "Jan 2027, once, whichever comes last; first due on 10 Mar 2027",
        ),
    ],
)
def test_in_words_and_saved(task, text):
    assert task.describe() == f"t: {text}"
    assert saved(task)["version"] == 2
    assert Task.from_dict(saved(task)) == task
    clock = ("every", "also", "which", "first_due")
    package = Package("t", **{key: getattr(task, key) for key in clock})
    assert package.describe().startswith(task.describe())
    assert Package.from_dict(saved(package)) == package


def test_what_has_none_of_it_is_saved_as_before():
    rule = Recurrence.every(1, "weeks", "2027-01-04")
    assert saved(Task("t", every=rule)) == {
        "kind": "task",
        "name": "t",
        "version": 1,
        "every": {
            "kind": "recurrence",
            "version": 1,
            "rule": "every",
            "every": 1,
            "unit": "weeks",
            "anchor": "2027-01-04",
        },
    }
    nearest = Recurrence.monthly(day=1, excluding=["Sun"], moved="nearest")
    assert saved(nearest)["version"] == 2
    assert Recurrence.from_dict(saved(nearest)) == nearest


@pytest.mark.parametrize(
    "make, match",
    [
        (lambda: Recurrence.weekly("Mon", count=3), "give anchor="),
        (
            lambda: Recurrence.weekly(
                "Mon", anchor="2027-01-04", count=3, until="2027-02-01"
            ),
            "give one of them",
        ),
        (
            lambda: Recurrence.every(1, "weeks", "2027-01-04", count=0),
            "count must be",
        ),
        (lambda: Usage(5, count=1, until="2027-01-01"), "give one of them"),
        (lambda: Task("t", every=Usage(5), which="last"), "two limits"),
        (lambda: Task("t", every=Usage(5), which="both"), "which must be"),
        (lambda: Task("t", every=FIRST_MONDAY, first_due=50), "say whose"),
        (
            lambda: Task(
                "t", every=Usage(5), also=Usage(5, "km"), first_due=50
            ),
            "more than one meter: say whose",
        ),
        (lambda: Task("t", every=Usage(5), first_due=-1), "first_due"),
        (
            lambda: Task("t", every=Usage(5), first_due={"hours": 1, "km": 2}),
            "one meter and its reading",
        ),
        (lambda: Task("t", every=Usage(5, first=1), first_due=2), "both say"),
        (
            lambda: dues(
                Task("t", every=Usage(5), first_due="2026-12-01"),
                running(20, 0),
            ),
            "before the usage forecast starts",
        ),
        (
            lambda: dues(
                Task("t", every=FIRST_MONDAY, first_due={"km": 5}),
                running(20, 0),
            ),
            "the usage forecast does not have",
        ),
    ],
)
def test_refusals(make, match):
    with pytest.raises(ValueError, match=match):
        make()


def test_a_task_that_is_never_done_costs_nothing_for_ever():
    # The last of two limits, of which 26 August of a season from September
    # to February is never due.
    never = Recurrence.every(
        12, "months", "2026-08-26", season=Season(months=[9, 10, 11, 12, 1, 2])
    )
    task = Task(
        "clean",
        every=never,
        also=Recurrence.every(6, "months", "2026-08-26"),
        which="last",
        cost=765.0,
    )
    value = task.long_run_value("2026-09-03", 0.06)
    assert (value.npv, value.eac, value.count) == (0.0, 0.0, 0)
    assert "never done" in " ".join(value.notes)
