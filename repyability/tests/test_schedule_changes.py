"""Visits put off, left out, and a rhythm started again (repyability.schedule,
UC-196 of ``repyability/schedule/README.md``): the hand-worked answers, and
refusals. The random ones are in ``test_schedule_walked.py`` (tasks) and
``test_schedule_walked_packages.py``."""

import json

import pytest

from repyability.schedule import (
    Change,
    Continuous,
    DutyPlan,
    Package,
    PackageTask,
    Rate,
    Recurrence,
    Shifts,
    Strategy,
    Task,
    Usage,
)

from .test_schedule_recurrence import iso

MONTHLY = Recurrence.monthly(day=1)


def round_the_clock(reading, end="2028-06-01"):
    plan = DutyPlan(Continuous())
    return plan.forecast("2027-01-01", end, readings={"hours": reading})


def told(change):
    """A change with its dates as text."""
    said = change.to_dict()
    return said["status"], said["due"], said["date"]


# ------------------------------------------------------------- a restart


@pytest.mark.parametrize("meter_reads", [10_000, 10_450])
@pytest.mark.parametrize("at", [10_400, {"hours": 10_400}])
def test_a_service_restarted_on_its_rhythm(meter_reads, at):
    service = Package(
        "Service",
        every=Usage(500, "hours"),
        last_done_reading=9_730,
        tasks=[
            PackageTask("A", every_nth=2),
            PackageTask("B", every_nth=4, first=2),
            PackageTask("C", every_nth=4, first=4),
        ],
    )
    plan = Strategy([service]).visits(
        "2027-01-01",
        "2027-04-30",
        round_the_clock(meter_reads),
        restarted={"Service": (at, 1)},
    )
    after = [v for v in plan.visits["Service"] if v.reading > 10_400]
    assert [(v.reading, v.number, v.tasks) for v in after[:4]] == [
        (10_900, 1, ("A",)),
        (11_400, 2, ("B",)),
        (11_900, 3, ("A",)),
        (12_400, 4, ("C",)),
    ]
    # Each visit's tasks reach its stop, though a number comes twice.
    assert [s.tasks for s in plan.stops[-3:]] == [
        tuple(("Service", t) for t in v.tasks) for v in after[-3:]
    ]


def test_an_inspection_restarted_on_a_date():
    task = Task(
        "Inspect",
        every=Recurrence.every(6, "months", "2026-12-23"),
        last_done="2026-12-23",
    )
    due = task.due("2027-01-01", "2027-12-31", restarted="2027-04-01")
    assert iso(due.dates) == ["2027-10-01"]
    assert [told(c) for c in due.changes] == [
        ("restarted", "2027-06-23", "2027-10-01")
    ]
    # Before the period, it is as if it was done then: overdue here.
    late = task.due("2027-11-01", "2027-12-31", restarted=("2027-04-01", 1))
    assert late.overdue and iso(late.dates) == ["2027-10-01"]


def test_a_pattern_restarted_keeps_its_dates():
    package = Package(
        "Round", every=MONTHLY, tasks=[PackageTask("Third", every_nth=3)]
    )
    plan = Strategy([package]).visits(
        "2027-01-01", "2027-06-30", restarted={"Round": ("2027-03-10", 3)}
    )
    assert [(str(v.date), v.number) for v in plan.visits["Round"]] == [
        ("2027-01-01", 1),
        ("2027-02-01", 2),
        ("2027-03-01", 3),
        ("2027-04-01", 3),
        ("2027-05-01", 4),
        ("2027-06-01", 5),
    ]


def test_a_restart_and_so_many_times():
    # The second of four comes next: three are left.
    task = Task("t", every=Usage(100, count=4), last_done_reading=950)
    due = task.due(
        "2027-01-01",
        "2027-12-31",
        round_the_clock(1_000),
        restarted=(1_020, 2),
    )
    assert due.readings == (1_120, 1_220, 1_320)
    # One by the calendar too says when, before the period.
    both = Task(
        "t",
        every=Usage(5_000),
        also=Recurrence.every(3, "months", "2026-01-01"),
        last_done_reading=950,
    )
    due = both.due(
        "2027-01-01",
        "2027-12-31",
        round_the_clock(1_000),
        restarted={"hours": 900, "date": "2026-12-10"},
    )
    assert iso(due.dates)[0] == "2027-03-10" and due.readings[2] is None


# --------------------------------------------------- put off, or left out


@pytest.mark.parametrize(
    "to, check",
    [
        ("2027-06-04", ("2027-06-04", 3, "covered")),
        ("2027-06-10", ("2027-06-01", 0, "held")),
    ],
)
def test_a_service_put_off_uncovers_the_check(to, check):
    service = Package(
        "Service",
        every=Recurrence.every(3, "months", "2027-03-01"),
        covers="Check",
        visit_cost=400.0,
    )
    small = Package("Check", every=MONTHLY, window=(5, 5), visit_cost=150.0)
    plan = Strategy([small, service]).visits(
        "2027-05-15",
        "2027-10-31",
        deferred={"Service": {"2027-06-01": to}},
    )
    first = plan.visits["Service"][0]
    assert (str(first.date), first.status, first.moved) == (
        to,
        "deferred",
        int(to[-2:]) - 1,
    )
    got = plan.visits["Check"][0]
    assert (str(got.date), got.moved, got.status) == check
    # What follows counts from when it was done.
    assert str(plan.visits["Service"][1].due) == to.replace("-06-", "-09-")
    assert [told(c) for c in plan.changes["Service"]] == [
        ("deferred", "2027-06-01", to)
    ]
    assert list(plan.changes) == ["Service"]
    assert plan.packages["Service"].deferred == 1
    json.dumps(plan.to_dict())


def test_put_off_to_a_stop_or_a_reading():
    big = Package("Stop", every=Recurrence.on(["2027-02-20", "2027-03-20"]))

    def check(link, to, usage=None):
        plan = Strategy(
            [
                big if link != "covers" else _covering(big),
                Package(
                    "Check",
                    every=Recurrence.every(2, "months", "2027-02-01"),
                    **({} if link == "covers" else {link: "Stop"}),
                ),
            ]
        ).visits(
            "2027-01-01",
            "2027-03-31",
            usage,
            deferred={"Check": [("2027-02-01", to)]},
        )
        first = plan.visits["Check"][0]
        return str(first.date), first.status, first.by

    # Its window (none) is not looked at: someone chose the date.
    assert check("covers", "2027-02-20") == ("2027-02-20", "covered", "Stop")
    assert check("joins", "2027-02-20") == ("2027-02-20", "joined", "Stop")
    assert check("needs", "2027-02-20") == ("2027-02-20", "needs", "Stop")
    assert check("needs", "2027-02-21") == ("2027-02-21", "deferred", None)
    usage = round_the_clock(0)
    at = {"hours": 24 * 40}
    assert check("joins", at, usage) == ("2027-02-10", "deferred", None)


def _covering(package):
    return Package(package.name, every=package.every, covers="Check")


def test_a_visit_left_out_keeps_its_number():
    package = Package(
        "Round",
        every=Recurrence.every(30, "days", "2027-06-01"),
        tasks=[PackageTask("Look", cost=10.0)],
        limit=45,
    )
    plan = Strategy([package]).visits(
        "2027-06-01", "2027-08-31", skipped={"Round": ["2027-07-01"]}
    )
    visits = plan.visits["Round"]
    assert [(v.number, str(v.due), v.status) for v in visits] == [
        (1, "2027-06-01", "held"),
        (2, "2027-07-01", "skipped"),
        (3, "2027-07-31", "held"),
        (4, "2027-08-30", "held"),
    ]
    assert visits[1].left_off == ("Look",) and not visits[1].tasks
    # Sixty days since the last one done, and no stop for it.
    assert [v.past_limit for v in visits] == [False, False, True, False]
    assert len(plan.stops) == 3 and plan.totals.cost == 30.0
    assert plan.packages["Round"].longest_gap == 60
    assert plan.packages["Round"].skipped == 1
    task = Task("t", every=package.every, cost=10.0)
    due = task.due("2027-06-01", "2027-08-31", skipped="2027-07-01")
    assert iso(due.dates) == ["2027-06-01", "2027-07-31", "2027-08-30"]
    assert due.cost == 30.0
    skipped = Change("skipped", visits[1].due, None, None)
    assert due.changes == plan.changes["Round"] == (skipped,)


def test_by_its_reading_and_overdue():
    task = Task("t", every=Usage(100), last_done_reading=880)
    usage = round_the_clock(1_000)
    due = task.due(
        "2027-01-01", "2027-01-31", usage, deferred={980: "2027-01-03"}
    )
    assert due.overdue and iso(due.done)[:2] == ["2027-01-03", "2027-01-07"]
    assert due.readings[:2] == (980, 1_148)  # 1,048 h on 3 January
    exact = task.due(
        "2027-01-01", "2027-01-31", usage, deferred=[(980, 1_060)]
    )
    assert exact.readings[:2] == (980, 1_160)
    left = task.due("2027-01-01", "2027-01-31", usage, skipped=[980])
    assert left.readings[0] == 1_080 and not left.overdue
    # Put off to a date that has passed, it is still to do.
    monthly = Task("t", every=MONTHLY, last_done="2026-11-15")
    due = monthly.due(
        "2027-01-10", "2027-01-31", deferred={"2026-12-01": "2026-12-20"}
    )
    assert due.overdue and iso(due.done) == ["2027-01-10"]


def test_skipped_with_two_limits():
    kw = dict(
        every=Recurrence.every(3, "months", "2027-03-01"),
        also=Recurrence.every(1, "years", "2027-03-01"),
    )
    # Both were due that day: neither is due again for it.
    due = Task("t", **kw).due(
        "2027-01-01", "2027-07-01", skipped=["2027-03-01"]
    )
    assert iso(due.dates) == ["2027-06-01"]
    first = Task("t", first_due="2027-02-10", **kw)
    due = first.due("2027-01-01", "2027-07-01", skipped=["2027-02-10"])
    assert iso(due.dates) == ["2027-05-10"]
    # Jobs that waited for a first visit are left out with it.
    jobs = Usage.at(
        [500, 600, 900], by=["2027-01-05", "2027-01-10", "2027-03-01"]
    )
    task = Task("t", every=jobs, first_due="2027-02-10")
    due = task.due(
        "2027-01-01",
        "2027-07-01",
        DutyPlan(Rate(1, per="day")).forecast("2027-01-01", "2027-07-01"),
        skipped=["2027-02-10"],
    )
    assert iso(due.dates) == ["2027-03-01"]


def test_what_falls_as_the_week_s_run_stops_falls_on_the_friday():
    # 40 hours a week: every multiple of 40 is as Friday's run stops, at
    # 16:00, and not as Monday's starts.
    week = DutyPlan(Shifts("Mon-Fri", "08:00", "16:00")).forecast(
        "2027-01-04", "2027-07-01", readings={"hours": 0}
    )

    def fridays(changes=(), **kw):
        due = Task("t", **kw).due(
            "2027-01-04", "2027-02-28", week, **dict(changes)
        )
        assert all(m.strftime("%a %H") == "Fri 16" for m in due.moments)
        return iso(due.dates)

    forty = Usage(40, "hours")
    dates = ["2027-01-15", "2027-01-22", "2027-01-29"]
    assert fridays(every=forty, first_due=80)[:3] == dates
    assert fridays(every=Usage(40, first=80, count=3)) == dates
    assert fridays(every=Usage(40, first=80, until="2027-01-29")) == dates
    last = dict(
        every=forty,
        also=Recurrence.every(3, "days", "2027-01-04"),
        which="last",
        first_due=80,
    )
    assert fridays(**last)[:3] == dates
    kw = dict(every=forty, last_done_reading=0)
    assert fridays({"restarted": 40}, **kw)[:3] == dates
    assert fridays({"skipped": [40]}, **kw)[:3] == dates
    # Put off to the reading at which the next Friday's run stops.
    done = Task("t", **kw).due(
        "2027-01-04", "2027-02-07", week, deferred=[(40, 80)]
    )
    assert iso(done.done) == [*dates[:1], *dates[1:], "2027-02-05"]


# ------------------------------------------------------ what is not there


def test_a_visit_named_that_is_not_due():
    task = Task("Round", every=MONTHLY)
    with pytest.raises(ValueError, match="no visit due at 2027-02-02.*2027-0"):
        task.due("2027-01-01", "2027-03-31", skipped=["2027-02-02"])
    due = task.due("2027-01-01", "2027-03-31", skipped=["2027-08-01"])
    assert due.count == 3 and "is not due at 2027-08-01" in due.notes[0]
    plan = Strategy([Package("Round", every=MONTHLY)])
    with pytest.raises(ValueError, match="Package 'Round' has no visit due"):
        plan.visits(
            "2027-01-01", "2027-03-31", skipped={"Round": ["2027-02-02"]}
        )


@pytest.mark.parametrize(
    "changes, match",
    [
        (dict(deferred={"2027-02-01": "2027-01-20"}), "which is sooner"),
        (dict(deferred={"2027-02-01": 500}), "say whose"),
        (dict(deferred={"2027-02-01": {"hours": 500}}), "give usage="),
        (dict(deferred=["2027-02-01"]), "where each visit goes"),
        (
            dict(
                deferred={"2027-02-01": "2027-02-03"}, skipped=["2027-02-01"]
            ),
            "deferred or skipped twice",
        ),
        (dict(restarted=("2027-02-01", 0)), "restarted"),
        (dict(restarted=("2027-02-01", 1, 2)), "the number of the visit"),
        (dict(restarted={}), "must be a date or a meter reading"),
        (dict(restarted={"hours": -1}), "at least 0"),
    ],
)
def test_refusals(changes, match):
    with pytest.raises(ValueError, match=match):
        Task("t", every=MONTHLY).due("2027-01-01", "2027-03-31", **changes)


def test_refusals_by_use():
    usage = round_the_clock(1_000, "2027-02-01")
    kw = dict(start="2027-01-01", end="2027-01-31", usage=usage)
    task = Task("t", every=Usage(100), last_done_reading=950)
    with pytest.raises(ValueError, match="the usage forecast does not reach"):
        task.due(**kw, restarted=9_000)
    with pytest.raises(ValueError, match="before the usage forecast starts"):
        task.due(**kw, restarted="2026-12-01")
    both = Task("t", every=Usage(100), also=MONTHLY, last_done_reading=950)
    with pytest.raises(ValueError, match="give the date too"):
        both.due(**kw, restarted=960)
    plan = Strategy([Package("P", every=MONTHLY)])
    with pytest.raises(ValueError, match="'Q', which is not a package"):
        plan.visits("2027-01-01", "2027-02-01", skipped={"Q": ["2027-01-01"]})
    with pytest.raises(TypeError, match="must be a dict by package"):
        plan.visits("2027-01-01", "2027-02-01", skipped=["2027-01-01"])


def test_an_overdue_visit_left_out_is_not_a_late_one():
    # Due on 20 December and left out: nothing was done late.
    weekly = Package(
        "Service",
        every=Recurrence.every(30, "days", "2026-12-20"),
        last_done="2026-11-20",
    )
    found = Strategy([weekly]).visits(
        "2027-01-01", "2027-01-10", skipped={"Service": ["2026-12-20"]}
    )
    summary = found.packages["Service"]
    assert (summary.skipped, summary.most_late) == (1, 0)
