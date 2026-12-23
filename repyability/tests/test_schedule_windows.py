"""Windows by days, use and shares, what the next one counts from, and the
most there may be between two (repyability.schedule, UC-193 to UC-195 of
``repyability/schedule/README.md``): the hand-worked answers, saving and
refusals. The random ones are in ``test_schedule_walked.py`` (tasks) and
``test_schedule_walked_packages.py``."""

import json

import pytest

from repyability.schedule import (
    Continuous,
    DutyPlan,
    Package,
    PackageTask,
    Rate,
    Recurrence,
    Strategy,
    Task,
    TaskChoice,
    Usage,
    best_packages,
)

from .test_schedule_recurrence import iso

MONTHS = Recurrence.every(6, "months", "2027-01-01")


def hours(amount):
    return Usage(amount, "hours")


def round_the_clock(reading, end="2028-01-01"):
    plan = DutyPlan(Continuous())
    return plan.forecast("2027-01-01", end, readings={"hours": reading})


def saved(thing):
    return json.loads(json.dumps(thing.to_dict()))


# ---------------------------------------------- what the next counts from


@pytest.mark.parametrize(
    "done, window, law",
    [(80, 180, 180), (95, 200, 200), (130, 200, 200), (135, 235, 200)],
)
def test_the_next_counts_from_its_due_point_or_from_when_it_was_done(
    done, window, law
):
    for resets, then in (("window", window), ("due", law)):
        task = Task(
            "Grease",
            every=hours(100),
            tolerance=(hours(10), hours(30)),
            resets=resets,
            last_done_reading=done,
            last_due_reading=100,
        )
        due = task.due("2027-01-01", "2027-01-31", round_the_clock(done))
        assert due.readings[:2] == (then, then + 100)
        assert due.resets == resets


@pytest.mark.parametrize(
    "done, then",
    [
        ("2027-05-15", "2028-06-01"),
        ("2027-07-01", "2028-06-01"),
        ("2027-03-01", "2028-03-01"),
    ],
)
def test_an_inspection_the_law_requires(done, then):
    task = Task(
        "Inspect",
        every=Recurrence.every(1, "years", "2027-06-01"),
        tolerance=(30, 0),
        resets="due",
        last_done=done,
        last_due="2027-06-01",
    )
    assert iso(task.due(done, "2028-12-31").dates) == [then]


def test_a_year_late_is_not_owed_twice():
    # Its next is the first of its dates still to come.
    task = Task(
        "Inspect",
        every=Recurrence.every(1, "years", "2027-06-01"),
        resets="due",
        last_done="2028-07-01",
        last_due="2027-06-01",
    )
    assert iso(task.due("2028-07-01", "2029-12-31").dates) == ["2029-06-01"]


def test_each_limit_by_its_own_window():
    task = Task(
        "Service",
        every=hours(250),
        also=MONTHS,
        tolerance={"every": hours(25), "also": 14},
        resets="window",
        last_done="2027-06-01",
        last_done_reading=1_240,
        last_due="2027-07-01",
        last_due_reading=1_250,
    )
    slow = DutyPlan(Rate(1, per="day")).forecast(
        "2027-06-01", "2028-12-31", readings={"hours": 1_240}
    )
    due = task.due("2027-06-01", "2028-01-31", slow)
    assert iso(due.dates) == ["2027-12-01"] and due.limits == ("also",)
    quick = round_the_clock(1_240)
    due = task.due("2027-06-01", "2027-07-31", quick)
    assert due.readings[0] == 1_500
    assert Task.from_dict(saved(task)) == task


def test_waiting_for_the_crew_in_the_window_or_past_it():
    # Every 30 days, the crew on the 1st: 2 and 1 days late, then later.
    kw = dict(
        every=Recurrence.every(30, "days", "2027-01-30"),
        tolerance=(0, 2),
        visits=Recurrence.monthly(day=1),
    )
    dates = Task("t", resets="window", **kw).due("2027-01-01", "2027-06-30")
    assert (
        iso(dates.dates)
        == [
            "2027-01-30",  # done 1 February, 2 days late
            "2027-03-01",
            "2027-03-31",  # done 1 April
            "2027-04-30",  # done 1 May
            "2027-05-30",  # done 1 June
            "2027-06-29",
        ][:5]
    )
    assert dates.on_time == (True,) * 5
    again = Task("t", resets=True, **kw).due("2027-01-01", "2027-06-30")
    assert iso(again.dates)[:3] == ["2027-01-30", "2027-03-03", "2027-05-01"]


@pytest.mark.parametrize(
    "every, share, due, early",
    [
        (hours(500), "10%", None, 50),
        (hours(250), "15%", None, 37),
        (hours(0.7), "10%", None, 0),
        (hours(300), "7%", None, 21),
        (MONTHS, "10%", "2027-07-01", 18),
        (Recurrence.every(2, "weeks", "2027-01-04"), "50%", "2027-01-18", 7),
        (Recurrence.monthly(day=15), "10%", "2027-03-15", 2),
        (Recurrence.yearly(month=6, day=1), "10%", "2027-06-01", 36),
        (Recurrence.weekly("Mon"), "30%", "2027-01-04", 2),
    ],
)
def test_a_share_of_the_interval_rounded_down(every, share, due, early):
    task = Task("t", every=every, tolerance=share)
    day = Recurrence.on([due or "2027-01-01"]).given[0]
    sides = task._windows()["every"].sides(day)
    assert sides == (early, early)
    assert type(sides[0]) is (int if due else float)


# ------------------------------------------------------- packages on a meter


@pytest.mark.parametrize(
    "service, resets, status, then",
    [
        (2_010, None, "covered", 2_260),
        (2_010, False, "covered", 2_200),
        (2_010, "window", "covered", 2_200),
        (2_040, None, "held", 2_200),
    ],
)
@pytest.mark.parametrize("link", ["covers", "joins"])
def test_a_check_and_the_service_that_covers_it(
    service, resets, status, then, link
):
    check = dict(
        every=hours(250),
        window=hours(60),
        last_done_reading=1_700,
        last_due_reading=1_700,
        resets=resets,
    )
    big = dict(every=Usage.at([service]))
    if link == "covers":
        big["covers"] = "Check"
    else:
        check["joins"] = "Service"
        status = {"covered": "joined"}.get(status, status)
    plan = Strategy([Package("Check", **check), Package("Service", **big)])
    visits = plan.visits("2027-01-01", "2027-03-31", round_the_clock(1_800))
    first, second = visits.visits["Check"][:2]
    assert (first.reading, first.status) == (1_950, status)
    assert (second.reading, second.status) == (then, "held")
    assert any("read on the package's meter" in n for n in visits.notes)
    assert Strategy.from_dict(saved(plan)) == plan


def test_a_run_that_ends_on_the_reading_counted_from_the_service():
    # Covered at 2,010 h exactly: the next, at 2,260, falls as Friday's run
    # ends, and not as Monday's starts.
    from repyability.schedule import Shifts

    usage = DutyPlan(Shifts("Mon-Fri", "06:00", "16:00")).forecast(
        "2027-01-04", "2027-08-01", readings={"hours": 1_910}
    )
    plan = Strategy(
        [
            Package(
                "Check",
                every=hours(250),
                window=hours(60),
                last_done_reading=1_700,
            ),
            Package("Service", every=Usage.at(2_010), covers="Check"),
        ]
    )
    visits = plan.visits("2027-01-04", "2027-04-30", usage).visits["Check"]
    assert iso(v.date for v in visits)[:2] == ["2027-01-15", "2027-02-19"]
    assert visits[1].due.strftime("%a") == "Fri"


def test_alignment_reads_a_window_by_use():
    plan = Strategy(
        [
            Package("Check", every=Usage.at([1_950]), window=hours(60)),
            Package("Service", every=Usage.at([2_010, 2_040])),
        ]
    )
    (pair,) = plan.alignment(
        "2027-01-01", "2027-03-31", round_the_clock(1_800)
    ).pairs
    assert (pair.longer, pair.within_window) == ("Check", 0)
    back = Strategy(
        [
            Package("Check", every=Usage.at([1_950, 3_000]), window=hours(60)),
            Package("Service", every=Usage.at([2_010])),
        ]
    ).alignment("2027-01-01", "2027-03-31", round_the_clock(1_800))
    assert back.pairs[0].within_window == 1


def test_a_task_choice_and_a_package_that_moves_by_use():
    package = Package(
        "P",
        every=hours(500),
        last_done_reading=0,
        window="10%",
        visit_cost=0.0,
    )
    task = PackageTask("t", cost=1.0)
    asked = [package], "2027-01-01", "2027-06-30", round_the_clock(0)
    with pytest.raises(ValueError, match="moves by 10% of the interval"):
        best_packages([TaskChoice(task, window=(5, 5))], *asked)
    assert best_packages([TaskChoice(task, "P")], *asked).proven


# ---------------------------------------------- the most since the last time


def test_past_its_limit_is_not_late():
    usage = DutyPlan(Continuous()).forecast(
        "2027-01-01", "2027-06-01", readings={"hours": 1_400}
    )

    def status(stop):
        check = dict(every=hours(500), last_done_reading=1_000)
        plan = Strategy(
            [
                Package("Stop", every=Usage.at([stop])),
                Package(
                    "Check",
                    needs="Stop",
                    limit=hours(600),
                    window=(0, hours(150)),
                    **check,
                ),
            ]
        ).visits("2027-01-01", "2027-02-01", usage)
        return plan.visits["Check"][0], plan

    at_1590, _ = status(1_590)
    assert (at_1590.status, at_1590.past_limit) == ("needs", False)
    # The shutdown at 1,620 h is past it: it does not wait.
    at_1620, _ = status(1_620)
    assert (at_1620.status, at_1620.reading) == ("unplaced", 1_500)
    # A task that waits for its crew does, and says so.
    task = Task(
        "Check",
        every=hours(500),
        last_done_reading=1_000,
        limit=hours(600),
        visits=Recurrence.on(["2027-01-10"]),  # 1,616 h
    )
    due = task.due("2027-01-01", "2027-01-31", usage)
    assert due.past_limit == (True,) and due.late == (5,)
    sooner = Task.from_dict(
        {**saved(task), "visits": Recurrence.on(["2027-01-09"]).to_dict()}
    )
    due = sooner.due("2027-01-01", "2027-01-31", usage)
    assert due.past_limit == (False,) and due.late == (4,)


def test_the_limit_comes_before_an_overhaul_that_would_cover_it():
    def visits(limit):
        plan = Strategy(
            [
                Package("Overhaul", every=Usage.at([1_620]), covers="Check"),
                Package(
                    "Check",
                    every=hours(500),
                    last_done_reading=1_000,
                    window=hours(150),
                    limit=limit,
                ),
            ]
        )
        usage = round_the_clock(1_400)
        return plan.visits("2027-01-01", "2027-02-01", usage)

    assert visits(None).visits["Check"][0].status == "covered"
    plan = visits(hours(600))
    first = plan.visits["Check"][0]
    assert (first.status, first.reading) == ("held", 1_500)
    assert plan.packages["Check"].past_limit == 0


def test_a_limit_by_the_calendar():
    task = dict(
        every=Recurrence.every(12, "months", "2027-01-31"),
        last_done="2027-01-31",
    )
    for start, past in (("2028-02-29", False), ("2028-03-01", True)):
        due = Task("t", limit=(13, "months"), **task).due(start, "2028-12-31")
        assert due.overdue and due.past_limit[0] is past
    plan = Strategy([Package("t", limit=[(13, "months"), 380], **task)])
    visits = plan.visits("2028-03-01", "2028-12-31")
    assert visits.visits["t"][0].past_limit
    assert visits.packages["t"].past_limit == 1
    assert any(
        "past its limit (at most 13 months or" in n for n in visits.notes
    )


# ------------------------------------------------- words, saving, refusals


def test_in_words_and_saved():
    task = Task(
        "t",
        every=hours(500),
        also=MONTHS,
        tolerance={"every": ("10%", hours(60)), "also": 14},
        limit=[(13, "months"), hours(600)],
    )
    assert task.describe() == (
        "t: every 500 hours, or every 6 months from 1 Jan 2027, whichever "
        "comes first; at most 13 months or 600 hours apart; every: 10% of "
        "the interval early to 60 hours late; also: 14 days early to 14 days "
        "late"
    )
    assert saved(task)["version"] == 2 and Task.from_dict(saved(task)) == task
    package = Package("t", every=hours(500), window="10%", limit=400)
    assert package.describe() == (
        "t: every 500 hours; at most 400 days apart; 10% of the interval "
        "early to 10% of the interval late"
    )
    assert saved(package)["version"] == 2
    assert Package.from_dict(saved(package)) == package


def test_whole_days_are_kept_and_saved_as_before():
    task = Task("t", every=MONTHS, tolerance=3)
    assert task.tolerance == 3 and saved(task)["version"] == 1
    package = Package("t", every=MONTHS, window=(30, 14))
    assert package.window == (30, 14)
    assert (saved(package)["version"], saved(package)["window"]) == (
        1,
        [30, 14],
    )


@pytest.mark.parametrize(
    "kw, match",
    [
        (dict(tolerance=-1), "tolerance must be whole days"),
        (dict(tolerance=1.5), "tolerance must be whole days"),
        (dict(tolerance="ten"), "tolerance must be whole days"),
        (dict(tolerance="110%"), "tolerance must be whole days"),
        (dict(tolerance=(1, 2, 3)), "two of them"),
        (dict(tolerance=Usage.at(5)), "an amount of use alone"),
        (dict(tolerance=Usage(5, "km")), "does not go by 'km'"),
        (dict(also=MONTHS, tolerance=hours(5)), "give each limit its own"),
        (dict(tolerance={"often": 5}), "no limit of it"),
        (dict(every=Usage.at(5), tolerance="10%"), "share of an interval"),
        (
            dict(
                every=Recurrence.every(5, "working days", "2027-01-04"),
                tolerance="10%",
            ),
            "has none: give days",
        ),
        (dict(limit=0), "limit must be the most"),
        (dict(limit=(5, "moons")), "limit must be the most"),
        (dict(limit=hours(5), every=MONTHS), "a forecast that has that meter"),
        (dict(resets="window", last_done_reading=5), "last_due_reading="),
        (
            dict(every=MONTHS, resets="due", last_done="2027-01-01"),
            "last_due=, the date",
        ),
        (
            dict(
                resets="window",
                tolerance=5,
                last_done_reading=5,
                last_due_reading=5,
            ),
            "its window is in days",
        ),
    ],
)
def test_refusals(kw, match):
    usage = None if "limit" in kw else round_the_clock(0)
    with pytest.raises(ValueError, match=match):
        Task("t", **{"every": hours(100), **kw}).due(
            "2027-01-01", "2027-06-30", usage
        )


def test_what_whole_runs_lost_leave_unknown():
    lost = DutyPlan(Rate(5, per="day"), lost="runs").forecast(
        "2027-01-01", "2027-06-01", readings={"hours": 0}
    )
    task = Task("t", every=hours(100), last_done_reading=0, tolerance="10%")
    with pytest.raises(NotImplementedError, match="whole runs are lost"):
        task.due("2027-01-01", "2027-03-01", lost)
