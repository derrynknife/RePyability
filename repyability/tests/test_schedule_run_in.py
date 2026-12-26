"""A limit by use whose first is at a reading of its own (UC-103 of
``repyability/schedule/README.md``): a run-in service, and an inspection
from a threshold. ``test_schedule_walked.py`` checks random ones against
the duty walked a minute at a time."""

import json

import pytest

from repyability.maintenance import Opportunity
from repyability.schedule import (
    DutyPlan,
    Package,
    Recurrence,
    Runs,
    Shifts,
    Strategy,
    Task,
    Usage,
)

START, END = "2027-01-04", "2027-12-31"
SERVICE = Usage(250, "hours", first=50)
INSPECTION = Usage(500, "hours", first=3_000)


def week_days(hours, **options):
    """Monday to Friday, 07:00 to 17:00, from Monday 4 January 2027."""
    return DutyPlan(Shifts("Mon-Fri", "07:00", "17:00"), **options).forecast(
        START, "2028-01-01", readings={"hours": hours}
    )


@pytest.fixture(scope="module")
def compressor():
    return week_days(0)


@pytest.fixture(scope="module")
def crane():
    return week_days(2_000)


def said(moments):
    return [f"{m:%a} {m.day} {m:%b %H:%M}" for m in moments]


# ---------------------------------------------------------------- hand-worked


def test_first_at_50_hours_then_every_250(compressor):
    oil = Task("oil", every=SERVICE)
    due = oil.due(START, "2027-06-30", usage=compressor)
    # 50 h a week: the end of the first, then of each fifth on.
    assert said(due.moments) == [
        "Fri 8 Jan 17:00",
        "Fri 12 Feb 17:00",
        "Fri 19 Mar 17:00",
        "Fri 23 Apr 17:00",
        "Fri 28 May 17:00",
    ]
    assert due.readings == (50.0, 300.0, 550.0, 800.0, 1_050.0)
    assert not due.overdue
    assert oil.describe() == "oil: first at 50 hours, then every 250"
    # 0 h, the meter's reading when new, says the same.
    new = Task("oil", every=SERVICE, last_done_reading=0)
    assert new.due(START, "2027-06-30", usage=compressor).moments == (
        due.moments
    )


def test_done_at_a_visit_it_counts_on_from_the_reading_then(compressor):
    tuesdays = Recurrence.weekly("Tue")
    oil = Task("oil", every=SERVICE, visits=tuesdays)
    due = oil.due(START, "2027-03-31", usage=compressor)
    # Done on Tuesday 12 January at 60 h, so next due at 310 h.
    assert due.readings == (50.0, 310.0, 560.0)
    assert said(due.moments) == [
        "Fri 8 Jan 17:00",
        "Mon 15 Feb 17:00",
        "Mon 22 Mar 17:00",
    ]
    assert [d.day for d in due.done] == [12, 16, 23]
    fixed = Task("oil", every=SERVICE, visits=tuesdays, resets=False)
    due = fixed.due(START, "2027-03-31", usage=compressor)
    assert due.readings == (50.0, 300.0, 550.0)


def test_a_threshold_by_hours_or_by_age(crane):
    inspection = Task(
        "crack inspection",
        every=INSPECTION,
        also=Recurrence.every(6, "months", "2027-03-01"),
    )
    due = inspection.due(START, END, usage=crane)
    # 3 years old on 1 March, at 2,400 h; then 500 h, ten weeks, at a time.
    assert said(due.moments) == [
        "Mon 1 Mar 00:00",
        "Fri 7 May 17:00",
        "Fri 16 Jul 17:00",
        "Fri 24 Sep 17:00",
        "Fri 3 Dec 17:00",
    ]
    assert due.readings == (None, 2_900.0, 3_400.0, 3_900.0, 4_400.0)
    assert due.limits == ("also", "every", "every", "every", "every")
    # Bought a year later, it reaches 3,000 h first.
    later = Task(
        "crack inspection",
        every=INSPECTION,
        also=Recurrence.every(6, "months", "2028-03-01"),
    )
    due = later.due(START, "2027-08-31", usage=crane)
    assert said(due.moments) == ["Fri 21 May 17:00", "Fri 30 Jul 17:00"]


def test_on_fixed_readings_its_first_stays_where_it_is(crane):
    fixed = Task(
        "crack inspection",
        every=INSPECTION,
        also=Recurrence.every(6, "months", "2027-03-01"),
        resets=False,
    )
    due = fixed.due(START, "2027-09-30", usage=crane)
    assert due.readings == (None, 3_000.0, 3_500.0, None)
    assert said(due.moments) == [
        "Mon 1 Mar 00:00",
        "Fri 21 May 17:00",
        "Fri 30 Jul 17:00",
        "Wed 1 Sep 00:00",
    ]


# ---------------------------------------------------------- done, or overdue


@pytest.mark.parametrize(
    "last",
    [
        {"last_done_reading": 52},
        {"last_done_reading": {"hours": 52}},
        # (30 h at the start of Thursday 7 January.)
        {"last_done": "2027-01-07"},
        # (At 0 h, on the day it started: it has been done.)
        {"last_done": START},
        {"last_done": START, "last_done_reading": 0},
    ],
)
def test_once_done_only_the_interval_counts(compressor, last):
    with_first = Task("oil", every=SERVICE, **last)
    without = Task("oil", every=Usage(250, "hours"), **last)
    got, want = (
        t.due(START, END, usage=compressor) for t in (with_first, without)
    )
    assert got.moments == want.moments
    assert got.readings == want.readings


def test_overdue_and_never_done(compressor):
    due = Task("oil", every=SERVICE).due(
        "2027-02-01", "2027-03-31", usage=compressor
    )
    # Due on 8 January; done on 1 February, at 200 h, so next at 450 h.
    assert due.overdue
    assert due.readings == (50.0, 450.0)
    assert due.notes[0] == (
        "Overdue at 2027-02-01: due on 2027-01-08, and never done; assumed "
        "done on 2027-02-01."
    )


@pytest.mark.parametrize(
    "last, words",
    [
        ({"last_done_reading": 11_000.5}, "(at 11,000.5 hours)"),
        ({"last_done_reading": 0}, "(at 0 hours)"),
        (
            {
                "also": Usage(30, "starts"),
                "last_done_reading": {"hours": 11_000, "starts": 850},
            },
            "(at 11,000 hours and 850 starts)",
        ),
        ({"last_done": "2027-01-05", "last_done_reading": 9}, "(2027-01-05)"),
    ],
)
def test_an_overdue_note_says_when_it_was_last_done(last, words):
    usage = week_days(12_000)
    made = {"every": Usage(250, "hours"), **last}
    due = Task("oil", **made).due("2027-03-01", "2027-03-31", usage=usage)
    assert f", after it was last done {words}; assumed" in due.notes[0]
    visits = Strategy([Package("oil", **made)]).visits(
        "2027-03-01", "2027-03-31", usage=usage
    )
    assert f", after it was last done {words}; held" in visits.notes[-1]


# --------------------------------------------------- the forecast, a package


@pytest.mark.parametrize("lost", ["hours", "runs"])
def test_the_first_is_when_the_meter_gets_there(lost):
    usage = week_days(0, utilisation=0.8, lost=lost)
    due = Task("oil", every=SERVICE, resets=False).due(START, END, usage=usage)
    assert due.count > 5
    for k, moment in enumerate(due.moments):
        assert moment == usage.when(hours=50 + 250 * k).moment


def test_the_forecast_s_own_dues(compressor):
    due = compressor.due(SERVICE, end="2027-04-01")
    assert due.readings == (50.0, 300.0, 550.0)
    assert said(due.moments) == [
        "Fri 8 Jan 17:00",
        "Fri 12 Feb 17:00",
        "Fri 19 Mar 17:00",
    ]
    assert due.last_done_reading is None
    assert compressor.due(SERVICE, 0, end="2027-04-01").moments == due.moments
    assert compressor.due(SERVICE, 52, end="2027-04-01").readings == (
        302.0,
        552.0,
    )
    with pytest.raises(ValueError, match="last_done_reading must be a number"):
        compressor.due(Usage(250, "hours"))


def test_a_package_with_a_run_in(compressor):
    # The overhaul of 21 May covers the service due a week after it. The
    # service counts on from the start of that day (as at any visit on
    # another day than its own), at 990 h: next due at 1,240 h, the end of
    # the 124th working day.
    overhaul = Package(
        "overhaul",
        every=Usage(1_000, "hours"),
        last_done_reading=0,
        covers=["service"],
    )
    service = Package("service", every=SERVICE, window=(14, 14))
    found = Strategy([service, overhaul]).visits(
        START, "2027-06-30", usage=compressor
    )
    assert [
        (str(v.due), str(v.date), v.status) for v in found.visits["service"]
    ] == [
        ("2027-01-08", "2027-01-08", "held"),
        ("2027-02-12", "2027-02-12", "held"),
        ("2027-03-19", "2027-03-19", "held"),
        ("2027-04-23", "2027-04-23", "held"),
        ("2027-05-28", "2027-05-21", "covered"),
        ("2027-06-24", "2027-06-24", "held"),
    ]


def test_by_starts():
    # Two runs a day from 5 January: the 5th starts at 08:00 on the 7th.
    runs = Runs(
        [
            (f"2027-01-{d:02d} {a}", f"2027-01-{d:02d} {b}")
            for d in range(5, 25)
            for a, b in (("08:00", "10:00"), ("14:00", "15:00"))
        ]
    )
    usage = DutyPlan(runs).forecast(START, "2027-01-25")
    task = Task("contacts", every=Usage(20, "starts", first=5))
    due = task.due(START, "2027-01-24", usage=usage)
    assert said(due.moments) == ["Thu 7 Jan 08:00", "Sun 17 Jan 08:00"]


# --------------------------------------------------------- saved, and refused


def test_the_saved_form():
    assert SERVICE.to_dict() == {
        "kind": "usage",
        "amount": 250.0,
        "meter": "hours",
        "first": 50.0,
    }
    assert Usage.from_dict(json.loads(json.dumps(SERVICE.to_dict()))) == (
        SERVICE
    )
    # One without is saved as it was, and is not the same limit.
    assert "first" not in Usage(250, "hours").to_dict()
    assert Usage(250, "hours") != SERVICE
    for made in (
        Task("oil", every=SERVICE),
        Package("oil", every=INSPECTION, also=SERVICE),
    ):
        saved = json.loads(json.dumps(made.to_dict()))
        assert type(made).from_dict(saved) == made


@pytest.mark.parametrize("first", [0, -50, "50", True, float("inf")])
def test_a_first_reading_is_a_number_above_0(first):
    with pytest.raises(ValueError, match="first .* must be a number more"):
        Usage(250, "hours", first=first)


def test_refusals(compressor):
    # Never done, and no first reading: 0 is to be given.
    with pytest.raises(ValueError, match="0 where it never was"):
        Task("oil", every=Usage(250, "hours")).due(
            START, END, usage=compressor
        )
    # Done at 40 starts, and at how many hours?
    task = Task(
        "oil",
        every=SERVICE,
        also=Usage(30, "starts", first=5),
        last_done_reading={"starts": 40},
    )
    with pytest.raises(ValueError, match="give the reading of 'hours'"):
        task.due(START, END, usage=compressor)
    with pytest.raises(ValueError, match="leave it out"):
        Opportunity("shut", every=SERVICE)


def test_the_gap_to_a_limit_that_set_nothing_is_between_the_dates(compressor):
    # Due on the 6th at 00:00, and at 50 h on the 8th at 17:00: 2 days on.
    monthly = Recurrence.every(1, "months", "2027-01-06")
    due = Task("oil", every=SERVICE, also=monthly).due(
        START, END, usage=compressor
    )
    assert due.notes == (
        'The limit "first at 50 hours, then every 250" set none of the '
        "dates: when the task was first due (2027-01-06, by the other "
        "limit), it would not have been reached until 2027-01-08, 2 days "
        "later.",
    )
    for first, gap in ((30, "2027-01-06, later that day."), (31, "a day")):
        limit = Usage(250, "hours", first=first)
        due = Task("oil", every=limit, also=monthly).due(
            START, END, usage=compressor
        )
        assert gap in due.notes[0]
