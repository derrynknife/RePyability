"""A task or package with several limits, each meter with its own last
reading (UC-100 of ``repyability/schedule/README.md``): the hand-worked
dates, the saved forms and the refusals. ``test_schedule_walked.py`` checks
random ones against the duty walked a minute at a time."""

import json

import pytest

from repyability.schedule import (
    DutyPlan,
    Package,
    Recurrence,
    Shifts,
    Strategy,
    Task,
    Usage,
)

HOURS, STARTS = Usage(250, "hours"), Usage(30, "starts")


@pytest.fixture(scope="module")
def compressor():
    """Monday to Friday, 07:00 to 17:00, from Friday 1 January 2027."""
    return DutyPlan(Shifts("Mon-Fri", "07:00", "17:00")).forecast(
        "2027-01-01",
        "2028-01-01",
        readings={"hours": 12_000, "starts": 950},
    )


@pytest.fixture(scope="module")
def generator():
    """Every Monday at 10:00, for half an hour."""
    return DutyPlan(Shifts("Mon", "10:00", "10:30")).forecast(
        "2027-01-01", "2029-01-01", readings={"hours": 325, "starts": 431}
    )


def said(moments):
    return [f"{m:%a} {m.day} {m:%b %Y %H:%M}" for m in moments]


# ---------------------------------------------------------------- hand-worked


def test_hours_or_starts_each_from_its_own_reading(compressor):
    oil = Task(
        "oil",
        every=HOURS,
        also=STARTS,
        last_done_reading={"hours": 11_990, "starts": 922},
    )
    due = oil.due("2027-01-01", "2027-03-31", usage=compressor)
    # Start 952 is the second run; 12,260 h the end of the 25th day from
    # then, before start 982; then 12,510 h.
    assert said(due.moments) == [
        "Mon 4 Jan 2027 07:00",
        "Fri 5 Feb 2027 17:00",
        "Fri 12 Mar 2027 17:00",
    ]
    assert due.limits == ("also", "every", "every")
    assert due.readings == pytest.approx((952.0, 12_260.0, 12_510.0))
    assert not due.overdue


def test_the_reading_at_the_date_it_was_last_done(compressor):
    # Done on Monday 1 March 2027 (its start: 41 days run since 1 January),
    # by its date alone, or with the hours read and the starts looked up.
    by_date = Task("oil", every=HOURS, also=STARTS, last_done="2027-03-01")
    mixed = Task(
        "oil",
        every=HOURS,
        also=STARTS,
        last_done="2027-03-01",
        last_done_reading={"hours": 12_410},
    )
    both = Task(
        "oil",
        every=HOURS,
        also=STARTS,
        last_done_reading={"hours": 12_410, "starts": 991},
    )
    found = [
        task.due("2027-03-01", "2027-06-30", usage=compressor).moments
        for task in (by_date, mixed, both)
    ]
    assert found[0] == found[1] == found[2]
    assert said(found[0])[0] == "Fri 2 Apr 2027 17:00"  # 12,660 h


def test_new_equipment_reads_0_on_every_meter():
    usage = DutyPlan(Shifts("Mon-Fri", "07:00", "17:00")).forecast(
        "2027-01-01", "2027-12-31", readings={"hours": 0, "starts": 0}
    )
    one = Task("oil", every=HOURS, also=STARTS, last_done_reading=0)
    each = Task(
        "oil",
        every=HOURS,
        also=STARTS,
        last_done_reading={"hours": 0, "starts": 0},
    )
    a = one.due("2027-01-01", "2027-06-30", usage=usage)
    assert a.moments == each.due("2027-01-01", "2027-06-30", usage).moments
    assert said(a.moments)[0] == "Thu 4 Feb 2027 17:00"  # 250 h, 25 days


def test_hours_starts_or_months_whichever_comes_first(generator):
    oil = Task(
        "oil",
        every=Usage(250, "hours"),
        also=[
            Usage(50, "starts"),
            Recurrence.every(12, "months", "2026-06-14"),
        ],
        last_done="2026-06-14",
        last_done_reading={"hours": 310, "starts": 402},
    )
    due = oil.due("2027-01-01", "2028-12-31", usage=generator)
    assert said(due.moments) == [
        "Mon 24 May 2027 10:00",  # start 452
        "Mon 8 May 2028 10:00",  # start 502
    ]
    assert due.limits == ("also", "also")
    assert due.notes == (
        'The limit "every 250 hours" set none of the dates: when the task '
        "was first due (2027-05-24, by another limit), it would not have "
        "been reached within the forecast.",
        'The limit "every 12 months from 14 Jun 2026" set none of the '
        "dates: when the task was first due (2027-05-24, by another "
        "limit), it would not have been reached until 2027-06-14, 21 days "
        "later.",
    )
    # Every 11 months, the date comes first: 14 May, then 14 April.
    sooner = Task(
        "oil",
        every=Usage(250, "hours"),
        also=[
            Usage(50, "starts"),
            Recurrence.every(11, "months", "2026-06-14"),
        ],
        last_done="2026-06-14",
        last_done_reading={"hours": 310, "starts": 402},
    ).due("2027-01-01", "2028-12-31", usage=generator)
    assert [str(d) for d in sooner.dates] == [
        "2027-05-14",
        "2028-04-14",
    ]
    assert sooner.limits == ("also 2", "also 2")


def test_a_package_takes_the_same(compressor):
    limits = dict(
        every=HOURS,
        also=[STARTS, Recurrence.every(2, "months", "2026-12-20")],
        last_done="2026-12-20",
        last_done_reading={"hours": 11_990, "starts": 922},
    )
    task = Task("Oil", **limits)
    package = Package("Oil", **limits)
    due = task.due("2027-01-01", "2027-12-31", usage=compressor)
    plan = Strategy([package]).visits("2027-01-01", "2027-12-31", compressor)
    visits = plan.visits["Oil"]
    assert [v.due for v in visits] == list(due.dates)
    assert [v.limit for v in visits] == list(due.limits)
    assert [v.reading for v in visits] == list(due.readings)
    assert set(due.limits) == {"also", "every"}
    assert (
        "'Oil': the limit \"every 2 months from 20 Dec 2026\" set none of "
        "its due dates in the period."
    ) in plan.notes
    assert package.describe().startswith(
        "Oil: every 250 hours, every 30 starts, or every 2 months from 20 "
        "Dec 2026, whichever comes first; "
    )


def test_a_package_whose_limits_reset_and_keep():
    package = Package(
        "Round",
        every=Recurrence.every(10, "days", "2027-01-04"),
        also=[
            Recurrence.monthly(day=1),
            Recurrence.monthly(weekday="Fri", nth=2),
        ],
    )
    plan = Strategy([package]).visits("2027-01-01", "2027-02-28")
    # From Friday 1 January (the month's first): 4 January is its own first,
    # then 10 days on from each visit, or the pattern's date first.
    assert [(str(v.due), v.limit) for v in plan.visits["Round"]] == [
        ("2027-01-01", "also"),
        ("2027-01-08", "also 2"),
        ("2027-01-18", "every"),
        ("2027-01-28", "every"),
        ("2027-02-01", "also"),
        ("2027-02-11", "every"),
        ("2027-02-12", "also 2"),
        ("2027-02-22", "every"),
    ]
    assert (
        "'Round': its clock counts again from each visit by its resetting "
        "limits, and keeps the others' dates."
    ) in plan.notes


# ------------------------------------------------------- as one, and saved


def test_a_list_of_one_or_two_is_every_and_also(compressor):
    readings = {"hours": 11_990, "starts": 922}
    one = Task("t", every=HOURS, last_done_reading=11_990)
    for also in ([], (), None):
        task = Task("t", every=HOURS, also=also, last_done_reading=11_990)
        assert task == one and task.also is None
        assert "also" not in task.to_dict()
    two = Task("t", every=HOURS, also=STARTS, last_done_reading=readings)
    listed = Task("t", every=HOURS, also=[STARTS], last_done_reading=readings)
    assert listed == two and listed.also == STARTS
    # (Saved as it was: one limit, not a list.)
    assert two.to_dict()["also"] == {
        "kind": "usage",
        "amount": 30.0,
        "meter": "starts",
    }
    assert two.describe() == (
        "t: every 250 hours, or every 30 starts, whichever comes first"
    )


@pytest.mark.parametrize("kind", [Task, Package])
def test_saved_and_read_back(kind):
    made = kind(
        "t",
        every=HOURS,
        also=[STARTS, Recurrence.monthly(day=1), Usage(9, "starts")],
        last_done_reading={"hours": 11_990, "starts": 922},
    )
    data = json.loads(json.dumps(made.to_dict()))
    assert [limit["kind"] for limit in data["also"]] == [
        "usage",
        "recurrence",
        "usage",
    ]
    assert data["last_done_reading"] == {"hours": 11_990.0, "starts": 922.0}
    back = kind.from_dict(data)
    assert back == made and hash(back) == hash(made)
    assert back != kind(
        "t",
        every=HOURS,
        also=[STARTS, Recurrence.monthly(day=1), Usage(9, "starts")],
        last_done_reading={"hours": 11_990, "starts": 921},
    )


# ---------------------------------------------------------------- refusals


@pytest.mark.parametrize("kind", [Task, Package])
def test_one_reading_for_two_meters_is_refused(kind):
    # It was taken for both: 922 starts read as 11,990, and the starts,
    # which come first, left out with no word.
    with pytest.raises(
        ValueError,
        match=(
            r"'oil' goes by more than one meter \('hours', 'starts'\), and "
            r"last_done_reading=11990 is one reading: give each meter's, "
            r"last_done_reading=\{'hours': \.\.\., 'starts': \.\.\.\}, or "
            r"last_done="
        ),
    ):
        kind("oil", every=HOURS, also=STARTS, last_done_reading=11_990)


def test_readings_that_are_missing_or_of_no_limit(compressor):
    with pytest.raises(
        ValueError, match="gives 'km', which no limit of 'oil'"
    ):
        Task("oil", every=HOURS, last_done_reading={"hours": 1, "km": 2})
    with pytest.raises(ValueError, match=r"\(they go by the calendar\)"):
        Task("x", every=Recurrence.weekly("Mon"), last_done_reading={"h": 1})
    with pytest.raises(ValueError, match=r"last_done_reading\['starts'\]"):
        Task(
            "oil",
            every=HOURS,
            also=STARTS,
            last_done_reading={"hours": 1, "starts": -1},
        )
    task = Task(
        "oil", every=HOURS, also=STARTS, last_done_reading={"hours": 11_990}
    )
    with pytest.raises(
        ValueError,
        match="give the reading of 'starts' when it was last done too",
    ):
        task.due("2027-01-01", "2027-02-01", usage=compressor)
    with pytest.raises(ValueError, match="give last_done_reading="):
        Task("oil", every=HOURS).due(
            "2027-01-01", "2027-02-01", usage=compressor
        )


def test_a_limit_that_is_none_names_itself():
    with pytest.raises(TypeError, match="also 2 must be a Recurrence"):
        Task("t", every=HOURS, also=[STARTS, "weekly"])
    with pytest.raises(TypeError, match="also must be a Recurrence"):
        Task("t", every=HOURS, also=[None])
