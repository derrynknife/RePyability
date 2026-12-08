"""A task by use with visits, and the guards that keep ``Task.due`` from
searching for ever: a due on a visit's day, the same due twice, and an
interval too small for the reading."""

from datetime import date, datetime

import pytest

from repyability.schedule import (
    DutyPlan,
    Recurrence,
    Runs,
    Task,
    Usage,
    UsageForecast,
)

RUNS = [
    ("2027-03-01 03:00", "2027-03-01 09:00"),
    ("2027-03-02 11:00", "2027-03-02 14:00"),
    ("2027-03-03 13:00", "2027-03-04 00:00"),
]


def _forecast(lost="hours", utilisation=1.0, reading=100.0):
    plan = DutyPlan(Runs(RUNS, utilisation=utilisation), lost=lost)
    return plan.forecast(
        "2027-03-03",
        "2027-03-20",
        readings={"hours": reading},
        read_at="2027-03-01 01:00",
    )


@pytest.mark.timeout(60)
@pytest.mark.parametrize("lost", ["hours", "runs"])
def test_a_due_on_a_visit_s_day_is_done_when_due(lost):
    # 110 h falls on Wednesday 3 March at 14:00 (6 h and 3 h run
    # before), a visit's day (visits every 2 days from then): done then,
    # as with no visits, not at that day's midnight, before it (which met
    # the same due for ever). 120 h falls on Thursday 4 March at 00:00 and
    # waits for Friday's visit.
    task = Task(
        "s",
        every=Usage(10, "hours"),
        last_done_reading=100,
        resets=True,
        visits=Recurrence.every(2, "days", "2027-03-03"),
    )
    due = task.due("2027-03-03", "2027-03-20", usage=_forecast(lost))
    assert due.readings == (110.0, 120.0)
    assert due.moments[0] == datetime(2027, 3, 3, 14)
    assert due.done == (date(2027, 3, 3), date(2027, 3, 5))
    plain = Task("s", every=Usage(10, "hours"), last_done_reading=100).due(
        "2027-03-03", "2027-03-20", usage=_forecast(lost)
    )
    assert plain.moments[0] == due.moments[0]


def test_the_same_due_twice_is_refused(monkeypatch):
    # A limit that gives back the due it was given would give it for
    # ever: refused at once, saying so.
    from repyability.schedule import _usage as usage_module

    monkeypatch.setattr(
        usage_module._BoundUsage, "after", lambda self, done, due: due
    )
    task = Task("s", every=Usage(10, "hours"), last_done_reading=100)
    with pytest.raises(RuntimeError, match="twice"):
        task.due("2027-03-03", "2027-03-20", usage=_forecast())


@pytest.mark.timeout(60)
@pytest.mark.parametrize("lost", ["hours", "runs"])
def test_an_interval_of_a_few_last_bits_is_refused_at_once(lost):
    # 1e-7 h at 1e9 h moves the reading by a bit or two a due: some 2e8
    # dues in the forecast's 20 h, more than Task.due lays out.
    task = Task("s", every=Usage(1e-7, "hours"), last_done_reading=1e9)
    with pytest.raises(ValueError, match="more than 1,000,000"):
        task.due(
            "2027-03-03",
            "2027-03-20",
            usage=_forecast(lost, 0.9 if lost == "runs" else 1.0, 1e9),
        )


@pytest.mark.timeout(60)
@pytest.mark.parametrize("lost", ["hours", "runs"])
@pytest.mark.parametrize("resets", [True, False])
def test_an_interval_too_small_to_move_the_reading_is_refused(lost, resets):
    # The meter runs only before the period, so the count of its dues
    # fits; an interval that cannot move a reading of 1e9 h is then
    # refused rather than met for ever.
    plan = DutyPlan(
        Runs(
            [("2027-02-01 00:00", "2027-02-01 01:00")],
            utilisation=0.9 if lost == "runs" else 1.0,
        ),
        lost=lost,
    )
    usage = plan.forecast(
        "2027-03-03",
        "2027-03-10",
        readings={"hours": 1e9},
        read_at="2027-03-01",
    )
    task = Task(
        "s", every=Usage(1e-8, "hours"), last_done_reading=1e9, resets=resets
    )
    with pytest.raises(ValueError, match="does not move a reading"):
        task.due("2027-03-03", "2027-03-10", usage=usage)


@pytest.mark.timeout(60)
def test_the_count_is_of_the_period_not_the_forecast():
    # A forecast of 120 years, of which 9 days are asked for.
    usage = UsageForecast.calendar(
        "2027-01-01",
        "2147-01-01",
        readings={"hours": 0.0},
        read_at="2027-01-01",
    )
    task = Task("s", every=Usage(1.0, "hours"), last_done_reading=0)
    assert task.due("2027-01-01", "2027-01-10", usage=usage).count == 239


@pytest.mark.timeout(60)
@pytest.mark.parametrize("resets", [True, False])
def test_the_count_starts_from_the_reading_when_overdue(resets):
    # Last done at 0 h with the meter at 5e7 h: the dues are counted from
    # the reading, not from the last one done.
    usage = UsageForecast.calendar(
        "2027-01-01",
        "2027-02-01",
        readings={"hours": 5e7},
        read_at="2027-01-01",
    )
    task = Task(
        "s", every=Usage(10.0, "hours"), last_done_reading=0, resets=resets
    )
    due = task.due("2027-01-01", "2027-01-31", usage=usage)
    assert due.count == 75
    assert due.overdue
