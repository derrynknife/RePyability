"""A task by use with visits, and the guards that keep ``Task.due`` from
searching for ever: a due on a visit's day, the same due twice, and an
interval too small for the reading."""

from datetime import date, datetime

import pytest

from repyability.schedule import DutyPlan, Recurrence, Runs, Task, Usage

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


def test_an_interval_too_small_to_move_the_reading_is_refused():
    # Where the count of dues fits (a reading just short of the next), an
    # interval that cannot move it is refused rather than met for ever.
    from repyability.schedule._usage import _BoundUsage

    bound = _BoundUsage.__new__(_BoundUsage)
    bound.amount, bound.meter = 1e-8, "hours"
    with pytest.raises(ValueError, match="does not move a reading"):
        bound._on(1e9)
