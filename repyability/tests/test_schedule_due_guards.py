"""A task by use with visits, and the guards that keep ``Task.due`` from
searching for ever: a due on a visit's day, the same due twice, and an
interval too small for the reading."""

from datetime import date, datetime

import numpy as np
import pytest

from repyability.schedule import (
    DutyPlan,
    Rate,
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
    # 1e-7 h at 1e9 h moves the reading by a bit or two a due (some 2e8
    # dues in the forecast's 20 h): refused at once, not laid out to
    # Task.due's million.
    task = Task("s", every=Usage(1e-7, "hours"), last_done_reading=1e9)
    with pytest.raises(
        ValueError,
        match=r"Task 's' has an interval \(every=\).*under 2\*\*-40",
    ):
        task.due(
            "2027-03-03",
            "2027-03-20",
            usage=_forecast(lost, 0.9 if lost == "runs" else 1.0, 1e9),
        )


@pytest.mark.timeout(60)
@pytest.mark.parametrize("lost", ["hours", "runs"])
@pytest.mark.parametrize("resets", [True, False])
def test_an_interval_is_refused_below_2_40_of_the_reading(lost, resets):
    # The meter runs only before the period, at 1e9 h: an interval under
    # 2**-40 of it is refused, and one at it is taken (the meter does not
    # move in the period, so the task falls due once, overdue or not).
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
    for every in (1e-8, 1e9 * 2.0**-40 * (1 - 1e-12)):
        task = Task(
            "s",
            every=Usage(every, "hours"),
            last_done_reading=1e9,
            resets=resets,
        )
        with pytest.raises(ValueError, match="under 2"):
            task.due("2027-03-03", "2027-03-10", usage=usage)
    task = Task(
        "s",
        every=Usage(1e9 * 2.0**-40, "hours"),
        last_done_reading=1e9,
        resets=resets,
    )
    assert task.due("2027-03-03", "2027-03-10", usage=usage).count == 0


@pytest.mark.timeout(60)
def test_a_due_met_on_fixed_readings_is_not_met_again():
    # On fixed readings (resets=False), the meter read back at a due's own
    # moment (rounded to the microsecond) can fall short of its reading
    # (1023.6 read back as 1023.599999999938): counted on from the due's
    # index, the task goes on to the next, where it met the same due for
    # ever.
    usage = DutyPlan(
        Rate((5, 160), per="week"), time_zone="Europe/London"
    ).forecast(
        "2027-03-01",
        "2027-04-01",
        readings={"hours": 1000.0},
        read_at="2027-03-01",
    )
    task = Task(
        "s", every=Usage(0.01, "hours"), last_done_reading=1000, resets=False
    )
    due = task.due("2027-03-03", "2027-03-04", usage=usage)
    # (Overdue at the start, done then, and on 0.01 h a time from there.)
    steps = np.diff(due.readings)[1:]
    assert due.count > 100
    assert steps == pytest.approx(0.01, rel=1e-9)


@pytest.mark.timeout(60)
def test_two_limits_due_at_one_moment_are_both_met():
    # Hours and km move together (40 km an hour): every 0.05 h and every
    # 2 km fall due at the same moments. The date is set by "every", and
    # "also", its own due reached, goes on from it (where the km read back
    # there, 40943.99999999752 against 40944, gave it again for ever).
    usage = DutyPlan(
        Rate((5, 160), per="week"),
        time_zone="Europe/London",
        per_hour={"km": 40},
    ).forecast(
        "2027-03-01",
        "2027-04-01",
        readings={"hours": 1000.0, "km": 40000.0},
        read_at="2027-03-01",
    )
    task = Task(
        "s",
        every=Usage(0.05, "hours"),
        also=Usage(2.0, "km"),
        last_done_reading={"hours": 1000, "km": 40000},
        resets=False,
    )
    due = task.due("2027-03-03", "2027-03-04", usage=usage)
    assert len(set(due.moments)) == due.count > 100


@pytest.mark.timeout(60)
@pytest.mark.parametrize("reading, every", [(1e9, 7.3), (1e6, 0.007)])
def test_an_interval_a_few_hundred_last_bits_on_fixed_readings(reading, every):
    # 7.3 h at 1e9 h: an interval's index read back from a due's reading
    # falls short of it by more than the floor's slack, which gave the
    # same due again; counted on by its index, each is the next.
    usage = UsageForecast.calendar(
        "2027-03-01",
        "2027-03-10",
        readings={"hours": reading},
        read_at="2027-03-01",
    )
    task = Task(
        "s",
        every=Usage(every, "hours"),
        last_done_reading=reading,
        resets=False,
    )
    due = task.due("2027-03-01", "2027-03-02", usage=usage)
    expected = Task(
        "s", every=Usage(every, "hours"), last_done_reading=reading
    ).due("2027-03-01", "2027-03-02", usage=usage)
    assert due.count == expected.count == int(48 / every)
    assert due.readings == pytest.approx(expected.readings, rel=1e-15)


def _lost_runs(utilisation):
    runs = []
    for d in range(1, 31):
        runs += [
            (f"2027-03-{d:02d} 08:00", f"2027-03-{d:02d} 12:00"),
            (f"2027-03-{d:02d} 14:00", f"2027-03-{d:02d} 18:30"),
        ]
    return DutyPlan(Runs(runs, utilisation=utilisation), lost="runs").forecast(
        "2027-03-01",
        "2027-04-01",
        readings={"hours": 1000.0},
        read_at="2027-03-01",
    )


@pytest.mark.timeout(60)
@pytest.mark.parametrize("utilisation, count", [(1.0, 67), (0.3, 31)])
def test_lost_runs_on_fixed_readings_with_a_calendar_limit(utilisation, count):
    # A date set by the calendar limit carries no reading (it raised a
    # TypeError): the limit by use goes on from its own due, none skipped
    # (the expected reading at the date, at a utilisation under 1, can be
    # past dues not yet reached by the median rule).
    task = Task(
        "s",
        every=Usage(5, "hours"),
        also=Recurrence.every(2, "days", "2027-03-01"),
        last_done_reading=1000,
        resets=False,
    )
    due = task.due("2027-03-01", "2027-03-31", usage=_lost_runs(utilisation))
    assert due.count == count
    assert "also" in due.limits
    own = [r for k, r in zip(due.limits, due.readings) if k == "every"]
    assert own == pytest.approx(1000 + 5 * np.arange(1, len(own) + 1))


@pytest.mark.timeout(60)
def test_lost_runs_on_fixed_readings_with_two_limits_by_use():
    # Every 2 h and every 2.5 h, runs going ahead three times in ten: done
    # at 1005 h (the median moment, 3 March 14:30), where the expected
    # reading is 1006.45 h, the 1006 h due (its median 15:30) is still to
    # come.
    task = Task(
        "s",
        every=Usage(2, "hours"),
        also=Usage(2.5, "hours"),
        last_done_reading=1000,
        resets=False,
    )
    due = task.due("2027-03-01", "2027-03-25", usage=_lost_runs(0.3))
    assert due.count == 50
    own = [r for k, r in zip(due.limits, due.readings) if k == "every"]
    assert own == pytest.approx(1000 + 2 * np.arange(1, len(own) + 1))
    assert 1006.0 in due.readings


@pytest.mark.timeout(60)
def test_a_long_forecast_and_a_short_period():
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
def test_an_overdue_task_goes_on_from_the_reading(resets):
    # Last done at 0 h with the meter at 5e7 h: done at the start, overdue,
    # and on from the reading there, not from the last one done.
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
    assert due.readings[1] == pytest.approx(5e7 + 10)


@pytest.mark.timeout(60)
def test_an_overdue_task_on_lost_runs_starts_from_what_it_met():
    # Last done at 0 h with the meter at 1e6 h, every 1 h: done at the
    # start, overdue, and on from the most it had reached then (walking
    # every due between took some five minutes).
    usage = DutyPlan(
        Runs(
            [
                (f"2027-03-{d:02d} 08:00", f"2027-03-{d:02d} 12:00")
                for d in range(1, 31)
            ],
            utilisation=0.5,
        ),
        lost="runs",
    ).forecast(
        "2027-03-01",
        "2027-04-01",
        readings={"hours": 1e6},
        read_at="2027-03-01",
    )
    task = Task(
        "s", every=Usage(1, "hours"), last_done_reading=0, resets=False
    )
    due = task.due("2027-03-01", "2027-03-31", usage=usage)
    assert due.overdue
    assert due.readings[:3] == (1.0, 1e6 + 1, 1e6 + 2)
