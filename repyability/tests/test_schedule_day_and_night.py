"""Runs that go on day and night through the days given: two pumps that
take turns, and a line that stops for the weekend (UC-102 of
``repyability/schedule/README.md``)."""

import json
from datetime import datetime, timedelta

import pytest
import surpyval as surv

from repyability import NonRepairable
from repyability.schedule import (
    Continuous,
    DutyPlan,
    Rate,
    Replaces,
    Roster,
    Runs,
    Shifts,
    Task,
    Usage,
    task_value,
)

YEAR = ("2027-01-01", "2028-01-01")
A = Roster((7, 7), "2027-01-04", "08:00", "08:00")
B = Roster((7, 7), "2027-01-11", "08:00", "08:00")


def turns(first, count=30, every=14, days=7):
    """The turns written out: ``days`` on from ``first``, every
    ``every``."""
    first = datetime.fromisoformat(first)
    starts = [first + timedelta(days=every * k) for k in range(count)]
    return Runs([(on, on + timedelta(days=days)) for on in starts])


# ------------------------------------------------ UC-102 by hand


def test_two_pumps_that_take_turns():
    a = DutyPlan(A).forecast(*YEAR, readings={"hours": 12_000})
    b = DutyPlan(B).forecast(*YEAR, readings={"hours": 9_000})
    service = Task("s", every=Usage(1000, "hours"), last_done_reading=11_500)
    # 500 h on: two turns (336 h), then 164 h into the third, which starts
    # on 1 February at 08:00; 1,500 h on: eight, then 156 h into the ninth.
    due = service.due("2027-01-01", "2027-06-30", usage=a)
    assert [str(m) for m in due.moments] == [
        "2027-02-08 04:00:00",
        "2027-05-02 20:00:00",
    ]
    # B is in a turn on 1 January, for 80 h to the 4th. 900 h on: that,
    # four turns, and 148 h into the one from 8 March; 1,900 h on: ten,
    # and 140 h into the one from 31 May.
    service = Task("s", every=Usage(1000, "hours"), last_done_reading=8_900)
    due = service.due("2027-01-01", "2027-06-30", usage=b)
    assert [str(m) for m in due.moments] == [
        "2027-03-14 12:00:00",
        "2027-06-06 04:00:00",
    ]
    # Between them they run all the time, and each turn is one start.
    for day in range(365):
        when = datetime(2027, 1, 1) + timedelta(days=day, hours=5)
        run = a.at(when)["hours"] + b.at(when)["hours"] - 21_000
        assert run == 24 * day + 5
    assert a.at("2028-01-01")["starts"] == b.at("2028-01-01")["starts"] == 26
    # The stop a service due in a turn waits for is the turn's end.
    crossing = a.when(hours=12_500)
    assert str(crossing.moment) == "2027-02-08 04:00:00"
    assert str(crossing.last_stop_before) == "2027-01-25 08:00:00"
    assert str(crossing.next_stop_after) == "2027-02-08 08:00:00"


def test_a_line_that_stops_for_the_weekend():
    # Monday 06:00 to Saturday 06:00: 120 h and one start a week.
    line = Shifts("Mon-Fri", "06:00", "06:00")
    assert line.hours_a_week == 120.0
    f = DutyPlan(line).forecast("2027-01-04", "2027-02-01")
    assert f.at("2027-02-01") == {"hours": 480.0, "starts": 4.0}
    assert str(f.when(hours=121).moment) == "2027-01-11 07:00:00"
    # To Friday 22:00: the last day's shift goes on from the day before's
    # 24 hours, so the week is one run of 112 h.
    short = Shifts([("Mon-Thu", "06:00", "06:00"), ("Fri", "06:00", "22:00")])
    assert short.hours_a_week == 112.0
    f = DutyPlan(short).forecast("2027-01-04", "2027-02-01")
    assert f.at("2027-02-01") == {"hours": 448.0, "starts": 4.0}
    stop = f.when(hours=1).next_stop_after
    assert str(stop) == "2027-01-08 22:00:00"
    # Two shifts that meet are still two runs, each with its start.
    shifts = [("Mon", "06:00", "14:00"), ("Mon", "14:00", "22:00")]
    f = DutyPlan(Shifts(shifts)).forecast("2027-01-04", "2027-01-11")
    assert f.at("2027-01-11") == {"hours": 16.0, "starts": 2.0}


# -------------------------------------- against the runs written out


@pytest.mark.parametrize("zone", [None, "Australia/Sydney"])
def test_it_is_its_turns_written_out(zone):
    """Hours, starts and stops at every hour of the year, with an outage
    in a turn; at a site whose clocks change, from local 08:00 to 08:00."""
    kw = {
        "time_zone": zone,
        "outages": [("2027-05-14 10:00", "2027-05-15 12:00")],
    }
    one = DutyPlan(A, **kw).forecast(*YEAR)
    other = DutyPlan(turns("2027-01-04 08:00"), **kw).forecast(*YEAR)
    when = datetime(2027, 1, 1)
    while when < datetime(2027, 12, 31):
        assert one.at(when) == other.at(when)
        when += timedelta(hours=7)
    for reading in range(100, 4300, 100):
        x, y = one.when(hours=reading), other.when(hours=reading)
        assert (x.moment, x.last_stop_before, x.next_stop_after) == (
            y.moment,
            y.last_stop_before,
            y.next_stop_after,
        )
    if zone:
        # The turns the clocks go back and forward in: 4 April, 3 October.
        for first, hours in (("2027-03-29", 169.0), ("2027-09-27", 167.0)):
            on = datetime.fromisoformat(f"{first} 08:00")
            off = on + timedelta(days=7)
            assert one.at(off)["hours"] - one.at(on)["hours"] == hours


@pytest.mark.parametrize(
    "start",
    [
        "2027-01-04 08:00",  # as a turn starts
        "2027-01-06 08:00",  # in a turn, as a day of it does
        "2027-01-06 15:30",  # in a turn
        "2027-01-11 08:00",  # as a turn ends
        "2027-01-15 00:00",  # between turns
    ],
)
def test_a_forecast_that_starts_in_a_turn(start):
    # The starts are counted from the reading: a start as it is taken is in
    # it already.
    zero = {"hours": 0, "starts": 0}
    for read_at, starts in ((start, 0), ("2027-01-01", 1)):
        f, written = (
            DutyPlan(part).forecast(start, "2027-01-17", zero, read_at)
            for part in (A, turns("2027-01-04 08:00"))
        )
        assert f.at("2027-01-17") == written.at("2027-01-17")
        assert f.at("2027-01-17")["starts"] == starts


@pytest.mark.parametrize(
    "part, reading, stop",
    [
        (A, 10, "2027-01-11 08:00:00"),
        (Shifts("Mon-Sat", "08:00", "08:00"), 10, "2027-01-10 08:00:00"),
        # 22 h to Monday at 07:00, then the week's run from 08:00.
        (
            Shifts([("Mon-Sat", "08:00", "08:00"), ("Sun", "08:00", "07:00")]),
            30,
            "2027-01-11 07:00:00",
        ),
    ],
)
def test_a_forecast_that_ends_in_a_turn_knows_its_stop(part, reading, stop):
    f = DutyPlan(part).forecast("2027-01-03 09:00", "2027-01-04 20:00")
    assert str(f.when(hours=reading).next_stop_after) == stop


@pytest.mark.parametrize("until, hours", [("08:00", 24), ("20:00", 36)])
def test_a_part_on_top_of_a_turn(until, hours):
    # Off but for an hour from Wednesday 08:00 to Thursday, by a part on
    # top of the plan. The turn goes on after it, with no start of its own
    # there: not at 20:00, nor at 08:00, when a day of it starts.
    hour = Runs(
        [("2027-01-06 10:00", "2027-01-06 11:00")],
        from_="2027-01-06 08:00",
        until=f"2027-01-07 {until}",
    )
    plan = DutyPlan(background=A, specific=[hour])
    f = plan.forecast("2027-01-04", "2027-01-18")
    assert f.at("2027-01-18") == {"hours": 168 - hours + 1.0, "starts": 2.0}


def test_a_season_counts_each_24_hours_by_the_day_they_start():
    # On from 27 September to 4 October and from 11 to 18 October.
    f = DutyPlan(A, season="Oct").forecast("2027-09-20", "2027-12-31")
    assert f.when(hours=0.5).moment == datetime(2027, 10, 1, 8, 30)
    assert f.at("2027-10-11")["hours"] == 72.0
    # The turn from 25 October runs to 08:00 on 1 November.
    assert f.at("2027-12-31") == {"hours": 72 + 168 + 168.0, "starts": 3.0}
    assert f.when(hours=400).next_stop_after == datetime(2027, 11, 1, 8)


def test_whole_turns_lost_by_chance():
    # Each turn goes ahead with a chance of a half: the 169th hour comes
    # an hour into the second turn to go ahead, whose number has the
    # percentiles 2 (a quarter), 3 (a half: its median) and 8 (0.965).
    plan = DutyPlan(A, utilisation=0.5, lost="runs")
    crossing = plan.forecast(*YEAR).when(hours=169)
    first = datetime(2027, 1, 4, 9)
    assert [
        (t - first) / timedelta(days=14)
        for t in (crossing.earliest, crossing.moment, crossing.latest)
    ] == [1, 2, 7]


# ------------------------------------------------------------- the rest


def test_in_words_and_saved():
    assert A.describe() == "7 on, 7 off, day and night from 08:00"
    line = Shifts([("Mon-Thu", "06:00", "06:00"), ("Fri", "06:00", "22:00")])
    assert line.describe() == (
        "Mon-Thu day and night from 06:00 and Fri 06:00-22:00"
    )
    for part in (A, line):
        again = type(part).from_dict(json.loads(json.dumps(part.to_dict())))
        assert again == part
    sundays = Shifts("Sun", "09:00", "09:00", from_="2027-02-01")
    plan = DutyPlan(background=A, specific=[sundays])
    assert DutyPlan.from_dict(json.loads(json.dumps(plan.to_dict()))) == plan


def test_day_and_night_every_day_is_all_the_time():
    for days in (
        [("Mon-Sun", "06:00", "06:00")],
        [("Mon-Fri", "06:00", "06:00"), ("Sat, Sun", "06:00", "06:00")],
    ):
        with pytest.raises(ValueError, match=r"use Continuous\(\)"):
            Shifts(days)
    # Six days and a shift on the seventh is a run a week.
    most = [("Mon-Sat", "06:00", "06:00"), ("Sun", "06:00", "05:00")]
    f = DutyPlan(Shifts(most)).forecast("2027-01-04", "2027-02-01")
    assert f.at("2027-02-01") == {"hours": 4 * 167.0, "starts": 4.0}
    # 24 hours may not run into another shift.
    with pytest.raises(ValueError, match="overlap"):
        Shifts([("Mon", "06:00", "06:00"), ("Tue", "05:00", "07:00")])


def test_beside_the_other_parts():
    # All the time to March, then in turns, with a rate of its own on top.
    plan = DutyPlan(
        Continuous(until="2027-03-01"),
        Roster((7, 7), "2027-03-01", "00:00", "00:00", from_="2027-03-01"),
        Rate(10, per="week", meter="km"),
    )
    f = plan.forecast("2027-01-01", "2027-03-29")
    assert f.at("2027-03-29")["hours"] == (59 + 14) * 24.0
    # Turns from 1 and 15 March, and the one that starts just then.
    assert f.by_period("month").usage["starts"] == (0.0, 0.0, 2.0)
    assert f.at("2027-03-29")["starts"] == 3.0


def test_a_task_due_in_the_second_of_an_hour_that_comes_twice():
    # Running without a stop from 6 Nov 2027: 24 h to midnight, and the
    # clocks in Havana go back from 1:00 to 0:00, so 25.5 h are run at the
    # second 0:30, and 24.5 h at the first.
    plan = DutyPlan(Continuous(), time_zone="America/Havana")
    usage = plan.forecast("2027-11-06", "2027-11-09", readings={"hours": 0.0})
    part = NonRepairable(
        surv.Weibull.from_params([100.0, 2.0]), unplanned_cost=900.0
    )
    for hours in 24.5, 25.5:
        task = Task(
            "new part",
            every=Usage(hours, "hours"),
            last_done_reading=0.0,
            cost=100.0,
        )
        value = task_value(task, Replaces(part), usage)
        assert value.model_times[0] == pytest.approx(hours)
    second = datetime(2027, 11, 7, 0, 30, fold=1)
    assert usage.model_time(second) == pytest.approx(25.5)
