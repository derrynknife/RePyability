"""Values for ever on a duty that runs unevenly (UC-87, UC-88): each failure
is discounted from when the plan's own runs bring it, not from when its
average pace would. The right answers are sums over the runs, written out
here from the plans' words."""

import math
import warnings
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pytest
import surpyval as surv

from repyability import NonRepairable
from repyability.schedule import (
    DutyPlan,
    Recurrence,
    Replaces,
    Roster,
    Shifts,
    Task,
    failures_by_period,
    task_value,
)

YEAR = 365.25
E, W = surv.Exponential.from_params, surv.Weibull.from_params
START, END = "2027-01-01", "2028-01-01"


def a_part(life):
    return NonRepairable(life, unplanned_cost=100.0)


def rostered(on, off, begins=8.0, lasts=12.0, days=130 * 365):
    """The runs of so many days on and off from the start: when each starts
    and how long it lasts, in days."""
    day = np.arange(days)
    day = day[day % (on + off) < on]
    return day + begins / 24, np.full(day.size, lasts / 24)


def even(runs, rate):
    """What one a day of running is worth, coming evenly."""
    starts, lasts = runs
    r = rate / YEAR
    return float(np.sum(np.exp(-r * starts) * -np.expm1(-r * lasts)) / r)


def for_ever(part, usage, discount, **more):
    return failures_by_period(
        part, usage, "year", discount=discount, for_ever=True, **more
    ).total


@pytest.mark.parametrize("discount", [0.01, 0.07, 0.2])
@pytest.mark.parametrize("on, off", [(28, 28), (14, 14), (5, 2)])
def test_a_constant_rate_on_a_roster(on, off, discount):
    usage = DutyPlan(Roster((on, off), START, "08:00", "20:00")).forecast(
        START, END
    )
    total = for_ever(a_part(E([1 / 2000])), usage, discount)
    rate = math.log1p(discount)
    # (At 1% a year the sum goes on for longer: closed over the cycles.)
    starts, lasts = rostered(on, off, days=on + off)
    cycle = -math.expm1(-rate * (on + off) / YEAR)
    right = 100 * 24 / 2000 * even((starts, lasts), rate) / cycle
    assert total["npv_for_ever"] == pytest.approx(right, rel=1e-5)
    off_by = abs(total["npv_for_ever"] - right)
    assert off_by <= total["npv_precision_for_ever"] + 1e-5 * right
    assert total["npv_precision_for_ever"] < 1e-3 * right
    assert total["eac_for_ever"] == pytest.approx(
        rate * total["npv_for_ever"], rel=1e-12
    )


def test_the_roster_that_was_off():
    """1 failure in 2,000 running hours, 4 weeks on and 4 off, at 19% a
    year: 636.40 at the average pace, and 634.09 on the roster."""
    usage = DutyPlan(Roster((28, 28), START, "08:00", "20:00")).forecast(
        START, END
    )
    total = for_ever(a_part(E([1 / 2000])), usage, 0.19)
    assert total["npv_for_ever"] == pytest.approx(634.09, abs=0.05)


def test_one_run_a_week():
    usage = DutyPlan(Shifts("Fri", "00:00", "00:00")).forecast(START, END)
    total = for_ever(a_part(E([1 / 2000])), usage, 0.19)
    # 1 January 2027 is a Friday.
    right = 100 * 24 / 2000 * even(rostered(1, 6, 0.0, 24.0), math.log(1.19))
    assert total["npv_for_ever"] == pytest.approx(right, rel=1e-6)


def test_a_night_shift_through_the_clock_changes():
    zone = ZoneInfo("Europe/London")
    plan = DutyPlan(Shifts("Sat", "22:00", "06:00"), time_zone="Europe/London")
    usage = plan.forecast(START, END)
    first = datetime(2027, 1, 1, tzinfo=zone)
    starts, lasts, day = [], [], date(2027, 1, 2)
    while day.year < 2150:
        a = datetime(day.year, day.month, day.day, 22, tzinfo=zone)
        after = day + timedelta(days=1)
        b = datetime(after.year, after.month, after.day, 6, tzinfo=zone)
        starts.append((a.timestamp() - first.timestamp()) / 86400)
        lasts.append((b.timestamp() - a.timestamp()) / 86400)
        day += timedelta(days=7)
    assert len(set(np.round(np.array(lasts) * 24))) == 3  # 7, 8 and 9 h
    runs = np.array(starts), np.array(lasts)
    total = for_ever(a_part(E([1 / 300])), usage, 0.2)
    right = 100 * 24 / 300 * even(runs, math.log(1.2))
    assert total["npv_for_ever"] == pytest.approx(right, rel=1e-5)


def summed(part, runs, rate, dates=(), pieces=24):
    """What the failures cost, each at its moment, of a part run to failure
    but for being replaced at the start of each of ``dates`` (days)."""
    starts, lasts = runs
    share = np.arange(pieces + 1) / pieces
    ran = np.r_[0.0, np.cumsum(lasts)[:-1]][:, None] + lasts[:, None] * share
    at = starts[:, None] + lasts[:, None] * share
    # When the part in each run was put in, on its own clock (hours).
    put_in = np.r_[0.0, dates][np.searchsorted(dates, starts, "right")]
    first = np.searchsorted(starts, put_in, "left")
    ages = 24 * (ran - ran[first, 0][:, None])
    grid = np.linspace(0.0, ages.max(), 300_001)
    after = np.r_[np.nextafter(0.0, 1.0), grid[1:]]
    by = np.asarray(part.failures(after).expected_failures)
    fails = np.diff(np.interp(ages, grid, by), axis=1)
    then = np.exp(-rate / YEAR * (at[:, 1:] + at[:, :-1]) / 2)
    return 100 * float(np.sum(fails * then))


@pytest.mark.parametrize(
    "life",
    [
        W([2000.0, 3.0]),
        W([357.0, 8.0]),  # its failures keep to the roster's own beat
        W([600.0, 2.0], f0=0.2),
        W([900.0, 2.0], lfp_p=0.6),
        W([20.0, 1.5]),
        surv.LogNormal.from_params([7.0, 0.9]),
    ],
    ids=["wears", "in step", "dead on arrival", "never fails", "short", "ln"],
)
def test_lives_of_every_kind_on_a_roster(life):
    part, rate = a_part(life), math.log(1.19)
    usage = DutyPlan(Roster((28, 28), START, "08:00", "20:00")).forecast(
        START, END
    )
    total = for_ever(part, usage, 0.19)
    right = summed(part, rostered(28, 28), rate)
    # (Those dead on arrival at the start fail at the first moment.)
    just = 1e-9
    right += 100 * float(np.ravel(part.failures(just).expected_failures)[0])
    assert total["npv_for_ever"] == pytest.approx(right, rel=2e-4)


@pytest.mark.parametrize("shape", [1.5, 6.0])
def test_replaced_in_step_with_the_roster(shape):
    """Replaced at the start of every eighth week, as the four weeks on
    begin: its failures all come late in them."""
    part, rate = a_part(W([400.0, shape])), math.log(1.19)
    usage = DutyPlan(Roster((28, 28), START, "08:00", "20:00")).forecast(
        START, END
    )
    change = Task(
        "change", every=Recurrence.every(56, "days", "2027-02-26"), cost=1.0
    )
    total = task_value(
        change, Replaces(part), usage, discount=0.19, for_ever=True
    ).total
    dates = np.arange(56, 130 * 365, 56)
    right = summed(part, rostered(28, 28), rate, dates)
    right += float(np.sum(np.exp(-rate / YEAR * dates)))
    without = summed(part, rostered(28, 28), rate)
    assert total["with_task_for_ever"] == pytest.approx(right, rel=5e-4)
    assert total["without_task_for_ever"] == pytest.approx(without, rel=5e-4)


def test_the_unit_of_the_life_changes_nothing():
    usage = DutyPlan(Roster((14, 14), START, "08:00", "20:00")).forecast(
        START, END
    )
    hours = for_ever(a_part(W([1200.0, 2.0])), usage, 0.19, unit="hours")
    days = for_ever(a_part(W([50.0, 2.0])), usage, 0.19, unit="days")
    for name in ("npv_beyond", "npv_for_ever", "eac_for_ever"):
        assert days[name] == pytest.approx(hours[name], rel=1e-9)


def test_a_plan_that_never_quite_repeats_says_how_far_it_may_be_out():
    # Half a year on and half off by the day, and a fortnight's shut each
    # July: the two come round together after 1,120 years.
    shut = (Recurrence.yearly(month=7, day=1), "00:00", 14 * 24)
    plan = DutyPlan(
        Roster((200, 200), START, "08:00", "20:00"), outages=[shut]
    )
    part = a_part(E([1 / 2000]))
    with pytest.warns(UserWarning, match="taken to repeat") as said:
        total = for_ever(part, plan.forecast(START, END), 0.03)
    assert said[0].filename == __file__
    assert total["npv_precision_for_ever"] > 1e-3 * total["npv_for_ever"]
    # The roster alone repeats, and is right.
    plan = DutyPlan(Roster((200, 200), START, "08:00", "20:00"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        total = for_ever(part, plan.forecast(START, END), 0.03)
    rate = math.log(1.03)
    cycle = -math.expm1(-rate * 400 / YEAR)
    right = 1.2 * even(rostered(200, 200, days=400), rate) / cycle
    assert total["npv_for_ever"] == pytest.approx(right, rel=1e-4)
