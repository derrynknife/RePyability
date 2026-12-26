"""Financial years and quarters as periods (``year_start=``).

The worked examples are UC-78's in ``repyability/schedule/README.md``:
UC-31's tasks, UC-38's wear ring and UC-39's pump, by a financial year
from 1 July, each checked against the hand count in the comments.
"""

import math
from datetime import date, timedelta

import numpy as np
import pytest
import surpyval as surv

from repyability import NonRepairable, RepairableRBD
from repyability.schedule import (
    DutyPlan,
    Recurrence,
    Replaces,
    Shifts,
    Task,
    UsageForecast,
    events_by_period,
    failures_by_period,
    task_value,
    work_by_period,
)

INSPECT = Task(
    "inspect", every=Recurrence.weekly("Mon"), duration=1.5, cost=120.0
)
SERVICE = Task(
    "service",
    every=Recurrence.every(3, "months", "2026-12-20"),
    duration=4.0,
    cost=480.0,
)
OVERHAUL = Task(
    "overhaul",
    every=Recurrence.yearly(month=11, weekday="Tuesday", nth=1),
    duration=40.0,
)
TASKS = [INSPECT, SERVICE, OVERHAUL]


@pytest.fixture
def pump():
    """UC-32's pump: Mon-Fri 06:00-22:00 from Monday 16 Nov 2026 to 1 Dec
    2027."""
    plan = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"))
    return plan.forecast(
        "2026-11-16", "2027-12-01", readings={"hours": 12_340}
    )


@pytest.fixture
def ring():
    return NonRepairable(
        surv.Weibull.from_params([9000.0, 2.5]), unplanned_cost=4800.0
    )


def _mondays(first: date, last: date) -> int:
    return sum(
        (first + timedelta(days=k)).weekday() == 0
        for k in range((last - first).days + 1)
    )


def test_uc78_work_by_financial_year():
    years = work_by_period(
        TASKS, "year", "2026-11-16", "2028-06-30", year_start=7
    )
    assert years.starts == (date(2026, 11, 16), date(2027, 7, 1))
    assert years.ends == (date(2027, 6, 30), date(2028, 6, 30))
    # 33 Mondays and 3 services to 30 June 2027; 52 Mondays, 4 services
    # and the overhaul in the year after.
    assert _mondays(date(2026, 11, 16), date(2027, 6, 30)) == 33
    assert _mondays(date(2027, 7, 1), date(2028, 6, 30)) == 52
    assert years.by_task["inspect"] == (33, 52)
    assert years.by_task["service"] == (3, 4)
    assert years.by_task["overhaul"] == (0, 1)
    assert years.count == (36, 57)
    assert years.hours == (61.5, 134.0)
    assert years.cost == (5400.0, 8160.0)


def test_uc78_present_values_by_financial_year():
    years = work_by_period(
        TASKS, "year", "2026-11-16", "2028-06-30", year_start=7, discount=0.07
    )
    start = date(2026, 11, 16)
    worth = [0.0, 0.0]
    for task in (INSPECT, SERVICE):
        for day in task.due("2026-11-16", "2028-06-30").done:
            k = 0 if day <= date(2027, 6, 30) else 1
            worth[k] += task.cost * 1.07 ** (-(day - start).days / 365.25)
    assert years.npv == pytest.approx(worth, rel=1e-12)


def test_uc78_quarters_from_july_are_the_calendars():
    july = work_by_period(
        TASKS, "quarter", "2026-11-16", "2028-06-30", year_start="July"
    )
    plain = work_by_period(TASKS, "quarter", "2026-11-16", "2028-06-30")
    assert july.starts == plain.starts
    assert july.count == plain.count
    assert july.cost == plain.cost


def test_uc78_quarters_from_february():
    quarters = work_by_period(
        TASKS, "quarter", "2026-11-16", "2028-06-30", year_start="February"
    )
    assert quarters.starts[:3] == (
        date(2026, 11, 16),
        date(2027, 2, 1),
        date(2027, 5, 1),
    )
    assert quarters.ends[0] == date(2027, 1, 31)
    # 11 Mondays (3 + 4 + 4 from 16 November) and the 20 December service.
    assert quarters.by_task["inspect"][0] == 11
    assert quarters.by_task["service"][0] == 1
    assert quarters.cost[0] == 1800.0


@pytest.mark.parametrize("year_start", range(1, 13))
@pytest.mark.parametrize("period", ["quarter", "year"])
def test_periods_start_in_the_right_month_and_add_up(year_start, period):
    first, last = date(2026, 11, 16), date(2029, 3, 3)
    work = work_by_period(TASKS, period, first, last, year_start=year_start)
    plain = work_by_period(TASKS, "month", first, last)
    step = 3 if period == "quarter" else 12
    # The periods cover the span with no gap or overlap ...
    assert work.starts[0] == first and work.ends[-1] == last
    for end, following in zip(work.ends, work.starts[1:]):
        assert following == end + timedelta(days=1)
        # ... and each after the first starts on the 1st of a month a
        # whole number of steps from the year's first.
        assert following.day == 1
        assert (following.month - year_start) % step == 0
    # Each is the months inside it added up.
    for a, b, count, cost in zip(
        work.starts, work.ends, work.count, work.cost
    ):
        inside = [
            k
            for k, (s, e) in enumerate(zip(plain.starts, plain.ends))
            if a <= s and e <= b
        ]
        assert count == sum(plain.count[k] for k in inside)
        assert cost == sum(plain.cost[k] for k in inside)
    assert sum(work.count) == sum(plain.count)


def test_a_name_and_a_number_are_alike():
    a = work_by_period(TASKS, "year", "2026-11-16", "2028-06-30", year_start=7)
    b = work_by_period(
        TASKS, "year", "2026-11-16", "2028-06-30", year_start="Jul"
    )
    assert a == b


def test_the_calendar_year_is_the_default():
    a = work_by_period(TASKS, "quarter", "2026-11-16", "2028-06-30")
    b = work_by_period(
        TASKS, "quarter", "2026-11-16", "2028-06-30", year_start=1
    )
    assert a == b


def test_days_weeks_and_months_ignore_the_year_start():
    for period in ("day", "week", "month"):
        a = work_by_period(TASKS, period, "2026-11-16", "2027-03-31")
        b = work_by_period(
            TASKS, period, "2026-11-16", "2027-03-31", year_start=7
        )
        assert a.starts == b.starts and a.count == b.count


def test_uc78_usage_by_financial_year(pump):
    years = pump.by_period("year", year_start=7)
    # UC-32's months: 176 + 368 + 336 + 320 + 368 + 352 + 336 + 352 to
    # 30 June 2027, and the 1,744 h of July to November after.
    assert years.usage["hours"] == (2608.0, 1744.0)
    assert [t.date() for t in years.starts] == [
        date(2026, 11, 16),
        date(2027, 7, 1),
    ]


def test_uc78_ring_by_financial_year(pump, ring):
    years = failures_by_period(
        ring, pump, "year", age=5200.0, year_start=7, discount=0.07
    )
    months = failures_by_period(ring, pump, "month", age=5200.0, discount=0.07)

    def R(t):
        return math.exp(-((t / 9000.0) ** 2.5))

    # The first failure's chance in the first financial year, closed form.
    assert years.probability[0] == pytest.approx(
        1.0 - R(5200.0 + 2608.0) / R(5200.0), abs=1e-9
    )
    assert years.probability[0] == pytest.approx(0.3606, abs=5e-5)
    # The years are UC-38's months added (8 to June, 5 after).
    for name in ("expected_failures", "expected_cost"):
        by_month = getattr(months, name)
        assert getattr(years, name) == pytest.approx(
            [by_month[:8].sum(), by_month[8:].sum()], rel=1e-6
        )
    assert years.expected_failures == pytest.approx([0.365, 0.257], abs=6e-4)
    # The present values are the same integral cut at other edges.
    assert years.npv == pytest.approx(months.npv, rel=1e-3)


def test_uc78_system_by_financial_year():
    rbd = RepairableRBD(
        [("s", "pump"), ("pump", "t")],
        {
            "pump": {
                "reliability": surv.Exponential.from_params([1 / 2000.0]),
                "repairability": "instant",
            }
        },
    )
    usage = UsageForecast.calendar("2027-01-01", "2028-01-01")
    years = events_by_period(rbd, usage, "year", unit="hours", year_start=7)
    # 181 days (4,344 h) to 30 June, 184 days (4,416 h) after.
    np.testing.assert_allclose(
        years.events.system_failures, [4344 / 2000, 4416 / 2000], rtol=1e-12
    )


def test_uc78_task_value_by_financial_year(pump, ring):
    service = Task(
        "replace ring",
        every=Recurrence.every(6, "months", "2026-12-01"),
        cost=600.0,
    )
    years = task_value(
        service, Replaces(ring), pump, age=5200.0, period="year", year_start=7
    )
    months = task_value(service, Replaces(ring), pump, age=5200.0)
    for name in ("with_task", "without_task", "value"):
        by_month = np.asarray(getattr(months, name))
        assert np.asarray(getattr(years, name)) == pytest.approx(
            [by_month[:8].sum(), by_month[8:].sum()], rel=1e-9, abs=1e-9
        )


@pytest.mark.parametrize("bad", [0, 13, 7.5, "Julember", True, None])
def test_refusals(bad, pump, ring):
    # Each says a month may be a number or a name.
    with pytest.raises(ValueError, match="1 to 12 or a name"):
        pump.by_period("year", year_start=bad)
    with pytest.raises((ValueError, TypeError), match="year_start"):
        work_by_period(
            TASKS, "year", "2026-11-16", "2027-06-30", year_start=bad
        )
    with pytest.raises((ValueError, TypeError), match="year_start"):
        pump.by_period("year", year_start=bad)
    with pytest.raises((ValueError, TypeError), match="year_start"):
        failures_by_period(ring, pump, "year", age=5200.0, year_start=bad)
    with pytest.raises((ValueError, TypeError), match="year_start"):
        events_by_period(
            RepairableRBD(
                [("s", "pump"), ("pump", "t")],
                {
                    "pump": {
                        "reliability": surv.Exponential.from_params([1e-3]),
                        "repairability": "instant",
                    }
                },
            ),
            pump,
            "year",
            unit="hours",
            year_start=bad,
        )
    with pytest.raises((ValueError, TypeError), match="year_start"):
        task_value(
            Task(
                "t",
                every=Recurrence.every(6, "months", "2026-12-01"),
                cost=600.0,
            ),
            Replaces(ring),
            pump,
            age=5200.0,
            period="year",
            year_start=bad,
        )
