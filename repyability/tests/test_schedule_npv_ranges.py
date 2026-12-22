"""The present values' ranges of a part's failure costs (UC-84 in
``repyability/schedule/README.md``): ``failures_by_period``'s
``npv_low`` and ``npv_high``, checked against the hand-worked integral
and the months' brackets.
"""

import math
from datetime import datetime, timedelta

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad

from repyability import NonRepairable
from repyability.schedule import (
    DutyPlan,
    Shifts,
    UsageForecast,
    failures_by_period,
)

ETA, BETA, AGE, CU = 9000.0, 2.5, 5200.0, 4800.0
START = datetime(2026, 11, 16)


def R(t):
    return math.exp(-((t / ETA) ** BETA))


def f(t):
    return BETA / ETA * (t / ETA) ** (BETA - 1) * R(t)


@pytest.fixture
def pump():
    plan = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"))
    return plan.forecast(
        "2026-11-16", "2027-12-01", readings={"hours": 12_340}
    )


@pytest.fixture
def ring():
    return NonRepairable(
        surv.Weibull.from_params([ETA, BETA]), unplanned_cost=CU
    )


def _operating_hours_to(moment: datetime) -> float:
    """The pump's hours from the start to ``moment``, counted by hand."""
    hours, day = 0.0, START
    while day < moment:
        if day.weekday() < 5:
            on, off = day.replace(hour=6), day.replace(hour=22)
            hours += max(0.0, (min(off, moment) - on).total_seconds() / 3600)
        day += timedelta(days=1)
    return hours


def _years(moment: datetime) -> float:
    return (moment - START).total_seconds() / 86400 / 365.25


def _chance_above(x: float, horizon: float = 4352.0) -> float:
    """P(PV > x) for x between one failure's lowest and highest present
    value: two or more failures, or one before the moment its
    discounted cost is x."""
    years = -math.log(x / CU) / math.log(1.07)
    lo, hi = START, START + timedelta(days=400)
    for _ in range(60):  # the moment ``years`` on, by bisection
        mid = lo + (hi - lo) / 2
        lo, hi = (mid, hi) if _years(mid) < years else (lo, mid)
    t = _operating_hours_to(lo)

    def one(s):
        return f(AGE + s) / R(AGE) * R(horizon - s)

    p0 = R(AGE + horizon) / R(AGE)
    p1 = quad(one, 0.0, horizon)[0]
    return (1.0 - p0 - p1) + quad(one, 0.0, t)[0]


def test_uc84_the_forecast_s_range(pump, ring):
    result = failures_by_period(
        ring, pump, "month", age=AGE, discount=0.07, seed=20261208
    )
    assert result.total["npv_low"] == 0.0  # no failure: 40.4% > 5%
    x = result.total["npv_high"]
    # The hand answer, $4,783.77, is where the chance of more is 5%.
    assert _chance_above(4783.77) == pytest.approx(0.05, abs=2e-5)
    # The simulated value: the runs with one failure (57%) set it, at
    # their 95.8th percentile; four standard errors of that, in chance.
    p1 = 0.5701
    level = (0.95 - 0.4039) / p1
    error = 4 * p1 * math.sqrt(level * (1 - level) / (p1 * 10_000))
    assert _chance_above(x) == pytest.approx(0.05, abs=error)


def test_each_month_within_its_bracket(pump, ring):
    result = failures_by_period(
        ring, pump, "month", age=AGE, discount=0.07, seed=7
    )
    starts = [s.replace(tzinfo=None) for s in result.starts]
    ends = [e.replace(tzinfo=None) for e in result.ends]
    for k in range(len(starts)):
        for npv, cost in (
            (result.npv_low[k], result.cost_low[k]),
            (result.npv_high[k], result.cost_high[k]),
        ):
            low = cost * 1.07 ** -_years(ends[k])
            high = cost * 1.07 ** -_years(starts[k])
            assert low - 1e-9 <= npv <= high + 1e-9
    # Months whose chance of a failure is under 5% are exactly $0.
    zero = [k for k in range(13) if result.cost_high[k] == 0.0]
    assert zero == [0, 1, 2, 3, 6, 11]
    assert all(result.npv_high[k] == 0.0 for k in zero)
    # March, 105 to 136 days on.
    assert 4680.58 <= result.npv_high[4] <= 4707.55


def test_no_discount_gives_the_costs_ranges(pump, ring):
    result = failures_by_period(
        ring, pump, "quarter", age=AGE, discount=0.0, seed=3
    )
    np.testing.assert_array_equal(result.npv_low, result.cost_low)
    np.testing.assert_array_equal(result.npv_high, result.cost_high)
    assert result.total["npv_high"] == result.total["cost_high"]


def test_seeded_runs_repeat_and_a_seed_is_kept(pump, ring):
    a = failures_by_period(ring, pump, age=AGE, discount=0.07, seed=11)
    b = failures_by_period(ring, pump, age=AGE, discount=0.07, seed=11)
    np.testing.assert_array_equal(a.npv_high, b.npv_high)
    assert a.total["npv_high"] == b.total["npv_high"]
    drawn = failures_by_period(ring, pump, age=AGE, discount=0.07)
    again = failures_by_period(
        ring, pump, age=AGE, discount=0.07, seed=drawn.seed
    )
    assert drawn.total["npv_high"] == again.total["npv_high"]


def test_a_life_in_days_gives_the_same_ranges(pump):
    days = NonRepairable(
        surv.Weibull.from_params([ETA / 24.0, BETA]), unplanned_cost=CU
    )
    hours = NonRepairable(
        surv.Weibull.from_params([ETA, BETA]), unplanned_cost=CU
    )
    a = failures_by_period(
        days, pump, age=AGE / 24.0, unit="days", discount=0.07, seed=9
    )
    b = failures_by_period(
        hours, pump, age=AGE, unit="hours", discount=0.07, seed=9
    )
    assert a.total["npv_high"] == pytest.approx(b.total["npv_high"], rel=1e-9)
    np.testing.assert_allclose(a.npv_high, b.npv_high, rtol=1e-9)


def test_no_ranges_without_a_discount(pump, ring):
    plain = failures_by_period(ring, pump, age=AGE, seed=4)
    assert plain.npv_low is None and plain.seed is None
    assert plain.notes[-1] == (
        "mc_samples= and seed= were not used: they are for the present "
        "values' ranges, which need a discount= and the costs' ranges."
    )


def test_under_a_policy_each_month_within_its_bracket(pump):
    # Age replacement at 4,000 h: the ring, 5,200 h old, is replaced at
    # once ($600, at the start), and then on age or failure.
    planned = NonRepairable(
        surv.Weibull.from_params([ETA, BETA]),
        unplanned_cost=CU,
        planned_cost=600.0,
    )
    result = failures_by_period(
        planned,
        pump,
        age=AGE,
        every=4000.0,
        resets=True,
        discount=0.07,
        seed=13,
    )
    # The replacement due at once falls when the pump first runs, at
    # 06:00 on the Monday it starts, as the expected present value has it.
    at_once = 600.0 * 1.07 ** -(6.0 / 24.0 / 365.25)
    assert result.npv_low[0] >= at_once - 1e-9
    starts = [s.replace(tzinfo=None) for s in result.starts]
    ends = [e.replace(tzinfo=None) for e in result.ends]
    for k in range(len(starts)):
        for npv, cost in (
            (result.npv_low[k], result.cost_low[k]),
            (result.npv_high[k], result.cost_high[k]),
        ):
            assert cost * 1.07 ** -_years(ends[k]) - 1e-9 <= npv
            assert npv <= cost * 1.07 ** -_years(starts[k]) + 1e-9


def test_few_runs_keep_no_failure_at_zero(pump, ring):
    # Two runs cannot show the 40% chance of no failure by themselves:
    # it is worth 0 whatever the runs drew.
    result = failures_by_period(
        ring, pump, "year", age=AGE, discount=0.07, mc_samples=2, seed=1
    )
    assert result.total["npv_low"] == 0.0 == result.total["cost_low"]


def test_a_seed_is_checked_where_given(pump, ring):
    with pytest.raises((ValueError, TypeError), match="seed"):
        failures_by_period(ring, pump, age=AGE, seed="junk")


def test_mc_samples_is_checked(pump, ring):
    for bad in (0, -4, 2.5):
        with pytest.raises((ValueError, TypeError), match="mc_samples"):
            failures_by_period(ring, pump, age=AGE, mc_samples=bad)


@pytest.mark.parametrize(
    "start, age, resets, first",
    [
        # At 0 old, 2,000 h is 25 weeks of shifts: Friday 7 May 2027 at
        # 22:00, falling when the pump next runs, Monday 10 May at 06:00.
        ("2026-11-16", 0.0, False, datetime(2027, 5, 10, 6)),
        # At 2,000 h old under age replacement, due at once on a
        # Saturday start: it falls on Monday 16 November at 06:00.
        ("2026-11-14", 2000.0, True, datetime(2026, 11, 16, 6)),
    ],
)
def test_a_certain_cost_s_range_is_its_mean(start, age, resets, first):
    # A part that does not fail, replaced every 2,000 h for $600: each
    # replacement is certain, so its range is a point, at the mean, and
    # falls when the pump runs past its reading, as the expected present
    # value has it.
    part = NonRepairable(
        surv.Weibull.from_params([1e9, 2.5]),
        planned_cost=600.0,
        unplanned_cost=4800.0,
    )
    plan = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"))
    usage = plan.forecast(start, "2027-12-01", readings={"hours": 0.0})
    months = failures_by_period(
        part,
        usage,
        "month",
        age=age,
        every=2000.0,
        resets=resets,
        discount=0.07,
        mc_samples=200,
        seed=4,
    )
    rate = math.log(1.07) / (365.25 * 86400.0)
    due = months.expected_cost > 1.0
    assert np.array_equal(months.npv_low, months.npv_high)
    assert months.npv_low[due] == pytest.approx(
        months.expected_npv[due], abs=months.npv_precision
    )
    assert np.all(months.npv_low[~due] == 0.0)
    seconds = (first - datetime.fromisoformat(start)).total_seconds()
    assert months.npv_low[due][0] == pytest.approx(
        600.0 * math.exp(-rate * seconds), rel=1e-12
    )


def _never_fails():
    return NonRepairable(
        surv.Weibull.from_params([1e9, 2.5]),
        planned_cost=600.0,
        unplanned_cost=4800.0,
    )


@pytest.mark.parametrize("resets", [False, True])
@pytest.mark.parametrize(
    "reading, every, replaced",
    [
        # Every 0.6 h for three days around the clock: the last is due at
        # the forecast's end, so it is not in it (in rounding it is due at
        # 71.99999999999999 h, and was counted).
        (12340.0, 0.6, 119),
        # Due half a millionth of an hour before the end, it is in the
        # forecast, and its reading rounds onto the last one (the meter
        # does not run past it in the forecast): it falls when the meter
        # reached it (it gave NaN ranges).
        (1e10, (72.0 - 5e-7) / 120, 120),
    ],
)
def test_a_cost_at_the_forecast_s_last_reading_has_its_range(
    reading, every, replaced, resets
):
    usage = UsageForecast.calendar(
        "2026-11-01", "2026-11-04", readings={"hours": reading}
    )
    days = failures_by_period(
        _never_fails(),
        usage,
        "day",
        every=every,
        resets=resets,
        discount=0.07,
        mc_samples=5,
        seed=1,
    )
    assert days.expected_planned.sum() == pytest.approx(replaced)
    assert np.all(np.isfinite(days.npv_low))
    assert np.isfinite(days.total["npv_low"])
    assert days.npv_low == pytest.approx(
        days.expected_npv, abs=days.npv_precision
    )


def test_a_block_at_the_forecast_s_end_in_rounding_is_left_out():
    # Every 0.3 h over 72 h: np.arange(0.3, 72, 0.3) reaches 72.0 in
    # rounding, a replacement at the forecast's end, which is not in it
    # (it raised an IndexError).
    usage = UsageForecast.calendar(
        "2026-11-01", "2026-11-04", readings={"hours": 0.0}
    )
    days = failures_by_period(
        _never_fails(),
        usage,
        "day",
        every=0.3,
        resets=False,
        discount=0.07,
        mc_samples=5,
        seed=1,
    )
    assert days.npv_low == pytest.approx(
        days.expected_npv, abs=days.npv_precision
    )
