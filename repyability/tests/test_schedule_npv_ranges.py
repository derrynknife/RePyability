"""The present values' ranges of a part's failure costs (UC-79 in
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
from repyability.schedule import DutyPlan, Shifts, failures_by_period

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


def test_uc79_the_forecast_s_range(pump, ring):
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


def test_escalation_discounts_at_the_net_rate(pump, ring):
    a = failures_by_period(
        ring, pump, age=AGE, discount=0.07, escalation=0.03, seed=5
    )
    net = 1.07 / 1.03 - 1
    b = failures_by_period(ring, pump, age=AGE, discount=net, seed=5)
    assert a.total["npv_high"] == pytest.approx(b.total["npv_high"], rel=1e-12)


def test_no_ranges_without_a_discount_or_under_a_policy(pump, ring):
    plain = failures_by_period(ring, pump, age=AGE)
    assert plain.npv_low is None and plain.seed is None
    planned = NonRepairable(
        surv.Weibull.from_params([ETA, BETA]),
        unplanned_cost=CU,
        planned_cost=600.0,
    )
    policy = failures_by_period(
        planned, pump, age=AGE, every=4000.0, resets=True, discount=0.07
    )
    assert policy.npv_low is None and policy.npv_high is None
    assert any("replacement policy" in n for n in policy.notes)


def test_mc_samples_is_checked(pump, ring):
    with pytest.raises((ValueError, TypeError), match="mc_samples"):
        failures_by_period(ring, pump, age=AGE, discount=0.07, mc_samples=0)
