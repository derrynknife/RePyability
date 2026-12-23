"""A part's value for ever on dates (UC-87 in
``repyability/schedule/README.md``): ``failures_by_period(...,
for_ever=True)``, the dated window then the discounted long run.
"""

import math

import numpy as np
import pytest
import surpyval as surv

from repyability import NonRepairable
from repyability.schedule import (
    Continuous,
    DutyPlan,
    Rate,
    Recurrence,
    Replaces,
    Runs,
    Shifts,
    Task,
    UsageForecast,
    failures_by_period,
    task_value,
)
from repyability.schedule._beyond import run_to_failure_beyond

ETA, BETA, AGE, CU = 9000.0, 2.5, 5200.0, 4800.0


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


def test_an_exponential_part_running_all_the_time():
    lam, cu = 1 / 2000.0, 1000.0
    part = NonRepairable(
        surv.Exponential.from_params([lam]), unplanned_cost=cu
    )
    usage = DutyPlan(Continuous()).forecast("2027-01-01", "2028-01-01")
    result = failures_by_period(
        part, usage, age=300.0, discount=0.07, for_ever=True
    )
    rate = math.log(1.07) / (365.25 * 24)  # an hour
    assert result.total["npv_for_ever"] == pytest.approx(
        cu * lam / rate, rel=1e-6
    )
    assert cu * lam / rate == pytest.approx(64_781.08, abs=0.01)
    assert result.total["eac_for_ever"] == pytest.approx(
        math.log(1.07) * result.total["npv_for_ever"], rel=1e-12
    )


def test_the_wait_for_an_exponential_part():
    # E[exp(-r W)] = lam / (lam + r) from any age, so the long run is
    # cu lam / r at the end.
    lam, rate = 1 / 500.0, 1e-4
    part = NonRepairable(
        surv.Exponential.from_params([lam]), unplanned_cost=7.0
    )
    value, error = run_to_failure_beyond(part, 123.0, 2000.0, rate)
    assert value == pytest.approx(7.0 * lam / rate, rel=1e-8)
    assert error < 1e-6 * value


@pytest.mark.parametrize("age", [0.0, 123.0])
def test_the_wait_with_units_dead_on_arrival(age):
    # Each failure is followed at once by f0 / (1 - f0) more on average, so
    # the long run is cu lam / ((1 - f0) r) at the end, the first unit new
    # (it may itself be dead on arrival) or in service.
    lam, rate, dead = 1 / 500.0, 1e-4, 0.3
    part = NonRepairable(
        surv.Exponential.from_params([lam], f0=dead), unplanned_cost=7.0
    )
    value, error = run_to_failure_beyond(part, age, 2000.0, rate)
    exact = 7.0 * lam / ((1.0 - dead) * rate)
    assert abs(value - exact) <= error + 1e-9 * exact
    assert error < 1e-4 * exact


def test_parts_dead_on_arrival_for_ever_fail_on_their_dates():
    """Changed every Saturday, when the plant stands, by parts of which 3 in
    10 are dead on arrival and the others next to never fail."""
    part = NonRepairable(
        surv.Weibull.from_params([1e15, 2.0], f0=0.3), unplanned_cost=10.0
    )
    plant = DutyPlan(Shifts("Mon-Fri", "08:00", "16:00")).forecast(
        "2027-05-01", "2027-06-01"
    )
    change = Task(
        "change", every=Recurrence.every(7, "days", "2027-05-08"), cost=1.0
    )
    total = task_value(
        change, Replaces(part), plant, discount=0.2, for_ever=True
    ).total
    a_week, dead = 1.2 ** -(7.0 / 365.25), 10.0 * 3.0 / 7.0
    right = dead + (dead + 1.0) * a_week / (1.0 - a_week)
    assert total["with_task_for_ever"] == pytest.approx(right, rel=1e-9)
    assert total["without_task_for_ever"] == pytest.approx(dead, rel=1e-9)


def test_uc87_the_ring_for_ever(pump, ring):
    result = failures_by_period(
        ring, pump, age=AGE, discount=0.07, for_ever=True
    )
    total = result.total
    assert result.npv == pytest.approx(2882.74, abs=0.02)
    assert total["npv_beyond"] == pytest.approx(34_603.31, abs=0.5)
    assert total["npv_for_ever"] == pytest.approx(37_486.05, abs=0.5)
    assert total["npv_for_ever"] == total["npv_beyond"] + result.npv
    assert 0.0 < total["npv_precision_for_ever"] < 0.001 * 37_486
    # The exact integral over the real shifts for 300 years (worked out
    # by a review on the weekly map): within the precision.
    assert (
        abs(total["npv_for_ever"] - 37_486.80)
        < total["npv_precision_for_ever"]
    )


def test_uc87_against_a_simulation_on_the_shifts(ring):
    # 20,000 rings from 5,200 h, each failure at the moment the weekday
    # shifts have run its operating time, discounted from that moment, to
    # 300 years (exp(-20) of the value left).
    start, end = "2026-11-16", "2326-11-16"
    usage = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00")).forecast(
        start, end, readings={"hours": 0.0}
    )
    knots, values = usage._map("hours")
    row = values[0]
    horizon = float(row[-1])
    rng = np.random.default_rng(20261208)
    runs = 20_000
    model = ring.reliability
    survival = float(model.sf(AGE))
    y = np.asarray(model.isf(rng.random(runs) * survival), float) - AGE
    worth = np.zeros(runs)
    rate = math.log(1.07) / (365.25 * 86400)
    alive = np.arange(runs)
    while alive.size:
        keep = y[alive] < horizon
        alive = alive[keep]
        if not alive.size:
            break
        at = np.interp(y[alive], row, knots)  # rising wherever it is met
        worth[alive] += CU * np.exp(-rate * at)
        y[alive] += np.asarray(model.isf(rng.random(alive.size)), float)
    result = failures_by_period(
        ring,
        DutyPlan(Shifts("Mon-Fri", "06:00", "22:00")).forecast(
            start, "2027-12-01", readings={"hours": 0.0}
        ),
        age=AGE,
        discount=0.07,
        for_ever=True,
    )
    error = 4 * worth.std(ddof=1) / math.sqrt(runs)
    assert worth.mean() == pytest.approx(
        result.total["npv_for_ever"],
        abs=error + result.total["npv_precision_for_ever"],
    )


@pytest.mark.parametrize(
    "plan, why",
    [
        (
            DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"), season="Apr-Oct"),
            "season",
        ),
        (
            DutyPlan(
                Shifts("Mon-Fri", "06:00", "22:00"),
                outages=[("2028-01-04", "2028-01-06")],
            ),
            "outage",
        ),
        (
            DutyPlan(Shifts("Mon-Fri", "06:00", "22:00", until="2028-06-01")),
            "end",
        ),
        (
            DutyPlan(Runs([("2027-01-04 06:00", "2027-01-04 22:00")])),
            "end",
        ),
        (
            DutyPlan(
                background=[
                    Shifts("Mon-Fri", "06:00", "22:00", until="2028-03-01"),
                    Rate(3, per="day", from_="2028-03-01"),
                ]
            ),
            "starts after",
        ),
        (
            DutyPlan(
                background=[
                    Shifts("Mon-Fri", "06:00", "22:00", until="2027-06-01"),
                    Shifts("Mon-Fri", "06:00", "22:00", from_="2029-06-01"),
                ]
            ),
            "starts after",
        ),
    ],
)
def test_no_steady_pace_is_refused(plan, why, ring):
    usage = plan.forecast("2026-11-16", "2027-12-01")
    with pytest.raises(ValueError, match=why):
        failures_by_period(ring, usage, age=AGE, discount=0.07, for_ever=True)


def test_other_refusals(pump, ring):
    with pytest.raises(ValueError, match="discount"):
        failures_by_period(ring, pump, age=AGE, for_ever=True)
    with pytest.raises(ValueError, match="discount"):
        failures_by_period(ring, pump, age=AGE, discount=0.0, for_ever=True)
    planned = NonRepairable(
        surv.Weibull.from_params([ETA, BETA]),
        unplanned_cost=CU,
        planned_cost=600.0,
    )
    with pytest.raises(ValueError, match="policy"):
        failures_by_period(
            planned,
            pump,
            age=AGE,
            every=4000.0,
            resets=True,
            discount=0.07,
            for_ever=True,
        )


def test_without_for_ever_nothing_changes(pump, ring):
    plain = failures_by_period(ring, pump, age=AGE, discount=0.07)
    assert "npv_for_ever" not in plain.total
    calendar = UsageForecast.calendar("2026-11-16", "2027-12-01")
    days = failures_by_period(
        ring, calendar, age=AGE, discount=0.07, for_ever=True, unit="hours"
    )
    assert days.total["npv_for_ever"] > days.npv


def test_more_refusals(pump, ring):
    with pytest.raises(ValueError, match="net"):
        failures_by_period(
            ring, pump, age=AGE, discount=0.07, escalation=0.08, for_ever=True
        )
    with pytest.raises(TypeError, match="for_ever"):
        failures_by_period(ring, pump, age=AGE, discount=0.07, for_ever="no")


def test_a_falling_hazard_at_a_great_age():
    # Weibull shape 0.5, 500,000 h old: G(age + Y) / R(age) is the
    # discounted length from the age, worked out directly here.
    from scipy.integrate import quad

    part = NonRepairable(
        surv.Weibull.from_params([1000.0, 0.5]), unplanned_cost=1.0
    )
    rate = math.log(1.07) / 8766.0
    age, end = 5e5, 1000.0
    sf = part.reliability_function
    direct = quad(
        lambda x: math.exp(-rate * x)
        * float(sf(age + end + x))
        / float(sf(age)),
        0.0,
        math.inf,
        limit=500,
    )[0]
    from repyability.schedule._beyond import _tail_g

    got = float(_tail_g(part, rate, np.array([age + end]))[0]) / float(sf(age))
    assert got == pytest.approx(direct, rel=1e-6)


def test_a_replacement_that_takes_time_is_refused(pump):
    slow = NonRepairable(
        surv.Weibull.from_params([ETA, BETA]),
        unplanned_cost=CU,
        time_to_replace=surv.Exponential.from_params([1 / 300.0]),
    )
    with pytest.raises(
        NotImplementedError,
        match="takes 300 on average.*time_to_replace=None",
    ):
        failures_by_period(slow, pump, age=AGE, discount=0.07, for_ever=True)
