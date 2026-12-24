"""A task's value for ever on dates (UC-88 in
``repyability/schedule/README.md``): ``task_value(..., for_ever=True)``
with ``Replaces``, the dated window then the discounted long run.
"""

import math
from datetime import datetime, time
from time import perf_counter

import numpy as np
import pytest
import surpyval as surv

from repyability import (
    ImperfectRepair,
    NonRepairable,
    Prices,
    Restoration,
    UnitPlan,
)
from repyability.schedule import (
    Continuous,
    DutyPlan,
    Recurrence,
    Replaces,
    Services,
    Shifts,
    Task,
    UsageForecast,
    task_value,
)

ETA, BETA, AGE, CU, PRICE = 9000.0, 2.5, 5200.0, 4800.0, 600.0
SERVICE = Task(
    "replace ring",
    every=Recurrence.every(6, "months", "2026-12-01"),
    cost=PRICE,
)


@pytest.fixture
def ring():
    return NonRepairable(
        surv.Weibull.from_params([ETA, BETA]), unplanned_cost=CU
    )


def _pump(end="2027-12-01"):
    plan = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"))
    return plan.forecast("2026-11-16", end, readings={"hours": 12_340})


def test_an_exponential_part_gains_nothing_for_ever():
    # Memoryless: replacing it changes no failure, so the task is worth
    # minus its own cost for ever, a geometric sum every 30 days.
    lam = 1 / 2000.0
    part = NonRepairable(
        surv.Exponential.from_params([lam]), unplanned_cost=1e3
    )
    task = Task(
        "swap", every=Recurrence.every(30, "days", "2027-01-01"), cost=250.0
    )
    usage = DutyPlan(Continuous()).forecast("2027-01-01", "2027-07-01")
    value = task_value(
        task, Replaces(part), usage, age=100.0, discount=0.07, for_ever=True
    )
    own = 250.0 / (1.0 - 1.07 ** (-30 / 365.25))
    assert value.total["value_for_ever"] == pytest.approx(
        -own, abs=value.total["npv_precision_for_ever"] + 1e-6 * own
    )
    assert value.total["without_task_for_ever"] == pytest.approx(
        1e3 * lam / (math.log(1.07) / 8766.0), rel=1e-6
    )


@pytest.mark.parametrize("every", [30, 90, 120, 150, 270, 300])
def test_a_time_that_rounding_puts_past_its_year_is_in_it(every):
    # Every service leaves the unit as new, so each stretch between two costs
    # the same but for the discount: a geometric sum of one integral.
    unit = UnitPlan(
        surv.Weibull.from_params([1000.0, 2.0]),
        "instant",
        imperfect_repair=ImperfectRepair(q=1.0),
        prices=Prices(repair=500.0),
    )
    value = task_value(
        Task("s", every=Recurrence.every(every, "days", "2026-01-01"), cost=0),
        Services(unit, Restoration(0.0)),
        UsageForecast.calendar("2026-01-01", "2027-01-01"),
        unit="days",
        discount=0.1,
        for_ever=True,
    )
    rate = math.log(1.1) / 365.25
    x = rate * every
    each = 500.0 * 2 * (1 - (1 + x) * math.exp(-x)) / (1000.0 * rate) ** 2
    assert value.total["with_task_for_ever"] == pytest.approx(
        each / -math.expm1(-x), rel=1e-4
    )


def test_uc88_the_six_monthly_ring(ring):
    value = task_value(
        SERVICE, Replaces(ring), _pump(), age=AGE, discount=0.07, for_ever=True
    )
    total = value.total
    assert total["without_task_for_ever"] == pytest.approx(37_486.80, abs=0.05)
    assert total["with_task_for_ever"] == pytest.approx(21_693.38, abs=0.05)
    assert total["value_for_ever"] == pytest.approx(15_793.42, abs=0.05)
    assert total["npv_precision_for_ever"] < 0.5
    # The steady amounts a year, without end, worth them.
    for side in ("with_task", "without_task", "value"):
        assert value.eac_for_ever[side] == pytest.approx(
            total[f"{side}_for_ever"] * math.log(1.07)
        )


def test_uc88_against_a_simulation_on_the_shifts(ring):
    # 20,000 rings on the weekday shifts for 300 years: a new ring at
    # midnight of each 6-monthly date and at each failure, each cost
    # discounted from its moment.
    start = "2026-11-16"
    usage = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00")).forecast(
        start, "2326-11-16", readings={"hours": 0.0}
    )
    knots, values = usage._map("hours")
    row = values[0]
    rate = math.log(1.07) / (365.25 * 86400)
    dates = SERVICE.due("2026-11-16", "2326-11-15").done
    at = np.array(
        [
            (
                usage._clock.instant(datetime.combine(d, time()), "d")
                - usage._origin
            ).total_seconds()
            for d in dates
        ]
    )
    y_at = np.interp(at, knots[::2], row[::2])
    planned = PRICE * float(np.sum(np.exp(-rate * at)))
    model = ring.reliability
    rng = np.random.default_rng(81)
    runs = 20_000
    worth = np.zeros(runs)
    bounds = np.r_[0.0, y_at, float(row[-1])]
    for k in range(len(bounds) - 1):
        a, b = bounds[k], bounds[k + 1]
        if k == 0:
            s = float(model.sf(AGE))
            t = a + np.asarray(model.isf(rng.random(runs) * s), float) - AGE
        else:
            t = a + np.asarray(model.isf(rng.random(runs)), float)
        alive = np.arange(runs)
        while alive.size:
            alive = alive[t[alive] < b]
            if not alive.size:
                break
            moment = np.interp(t[alive], row, knots)
            worth[alive] += CU * np.exp(-rate * moment)
            t[alive] += np.asarray(model.isf(rng.random(alive.size)), float)
    simulated = worth + planned
    value = task_value(
        SERVICE, Replaces(ring), _pump(), age=AGE, discount=0.07, for_ever=True
    )
    error = 4 * simulated.std(ddof=1) / math.sqrt(runs)
    assert simulated.mean() == pytest.approx(
        value.total["with_task_for_ever"],
        abs=error + value.total["npv_precision_for_ever"],
    )


def test_dates_that_end_are_refused(ring):
    once = Task("once", every=Recurrence.on(["2027-01-04"]), cost=PRICE)
    with pytest.raises(ValueError, match="given dates"):
        task_value(
            once,
            Replaces(ring),
            _pump(),
            age=AGE,
            discount=0.07,
            for_ever=True,
        )


def test_for_ever_is_checked(ring):
    with pytest.raises(TypeError, match="for_ever"):
        task_value(
            SERVICE,
            Replaces(ring),
            _pump(),
            age=AGE,
            discount=0.07,
            for_ever=1,
        )
    with pytest.raises(ValueError, match="net"):
        task_value(
            SERVICE,
            Replaces(ring),
            _pump(),
            age=AGE,
            discount=0.07,
            escalation=0.08,
            for_ever=True,
        )


def test_stretches_follow_the_plan_not_its_average():
    # Replaced on Saturdays and Mondays on weekday shifts: the stretch
    # from Saturday to Monday runs nothing, the one from Monday 80 h. A
    # direct sum on the real shifts over 100 years (an independent
    # review's) gives 1,722,326, short by what the years after leave out
    # (under 0.2%); the average pace would give some 947,000.
    part = NonRepairable(
        surv.Weibull.from_params([100.0, 2.5]), unplanned_cost=CU
    )
    usage = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00")).forecast(
        "2026-11-16", "2027-02-01"
    )
    task = Task("t", every=Recurrence.weekly(["Sat", "Mon"]), cost=10.0)
    value = task_value(
        task, Replaces(part), usage, discount=0.07, for_ever=True
    )
    got = value.total["with_task_for_ever"]
    assert 1_722_326 <= got + value.total["npv_precision_for_ever"]
    assert got <= 1_722_326 * 1.002 + value.total["npv_precision_for_ever"]


def test_a_task_by_use_is_refused_before_any_work(ring):
    from repyability.schedule import Usage

    task = Task(
        "by use",
        every=Usage(2000, "hours"),
        last_done_reading=12_000,
        cost=PRICE,
    )
    with pytest.raises(ValueError, match="limit by use"):
        task_value(
            task,
            Replaces(ring),
            _pump(),
            age=AGE,
            discount=0.07,
            for_ever=True,
        )


def test_a_replacement_that_takes_time_is_refused():
    slow = NonRepairable(
        surv.Weibull.from_params([ETA, BETA]),
        unplanned_cost=CU,
        time_to_replace=surv.Exponential.from_params([1 / 300.0]),
    )
    with pytest.raises(
        NotImplementedError,
        match="takes 300 on average.*time_to_replace=None",
    ):
        task_value(
            SERVICE,
            Replaces(slow),
            _pump(),
            age=AGE,
            discount=0.07,
            for_ever=True,
        )


@pytest.mark.parametrize("anchor", ["2026-12-01", "2028-01-01"])
def test_a_daily_task_at_a_low_discount_is_refused_at_once(ring, anchor):
    # At 1%, its dates to where the discount has fallen to 1e-12 are more
    # than Task.due lays out (a million): refused before any work, naming
    # discount=, its dates counted from its first year with any (one
    # starting after the forecast too).
    daily = Task(
        "swap daily",
        every=Recurrence.every(1, "days", anchor),
        cost=10.0,
    )
    started = perf_counter()
    with pytest.raises(ValueError, match="higher discount="):
        task_value(
            daily,
            Replaces(ring),
            _pump(),
            age=AGE,
            discount=0.01,
            for_ever=True,
        )
    assert perf_counter() - started < 2.0


@pytest.mark.parametrize(
    "options",
    [
        {"every": Recurrence.every(30, "days", "2027-01-01")},
        {
            "every": Recurrence.every(30, "days", "2026-11-01"),
            "last_done": "2026-12-20",
        },
        # Anchored off the window's end, so that restarting the task there
        # (as Task.long_run_value would) moves its dates.
        {
            "every": Recurrence.every(30, "days", "2026-11-03"),
            "visits": Recurrence.weekly(weekdays=["Tue"]),
        },
        {
            "every": Recurrence.every(45, "days", "2026-11-20"),
            "also": Recurrence.monthly(day=15),
        },
    ],
    ids=["plain", "last done", "visits", "two limits"],
)
def test_the_planned_replacements_are_on_the_task_s_own_dates(options):
    # An exponential part gains nothing from a replacement, so the task's
    # value for ever is minus its planned prices: the window's, then each
    # of Task.due's dates past it (the task's history carried on, its
    # last time done, visits and second limit), discounted from its
    # midnight, around the clock.
    part = NonRepairable(
        surv.Exponential.from_params([1 / 2000.0]), unplanned_cost=1e3
    )
    task = Task("swap", cost=250.0, **options)
    usage = DutyPlan(Continuous()).forecast("2027-01-01", "2027-07-01")
    value = task_value(
        task, Replaces(part), usage, age=100.0, discount=0.07, for_ever=True
    )
    start = datetime(2027, 1, 1)
    done = task.due("2027-01-01", "2627-01-01").done
    days = np.array(
        [(datetime.combine(d, time()) - start).days for d in done], float
    )
    worth = 250.0 * float(np.sum(1.07 ** (-days / 365.25)))
    assert value.total["value_for_ever"] == pytest.approx(
        -worth, abs=value.total["npv_precision_for_ever"] + 1e-9 * worth
    )


def test_a_task_with_no_cost_takes_the_part_s_planned_cost():
    # As over the window: a task with no cost is priced at the part's
    # planned_cost, for ever too (it was refused, "has no cost to value").
    priced = NonRepairable(
        surv.Weibull.from_params([ETA, BETA]),
        planned_cost=PRICE,
        unplanned_cost=CU,
    )
    free = Task("replace ring", every=SERVICE.every)
    usage = _pump()
    value = task_value(
        free, Replaces(priced), usage, age=AGE, discount=0.07, for_ever=True
    )
    given = task_value(
        SERVICE, Replaces(priced), usage, age=AGE, discount=0.07, for_ever=True
    )
    assert value.total == given.total
    assert value.total["value_for_ever"] == pytest.approx(15_793.42, abs=0.05)
    assert any("planned_cost, 600" in note for note in value.notes)
    # Neither priced: refused, naming both (as over the window).
    ring = NonRepairable(
        surv.Weibull.from_params([ETA, BETA]), unplanned_cost=CU
    )
    with pytest.raises(ValueError, match="cost=.*planned_cost="):
        task_value(
            free, Replaces(ring), usage, age=AGE, discount=0.07, for_ever=True
        )
    # Task.long_run_value has no part to price it: still refused.
    with pytest.raises(ValueError, match="has no cost to value: give cost="):
        free.long_run_value("2026-11-16", 0.07)
