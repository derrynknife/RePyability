"""A test's, an inspection's and a service's value for ever, and a year's
cost in the long run (UC-121 to UC-123): ``task_value(for_ever=True)``
against closed forms between the dates, each worked out here, and against
forecasts so long that next to nothing is left past them."""

import json
import math
from datetime import date, timedelta

import numpy as np
import pytest
import surpyval as surv

from repyability import NonRepairable
from repyability.maintenance import (
    ImperfectRepair,
    Prices,
    Restoration,
    UnitPlan,
    _serviced_counts,
)
from repyability.schedule import (
    Condition,
    DutyPlan,
    Finds,
    HazardRatio,
    Inspects,
    Recurrence,
    Replaces,
    Services,
    Shifts,
    Task,
    UsageForecast,
    _beyond,
    task_value,
)
from repyability.tests.accuracy import load

E, W = surv.Exponential.from_params, surv.Weibull.from_params
RHO = math.log(1.07)
START = date(2027, 1, 1)


def _calendar(end="2028-01-01"):
    return UsageForecast.calendar(START.isoformat(), end)


def _every(days: int, cost: float, first: int = 0) -> Task:
    """A task every so many days, first ``first`` days in (or ``days``)."""
    anchor = START + timedelta(days=first or days)
    return Task("t", every=Recurrence.every(days, "days", anchor), cost=cost)


def _ends(value, name="with_task"):
    """What a side comes to for ever, and how far it may be out."""
    total = value.total
    return total[f"{name}_for_ever"], total["npv_precision_for_ever"]


# -- a test of a hidden failure (UC-121) --------------------------------------


def _hidden(lam, d, each, repair, test, years, rho):
    """The costs of an exponential device over the stretches between tests
    ``years`` long, new at the start and tested at each one's end: its
    chance of having failed ``t`` after a test, ``lam / a (1 - exp(-a t))``
    with ``a = lam + d`` (a demand shows its failure), its demands' costs
    and what the test finds, discounted to the start."""
    a = lam + d
    total, now = 0.0, 0.0
    for T in years:
        up = T if not rho else -math.expm1(-rho * T) / rho
        gone = -math.expm1(-(rho + a) * T) / (rho + a)
        total += math.exp(-rho * now) * d * each * lam / a * (up - gone)
        now += T
        found = -lam / a * math.expm1(-a * T)
        total += math.exp(-rho * now) * (test + repair * found)
    return total


LAM, D, C, R, TEST = 0.1, 0.5, 250_000.0, 3_000.0, 400.0
TRIP = Finds(
    NonRepairable(E([LAM])), demand_rate=D, consequence_cost=C, repair_cost=R
)


def _half_years(to: int):
    """The years between the starts of each half year, to ``to``."""
    days = [date(y, m, 1) for y in range(START.year, to) for m in (1, 7)]
    return np.diff([d.toordinal() for d in days]) / 365.25


def test_uc121_a_half_yearly_test_for_ever():
    task = Task(
        "trip test",
        every=Recurrence.every(6, "months", "2027-07-01"),
        cost=TEST,
    )
    value = task_value(
        task, TRIP, _calendar(), unit="years", discount=0.07, for_ever=True
    )
    right = _hidden(LAM, D, C + R, R, TEST, _half_years(2427), RHO)
    got, precision = _ends(value)
    assert precision < 2e-4 * right
    assert got == pytest.approx(right, abs=precision)
    # Never tested again: the demands' costs while it is failed, for ever.
    never = D * (C + R) * LAM / (RHO * (RHO + LAM + D))
    assert _ends(value, "without_task")[0] == pytest.approx(
        never, abs=precision
    )
    # And the steady amounts a year worth them, without end.
    assert value.eac_for_ever["with_task"] == pytest.approx(got * RHO)
    assert value.eac_for_ever["precision"] == pytest.approx(precision * RHO)
    # With no discount, a year's cost in the long run: four years of dates.
    value = task_value(
        task, TRIP, _calendar(), unit="years", discount=None, for_ever=True
    )
    a_year = _hidden(LAM, D, C + R, R, TEST, _half_years(2031 + 1)[:8], 0.0)
    assert value.eac_for_ever["with_task"] == pytest.approx(
        a_year / 4.0, abs=value.eac_for_ever["precision"]
    )
    assert value.eac_for_ever["without_task"] == pytest.approx(
        D * (C + R) * LAM / (LAM + D), abs=value.eac_for_ever["precision"]
    )
    assert value.eac_for_ever["precision"] < 1.0
    assert "with_task_for_ever" not in value.total


def test_first_mondays_for_ever():
    # For six years together the first Mondays of a quarter come round in 364
    # days, and then in 371: no year of them says what they do for ever.
    first = [
        date(year, month, day)
        for year in range(2027, 2227)
        for month in (1, 4, 7, 10)
        for day in range(1, 8)
        if date(year, month, day).weekday() == 0
    ]
    rule = Recurrence.monthly(weekday="Mon", nth=1, every=3, anchor=START)
    rho, device = math.log(1.08), NonRepairable(E([1.6]))
    value = task_value(
        Task("trip test", every=rule, cost=5.0),
        Finds(device, demand_rate=0.03, consequence_cost=0.2, repair_cost=4.7),
        _calendar(),
        unit="years",
        discount=0.08,
        for_ever=True,
    )
    days = [START.toordinal(), *(day.toordinal() for day in first)]
    years = np.diff(days) / 365.25
    right = _hidden(1.6, 0.03, 4.9, 4.7, 5.0, years, rho)
    got, precision = _ends(value)
    assert precision < 1e-3 * right
    assert got == pytest.approx(right, abs=precision)


@pytest.mark.parametrize(
    "weekday, nth, every, discount",
    [("Tue", 5, 12, 0.03), ("Sat", -5, 24, 0.04)],
)
def test_dates_years_apart_for_ever(weekday, nth, every, discount):
    # A January's fifth Tuesday is 5, 6 or 11 years after the last, and not
    # as it was 28 years before once 2100 has had no 29 February.
    rule = Recurrence.monthly(
        weekday=weekday, nth=nth, every=every, anchor=START
    )
    number = "Mon Tue Wed Thu Fri Sat Sun".split().index(weekday)
    dates = [
        date(year, 1, day)
        for year in range(2027, 2700, every // 12)
        for day in (range(29, 32) if nth == 5 else range(1, 4))
        if date(year, 1, day).weekday() == number
    ]
    value = task_value(
        Task("trip test", every=rule, cost=5.0),
        Finds(
            NonRepairable(E([10.0])),
            demand_rate=0.03,
            consequence_cost=0.2,
            repair_cost=4.7,
        ),
        _calendar("2030-02-23"),
        unit="years",
        discount=discount,
        for_ever=True,
    )
    days = [START.toordinal(), *(day.toordinal() for day in dates)]
    rho = math.log1p(discount)
    right = _hidden(10.0, 0.03, 4.9, 4.7, 5.0, np.diff(days) / 365.25, rho)
    got, precision = _ends(value)
    assert precision < 1e-3 * right
    assert got == pytest.approx(right, abs=precision)


def test_a_test_that_misses_failures_for_ever():
    # Every 100 days a test that sees 8 failures in 10; a demand shows any.
    # Up a time s after a test with chance W(s) = d/a + (W0 - d/a)
    # exp(-a s), a = lam + d, and failed as no test sees with chance
    # exp(-d s) U0 + 0.2 lam int_0^s exp(-d (s - u)) W(u) du: after a test
    # it is one or the other, W0 = 1 - U0.
    lam, d, c, r, cost, p = 0.4, 1.5, 9e4, 2e3, 250.0, 0.8
    T, a = 200 / 365.25, lam + d
    does = Finds(
        NonRepairable(E([lam])),
        demand_rate=d,
        consequence_cost=c,
        repair_cost=r,
        coverage=p,
    )

    def by_hand(rho):
        """All the costs, and the last stretch's."""
        total, unseen, at = 0.0, 0.0, 1.0
        for _ in range(4000):
            up = 1.0 - unseen - d / a
            down = lam / a * _span(rho, 0.0, T) - up * _span(rho + a, 0.0, T)
            works = d / a + up * math.exp(-a * T)
            unseen = unseen * math.exp(-d * T) + (1.0 - p) * lam * (
                -math.expm1(-d * T) / a
                + up * (math.exp(-d * T) - math.exp(-a * T)) / lam
            )
            seen = 1.0 - works - unseen
            each = d * (c + r) * down + math.exp(-rho * T) * (cost + r * seen)
            total += at * each
            at *= math.exp(-rho * T)
        return total, each

    _for_ever_and_a_year(_every(200, cost), does, by_hand, T)


def test_a_test_that_takes_time_for_ever():
    # Off line for 5 days each time, when any demand costs its consequence,
    # and does not age: a stretch after a test starts with those 5 days. No
    # demand shows a failure.
    lam, d, c, r, cost, off = 0.4, 0.3, 9e4, 2e3, 250.0, 5 / 365.25
    T = 200 / 365.25
    does = Finds(
        NonRepairable(E([lam])),
        demand_rate=d,
        consequence_cost=c,
        repair_cost=r,
        demands_reveal=False,
        duration=off,
    )

    def by_hand(rho):
        def stretch(off):
            up = _span(rho + lam, 0.0, T - off) * math.exp(-rho * off)
            found = -math.expm1(-lam * (T - off))
            return d * c * (_span(rho, 0.0, T) - up) + math.exp(-rho * T) * (
                cost + r * found
            )

        each = stretch(off)
        if not rho:
            return math.inf, each
        v = math.exp(-rho * T)
        return stretch(0.0) + v * each / (1.0 - v), each

    _for_ever_and_a_year(_every(200, cost), does, by_hand, T)


def test_a_device_dead_on_arrival_lies_failed_until_the_next_test():
    # Two in ten of the devices a test puts in are, and no demand shows it.
    lam, d, c, r, cost, dead = 0.4, 0.3, 9e4, 2e3, 250.0, 0.2
    T = 200 / 365.25
    does = Finds(
        NonRepairable(E([lam], f0=dead)),
        demand_rate=d,
        consequence_cost=c,
        repair_cost=r,
        demands_reveal=False,
    )

    def by_hand(rho):
        """All the costs, and the last stretch's."""
        total, up, at = 0.0, 1.0, 1.0
        for _ in range(4000):
            down = _span(rho, 0.0, T) - up * _span(rho + lam, 0.0, T)
            found = 1.0 - up * math.exp(-lam * T)
            each = d * c * down + math.exp(-rho * T) * (cost + r * found)
            total += at * each
            up = 1.0 - dead * found
            at *= math.exp(-rho * T)
        return total, each

    _for_ever_and_a_year(_every(200, cost), does, by_hand, T)
    # A life that wears out: a test for each it lives to, and one more.
    life = W([1000.0, 2.0], f0=dead)
    tests = 1.0 + np.sum(life.sf(500.0 * np.arange(1, 40)))
    failed = 1.0 - life.mean() / (500.0 * tests)
    assert failed == pytest.approx(0.2973295, abs=5e-8)
    does = Finds(
        NonRepairable(life),
        demand_rate=1 / 365.25,
        consequence_cost=1000.0,
        demands_reveal=False,
    )
    value = task_value(
        _every(500, 0.0), does, _calendar(), unit="days", for_ever=True
    )
    assert value.eac_for_ever["with_task"] == pytest.approx(
        1000.0 * failed, rel=1e-6
    )


def _for_ever_and_a_year(task, does, by_hand, T):
    """The task's value from two months, for ever and a year, against
    ``by_hand(rho)``: all it costs, and what one of its stretches ``T``
    years long does in the end."""
    ask = dict(unit="years", for_ever=True)
    usage = _calendar("2027-03-01")
    value = task_value(task, does, usage, discount=0.07, **ask)
    got, precision = _ends(value)
    right, _ = by_hand(RHO)
    assert precision < 5e-4 * right
    assert got == pytest.approx(right, abs=precision)
    value = task_value(task, does, usage, **ask).eac_for_ever
    _, each = by_hand(0.0)
    assert value["precision"] < 3e-4 * each / T
    assert value["with_task"] == pytest.approx(
        each / T, abs=value["precision"]
    )


def _span(rate: float, a: float, b: float) -> float:
    """``int_a^b exp(-rate s) ds``."""
    if not rate:
        return b - a
    return (math.exp(-rate * a) - math.exp(-rate * b)) / rate


# -- an inspection for a warning (UC-122) -------------------------------------


@pytest.mark.parametrize("warns", [0.4, 0.15])
def test_uc122_an_inspection_for_ever(warns):
    # A part of exponential life that warns ``X`` before it fails, inspected
    # every 90 days. Just after an inspection the part is new, or is known
    # not to fail within X; so between two dates T apart it fails as often as
    # a new one, or (T <= X) never, or (T > X) only from X on.
    lam, cu, cf, ci = 0.3, 9000.0, 2000.0, 80.0
    X, T = warns, 90 / 365.25
    does = Inspects(
        NonRepairable(E([lam]), planned_cost=cf, unplanned_cost=cu),
        pf_interval=X,
    )

    def solved(rho):
        """What follows a date that leaves a new part, and one that leaves
        a part known not to fail within X, by first-step analysis (with no
        discount, a year's cost from the shares of the two)."""
        v = math.exp(-rho * T)
        quiet = min(X, T)  # (no failure in it after a clear inspection)
        # In the stretch: the cost, and the chance the next date finds a
        # warning, from each.
        costs = [cu * lam * _span(rho, begins, T) for begins in (0.0, quiet)]
        warned = [
            -math.expm1(-lam * X),
            -math.expm1(-lam * min(T, X)),
        ]
        step = np.array([[p, 1.0 - p] for p in warned])
        each = np.array(costs) + v * (ci + cf * np.array(warned))
        if rho:
            return np.linalg.solve(np.eye(2) - v * step, each)[0]
        new = step[1, 0] / (step[1, 0] + step[0, 1])  # (share of new)
        return (new * each[0] + (1.0 - new) * each[1]) / T

    usage, task = _calendar("2027-03-01"), _every(90, ci)
    value = task_value(
        task, does, usage, unit="years", discount=0.07, for_ever=True
    )
    got, precision = _ends(value)
    right = solved(RHO)
    assert precision < 2e-4 * right
    assert got == pytest.approx(right, abs=precision)
    assert _ends(value, "without_task")[0] == pytest.approx(
        cu * lam / RHO, abs=precision
    )
    value = task_value(task, does, usage, unit="years", for_ever=True)
    assert value.eac_for_ever["with_task"] == pytest.approx(
        solved(0.0), abs=value.eac_for_ever["precision"]
    )
    assert value.eac_for_ever["without_task"] == pytest.approx(
        cu * lam, abs=value.eac_for_ever["precision"]
    )
    assert value.eac_for_ever["precision"] < 2e-4 * cu * lam


# -- a service (UC-123) -------------------------------------------------------


def _unit(life, repair=5000.0, **more) -> UnitPlan:
    return UnitPlan(
        life,
        "instant",
        imperfect_repair=ImperfectRepair(q=1.0),
        prices=Prices(repair=repair),
        **more,
    )


def test_uc123_a_service_for_ever():
    # A pump repaired in place (its hazard 2 v / eta^2 at age v), each
    # service leaving it half its age: from v, T to the next, it is expected
    # to fail (2 v T + T^2) / eta^2 times.
    eta, q, T, price, a0 = 4.0, 0.5, 120 / 365.25, 300.0, 1.5
    does = Services(_unit(W([eta, 2.0])), Restoration(q))
    usage, task = _calendar("2027-03-01"), _every(120, price)
    v = math.exp(-RHO * T)
    # int_0^T exp(-r s) 2 (w + s) / eta^2 ds, from an age w at its start.
    flat = -math.expm1(-RHO * T) / RHO
    rising = (flat - T * v) / RHO
    # The ages after each service: w <- (w + T) / 2, a geometric approach.
    right, w, at = 0.0, a0, 1.0  # (the cost, the age, the discount)
    for _ in range(3000):
        right += at * 5000.0 * 2.0 * (w * flat + rising) / eta**2
        at *= v
        right += at * price
        w = q * (w + T)
    value = task_value(
        task,
        does,
        usage,
        unit="years",
        age=a0,
        discount=0.07,
        for_ever=True,
    )
    got, precision = _ends(value)
    assert got == pytest.approx(right, abs=precision)
    # Never serviced again: a hazard that rises for ever.
    never = 5000.0 * 2.0 / eta**2 * (a0 / RHO + 1.0 / RHO**2)
    assert _ends(value, "without_task")[0] == pytest.approx(
        never, abs=precision
    )
    assert precision < 1e-4 * never


def test_a_service_overdue_for_ever_and_a_year():
    # A constant hazard, 2.5 times as high from 60 days after a service, the
    # service every 90 days: a year's failures by hand, and with none, the
    # higher hazard from the first 60 days on.
    lam, ratio, price = 0.5, 2.5, 700.0
    late = 60 / 365.25
    does = Services(
        _unit(E([lam])), HazardRatio(ratio, overdue_after=late, since=0.0)
    )
    usage, task = _calendar("2027-03-01"), _every(90, price)
    T = 90 / 365.25
    value = task_value(task, does, usage, unit="years", for_ever=True)
    more = value.eac_for_ever
    assert more["with_task"] == pytest.approx(
        (price + 5000.0 * lam * (late + ratio * (T - late))) / T,
        abs=more["precision"] + 1e-6,
    )
    assert more["without_task"] == pytest.approx(
        5000.0 * lam * ratio, abs=more["precision"] + 1e-6
    )
    value = task_value(
        task, does, usage, unit="years", discount=0.07, for_ever=True
    )
    got, precision = _ends(value)
    v = math.exp(-RHO * T)
    each = 5000.0 * lam * (
        _span(RHO, 0.0, late) + ratio * _span(RHO, late, T)
    ) + (v * price)
    assert got == pytest.approx(each / (1.0 - v), abs=precision)
    never = (
        5000.0
        * lam
        * (_span(RHO, 0.0, late) + ratio * math.exp(-RHO * late) / RHO)
    )
    assert _ends(value, "without_task")[0] == pytest.approx(
        never, abs=precision
    )
    assert precision < 1e-3 * got


def test_a_service_of_no_effect_costs_itself():
    # Its own cost alone, a sum over its dates; a year, three times it.
    task = _every(100, 90.0)
    value = task_value(
        task, Services(), _calendar(), discount=0.07, for_ever=True
    )
    v = 1.07 ** (-100 / 365.25)
    assert _ends(value)[0] == pytest.approx(90.0 * v / (1.0 - v), rel=1e-9)
    assert _ends(value, "without_task")[0] == 0.0
    value = task_value(task, Services(), _calendar(), for_ever=True)
    assert value.eac_for_ever["with_task"] == pytest.approx(90.0 * 3.6525)
    assert value.eac_for_ever["value"] == -value.eac_for_ever["with_task"]


# -- a replacement's year (UC-88, with no discount) ---------------------------


def test_a_replacement_s_year_on_weekday_shifts():
    # Every 30 days on weekday shifts of 16 h, the days walked one at a time
    # over the 210 that repeat: a life of two exponential stages has
    # M(t) = t / m - 1/4 + exp(-4 t / m) / 4 failures by t from new.
    mean, cu, price = 900.0, 4800.0, 600.0
    part = NonRepairable(
        surv.Gamma.from_params([2.0, 2.0 / mean]), unplanned_cost=cu
    )
    usage = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00")).forecast(
        "2026-11-16", "2027-02-01"
    )
    task = Task(
        "swap", every=Recurrence.every(30, "days", "2026-11-20"), cost=price
    )
    failures, day = 0.0, date(2026, 11, 20)
    for _ in range(7):
        hours = 0.0
        for _ in range(30):
            hours += 16.0 if day.weekday() < 5 else 0.0
            day += timedelta(days=1)
        failures += hours / mean - 0.25 * -math.expm1(-4.0 * hours / mean)
    years = 210 / 365.25
    value = task_value(task, Replaces(part), usage, for_ever=True)
    more = value.eac_for_ever
    assert more["with_task"] == pytest.approx(
        (7 * price + cu * failures) / years, rel=1e-6
    )
    # Run to failure: a failure every mean life, 5/7 of the days at 16 h.
    assert more["without_task"] == pytest.approx(
        cu / mean * 16.0 * 5.0 / 7.0 * 365.25, rel=1e-6
    )
    assert more["value"] == more["without_task"] - more["with_task"]
    assert more["precision"] < 2e-5 * more["with_task"]


def test_a_part_some_of_which_never_fail_costs_nothing_a_year_in_the_end():
    # Run to failure, one that never fails is reached in the end.
    part = NonRepairable(
        surv.Weibull.from_params([2.0, 2.0], lfp_p=0.6), unplanned_cost=1e3
    )
    value = task_value(
        _every(365, 100.0),
        Replaces(part),
        _calendar(),
        unit="years",
        for_ever=True,
    )
    assert value.eac_for_ever["without_task"] == 0.0
    # Replaced, a new one goes in each time, that may be of those that do.
    assert value.eac_for_ever["with_task"] > 100.0


# -- the window, the start and the length -------------------------------------

KINDS = {
    "a test, its device wearing out": (
        Finds(
            NonRepairable(W([3.0, 2.0])),
            demand_rate=0.4,
            consequence_cost=5e4,
            repair_cost=2e3,
            coverage=0.7,
        ),
        _every(150, 300.0),
        0.8,
    ),
    "an inspection that can miss": (
        Inspects(
            NonRepairable(W([2.0, 2.0]), planned_cost=2e3, unplanned_cost=9e3),
            pf_interval=0.5,
            detection_probability=0.8,
        ),
        _every(140, 90.0),
        0.5,
    ),
    "a service, its unit renewed": (
        Services(
            UnitPlan(W([2.0, 2.0]), "instant", prices=Prices(repair=5e3)),
            Restoration(0.5),
        ),
        _every(90, 200.0),
        1.0,
    ),
}


@pytest.mark.parametrize("kind", KINDS)
def test_for_ever_is_a_forecast_long_enough(kind):
    # At 60% a year next to nothing is left after 26 years (5e-6): the
    # window's own value, which needs no years repeated, is the same. And it
    # does not matter where the forecast ends.
    does, task, age = KINDS[kind]
    ask = dict(unit="years", age=age, discount=0.6)
    short = task_value(task, does, _calendar(), for_ever=True, **ask)
    longer = task_value(
        task, does, _calendar("2028-06-01"), for_ever=True, **ask
    )
    whole = task_value(task, does, _calendar("2053-01-01"), **ask)
    for side in ("with_task", "without_task", "value"):
        right = whole.total[side]
        for value in (short, longer):
            got, precision = _ends(value, side)
            assert precision < 3e-4 * whole.total["without_task"]
            assert got == pytest.approx(
                right, abs=precision + whole.precision + 1e-5 * abs(right)
            )


@pytest.mark.parametrize("kind", KINDS)
def test_a_year_in_the_long_run_is_a_late_year_of_a_long_forecast(kind):
    # And from another age, the same.
    does, task, age = KINDS[kind]
    value, other = (
        task_value(
            task, does, _calendar(), unit="years", age=start, for_ever=True
        ).eac_for_ever
        for start in (age, 2.0 * age)
    )
    gap = task._plain_gap()
    # Whole cycles of the dates, from some 14 years to some 28.
    n = round(14 * 365.25 / gap)
    ends = [START + timedelta(days=n * gap * k) for k in (1, 2)]
    early, late = (
        task_value(
            task, does, _calendar(end.isoformat()), unit="years", age=age
        ).total
        for end in ends
    )
    years = n * gap / 365.25
    for side in ("with_task", "without_task"):
        right = (late[side] - early[side]) / years
        assert value[side] == pytest.approx(right, rel=2e-4)
        assert other[side] == pytest.approx(right, rel=2e-4)


def test_dates_that_repeat_only_after_28_years():
    # The first Monday of every second month on weekday shifts: any few years
    # hold a week more or less than others, so its cost a year is not known
    # from one stretch of them. Against 160 years, which leave 2e-5 of it.
    part = NonRepairable(E([1e-4]), planned_cost=2e3, unplanned_cost=12e3)
    does = Inspects(part, pf_interval=240.0, detection_probability=0.8)
    first = Recurrence.monthly(
        weekday="Mon", nth=1, every=2, anchor="2026-12-01"
    )
    task = Task("round", every=first, cost=150.0)
    shifts = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"))
    ask = dict(unit="hours", discount=0.07)

    def value(to, **more):
        usage = shifts.forecast("2026-11-16", to)
        return task_value(task, does, usage, **ask, **more)

    ever, whole = value("2029-11-16", for_ever=True), value("2186-11-16")
    for side in ("with_task", "without_task"):
        got, precision = _ends(ever, side)
        assert precision < 3e-4 * got
        assert got == pytest.approx(
            whole.total[side], abs=precision + 2e-5 * got
        )


def test_a_few_units_that_outlast_the_rest_settle_late():
    # One in five lives some 6 years, the rest 1: half are gone in a year,
    # yet in the long run most of the time is spent in the few.
    life = surv.MixtureModel.from_params(
        surv.Weibull, [[1.0, 3.0], [6.0, 3.0]], [0.8, 0.2]
    )
    does = Finds(
        NonRepairable(life),
        demand_rate=0.4,
        consequence_cost=5e4,
        repair_cost=2e3,
    )
    task, ask = _every(365, 150.0), dict(unit="years", discount=0.25)
    ever = task_value(task, does, _calendar(), for_ever=True, **ask)
    whole = task_value(task, does, _calendar("2077-01-01"), **ask)
    for side in ("with_task", "without_task"):
        got, precision = _ends(ever, side)
        assert precision < 3e-4 * whole.total["without_task"]
        assert got == pytest.approx(
            whole.total[side], abs=precision + whole.precision
        )


@pytest.mark.parametrize("to", ["2028-01-01", "2028-08-15"])
@pytest.mark.parametrize(
    "a_year, rule",
    [
        (4, dict(weekday="Monday", nth=1, every=3, anchor="2027-01-01")),
        (12, dict(weekday="Monday", nth=1)),
        (12, dict(day=1)),
    ],
)
def test_a_year_of_first_mondays_is_not_always_52_weeks(to, a_year, rule):
    # A unit of a constant rate, made new at each date: so many services a
    # year in the long run, and its failures. Four quarters' first Mondays
    # are most often 52 weeks, as if there were 4.014 of them a year.
    part = UnitPlan(E([1 / 300]), "instant", prices=Prices(replace=100.0))
    value = task_value(
        Task("service", every=Recurrence.monthly(**rule), cost=1000.0),
        Services(part, Restoration(0.0)),
        _calendar(to),
        unit="days",
        for_ever=True,
    )
    assert value.eac_for_ever["with_task"] == pytest.approx(
        1000.0 * a_year + 100.0 * 365.25 / 300, rel=1e-6
    )


@pytest.mark.parametrize("seed", [20020, 20024])
def test_quarterly_mondays_drawn(seed):
    pytest.importorskip("mpmath")  # (accuracy.load() needs it)
    # Services that make a unit new on the first Monday of each quarter, a
    # year's cost and at a discount, against every state followed.
    for answer in load()["schedules.renewed_for_ever"].answers(seed):
        check = answer.check()
        assert not check.missed and not check.refused, str(check)


def test_how_many_dates_cost_the_same_a_year():
    # What each date costs repeats every 7 (a year holds 10 of them), and
    # what it costs before it has settled dies away.
    each = np.array([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0])
    n = np.arange(210)
    years, off = np.arange(211) / 10.0, np.zeros(211)

    def steady(costs, rate=0.0, off=off):
        paid = costs * np.exp(-rate * years[1:])
        by = np.append(0.0, np.cumsum(paid))
        clock = -np.exp(-rate * years) / rate if rate else years
        coming = _beyond._Coming.of(years, np.arange(800) / 10.0, rate)
        return _beyond._steady(by, clock, off, coming)

    a_year, apart, _ = steady(np.tile(each, 30))
    assert a_year == pytest.approx(10.0 * each.mean(), rel=1e-12)
    assert apart < 1e-10
    a_year, apart, _ = steady(np.tile(each, 30) + 50.0 * np.exp(-n / 6.0))
    assert abs(a_year - 10.0 * each.mean()) < apart < 1e-3
    # A cost that grows for ever is not said to have settled; at a discount
    # what is left of it is out by less than what it is said to be.
    rate, slope = 0.5, 0.2
    a_year, apart, _ = steady(1.0 + slope * n)
    assert apart > 0.1 * a_year
    a_year, apart, _ = steady(1.0 + slope * n, rate)
    m = np.arange(210, 4000)
    left = np.exp(-rate * years[-1]) / rate
    rest = float(np.sum((1.0 + slope * m) * np.exp(-rate * (m + 1) / 10.0)))
    assert abs(rest - a_year * left) < apart * left
    # Its own error counts less over more dates.
    a_year, _, error = steady(np.full(210, 2.0), off=np.full(211, 0.3))
    assert (a_year, error) == pytest.approx((20.0, 0.3 / 5.2))


@pytest.mark.parametrize("from_another_start, apart", [(3.0, 0), (3.3, 0.1)])
def test_dates_that_cost_the_same_have_settled_if_from_any_start(
    from_another_start, apart
):
    # Four dates a year, each at 3 with the task and at 2 without it.
    edges = np.arange(41) * _beyond._YEAR / 4

    def worth(other):
        each = [[from_another_start if other else 3.0], [2.0]]
        return _beyond.Spent(np.tile(each, edges.size))

    a_year, error, share = _beyond._settling(
        worth, edges, 0.0, np.zeros(2), np.arange(200) * _beyond._YEAR / 4
    )
    np.testing.assert_allclose(a_year, [12.0, 8.0], rtol=1e-12)
    np.testing.assert_allclose(error, [12 * apart, 0.0], atol=1e-12)
    assert share == pytest.approx(apart, abs=1e-12)


def test_the_answer_saves_as_plain_data():
    does, task, age = KINDS["a service, its unit renewed"]
    value = task_value(
        task,
        does,
        _calendar(),
        unit="years",
        age=age,
        discount=0.1,
        for_ever=True,
    )
    data = json.loads(json.dumps(value.to_dict()))
    assert data["eac_for_ever"] == value.eac_for_ever
    assert any("without end" in note for note in value.notes)
    # A window's value has none.
    value = task_value(task, does, _calendar(), unit="years", age=age)
    assert value.eac_for_ever is None


# -- refused ------------------------------------------------------------------


def test_a_hazard_that_rises_for_ever_has_no_yearly_cost(monkeypatch):
    # Repaired in place and never serviced, it fails more and more often.
    monkeypatch.setattr(_serviced_counts, "MAX_SERVICES", 200)
    does = Services(_unit(W([4.0, 2.0])), Restoration(0.5))
    with pytest.raises(NotImplementedError, match="no long-run average.*disc"):
        task_value(
            _every(120, 300.0), does, _calendar(), unit="years", for_ever=True
        )


def test_dates_too_many_to_follow_until_they_settle(monkeypatch):
    # Tested every day, a device that lasts 30 years: 200 tests (2,000 but
    # for this test) are some months of them.
    monkeypatch.setattr(_serviced_counts, "MAX_SERVICES", 200)
    does = Finds(
        NonRepairable(W([30.0, 2.0])), demand_rate=0.1, consequence_cost=1e5
    )
    with pytest.raises(NotImplementedError, match="200 dates.*less often"):
        task_value(
            _every(1, 5.0),
            does,
            _calendar(),
            unit="years",
            discount=0.07,
            for_ever=True,
        )


def test_what_is_simulated_has_no_value_for_ever():
    load = np.repeat([1.0, 2.0], 40)
    lives = 6.0 * np.random.default_rng(7).weibull(1.5, load.size) / load**2
    fitted = Condition(
        surv.WeibullPH.fit(lives, Z=load[:, None]),
        fresh=[1.0],
        stale=[2.0],
        lasts=0.5,
    )
    sold = Services(
        _unit(W([4.0, 2.0]), salvage=lambda age: 100.0), Restoration(0.5)
    )
    for does in (
        Services(_unit(W([4.0, 2.0])), fitted),
        sold,
    ):
        with pytest.raises(NotImplementedError, match="simulated"):
            task_value(
                _every(120, 300.0),
                does,
                _calendar(),
                unit="years",
                discount=0.07,
                for_ever=True,
            )
    with pytest.raises(NotImplementedError, match="simulated"):
        task_value(
            _every(120, 300.0),
            Services(_unit(W([4.0, 2.0])), Restoration(0.5)),
            _calendar(),
            unit="years",
            discount=0.07,
            for_ever=True,
            seed=1,
        )


def test_a_duty_that_changes_past_the_forecast_is_refused():
    # Shifts in the winter alone: no steady pace to go on at.
    winter = DutyPlan(
        Shifts("Mon-Fri", "06:00", "22:00"), season="Oct-Mar"
    ).forecast("2026-11-16", "2027-06-01")
    task = Task("t", every=Recurrence.every(6, "months", "2027-01-01"), cost=1)
    with pytest.raises(ValueError, match="steady pace.*season"):
        task_value(
            task,
            Finds(
                NonRepairable(E([1e-4])),
                demand_rate=1e-4,
                consequence_cost=1e5,
            ),
            winter,
            discount=0.07,
            for_ever=True,
        )


def test_prices_that_outgrow_the_discount_are_refused():
    with pytest.raises(ValueError, match="no lower than the escalation"):
        task_value(
            _every(120, 300.0),
            TRIP,
            _calendar(),
            unit="years",
            discount=0.03,
            escalation=0.05,
            for_ever=True,
        )
    # As fast as it, there is no discount left: a year's cost.
    value = task_value(
        _every(120, 300.0),
        TRIP,
        _calendar(),
        unit="years",
        discount=0.05,
        escalation=0.05,
        for_ever=True,
    )
    plain = task_value(
        _every(120, 300.0), TRIP, _calendar(), unit="years", for_ever=True
    )
    assert value.eac_for_ever["with_task"] == pytest.approx(
        plain.eac_for_ever["with_task"], rel=1e-9
    )
