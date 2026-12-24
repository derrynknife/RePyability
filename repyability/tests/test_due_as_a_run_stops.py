"""What falls due in running hours just as a run stops has fallen due then,
on Friday at 16:00, and not as the next run starts on Monday: whichever side
of it the running hours round to, on dates, in a part's months and on a
diagram, in every engine. Each answer is worked by hand from the shifts."""

import math
from datetime import datetime, timedelta

import numpy as np
import pytest
import surpyval as surv
from scipy.special import gammainc, gammaincc

from repyability import (
    NonRepairable,
    NonRepairableRBD,
    Opportunities,
    Opportunity,
    RepairableRBD,
)
from repyability.maintenance import (
    BlockPolicy,
    Inspection,
    Prices,
    UnitPlan,
)
from repyability.rbd import _compiled
from repyability.rbd._duty import PlannedLife
from repyability.schedule import (
    CalendarContext,
    Continuous,
    DutyPlan,
    DutySchedule,
    Recurrence,
    Replaces,
    Shifts,
    Task,
    Usage,
    UsageForecast,
    failures_by_period,
)
from repyability.utils.vectors import ROUNDED, running

W = surv.Weibull.from_params
ENGINES = [
    "python",
    pytest.param(
        "numba",
        marks=pytest.mark.skipif(
            not _compiled.available(), reason="numba is not installed"
        ),
    ),
]

# A 40-hour week, and one of five days round the clock.
DAYS = Shifts("Mon-Fri", "08:00", "16:00")
AROUND = Shifts("Mon-Fri", "00:00", 24.0)

#: Every 40 hours of the 40-hour week is each Friday at 16:00. In January to
#: March 2027 four fall in each month (January's last is Friday the 29th, its
#: weekend the end of the month).
FRIDAYS = (DAYS, "2027-01-04", "2027-04-01", 40.0, [4, 4, 4])
#: Every 24 hours of five days round the clock is the midnight after each of
#: them, while the plant runs on but for Friday's: in February to June, the
#: working days of each month, one of them the month before's last.
MIDNIGHTS = (AROUND, "2027-02-01", "2027-07-01", 24.0, [20, 22, 22, 21, 22])


def test_the_midnights_by_the_calendar():
    """The counts of ``MIDNIGHTS``, off the calendar."""
    day, counts = datetime(2027, 2, 1), [0] * 5
    while day < datetime(2027, 7, 1):
        due = day + timedelta(days=1)
        if day.weekday() < 5 and due < datetime(2027, 7, 1):
            counts[due.month - 2] += 1
        day += timedelta(days=1)
    assert counts == MIDNIGHTS[-1]


def on_shifts(task, shifts, start, stop, share):
    """A unit whose repairs cost nothing, its ``task`` at 1 each, on
    ``shifts`` worked a ``share`` of the time, and its calendar."""
    frame = UsageForecast.calendar(start, stop)
    duty = DutyPlan(shifts, utilisation=share).forecast(start, stop)
    unit = UnitPlan(
        W([400.0, 2.0]), "instant", tasks=(task,), prices=Prices(repair=0.0)
    )
    return unit, CalendarContext(frame, {"unit": duty}, unit="hours")


def month_ends(start, stop):
    """The hours from ``start`` to the end of each month until ``stop``."""
    first, last = (datetime.fromisoformat(d) for d in (start, stop))
    firsts = [datetime(2027, m, 1) for m in range(first.month + 1, 12)]
    ends = [d for d in firsts if d < last] + [last]
    return [(d - first).total_seconds() / 3600.0 for d in ends]


@pytest.mark.parametrize("share", [1.0, 0.9, 0.7])
@pytest.mark.parametrize("case", [FRIDAYS, MIDNIGHTS], ids=["stop", "day"])
class TestADiagram:
    def test_worked_out(self, case, share):
        shifts, start, stop, hours, right = case
        task = BlockPolicy(interval=hours * share, basis="operating", cost=1.0)
        unit, calendar = on_shifts(task, shifts, start, stop, share)
        got = unit.events_by_period(calendar, "month")
        np.testing.assert_array_equal(
            got.events.node_preventive["unit"], right
        )

    @pytest.mark.parametrize("policy", [BlockPolicy, Inspection])
    @pytest.mark.parametrize("engine", ENGINES)
    def test_simulated(self, case, share, policy, engine):
        shifts, start, stop, hours, right = case
        task = policy(interval=hours * share, basis="operating", cost=1.0)
        unit, calendar = on_shifts(task, shifts, start, stop, share)
        diagram = unit.diagram(calendar)
        by_then = [
            diagram.cost(
                end,
                mc_samples=1,
                seed=1,
                engine=engine,
                control_variate=False,
            ).sample_mean
            for end in month_ends(start, stop)
        ]
        assert np.diff(by_then, prepend=0.0) == pytest.approx(right)


@pytest.mark.parametrize("engine", ENGINES)
def test_a_run_ends(engine):
    """Every 100 hours, in shifts of 7 h 20 min: nine in 26 weeks, the 11th
    (1,100 hours) as the 150th shift stops. The simulation once found the same
    due again and again as a shift stopped, and never ended."""
    task = BlockPolicy(interval=100.0, basis="operating", cost=1.0)
    unit, calendar = on_shifts(
        task,
        Shifts("Mon-Fri", "08:00", "15:20"),
        "2027-01-04",
        "2027-07-05",
        1.0,
    )
    # 26 weeks of 5 shifts of 7 1/3 h: 953 1/3 h.
    got = unit.diagram(calendar).cost(
        182 * 24.0, mc_samples=1, seed=1, engine=engine, control_variate=False
    )
    assert got.sample_mean == pytest.approx(9.0)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("repair", ["instant", 2.0], ids=["instant", "2 h"])
def test_a_unit_put_in_while_the_plant_stands_may_be_dead(engine, repair):
    """Changed every Monday at 00:00, before the week's first run, for units
    3 in 10 of which are dead on arrival, each found and changed at once: 12
    changes (the first unit's among them), each with 0.3 / 0.7 failures. The
    dead unit's failure once fell as the last run stopped, before the unit
    was there."""
    start, stop = "2027-01-04", "2027-04-01"
    frame = UsageForecast.calendar(start, stop)
    duty = DutyPlan(DAYS).forecast(start, stop)
    unit = {
        "reliability": W([1e7, 2.0], f0=0.3),
        "repairability": (
            repair
            if repair == "instant"
            else surv.ExactEventTime.from_params(repair)
        ),
        "preventive": {
            "policy": "block",
            "interval": 168.0,
            "duration": "instant",
        },
    }
    diagram = CalendarContext(frame, {"a": duty}).diagram(
        RepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
    )
    runs = 1_000
    got = diagram.availability(
        12 * 168.0,
        mc_samples=runs,
        seed=1,
        engine=engine,
        control_variate=False,
    )
    # Each change's failures are geometric: mean p / q, variance p / q^2.
    error = math.sqrt(12 * 0.3 / 0.7**2 / runs)
    assert got.system_failures / runs == pytest.approx(
        12 * 0.3 / 0.7, abs=5.0 * error
    )
    down = 0.0 if repair == "instant" else repair
    assert got.system_downtime == pytest.approx(down * got.system_failures)


@pytest.mark.parametrize("share", [1.0, 0.9, 0.8, 0.75])
def test_a_reading_reached_as_the_week_ends(share):
    """80 hours a week at a share of the time: so many whole weeks' reading
    is reached as the last of them ends, on its Friday at 22:00."""
    duty = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"), utilisation=share)
    forecast = duty.forecast("2027-01-04", "2028-01-10")
    for weeks in range(1, 53):
        got = forecast.when(hours=80.0 * share * weeks).moment
        friday = datetime(2027, 1, 8, 22) + timedelta(weeks=weeks - 1)
        assert got == friday, weeks


def test_dues_that_meet_each_friday_s_stop():
    """Every 4 hours of a 40-hour week run 70% of the time (28 hours): seven
    a week, the last as Friday's run stops."""
    forecast = DutyPlan(DAYS, utilisation=0.7).forecast(
        "2027-01-04", "2028-01-03"
    )
    due = forecast.due(Usage(4.0, "hours"), 0.0).moments
    assert len(due) == 7 * 52
    for week in range(52):
        friday = datetime(2027, 1, 8, 16) + timedelta(weeks=week)
        assert due[7 * week + 6] == friday


def test_a_stop_after_the_forecast_s_end_is_at_an_outage_before_the_run_s():
    """The forecast ends on Friday at 10:00, partway through a run to 22:00
    that an outage cuts at 12:00."""
    duty = DutyPlan(
        Shifts("Mon-Fri", "06:00", "22:00"),
        outages=[("2027-03-05 12:00", "2027-03-08")],
    )
    forecast = duty.forecast("2027-03-01", "2027-03-05 10:00")
    # 4 days of 16 h, and 3 h into Friday's run.
    got = forecast.when(hours=67.0)
    assert got.moment == datetime(2027, 3, 5, 9)
    assert got.next_stop_after == datetime(2027, 3, 5, 12)


# ------------------------------------------------------------ a part's months


def lasting(planned=100.0):
    """A part that all but never fails, changed at ``planned``."""
    life = surv.Exponential.from_params([1e-9])
    return NonRepairable(life, planned_cost=planned, unplanned_cost=1000.0)


@pytest.mark.parametrize("resets", [True, False])
@pytest.mark.parametrize("share", [1.0, 0.9, 0.7])
def test_a_part_changed_as_each_week_ends(share, resets):
    """Changed each Friday at 16:00, four in each month, for 100 then: each
    month's present value is its Fridays'. They were once counted, and
    priced, as Monday's run started."""
    forecast = DutyPlan(DAYS, utilisation=share).forecast(
        "2027-01-04", "2027-04-01"
    )
    got = failures_by_period(
        lasting(),
        forecast,
        "month",
        every=40.0 * share,
        resets=resets,
        discount=0.2,
        npv_tolerance=1e-6,  # each month's, to less than is checked below
        seed=1,
        mc_samples=200,
    )
    assert got.expected_planned == pytest.approx([4, 4, 4], abs=1e-5)
    start = datetime(2027, 1, 4)
    right = np.zeros(3)
    for week in range(12):
        friday = datetime(2027, 1, 8, 16) + timedelta(weeks=week)
        years = (friday - start).total_seconds() / 86400.0 / 365.25
        right[friday.month - 1] += 100.0 * 1.2**-years
    assert got.expected_npv == pytest.approx(right, rel=1e-5)
    # The runs' own, discounted a change at a time, are the same to rounding.
    assert got.npv_low == pytest.approx(right, rel=1e-6)
    assert got.npv_high == pytest.approx(right, rel=1e-6)


def test_due_as_a_month_ends_is_in_the_next_though_nothing_runs_in_it():
    """Run round the clock to the end of January, shut all February: every
    744 running hours falls due at midnight on 1 February, and then as March
    ends, as the forecast does: a date of its, and in none of its months."""
    duty = DutyPlan(Continuous(), outages=[("2027-02-01", "2027-03-01")])
    forecast = duty.forecast("2027-01-01", "2027-04-01")
    hours = Usage(744.0, "hours")
    assert forecast.due(hours, 0.0).moments == (
        datetime(2027, 2, 1),
        datetime(2027, 4, 1),
    )
    got = failures_by_period(
        lasting(), forecast, "month", every=744.0, resets=False
    )
    assert got.expected_planned == pytest.approx([0, 1, 0], abs=1e-5)
    frame = UsageForecast.calendar("2027-01-01", "2027-04-01")
    unit = UnitPlan(
        surv.Exponential.from_params([1e-9]),
        "instant",
        BlockPolicy(interval=744.0, basis="operating", cost=1.0),
    )
    context = CalendarContext(frame, {"unit": forecast}, unit="hours")
    got = unit.events_by_period(context, "month")
    np.testing.assert_array_equal(
        got.events.node_preventive["unit"], [0, 1, 0]
    )


#: Eight hours a day, every day: 248 hours in January, 224 in February.
DAILY = Shifts("Mon-Sun", "08:00", "16:00")
#: A life of which many end in the first minutes, of mean 500 hours.
SHAPE, MEAN = 0.2, 500.0
STEEP = surv.Gamma.from_params([SHAPE, SHAPE / MEAN])


def renewals(hours: float) -> float:
    """How many parts of the life ``STEEP`` fail, one put in after another,
    in so many hours from new: so many such lives in a row are a gamma life of
    as many times the shape."""
    lives = SHAPE * np.arange(1, 400)
    return float(gammainc(lives, hours * SHAPE / MEAN).sum())


@pytest.mark.parametrize("dead", [0.0, 0.1])
def test_a_part_put_in_as_the_last_run_stops_runs_from_the_next(dead):
    """Changed every 248 running hours whatever fails: on 31 January at 16:00,
    as the last run of the month stops. The new part runs none of them in
    January, and all of February's 224; March has 24 on it before the change
    that is due on the 3rd, and 224 after. Each part put in may be dead on
    arrival, and is then changed where it is put in."""
    life = surv.Gamma.from_params([SHAPE, SHAPE / MEAN], f0=dead)
    part = NonRepairable(life, planned_cost=100.0, unplanned_cost=1000.0)
    got = failures_by_period(
        part,
        DutyPlan(DAILY).forecast("2027-01-01", "2027-04-01"),
        "month",
        every=248.0,
        resets=False,
        discount=0.1,
        seed=1,
        mc_samples=200,
    )
    # (Before each part that works, those dead on arrival.)
    each = 1.0 / (1.0 - dead)
    january, february = renewals(248.0), renewals(224.0)
    failures = each * np.array([january, february, january])
    failures += (each - 1.0) * np.array([2.0, 0.0, 1.0])
    assert got.expected_planned == pytest.approx([1.0, 0.0, 1.0], abs=1e-9)
    assert got.expected_failures == pytest.approx(failures, rel=1e-4)
    lasts = [float(gammaincc(SHAPE, h * SHAPE / MEAN)) for h in (248, 224)]
    none = np.cumprod([lasts[0] / each**2, lasts[1], lasts[0] / each])
    assert got.probability == pytest.approx(1.0 - none, rel=1e-6)
    # Each month's present value: what it costs, as some time in it.
    worth = got.expected_npv / got.expected_cost
    ends = np.array([0.0, 31.0, 59.0, 90.0]) / 365.25
    assert np.all(worth < 1.1 ** -ends[:-1])
    assert np.all(worth > 1.1 ** -ends[1:])


def test_parts_that_fail_as_they_are_due_each_friday():
    """Of the life ``STEEP``, but failing at 40 hours if they get there, and
    changed every 40 hours, each Friday at 16:00: the part that gets to one
    fails then, in that week, and is changed. The next, put in as the week
    ends, runs from Monday."""
    diagram = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {"a": surv.ExactEventTime.from_params([40.0]), "b": STEEP},
    )
    got = failures_by_period(
        NonRepairable(diagram, planned_cost=100.0, unplanned_cost=1000.0),
        DutyPlan(DAYS).forecast("2027-01-04", "2027-02-01"),
        "week",
        every=40.0,
        resets=False,
    )
    each = renewals(40.0) + float(gammaincc(SHAPE, 40.0 * SHAPE / MEAN))
    assert got.expected_failures == pytest.approx([each] * 4, rel=1e-5)
    assert got.expected_planned == pytest.approx([1.0] * 4, abs=1e-9)


@pytest.mark.parametrize("resets", [True, False])
@pytest.mark.parametrize("dead", [0.0, 0.1])
def test_what_is_due_while_the_plant_stands_as_the_forecast_starts(
    resets, dead
):
    """From a Saturday, on shifts from Monday to Friday, changed every 40
    hours: a new part is not due, and has nothing done to it, or to be paid,
    until it runs on Monday; one of 40 hours or more is changed at once, where
    its age is what counts."""
    life = surv.Gamma.from_params([SHAPE, SHAPE / MEAN], f0=dead)
    part = NonRepairable(life, planned_cost=100.0, unplanned_cost=1000.0)
    forecast = DutyPlan(DAYS).forecast("2027-01-02", "2027-01-05")
    each = 1.0 / (1.0 - dead)
    for age, due in ((0.0, 0.0), (55.0, 1.0)) if resets else ((0.0, 0.0),):
        got = failures_by_period(
            part,
            forecast,
            "day",
            every=40.0,
            resets=resets,
            age=age,
            discount=0.1,
            seed=1,
            mc_samples=200,
        )
        # Those dead on arrival, of the parts put in at the start: the new
        # one, or the one it is changed for.
        monday = each * renewals(8.0)
        assert got.expected_planned == pytest.approx([due, 0, 0], abs=1e-15)
        assert got.expected_failures == pytest.approx(
            [each - 1.0, 0.0, monday], rel=1e-4, abs=1e-15
        )
        at_once = 100.0 * due + 1000.0 * (each - 1.0)
        assert got.expected_npv[:2] == pytest.approx([at_once, 0.0])


def test_a_calendar_s_stop_as_the_last_run_stops():
    """A stop every 248 running hours, at which the part is changed: in
    January as above, with next to no part failed by it."""
    part = NonRepairable(
        W([1000.0, 8.0]), unplanned_cost=1e6, opportunity_cost=1.0
    )
    stops = Opportunities([Opportunity("stop", period=248.0)], any_day=False)
    got = failures_by_period(
        part,
        DutyPlan(DAILY).forecast("2027-01-01", "2027-03-01"),
        "month",
        calendar=part.optimal_opportunity_policy(stops),
    )
    fails = [-math.expm1(-((h / 1000.0) ** 8)) for h in (248.0, 224.0)]
    assert got.expected_planned == pytest.approx([1.0, 0.0], abs=1e-4)
    assert got.expected_failures == pytest.approx(fails, rel=1e-3)
    assert got.probability == pytest.approx(
        [fails[0], 1.0 - (1.0 - fails[0]) * (1.0 - fails[1])], rel=1e-3
    )


@pytest.mark.parametrize(
    "policy",
    [{}, {"every": 744.0, "resets": True}, {"every": 744.0, "resets": False}],
    ids=["run to failure", "at an age", "on fixed times"],
)
def test_a_part_that_fails_as_a_month_ends(policy):
    """Parts that last 744 hours each: run round the clock, the first of them
    fails at midnight on 1 February, in February, and the second 744 hours on,
    on 4 March; on a plant that stops as January does and stands all February,
    the first is in February too, and the second as March ends, in none. A
    failure comes before what is due at the same instant: nothing is left to
    change at an age, and on fixed times the new part is changed as well."""
    part = NonRepairable(
        surv.ExactEventTime.from_params([744.0]),
        planned_cost=1.0,
        unplanned_cost=10.0,
    )
    shut = DutyPlan(Continuous(), outages=[("2027-02-01", "2027-03-01")])
    for duty, right in (
        (DutyPlan(Continuous()), [0.0, 1.0, 1.0]),
        (shut, [0.0, 1.0, 0.0]),
    ):
        got = failures_by_period(
            part, duty.forecast("2027-01-01", "2027-04-01"), "month", **policy
        )
        assert got.expected_failures == pytest.approx(right, abs=1e-9)
        assert got.probability == pytest.approx([0.0, 1.0, 1.0], abs=1e-9)
        if policy:
            planned = np.zeros(3) if policy["resets"] else right
            assert got.expected_planned == pytest.approx(planned, abs=1e-9)


# ------------------------------------------------------------- counts of runs


def test_a_run_that_starts_with_a_month_is_the_month_s():
    """A run of five days from each Monday at 00:00: 1 February and 1 March
    2027 are Mondays, and their runs start in those months, for a part whose
    life is counted in starts as for the usage itself (the part's month once
    took the next one's first start)."""
    duty = DutyPlan(Shifts("Mon", "00:00", 120.0))
    forecast = duty.forecast("2027-02-01", "2027-07-01")
    mondays = [4, 5, 4, 5, 4]
    np.testing.assert_array_equal(
        forecast.by_period("month").usage["starts"], mondays
    )
    part = NonRepairable(surv.Exponential.from_params([1.0]))
    got = failures_by_period(part, forecast, "month", unit="starts")
    assert got.expected_failures == pytest.approx(mondays, rel=1e-6)


def test_a_part_put_in_as_a_run_starts_has_that_start():
    """A part that lasts four starts and fails at its fifth, changed at 00:00
    on the first of each month, 1 March 2027 a Monday whose run starts then:
    February's part has its four Mondays, and March's its five."""
    duty = DutyPlan(Shifts("Mon", "00:00", 120.0))
    forecast = duty.forecast("2027-02-01", "2027-04-01")
    part = NonRepairable(
        W([4.5, 300.0]), planned_cost=1.0, unplanned_cost=10.0
    )
    task = Task("change", every=Recurrence.monthly(day=1), cost=1.0)
    got = failures_by_period(
        Replaces(part), forecast, "month", unit="starts", task=task
    )
    assert got.expected_failures == pytest.approx([0.0, 1.0], abs=1e-6)


# --------------------------------------------------------- the rule on its own


def test_a_task_done_on_a_day_its_rule_leaves_out_says_what_to_do():
    """Every four weeks from a Monday, never on a weekend, and every 40 hours
    of Saturday shifts: done on a Saturday it would count on from one, and
    fall on Saturdays only."""
    forecast = DutyPlan(Shifts("Sat", "06:00", "22:00")).forecast(
        "2027-01-04", "2027-06-01"
    )
    task = Task(
        "oil",
        every=Recurrence.every(
            4, "weeks", "2027-01-04", excluding=["Sat", "Sun"]
        ),
        also=Usage(40, "hours"),
        last_done="2027-01-04",
        last_done_reading=0,
    )
    with pytest.raises(ValueError) as refused:
        task.due("2027-01-04", "2027-06-01", usage=forecast)
    words = str(refused.value)
    assert "Task 'oil' is done on 23 Jan 2027" in words
    assert "falls only on Saturday" in words
    assert "resets=False" in words


def test_running_totals_keep_their_digits():
    """Each to within its own rounding of the exact sum, where a plain running
    sum drifts."""
    steps = np.tile([0.9 * 16.0, 0.0, 0.7 / 3.0], (2, 20_000))
    steps[1] *= 1e-3
    got = running(steps)
    for row, total in zip(steps, got):
        for k in (0, 7, 4_999, 59_999):
            exact = math.fsum(row[: k + 1])
            assert abs(total[k] - exact) <= 2.0 * np.spacing(exact)
    drift = abs(np.cumsum(steps[0])[-1] - math.fsum(steps[0]))
    assert drift > 2.0 * np.spacing(got[0, -1])


def test_the_first_moment_a_plan_reaches_its_hours():
    """8 hours a day at 70%, for three days: 5.6 hours a day, whatever 3 *
    5.6 rounds to. A moment that only rounding tells from a whole second of
    the clock is that second, and one further off is left as it is."""
    plan = DutySchedule(
        "hours",
        (0.0, 8.0, 24.0, 32.0, 48.0, 56.0),
        (0.7, 0.0, 0.7, 0.0, 0.7, 0.0),
    )
    life = PlannedLife(W([100.0, 2.0]), plan)
    day = 0.7 * 8.0
    for k, stop in ((1, 8.0), (2, 32.0), (3, 56.0)):
        for y in (day * k, day * k * (1 + 1e-13), day * k * (1 - 1e-13)):
            assert life.inverse(y) == stop
            assert life.inverses(np.array([y]))[0] == stop
        past = day * k * (1.0 + 4.0 * ROUNDED)
        assert life.inverse(past) > stop
    # 3 h into the second day's run, and a thousandth of a second after.
    assert life.inverse(day + 0.7 * 3.0) == 27.0
    later = 1e-3 / 3600.0
    got = life.inverse(day + 0.7 * (3.0 + later))
    assert got == pytest.approx(27.0 + later, abs=1e-12)
    assert life.inverse(3 * day * (1 + 1e-9)) == math.inf


@pytest.mark.parametrize("age", [44.0, 95.0])
def test_a_part_past_its_age_is_replaced_at_once_and_then_as_runs_stop(age):
    # Replaced as the forecast starts, and then at 40 h of running, as each
    # week's run stops on Friday: twice in the first week, not twice in the
    # second.
    part = NonRepairable(
        surv.Weibull.from_params([1e6, 8.0]),
        planned_cost=1.0,
        unplanned_cost=5.0,
    )
    weeks = DutyPlan(Shifts("Mon-Fri", "06:00", "14:00"))
    found = failures_by_period(
        part,
        weeks.forecast("2027-01-04", "2027-02-01"),
        "week",
        every=40.0,
        resets=True,
        unit="hours",
        age=age,
    )
    assert found.expected_planned == pytest.approx([2.0, 1.0, 1.0, 1.0])


def test_a_week_that_ends_as_the_next_run_starts():
    """A run every working day from midnight to 08:00, of which seven in ten
    start: 3.5 starts a week, and a change every 7 falls due at the last start
    of every second week, on Friday, so in that week. The next run starts just
    as the week ends, on Monday, and nothing has run since Friday whatever the
    starts up to then add up to."""
    part = NonRepairable(W([1e6, 8.0]), planned_cost=1.0, unplanned_cost=5.0)
    nights = DutyPlan(Shifts("Mon-Fri", "00:00", "08:00"), utilisation=0.7)
    weeks = nights.forecast("2027-01-04", "2027-06-21")
    found = failures_by_period(
        part, weeks, "week", every=7.0, resets=True, unit="starts"
    )
    assert found.expected_planned == pytest.approx([0.0, 1.0] * 12)
    # In hours of running too: 28 a week, and a change every 56.
    found = failures_by_period(
        part, weeks, "week", every=56.0, resets=True, unit="hours"
    )
    assert found.expected_planned == pytest.approx([0.0, 1.0] * 12)
