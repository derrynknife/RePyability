"""A test that misses or takes the device off line (UC-89 in
``repyability/schedule/README.md``): ``Finds(coverage=, duration=)``,
checked against the device's Markov chain written out here.
"""

import numpy as np
import pytest
import surpyval as surv
from scipy.linalg import expm

from repyability import NonRepairable, failure_finding_window
from repyability.schedule import (
    DutyPlan,
    Finds,
    Recurrence,
    Shifts,
    Task,
    Usage,
    UsageForecast,
    task_value,
)
from repyability.tests._recorded import ROUNDING, as_recorded

LAM, DEMAND, CONSEQUENCE, REPAIR = 0.1, 0.5, 250_000.0, 3_000.0
TESTS = [d / 365.25 for d in (46, 227, 411, 593, 777, 958)]
WINDOW = 1096 / 365.25


def _value(**options):
    task = Task(
        "trip test",
        every=Recurrence.every(6, "months", "2027-01-01"),
        cost=400.0,
    )
    finds = Finds(
        NonRepairable(surv.Exponential.from_params([LAM])),
        demand_rate=DEMAND,
        consequence_cost=CONSEQUENCE,
        repair_cost=REPAIR,
        **options,
    )
    usage = UsageForecast.calendar("2026-11-16", "2029-11-16")
    return task_value(task, finds, usage, unit="years")


def _chain(coverage, duration):
    """The trip as a chain in years: working, failed where a test sees
    it, failed where none does; failures at LAM split by the coverage, a
    demand showing either and having it repaired, a test making the seen
    kind new. While a test runs nothing moves. The failed time (outside
    tests), the failures found and the time in tests."""
    Q = np.array(
        [
            [-LAM, coverage * LAM, (1 - coverage) * LAM],
            [DEMAND, -DEMAND, 0.0],
            [DEMAND, 0.0, -DEMAND],
        ]
    )
    p = np.array([1.0, 0.0, 0.0])
    t, failed, found, testing = 0.0, 0.0, 0.0, 0.0
    marks = [(s, "test") for s in TESTS] + [(WINDOW, "end")]
    for at, what in marks:
        span = at - t
        if span > 0.0:
            # The failed time over the stretch: the chain's integral.
            n = 400
            grid = np.linspace(0.0, span, n + 1)
            ps = np.array([p @ expm(Q * g) for g in grid])
            down = ps[:, 1] + ps[:, 2]
            failed += np.trapezoid(down, grid)
            p = ps[-1]
        if what == "test":
            found += p[1]
            p = np.array([p[0] + p[1], 0.0, p[2]])
            stop = min(at + duration, WINDOW)
            testing += stop - at
            t = stop
        else:
            t = at
    return failed, found, testing


@pytest.mark.parametrize(
    "coverage, duration", [(1.0, 0.0), (0.9, 0.0), (0.5, 0.0), (0.9, 2 / 8766)]
)
def test_against_the_chain(coverage, duration):
    value = _value(coverage=coverage, duration=duration)
    failed, found, testing = _chain(coverage, duration)
    total = value.total
    assert total["found"] == pytest.approx(found, rel=1e-5)
    assert total["failures_with"] == pytest.approx(
        DEMAND * (failed + testing), rel=1e-5
    )
    assert total["unavailability_with"] * WINDOW == pytest.approx(
        failed + testing, rel=1e-5
    )
    # Undiscounted, each side's cost by hand from the chain.
    with_task = (
        400.0 * 6
        + REPAIR * found
        + (CONSEQUENCE + REPAIR) * DEMAND * failed
        + CONSEQUENCE * DEMAND * testing
    )
    assert total["with_task"] == pytest.approx(with_task, rel=1e-5)


def test_uc89_still_worth_it():
    value = _value(coverage=0.9, duration=2 / 8766)
    plain = _value()
    assert value.total["value"] < plain.total["value"]
    assert value.total["value"] == pytest.approx(19_966.49, abs=0.01)
    assert value.total["with_task"] == pytest.approx(13_965.08, abs=0.01)


def test_a_test_that_sees_nothing_is_no_test():
    value = _value(coverage=1e-12)
    assert value.total["found"] == pytest.approx(0.0, abs=1e-9)
    assert value.total["failures_with"] == pytest.approx(
        value.total["failures_without"], rel=1e-6
    )


@pytest.mark.parametrize(
    "options, match",
    [
        ({"coverage": 0.0}, "coverage"),
        ({"coverage": 1.5}, "coverage"),
        ({"duration": -1.0}, "duration"),
        ({"duration": 0.6}, "closer"),
    ],
)
def test_refusals(options, match):
    with pytest.raises(ValueError, match=match):
        _value(**options)


def _window(start, end, first, duration):
    task = Task("test", every=Recurrence.every(6, "months", first), cost=400.0)
    finds = Finds(
        NonRepairable(surv.Exponential.from_params([LAM])),
        demand_rate=DEMAND,
        consequence_cost=CONSEQUENCE,
        duration=duration,
    )
    usage = UsageForecast.calendar(start, end)
    plain = task_value(
        task,
        Finds(finds.device, demand_rate=DEMAND, consequence_cost=CONSEQUENCE),
        usage,
        unit="years",
    )
    return task_value(task, finds, usage, unit="years"), plain


def _failed(*runs):
    """The time the device is failed, in years, over runs of so many days
    in service, each from new: a demand shows a failure and has it
    repaired."""
    both, years = LAM + DEMAND, np.array(runs) / 365.25
    return LAM / both * np.sum(years + np.expm1(-both * years) / both)


def test_a_test_at_the_start_is_off_line_too():
    # Tests on 1 January and 1 July 2027, 30 days each: both off line, and
    # every demand that comes then is one missed.
    value, _ = _window("2027-01-01", "2028-01-01", "2027-01-01", 30 / 365.25)
    right = _failed(151, 154) + 60 / 365.25
    assert value.total["failures_with"] == pytest.approx(DEMAND * right, 1e-7)
    assert value.total["unavailability_with"] == pytest.approx(
        right / (365 / 365.25), rel=1e-7
    )


def test_a_demand_during_a_test_costs_when_it_comes():
    # A test of 10 days on 27 January: 5 of them in February. The trip never
    # fails (once in 1e15 years: at 1e-9 a year its failures would be worth
    # 5e-7, more than the value is out), so the demands in the test are all
    # there is to pay.
    never = surv.Exponential.from_params([1e-15])
    finds = Finds(
        NonRepairable(never),
        demand_rate=DEMAND,
        consequence_cost=CONSEQUENCE,
        duration=10.0 / 365.25,
    )
    task = Task("long test", every=Recurrence.on(["2027-01-27"]), cost=0.0)
    usage = UsageForecast.calendar("2027-01-01", "2027-03-01")
    ask = dict(unit="years", period="month")
    each = DEMAND * CONSEQUENCE / 365.25
    plain = task_value(task, finds, usage, **ask)
    assert plain.with_task == pytest.approx([5.0 * each, 5.0 * each], 1e-5)
    # At 50% a year, each day's from when it comes (10 days are 1.1% of it).
    worth = task_value(task, finds, usage, discount=0.5, **ask)
    rate = np.log(1.5) / 365.25
    days = np.array([26.0, 31.0, 36.0])
    paid = each * -np.diff(np.exp(-rate * days)) / rate
    assert worth.with_task == pytest.approx(paid, rel=1e-3)
    assert worth.total["with_task"] == pytest.approx(
        paid.sum(), abs=worth.precision
    )


def _on_weekdays(every, hours, **task):
    """What a trip that fails once in 1,000 hours is worth testing on a plant
    that runs on weekdays, 06:00 to 22:00, by the day from Monday 4 January
    to the Monday after. Only a test finds a failure, off line for so many
    ``hours``."""
    return task_value(
        Task("test", every=every, cost=0.0, **task),
        Finds(
            NonRepairable(surv.Exponential.from_params([1e-3])),
            demand_rate=1e-4,
            consequence_cost=1.0,
            duration=hours,
            demands_reveal=False,
        ),
        DutyPlan(background=Shifts("Mon-Fri", "06:00", "22:00")).forecast(
            "2027-01-04", "2027-01-12"
        ),
        unit="hours",
        period="day",
    )


def test_a_weekend_in_the_middle_of_a_test_is_off_line():
    """A test of 2 h due at 79 running hours: one hour of it on Friday night
    and one on Monday morning. The trip is off line all the weekend, when the
    plant does not run."""
    rate = 1e-3
    found = _on_weekdays(Usage(79.0, "hours"), 2.0, last_done_reading=0.0)

    def failed(a, b):
        """The time failed from ``a`` to ``b`` hours after it was new."""
        return (b - a) - (np.exp(-rate * a) - np.exp(-rate * b)) / rate

    np.testing.assert_allclose(
        found.unavailability_with,
        [
            *(failed(16.0 * d, 16.0 * (d + 1)) / 16.0 for d in range(4)),
            (failed(64.0, 79.0) + 1.0) / 16.0,
            1.0,
            1.0,
            (1.0 + failed(0.0, 15.0)) / 16.0,
        ],
        rtol=1e-6,
    )
    # Never tested, it is as likely to have failed as when it last ran.
    np.testing.assert_allclose(
        found.unavailability_without[5:7], -np.expm1(-rate * 80.0), rtol=1e-6
    )


@pytest.mark.parametrize(
    "due, hours, saturday, sunday",
    [
        # Over just as the plant stops for the weekend: back, and as new.
        (78.0, 2.0, 0.0, 0.0),
        # On a day of the weekend: until then as Friday left it, and after
        # it as new; or off line, for the first hours that the plant runs.
        ("2027-01-09", 0.0, 0.0, 0.0),
        ("2027-01-10", 0.0, None, 0.0),
        ("2027-01-09", 2.0, 1.0, 1.0),
        ("2027-01-10", 2.0, None, 1.0),
        ("2027-01-11", 0.0, None, None),
    ],
)
def test_a_day_it_does_not_run_is_as_the_tests_by_then_leave_it(
    due, hours, saturday, sunday
):
    if isinstance(due, str):
        found = _on_weekdays(Recurrence.on([due]), hours)
    else:
        found = _on_weekdays(Usage(due, "hours"), hours, last_done_reading=0)
    friday = -np.expm1(-1e-3 * 80.0)
    right = [friday if x is None else x for x in (saturday, sunday)]
    np.testing.assert_allclose(
        found.unavailability_with[5:7], right, rtol=1e-6, atol=1e-12
    )


def test_a_test_past_the_window_counts_its_time_inside():
    # A test on 1 July 2027, 30 days, with the window ending 15 July: 14
    # days off line, costed and counted alike, after 1 January's 30.
    value, plain = _window(
        "2026-12-01", "2027-07-15", "2027-01-01", 30 / 365.25
    )
    for found, right in (
        (value, _failed(31, 151) + 44 / 365.25),
        (plain, _failed(31, 181, 14)),
    ):
        missed = DEMAND * right
        assert found.total["failures_with"] == pytest.approx(missed, rel=1e-6)
        assert found.total["with_task"] == pytest.approx(
            2 * 400.0 + CONSEQUENCE * missed, rel=1e-6
        )


# dev's values before coverage and duration (0.21's development, at
# 6de0a36), to the digits another processor changes: a test that sees
# every failure and takes no time is the model as it was. The precisions are
# the difference of two grids, which have a point at each time asked for
# since: they were 0.0015364675545193052, 0.0008245479628174457 and
# 0.0016295059555165858; and the last time failed and its cost were
# 0.11761436427383407 and 3803.4716631485458, further from a finer grid's
# 0.11761436427389806 and 3803.4716631501456.
_DEV = {
    "trip True 0.07": {
        "present_value": [3168.023456851148],
        "failed_time": [0.10534992043097213],
        "failures_found": [0.16159198709042188],
        "found_at_tests": [
            0.043196963219713336,
            0.04319696321971348,
            0.07519806065099506,
        ],
        "cost": [3555.148431733165],
        "precision": [0.0006894337666457639],
    },
    "weibull True 0.07": {
        "present_value": [3052.6694651508888],
        "failed_time": [0.10182158938189416],
        "failures_found": [0.14652249021096214],
        "found_at_tests": [
            0.03425821059013275,
            0.037568817894160667,
            0.0746954617266687,
        ],
        "cost": [3441.6896619002177],
        "precision": [0.0014669003238834688],
    },
    "weibull False 0.0": {
        "present_value": [3803.4716631500837],
        "failed_time": [0.11761436427389559],
        "failures_found": [0.17540837086846262],
        "found_at_tests": [
            0.03863594642987933,
            0.04238028469207755,
            0.09439213974650573,
        ],
        "cost": [3803.4716631500837],
        "precision": [0.0007351215025597213],
    },
    "uc54 True": {
        # The present values weigh the time failed between the grid's
        # points, read there to a higher order since (#680): they were
        # 10087.229642770264, 29936.761174174906 and 19849.531531404642,
        # further from the closed form (see the test).
        "with_task": 10087.229642768374,
        "without_task": 29936.761174172254,
        "value": 19849.531531403874,
        "found": 0.22788510379107657,
        "unavailability_with": 0.021315941883536516,
    },
    "uc54 True found": [
        0.0,
        0.0,
        0.012130040929781058,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.042866932338576524,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.04347553283537083,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.04307013251340053,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.04347553283537094,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.04286693233857667,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
}


@pytest.mark.parametrize(
    "case", ["trip True 0.07", "weibull True 0.07", "weibull False 0.0"]
)
def test_full_coverage_and_no_duration_are_dev_s_model(case):
    name, reveal, rate = case.split()
    device = NonRepairable(
        surv.Exponential.from_params([0.1])
        if name == "trip"
        else surv.Weibull.from_params([10.0, 2.2])
    )
    result = failure_finding_window(
        device,
        [0.5, 1.0, 2.0],
        3.0,
        age=0.0 if name == "trip" else 4.0,
        test_cost=200.0,
        repair_cost=1500.0,
        demand_rate=0.5,
        consequence_cost=50_000.0,
        discount_rate=float(rate),
        demands_reveal=reveal == "True",
    )
    for field, values in _DEV[case].items():
        got = np.asarray(getattr(result, field), float).ravel().tolist()
        recorded = as_recorded(values)
        if field == "precision":
            # A difference of two present values, with their rounding.
            size = ROUNDING * result.present_value
            recorded = pytest.approx(values, rel=0.0, abs=size)
        assert got == recorded, field


def test_full_coverage_on_dates_is_dev_s():
    trip = NonRepairable(surv.Exponential.from_params([0.1]))
    value = task_value(
        Task(
            "trip test",
            every=Recurrence.every(6, "months", "2027-01-01"),
            cost=400.0,
        ),
        Finds(
            trip,
            demand_rate=0.5,
            consequence_cost=250_000.0,
            repair_cost=3_000.0,
            coverage=1.0,
            duration=0.0,
        ),
        UsageForecast.calendar("2026-11-16", "2029-11-16"),
        unit="years",
        discount=0.07,
    )
    for key, number in _DEV["uc54 True"].items():
        assert value.total[key] == as_recorded(number), key
    # In closed form (each stretch's integral, to 40 digits).
    for key, number in (
        ("with_task", 10087.229642768035),
        ("without_task", 29936.761174171182),
        ("value", 19849.531531403147),
    ):
        assert value.total[key] == pytest.approx(number, rel=0, abs=1.2e-9)
    found = np.asarray(value.found, float).tolist()
    assert found == as_recorded(_DEV["uc54 True found"])


def _seldom_fails(fails, shown):
    """A device of which one in ten can fail, at the rate ``fails``, and a
    demand shows it: tested for ever, or never."""
    return task_value(
        Task(
            "test", every=Recurrence.every(6, "months", "2027-01-01"), cost=1
        ),
        Finds(
            NonRepairable(surv.Exponential.from_params([fails], lfp_p=0.1)),
            demand_rate=shown,
            consequence_cost=1000.0,
            coverage=0.6,
        ),
        UsageForecast.calendar("2027-01-01", "2028-01-01"),
        unit="years",
        discount=0.03,
        for_ever=True,
    )


@pytest.mark.parametrize("fails, shown", [(1.0, 10.0), (2.0, 20.0)])
def test_a_device_that_seldom_can_fail_costs_when_it_does(fails, shown):
    # What it is failed for in all is soon settled, on any grid; when it is
    # takes a fine one, which a discount needs. Never tested, each cost comes
    # a life and a wait for a demand after the last: a geometric sum.
    value = _seldom_fails(fails, shown)
    rate = np.log(1.03)
    each = 0.1 * fails / (fails + rate) * shown / (shown + rate)
    right = 1000.0 * each / (1.0 - each)
    found = value.total["without_task_for_ever"]
    assert found == pytest.approx(right, rel=1e-5)
    assert value.total["npv_precision_for_ever"] < 1e-3 * right


def test_a_value_worked_out_roughly_says_so(monkeypatch):
    # With next to no work allowed, its grids are too coarse.
    from repyability.maintenance import _two_grids

    monkeypatch.setattr(_two_grids, "WORK", 1.0)
    with pytest.warns(UserWarning, match="for ever without the task.*out by"):
        total = _seldom_fails(2.0, 20.0).total
    assert (
        total["npv_precision_for_ever"] > 1e-3 * total["without_task_for_ever"]
    )
