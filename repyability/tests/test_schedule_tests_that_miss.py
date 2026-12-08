"""A test that misses or takes the device off line (UC-89 in
``repyability/schedule/README.md``): ``Finds(coverage=, duration=)``,
checked against the device's Markov chain written out here.
"""

import numpy as np
import pytest
import surpyval as surv
from scipy.linalg import expm

from repyability import NonRepairable
from repyability.schedule import (
    Finds,
    Recurrence,
    Task,
    UsageForecast,
    task_value,
)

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
    assert total["failures_with"] == pytest.approx(DEMAND * failed, rel=1e-5)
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


def test_a_test_at_the_start_is_off_line_too():
    # Tests on 1 January and 1 July 2027, 30 days each: both off line.
    days = 30 / 365.25
    value, _ = _window("2027-01-01", "2028-01-01", "2027-01-01", days)
    window = 365 / 365.25
    off = value.total["unavailability_with"] * window - (
        value.total["failures_with"] / DEMAND
    )
    assert off == pytest.approx(2 * days, rel=1e-9)


def test_a_test_past_the_window_counts_its_time_inside():
    # A test on 1 July 2027, 30 days, with the window ending 15 July: 14
    # days off line, costed and counted alike.
    days = 30 / 365.25
    value, plain = _window("2026-12-01", "2027-07-15", "2027-01-01", days)
    inside = days + 14 / 365.25  # 1 January's whole, 1 July's 14 days
    cost_off = value.total["with_task"] - plain.total["with_task"]
    failed_more = value.total["failures_with"] - plain.total["failures_with"]
    assert cost_off - CONSEQUENCE * failed_more == pytest.approx(
        DEMAND * CONSEQUENCE * inside, rel=1e-6
    )
