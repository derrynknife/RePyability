"""A system's present values by period, and their range (UC-124 in
``repyability/schedule/README.md``): ``events_by_period(cost=True,
discount=)``'s ``npv_low``, ``npv_high`` and ``present``.

Checked against a system worked by hand, the exact distribution of a
discounted sum of random failures (its transform inverted, here), and the
undiscounted costs of the same runs. Bounds fixed before the runs: four
standard errors.
"""

import datetime
import json
import math

import numpy as np
import pytest
import surpyval as surv

from repyability import RepairableRBD
from repyability.maintenance import AgePolicy, Prices, UnitPlan
from repyability.rbd.results import CostByWindow
from repyability.schedule import (
    UsageForecast,
    _discount,
    events_by_period,
)
from repyability.tests import catalogue

E = surv.Exponential.from_params
YEAR = UsageForecast.calendar("2027-01-01", "2028-01-01")


def in_line(**prices):
    """Units in series, each ``name=(failures a year, cost)``, put right
    at once."""
    names = list(prices)
    edges = list(zip(["s", *names], [*names, "t"]))
    return RepairableRBD(
        edges,
        {
            name: {
                "reliability": E([rate]),
                "repairability": "instant",
                "replace_cost": cost,
            }
            for name, (rate, cost) in prices.items()
        },
    )


def discounted_sum(units, years, rate, cells=2**17):
    """``(amounts, chance of at most each)`` of the discounted cost of
    ``units``, ``(failures a year, cost)`` each, over ``years``: a unit's
    failures come at random, so each falls evenly over the years and is
    worth ``cost * exp(-rate * t)``, and the transform of their sum is
    ``exp(n (transform of one - 1))``."""
    most = sum(
        cost * (n * years + 12 * math.sqrt(n * years) + 12)
        for n, cost in units
    )
    amounts = np.linspace(0.0, most, cells, endpoint=False)
    edges = amounts + 0.5 * amounts[1]
    log = np.zeros(cells // 2 + 1, complex)
    for n, cost in units:
        later = np.clip(np.log(cost / edges) / (rate * years), 0.0, 1.0)
        one = np.diff(1.0 - later, prepend=0.0)
        log += n * years * (np.fft.rfft(one) - 1.0)
    return amounts, np.cumsum(np.fft.irfft(np.exp(log), cells))


def test_uc124_two_pumps_by_hand():
    """Two pumps, each failing once in 10 years at $12,000: no failure in
    the year with chance 81.88% and two or more with 1.75%, which are
    worth more than any one. So the 95th percentile is one failure at the
    time before which a single failure has the chance 3.25%."""
    years = 365 / 365.25
    line = in_line(a=(0.1, 12_000.0), b=(0.1, 12_000.0))
    found = events_by_period(
        line, YEAR, "quarter", unit="years", cost=True, discount=0.07, seed=1
    )
    none = math.exp(-0.2 * years)
    several = 1.0 - none * (1.0 + 0.2 * years)
    at = (0.05 - several) / (0.2 * none)
    assert at * 365.25 == pytest.approx(72.48, abs=0.01)
    by_hand = 12_000.0 * 1.07**-at
    assert by_hand == pytest.approx(11_839.96, abs=0.01)
    given = found.present.total_percentile(95)
    error = found.present.total_percentile_error(95)
    assert 5.0 < error < 20.0
    assert abs(given - by_hand) < 4.0 * error
    assert found.present.total_percentile(5) == 0.0
    # A quarter has a failure with a chance under 5%.
    np.testing.assert_array_equal(found.npv_low, 0.0)
    np.testing.assert_array_equal(found.npv_high, 0.0)
    # The mean stays exact, and the costs undiscounted.
    r = math.log(1.07)
    mean = 0.2 * 12_000.0 * -math.expm1(-r * years) / r
    assert found.npv == pytest.approx(mean, rel=1e-9)
    np.testing.assert_array_equal(found.present.mean, found.expected_npv)
    assert found.cost.total_percentile(95) == 12_000.0


@pytest.mark.parametrize("discount", [0.04, 0.12])
def test_against_the_exact_distribution_of_a_discounted_sum(discount):
    units = {"a": (6.0, 900.0), "b": (2.5, 2_500.0), "c": (0.8, 7_000.0)}
    found = events_by_period(
        in_line(**units),
        UsageForecast.calendar("2027-01-01", "2029-01-01"),
        "year",
        unit="years",
        cost=True,
        discount=discount,
        seed=7,
    )
    rate = math.log1p(discount)
    first = 365 / 365.25
    whole = 731 / 365.25
    amounts, share = discounted_sum(units.values(), whole, rate)
    for q in (5, 50, 95):
        exact = np.interp(q / 100.0, share, amounts)
        apart = found.present.total_percentile(q) - exact
        assert abs(apart) < 4.0 * found.present.total_percentile_error(q)
    # Each year's own: the second is a year of failures, a year later.
    for k, (start, length) in enumerate([(0.0, first), (first, 366 / 365.25)]):
        amounts, share = discounted_sum(units.values(), length, rate)
        worth = math.exp(-rate * start)
        for q, given in ((5, found.npv_low[k]), (95, found.npv_high[k])):
            exact = worth * np.interp(q / 100.0, share, amounts)
            error = found.present.percentile_error(q)[k]
            assert abs(given - exact) < 4.0 * error


#: Diagrams whose costs the runs' up and down histories do not tell on
#: their own (tests, tasks and repairs in no time, standby units), and
#: ones they do, each with the days forecast.
KINDS = {
    "costed_pairs": 21,
    "nested_one_level": 21,
    "a plan valued alone": 180,
    "upgraded at a time, tested": 180,
    "upgraded at a time, tests that take time": 180,
    "replaced on condition by level": 180,
    "operated part of the time, maintained by running hours": 180,
    "standby group": 21,
}


@pytest.mark.parametrize("kind, days", KINDS.items())
def test_each_run_s_present_value_is_its_cost_discounted(kind, days):
    """At no discount they are the costs of the same runs to the cent;
    at 60% a year each lies between them discounted from its period's
    start and from its end."""
    made = catalogue.repairable_kinds()[kind]
    start = datetime.date(2027, 1, 4)
    usage = UsageForecast.calendar(
        start, start + datetime.timedelta(days=days)
    )
    plain, found = (
        events_by_period(
            made() if callable(made) else made,
            usage,
            "week" if days < 100 else "quarter",
            unit="days",
            cost=True,
            discount=discount,
            mc_samples=40,
            seed=5,
        )
        for discount in (0.0, 0.6)
    )
    costs = plain.cost.samples
    assert costs.max() > 0.0
    off = 1e-9 * costs.max()
    np.testing.assert_allclose(plain.present.samples, costs, atol=off)
    np.testing.assert_array_equal(found.cost.samples, costs)
    ends = np.exp(-math.log(1.6) * found.model_ends / 365.25)
    starts = np.concatenate(([1.0], ends[:-1]))
    worth = found.present.samples
    assert np.all(worth <= costs * starts[:, None] + off)
    assert np.all(worth >= costs * ends[:, None] - off)
    np.testing.assert_array_equal(
        found.npv_high, np.percentile(worth, 95.0, axis=1)
    )
    np.testing.assert_array_equal(
        found.npv_low, np.percentile(worth, 5.0, axis=1)
    )


@pytest.mark.parametrize(
    "kind, why",
    [
        ("maintained", "component 'a' has a cost drawn from a distribution"),
        ("a call-out crew", "The call-out crew's fee and rate"),
    ],
)
def test_no_range_where_the_runs_do_not_have_the_costs_spread(kind, why):
    made = catalogue.repairable_kinds()[kind]
    found = events_by_period(
        made() if callable(made) else made,
        UsageForecast.calendar("2027-01-04", "2027-01-11"),
        "week",
        unit="days",
        cost=True,
        discount=0.07,
        mc_samples=20,
        seed=5,
    )
    assert found.npv > 0.0
    assert found.npv_low is None and found.npv_high is None
    assert found.present is None
    (said,) = [note for note in found.notes if note.startswith("No range")]
    assert why in said


def test_a_nested_diagram_s_drawn_costs_leave_no_range():
    inner = RepairableRBD(
        [("s", "x"), ("x", "t")],
        {
            "x": {
                "reliability": E([0.1]),
                "repairability": E([1.0]),
                "repair_cost": surv.LogNormal.from_params([3.0, 0.4]),
            }
        },
    )
    outer = RepairableRBD([("s", "n"), ("n", "t")], {"n": inner})
    found = events_by_period(
        outer,
        UsageForecast.calendar("2027-01-04", "2027-01-18"),
        "week",
        unit="days",
        cost=True,
        discount=0.07,
        mc_samples=20,
        seed=5,
    )
    assert found.npv_low is None
    assert any(
        "in the nested RBD at node 'n', component 'x' has a cost" in note
        for note in found.notes
    )


def test_a_plan_alone_and_its_saved_form():
    plan = UnitPlan(
        surv.Weibull.from_params([700.0, 2.0]),
        "instant",
        prices=Prices(replace=900.0),
        tasks=(AgePolicy(interval=400.0, cost=150.0),),
    )
    found = plan.events_by_period(
        YEAR,
        "quarter",
        unit="days",
        cost=True,
        discount=0.07,
        mc_samples=400,
        seed=2,
    )
    # Not a failure in the first quarter, in 19 runs of 20 at least; the
    # task falls due 400 days on, past the year.
    assert found.npv_low[0] == 0.0
    assert 0.0 < found.npv_high[3] < 900.0
    saved = json.loads(json.dumps(found.to_dict()))
    assert saved["npv_high"] == found.npv_high.tolist()
    assert saved["present"]["percentiles"] == (
        found.present.percentiles.tolist()
    )


def test_a_percentile_s_standard_error():
    """The 95th percentile of an exponential's 4,000 draws: its density
    there is 0.05, so its standard error is ``sqrt(0.05 * 0.95 / 4,000) /
    0.05``, and the spread of 300 such percentiles is that."""
    rng = np.random.default_rng(3)
    draws = rng.exponential(size=(300, 4000))
    windows = np.arange(300.0)
    found = CostByWindow(
        starts=windows,
        ends=windows + 1.0,
        mean=draws.mean(axis=1),
        simulated_mean=draws.mean(axis=1),
        standard_error=draws.std(axis=1, ddof=1) / math.sqrt(4000),
        samples=draws,
        n_simulations=4000,
        levels=(95.0,),
        percentiles=np.percentile(draws, [95.0], axis=1).T,
    )
    theory = math.sqrt(0.05 * 0.95 / 4000) / 0.05
    spread = found.percentile(95).std(ddof=1)
    assert spread == pytest.approx(theory, rel=0.15)
    assert found.percentile_error(95).mean() == pytest.approx(theory, rel=0.05)
    assert found.total_percentile_error(50) == pytest.approx(
        1.2533 * draws.sum(axis=0).std() / math.sqrt(4000), rel=0.35
    )


def test_a_diagram_that_does_not_fail_has_a_range_of_its_tasks():
    """An age task alone: its cost, discounted from its date, in every
    run."""
    line = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": surv.Weibull.from_params([1e4, 9.0]),
                "repairability": "instant",
                "preventive": {
                    "policy": "block",
                    "interval": 100.0,
                    "cost": 80.0,
                },
            }
        },
    )
    found = events_by_period(
        line,
        YEAR,
        "year",
        unit="days",
        cost=True,
        discount=0.07,
        mc_samples=50,
        seed=1,
    )
    worth = 80.0 * sum(
        _discount.factor(0.07, day / 365.25) for day in (100, 200, 300)
    )
    assert found.npv_low[0] == pytest.approx(worth, rel=1e-12)
    assert found.npv_high[0] == pytest.approx(worth, rel=1e-12)
