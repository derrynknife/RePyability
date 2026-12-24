"""What a rule of planned replacements costs (``maintenance._rule_cost``),
against a chain over where in the cycle each part is put in and a sweep back
from the end, each with its own steps (the accuracy standard's), and the
best rule against a plain sweep over a fine grid."""

import math
import warnings

import numpy as np
import pytest
import surpyval as surv
from scipy import integrate

from repyability import NonRepairable, Opportunities, Opportunity
from repyability.maintenance._life import _age_where
from repyability.maintenance._rule_cost import (
    AnyDay,
    Rule,
    cost_to,
    discounted_cost,
    long_run_cost,
)
from repyability.tests._swept import swept
from repyability.tests.accuracy.lives import Life, on_shuts
from repyability.tests.accuracy.reviewed_parts import Stops

WEARING = Life(((1.0, "weibull", 100.0, 2.5),), 0.0)
FALLING = Life(((1.0, "weibull", 100.0, 0.7),), 0.0)
TWO_WAYS = Life(
    ((0.4, "lognormal", 3.0, 0.5), (0.6, "lognormal", 4.8, 0.3)), 0.0
)


def a_rule(shuts, any_day):
    rows = [
        (time, age, math.inf, price, f"shut {i}", False)
        for i, (time, age, price) in enumerate(shuts)
    ]
    return Rule.of(rows, None if any_day is None else AnyDay(*any_day[::-1]))


@pytest.mark.parametrize("life", [WEARING, FALLING, TWO_WAYS])
@pytest.mark.parametrize(
    "shuts, any_day",
    [
        ([(0.0, 25.0, 1.0)], None),
        ([(10.0, 0.0, 1.0)], None),
        ([(0.0, 75.0, 1.0), (30.0, 45.0, 2.0)], None),
        # An age on any day of one and a half cycles, so that a part put in
        # at a shut is of that age half way between two, and one put in then
        # at a shut.
        ([(0.0, 65.0, 1.0)], (60.0, 3.0)),
        ([(0.0, 45.0, 1.0)], (70.0, 3.0)),
    ],
)
@pytest.mark.parametrize("rate", [0.0, 2e-3])
def test_a_rule_against_a_chain_of_when_parts_are_put_in(
    life, shuts, any_day, rate
):
    cycle, failure = 40.0, 10.0
    part = NonRepairable(life.model())
    rule = a_rule(shuts, any_day)
    # (The chain's error falls at least as fast as its steps.)
    half, right = (
        on_shuts(life, cycle, shuts, failure, rate, any_day, n)
        for n in (128, 256)
    )
    given = long_run_cost(part, rule, failure, cycle)
    if rate:
        value = rate * discounted_cost(part, rule, failure, cycle, rate)
    else:
        value = given.cost
    assert value == pytest.approx(right, rel=2e-5, abs=2.0 * abs(right - half))
    # Each kind's costs come to the whole, and each shut's to its kind's.
    assert sum(given.costs.values()) == pytest.approx(given.cost)
    for i, each in enumerate(given.each):
        assert each / cycle == pytest.approx(given.rates[f"shut {i}"])


@pytest.mark.parametrize("rate", [0.0, 1e-3])
@pytest.mark.parametrize("always", [True, False])
def test_stops_on_known_days_to_an_end(always, rate):
    stops = Stops(WEARING, (30, 75, 140), 200, 10.0, 2.0, rate)
    # (Its error falls as its steps.)
    one, two = (stops._cost(always, m) for m in (4, 8))
    right = two + (two - one)
    part = NonRepairable(
        WEARING.model(),
        planned_cost=5.0,
        unplanned_cost=10.0,
        opportunity_cost=2.0,
    )
    days = Opportunities(
        [Opportunity("stop", dates=[30.0, 75.0, 140.0])], any_day=False
    )
    asked = {"horizon": 200.0, "discount_rate": rate}
    if always:
        given = part.opportunity_policy_cost(days, {"stop": 0.0}, **asked)
    else:
        given = part.optimal_opportunity_policy(days, **asked).npv
    assert given == pytest.approx(right, rel=1e-5)


def test_the_part_in_now_and_a_new_one_after_it():
    # An exponential life is as good as new at any age: what a part of any
    # age costs to an end is a new one's, but for what it is due.
    part = NonRepairable(surv.Exponential.from_params([0.01]))
    rule = a_rule([(30.0, 50.0, 2.0), (90.0, 50.0, 2.0)], None)
    new = cost_to(part, rule, 10.0, 100.0)
    old = cost_to(part, rule, 10.0, 100.0, age=40.0)
    assert new.rates["failure"] == pytest.approx(1.0, rel=1e-6)
    assert old.rates["failure"] == pytest.approx(1.0, rel=1e-6)
    # Old enough by day 30 if it lasts, then by day 90 only one put in by
    # day 40: at 30, or for a failure since that lasted from it.
    lasts = math.exp(-0.3)
    assert old.each[0] == pytest.approx(lasts, rel=1e-6)
    assert new.each[0] == 0.0
    assert new.each[1] == pytest.approx(math.exp(-0.5), rel=1e-6)


@pytest.mark.parametrize("any_day", [None, 3.0])
@pytest.mark.parametrize("life", [WEARING, TWO_WAYS])
def test_the_best_rule_is_a_plain_sweep_s(life, any_day):
    # The second life has two stretches of ages worth replacing: before its
    # early failures, and once it wears.
    model, step = life.model(), 0.5
    part = NonRepairable(
        model,
        planned_cost=any_day,
        unplanned_cost=20.0,
        opportunity_costs={"often": 2.0, "seldom": 1.0},
    )
    stops = Opportunities(
        [
            Opportunity("often", period=30.0, offset=7.0),
            Opportunity("seldom", period=60.0, offset=20.0),
        ],
        any_day=any_day is not None,
    )
    prices = np.full(120, any_day or math.inf)
    prices[[14, 74]], prices[40] = 2.0, 1.0
    oldest = _age_where(model.sf, 1e-9, 100.0)
    new = swept(model.sf, np.tile(prices, 60), step, 20.0, oldest=oldest)
    right = (new[0] - new[30 * 120]) / (30 * 60.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # (The ages are no threshold.)
        found = part.optimal_opportunity_policy(stops)
    assert found.cost_rate == pytest.approx(right, rel=5e-5)


def test_units_that_never_fail_are_kept_on_every_route():
    part = NonRepairable(
        surv.Weibull.from_params([100, 2.5], lfp_p=0.9),
        planned_cost=1.0,
        unplanned_cost=5.0,
    )
    weekly = Opportunities([Opportunity("stop", every="7 days")])
    for method in (None, "averaged"):
        policy = part.optimal_opportunity_policy(
            weekly, unit="days", method=method
        )
        assert policy.cost == 0.0
        assert set(policy.replacements_by_kind.values()) == {0.0}
    # To a day, and then nothing: what it costs is counted.
    dated = part.optimal_opportunity_policy(
        Opportunities(
            [Opportunity("stop", dates=["2027-05-01"])], any_day=False
        ),
        unit="days",
        now="2027-01-01",
    )
    assert dated.cost == 0.0 and dated.dated_cost > 1.0


def test_periods_in_another_unit_still_share_a_cycle():
    # A turnaround every second shut, however long the shuts' period is in
    # the unit it was turned into: two shuts and the turnaround go round.
    rates = []
    for unit in (1.0, 0.23120185318015436):
        life = surv.Weibull.from_params([100.0 * unit, 2.5])
        part = NonRepairable(life, unplanned_cost=10.0, opportunity_cost=1.0)
        stops = Opportunities(
            [
                Opportunity("shut", period=30.0 * unit),
                Opportunity(
                    "turnaround", period=60.0 * unit, offset=15 * unit
                ),
            ],
            any_day=False,
        )
        rule = {"shut": 40.0 * unit, "turnaround": 20.0 * unit}
        policy = part.optimal_opportunity_policy(stops)
        assert policy.basis == "exact"
        assert policy.period == pytest.approx(60.0 * unit)
        rates.append(
            [
                unit * policy.cost_rate,
                unit * part.opportunity_policy_cost(stops, rule),
                part.opportunity_policy_cost(
                    stops, rule, discount_rate=1e-3 / unit
                )
                * unit,
            ]
        )
    assert rates[0] == pytest.approx(rates[1], rel=1e-5)


def test_a_long_cycle_of_parts_replaced_like_clockwork():
    # The stops fall together again only after 93,055 days, and all but few
    # parts are replaced every 148 days, at every fourth of one kind: the
    # cycle's end cuts one's service short, which is no change of the cost.
    # The cost of one part over its mean service (after a failure the next is
    # in for a day or two more, 1e-7 of all).
    life = surv.Weibull.from_params([535.0, 6.0])
    prices = {"every 37": 6.9, "every 17": 4.5, "every 29": 0.4, "every 5": 2}
    part = NonRepairable(
        life, planned_cost=10.0, unplanned_cost=12.8, opportunity_costs=prices
    )
    stops = [
        Opportunity(kind, period=float(kind.split()[1])) for kind in prices
    ]
    ages = {"every 37": 132.0, "every 17": 280.0, "every 29": 372.0}
    cost = part.opportunity_policy_cost(
        Opportunities(stops, any_day=False), {**ages, "every 5": 403.0}
    )
    fails = float(life.ff(148.0))
    serves = integrate.quad(life.sf, 0.0, 148.0, epsrel=1e-12)[0]
    each = 6.9 * (1.0 - fails) + 12.8 * fails
    assert cost == pytest.approx(each / serves, rel=1e-4)
