"""Parts of which a share is dead on arrival, replaced at opportunities: each
that is put in dead fails at once and the next is put in, until one works.
Against a sweep that puts in each new part as dead or not, and against
renewals played out one part at a time."""

import math

import numpy as np
import pytest
import surpyval as surv

from repyability import NonRepairable, Opportunities, Opportunity
from repyability.schedule import Recurrence

DEAD, SCALE, SHAPE, FAILS = 0.2, 100.0, 2.5, 10.0
LIFE = surv.Weibull.from_params([SCALE, SHAPE], f0=DEAD)
STOP, SHUT = 2.0, 1.0
NOW = "2026-11-16"


def part(**prices):
    prices = {"unplanned_cost": FAILS, "opportunity_cost": STOP, **prices}
    return NonRepairable(LIFE, **prices)


def stops(any_day=False):
    return Opportunities(
        [
            Opportunity("stop", period=20.0),
            Opportunity("shut", period=60.0),
        ],
        any_day=any_day,
    )


TWO = {"opportunity_costs": {"shut": SHUT}}


def swept(prices, step, rate=0.0, cycles=1):
    """The best policy where a planned replacement costs ``prices[n]`` at
    step ``n`` of a cycle that repeats: what a part put in at the start
    costs, that at a cycle later, and the age each step replaces from. A
    new part works, or (``DEAD``) fails at once and another is put in."""
    ages = np.arange(int(5.0 * SCALE / step)) * step

    def sf(x):
        return np.exp(-((x / SCALE) ** SHAPE))

    kept = sf(ages + step) / sf(ages)
    whole, half = math.exp(-rate * step), math.exp(-0.5 * rate * step)

    def put_in(works):
        # new = DEAD (FAILS + new) + (1 - DEAD) works
        return (DEAD * FAILS + (1.0 - DEAD) * works) / (1.0 - DEAD)

    values, starts = np.zeros(ages.size), []
    limits = np.full(len(prices), math.inf)
    for _ in range(cycles):
        for n in range(len(prices) - 1, -1, -1):
            later = whole * np.append(values[1:], values[-1])
            # One put in half way through the step is half at each end; what
            # one is worth at its start is settled in a few rounds.
            works = later[0]
            for _ in range(60):
                middle = 0.5 * (put_in(works) + whole * put_in(values[0]))
                works = kept[0] * later[0] + (1.0 - kept[0]) * (
                    half * FAILS + middle
                )
            keep = kept * later + (1.0 - kept) * (half * FAILS + middle)
            keep[0] = works
            if prices[n] < math.inf:
                gain = keep - prices[n] - put_in(works)
                i = int(np.argmax(gain > 0.0))
                if gain[i] > 0.0:
                    past = gain[i] / (gain[i] - gain[i - 1])
                    limits[n] = (i - past) * step
                keep = np.minimum(keep, prices[n] + put_in(works))
            values = keep
        starts.append(put_in(values[0]))
    return starts, limits


def cycle(any_day=math.inf, step=0.25):
    each = round(20.0 / step)
    prices = np.full(3 * each, any_day)
    prices[::each] = STOP
    prices[0] = SHUT
    return prices


@pytest.mark.parametrize("method", ["dp", "integration"])
def test_the_best_policy_against_a_sweep(method):
    found = part(**TWO).optimal_opportunity_policy(stops(), method=method)
    starts, limits = swept(cycle(), 0.25, cycles=60)
    assert found.cost_rate == pytest.approx(
        (starts[-1] - starts[-2]) / 60.0, rel=1e-4
    )
    for time, _, age, _ in found.schedule():
        assert age == pytest.approx(limits[round(time * 4)], rel=1e-3)
    # The kinds' costs are all of it, a failure's its price each.
    assert sum(found.cost_rates.values()) == pytest.approx(found.cost_rate)
    assert found.cost_rates["failure"] == pytest.approx(
        FAILS * found.replacement_rates["failure"]
    )
    assert found.cost_rates["shut"] == pytest.approx(
        SHUT * found.replacement_rates["shut"]
    )


def test_the_best_policy_with_any_day_against_a_sweep():
    found = part(planned_cost=2.5, **TWO).optimal_opportunity_policy(
        stops(any_day=True)
    )
    starts, _ = swept(cycle(2.5), 0.25, cycles=60)
    assert found.cost_rate == pytest.approx(
        (starts[-1] - starts[-2]) / 60.0, rel=1e-4
    )


@pytest.mark.parametrize("method", ["dp", "integration"])
def test_the_best_discounted_policy_against_a_sweep(method):
    rate = 0.004
    found = part(**TWO).optimal_opportunity_policy(
        stops(), discount_rate=rate, method=method
    )
    starts, limits = swept(cycle(), 0.25, rate, cycles=80)
    assert found.npv == pytest.approx(starts[-1], rel=1e-4)
    for time, _, age, _ in found.schedule():
        assert age == pytest.approx(limits[round(time * 4)], rel=1e-3)


def test_the_least_cost_to_a_horizon_against_a_sweep():
    found = part(**TWO).optimal_opportunity_policy(
        stops(), discount_rate=0.004, horizon=300.0
    )
    starts, _ = swept(np.tile(cycle(), 5), 0.25, 0.004)
    assert found.npv == pytest.approx(starts[-1], rel=1e-4)


def played(rule, end, runs, *, age=0.0, seed=1):
    """The failures and the replacements of each kind to ``end``, a mean
    over ``runs``, each part put in at the next draw: ``rule`` gives each
    opportunity's time, kind and age, in time order."""
    rng = np.random.default_rng(seed)
    count = {kind: 0 for _, kind, _ in rule}
    count["failure"] = 0
    totals = []
    for _ in range(runs):
        before = dict(count)
        fails = 0.0 if age == 0.0 else math.inf
        put, i = -age, 0
        if age:
            left = rng.exponential() + (age / SCALE) ** SHAPE
            fails = SCALE * left ** (1.0 / SHAPE) - age
        else:
            while rng.random() < DEAD:
                count["failure"] += 1
            fails = SCALE * rng.weibull(SHAPE)
        while True:
            while i < len(rule) and rule[i][0] - put < rule[i][2]:
                if rule[i][0] > fails:
                    break
                i += 1
            stop = rule[i][0] if i < len(rule) else math.inf
            if min(stop, fails) >= end:
                break
            if fails <= stop:
                put = fails
                count["failure"] += 1
            else:
                put = stop
                count[rule[i][1]] += 1
                i += 1
            while rng.random() < DEAD:
                count["failure"] += 1
            fails = put + SCALE * rng.weibull(SHAPE)
        totals.append(count["failure"] - before["failure"])
    spread = np.std(totals) / math.sqrt(runs)
    return {k: n / runs for k, n in count.items()}, spread


def test_a_given_rule_s_failures_against_parts_played_one_at_a_time():
    ages = {"stop": 55.0, "shut": 35.0}
    rule = [
        (
            20.0 * n,
            "stop" if n % 3 else "shut",
            ages["stop" if n % 3 else "shut"],
        )
        for n in range(1, 1500)
    ]
    cost = part(**TWO).opportunity_policy_cost(stops(), ages)
    means, spread = played(rule, 24_000.0, 400)
    by_hand = (
        FAILS * means["failure"] + STOP * means["stop"] + SHUT * means["shut"]
    )
    assert cost == pytest.approx(
        by_hand / 24_000.0, abs=5.0 * FAILS * spread / 24_000.0
    )
    assert 5.0 * FAILS * spread / by_hand < 0.02


@pytest.fixture(scope="module")
def site():
    return Opportunities([Opportunity("stop", every="4 weeks")], any_day=False)


def test_a_site_s_policy_is_that_of_a_life_with_the_dead_in_its_prices(site):
    # Each part put in costs DEAD / (1 - DEAD) failures first, on average, so
    # the live ones alone, each replacement dearer by them, cost the same.
    dead = DEAD / (1.0 - DEAD)
    live = NonRepairable(
        surv.Weibull.from_params([SCALE, SHAPE]),
        unplanned_cost=FAILS * (1.0 + dead),
        opportunity_cost=STOP + FAILS * dead,
    )
    when = dict(now=NOW, unit="days")
    for options in (
        {},
        {"discount": 0.3},
        {"horizon": "2029-11-16", "discount": 0.1},
    ):
        found, other = (
            each.optimal_opportunity_policy(site, **when, **options)
            for each in (part(), live)
        )
        first = FAILS * dead if options else 0.0
        if "horizon" in options:
            assert found.cost == pytest.approx(other.cost + first, rel=1e-9)
        elif options:
            assert found.npv == pytest.approx(other.npv + first, rel=1e-9)
        else:
            assert found.cost == pytest.approx(other.cost, rel=1e-9)
        ages, others = (
            each.rule.thresholds["stop"] for each in (found, other)
        )
        assert ages == pytest.approx(others, rel=1e-6)


def test_the_averaged_long_run_and_the_dated_window():
    dead = DEAD / (1.0 - DEAD)
    life = surv.Weibull.from_params([SCALE, SHAPE])
    live = NonRepairable(
        life,
        planned_cost=4.0 + FAILS * dead,
        unplanned_cost=FAILS * (1.0 + dead),
        opportunity_cost=STOP + FAILS * dead,
    )
    plant = Opportunities(
        [
            Opportunity("shut", Recurrence.yearly(month=3, day=1)),
            Opportunity("monthly", Recurrence.monthly(day=5)),
            Opportunity("turnaround", dates=["2027-06-20"]),
        ]
    )
    found, other = (
        each.optimal_opportunity_policy(
            plant, now=NOW, unit="days", method="averaged"
        )
        for each in (part(planned_cost=4.0), live)
    )
    assert found.route == other.route == "dated_then_long_run"
    assert found.cost == pytest.approx(other.cost, rel=1e-9)
    # A new part is put in at the start.
    assert found.dated_cost == pytest.approx(
        other.dated_cost + FAILS * dead, rel=1e-9
    )
    rates = found.replacements_by_kind
    assert found.cost == pytest.approx(
        FAILS * rates["failure"]
        + STOP * (rates["shut"] + rates["monthly"])
        + 4.0 * rates["any other day"],
        rel=1e-6,
    )


def test_a_policy_s_window_costs_what_its_long_run_does():
    # The counts over a window put the dead ones in on their own.
    unit = part(**TWO)
    policy = unit.optimal_opportunity_policy(stops())
    for method, close in (("exact", 1e-5), ("simulate", 0.02)):
        many = {} if method == "exact" else {"mc_samples": 20_000, "seed": 3}
        spend = unit.cost_by_window(
            [600.0, 660.0], calendar=policy, method=method, **many
        )
        assert spend.mean[-1] == pytest.approx(
            60.0 * policy.cost_rate, rel=close
        )
    # From new, those dead at the start are among them.
    whole = unit.cost_distribution(60.0, calendar=policy)
    kept = {"cost": 0.0}
    for row in whole.outcomes():
        kept["cost"] += row["probability"] * row["cost"]
    assert kept["cost"] == pytest.approx(whole.mean, rel=1e-6)
    limits = {kind: age for _, kind, age, _ in policy.schedule()}
    rule = [(20.0 * n, "stop", limits["stop"]) for n in (1, 2)]
    means, spread = played(rule, 60.0, 100_000)
    by_hand = FAILS * means["failure"] + STOP * means["stop"]
    assert whole.mean == pytest.approx(by_hand, abs=5.0 * FAILS * spread)


def test_the_next_replacement_at_a_site(site):
    # Whatever is chosen, one part more is put in, after those dead on
    # arrival, so with them in the prices each choice costs that much more.
    dead = DEAD / (1.0 - DEAD)
    live = NonRepairable(
        surv.Weibull.from_params([SCALE, SHAPE]),
        unplanned_cost=FAILS * (1.0 + dead),
        opportunity_cost=STOP + FAILS * dead,
    )
    when = dict(site=site, now=NOW, unit="days")
    for age in (10.0, 60.0):
        found, other = (
            each.optimal_next_replacement(age, **when)
            for each in (part(), live)
        )
        assert found.cost_rate == pytest.approx(other.cost_rate, rel=1e-9)
        assert found.best_option.kind == other.best_option.kind
        for one, two in zip(found.options, other.options, strict=True):
            assert (one.kind, one.date) == (two.kind, two.date)
            assert one.cost + FAILS * dead == pytest.approx(two.cost, rel=1e-6)


def test_some_that_never_fail_and_some_dead():
    # In the long run one that never fails is in, and nothing is spent.
    life = surv.Weibull.from_params([SCALE, SHAPE], f0=DEAD, lfp_p=0.9)
    unit = NonRepairable(life, unplanned_cost=FAILS, opportunity_cost=STOP)
    policy = unit.optimal_opportunity_policy(stops())
    assert policy.cost_rate == 0.0
