"""The layered package of visits (``optimal_layered_visits``,
``layered_cost_rate``): checked against closed forms for exponential
lives, against a renewal function solved here by an independent
discretisation of the renewal equation, and against a seeded simulation
of the plan."""

import math

import numpy as np
import pytest
import surpyval as surv

from repyability import (
    NonRepairable,
    layered_cost_rate,
    optimal_layered_visits,
)

FILTER = dict(scale=90.0, shape=3.0, cp=20.0, cu=1000.0)
PUMP = dict(scale=700.0, shape=2.5, cp=400.0, cu=2500.0)


def part(spec):
    return NonRepairable(
        surv.Weibull.from_params([spec["scale"], spec["shape"]]),
        planned_cost=spec["cp"],
        unplanned_cost=spec["cu"],
    )


def renewal_function(spec, horizon, step=0.25):
    """M(t) on a grid, from the renewal equation M = F + M * dF, summed
    over the increments of F (first order in the step)."""
    t = np.arange(0.0, horizon + step, step)
    cdf = 1.0 - np.exp(-((t / spec["scale"]) ** spec["shape"]))
    increments = np.diff(cdf)
    m = np.zeros(len(t))
    for i in range(1, len(t)):
        m[i] = np.sum((1.0 + m[i - 1 :: -1][:i]) * increments[:i])
    return t, m


def block_rate(spec, t, m, period):
    i = int(round(period / (t[1] - t[0])))
    return (spec["cp"] + spec["cu"] * m[i]) / period


def test_exponential_lives_have_the_closed_form_cost_rate():
    light = NonRepairable(
        surv.Exponential.from_params([0.02]),
        planned_cost=3.0,
        unplanned_cost=40.0,
    )
    deep = NonRepairable(
        surv.Exponential.from_params([0.001]),
        planned_cost=90.0,
        unplanned_cost=500.0,
    )
    interval, ratio, visit = 30.0, 4, 7.0
    # Failures are a Poisson process: M(P) = lambda P.
    expected = (
        visit / interval
        + (3.0 + 40.0 * 0.02 * interval) / interval
        + (90.0 + 500.0 * 0.001 * ratio * interval) / (ratio * interval)
    )
    got = layered_cost_rate(light, deep, interval, ratio, visit_cost=visit)
    assert got == pytest.approx(expected, rel=1e-6)


def test_parts_that_do_not_wear_out_are_best_never_visited():
    light = NonRepairable(
        surv.Exponential.from_params([0.02]),
        planned_cost=3.0,
        unplanned_cost=40.0,
    )
    plan = optimal_layered_visits(light, None, visit_cost=1.0)
    assert math.isinf(plan.interval)
    assert plan.cost_rate == pytest.approx(0.02 * 40.0)


def test_one_layer_without_a_visit_cost_is_the_block_replacement_optimum():
    t, m = renewal_function(PUMP, 1500.0)
    periods = np.arange(40.0, 1400.0, 0.25)
    rates = np.array([block_rate(PUMP, t, m, p) for p in periods])
    best = optimal_layered_visits(None, part(PUMP))
    assert best.ratio == 1
    assert best.cost_rate == pytest.approx(rates.min(), rel=3e-3)
    assert best.interval == pytest.approx(periods[rates.argmin()], rel=0.03)


def test_the_optimum_is_the_cheapest_over_a_dense_independent_scan():
    visit = 50.0
    horizon = 1200.0
    tf, mf = renewal_function(FILTER, horizon)
    tp, mp = renewal_function(PUMP, horizon)
    plan = optimal_layered_visits(part(FILTER), part(PUMP), visit_cost=visit)

    def rate(interval, ratio):
        return (
            visit / interval
            + block_rate(FILTER, tf, mf, interval)
            + block_rate(PUMP, tp, mp, ratio * interval)
        )

    scan = {
        k: min(rate(T, k) for T in np.arange(10.0, 800.0 / k, 0.5))
        for k in range(1, 13)
    }
    best_k = min(scan, key=scan.get)
    assert plan.ratio == best_k
    assert plan.cost_rate == pytest.approx(scan[best_k], rel=4e-3)
    for choice in plan.by_ratio:
        assert choice.cost_rate == pytest.approx(scan[choice.ratio], rel=4e-3)
    assert plan.deep_interval == pytest.approx(plan.ratio * plan.interval)
    assert plan.cost_rate == pytest.approx(
        plan.visit_cost_rate + plan.light_cost_rate + plan.deep_cost_rate
    )


def test_the_cost_rate_matches_a_simulated_plan():
    interval, ratio, visit = 40.0, 5, 50.0
    exact = layered_cost_rate(
        part(FILTER), part(PUMP), interval, ratio, visit_cost=visit
    )
    rng = np.random.default_rng(21)
    cycles, cycle_length = 20_000, interval * ratio

    def block_cost(spec, period, blocks):
        """Total cost of ``blocks`` renewals of a part every ``period``:
        failures in between are replaced, the block replacement renews."""
        total = np.zeros(cycles)
        for _ in range(blocks):
            total += spec["cp"]
            clock = np.zeros(cycles)
            live = np.ones(cycles, bool)
            while live.any():
                life = spec["scale"] * rng.weibull(spec["shape"], cycles)
                clock = clock + life
                hit = live & (clock < period)
                total[hit] += spec["cu"]
                live = hit
        return total

    cost = (
        visit * ratio
        + block_cost(FILTER, interval, ratio)
        + block_cost(PUMP, cycle_length, 1)
    )
    rate = cost / cycle_length
    error = rate.std(ddof=1) / math.sqrt(cycles)
    assert abs(exact - rate.mean()) < 4 * error


def test_a_deeper_ratio_pays_when_the_deep_part_outlives_the_light_one():
    plan = optimal_layered_visits(part(FILTER), part(PUMP), visit_cost=50.0)
    assert plan.ratio > 1
    ratios = {c.ratio: c.cost_rate for c in plan.by_ratio}
    assert ratios[plan.ratio] < ratios[1]


@pytest.mark.parametrize("planned", [70.0, 80.0])
def test_visits_that_cost_more_than_running_to_failure_are_never_made(planned):
    """A failure costs 100, and a renewal at a visit nearly as much: the
    cost rate dips at some 0.8 of a life, but above that of running to
    failure, a failure every mean life."""
    pump = NonRepairable(
        surv.Weibull.from_params([1000.0, 6.0]),
        planned_cost=planned,
        unplanned_cost=100.0,
    )
    never = 100.0 / (1000.0 * math.gamma(1 + 1 / 6))
    dip = min(
        layered_cost_rate(None, pump, t, 1) for t in np.arange(700, 900, 5.0)
    )
    assert never < dip < layered_cost_rate(None, pump, 1100.0, 1)
    plan = optimal_layered_visits(None, pump)
    assert plan.interval == plan.deep_interval == math.inf
    assert plan.cost_rate == pytest.approx(never, rel=1e-9)
    assert plan.deep_cost_rate == plan.cost_rate
    assert plan.visit_cost_rate == plan.light_cost_rate == 0.0


def test_a_dip_just_below_running_to_failure_is_visited_for():
    """The same pump, a renewal costing less: the dip is now the lower."""
    pump = NonRepairable(
        surv.Weibull.from_params([1000.0, 6.0]),
        planned_cost=60.0,
        unplanned_cost=100.0,
    )
    t = np.arange(0.0, 1500.0, 0.5)
    cdf = -np.expm1(-((t / 1000.0) ** 6.0))
    m = np.zeros(t.size)
    for i in range(1, t.size):
        # (A failure within a step taken half way through it.)
        m[i] = np.sum(
            (1.0 + 0.5 * (m[i - 1 :: -1][:i] + m[i:0:-1])) * np.diff(cdf)[:i]
        )
    rates = (60.0 + 100.0 * m[1:]) / t[1:]
    plan = optimal_layered_visits(None, pump)
    assert plan.cost_rate == pytest.approx(rates.min(), rel=1e-4)
    assert plan.cost_rate < 100.0 / (1000.0 * math.gamma(1 + 1 / 6))
    assert plan.interval == pytest.approx(t[1:][rates.argmin()], rel=0.01)


def test_a_part_some_of_whose_units_never_fail():
    """Half the seals never wear out. Left alone, one of them is in sooner
    or later, and there are no more failures; renewed at the visits that a
    filter needs, their failures are counted as any others are."""

    def seal(planned=20.0):
        return NonRepairable(
            surv.Weibull.from_params([300.0, 3.0], lfp_p=0.5),
            planned_cost=planned,
            unplanned_cost=500.0,
        )

    alone = optimal_layered_visits(seal(), None, visit_cost=5.0)
    assert alone.interval == math.inf and alone.cost_rate == 0.0
    # The seal deep, under a filter that pays for the visits.
    step, horizon = 0.25, 1000.0
    t = np.arange(0.0, horizon + step, step)
    cdf = 0.5 * -np.expm1(-((t / 300.0) ** 3.0))
    m = np.zeros(t.size)
    for i in range(1, t.size):
        m[i] = np.sum((1.0 + m[i - 1 :: -1][:i]) * np.diff(cdf)[:i])
    tf, mf = renewal_function(FILTER, horizon, step)

    def rate(interval, ratio):
        i = int(round(ratio * interval / step))
        deep = (20.0 + 500.0 * m[i]) / (ratio * interval)
        return 5.0 / interval + block_rate(FILTER, tf, mf, interval) + deep

    plan = optimal_layered_visits(
        part(FILTER), seal(), visit_cost=5.0, max_ratio=6
    )
    for choice in plan.by_ratio:
        scan = min(
            rate(every, choice.ratio)
            for every in np.arange(5.0, horizon / choice.ratio, step)
        )
        assert choice.cost_rate == pytest.approx(scan, rel=4e-3)
    # Never visiting costs the filter's failures alone, and more.
    never = 1000.0 / (90.0 * math.gamma(4 / 3))
    assert plan.cost_rate < never
    # With a filter whose renewal costs what its failure does, no visit.
    filter_ = NonRepairable(
        surv.Weibull.from_params([90.0, 3.0]),
        planned_cost=999.0,
        unplanned_cost=1000.0,
    )
    none = optimal_layered_visits(filter_, seal(), max_ratio=2)
    assert none.interval == math.inf
    assert none.cost_rate == pytest.approx(never, rel=1e-9)
    assert none.light_cost_rate == none.cost_rate
    assert none.deep_cost_rate == 0.0


def test_layer_and_input_checks():
    with pytest.raises(ValueError, match="at least one layer"):
        optimal_layered_visits(None, None)
    with pytest.raises(TypeError, match="NonRepairable"):
        optimal_layered_visits("filter", None)
    with pytest.raises(ValueError, match="visit_cost"):
        optimal_layered_visits(part(FILTER), None, visit_cost=-1.0)
    with pytest.raises(ValueError, match="interval"):
        layered_cost_rate(part(FILTER), None, 0.0, 1)
    unpriced = NonRepairable(surv.Weibull.from_params([90.0, 3.0]))
    with pytest.raises(ValueError):
        optimal_layered_visits(unpriced, None)


def test_a_search_follows_each_part_once(monkeypatch):
    """A part most of whose failures come at once, beside one that wears
    out: its count of failures takes long to work out, so every interval
    of every ratio is read from one, and each choice costs what its visits
    do worked out alone."""
    light = NonRepairable(
        surv.Gamma.from_params([0.4, 0.4 / 400.0]),
        planned_cost=0.05,
        unplanned_cost=1.0,
    )
    followed = []
    follow = NonRepairable._followed
    monkeypatch.setattr(
        NonRepairable,
        "_followed",
        lambda part, *args: followed.append(part) or follow(part, *args),
    )
    plan = optimal_layered_visits(light, part(PUMP), visit_cost=5.0)
    # (Once to search with, and once for what the best plan costs.)
    assert len(followed) == 4
    assert len(plan.by_ratio) == 12
    for choice in plan.by_ratio:
        assert math.isfinite(choice.interval)
        assert choice.cost_rate == pytest.approx(
            layered_cost_rate(
                light,
                part(PUMP),
                choice.interval,
                choice.ratio,
                visit_cost=5.0,
            ),
            rel=1e-5,
        )
