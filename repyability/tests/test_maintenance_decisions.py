"""The calculators for each maintenance decision (``run_to_failure``,
``scheduled_replacement``, ``failure_finding`` and its interval,
``on_condition`` and its interval).

Each is checked against a closed form (an exponential life) and against a
seeded simulation of the plan itself, which does not use the formulas the
calculators are built on; the intervals against dense scans."""

import math

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad

from repyability import (
    NonRepairable,
    NonRepairableRBD,
    failure_finding,
    failure_finding_window,
    on_condition,
    optimal_failure_finding_interval,
    optimal_on_condition_interval,
    run_to_failure,
    scheduled_replacement,
)

SCALE, SHAPE = 365.0, 2.0


def bearing():
    return NonRepairable(
        surv.Weibull.from_params([SCALE, SHAPE]),
        planned_cost=150.0,
        unplanned_cost=400.0,
    )


def weibull(rng, size, scale=SCALE, shape=SHAPE):
    return scale * rng.weibull(shape, size)


def ratio_and_error(numerator, denominator):
    """The ratio of means of paired samples and its standard error."""
    n = len(numerator)
    ratio = numerator.mean() / denominator.mean()
    resid = numerator - ratio * denominator
    return ratio, resid.std(ddof=1) / math.sqrt(n) / denominator.mean()


# -- run to failure ----------------------------------------------------------


def test_run_to_failure_of_an_exponential_life():
    part = NonRepairable(
        surv.Exponential.from_params([0.002]), unplanned_cost=900.0
    )
    numbers = run_to_failure(part)
    assert numbers.mean_life == pytest.approx(500.0)
    assert numbers.failure_rate == pytest.approx(0.002)
    assert numbers.cost_rate == pytest.approx(1.8)
    assert numbers.availability == 1.0


def test_run_to_failure_counts_the_time_to_replace():
    part = NonRepairable(
        surv.Exponential.from_params([0.002]),
        time_to_replace=surv.Exponential.from_params([0.1]),
        unplanned_cost=900.0,
    )
    numbers = run_to_failure(part)
    assert numbers.mean_replacement_time == pytest.approx(10.0)
    assert numbers.failure_rate == pytest.approx(1 / 510.0)
    assert numbers.availability == pytest.approx(500.0 / 510.0)
    assert numbers.cost_rate == pytest.approx(900.0 / 510.0)


def test_run_to_failure_of_a_part_that_may_never_fail_ends_up_working():
    # Three parts in ten never fail, and the first of those to be put in
    # stays: nothing more fails, however long the replacements before it.
    part = NonRepairable(
        surv.Weibull.from_params([1000.0, 2.0], lfp_p=0.7),
        time_to_replace=surv.ExactEventTime.from_params([24.0]),
        unplanned_cost=900.0,
    )
    numbers = run_to_failure(part)
    assert numbers.mean_life == np.inf
    assert numbers.availability == 1.0
    assert numbers.failure_rate == numbers.cost_rate == 0.0


def test_run_to_failure_without_a_cost_has_no_cost_rate():
    part = NonRepairable(surv.Exponential.from_params([0.002]))
    assert run_to_failure(part).cost_rate is None


# -- scheduled replacement ---------------------------------------------------


@pytest.mark.parametrize("interval", [120.0, 250.0, 500.0])
def test_scheduled_replacement_matches_simulated_cycles(interval):
    plan = scheduled_replacement(bearing(), interval)
    life = weibull(np.random.default_rng(4), 500_000)
    failed = life < interval
    cycle = np.minimum(life, interval)
    for exact, numerator in (
        (plan.cost_rate, np.where(failed, 400.0, 150.0)),
        (plan.failure_rate, failed.astype(float)),
        (plan.replacement_rate, (~failed).astype(float)),
    ):
        got, error = ratio_and_error(numerator, cycle)
        assert abs(exact - got) < 4 * error
    assert plan.failure_probability == pytest.approx(failed.mean(), abs=4e-3)
    assert plan.mean_cycle == pytest.approx(cycle.mean(), rel=4e-3)


def test_the_cheapest_schedule_is_found_and_beats_running_to_failure():
    part = bearing()
    best = scheduled_replacement(part)
    assert best.optimal and best.worth_it
    assert best.interval == pytest.approx(
        part.optimal_replacement_policy().interval
    )
    ages = np.arange(50.0, 900.0, 1.0)
    rates = [scheduled_replacement(part, a).cost_rate for a in ages]
    assert best.cost_rate <= min(rates) + 1e-9
    assert best.saving_rate == pytest.approx(
        best.run_to_failure_cost_rate - best.cost_rate
    )


def test_a_schedule_does_not_pay_for_a_part_that_does_not_wear_out():
    part = NonRepairable(
        surv.Exponential.from_params([0.002]),
        planned_cost=100.0,
        unplanned_cost=400.0,
    )
    assert not scheduled_replacement(part, 300.0).worth_it
    with pytest.raises(ValueError, match="never pays"):
        scheduled_replacement(part)


# -- scheduled replacement within a limit (UC-79) ---------------------------


def seal(**costs):
    """UC-79's seal: a Weibull of scale 5,000 hours and shape 3."""
    return NonRepairable(surv.Weibull.from_params([5000.0, 3.0]), **costs)


def weibull_rate(age, scale=5000.0, shape=3.0):
    """``F(T) / M(T)`` of a Weibull life, worked out here by quadrature."""
    survival = lambda t: math.exp(-((t / scale) ** shape))  # noqa: E731
    cycle = quad(survival, 0.0, age, epsabs=0.0, epsrel=1e-13)[0]
    return (1.0 - survival(age)) / cycle


def test_the_age_for_a_chance_in_each_cycle_is_the_life_s_quantile():
    plan = scheduled_replacement(seal(), target_failure_probability=0.01)
    # UC-79: eta (-ln(1 - p))^(1 / beta), 1,079.0 hours.
    assert plan.interval == pytest.approx(
        5000.0 * (-math.log(0.99)) ** (1 / 3), rel=1e-12
    )
    assert round(plan.interval, 1) == 1079.0
    assert plan.failure_probability == pytest.approx(0.01, rel=1e-12)
    assert plan.basis == "target" and not plan.optimal
    assert plan.cost_rate is None and plan.worth_it is None


def test_the_age_for_a_rate_is_the_longest_within_it():
    plan = scheduled_replacement(seal(), target_failure_rate=1e-4)
    # UC-79's hand-worked answer: 3,721.6 hours, a third of cycles failing.
    assert round(plan.interval, 1) == 3721.6
    assert round(plan.failure_probability, 4) == 0.3379
    assert plan.failure_rate == pytest.approx(1e-4, rel=1e-9)
    assert weibull_rate(plan.interval) == pytest.approx(1e-4, rel=1e-9)
    # A rising hazard: within the limit below the age, past it above.
    ages = np.linspace(10.0, 20_000.0, 400)
    rates = np.array([weibull_rate(a) for a in ages])
    assert np.all(rates[ages < plan.interval] <= 1e-4)
    assert np.all(rates[ages > plan.interval] > 1e-4)


def test_both_limits_give_the_shorter_age_and_prices_give_costs():
    part = seal(planned_cost=150.0, unplanned_cost=400.0)
    both = scheduled_replacement(
        part, target_failure_probability=0.01, target_failure_rate=1e-4
    )
    assert both.interval == pytest.approx(
        scheduled_replacement(part, target_failure_probability=0.01).interval
    )
    given = scheduled_replacement(part, both.interval)
    assert both.cost_rate == pytest.approx(given.cost_rate)
    assert both.worth_it == given.worth_it and given.basis == "given"


def test_the_age_for_a_rate_on_a_bathtub_is_on_its_rising_side():
    # A series of an early-failure life and a wear-out one: the rate dips
    # and rises again, and the longest age is the last crossing.
    early, wear = (20_000.0, 0.5), (3000.0, 4.0)
    life = NonRepairableRBD(
        [("in", "a"), ("a", "b"), ("b", "out")],
        {
            "a": surv.Weibull.from_params(list(early)),
            "b": surv.Weibull.from_params(list(wear)),
        },
    )

    def survival(t):
        return math.exp(
            -((t / early[0]) ** early[1]) - (t / wear[0]) ** wear[1]
        )

    def rate(age):
        cycle = quad(survival, 0.0, age, epsabs=0.0, epsrel=1e-12)[0]
        return (1.0 - survival(age)) / cycle

    ages = np.geomspace(1.0, 10_000.0, 2000)
    rates = np.array([rate(a) for a in ages])
    limit = 2.0 * rates.min()
    assert rates[0] > limit  # the dip is a dip: high early on too
    last = ages[np.flatnonzero(rates <= limit)[-1]]
    plan = scheduled_replacement(
        NonRepairable(life), target_failure_rate=limit
    )
    assert rate(plan.interval) == pytest.approx(limit, rel=1e-8)
    assert last <= plan.interval < last * (ages[1] / ages[0])
    with pytest.raises(ValueError, match="least found"):
        scheduled_replacement(
            NonRepairable(life), target_failure_rate=0.5 * rates.min()
        )
    # A limit just above the least rate: the dip is narrower than the
    # first grid's steps, and is followed to its least.
    least = min(rate(a) for a in np.linspace(1390.0, 1410.0, 2001))
    narrow = scheduled_replacement(
        NonRepairable(life), target_failure_rate=least * (1 + 1e-4)
    )
    assert rate(narrow.interval) == pytest.approx(least * (1 + 1e-4), rel=1e-8)
    assert narrow.interval > 1400.0


def test_a_limit_no_age_meets_or_running_to_failure_meets_is_refused():
    falling = NonRepairable(surv.Weibull.from_params([5000.0, 0.7]))
    # 1 / MTTF is 1.58e-4: no age brings a falling hazard's rate below it.
    with pytest.raises(ValueError, match="hazard that falls"):
        scheduled_replacement(falling, target_failure_rate=1e-4)
    with pytest.raises(ValueError, match="no replacement age is needed"):
        scheduled_replacement(falling, target_failure_rate=5e-4)
    exponential = NonRepairable(surv.Exponential.from_params([1e-3]))
    with pytest.raises(ValueError, match="least found is 0.001"):
        scheduled_replacement(exponential, target_failure_rate=5e-4)
    with pytest.raises(ValueError, match="not both"):
        scheduled_replacement(seal(), 100.0, target_failure_rate=1e-4)
    with pytest.raises(ValueError, match="target_failure_probability"):
        scheduled_replacement(seal(), target_failure_probability=1.0)
    with pytest.raises(ValueError, match="target_failure_rate"):
        scheduled_replacement(seal(), target_failure_rate=True)
    with pytest.raises(ValueError, match="costs not set"):
        scheduled_replacement(seal())
    inflated = NonRepairable(surv.Weibull.from_params([5000.0, 3.0], f0=0.01))
    with pytest.raises(ValueError, match="failed by age 0"):
        scheduled_replacement(inflated, target_failure_probability=0.01)
    with pytest.raises(ValueError, match="failed by age 0"):
        scheduled_replacement(inflated, target_failure_rate=1e-6)
    limited = NonRepairable(surv.Weibull.from_params([5000.0, 3.0], lfp_p=0.5))
    with pytest.raises(ValueError, match="running it to failure meets"):
        scheduled_replacement(limited, target_failure_probability=0.6)
    with pytest.raises(ValueError, match="no replacement age is needed"):
        scheduled_replacement(limited, target_failure_rate=1e-4)


def test_a_given_age_needs_no_prices():
    plan = scheduled_replacement(seal(), 1000.0)
    assert plan.basis == "given" and plan.cost_rate is None
    assert plan.failure_probability == pytest.approx(1 - math.exp(-0.008))


@pytest.mark.parametrize("shape, share", [(1.2, 0.01), (1.05, 0.1)])
def test_a_rate_met_only_at_ages_near_0_is_found(shape, share):
    # A Weibull of shape above 1 meets any rate at some age: near 0,
    # F(T) / M(T) is about (T / eta)^(shape - 1) / eta.
    mean = 1000.0 * math.gamma(1 + 1 / shape)
    limit = share / mean
    plan = scheduled_replacement(
        NonRepairable(surv.Weibull.from_params([1000.0, shape])),
        target_failure_rate=limit,
    )
    expected = 1000.0 * (limit * 1000.0) ** (1 / (shape - 1))
    assert plan.interval == pytest.approx(expected, rel=1e-6)
    assert plan.failure_rate <= limit


def test_the_age_for_a_tiny_rate_keeps_its_digits_and_meets_it():
    life = surv.LogNormal.from_params([8.0, 0.5])
    plan = scheduled_replacement(
        NonRepairable(life), target_failure_rate=1e-12
    )
    # F from the normal's lower tail, M by quadrature, both here.
    from scipy.stats import norm

    def failed(t):
        return norm.cdf((math.log(t) - 8.0) / 0.5)

    cycle = quad(lambda t: 1.0 - failed(t), 0.0, plan.interval, epsrel=1e-13)[
        0
    ]
    assert failed(plan.interval) / cycle <= 1e-12 * (1 + 1e-12)
    assert failed(plan.interval) / cycle == pytest.approx(1e-12, rel=1e-9)
    assert plan.failure_probability == pytest.approx(
        failed(plan.interval), rel=1e-9
    )


# -- failure finding ---------------------------------------------------------


def valve(rate=0.001):
    return NonRepairable(surv.Exponential.from_params([rate]))


@pytest.mark.parametrize("tau", [0.5, 2.0, 40.0, 900.0])
def test_failure_finding_has_the_exponential_closed_form(tau):
    lam = 0.001
    result = failure_finding(valve(lam), tau, demand_rate=0.02)
    expected = 1.0 - (1.0 - math.exp(-lam * tau)) / (lam * tau)
    assert result.mean_unavailability == pytest.approx(expected, rel=1e-12)
    assert result.multiple_failure_rate == pytest.approx(0.02 * expected)
    assert result.tests_rate == pytest.approx(1.0 / tau)
    if tau < 5.0:  # the textbook approximation, lambda tau / 2
        assert result.mean_unavailability == pytest.approx(
            lam * tau / 2, rel=2e-3
        )


def test_failure_finding_matches_simulated_tests_for_a_weibull_device():
    part = NonRepairable(surv.Weibull.from_params([50.0, 2.5]))
    tau = 12.0
    result = failure_finding(part, tau)
    life = weibull(np.random.default_rng(9), 500_000, 50.0, 2.5)
    tests = np.ceil(life / tau)
    found, error = ratio_and_error(tests * tau - life, tests * tau)
    assert abs(result.mean_unavailability - found) < 4 * error
    rate, rate_error = ratio_and_error(np.ones_like(life), tests * tau)
    assert abs(result.failures_found_rate - rate) < 4 * rate_error


@pytest.mark.parametrize("tau", [300.0, 999.0, 5000.0])
def test_a_device_that_fails_at_a_known_age_is_found_by_the_next_test(tau):
    # surpyval's isf of such a life is refused, for want of a hazard rate.
    part = NonRepairable(surv.ExactEventTime.from_params(1000.0))
    found = tau * math.ceil(1000.0 / tau)
    result = failure_finding(part, tau)
    assert result.mean_unavailability == pytest.approx(
        1.0 - 1000.0 / found, rel=1e-12
    )
    assert result.mean_time_to_find == pytest.approx(found - 1000.0)
    assert result.failures_found_rate == pytest.approx(1.0 / found)


def test_the_interval_for_a_target_meets_it_and_is_the_longest():
    lam, target = 0.001, 0.001
    result = optimal_failure_finding_interval(
        valve(lam), target_unavailability=target
    )
    assert result.basis == "target"
    assert result.mean_unavailability == pytest.approx(target, rel=1e-9)
    # About 2 target / lambda for a small unavailability.
    assert result.interval == pytest.approx(2 * target / lam, rel=2e-3)
    longer = failure_finding(valve(lam), result.interval * 1.05)
    assert longer.mean_unavailability > target


def test_the_cheapest_failure_finding_interval_beats_a_dense_scan():
    part = NonRepairable(surv.Weibull.from_params([20.0, 2.0]))
    prices = dict(
        test_cost=10.0,
        repair_cost=50.0,
        demand_rate=0.1,
        consequence_cost=1e5,
    )
    best = optimal_failure_finding_interval(part, **prices)
    assert best.basis == "cost"
    scan = [
        failure_finding(part, tau, **prices).cost_rate
        for tau in np.concatenate(
            [np.linspace(0.01, 60.0, 600), np.linspace(0.15, 0.25, 801)]
        )
    ]
    assert best.cost_rate <= min(scan) + 1e-9
    assert best.cost_rate == pytest.approx(min(scan), rel=1e-4)


def test_the_cheapest_interval_of_a_costly_consequence_is_short():
    # A device failed costs 1e9 an hour: tests every sqrt(2 A MTTF / 1e9)
    # hours, at sqrt(2 A 1e9 / MTTF) an hour, to a rounding, whatever the
    # life. (The search stopped at 1e-4 of a mean life, 35 times as dear.)
    ask = dict(test_cost=1.0, demand_rate=1.0, consequence_cost=1e9)
    for life, mean in (
        (surv.Exponential.from_params([1e-3]), 1000.0),
        (surv.Weibull.from_params([1000.0, 2.0]), 500.0 * math.sqrt(math.pi)),
    ):
        best = optimal_failure_finding_interval(NonRepairable(life), **ask)
        assert best.interval == pytest.approx(
            math.sqrt(2.0 * mean / 1e9), rel=1e-5
        )
        assert best.cost_rate == pytest.approx(math.sqrt(2e9 / mean), rel=1e-5)


@pytest.mark.parametrize("tau", [250.0, 500.0, 1000.0])
def test_a_test_just_as_every_life_ends_finds_each_failure_at_once(tau):
    # Of no unavailability, it was refused: "the sum is too long".
    part = NonRepairable(surv.ExactEventTime.from_params(1000.0))
    result = failure_finding(part, tau)
    assert result.mean_unavailability == 0.0 == result.mean_time_to_find
    assert result.failures_found_rate == pytest.approx(1e-3, rel=1e-15)


@pytest.mark.parametrize("target", [1e-6, 1e-3, 0.01, 0.2, 0.6])
def test_the_longest_interval_for_a_life_of_one_length(target):
    # Tested every tau past the life of 1000 it waits tau - 1000 of each
    # tau for a test.
    part = NonRepairable(surv.ExactEventTime.from_params(1000.0))
    result = optimal_failure_finding_interval(
        part, target_unavailability=target
    )
    assert result.interval == pytest.approx(1000.0 / (1 - target), rel=1e-9)
    assert result.mean_unavailability <= target


def test_the_interval_for_a_tolerable_multiple_failure_rate():
    # UC-79's trip: demanded once in 10 years, at most one demand in
    # 100,000 years meeting it failed: U <= 1e-4.
    lam, demand, limit = 0.001, 0.1, 1e-5
    result = optimal_failure_finding_interval(
        valve(lam), target_multiple_failure_rate=limit, demand_rate=demand
    )
    x = lam * result.interval
    assert 1.0 - (-math.expm1(-x)) / x == pytest.approx(1e-4, rel=1e-9)
    assert round(result.interval, 5) == 0.20001
    assert result.multiple_failure_rate == pytest.approx(limit, rel=1e-9)
    assert result.basis == "target"
    same = optimal_failure_finding_interval(
        valve(lam), target_unavailability=limit / demand
    )
    assert result.interval == pytest.approx(same.interval, rel=1e-12)
    with pytest.raises(ValueError, match="needs the demand_rate"):
        optimal_failure_finding_interval(
            valve(), target_multiple_failure_rate=limit
        )
    with pytest.raises(ValueError, match="not both"):
        optimal_failure_finding_interval(
            valve(),
            target_multiple_failure_rate=limit,
            target_unavailability=1e-4,
            demand_rate=demand,
        )
    with pytest.raises(ValueError, match="less than the demand_rate"):
        optimal_failure_finding_interval(
            valve(), target_multiple_failure_rate=0.2, demand_rate=demand
        )


def test_failure_finding_inputs_are_checked():
    with pytest.raises(ValueError, match="demand_rate"):
        failure_finding(valve(), 2.0, consequence_cost=10.0)
    with pytest.raises(ValueError, match="test_interval"):
        failure_finding(valve(), 0.0)
    with pytest.raises(ValueError, match="target_unavailability"):
        optimal_failure_finding_interval(valve())
    with pytest.raises(ValueError, match="probability"):
        optimal_failure_finding_interval(valve(), target_unavailability=2.0)


# -- on condition ------------------------------------------------------------


def simulated_detection(warning, tau, p, n=400_000, seed=6):
    """The share of warnings found: inspections at a uniform phase, each
    finding the warning with probability p."""
    rng = np.random.default_rng(seed)
    length = (
        np.full(n, warning)
        if isinstance(warning, float)
        else warning.qf(rng.random(n))
    )
    first = rng.random(n) * tau
    inspections = np.where(
        length >= first, np.floor((length - first) / tau) + 1, 0
    )
    found = rng.random(n) < 1.0 - (1.0 - p) ** inspections
    return found.mean(), found.std(ddof=1) / math.sqrt(n)


@pytest.mark.parametrize(
    "tau, p", [(20.0, 1.0), (60.0, 1.0), (45.0, 0.5), (12.0, 0.3)]
)
def test_a_fixed_warning_is_found_as_simulated(tau, p):
    result = on_condition(
        30.0, tau, onset_rate=1 / 400, detection_probability=p
    )
    got, error = simulated_detection(30.0, tau, p)
    assert abs(result.detection_probability - got) <= 4 * error + 1e-12


def test_a_fixed_warning_has_the_closed_form_for_a_certain_inspection():
    # Found when an inspection falls in the warning: x / tau of the time.
    assert on_condition(30.0, 60.0, onset_rate=1.0).detection_probability == (
        pytest.approx(0.5)
    )
    assert on_condition(30.0, 30.0, onset_rate=1.0).detection_probability == (
        pytest.approx(1.0)
    )


@pytest.mark.parametrize("tau, p", [(20.0, 1.0), (50.0, 0.8), (15.0, 0.4)])
def test_a_random_warning_is_found_as_simulated(tau, p):
    warning = surv.Weibull.from_params([30.0, 2.0])
    result = on_condition(
        warning, tau, onset_rate=1 / 400, detection_probability=p
    )
    got, error = simulated_detection(warning, tau, p)
    assert abs(result.detection_probability - got) <= 4 * error + 1e-12


def test_on_condition_rates_and_costs_add_up():
    result = on_condition(
        surv.Weibull.from_params([30.0, 2.0]),
        20.0,
        onset_rate=0.01,
        detection_probability=0.9,
        inspection_cost=20.0,
        found_cost=300.0,
        failure_cost=5000.0,
    )
    assert result.found_rate + result.failure_rate == pytest.approx(0.01)
    assert result.cost_rate == pytest.approx(
        20.0 / 20.0 + result.found_rate * 300.0 + result.failure_rate * 5000.0
    )


def test_the_cheapest_inspection_interval_beats_a_dense_scan():
    warning = surv.Weibull.from_params([30.0, 2.0])
    args = dict(
        onset_rate=1 / 400,
        inspection_cost=20.0,
        found_cost=300.0,
        failure_cost=5000.0,
        detection_probability=0.9,
    )
    best = optimal_on_condition_interval(warning, **args)
    scan = [
        on_condition(warning, tau, **args).cost_rate
        for tau in np.linspace(1.0, 150.0, 600)
    ]
    assert best.cost_rate <= min(scan) + 1e-9
    assert best.cost_rate == pytest.approx(min(scan), rel=1e-3)


def test_a_fixed_warning_is_inspected_as_often_as_the_warning_is_long():
    best = optimal_on_condition_interval(
        30.0,
        onset_rate=1 / 400,
        inspection_cost=20.0,
        found_cost=300.0,
        failure_cost=5000.0,
    )
    assert best.interval == pytest.approx(30.0)
    assert best.detection_probability == pytest.approx(1.0)


# -- on condition within a limit (UC-82) -------------------------------------

#: UC-82: a warning once in 5 years, found 9 times in 10, at most one
#: failure in 1,000 years.
UC82 = dict(onset_rate=0.2, detection_probability=0.9)


def test_the_interval_for_a_fixed_warning_and_a_limit_is_hand_worked():
    result = optimal_on_condition_interval(
        0.25, target_failure_rate=1e-3, **UC82
    )
    # 0.1^2 (1 - 0.9 f) = 0.005: f = 5/9, k = 23/9, tau = 9/92 years.
    assert result.interval == pytest.approx(9 / 92, rel=1e-12)
    assert result.failure_rate == pytest.approx(1e-3, rel=1e-12)
    assert result.detection_probability == pytest.approx(0.995, rel=1e-12)
    assert result.basis == "target" and result.cost_rate is None
    longer = on_condition(0.25, result.interval * 1.001, **UC82)
    assert longer.failure_rate > 1e-3


def test_the_interval_for_a_spread_warning_and_a_limit():
    warning = surv.Weibull.from_params([0.25, 3.0])
    result = optimal_on_condition_interval(
        warning, target_failure_rate=1e-3, **UC82
    )
    tau, q = result.interval, 0.1

    def missed(x):  # a warning of length x, at a random phase
        k = x / tau
        return q ** math.floor(k) * (1.0 - 0.9 * (k - math.floor(k)))

    miss = sum(
        quad(
            lambda x: missed(x) * float(warning.df(x)),
            j * tau,
            (j + 1) * tau,
            epsabs=0.0,
            epsrel=1e-12,
        )[0]
        for j in range(40)
    )
    assert 0.2 * miss == pytest.approx(1e-3, rel=1e-8)
    got, error = simulated_detection(warning, tau, 0.9)
    assert abs(result.detection_probability - got) <= 4 * error
    assert tau < 9 / 92  # the short warnings are the ones missed
    priced = optimal_on_condition_interval(
        warning,
        target_failure_rate=1e-3,
        inspection_cost=20.0,
        found_cost=300.0,
        failure_cost=5000.0,
        **UC82,
    )
    assert priced.interval == pytest.approx(tau, rel=1e-12)
    assert priced.cost_rate == pytest.approx(
        20.0 / tau + 300.0 * priced.found_rate + 5000.0 * priced.failure_rate
    )


def test_a_limit_near_the_onset_rate_or_far_below_it_is_met():
    warning = surv.Weibull.from_params([0.25, 3.0])
    # An interval far past the warnings: one inspection in X / tau of
    # them, found with 0.9, so a detection of 0.9 E[X] / tau.
    far = on_condition(warning, 1e4, **UC82)
    assert far.detection_probability == pytest.approx(
        0.9 * float(warning.mean()) / 1e4, rel=1e-8
    )
    # Near the onset rate, 0.2 (1 - 0.9 E[X] / tau) = 0.2 (1 - 1e-9).
    for pf, mean in ((warning, float(warning.mean())), (0.25, 0.25)):
        near = optimal_on_condition_interval(
            pf, target_failure_rate=0.2 * (1 - 1e-9), **UC82
        )
        assert near.failure_rate <= 0.2 * (1 - 1e-9)
        assert near.interval == pytest.approx(0.9 * mean * 1e9, rel=1e-5)
    # A certain inspection of an exponential warning at rate 4: a warning
    # x is missed with 1 - x / tau where shorter than tau, so the miss is
    # near f(0) tau / 2 = 2 tau for a tiny tau, and a limit of 1e-12 a
    # year at onset 0.2 needs tau near 2.5e-12.
    tiny = optimal_on_condition_interval(
        surv.Exponential.from_params([4.0]),
        onset_rate=0.2,
        target_failure_rate=1e-12,
    )
    assert tiny.failure_rate <= 1e-12
    assert tiny.interval == pytest.approx(1e-12 / 0.2 / 2.0, rel=1e-6)


def test_a_warning_of_length_zero_is_always_missed():
    plain = surv.Weibull.from_params([0.25, 3.0])
    inflated = surv.Weibull.from_params([0.25, 3.0], f0=0.1)
    for tau in (0.05, 0.2, 1.0):
        assert on_condition(
            inflated, tau, **UC82
        ).detection_probability == pytest.approx(
            0.9 * on_condition(plain, tau, **UC82).detection_probability,
            rel=1e-10,
        )
    # A tenth of warnings missed, 0.02 a year, whatever the interval.
    with pytest.raises(ValueError, match="No inspection interval"):
        optimal_on_condition_interval(
            inflated, target_failure_rate=1e-3, **UC82
        )


def test_a_limit_for_on_condition_is_checked():
    with pytest.raises(ValueError, match="none is needed"):
        optimal_on_condition_interval(0.25, target_failure_rate=0.2, **UC82)
    with pytest.raises(ValueError, match="target_failure_rate"):
        optimal_on_condition_interval(0.25, target_failure_rate=0.0, **UC82)
    with pytest.raises(ValueError, match="target_failure_rate"):
        optimal_on_condition_interval(0.25, **UC82)


def test_on_condition_inputs_are_checked():
    with pytest.raises(ValueError, match="detection_probability"):
        on_condition(30.0, 10.0, onset_rate=0.1, detection_probability=0.0)
    with pytest.raises(TypeError, match="pf_interval"):
        on_condition("soon", 10.0, onset_rate=0.1)
    with pytest.raises(ValueError, match="inspection_cost"):
        optimal_on_condition_interval(
            30.0,
            onset_rate=0.1,
            inspection_cost=0.0,
            found_cost=1.0,
            failure_cost=2.0,
        )


def reference_unavailability(life, tau):
    """1 - MTTF / (tau sum R(j tau)), worked out here: the sum to the
    life's 1 - 1e-9 quantile, and past it the integral of R over tau with
    half the last term (the survival falls, so the rest lies within half
    a term of it)."""
    mean = float(life.mean())
    stop = int(float(life.qf(1.0 - 1e-9)) / tau) + 1
    total = 0.0
    for first in range(0, stop, 4_000_000):
        j = np.arange(first, min(stop, first + 4_000_000))
        total += float(np.sum(life.sf(j * tau)))
    rest = quad(lambda x: float(life.sf(x)), stop * tau, np.inf, epsrel=1e-12)[
        0
    ]
    total += rest / tau + 0.5 * float(life.sf(stop * tau))
    return 1.0 - mean / (tau * total)


@pytest.mark.parametrize(
    "life",
    [
        surv.Weibull.from_params([1000.0, 2.0]),
        surv.LogNormal.from_params([7.0, 0.8]),
    ],
    ids=["weibull", "lognormal"],
)
@pytest.mark.parametrize(
    "target",
    [
        dict(target_multiple_failure_rate=1e-5, demand_rate=0.1),
        dict(target_unavailability=1e-2),
        dict(target_unavailability=1e-5),
    ],
    ids=["multiple-1e-5", "u-1e-2", "u-1e-5"],
)
def test_a_target_interval_for_a_life_that_wears(life, target):
    result = optimal_failure_finding_interval(NonRepairable(life), **target)
    goal = target.get("target_unavailability", 1e-4)
    tau, mean = result.interval, float(life.mean())

    def unavailable(tau):
        return reference_unavailability(life, tau)

    assert unavailable(tau) == pytest.approx(goal, rel=1e-6)
    assert result.mean_unavailability <= goal
    assert unavailable(tau * 1.001) > goal
    if goal < 1e-3:  # a short interval: U near tau / (2 MTTF)
        assert tau == pytest.approx(2 * goal * mean, rel=0.02)


@pytest.mark.parametrize(
    "life",
    [
        surv.Weibull.from_params([5000.0, 3.0]),
        surv.Weibull.from_params([1.0, 1.5]),
        surv.LogNormal.from_params([8.0, 0.5]),
    ],
    ids=["seal", "small", "lognormal"],
)
def test_the_chance_reported_at_a_probability_limit_is_within_it(life):
    part = NonRepairable(life)
    for p in (1e-9, 1e-6, 1e-3, 0.01, 0.02, 0.05, 0.3):
        plan = scheduled_replacement(part, target_failure_probability=p)
        assert plan.failure_probability <= p, p
        assert plan.failure_probability == pytest.approx(p, rel=1e-9)


def test_a_tiny_limit_on_condition_keeps_its_digits():
    # A fixed warning: 0.1^299 (1 - 0.9 f) = 1e-300 / 0.2 at f = 5/9.
    fixed = optimal_on_condition_interval(
        0.25, target_failure_rate=1e-300, **UC82
    )
    assert fixed.interval == pytest.approx(0.25 / (299 + 5 / 9), rel=1e-9)
    assert 0.0 < fixed.failure_rate <= 1e-300
    # A Weibull warning of shape 3: over intervals so short that R is 1
    # to 1e-20, the density is 3 x^2 / eta^3, and the miss is the sum of
    # q^k tau^3 / eta^3 3 integral_0^1 (1 - p u) (k + u)^2 du.
    warning = surv.Weibull.from_params([0.25, 3.0])
    tiny = optimal_on_condition_interval(
        warning, target_failure_rate=1e-20, **UC82
    )
    u = np.linspace(0.0, 1.0, 200_001)
    miss = (
        sum(
            0.1**k * 3.0 * np.trapezoid((1 - 0.9 * u) * (k + u) ** 2, u)
            for k in range(40)
        )
        * (tiny.interval / 0.25) ** 3
    )
    assert 0.2 * miss == pytest.approx(1e-20, rel=1e-8)
    assert 0.0 < tiny.failure_rate <= 1e-20


@pytest.mark.parametrize(
    "life, goal",
    [
        (surv.Weibull.from_params([1000.0, 0.8]), 1e-4),
        (surv.Weibull.from_params([1000.0, 4.0]), 1e-1),
        (surv.Weibull.from_params([1000.0, 4.0]), 1e-6),
        (surv.LogNormal.from_params([3.0, 0.3]), 1e-3),
        (surv.LogNormal.from_params([3.0, 0.3]), 1e-5),
        (surv.Exponential.from_params([0.5]), 1e-12),
        (surv.Exponential.from_params([2.0]), 1e-12),
    ],
)
def test_a_target_interval_reports_an_unavailability_within_it(life, goal):
    result = optimal_failure_finding_interval(
        NonRepairable(life), target_unavailability=goal
    )
    assert result.mean_unavailability <= goal
    assert result.mean_unavailability == pytest.approx(goal, rel=1e-9)


def test_an_exponential_target_far_below_any_rounding():
    # 1 - (1 - e^-x) / x = x / 2 - x^2 / 6 + ..., x = lambda tau: a target
    # of 1e-12 is x near 2e-12 (it raised a sign error before).
    for goal in (1e-9, 1e-12):
        result = optimal_failure_finding_interval(
            valve(0.5), target_unavailability=goal
        )
        x = 0.5 * result.interval
        assert x / 2 - x**2 / 6 == pytest.approx(goal, rel=1e-12)


def test_a_limit_below_what_a_number_holds_is_refused_not_misread():
    # Weibull(30, 0.7), found at once (p = 1): a miss of 1e-300 / 0.2
    # needs tau near 30 (1.7 5e-300)^(1 / 0.7), below the smallest double.
    with pytest.raises(NotImplementedError, match="larger target_failure"):
        optimal_on_condition_interval(
            surv.Weibull.from_params([30.0, 0.7]),
            onset_rate=0.2,
            detection_probability=1.0,
            target_failure_rate=1e-300,
        )


@pytest.mark.parametrize("p", [0.5, 0.9, 1.0])
def test_a_tiny_limit_is_tight_for_a_steep_warning(p):
    # Weibull(30, 2): for a tiny tau, F(x) = (x / 30)^2, and the miss is
    # (tau / 30)^2 sum_k q^k (q (2k + 1) + p (k + 1/3)).
    result = optimal_on_condition_interval(
        surv.Weibull.from_params([30.0, 2.0]),
        onset_rate=0.2,
        detection_probability=p,
        target_failure_rate=1e-300,
    )
    q = 1.0 - p
    series = sum(
        q**k * (q * (2 * k + 1) + p * (k + 1 / 3)) for k in range(200)
    )
    miss = (result.interval / 30.0) ** 2 * series
    assert 0.2 * miss == pytest.approx(1e-300, rel=1e-12)
    assert 0.0 < result.failure_rate <= 1e-300


def test_a_fixed_warning_found_at_once_is_tight():
    # p = 1: missed with 1 - 0.25 / tau, so tau = 0.25 / (1 - 5e-8).
    result = optimal_on_condition_interval(
        0.25,
        onset_rate=0.2,
        detection_probability=1.0,
        target_failure_rate=1e-8,
    )
    assert result.interval == pytest.approx(0.25 / (1 - 5e-8), rel=1e-15)
    assert result.failure_rate <= 1e-8
    assert result.failure_rate == pytest.approx(1e-8, rel=1e-8)


def test_a_heavy_tailed_life_keeps_its_tail():
    # LogNormal(3, 1.5): the survival past its 1 - 1e-15 quantile still
    # holds about 1e-11 of the mean life. The reference sums R(j tau) to
    # the e^(3 + 1.5 * 6) point and integrates the rest on pieces between
    # e^(3 + 1.5 z), z up to 40.
    life = surv.LogNormal.from_params([3.0, 1.5])
    tau, mean = 2.0, math.exp(3.0 + 1.5**2 / 2)
    stop = int(math.exp(3.0 + 1.5 * 6) / tau) + 1
    total = float(np.sum(life.sf(np.arange(stop) * tau)))
    edges = [stop * tau] + [math.exp(3.0 + 1.5 * z) for z in (8, 12, 20, 40)]
    rest = sum(
        quad(lambda x: float(life.sf(x)), lo, hi, epsabs=1e-30, epsrel=1e-12)[
            0
        ]
        for lo, hi in zip(edges[:-1], edges[1:])
    )
    total += rest / tau + 0.5 * float(life.sf(stop * tau))
    expected = 1.0 - mean / (tau * total)
    got = failure_finding(NonRepairable(life), tau).mean_unavailability
    assert got == pytest.approx(expected, rel=1e-11)


def test_on_condition_raises_no_integration_warning(recwarn):
    import warnings

    from scipy.integrate import IntegrationWarning

    warnings.simplefilter("error", IntegrationWarning)
    narrow = surv.LogNormal.from_params([3.0, 0.3])
    assert on_condition(narrow, 40.0, **UC82).failure_rate > 0.0
    best = optimal_on_condition_interval(
        narrow, target_failure_rate=1e-3, **UC82
    )
    assert 0.0 < best.failure_rate <= 1e-3


def test_a_detection_too_small_to_change_one_less_it():
    # p = 1e-17: 1 - p rounds to 1, but each warning is still all but
    # surely missed: the failures come at the onset rate.
    result = on_condition(
        surv.Weibull.from_params([30.0, 2.0]),
        5.0,
        onset_rate=0.2,
        detection_probability=1e-17,
    )
    assert result.failure_rate == pytest.approx(0.2, rel=1e-12)


@pytest.mark.parametrize("pf", [30.0, 0.001])
def test_a_fixed_warning_found_at_once_meets_a_tiny_limit(pf):
    # p = 1: a warning is missed only by an interval longer than it, so
    # the longest interval within 1e-100 is the warning's length, to an
    # ulp.
    result = optimal_on_condition_interval(
        pf,
        onset_rate=0.2,
        detection_probability=1.0,
        target_failure_rate=1e-100,
    )
    assert result.interval == pytest.approx(pf, rel=1e-15)
    assert result.failure_rate <= 1e-100


def test_a_warning_some_of_which_never_end():
    from repyability.tests.catalogue import shares_life

    result = optimal_on_condition_interval(
        shares_life(),
        onset_rate=0.2,
        detection_probability=0.9,
        target_failure_rate=0.05,
    )
    assert result.failure_rate <= 0.05
    assert result.failure_rate == pytest.approx(0.05, rel=1e-9)


def test_a_miss_summed_over_too_many_intervals_is_refused(monkeypatch):
    # A tiny detection probability misses a warning over a great many
    # inspections: past the cap the sum is refused, not cut short (it
    # reported 0.32 where the miss is about 0.77, at the cap of 200,000).
    from repyability.maintenance import _decisions

    monkeypatch.setattr(_decisions, "_MAX_INTERVALS", 50)
    with pytest.raises(NotImplementedError, match="detection_probability"):
        on_condition(
            surv.Weibull.from_params([30.0, 2.0]),
            0.1,
            onset_rate=0.2,
            detection_probability=1e-3,
        )


def test_a_detection_probability_below_the_smallest_normal_number():
    # p = 1e-307: log1p(-p) is -1e-307, and the bound's m overflowed.
    result = on_condition(
        surv.Weibull.from_params([30.0, 2.0]),
        1.0,
        onset_rate=0.2,
        detection_probability=1e-307,
    )
    assert result.failure_rate == pytest.approx(0.2, rel=1e-12)


def test_a_miss_at_the_cap_is_held_to_the_one_rule(monkeypatch):
    # The sum stops once what is left, at most q^k R(k tau), is 1e-16 of
    # it, and at the cap only then. Intervals of 0.5, a cap of 50: with
    # p = 0.6, 0.4^50 R(25) is 9e-18 of the miss, summed in full within
    # the cap; with p = 0.5, 0.5^50 R(25) is 4e-13 of it: refused, not
    # kept to a looser tolerance at the cap.
    from repyability.maintenance import _decisions

    warning = surv.Weibull.from_params([30.0, 2.0])
    full = _decisions._miss(warning, 0.5, 0.6)
    monkeypatch.setattr(_decisions, "_MAX_INTERVALS", 50)
    assert _decisions._miss(warning, 0.5, 0.6) == full
    with pytest.raises(NotImplementedError, match="detection_probability"):
        _decisions._miss(warning, 0.5, 0.5)


@pytest.mark.parametrize("p", [0.9, 0.1, 1e-3, 1e-4])
def test_a_miss_of_an_exponential_warning_against_its_closed_form(p):
    # Rate 0.2, every 0.5: interval k holds r^k of the warnings, r =
    # exp(-0.1), each missed by its first k inspections and then with
    # q (1 - r) + p (1 - (1 - r) / 0.1), so the miss is that over 1 - q r.
    from repyability.maintenance import _decisions

    q, r = 1.0 - p, math.exp(-0.1)
    each = q * -math.expm1(-0.1) + p * (1.0 + math.expm1(-0.1) / 0.1)
    expected = each / (1.0 - q * r)
    warning = surv.Exponential.from_params([0.2])
    assert _decisions._miss(warning, 0.5, p) == pytest.approx(
        expected, rel=1e-13
    )
    # Half the warnings never end, and are never missed before a
    # failure: the miss is half, whatever p (the sum stops on what is
    # left to end, not on q^k alone).
    half = surv.Exponential.from_params([0.2], lfp_p=0.5)
    assert _decisions._miss(half, 0.5, p) == pytest.approx(
        0.5 * expected, rel=1e-13
    )


# -- each limit's answer is the last number within it -------------------------


def _limits():
    """``(found, value at, limit)``: an answer within a limit, and the
    value the limit is held to at any other interval or age."""
    spread = surv.Weibull.from_params([0.25, 3.0])
    tested = NonRepairable(surv.Weibull.from_params([2000.0, 1.5]))
    return {
        "probability": (
            scheduled_replacement(seal(), target_failure_probability=0.01),
            lambda t: scheduled_replacement(seal(), t).failure_probability,
            0.01,
        ),
        "rate": (
            scheduled_replacement(seal(), target_failure_rate=1e-4),
            lambda t: scheduled_replacement(seal(), t).failure_rate,
            1e-4,
        ),
        "unavailability": (
            optimal_failure_finding_interval(
                tested, target_unavailability=1e-3
            ),
            lambda t: failure_finding(tested, t).mean_unavailability,
            1e-3,
        ),
        "fixed warning": (
            optimal_on_condition_interval(
                0.25, target_failure_rate=1e-3, **UC82
            ),
            lambda t: on_condition(0.25, t, **UC82).failure_rate,
            1e-3,
        ),
        "spread warning": (
            optimal_on_condition_interval(
                spread, target_failure_rate=1e-3, **UC82
            ),
            lambda t: on_condition(spread, t, **UC82).failure_rate,
            1e-3,
        ),
    }


@pytest.mark.parametrize(
    "name",
    [
        "probability",
        "rate",
        "unavailability",
        "fixed warning",
        "spread warning",
    ],
)
def test_each_limit_s_answer_is_the_last_number_within_it(name):
    found, value, limit = _limits()[name]
    assert value(found.interval) <= limit
    assert value(np.nextafter(found.interval, np.inf)) > limit


def test_a_standby_life_s_age_for_a_chance_is_found():
    # Two units of exponential lives in cold standby, which have no
    # quantile: the chance of a failure by T is the Erlang's, 1 -
    # exp(-lam T) (1 + lam T), and the age is the last number within it.
    from repyability.rbd.standby_node import StandbyModel

    lam = 0.01
    unit = surv.Exponential.from_params([lam])
    part = NonRepairable(StandbyModel([unit, unit]))
    T = scheduled_replacement(part, target_failure_probability=0.1).interval

    def erlang(t):
        return -math.expm1(-lam * t) - lam * t * math.exp(-lam * t)

    assert scheduled_replacement(part, T).failure_probability <= 0.1
    after = np.nextafter(T, np.inf)
    assert scheduled_replacement(part, after).failure_probability > 0.1
    assert erlang(T) == pytest.approx(0.1, rel=1e-12)


@pytest.mark.parametrize(
    "ask, name",
    [
        (run_to_failure, "part"),
        (lambda part: scheduled_replacement(part, 10.0), "part"),
        (lambda part: failure_finding(part, 10.0), "protective"),
        (
            lambda part: failure_finding_window(part, [10.0], 100.0),
            "protective",
        ),
        (
            lambda part: optimal_failure_finding_interval(
                part, target_unavailability=0.01
            ),
            "protective",
        ),
    ],
)
def test_a_life_alone_is_no_part(ask, name):
    life = surv.Weibull.from_params([100.0, 2.0])
    ask(NonRepairable(life))
    with pytest.raises(
        TypeError, match=f"^{name} must be a NonRepairable, got Parametric"
    ):
        ask(life)
