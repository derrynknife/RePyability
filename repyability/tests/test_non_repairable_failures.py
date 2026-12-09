"""The failures of a part replaced when it fails, over a window from its
current unit's age (``NonRepairable.failures``; #319, UC-5 of
``repyability/maintenance/README.md``), and its costs given to the
constructor."""

import json
import math

import numpy as np
import pytest
import surpyval as surv

from repyability import FailureForecast, NonRepairable

LIFE = surv.Weibull.from_params([365.0, 2.0])
BEARING = NonRepairable(LIFE, unplanned_cost=400.0)


def simulated_failures(scale, shape, age, days, n=400_000, seed=0, fix=0.0):
    """The failures of a Weibull unit of ``age`` and its replacements in
    ``days``, each replacement taking ``fix``, simulated plainly: the mean
    count and its standard error."""
    rng = np.random.default_rng(seed)
    held = (age / scale) ** shape
    left = scale * (held - np.log(rng.random(n))) ** (1 / shape) - age
    count, time = np.zeros(n), left
    running = time < days
    while running.any():
        count[running] += 1
        fresh = scale * (-np.log(rng.random(running.sum()))) ** (1 / shape)
        time[running] += fix + fresh
        running = time < days
    return count.mean(), count.std() / math.sqrt(n)


def test_the_bearing_over_82_days_from_224():
    # UC-5: a bearing 224 days old, over the next 82 days.
    forecast = BEARING.failures(82.0, age=224.0)
    assert isinstance(forecast, FailureForecast)
    held, reached = (224 / 365) ** 2, (306 / 365) ** 2
    assert forecast.probability == pytest.approx(
        -math.expm1(held - reached), rel=1e-12
    )
    mean, error = simulated_failures(365.0, 2.0, 224.0, 82.0)
    assert abs(forecast.expected_failures - mean) < 4 * error
    assert forecast.expected_failures == pytest.approx(0.2830, abs=5e-4)
    assert forecast.expected_cost == pytest.approx(
        400.0 * forecast.expected_failures, rel=1e-12
    )
    assert forecast.window == 82.0 and forecast.age == 224.0


def test_an_exponential_life_fails_at_its_rate_whatever_its_age():
    rate = 1 / 200.0
    unit = NonRepairable(surv.Exponential.from_params([rate]))
    for age in (0.0, 180.0):
        forecast = unit.failures(365.0, age=age)
        assert forecast.probability == pytest.approx(
            -math.expm1(-rate * 365.0), rel=1e-10
        )
        assert forecast.expected_failures == pytest.approx(
            rate * 365.0, rel=1e-6
        )


@pytest.mark.parametrize("age, days", [(0, 365), (500, 120), (100, 700)])
def test_the_failures_are_the_renewal_count_simulated(age, days):
    unit = NonRepairable(surv.Weibull.from_params([300.0, 3.0]))
    mean, error = simulated_failures(300.0, 3.0, age, days, seed=age)
    forecast = unit.failures(float(days), age=float(age))
    assert abs(forecast.expected_failures - mean) < 4 * error


def test_a_replacement_that_takes_time_delays_the_next_failures():
    # Ten days to replace each failed unit: fewer failures fit in the
    # window, as simulated, and the chance of the first is unchanged.
    fix = surv.ExactEventTime.from_params([10.0])
    slow = NonRepairable(surv.Weibull.from_params([100.0, 1.5]), fix)
    quick = NonRepairable(surv.Weibull.from_params([100.0, 1.5]))
    mean, error = simulated_failures(100.0, 1.5, 50.0, 400.0, seed=3, fix=10.0)
    slow_forecast = slow.failures(400.0, age=50.0)
    assert abs(slow_forecast.expected_failures - mean) < 4 * error
    assert (
        slow_forecast.expected_failures
        < quick.failures(400.0, 50.0).expected_failures
    )
    assert slow_forecast.probability == quick.failures(400.0, 50.0).probability


def test_windows_at_once():
    windows = np.array([0.0, 30.0, 82.0, 365.0])
    forecast = BEARING.failures(windows, age=224.0)
    assert forecast.expected_failures.shape == (4,)
    assert forecast.expected_failures[0] == 0.0
    assert np.all(np.diff(forecast.expected_failures) > 0)
    for window, failures, chance in zip(
        windows, forecast.expected_failures, forecast.probability
    ):
        one = BEARING.failures(window, age=224.0)
        # The renewal count is worked out to about 1e-7 (expected_events),
        # on a grid that depends on the windows asked for together.
        assert one.expected_failures == pytest.approx(failures, rel=1e-6)
        assert one.probability == pytest.approx(chance, rel=1e-12, abs=1e-15)


def test_a_short_window_has_about_one_failure_at_most():
    # Over a day, a new unit failing as well is negligible: the expected
    # failures are the chance of the first.
    forecast = BEARING.failures(1.0, age=224.0)
    assert forecast.expected_failures == pytest.approx(
        forecast.probability, rel=1e-4
    )


def test_no_unplanned_cost_is_none():
    unit = NonRepairable(LIFE)
    assert unit.failures(82.0, age=224.0).expected_cost is None


def test_the_forecast_goes_through_json():
    forecast = BEARING.failures(82.0, age=224.0)
    plain = json.loads(json.dumps(forecast.to_dict()))
    assert plain["window"] == 82.0
    assert plain["age"] == 224.0
    assert plain["expected_cost"] == pytest.approx(forecast.expected_cost)


def test_a_unit_that_cannot_be_working_at_its_age_is_refused():
    fixed = NonRepairable(surv.ExactEventTime.from_params([10.0]))
    with pytest.raises(ValueError, match="no chance"):
        fixed.failures(30.0, age=20.0)


@pytest.mark.parametrize("t", [-1.0, float("inf"), "82", [1.0, -2.0]])
def test_a_window_is_at_least_0(t):
    with pytest.raises((ValueError, TypeError), match="t must"):
        BEARING.failures(t, age=0.0)


@pytest.mark.parametrize("age", [-1.0, float("inf"), True, "224"])
def test_an_age_is_at_least_0(age):
    with pytest.raises(ValueError, match="age"):
        BEARING.failures(82.0, age=age)


def test_the_costs_given_to_the_constructor():
    both = NonRepairable(LIFE, planned_cost=150, unplanned_cost=400)
    assert (both.cp, both.cu) == (150.0, 400.0)
    set_after = NonRepairable(LIFE)
    set_after.set_costs_planned_and_unplanned(150, 400)
    assert both.find_optimal_replacement() == pytest.approx(
        set_after.find_optimal_replacement(), rel=1e-12
    )
    # One alone: failures need only the unplanned cost; the age
    # replacement needs both.
    assert NonRepairable(LIFE, unplanned_cost=400).cu == 400.0
    with pytest.raises(ValueError, match="costs not set"):
        NonRepairable(LIFE, unplanned_cost=400).find_optimal_replacement()
    with pytest.raises(ValueError, match="costs not set"):
        NonRepairable(LIFE, planned_cost=150).find_optimal_replacement()


@pytest.mark.parametrize(
    "costs, match",
    [
        ({"planned_cost": -1.0}, "planned_cost"),
        ({"unplanned_cost": float("inf")}, "unplanned_cost"),
        ({"unplanned_cost": True}, "unplanned_cost"),
        ({"planned_cost": "150"}, "planned_cost"),
        ({"planned_cost": 400, "unplanned_cost": 150}, "less than"),
    ],
)
def test_the_costs_are_checked(costs, match):
    with pytest.raises(ValueError, match=match):
        NonRepairable(LIFE, **costs)


def test_the_costs_are_given_by_name():
    with pytest.raises(TypeError):
        NonRepairable(LIFE, None, 150, 400)


# -- the latest window within a limit (UC-85) --------------------------------

SEAL = NonRepairable(
    surv.Weibull.from_params([5000.0, 3.0]), unplanned_cost=50_000.0
)


def test_the_latest_window_for_a_chance_is_the_closed_form():
    latest = SEAL.failures(age=3000.0, target_failure_probability=0.02)
    # UC-85: R(a + t) = 0.98 R(a), a + t = 5000 (0.216 - ln 0.98)^(1/3).
    expected = 5000.0 * (0.216 - math.log(0.98)) ** (1 / 3) - 3000.0
    assert latest.window == pytest.approx(expected, rel=1e-12)
    assert round(latest.window, 2) == 90.76
    assert latest.probability <= 0.02
    assert latest.probability == pytest.approx(0.02, rel=1e-12)
    assert latest.age == 3000.0
    assert SEAL.failures(latest.window * 1.0001, 3000.0).probability > 0.02


def test_the_latest_window_for_an_expected_cost():
    latest = SEAL.failures(age=3000.0, target_expected_cost=2500.0)
    assert round(latest.window, 1) == 220.8
    assert latest.expected_cost <= 2500.0
    assert latest.expected_cost == pytest.approx(2500.0, rel=1e-12)
    # Nearly all the current unit's: its chance is 5% less a new unit's.
    held = 0.6**3
    first = 1.0 - math.exp(held - ((3000.0 + latest.window) / 5000.0) ** 3)
    assert first == pytest.approx(0.05, abs=1e-5)
    scan = np.linspace(200.0, 240.0, 401)
    costs = SEAL.failures(scan, 3000.0).expected_cost
    assert np.all(costs[scan < latest.window] <= 2500.0)
    assert np.all(costs[scan > latest.window] > 2500.0)
    both = SEAL.failures(
        age=3000.0,
        target_failure_probability=0.02,
        target_expected_cost=2500.0,
    )
    assert both.window == pytest.approx(90.75771068281392, rel=1e-12)


def test_a_cost_limit_some_units_never_failing_is_held_to_its_bound():
    life = surv.Weibull.from_params([5000.0, 3.0], lfp_p=0.3)
    part = NonRepairable(life, unplanned_cost=10.0)
    # From age 100, the unit fails at all with 1 - 0.7 / R(100), and each
    # new unit with 0.3: at most 10 (1 - 0.7 / R(100)) / 0.7 in all.
    bound = 10.0 * (1.0 - 0.7 / float(life.sf(100.0))) / 0.7
    assert bound == pytest.approx(4.2857, abs=1e-4)
    latest = part.failures(age=100.0, target_expected_cost=0.5 * bound)
    assert latest.expected_cost == pytest.approx(0.5 * bound, rel=1e-12)
    with pytest.raises(ValueError, match="at most 4.28"):
        part.failures(age=100.0, target_expected_cost=bound * 1.01)
    with pytest.raises(ValueError, match="however long it runs"):
        part.failures(age=100.0, target_failure_probability=0.5)


def test_a_limit_is_checked():
    with pytest.raises(ValueError, match="one of them"):
        SEAL.failures(age=3000.0)
    with pytest.raises(ValueError, match="one of them"):
        SEAL.failures(10.0, 3000.0, target_failure_probability=0.02)
    with pytest.raises(ValueError, match="unplanned_cost"):
        NonRepairable(LIFE).failures(age=10.0, target_expected_cost=1.0)
    with pytest.raises(ValueError, match="target_failure_probability"):
        SEAL.failures(age=3000.0, target_failure_probability=1.0)
    with pytest.raises(ValueError, match="target_expected_cost"):
        SEAL.failures(age=3000.0, target_expected_cost=True)


@pytest.mark.parametrize("age", [10_000.0, 15_000.0, 25_000.0])
def test_the_latest_window_keeps_its_digits_at_large_ages(age):
    # R(age) is 3e-4, 2e-12 and 5e-55: the window is the cumulative
    # hazard's, 5000 ((age / 5000)^3 - ln 0.98)^(1/3) - age.
    latest = SEAL.failures(age=age, target_failure_probability=0.02)
    held = (age / 5000.0) ** 3
    expected = 5000.0 * (held - math.log(0.98)) ** (1 / 3) - age
    assert latest.window == pytest.approx(expected, rel=1e-10)
    assert latest.probability <= 0.02


def test_the_latest_window_for_a_tiny_chance():
    latest = SEAL.failures(age=3000.0, target_failure_probability=1e-15)
    expected = 5000.0 * (0.216 + 1e-15) ** (1 / 3) - 3000.0
    assert latest.window == pytest.approx(expected, rel=1e-6)


def test_a_cost_limit_never_reached_or_always_passed():
    free = NonRepairable(
        surv.Weibull.from_params([5000.0, 3.0]), unplanned_cost=0.0
    )
    with pytest.raises(ValueError, match="at most 0 however long"):
        free.failures(age=0.0, target_expected_cost=5.0)
    # Units dead on arrival: the expected failures jump at once.
    doa = NonRepairable(
        surv.Weibull.from_params([5000.0, 3.0], f0=0.1), unplanned_cost=10.0
    )
    with pytest.raises(ValueError, match="however short the window"):
        doa.failures(age=0.0, target_expected_cost=1.0)
    # An infinite mean: searched from the median.
    heavy = NonRepairable(
        surv.LogLogistic.from_params([1000.0, 0.9]), unplanned_cost=10.0
    )
    latest = heavy.failures(age=0.0, target_expected_cost=5.0)
    assert latest.expected_cost <= 5.0
    assert latest.expected_cost == pytest.approx(5.0, rel=1e-9)


def test_with_both_limits_one_never_reached_leaves_the_other():
    life = surv.Weibull.from_params([5000.0, 3.0], lfp_p=0.3)
    part = NonRepairable(life, unplanned_cost=10.0)
    both = part.failures(
        age=100.0, target_failure_probability=0.5, target_expected_cost=2.0
    )
    alone = part.failures(age=100.0, target_expected_cost=2.0)
    assert both.window == alone.window
    with pytest.raises(ValueError, match="0.299998.*4.28569"):
        part.failures(
            age=100.0,
            target_failure_probability=0.5,
            target_expected_cost=50.0,
        )


def _lives():
    from repyability.tests.catalogue import mixture_life

    return {
        "weibull": (surv.Weibull.from_params([5000.0, 3.0]), 5000.0),
        "mixture": (mixture_life(), 150.0),
        "lognormal": (surv.LogNormal.from_params([8.0, 0.5]), 3000.0),
    }


@pytest.mark.parametrize("name", ["weibull", "mixture", "lognormal"])
def test_the_chance_reported_is_within_the_limit_everywhere(name):
    life, scale = _lives()[name]
    part = NonRepairable(life)
    for age in scale * np.array([0.0, 0.1, 0.4, 0.8, 1.2, 1.6]):
        for p in (1e-6, 1e-3, 0.02, 0.1, 0.3):
            latest = part.failures(age=age, target_failure_probability=p)
            assert latest.probability <= p, (age, p)
            assert latest.probability == pytest.approx(p, rel=1e-6)


@pytest.mark.parametrize("limit", [1e-9, 1e-11])
def test_a_small_cost_limit_is_met_by_a_short_window(limit):
    # An exponential life of mean 1000 from new, 1 a failure: the
    # expected cost over t is t / 1000.
    part = NonRepairable(
        surv.Exponential.from_params([1e-3]), unplanned_cost=1.0
    )
    latest = part.failures(age=0.0, target_expected_cost=limit)
    assert latest.window == pytest.approx(1000.0 * limit, rel=1e-4)
    assert latest.expected_cost <= limit


def test_a_new_unit_dead_on_arrival_counts_in_its_chance():
    # f0 = 0.1 of new units are dead on arrival: from new the chance of a
    # failure in t is F(t) = 0.1 + 0.9 (1 - exp(-(t / 5000)^3)), as the
    # expected failures count them (f0 / (1 - f0) at once).
    part = NonRepairable(
        surv.Weibull.from_params([5000.0, 3.0], f0=0.1), unplanned_cost=1.0
    )
    short = part.failures(1e-9, 0.0)
    assert short.probability == pytest.approx(0.1, rel=1e-12)
    assert short.expected_failures == pytest.approx(0.1 / 0.9, rel=1e-9)
    later = part.failures(3000.0, 0.0)
    assert later.probability == pytest.approx(
        0.1 + 0.9 * -math.expm1(-0.216), rel=1e-12
    )
    # From an age, the unit is known to work: conditioned as before.
    aged = part.failures(100.0, 3000.0)
    survival = math.exp(-((3100.0 / 5000.0) ** 3) + 0.216)
    assert aged.probability == pytest.approx(1.0 - survival, rel=1e-10)
    with pytest.raises(ValueError, match="failed on arrival"):
        part.failures(age=0.0, target_failure_probability=0.05)
    latest = part.failures(age=0.0, target_failure_probability=0.2)
    assert latest.probability <= 0.2
    assert latest.probability == pytest.approx(0.2, rel=1e-9)
    # 0.1 + 0.9 (1 - exp(-(t / 5000)^3)) = 0.2: t = 5000 ln(9/8)^(1/3).
    assert latest.window == pytest.approx(
        5000.0 * math.log(9 / 8) ** (1 / 3), rel=1e-9
    )
    # In a window of 0 nothing has failed, as the counts have it.
    nothing = part.failures(0.0, 0.0)
    assert nothing.probability == 0.0 and nothing.expected_failures == 0.0


def test_a_diagram_with_a_component_dead_on_arrival_from_new():
    from repyability import NonRepairableRBD

    life = NonRepairableRBD(
        [("in", "a"), ("a", "out")],
        {"a": surv.Weibull.from_params([5000.0, 3.0], f0=0.1)},
    )
    part = NonRepairable(life)
    chance = part.failures(100.0, 0.0).probability
    assert chance == pytest.approx(
        0.1 + 0.9 * -math.expm1(-(0.02**3)), rel=1e-9
    )


def test_a_cost_ceiling_from_new_counts_units_dead_on_arrival():
    # f0 = 0.1 and half of the rest never fail: from new each unit fails
    # with 0.5, so the expected failures come to 0.5 / 0.5 = 1 in all.
    life = surv.Weibull.from_params([5000.0, 3.0], f0=0.1, lfp_p=0.5)
    part = NonRepairable(life, unplanned_cost=1.0)
    latest = part.failures(age=0.0, target_expected_cost=0.9)
    assert latest.expected_cost <= 0.9
    with pytest.raises(ValueError, match="at most 1 however long"):
        part.failures(age=0.0, target_expected_cost=1.0)


def test_a_limit_at_the_chance_dead_on_arrival_is_refused():
    part = NonRepairable(surv.Weibull.from_params([5000.0, 3.0], f0=0.1))
    with pytest.raises(ValueError, match="at or above the limit"):
        part.failures(age=0.0, target_failure_probability=0.1)


def test_a_renewal_forecast_from_new_counts_units_dead_on_arrival():
    # Renewed every 200 hours from new: each interval's risk is the same,
    # F(200) = 0.1 + 0.9 (1 - exp(-(200 / 900)^3)), the first included.
    part = NonRepairable(
        surv.Weibull.from_params([900.0, 3.0], f0=0.1),
        planned_cost=1.0,
        unplanned_cost=5.0,
    )
    risks = part.renewal_forecast(1000.0, 200.0, resets=True)
    expected = 0.1 + 0.9 * -math.expm1(-((200.0 / 900.0) ** 3))
    assert risks.risk_before_service == pytest.approx(
        [expected] * 4, rel=1e-12
    )


@pytest.mark.parametrize("shape, limit", [(0.3, 1e-5), (0.5, 1e-10)])
def test_a_cost_limit_for_a_hazard_infinite_at_0(shape, limit):
    # A falling hazard: from new the expected failures over a short t are
    # (t / 1000)^shape, so the window is 1000 limit^(1 / shape).
    part = NonRepairable(
        surv.Weibull.from_params([1000.0, shape]), unplanned_cost=1.0
    )
    latest = part.failures(age=0.0, target_expected_cost=limit)
    assert latest.window == pytest.approx(
        1000.0 * limit ** (1 / shape), rel=1e-4
    )
    assert latest.expected_cost <= limit


def test_a_cost_limit_below_what_the_counts_resolve_is_refused():
    part = NonRepairable(
        surv.Exponential.from_params([1e-3]), unplanned_cost=2.0
    )
    with pytest.raises(ValueError, match="at least 2e-12"):
        part.failures(age=0.0, target_expected_cost=1e-16)
    latest = part.failures(age=0.0, target_expected_cost=2e-12)
    assert latest.window == pytest.approx(1e-9, rel=1e-4)


@pytest.mark.parametrize("age, limit", [(3000.0, 2500.0), (0.0, 100.0)])
def test_the_window_for_a_cost_is_the_last_number_within_it(age, limit):
    # The latest window: its expected cost within the limit, and the
    # next number up past it.
    latest = SEAL.failures(age=age, target_expected_cost=limit)
    after = np.nextafter(latest.window, np.inf)
    assert latest.expected_cost <= limit
    assert SEAL.failures(after, age).expected_cost > limit


@pytest.mark.parametrize("age, p", [(3000.0, 0.02), (0.0, 0.3)])
def test_the_window_for_a_chance_is_the_last_number_within_it(age, p):
    # As for a cost: the next number up passes the limit.
    latest = SEAL.failures(age=age, target_failure_probability=p)
    after = np.nextafter(latest.window, np.inf)
    assert latest.probability <= p
    assert SEAL.failures(after, age).probability > p
