"""A hidden failure's test that takes time (``test_duration``) and a device
every test leaves as new (``renewed_at_test``), in ``failure_finding`` and
``optimal_failure_finding_interval`` (UC-96 of
``repyability/maintenance/README.md``).

Checked against closed forms (an exponential, a uniform and a Weibull
life), a one-component ``RepairableRBD`` with the same test, and a seeded
simulation of the plan that uses none of the formulas; the intervals
against fine scans of the unavailability written out here.
"""

import json
import math
import re

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad
from scipy.special import gammainc
from surpyval import MixtureModel

from repyability import (
    FailureFinding,
    NonRepairable,
    RepairableRBD,
    failure_finding,
    failure_finding_window,
    optimal_failure_finding_interval,
)


def weibull(scale, shape):
    return surv.Weibull.from_params([scale, shape])


def weibull_mean(scale, shape):
    return scale * math.gamma(1.0 + 1.0 / shape)


def kept(life, mean, taus, d=0.0):
    """The mean unavailability of a device that keeps its age: ``1 - MTTF
    / (tau sum_{j>=0} R(j s))``, ``s = tau - d``, the sum written out to
    where a survival is below 1e-17."""
    taus, last = np.atleast_1d(np.asarray(taus, dtype=float)), 1.0
    while np.max(life.sf(np.array([last]))) > 1e-17:
        last *= 2.0
    total = [
        1.0 + np.sum(life.sf(np.arange(1, int(last / s) + 2) * s))
        for s in taus - d
    ]
    return 1.0 - mean / (taus * np.array(total))


def renewed(scale, shape, taus, d=0.0):
    """That of a Weibull device as new after every test: ``1 - (1 / tau)
    integral_0^s R``, the integral an incomplete gamma function."""
    taus = np.atleast_1d(np.asarray(taus, dtype=float))
    z = ((taus - d) / scale) ** shape
    return 1.0 - weibull_mean(scale, shape) * gammainc(1.0 / shape, z) / taus


TRIP = 200_000.0, 2.0  # UC-96's, off line 8 hours for each test
VALVE = 40_000.0, 2.5  # UC-96's, overhauled at each test


def spread(mean, price):
    """Times in service between tests, 0.1% apart, about where a test
    that costs ``price`` a unit of downtime is best."""
    low = 0.2 * math.sqrt(2.0 * price * mean)
    return np.exp(np.arange(math.log(low), math.log(9.0 * mean), 1e-3))


def least(of, taus):
    """``(tau, of(tau))`` where ``of`` is least over ``taus``, looked at
    again 200 times as finely about the best of them (a steep life's
    valleys are narrow)."""
    for _ in range(2):
        values = of(taus)
        i = int(np.argmin(values))
        best = float(taus[i]), float(values[i])
        ends = taus[max(i - 1, 0)], taus[min(i + 1, len(taus) - 1)]
        taus = np.linspace(*ends, 401)
    return best


def trip():
    return NonRepairable(weibull(*TRIP))


def valve():
    return NonRepairable(weibull(*VALVE))


# -- the numbers at an interval ----------------------------------------------


def test_uc96_a_trip_off_line_for_its_test_and_a_valve_overhauled_at_each():
    result = failure_finding(trip(), 4380.0, test_duration=8.0)
    assert round(result.mean_unavailability, 7) == 0.0139872
    assert result.test_unavailability == 8.0 / 4380.0
    assert result.test_duration == 8.0 and result.renewed_at_test is False
    assert round(failure_finding(trip(), 4380.0).mean_unavailability, 7) == (
        0.0122050
    )
    overhauled = failure_finding(valve(), 17_520.0, renewed_at_test=True)
    # z (1/3.5 - z/12 + z^2/51 - ...), z = (17520 / 40000)^2.5, by hand.
    z = (17_520.0 / 40_000.0) ** 2.5
    series = sum(
        -((-z) ** n) / (math.factorial(n) * (2.5 * n + 1)) for n in range(1, 9)
    )
    assert overhauled.mean_unavailability == pytest.approx(series, rel=1e-9)
    assert round(overhauled.mean_unavailability, 7) == 0.0349716
    assert overhauled.failures_found_rate == pytest.approx(
        -math.expm1(-z) / 17_520.0, rel=1e-12
    )
    assert round(overhauled.mean_time_to_find) == 5139
    assert overhauled.renewed_at_test is True
    assert overhauled.test_unavailability == 0.0
    assert round(
        failure_finding(valve(), 17_520.0).mean_unavailability, 7
    ) == (0.1976096)


@pytest.mark.parametrize("d", [0.0, 0.001, 1.0, 50.0])
@pytest.mark.parametrize("tau", [51.0, 300.0, 4000.0])
def test_an_exponential_device_in_closed_form(tau, d):
    # In service s = tau - d of every tau, it works (1 - exp(-rate s)) /
    # rate of it on average, whether or not a test renews it.
    rate, s = 0.001, tau - d
    part = NonRepairable(surv.Exponential.from_params([rate]))
    ends = -math.expm1(-rate * s)
    for renewed_at_test in (False, True):
        result = failure_finding(
            part,
            tau,
            test_duration=d,
            renewed_at_test=renewed_at_test,
            demand_rate=0.02,
        )
        assert result.mean_unavailability == pytest.approx(
            1.0 - ends / (rate * tau), rel=1e-12
        )
        assert result.failures_found_rate == pytest.approx(
            ends / tau, rel=1e-12
        )
        assert result.mean_time_to_find == pytest.approx(
            s / ends - 1.0 / rate, rel=1e-9
        )
        assert result.multiple_failure_rate == pytest.approx(
            0.02 * result.mean_unavailability, rel=1e-12
        )
        assert result.test_unavailability == d / tau
        assert result.tests_rate == 1.0 / tau


def test_a_uniform_life_renewed_at_each_test_in_closed_form():
    # Failing evenly over 500 to 1000: 300 h past 500, F is 0.6 and its
    # integral 300^2 / 2 / 500 = 90.
    part = NonRepairable(surv.Uniform.from_params([500.0, 1000.0]))
    for tau, d in ((800.0, 0.0), (820.0, 20.0)):
        result = failure_finding(
            part, tau, test_duration=d, renewed_at_test=True
        )
        assert result.mean_unavailability == pytest.approx(
            (d + 90.0) / tau, rel=1e-12
        )
        assert result.failures_found_rate == pytest.approx(
            0.6 / tau, rel=1e-12
        )
        assert result.mean_time_to_find == pytest.approx(150.0, rel=1e-12)
    # Tested before it can fail: nothing is found, so nothing lies hidden.
    early = failure_finding(
        part, 400.0, test_duration=4.0, renewed_at_test=True
    )
    assert early.mean_unavailability == 0.01
    assert early.failures_found_rate == 0.0
    assert math.isnan(early.mean_time_to_find)


@pytest.mark.parametrize("d", [0.0, 5.0])
@pytest.mark.parametrize("tau", [30.0, 400.0, 3000.0])
@pytest.mark.parametrize("shape", [0.6, 1.0, 2.5, 8.0])
def test_a_weibull_device_in_both_variants(shape, tau, d):
    life, mean = weibull(1000.0, shape), weibull_mean(1000.0, shape)
    part = NonRepairable(life)
    keeps = failure_finding(part, tau, test_duration=d)
    u = kept(life, mean, tau, d)[0]
    assert keeps.mean_unavailability == pytest.approx(u, rel=1e-9)
    # It works the rest of the time, a mean life to each failure found.
    assert keeps.failures_found_rate == pytest.approx(
        (1.0 - u) / mean, rel=1e-9
    )
    new = failure_finding(part, tau, test_duration=d, renewed_at_test=True)
    assert new.mean_unavailability == pytest.approx(
        renewed(1000.0, shape, tau, d)[0], rel=1e-9, abs=1e-15
    )
    assert new.failures_found_rate == pytest.approx(
        float(life.ff(tau - d)) / tau, rel=1e-12
    )


@pytest.mark.parametrize("d", [0.0, 12.0])
@pytest.mark.parametrize(
    "life, mean",
    [
        (surv.LogNormal.from_params([6.0, 0.7]), math.exp(6.0 + 0.7**2 / 2)),
        (surv.Gamma.from_params([2.0, 0.004]), 500.0),
        (surv.Uniform.from_params([500.0, 1000.0]), 750.0),
        (
            surv.Weibull.from_params([400.0, 1.5], gamma=100.0),
            100.0 + weibull_mean(400.0, 1.5),
        ),
        (
            surv.Weibull.from_params([400.0, 1.5], hr=3.0),
            weibull_mean(400.0 * 3.0 ** (-1 / 1.5), 1.5),
        ),
        (
            MixtureModel.from_params(
                dist=surv.Weibull,
                params=[[100.0, 4.0], [1000.0, 3.0]],
                w=[0.2, 0.8],
            ),
            0.2 * weibull_mean(100.0, 4.0) + 0.8 * weibull_mean(1000.0, 3.0),
        ),
    ],
    ids=["lognormal", "gamma", "uniform", "offset", "hazard-ratio", "mixture"],
)
def test_the_lives_the_functions_take_in_both_variants(life, mean, d):
    part, tau = NonRepairable(life), 350.0
    keeps = failure_finding(part, tau, test_duration=d)
    assert keeps.mean_unavailability == pytest.approx(
        kept(life, mean, tau, d)[0], rel=1e-8
    )
    failed = quad(
        lambda t: float(np.ravel(life.ff(t))[0]),
        0.0,
        tau - d,
        points=[50.0, 100.0, 150.0],
        epsabs=1e-12,
        epsrel=1e-12,
        limit=200,
    )[0]
    new = failure_finding(part, tau, test_duration=d, renewed_at_test=True)
    assert new.mean_unavailability == pytest.approx(
        (d + failed) / tau, rel=1e-8, abs=1e-14
    )


def test_a_heavy_tail_and_a_life_with_no_mean():
    # A log-logistic life, R(t) = 1 / (1 + (t / 1000)^b), of mean 1000 (pi
    # / b) / sin(pi / b) for b above 1. With b = 2 the sum of its survival
    # has a closed form: sum_{j>=0} 1 / (1 + (j x)^2) = 1/2 + (pi / 2x)
    # coth(pi / x), x = s / 1000.
    tau, d = 300.0, 6.0
    part = NonRepairable(surv.LogLogistic.from_params([1000.0, 2.0]))
    x = (tau - d) / 1000.0
    total = 0.5 + math.pi / (2 * x) / math.tanh(math.pi / x)
    result = failure_finding(part, tau, test_duration=d)
    assert result.mean_unavailability == pytest.approx(
        1.0 - 1000.0 * math.pi / 2 / (tau * total), rel=1e-9
    )
    # Renewed at each test, F's integral to s is s - 1000 atan(x).
    result = failure_finding(part, tau, test_duration=d, renewed_at_test=True)
    assert result.mean_unavailability == pytest.approx(
        (tau - 1000.0 * math.atan(x)) / tau, rel=1e-10
    )
    # b = 1 has no mean: renewed at each test it needs none, F's integral
    # being s - 1000 log(1 + x).
    part = NonRepairable(surv.LogLogistic.from_params([1000.0, 1.0]))
    result = failure_finding(part, tau, test_duration=d, renewed_at_test=True)
    assert result.mean_unavailability == pytest.approx(
        (tau - 1000.0 * math.log1p(x)) / tau, rel=1e-10
    )
    longest = optimal_failure_finding_interval(
        part, target_unavailability=0.2, test_duration=d, renewed_at_test=True
    )
    x = (longest.interval - d) / 1000.0
    assert 1.0 - 1000.0 * math.log1p(x) / longest.interval == pytest.approx(
        0.2, rel=1e-9
    )


@pytest.mark.parametrize("d", [0.0, 6.0])
@pytest.mark.parametrize(
    "life",
    [
        surv.LogLogistic.from_params([1000.0, 0.8]),
        surv.Weibull.from_params([1000.0, 2.0], lfp_p=0.5),
    ],
    ids=["heavy tail", "half never fail"],
)
def test_a_device_with_no_mean_life_has_no_long_run_to_test_for(life, d):
    # Each failure found puts in a new one, until one that never fails, or
    # not for ages: the share of the time failed goes to 0, whatever the
    # interval. Over a window it is worked out: here by one test, before
    # which it is failed for the integral of F.
    part = NonRepairable(life)
    costs = dict(test_cost=1.0, demand_rate=1e-3, consequence_cost=1e4)
    said = "mean life is infinite .* with failure_finding_window"
    with pytest.raises(NotImplementedError, match=said):
        failure_finding(part, 300.0, test_duration=d)
    with pytest.raises(NotImplementedError, match=said):
        optimal_failure_finding_interval(
            part, target_unavailability=0.05, test_duration=d
        )
    with pytest.raises(NotImplementedError, match=said):
        optimal_failure_finding_interval(part, **costs, test_duration=d)
    window = failure_finding_window(part, [300.0], 300.0)
    failed = quad(lambda t: float(np.ravel(life.ff(t))[0]), 0.0, 300.0)[0]
    assert window.mean_unavailability == pytest.approx(
        failed / 300.0, rel=1e-6
    )


@pytest.mark.parametrize("ask", [{}, {"test_duration": 6.0}])
def test_a_device_that_seldom_ever_fails_needs_no_testing(ask):
    part = NonRepairable(surv.Weibull.from_params([1000.0, 2.0], lfp_p=0.01))
    with pytest.raises(ValueError, match="at most 0.01 .* needs no testing"):
        optimal_failure_finding_interval(
            part, target_unavailability=0.02, **ask
        )


def test_a_tiny_unavailability_keeps_its_digits():
    # As new every hour with a life of 1000 h, shape 4: F is t^4 / 1e12,
    # and U a fifth of 1e-12, far below what 1 - U can say.
    part = NonRepairable(weibull(1000.0, 4.0))
    result = failure_finding(part, 1.0, renewed_at_test=True)
    assert result.mean_unavailability == pytest.approx(
        1e-12 * (1 / 5 - 1e-12 / 18), rel=1e-12, abs=0.0
    )
    assert result.mean_time_to_find == pytest.approx(0.2, rel=1e-11)
    longest = optimal_failure_finding_interval(
        part, target_unavailability=2e-13, renewed_at_test=True
    )
    assert longest.interval == pytest.approx(1.0, rel=1e-9)


@pytest.mark.parametrize("tau, d", [(100.0, 0.0), (100.0, 2.0), (700.0, 50.0)])
@pytest.mark.parametrize(
    "life",
    [
        surv.Exponential.from_params([0.001]),
        weibull(1000.0, 2.5),
        weibull(1000.0, 0.8),
    ],
    ids=["exponential", "wear-out", "early-failures"],
)
def test_the_diagram_of_one_tested_component_agrees(life, tau, d):
    # The same life, repaired at once, with an inspection of the same
    # interval and duration: exact, or numerical to about 1e-8.
    component = {
        "reliability": life,
        "repairability": "instant",
        "inspection": {"interval": tau, "duration": d},
    }
    if d == 0.0:
        del component["inspection"]["duration"]
    diagram = RepairableRBD([("s", "v"), ("v", "t")], {"v": component})
    result = failure_finding(NonRepairable(life), tau, test_duration=d)
    assert result.mean_unavailability == pytest.approx(
        diagram.mean_unavailability(), rel=1e-7
    )


@pytest.mark.parametrize("shape", [0.8, 2.5])
def test_as_new_at_each_test_is_one_interval_of_the_windowed_plan(shape):
    # From new, one interval, its failure found only by the test at the
    # end: worked out on a grid there, by an integral here.
    part = NonRepairable(weibull(1000.0, shape))
    window = failure_finding_window(
        part, [400.0], 400.0, demands_reveal=False, tolerance=1e-8
    )
    result = failure_finding(part, 400.0, renewed_at_test=True)
    assert result.mean_unavailability == pytest.approx(
        window.mean_unavailability, rel=1e-7
    )


def ratio_and_error(numerator, denominator):
    """The ratio of means of paired samples and its standard error."""
    ratio = numerator.mean() / denominator.mean()
    rest = numerator - ratio * denominator
    error = rest.std(ddof=1) / math.sqrt(len(rest)) / denominator.mean()
    return ratio, error


def walked(scale, shape, tau, d, renewed_at_test, dead=0.0):
    """The plan itself, walked test by test for 20,000 devices over 100
    tests, after 40 to settle: ``(value, standard error)`` of the share of
    the time down, the failures found a unit of time and the time each
    lies hidden. ``dead`` is a unit's chance of being dead on arrival."""
    rng, devices = np.random.default_rng(96), 20_000

    def put_in():
        life = scale * rng.weibull(shape, devices)
        return np.where(rng.random(devices) < dead, 0.0, life)

    service = tau - d
    left = put_in()  # what each has left to its failure, in service
    hidden, found = np.zeros(devices), np.zeros(devices)
    for test in range(140):
        failed = left < service
        if test >= 40:
            hidden += np.where(failed, service - left, 0.0)
            found += failed
        left = np.where(failed | renewed_at_test, put_in(), left - service)
    span = np.full(devices, 100 * tau)
    return (
        ratio_and_error(hidden + 100 * d, span),
        ratio_and_error(found, span),
        ratio_and_error(hidden, found),
    )


@pytest.mark.parametrize("dead", [0.0, 0.05])
@pytest.mark.parametrize("renewed_at_test", [False, True])
@pytest.mark.parametrize("shape", [0.8, 2.5])
def test_against_the_plan_walked_test_by_test(shape, renewed_at_test, dead):
    # A unit dead on arrival lies failed until the next test.
    tau, d = 300.0, 20.0
    life = surv.Weibull.from_params([1000.0, shape], f0=dead)
    result = failure_finding(
        NonRepairable(life),
        tau,
        test_duration=d,
        renewed_at_test=renewed_at_test,
    )
    values = (
        result.mean_unavailability,
        result.failures_found_rate,
        result.mean_time_to_find,
    )
    estimates = walked(1000.0, shape, tau, d, renewed_at_test, dead)
    for value, (estimate, error) in zip(values, estimates):
        assert abs(value - estimate) < 4 * error


@pytest.mark.parametrize(
    "life",
    [
        surv.Exponential.from_params([1e-3], f0=0.2),
        surv.Weibull.from_params([1000.0, 2.0], f0=0.2),
        surv.Weibull.from_params([1000.0, 0.8], f0=0.4),
    ],
)
def test_units_dead_on_arrival_lie_failed_until_the_next_test(life):
    """A cycle lasts to the first test, and to one more for each that finds
    the unit up; a test in no time and one in next to none give the same,
    as a diagram's component does."""
    tau, part = 500.0, NonRepairable(life)
    result = failure_finding(part, tau)
    up = np.ravel(life.sf(tau * np.arange(1, 400_000)))
    cycle = tau * (1.0 + up.sum())
    assert result.mean_unavailability == pytest.approx(
        1.0 - life.mean() / cycle, rel=1e-9
    )
    assert result.failures_found_rate == pytest.approx(1.0 / cycle, rel=1e-9)
    brief = failure_finding(part, tau, test_duration=1e-9 * tau)
    assert result.mean_unavailability == pytest.approx(
        brief.mean_unavailability, rel=1e-7
    )
    tested = {
        "reliability": life,
        "repairability": "instant",
        "inspection": {"interval": tau},
    }
    rbd = RepairableRBD([("s", "a"), ("a", "t")], {"a": tested})
    assert result.mean_unavailability == pytest.approx(
        rbd.mean_unavailability(), rel=1e-9
    )


@pytest.mark.parametrize("renewed_at_test", [False, True])
@pytest.mark.parametrize("d", [0.0, 7.0])
@pytest.mark.parametrize("shape", [0.8, 1.0, 3.0])
def test_the_unavailability_is_what_is_found_by_how_long_it_lay(
    shape, d, renewed_at_test
):
    result = failure_finding(
        NonRepairable(weibull(1000.0, shape)),
        250.0,
        test_duration=d,
        renewed_at_test=renewed_at_test,
    )
    assert result.mean_unavailability == pytest.approx(
        result.failures_found_rate * result.mean_time_to_find
        + result.test_unavailability,
        rel=1e-10,
    )


def test_no_duration_is_the_test_in_no_time():
    part, prices = trip(), dict(test_cost=500.0, repair_cost=9000.0)
    plain = failure_finding(part, 4380.0, **prices)
    given = failure_finding(
        part, 4380.0, test_duration=0.0, renewed_at_test=False, **prices
    )
    assert plain == given
    assert (plain.test_duration, plain.renewed_at_test) == (0.0, False)
    assert plain.test_unavailability == 0.0
    # And a test of no length to speak of comes to it, at a given interval,
    # the longest for a target and the cheapest.
    near = failure_finding(part, 4380.0, test_duration=1e-6, **prices)
    assert near.mean_unavailability == pytest.approx(
        plain.mean_unavailability, rel=1e-6
    )
    for ask in (
        dict(target_unavailability=0.01),
        dict(demand_rate=1e-5, consequence_cost=1e6, **prices),
    ):
        plain = optimal_failure_finding_interval(part, **ask)
        near = optimal_failure_finding_interval(
            part, test_duration=1e-6, **ask
        )
        assert near.interval == pytest.approx(plain.interval, rel=1e-6)
        assert near.basis == plain.basis


@pytest.mark.parametrize("renewed_at_test", [False, True])
def test_the_unit_of_time_does_not_matter(renewed_at_test):
    def interval(unit, **ask):
        return optimal_failure_finding_interval(
            NonRepairable(weibull(1000.0 * unit, 2.5)),
            test_duration=2.0 * unit,
            renewed_at_test=renewed_at_test,
            **ask,
        )

    def cheapest(unit):
        return dict(
            test_cost=1.0, demand_rate=1.0 / unit, consequence_cost=0.1
        )

    for unit in (1e-6, 1e6):
        result = failure_finding(
            NonRepairable(weibull(1000.0 * unit, 2.5)),
            300.0 * unit,
            test_duration=2.0 * unit,
            renewed_at_test=renewed_at_test,
        )
        same = failure_finding(
            NonRepairable(weibull(1000.0, 2.5)),
            300.0,
            test_duration=2.0,
            renewed_at_test=renewed_at_test,
        )
        assert result.mean_unavailability == pytest.approx(
            same.mean_unavailability, rel=1e-10
        )
        longest = interval(unit, target_unavailability=0.1)
        assert longest.interval / unit == pytest.approx(
            interval(1.0, target_unavailability=0.1).interval, rel=1e-9
        )
        assert interval(unit, **cheapest(unit)).interval / unit == (
            pytest.approx(interval(1.0, **cheapest(1.0)).interval, rel=1e-6)
        )


# -- the longest interval for a target ---------------------------------------


def scanned(mean, target, d):
    """Every interval that could meet ``target``, 0.05% apart: below ``d /
    target`` the tests alone pass it, and above ``MTTF / (1 - target)`` a
    device that works a mean life to a failure does."""
    low, high = 0.999 * d / target, 1.001 * mean / (1.0 - target)
    return np.exp(np.arange(math.log(low), math.log(high), 5e-4))


@pytest.mark.parametrize(
    "scale, shape, d, target",
    [
        (*TRIP, 8.0, 0.01),
        (1000.0, 0.8, 1.0, 0.1),
        # A life ending in a narrow range of ages: five valleys, their
        # least 0.192 at 1145, 0.180 at 559, 0.165 at 368, 0.150 at 275 and
        # 0.131 at 148, so each target's longest interval is in another.
        (1000.0, 10.0, 10.0, 0.195),
        (1000.0, 10.0, 10.0, 0.185),
        (1000.0, 10.0, 10.0, 0.17),
        (1000.0, 10.0, 10.0, 0.151),
        (1000.0, 10.0, 10.0, 0.135),
        # A test so long that the lowest is the last, 0.226 at 1197.
        (1000.0, 10.0, 60.0, 0.24),
        # A test in no time: the same valleys (it took the interval nearest
        # to twice the target of a mean life: 595 where 1184 is right).
        (1000.0, 10.0, 0.0, 0.2),
        (1000.0, 10.0, 0.0, 0.17),
        (1000.0, 10.0, 0.0, 0.05),
        (1000.0, 60.0, 0.0, 0.02),
        (1000.0, 2.0, 0.0, 0.4),
        (1000.0, 0.8, 0.0, 0.1),
    ],
)
def test_the_longest_interval_for_a_target_against_a_scan(
    scale, shape, d, target
):
    life, mean = weibull(scale, shape), weibull_mean(scale, shape)
    result = optimal_failure_finding_interval(
        NonRepairable(life), target_unavailability=target, test_duration=d
    )
    taus = scanned(mean, target, max(d, 0.1 * mean * target**2))
    within = np.flatnonzero(kept(life, mean, taus, d) <= target)
    assert taus[within[-1]] <= result.interval < taus[within[-1] + 1]
    assert result.basis == "target"
    assert result.mean_unavailability <= target
    assert kept(life, mean, result.interval, d)[0] == pytest.approx(
        target, rel=1e-9
    )


@pytest.mark.parametrize(
    "scale, shape, d, target",
    [
        (*VALVE, 0.0, 0.01),
        (*VALVE, 8.0, 0.01),
        (1000.0, 0.8, 1.0, 0.1),
        (1000.0, 10.0, 10.0, 0.02),
        (1000.0, 10.0, 10.0, 0.5),
    ],
)
def test_the_longest_interval_renewed_at_each_test_against_a_scan(
    scale, shape, d, target
):
    mean = weibull_mean(scale, shape)
    result = optimal_failure_finding_interval(
        NonRepairable(weibull(scale, shape)),
        target_unavailability=target,
        test_duration=d,
        renewed_at_test=True,
    )
    taus = scanned(mean, target, max(d, 1e-3 * mean * target))
    within = np.flatnonzero(renewed(scale, shape, taus, d) <= target)
    assert taus[within[-1]] <= result.interval < taus[within[-1] + 1]
    assert result.basis == "target" and result.renewed_at_test
    assert result.mean_unavailability <= target
    assert renewed(scale, shape, result.interval, d)[0] == pytest.approx(
        target, rel=1e-9
    )


def test_uc96_a_target_met_on_a_middle_stretch_only():
    result = optimal_failure_finding_interval(
        trip(), target_unavailability=0.01, test_duration=8.0
    )
    assert round(result.interval) == 2390
    for tau, met in ((1190.0, False), (1210.0, True), (2400.0, False)):
        there = failure_finding(trip(), tau, test_duration=8.0)
        assert (there.mean_unavailability <= 0.01) is met
    untimed = optimal_failure_finding_interval(
        trip(), target_unavailability=0.01
    )
    assert round(untimed.interval) == 3581
    # The same limit as a rate of multiple failures.
    same = optimal_failure_finding_interval(
        trip(),
        target_multiple_failure_rate=1e-7,
        demand_rate=1e-5,
        test_duration=8.0,
    )
    assert same.interval == pytest.approx(result.interval, rel=1e-9)
    assert same.multiple_failure_rate <= 1e-7 * (1 + 1e-12)
    overhauled = optimal_failure_finding_interval(
        valve(), target_unavailability=0.01, renewed_at_test=True
    )
    assert round(overhauled.interval) == 10_507


LEAST = re.compile(
    r"the least is ([\d.e+-]+), testing it every ([\d.e+-]+)\.$"
)


@pytest.mark.parametrize("renewed_at_test", [False, True])
@pytest.mark.parametrize(
    "scale, shape, d",
    [
        (*TRIP, 8.0),
        (1000.0, 0.8, 5.0),
        (1000.0, 10.0, 10.0),
        (1000.0, 10.0, 60.0),  # the least in the last valley
        (1000.0, 2.0, 5000.0),  # a test far longer than the life
    ],
)
def test_a_target_no_interval_meets_names_the_least_there_is(
    scale, shape, d, renewed_at_test
):
    life, mean = weibull(scale, shape), weibull_mean(scale, shape)

    def down(taus):
        if renewed_at_test:
            return renewed(scale, shape, taus, d)
        return kept(life, mean, taus, d)

    tau, lowest = least(down, d + spread(mean, d))
    ask = dict(test_duration=d, renewed_at_test=renewed_at_test)
    for below in (0.999 * lowest, 0.1 * lowest):
        with pytest.raises(ValueError, match="No test interval") as refused:
            optimal_failure_finding_interval(
                NonRepairable(life), target_unavailability=below, **ask
            )
        assert f"off line for {d:g}" in str(refused.value)
        named, at = map(float, LEAST.search(str(refused.value)).groups())
        assert named == pytest.approx(lowest, rel=1e-5)
        assert at == pytest.approx(tau, rel=1e-4)
    # A hair above the least there is, a narrow stretch meets it.
    target = lowest * (1 + 1e-6)
    result = optimal_failure_finding_interval(
        NonRepairable(life), target_unavailability=target, **ask
    )
    assert result.mean_unavailability <= target
    assert result.interval == pytest.approx(tau, rel=5e-3)


@pytest.mark.parametrize("low, high", [(480.0, 650.0), (1000.0, 1300.0)])
def test_the_longest_interval_in_a_stretch_narrower_than_a_step(low, high):
    # A target a hair above a valley's least is met within 0.5% of it, and
    # again in the lower valleys at shorter intervals: not the longest.
    life, mean, d = weibull(1000.0, 10.0), weibull_mean(1000.0, 10.0), 10.0
    tau, lowest = least(
        lambda taus: kept(life, mean, taus, d), np.arange(low, high)
    )
    result = optimal_failure_finding_interval(
        NonRepairable(life),
        target_unavailability=lowest * (1 + 1e-6),
        test_duration=d,
    )
    assert result.mean_unavailability <= lowest * (1 + 1e-6)
    assert result.interval == pytest.approx(tau, rel=5e-3)


def test_a_target_that_needs_no_test_or_that_none_meets():
    # A tenth of the units ever fail; or are dead on arrival, seen only by
    # the next test.
    some = NonRepairable(surv.Weibull.from_params([1000.0, 2.0], lfp_p=0.1))
    with pytest.raises(ValueError, match="needs no testing"):
        optimal_failure_finding_interval(
            some, target_unavailability=0.1, renewed_at_test=True
        )
    dead = NonRepairable(surv.Weibull.from_params([1000.0, 2.0], f0=0.1))
    with pytest.raises(ValueError, match="dead on arrival with a chance"):
        optimal_failure_finding_interval(
            dead, target_unavailability=0.1, renewed_at_test=True
        )
    for part, target in ((some, 0.09), (dead, 0.11)):
        result = optimal_failure_finding_interval(
            part, target_unavailability=target, renewed_at_test=True
        )
        assert result.mean_unavailability == pytest.approx(target, rel=1e-9)


# -- the cheapest interval ---------------------------------------------------


def test_uc96_the_cheapest_counts_the_demands_during_a_test():
    prices = dict(test_cost=500.0, demand_rate=1e-5, consequence_cost=1e6)
    result = optimal_failure_finding_interval(
        trip(), test_duration=8.0, **prices
    )
    assert result.basis == "cost"
    assert round(result.interval) == 4593
    # 10 an hour down, 8 hours a test: each test is dearer by 80.
    assert result.cost_rate == pytest.approx(
        500.0 / result.interval + 10.0 * result.mean_unavailability, rel=1e-12
    )
    untimed = optimal_failure_finding_interval(trip(), **prices)
    assert round(untimed.interval) == 4261
    free = optimal_failure_finding_interval(
        trip(), test_duration=8.0, demand_rate=1e-5, consequence_cost=1e6
    )
    assert round(free.interval) == 1692  # where it is down the least
    assert round(free.mean_unavailability, 8) == 0.00943379


@pytest.mark.parametrize("renewed_at_test", [False, True])
def test_the_cheapest_interval_of_an_exponential_life(renewed_at_test):
    # A test's price A and the consequence's rate B: the cost B + (A - B (1
    # - e^(-rate s)) / rate) / tau is least where e^(-rate s) (1 + rate
    # tau) = 1 - rate A / B.
    rate, a, b = 1e-4, 300.0, 50.0
    for d in (0.0, 0.5, 4.0, 60.0):
        result = optimal_failure_finding_interval(
            NonRepairable(surv.Exponential.from_params([rate])),
            test_cost=a,
            demand_rate=1e-3,
            consequence_cost=b / 1e-3,
            test_duration=d,
            renewed_at_test=renewed_at_test,
        )
        tau = result.interval
        assert math.exp(-rate * (tau - d)) * (1 + rate * tau) == pytest.approx(
            1.0 - rate * a / b, abs=1e-8
        )


@pytest.mark.parametrize(
    "scale, shape, d, test, repair",
    [
        (*TRIP, 8.0, 50.0, 0.0),
        (*VALVE, 0.0, 200.0, 700.0),
        (*VALVE, 24.0, 200.0, 700.0),
        (1000.0, 0.8, 1.0, 5.0, 40.0),
        (1000.0, 10.0, 1.0, 30.0, 0.0),
        (1000.0, 10.0, 30.0, 0.0, 100.0),
        (1000.0, 40.0, 1.0, 0.0, 0.0),
        (1000.0, 40.0, 1.0, 10.0, 0.0),
        # A test in no time: the best is past the last life's end, at 1065
        # and 1030 (it took a valley at half and a quarter of that, 12% and
        # 10% dearer).
        (1000.0, 25.0, 0.0, 20.0, 0.0),
        (1000.0, 60.0, 0.0, 3.0, 0.0),
        (1000.0, 40.0, 0.0, 0.01, 40.0),
    ],
)
@pytest.mark.parametrize("renewed_at_test", [False, True])
def test_the_cheapest_interval_against_a_scan(
    scale, shape, d, test, repair, renewed_at_test
):
    life, mean = weibull(scale, shape), weibull_mean(scale, shape)
    # Being down costs 1 a unit of time.
    result = optimal_failure_finding_interval(
        NonRepairable(life),
        test_cost=test,
        repair_cost=repair,
        demand_rate=0.01,
        consequence_cost=100.0,
        test_duration=d,
        renewed_at_test=renewed_at_test,
    )

    def cost(taus):
        if renewed_at_test:
            down = renewed(scale, shape, taus, d)
            found = np.asarray(life.ff(taus - d), dtype=float) / taus
        else:
            down = kept(life, mean, taus, d)
            found = (1.0 - down) / mean
        return test / taus + repair * found + down

    tau, lowest = least(cost, d + spread(mean, test + d))
    assert result.cost_rate == pytest.approx(lowest, rel=1e-7)
    assert result.interval == pytest.approx(tau, rel=1e-4)


@pytest.mark.parametrize("renewed_at_test", [False, True])
@pytest.mark.parametrize("d", [0.0, 3.0])
def test_an_interval_of_inf_where_testing_never_pays(d, renewed_at_test):
    # Far apart, a test costs its price and a repair, and gives a mean life
    # of a device that works: with 1 a unit of time for a device down, it
    # pays where those come to less than the mean life.
    part, mean = NonRepairable(weibull(1000.0, 2.0)), weibull_mean(1000.0, 2.0)
    ask = dict(
        repair_cost=100.0,
        demand_rate=0.01,
        consequence_cost=100.0,
        test_duration=d,
        renewed_at_test=renewed_at_test,
    )
    pays = optimal_failure_finding_interval(
        part, test_cost=0.99 * (mean - 100.0), **ask
    )
    assert math.isfinite(pays.interval) and pays.cost_rate < 1.0
    never = optimal_failure_finding_interval(
        part, test_cost=1.01 * (mean - 100.0), **ask
    )
    # Never tested, it fails once and stays failed: every demand meets it.
    assert never == FailureFinding(
        interval=math.inf,
        basis="cost",
        mean_unavailability=1.0,
        mean_time_to_find=math.inf,
        failures_found_rate=0.0,
        tests_rate=0.0,
        multiple_failure_rate=0.01,
        cost_rate=1.0,
        test_duration=d,
        renewed_at_test=renewed_at_test,
        test_unavailability=0.0,
    )
    # It is where testing at any interval costs as much or more.
    for tau in (100.0, 1000.0, 1e4, 1e6):
        tested = failure_finding(
            part, tau, test_cost=1.01 * (mean - 100.0), **ask
        )
        assert tested.cost_rate >= never.cost_rate
    saved = json.loads(json.dumps(never.to_dict()))
    assert saved["interval"] == math.inf == saved["mean_time_to_find"]


def test_never_testing_a_life_some_units_of_which_never_fail():
    # A quarter ever fail, so a device left alone is down a quarter of the
    # time in the long run; a test that takes the device off line for
    # longer than that saves nothing.
    part = NonRepairable(surv.Weibull.from_params([1000.0, 2.0], lfp_p=0.25))
    ask = dict(demand_rate=0.01, consequence_cost=100.0, renewed_at_test=True)
    never = optimal_failure_finding_interval(part, test_cost=1e5, **ask)
    assert never.interval == math.inf
    assert never.mean_unavailability == pytest.approx(0.25, rel=1e-12)
    assert never.multiple_failure_rate == pytest.approx(0.0025, rel=1e-12)
    assert never.cost_rate == pytest.approx(0.25, rel=1e-12)
    tested = optimal_failure_finding_interval(part, test_cost=10.0, **ask)
    assert math.isfinite(tested.interval) and tested.cost_rate < 0.25


# -- what is given and what comes back ---------------------------------------


@pytest.mark.parametrize("d", [-1.0, math.nan, math.inf, "8", None, True])
def test_a_test_duration_that_is_no_time_is_refused(d):
    with pytest.raises(
        ValueError, match="test_duration must be a finite number"
    ):
        failure_finding(trip(), 4380.0, test_duration=d)
    with pytest.raises(
        ValueError, match="test_duration must be a finite number"
    ):
        optimal_failure_finding_interval(
            trip(), target_unavailability=0.01, test_duration=d
        )


@pytest.mark.parametrize("d", [4380.0, 5000.0])
@pytest.mark.parametrize("renewed_at_test", [False, True])
def test_a_test_as_long_as_the_interval_is_refused(d, renewed_at_test):
    with pytest.raises(ValueError, match="less than the test_interval"):
        failure_finding(
            trip(), 4380.0, test_duration=d, renewed_at_test=renewed_at_test
        )


@pytest.mark.parametrize("given", ["yes", 1, 0, None])
def test_renewed_at_test_is_true_or_false(given):
    with pytest.raises(ValueError, match="renewed_at_test must be True or"):
        failure_finding(trip(), 4380.0, renewed_at_test=given)
    with pytest.raises(ValueError, match="renewed_at_test must be True or"):
        optimal_failure_finding_interval(
            trip(), target_unavailability=0.01, renewed_at_test=given
        )


def test_the_cheapest_needs_a_price_on_a_test_or_a_duration():
    prices = dict(demand_rate=1e-5, consequence_cost=1e6)
    for ask in ({}, dict(renewed_at_test=True)):
        with pytest.raises(ValueError, match="or the test_cost"):
            optimal_failure_finding_interval(trip(), **prices, **ask)
    with pytest.raises(ValueError, match="or the test_cost"):
        optimal_failure_finding_interval(
            trip(), test_duration=8.0, demand_rate=1e-5
        )


def test_the_result_says_which_test_it_is_and_goes_through_json():
    result = failure_finding(
        valve(),
        17_520.0,
        test_duration=8,
        renewed_at_test=np.True_,
        demand_rate=1e-5,
        consequence_cost=1e6,
    )
    assert isinstance(result, FailureFinding)
    saved = json.loads(json.dumps(result.to_dict()))
    assert saved["test_duration"] == 8.0
    assert saved["renewed_at_test"] is True
    assert saved["test_unavailability"] == 8.0 / 17_520.0
    assert saved["mean_unavailability"] == result.mean_unavailability
    assert saved["cost_rate"] == result.cost_rate


@pytest.mark.parametrize(
    "dead, never",
    [
        (dead, never)
        for dead in (0.0, 0.3, 0.6, 0.9)
        for never in (0.0, 0.3, 0.6, 0.9)
        if dead + never < 1.0
    ],
)
def test_the_cheapest_interval_with_shares_dead_and_that_never_fail(
    dead, never
):
    # As new after every test, a device of a steady rate once it works: of
    # each unit put in, a share is dead on arrival and another never fails.
    # So a cycle of one interval costs a test, a repair where it has failed,
    # and the demands while it is failed.
    rate, alive = 0.001, 1.0 - dead - never
    prices = {
        "test_cost": 10.0,
        "repair_cost": 100.0,
        "demand_rate": 0.001,
        "consequence_cost": 10_000.0,
    }

    def cost(tau):
        ended = -np.expm1(-rate * tau)
        failed = dead * tau + alive * (tau - ended / rate)
        found = dead + alive * ended
        return (10.0 + 100.0 * found + 10.0 * failed) / tau

    shares = {"f0": dead} if dead else {}
    if never:
        shares["lfp_p"] = 1.0 - never
    device = NonRepairable(surv.Exponential.from_params([rate], **shares))
    found = optimal_failure_finding_interval(
        device, renewed_at_test=True, **prices
    )
    # (Never tested, it is failed for good but where it never fails.)
    least = min(cost(np.geomspace(0.1, 1e6, 200_001)).min(), 10 * (1 - never))
    assert found.cost_rate == pytest.approx(least, rel=1e-6)
    if math.isfinite(found.interval):
        assert cost(found.interval) == pytest.approx(least, rel=1e-6)
    # Keeping its age, a share that never fails leaves nothing to test for
    # in the long run, and it says what to ask instead.
    if never:
        with pytest.raises(NotImplementedError, match="failure_finding_win"):
            optimal_failure_finding_interval(device, **prices)
    else:
        kept = optimal_failure_finding_interval(device, **prices)
        assert kept.cost_rate <= found.cost_rate * (1.0 + 1e-9)
