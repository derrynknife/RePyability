"""A cold standby pair over time whose lives have a guaranteed time: just
after each multiple of it, where its failures start again from nothing
(``repyability.rbd._standby_cycle.EarlyWaves``). ``accuracy/standby_pairs.py``
has pairs drawn at random; the right answers are ``accuracy/waves.py``'s."""

import warnings

import numpy as np
import pytest
import surpyval as surv
from scipy import integrate, stats

from repyability.rbd import _standby_cycle
from repyability.tests.accuracy import waves
from repyability.tests.accuracy.standby_pairs import the_diagram
from repyability.tests.accuracy.transform import Shape

SINCE = np.array([0.02, 1.0, 12.0])


def models(life, repair, unit=1.0):
    """A Weibull life (scale, shape, guaranteed time, share dead on arrival)
    and a lognormal repair (median, sigma, guaranteed time): their models,
    and their shapes."""
    scale, shape, offset, dead = life
    middle, sigma, wait = repair
    scale, offset, middle, wait = np.multiply(
        [scale, offset, middle, wait], unit
    )
    return (
        surv.Weibull.from_params(
            [scale, shape], gamma=offset, **({"f0": dead} if dead else {})
        ),
        surv.LogNormal.from_params(
            [np.log(middle), sigma], **({"gamma": wait} if wait else {})
        ),
        Shape(stats.weibull_min(shape, scale=scale), offset, dead),
        Shape(stats.lognorm(sigma, scale=middle), wait),
    )


def said(rbd, t):
    events = rbd.expected_events(t)
    return np.array(
        [
            rbd.point_unavailability(t),
            rbd.mission_unavailability(t) * t,
            events.system_failures,
            events.node_corrective["pair"],
        ]
    )


@pytest.mark.parametrize(
    "life, repair, switches",
    [
        ((500, 1.0, 500, 0), (148.4, 0.7, 0), 1.0),
        ((300, 0.6, 500, 0), (54.6, 1.0, 0), 1.0),
        ((300, 1.5, 500, 0), (54.6, 0.6, 0), 0.8),
        ((300, 1.5, 500, 0.3), (20.1, 0.6, 0), 0.8),
        ((60, 2.0, 900, 0), (20.1, 0.5, 100), 0.6),
        ((60, 1.0, 500, 0), (20.1, 0.5, 600), 1.0),
        ((60, 1.0, 500, 0.1), (20.1, 0.5, 600), 0.7),
    ],
)
def test_one_crew_just_after_each_guaranteed_time(life, repair, switches):
    one, other, lives, repairs = models(life, repair)
    rbd = the_diagram(one, other, 1, switching_probability=switches)
    t = np.add.outer(np.arange(1, 4) * lives.offset, SINCE).ravel()
    right = [waves.values(lives, repairs, switches, x) for x in t]
    keep = np.isfinite(right).all(axis=1)
    assert keep.sum() >= 3  # the rest cannot be said there
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = said(rbd, t[keep])
    assert found == pytest.approx(
        np.transpose(right)[:, keep], rel=5e-4, abs=1e-15
    )


@pytest.mark.parametrize("repair", [(20.1, 0.5, 600), (148.4, 0.7, 700)])
@pytest.mark.parametrize("switches", [1.0, 0.7])
def test_repairs_that_outlast_the_guarantee(repair, switches, monkeypatch):
    # What starts after one wait and what starts after another cancel in part
    # (they were each cut off at 0, and the pair down 7% too often): the
    # curve told apart or not is the same where it is smooth.
    one, other, _, _ = models((300, 1.5, 500, 0), repair)
    t, found = np.array([1450.0, 1950.0, 2200.0, 2400.0]), []
    for least in (_standby_cycle.LEAST_STEPS, np.inf):
        monkeypatch.setattr(_standby_cycle, "LEAST_STEPS", least)
        rbd = the_diagram(one, other, 1, switching_probability=switches)
        found.append(said(rbd, t))
    assert found[0] == pytest.approx(found[1], rel=1e-5)


@pytest.mark.parametrize("shape", [0.15, 0.5])
def test_repairs_that_end_at_a_rate_with_no_bound(shape):
    # Many repairs end just after the least that they take, where their density
    # has no bound (the failures were not a number).
    life = surv.Weibull.from_params([1000, 1.5], gamma=800.0, f0=0.2)
    repair = surv.Gamma.from_params([shape, 1 / 100], gamma=1500.0)
    lives = Shape(stats.weibull_min(1.5, scale=1000), 800.0, 0.2)
    repairs = Shape(stats.gamma(shape, scale=100), 1500.0)
    t = np.array([900.0, 1501.0, 1700.0, 2500.0, 3100.0])
    right = np.array([waves.values(lives, repairs, 0.8, x) for x in t])
    keep = np.isfinite(right).all(axis=1)
    assert keep.sum() >= 3
    rbd = the_diagram(life, repair, 1, switching_probability=0.8)
    assert said(rbd, t[keep]) == pytest.approx(right[keep].T, rel=5e-4)


def test_a_crew_each_the_first_time_that_both_are_down():
    for life, repair in (
        ((500, 1.0, 500, 0), (148.4, 0.7, 0)),
        ((300, 0.6, 500, 0), (54.6, 1.0, 0)),
        ((60, 2.0, 500, 0), (20.1, 0.5, 600)),
    ):
        one, other, lives, repairs = models(life, repair)
        t = 2 * lives.offset + SINCE
        assert the_diagram(one, other, 2).point_unavailability(
            t
        ) == pytest.approx(
            [waves.both_down(lives, repairs, x) for x in SINCE], rel=5e-4
        )


def test_a_crew_each_and_units_dead_on_arrival_warns():
    one, other, _, _ = models((300, 1.5, 500, 0.3), (20.1, 0.6, 0))
    rbd = the_diagram(one, other, 2)
    with pytest.warns(UserWarning, match="each multiple of that time .500"):
        rbd.point_unavailability(501.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rbd.point_unavailability(400.0)  # none has lived so long


def test_it_warns_where_the_failures_still_start_sharply(monkeypatch):
    # Told apart for the first guaranteed time alone, the second failure
    # comes as sharply past it as it did before.
    one, other, _, _ = models((500, 1.0, 500, 0), (148.4, 0.7, 0))
    monkeypatch.setattr(_standby_cycle, "MOST_STARTS", 2)
    rbd = the_diagram(one, other, 1)
    with pytest.warns(UserWarning, match="just after each multiple of it"):
        rbd.point_unavailability(1500.0)


@pytest.mark.parametrize("crews", [1, 2])
def test_the_unit_of_time_does_not_matter(crews):
    found = []
    for unit in (1.0, 1e-6, 1e6):
        one, other, _, _ = models(
            (300, 1.5, 500, 0), (54.6, 0.6, 0), unit=unit
        )
        rbd = the_diagram(one, other, crews, switching_probability=0.8)
        found.append(rbd.point_unavailability((1000 + SINCE) * unit))
    assert found[1] == pytest.approx(found[0], rel=1e-6)
    assert found[2] == pytest.approx(found[0], rel=1e-6)


@pytest.mark.parametrize("shape", [0.35, 0.6, 1.0, 2.5])
@pytest.mark.parametrize("switches", [1.0, 0.7])
def test_the_long_run_of_a_density_with_no_bound(shape, switches):
    # With a shape below 1 the life's density has no bound just after the
    # guaranteed time: the chances, over the share failed instead of the time.
    one, other, lives, repairs = models((300, shape, 500, 0), (54.6, 1.0, 0))

    def lasting(t):
        return repairs.law.sf(t)

    fails = integrate.quad(
        lambda u: lasting(500 + lives.law.ppf(u)), 0, 1, limit=500
    )[0]
    down = sum(
        integrate.quad(
            lambda t: lives.law.cdf(t - 500) * lasting(t), *ends, limit=400
        )[0]
        for ends in ((500, 501), (501, 1000), (1000, np.inf))
    )
    # Each failed switch is a life more, and a repair down.
    more = (1 - switches) * (1 - fails) / switches
    life, repair = lives.mean, repairs.mean
    cycle = life + down + more * (life + repair)
    rbd = the_diagram(one, other, 1, switching_probability=switches)
    assert rbd.system_failure_frequency() == pytest.approx(
        (fails + more) / cycle, rel=1e-6
    )
    assert rbd.mean_unavailability() == pytest.approx(
        (down + more * repair) / cycle, rel=1e-6
    )


def test_as_a_long_repair_starts_the_next_failures():
    # Repairs of 600 h at least, and lives of 500: the first to fail, back
    # after 1,100 h, may fail 500 h later with the other in repair until 1,700.
    # By then the pair is down as soon as what its two lives and its repair
    # took over their guarantees, each at a steady rate, is over, if the
    # other failed before that repair ended.
    life = surv.Exponential.from_params([1 / 20], gamma=500.0)
    repair = surv.Exponential.from_params([1 / 5], gamma=600.0)
    since = np.array([0.05, 0.3, 2.0])
    right = [
        integrate.quad(
            lambda x: stats.expon.pdf(x, scale=5)
            * stats.gamma.cdf(y - x, 2, scale=20)
            * stats.expon.cdf(100 + x, scale=20),
            0,
            y,
            epsabs=0,
        )[0]
        # Or it has been down all along: that life and repair are long.
        + 4 / 3 * np.exp(-(500 + y) / 20)
        for y in since
    ]
    found = the_diagram(life, repair, 1).point_unavailability(1600 + since)
    assert found == pytest.approx(right, rel=2e-4)


@pytest.mark.parametrize("switches", [1.0, 0.7])
@pytest.mark.parametrize("crews", [1, 2])
def test_told_apart_or_not_it_is_the_same_later(crews, switches, monkeypatch):
    # Well after each time that failures start again, the curve is smooth.
    one, other, _, _ = models((300, 2.0, 500, 0), (90.0, 1.0, 0))
    t = np.array([700.0, 1350.0, 1900.0, 2400.0, 3700.0])
    found = []
    for least in (_standby_cycle.LEAST_STEPS, np.inf):
        monkeypatch.setattr(_standby_cycle, "LEAST_STEPS", least)
        rbd = the_diagram(one, other, crews, switching_probability=switches)
        found.append(said(rbd, t))
    assert found[0] == pytest.approx(found[1], rel=1e-5)


@pytest.mark.parametrize(
    "model, wait",
    [
        (surv.Weibull.from_params([300.0, 0.6], gamma=500.0), 500.0),
        (surv.Weibull.from_params([300.0, 3.0], gamma=5.0, f0=0.3), 5.0),
        (surv.Gamma.from_params([60.0, 0.05], f0=0.3), 0.0),
        (surv.LogNormal.from_params([6.0, 0.1], f0=0.3), 0.0),
        (surv.Weibull.from_params([300.0, 0.6]), 0.0),
    ],
)
def test_a_life_that_starts_to_fail_gently_has_no_guaranteed_time(model, wait):
    # Rounding hides its first failures beside those dead on arrival.
    assert _standby_cycle._told_apart(model, 0.1) == pytest.approx(wait)
