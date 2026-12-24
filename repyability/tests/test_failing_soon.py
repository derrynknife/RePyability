"""Units that often fail as soon as they are put in, replaced at an age: the
problems of ``accuracy/failing_soon.py`` held to a simulation, and
RePyability to them."""

import warnings

import numpy as np
import pytest
import surpyval as surv

from repyability import RepairableRBD
from repyability.rbd._point_availability import repair_scale, soon_step
from repyability.tests.accuracy.failing_soon import FailingSoon


@pytest.mark.parametrize("dead", [0.0, 0.3])
@pytest.mark.parametrize("repair, replacing", [(0.0, 0.0), (40.0, 15.0)])
def test_the_sums_against_a_simulation(repair, replacing, dead):
    unit = FailingSoon(0.3, 2e-4, 1000.0, repair, replacing, dead)
    rng, n = np.random.default_rng(3), 200_000
    times = np.array([600.0, 1010.0, 1700.0, 2100.0])
    failed, replaced = np.zeros((2, len(times), n))
    since, going = np.zeros(n), np.arange(n)
    while len(going):
        life = rng.gamma(unit.shape, 1.0 / unit.rate, len(going))
        life[rng.random(len(going)) < unit.dead] = 0.0
        fails = life < unit.age
        ends = since[going] + np.minimum(life, unit.age)
        for k, t in enumerate(times):
            failed[k, going] += fails & (ends < t)
            replaced[k, going] += ~fails & (ends < t)
        since[going] = ends + np.where(fails, repair, replacing)
        going = going[since[going] < times[-1]]
    for counts, right in (
        (failed[:3], [unit.failed(t) for t in times[:3]]),
        (replaced, [unit.replaced(t) for t in times]),
    ):
        error = counts.std(axis=1) / np.sqrt(n)
        assert np.all(np.abs(counts.mean(axis=1) - right) <= 4.0 * error)


@pytest.mark.parametrize("shape, rate", [(0.24, 5e-6), (0.5, 2e-5)])
def test_replaced_at_an_age(shape, rate):
    """The replacements just before 2 and 3 ages, which counted some of the
    units that come to their age just after them."""
    unit = FailingSoon(shape, rate, 5936.0)
    times = 5936.0 * np.array([2.0, 3.0]) * (1.0 - 1e-9)
    given = unit.diagram().expected_events(times)
    right = [unit.replaced(t) for t in times]
    np.testing.assert_allclose(given.node_preventive["a"], right, rtol=6e-4)
    given = unit.diagram().expected_events(times[:1]).node_failures["a"]
    np.testing.assert_allclose(given, unit.failed(times[0]), rtol=6e-4)


@pytest.mark.parametrize("shape, rate", [(0.24, 5e-6), (0.5, 2e-5)])
def test_down_after_an_age(shape, rate):
    """A repair of 3 h, shorter than a thousandth of the age: down for those
    that failed in the 3 h before."""
    unit = FailingSoon(shape, rate, 5936.0, repair=3.0)
    times = 5936.0 + np.array([1e-3, 0.1, 1.0, 2.0, 5.0, 7.0, 15.0, 40.0])
    right = [unit.failed(t) - unit.failed(t - 3.0) for t in times]
    given = unit.diagram().point_unavailability(times)
    np.testing.assert_allclose(given, right, rtol=6e-4)


def test_units_dead_on_arrival_need_no_finer_grid():
    """They are followed by themselves, and the grid is as fine as the live
    ones need (it was 256 times as fine, and took a hundred times as long)."""
    repair = surv.Exponential.from_params([0.1])
    lasting = repair_scale(repair.sf, repair.qf(np.arange(0.01, 1.0, 0.01)))
    for dead in (0.0, 0.3):
        life = surv.Weibull.from_params([1000.0, 2.0], f0=dead)
        assert soon_step(life.ff, lasting, 2.0, 1000.0) == 2.0
        often = surv.Weibull.from_params([1000.0, 0.4], f0=dead)
        assert soon_step(often.ff, lasting, 2.0, 1000.0) < 0.1


def replaced(life, repair, age, takes="instant"):
    """A unit replaced at ``age``, in no time."""
    kept = {"interval": age, "duration": takes}
    spec = {"reliability": life, "repairability": repair, "preventive": kept}
    return RepairableRBD([("s", "a"), ("a", "t")], {"a": spec})


@pytest.mark.parametrize(
    "takes",
    ["instant", surv.ExactEventTime.from_params([0.0])],
    ids=["instant", "of a length of 0"],
)
def test_it_says_where_it_is_not_followed_closely(takes):
    """Sharp wear, just after the second age: 2.17e-7 for 1.50e-7, off a grid
    of a 32nd of the step. It warns there once, and nowhere else."""
    fixed = surv.ExactEventTime.from_params([0.5])
    wears = surv.Weibull.from_params([1000.0, 12.0])
    rbd = replaced(wears, fixed, 1000.0, takes)
    with pytest.warns(UserWarning, match="may be off by") as said:
        rbd.point_unavailability([500.0, 2001.0, 2500.0])
    assert len(said) == 1
    assert "at 2001 " in str(said[0].message)
    assert "(1 of the times" in str(said[0].message)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rbd.point_unavailability([500.0, 1001.0, 1999.0, 2010.0, 2500.0])
        rbd.point_availability([2001.0])
        rbd.mission_unavailability(2001.0)
        rbd.expected_events(2001.0)


@pytest.mark.parametrize("shape", [1.0, 1.5, 2.5, 4.0])
def test_it_says_nothing_of_ordinary_lives(shape):
    life = surv.Weibull.from_params([1000.0, shape])
    repair = surv.LogNormal.from_params([2.0, 0.8])
    rbd = replaced(life, repair, 800.0)
    times = np.append(np.linspace(0.0, 4000.0, 401), 1600.0 + np.arange(24.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rbd.point_unavailability(times)


def test_it_says_nothing_of_units_that_are_never_down():
    """Dead on arrival or not, a unit repaired in no time is never down."""
    life = surv.Weibull.from_params([1000.0, 1.2], f0=0.4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        given = replaced(life, "instant", 1000.0).point_unavailability(
            [999.9, 1000.0, 1000.1, 2000.0]
        )
    assert not np.any(given)
