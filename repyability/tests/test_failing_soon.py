"""Units that often fail as soon as they are put in, replaced at an age: the
problems of ``accuracy/failing_soon.py`` held to a simulation, and
RePyability to them."""

import numpy as np
import pytest
import surpyval as surv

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
