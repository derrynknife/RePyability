"""Units that often fail as soon as they are put in, replaced at an age: the
problems of ``accuracy/failing_soon.py`` held to a simulation, and
RePyability to them."""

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
    """A unit replaced at ``age``."""
    kept = {"interval": age, "duration": takes}
    spec = {"reliability": life, "repairability": repair, "preventive": kept}
    return RepairableRBD([("s", "a"), ("a", "t")], {"a": spec})


@pytest.mark.parametrize("shape", [0.4, 0.7, 0.9])
@pytest.mark.parametrize(
    "repair, replacing, dead",
    [
        (0.0, 0.0, 0.0),
        (0.0, 0.05, 0.0),
        (0.0, 7.3, 0.2),
        (0.7, 1.9, 0.0),
        (3.0, 7.3, 0.0),
    ],
)
def test_soon_after_an_age(shape, repair, replacing, dead):
    """From four seconds to three days after new units are in, on steps of a
    half to three quarters of an hour: those put in together fail together,
    and those that had failed before come to their age just after them."""
    unit = FailingSoon(shape, shape / 1000.0, 1000.0, repair, replacing, dead)
    start = unit.age + unit.replacing
    since = np.array([1e-3, 0.0123, 0.0371, 0.11, 0.263, 0.61, 1.37, 6.13, 77])
    rbd = unit.diagram()
    right = [unit.failing(start + x, x) for x in since]
    given = rbd.failure_frequency(start + since)
    np.testing.assert_allclose(given, right, rtol=5e-4)
    if repair or replacing:
        right = [unit.down(start + x) for x in since]
        given = rbd.point_unavailability(start + since)
        np.testing.assert_allclose(given, right, rtol=2e-4)
    times = np.append(start, start + since)
    failures = rbd.expected_events(times).node_failures["a"]
    right = np.diff([unit.failed(t) for t in times])
    np.testing.assert_allclose(np.diff(failures), right, rtol=5e-4)


@pytest.mark.parametrize(
    "unit",
    [
        FailingSoon(0.2, 3e-5, 8000.0, 21.8, 7.3, 0.5),
        FailingSoon(0.35, 3e-5, 8000.0, 200.8),
        FailingSoon(0.45, 4e-5, 8000.0, 21.8, 7.3, 0.3),
    ],
    ids=["often, half dead", "none dead", "some dead"],
)
def test_back_from_a_fixed_repair(unit):
    """From four seconds to an hour after those that failed as soon as they
    were put in are back, all but at once, and those dead on arrival then
    are, again and again. (On steps of up to 8 h.)"""
    since = np.array([1e-3, 0.0123, 0.11, 1.37])
    times = np.add.outer(unit.repair * np.array([1.0, 2.0, 5.0]), since)
    times, since = times.ravel(), np.tile(since, 3)
    rbd = unit.diagram()
    given = rbd.failure_frequency(times)
    right = [unit.failing(t, x) for t, x in zip(times, since)]
    np.testing.assert_allclose(given, right, rtol=5e-4)
    given = rbd.point_unavailability(times)
    np.testing.assert_allclose(given, [unit.down(t) for t in times], rtol=5e-5)


def test_back_from_a_fixed_repair_after_an_age():
    """And of those put in at the age: some of what is down then waits for a
    live unit after its replacement, some is in a repair."""
    unit = FailingSoon(0.4566, 4.15e-5, 8115.0, 21.8157, 7.0136, 0.3073)
    since = np.array([1e-3, 0.0123, 0.11, 1.37])
    start = unit.age + unit.replacing
    returns = start + unit.repair * np.array([1.0, 2.0, 3.0, 9.0])
    times = np.add.outer(returns, since).ravel()
    rbd = unit.diagram()
    given = rbd.failure_frequency(times)
    right = [unit.failing(t, x) for t, x in zip(times, np.tile(since, 4))]
    np.testing.assert_allclose(given, right, rtol=5e-4)
    given = rbd.point_unavailability(times)
    np.testing.assert_allclose(given, [unit.down(t) for t in times], rtol=5e-5)


def over(density, start, stop, nodes=np.polynomial.legendre.leggauss(200)):
    """The integral of ``density`` from ``start`` to ``stop``."""
    x, weight = nodes
    length = (stop - start) / 2.0
    return np.sum(length * weight * density(start + length * (1.0 + x)))


@pytest.mark.parametrize(
    "takes",
    ["instant", surv.ExactEventTime.from_params([0.0])],
    ids=["instant", "of a length of 0"],
)
def test_sharp_wear_just_after_its_second_age(takes):
    """Down an hour after it, for half an hour: one failure and one age ago
    in either order it was new, or two failures ago. (Hardly any is: a grid
    has nearly as many there that failed as they came to the age.)"""
    life, age, t = surv.Weibull.from_params([1000.0, 12.0]), 1000.0, 2001.0

    def two(x):
        """The density of the time that two lives take, both of which end by
        the age."""
        return over(
            lambda s: life.df(s) * life.df(x - s),
            max(x - age, 0.0),
            min(x, age),
        )

    def three(x):
        return over(
            lambda s: life.df(s) * np.array([two(x - each) for each in s]),
            0.0,
            age,
        )

    def fails(at):
        reaches = float(life.sf(age))
        return np.array(
            [2.0 * reaches * two(x - age - 0.5) + three(x - 1.0) for x in at]
        )

    right = over(fails, t - 0.5, t, np.polynomial.legendre.leggauss(3))
    fixed = surv.ExactEventTime.from_params([0.5])
    given = replaced(life, fixed, age, takes).point_unavailability(t)
    np.testing.assert_allclose(given, right, rtol=5e-4)
