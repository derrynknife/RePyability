"""Two units running with warm or hot spares that differ, worked out by
rounding when each running unit ends (``_rounded_ends``): against the Markov
chain of exponential units, the methods that take what it takes too, the
bounds proven in ``docs/proofs/lean`` (``reliability_between``) and the
simulation."""

import warnings

import numpy as np
import pytest
import surpyval as surv

from repyability import NonRepairableRBD, StandbyModel
from repyability.rbd._dependent_lifetimes import (
    AlikeSparesSurvival,
    KOutOfNSurvival,
)
from repyability.rbd._markov_standby import MarkovStandbySurvival
from repyability.rbd._rounded_ends import RoundedEndsSurvival, _joined
from repyability.rbd._unlike_groups import UnlikeSparesSurvival

E, W = surv.Exponential.from_params, surv.Weibull.from_params
LN, G = surv.LogNormal.from_params, surv.Gamma.from_params
PUMP = W([100.0, 2.0])


def close(found, right, rtol=1e-4):
    np.testing.assert_allclose(found, right, rtol=rtol, atol=1e-15)


@pytest.mark.parametrize("dormancy", [0.0, 0.05, 0.4, 1.0])
@pytest.mark.parametrize("s, p", [(1.0, 1.0), (0.9, 0.7)])
def test_exponential_units_are_the_chain(dormancy, s, p):
    rates, sure = [0.01, 0.03, 0.02, 0.005], ([s, 1.0], [p, 0.95])
    ends = RoundedEndsSurvival([E([r]) for r in rates], 2, *sure, dormancy)
    chain = MarkovStandbySurvival(rates, 2, dormancy, *sure)
    x = np.array([1e-6, 1e-3, 1.0, 20.0, 80.0, 200.0, 600.0, 1500.0])
    close(ends.sf(x), chain.sf(x))
    close(ends.ff(x), chain.ff(x))
    close(ends.df(x), chain.df(x), 1e-3)
    assert ends.mean() == pytest.approx(chain.mean(), rel=1e-5)


def test_it_meets_the_methods_that_take_what_it_takes_too():
    x = np.array([0.5, 20.0, 60.0, 150.0, 300.0])
    # Hot spares that always switch in and start: two of four are to last.
    units = [PUMP, W([80.0, 1.5]), W([90.0, 3.0]), LN([4.5, 0.6])]
    hot = RoundedEndsSurvival(units, 2, [1.0] * 2, [1.0] * 2, 1.0)
    close(hot.sf(x), KOutOfNSurvival(units, 2).sf(x))
    close(hot.ff(x), KOutOfNSurvival(units, 2).ff(x))
    # Spares that do not age.
    sure = [0.9, 0.8], [0.7, 1.0]
    cold = RoundedEndsSurvival(units, 2, *sure)
    by_failures = UnlikeSparesSurvival(units, 2, *sure)
    close(cold.sf(x), by_failures.sf(x), 5e-4)
    close(cold.ff(x), by_failures.ff(x), 5e-4)
    # Spares all alike, one place at a time.
    alike, sure = units[:2] + [PUMP] * 3, ([0.9] * 3, [0.8] * 3)
    warm = RoundedEndsSurvival(alike, 2, *sure, 0.4)
    places = AlikeSparesSurvival(alike, 2, *sure, 0.4)
    close(warm.sf(x), places.sf(x))
    close(warm.ff(x), places.ff(x))


GROUPS = {
    "warm": ([PUMP, W([80.0, 1.5]), LN([4.0, 0.8]), PUMP], 0.4, 1.0),
    "hardly warm": ([PUMP] * 3 + [W([20.0, 3.5])], 0.02, 0.9),
    "hot, may not start": ([G([0.7, 0.01]), PUMP, W([60.0, 4.0]), PUMP], 1, 1),
    "very unlike": ([E([0.08]), W([150.0, 3.5]), E([0.01]), PUMP], 1.0, 0.9),
    "one of four never fails": (
        [PUMP, PUMP, W([80.0, 1.5], lfp_p=0.75), W([90.0, 3.0])],
        0.3,
        0.9,
    ),
}


@pytest.mark.parametrize("name", list(GROUPS))
def test_the_answer_is_between_the_ends_rounded_down_and_up(name):
    # Proven for any lives: docs/proofs/lean, reliability_between.
    units, dormancy, sure = GROUPS[name]
    group = RoundedEndsSurvival(units, 2, [sure] * 2, [0.9, 0.7], dormancy)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lines = group._spaced(0.175)
        works, fails = group.sf(lines[1:]), group.ff(lines[1:])
    bounds = [group._rounded(lines, later) for later in (0.0, 1.0)]
    for found, row in (fails, 0), (works, 1):
        # (What has happened at 0, or never happens, is beside the rest.)
        low, high = np.sort([one[2][row] + one[row] for one in bounds], axis=0)
        assert np.all(found >= low * (1.0 - 5e-4) - 1e-15)
        assert np.all(found <= high * (1.0 + 5e-4) + 1e-15)
        # They say something: they are never far apart.
        assert np.max(high - low) < 0.03


@pytest.mark.parametrize("unit", [1e-6, 1e6])
def test_no_answer_depends_on_the_unit_of_time(unit):
    def group(u):
        lives = [W([100 * u, 2]), W([80 * u, 1.5]), W([90 * u, 3])]
        return RoundedEndsSurvival(
            [*lives, lives[0]], 2, [1.0] * 2, [1.0] * 2, 0.4
        )

    x = np.array([1e-3, 1.0, 20.0, 80.0, 200.0, 400.0])
    close(group(unit).sf(x * unit), group(1.0).sf(x), 1e-6)
    close(group(unit).ff(x * unit), group(1.0).ff(x), 1e-6)
    assert group(unit).mean() == pytest.approx(
        group(1.0).mean() * unit, rel=1e-6
    )


def test_units_dead_on_arrival():
    # Of these normal lives 4 in 10,000 end before 0: those units are dead,
    # running or waiting. A Weibull unit never is, so that it fails at once if
    # the other three are.
    unit, other = surv.Normal.from_params([100.0, 30.0]), W([80.0, 1.5])
    units = [unit, unit, other, unit]
    model = StandbyModel(units, k=2, dormancy_factor=0.5)
    group = RoundedEndsSurvival(
        model.reliabilities, 2, [1.0] * 2, [1.0] * 2, 0.5
    )
    dead = float(unit.ff(0.0))
    assert group.ff(0.0) == pytest.approx(dead**3, rel=1e-9)
    draws = model.random(200_000, seed=5)
    for x in (30.0, 90.0, 200.0):
        q = float(group.ff(x))
        assert abs(np.mean(draws <= x) - q) < 4.5 * np.sqrt(q * (1 - q) / 2e5)


def test_a_diagram_with_such_a_group_is_worked_out():
    units = [PUMP, W([80.0, 1.5]), W([90.0, 3.0]), PUMP]
    group = StandbyModel(units, k=2, dormancy_factor=0.4)
    rbd = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")], {"a": group, "b": E([1e-3])}
    )
    x = np.array([10.0, 80.0, 200.0])
    assert rbd.is_analytically_solvable()
    close(rbd.sf(x), group.sf(x) * np.exp(-1e-3 * x), 1e-12)
    assert rbd.analysis_routes()["sf"].route == "numerical"


@pytest.mark.parametrize("most", [1, 2, 3])
def test_ends_put_in_order_one_at_a_time(most):
    # Against every combination of four ends on five lines.
    chances = np.random.default_rng(0).random((4, 5))
    state = np.ones(())
    for ends in chances:
        state = _joined(state, ends, most)
    right = np.zeros((5,) * most)
    for places in np.ndindex(5, 5, 5, 5):
        right[tuple(sorted(places)[:most])] += np.prod(
            chances[np.arange(4), places]
        )
    np.testing.assert_allclose(state, right, rtol=1e-12)
