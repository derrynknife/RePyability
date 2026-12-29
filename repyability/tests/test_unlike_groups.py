"""Groups of units that differ, worked out by when each of them has failed
(``_unlike_groups``): units that share a load, and several running with spares
that differ. Against the Markov chain of exponential units, units that the
load does nothing to, the methods of alike units, integrals written out and
the simulation."""

import itertools
import math
import warnings

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad
from scipy.linalg import expm

from repyability import (
    LoadSharingModel,
    NonRepairableRBD,
    PerfectReliability,
    StandbyModel,
)
from repyability.rbd._by_exponentials import ByExponentialsSurvival
from repyability.rbd._dependent_lifetimes import (
    AlikeSparesSurvival,
    InTurnSurvival,
    KOutOfNSurvival,
)
from repyability.rbd._markov_standby import (
    MarkovLoadSurvival,
    MarkovStandbySurvival,
)
from repyability.rbd._rounded_ends import RoundedEndsSurvival
from repyability.rbd._two_way_tables import LoadSharingSurvival
from repyability.rbd._unlike_groups import (
    UnlikeLoadSurvival,
    UnlikeSparesSurvival,
    ends_evenly,
    unlike_spares,
)
from repyability.rbd.routes import model_route

E, W = surv.Exponential.from_params, surv.Weibull.from_params
LN, G = surv.LogNormal.from_params, surv.Gamma.from_params
PUMP = W([100.0, 2.0])
#: No answer here may say that it did not settle.
pytestmark = pytest.mark.filterwarnings("error:A life made of several")


def close(found, right, rtol=1e-4):
    np.testing.assert_allclose(found, right, rtol=rtol, atol=1e-15)


def agrees_with_draws(model, n=400_000, seed=7, sigmas=4.5):
    """The model's chances are those of ``n`` lives of its own sampler."""
    drawn = model.random(n, seed=seed)
    ends = drawn[np.isfinite(drawn)]
    for t in [0.0, *np.quantile(ends, [0.01, 0.1, 0.5, 0.9, 0.99]), np.inf]:
        chance = float(model.ff(t))
        found = np.mean(drawn <= t) if t < np.inf else len(ends) / n
        error = math.sqrt(chance * (1.0 - chance) / n)
        assert abs(found - chance) < sigmas * error + 1e-4


# -- units that share a load -------------------------------------------------


def paces(n, *powers):
    """How fast each of ``n`` units ages while 1, 2, ... run, as a power of
    its share of the load."""
    return [[(n / s) ** p for s in range(1, n + 1)] for p in powers]


@pytest.mark.parametrize("k", [1, 2, 3])
def test_exponential_units_that_share_a_load_are_a_chain(k):
    rates = np.array([0.01, 0.03, 0.002, 0.05])
    pace = np.array(paces(4, 1.0, 0.0, 3.0, 0.5))
    states = [
        running
        for left in range(4, k - 1, -1)
        for running in itertools.combinations(range(4), left)
    ]
    moves = np.zeros((len(states) + 1,) * 2)
    for i, running in enumerate(states):
        for unit in running:
            after = tuple(u for u in running if u != unit)
            to = states.index(after) if after in states else -1
            rate = rates[unit] * pace[unit, len(running) - 1]
            moves[i, to] += rate
            moves[i, i] -= rate
    x = np.array([1e-4, 0.1, 5.0, 20.0, 60.0, 200.0])
    fails = np.array([expm(moves * t)[0, -1] for t in x])
    lasts = np.array([expm(moves * t)[0, :-1].sum() for t in x])
    # (As the time goes to 0, by the ways that just enough fail.)
    lost = 5 - k
    ways = sum(
        np.prod([rates[u] * pace[u, 3 - i] for i, u in enumerate(order)])
        for order in itertools.permutations(range(4), lost)
    )
    soon = ways * 1e-7**lost / math.factorial(lost)
    inside = moves[:-1, :-1]
    mean = np.linalg.solve(-inside, np.ones(len(inside)))[0]
    group = UnlikeLoadSurvival([E([r]) for r in rates], pace, k)
    chain = MarkovLoadSurvival(rates[:, None] * pace, k)
    for found, rtol in (group, 1e-4), (chain, 1e-11):
        close(found.sf(x), lasts, rtol)
        close(found.ff(x)[2:], fails[2:], rtol)
        if soon > 1e-14:
            close(found.ff(1e-7), soon, 1e-3)
        assert found.mean() == pytest.approx(mean, rel=max(rtol, 1e-9))
    close(group.df(x), chain.df(x), 1e-3)


#: Units of every kind: one that wears, one that starts to end late, one that
#: ends steeply at first, some dead on arrival and some that never end.
UNITS = [
    PUMP,
    LN([4.0, 0.7], gamma=20.0),
    G([0.8, 0.01]),
    W([300.0, 5.0], f0=0.1),
    W([80.0, 1.5], lfp_p=0.8),
]


@pytest.mark.parametrize("n, k", [(2, 1), (3, 1), (4, 1), (4, 2), (5, 3)])
def test_a_load_that_does_nothing_leaves_them_independent(n, k):
    units = UNITS[:n]
    x = np.array([0.01, 1.0, 20.0, 70.0, 200.0, 500.0])
    group = UnlikeLoadSurvival(units, np.ones((n, n)), k)
    each = KOutOfNSurvival(units, k)
    close(group.sf(x), each.sf(x), 3e-4)
    close(group.ff(x), each.ff(x), 3e-4)
    close(group.df(x), each.df(x), 1e-3)
    never = float(each.sf(1e9))
    assert group.never_fails == pytest.approx(never, abs=1e-6)


@pytest.mark.parametrize("n, k", [(2, 1), (3, 1), (4, 1), (5, 3)])
def test_alike_units_fail_in_the_order_of_their_lives(n, k):
    unit, x = W([100.0, 2.5]), np.array([0.5, 5.0, 20.0, 50.0, 90.0])
    pace = paces(n, *[1.5] * n)
    group = UnlikeLoadSurvival([unit] * n, pace, k)
    alike = LoadSharingSurvival(unit, pace[0][::-1], n, k)
    close(group.sf(x), alike.sf(x), 3e-4)
    close(group.ff(x), alike.ff(x), 5e-4)


def test_lives_that_end_all_but_together_at_very_unlike_paces():
    # Of the one that wears, nearly all end within a tenth of their length,
    # which it comes to a hundred times as fast alone.
    first, second = E([0.002]), W([1000.0, 12.0])
    pace = [[1.0, 1.0], [100.0, 1.0]]
    group = UnlikeLoadSurvival([first, second], pace, 1)
    for t in (3.0, 9.0, 300.0, 960.0):

        def lasts(u, t=t):
            """The one fails at ``u``, and the other not by ``t``."""
            age = u + 100.0 * (t - u)
            return float(first.df(u) * second.sf(age))

        # The other lasts to about 1,000 of its hours.
        near = np.clip(t - np.array([15.0, 10.0, 7.0, 5.0]), 0.0, t)
        alone = quad(lasts, 0, t, points=near, limit=500)[0]
        # The one that wears fails first, and the other goes on.
        alone += float(first.sf(t) * second.ff(t))
        both = float(first.sf(t) * second.sf(t))
        close(group.sf(t), alone + both)


def test_units_dead_on_arrival_that_share_a_load():
    # Of a pair, one in four of the first are, and the other then has all
    # the load from the start.
    x = np.array([0.0, 1.0, 30.0, 100.0])
    pace = paces(2, 1.0, 1.0)
    pair = UnlikeLoadSurvival([E([0.01], f0=0.25), E([0.01])], pace, 1)
    close(pair.sf(x), np.exp(-0.02 * x) * (1 + 0.75 * 0.02 * x))


def under_load(kind, *params):
    """A unit whose life goes by a load, given its numbers."""
    lives = np.array([50.0, 100.0, 150.0, 12.5, 25.0, 37.5])
    loads = np.repeat([[1.0], [2.0]], 3, axis=0)
    return kind.fit(lives, Z=loads).with_params(list(params))


PUMPS = [
    under_load(surv.WeibullAFT, 100.0, 2.0, 0.5),
    under_load(surv.ExponentialAFT, 0.01, 0.3),
    under_load(surv.WeibullAFT, 150.0, 1.4, 0.8),
    under_load(surv.WeibullAFT, 80.0, 3.0, 0.4),
]


@pytest.mark.parametrize("n", [3, 4])
def test_a_group_of_different_units_is_worked_out(n):
    group = LoadSharingModel(PUMPS[:n], load=3.0)
    assert not group.is_simulated
    routes = group.analysis_routes()
    assert routes["sf"].route == routes["mean"].route == "numerical"
    agrees_with_draws(group)
    draws = group.random(100_000, seed=3)
    error = np.std(draws) / len(draws) ** 0.5
    assert abs(group.mean() - np.mean(draws)) < 5 * error
    # A diagram with it is worked out too, and given back as it was.
    rbd = NonRepairableRBD(
        [("s", "g"), ("g", "v"), ("v", "t")], {"g": group, "v": E([0.001])}
    )
    x = np.array([20.0, 50.0, 90.0])
    assert rbd.is_analytically_solvable()
    assert rbd.analysis_routes()["mean"].route == "numerical"
    close(rbd.sf(x), group.sf(x) * np.exp(-0.001 * x), 1e-9)
    close(NonRepairableRBD.from_json(rbd.to_json()).sf(x), rbd.sf(x), 1e-9)


def test_exponential_units_however_different_and_many():
    # A chain of which are left: closed to the last digit.
    units = [
        under_load(surv.ExponentialAFT, rate, power)
        for rate, power in zip(np.geomspace(0.002, 0.1, 7), np.arange(7) / 5)
    ]
    group = LoadSharingModel(units, load=2.0)
    assert isinstance(group._sf_model, MarkovLoadSurvival)
    assert model_route(group)[0] == "exact"
    agrees_with_draws(group)


def test_which_loads_it_takes():
    units, pace = [PUMP] * 7, np.ones((7, 7))
    assert UnlikeLoadSurvival.takes(units, pace, 2)
    assert not UnlikeLoadSurvival.takes(units, pace, 1)
    # Only the paces that it may come to matter.
    pace[0, 0] = np.inf
    assert UnlikeLoadSurvival.takes(units, pace, 2)
    pace[0, 2] = 0.0
    assert not UnlikeLoadSurvival.takes(units, pace, 2)


# -- several running, with spares that differ --------------------------------


@pytest.mark.parametrize("dormancy", [0.0, 0.05, 0.4, 1.0])
@pytest.mark.parametrize("k", [2, 3, 4])
def test_exponential_units_are_the_chain(k, dormancy):
    rates, sure = [0.01, 0.03, 0.02, 0.005, 0.04, 0.015], [[0.9, 1], [0.7, 1]]
    rates = rates[: k + 2]
    group = UnlikeSparesSurvival([E([r]) for r in rates], k, *sure, dormancy)
    chain = MarkovStandbySurvival(rates, k, dormancy, *sure)
    x = np.array([1e-6, 1e-3, 1.0, 20.0, 80.0, 200.0, 600.0])
    close(group.sf(x), chain.sf(x), 5e-4)
    close(group.ff(x), chain.ff(x))
    close(group.df(x), chain.df(x), 1e-3)
    assert group.mean() == pytest.approx(chain.mean(), rel=1e-5)


def test_hot_spares_leave_them_independent():
    x = np.array([0.5, 20.0, 60.0, 150.0, 300.0])
    hot = UnlikeSparesSurvival(UNITS, 3, [1.0] * 2, [1.0] * 2, 1.0)
    each = KOutOfNSurvival(UNITS, 3)
    close(hot.sf(x), each.sf(x), 3e-4)
    close(hot.ff(x), each.ff(x), 3e-4)
    close(hot.df(x), each.df(x), 1e-3)


def test_the_least_chances_of_units_whose_lives_go_on_long():
    # Hot spares again, of which one or two are left: chances of 1e-6 to 1e-14
    # (what a unit's own table told of its last ones was once cut off at
    # 1e-9, and the group's was wrong from there on).
    units = [
        W([1700.0, 4.0]),
        LN([7.2, 0.9], gamma=660.0),
        LN([7.3, 0.12]),
        G([1.5, 0.0015], gamma=700.0),
    ]
    hot = UnlikeSparesSurvival(units, 2, [1.0] * 2, [1.0] * 2, 1.0)
    each = KOutOfNSurvival(units, 2)
    x = np.array([5e3, 1e4, 13e3, 15e3, 17e3, 19e3])
    assert float(each.sf(x[-1])) < 1e-13
    close(hot.sf(x), each.sf(x), 5e-5)
    close(hot.df(x), each.df(x), 5e-5)


def test_the_dead_on_arrival_of_units_that_all_start_to_fail_late():
    # Until 20 only what is dead at 0 has failed: a group with too many such
    # was once given as working, for certain, until the first of the others
    # could fail, and as having no density.
    units = [
        W([110.0, 2.7], gamma=84.0, f0=0.04),
        W([280.0, 4.7], gamma=270.0, f0=0.25),
        G([4.4, 0.09], gamma=20.0),
    ]
    each, one = KOutOfNSurvival(units, 2), [1.0]
    x = np.array([0.0, 1e-3, 1.0, 19.9, 21.0, 40.0, 80.0, 100.0, 300.0])
    assert float(each.ff(0.0)) == pytest.approx(0.01, rel=1e-9)
    for group in (
        UnlikeSparesSurvival(units, 2, one, one, 1.0),
        UnlikeLoadSurvival(units, np.ones((3, 3)), 2),
    ):
        close(group.sf(x), each.sf(x), 1e-5)
        close(group.ff(x), each.ff(x), 1e-5)
        close(group.df(x[1:]), each.df(x[1:]), 1e-5)
        assert group.mean() == pytest.approx(each.mean(), rel=1e-5)


def test_the_dead_on_arrival_where_next_to_none_fails_for_long():
    # From 0 on one may fail, but next to none does before 5, when another
    # may first: the dead on arrival were once put there, not at 0.
    units = [
        LN([5.0, 0.3], f0=0.18),
        W([270.0, 2.9], gamma=259.0, f0=0.05),
        LN([4.8, 0.45], gamma=5.0),
    ]
    group = UnlikeSparesSurvival(units, 1, [0.99, 0.71], [0.79, 0.98])
    turns = InTurnSurvival(units, [0.99, 0.71], [0.79, 0.98])
    x = np.array([0.0, 1.0, 4.9, 6.0, 100.0, 300.0])
    assert group.ff(0.0) > 0.01
    close(group.ff(x), turns.ff(x), 1e-4)
    close(group.df(x[4:]), turns.df(x[4:]), 1e-4)


def test_spares_lost_as_they_wait_from_some_time_on():
    # The last spare but one may fail as it waits, but not before 39: whether
    # it has when it is called on has a corner then, at which the points once
    # did not close in (the chance of failing was 1.5% off, with no warning).
    units = [
        G([5.4, 0.044], gamma=105.0),
        E([0.0072], f0=0.25),
        E([0.0063]),
        W([89.0, 0.76], gamma=39.0),
        W([132.0, 3.4]),
    ]
    each = KOutOfNSurvival(units, 2)
    hot = UnlikeSparesSurvival(units, 2, [1.0] * 3, [1.0] * 3, 1.0)
    x = np.array([39.01, 39.5, 42.0, 50.0, 60.0, 90.0, 110.0, 200.0, 400.0])
    close(hot.sf(x), each.sf(x), 1e-4)
    close(hot.ff(x), each.ff(x), 1e-4)
    close(hot.df(x), each.df(x), 1e-4)


@pytest.mark.parametrize("sure", [False, True])
@pytest.mark.parametrize("dormancy", [0.0, 0.45, 1.0])
def test_spares_with_guaranteed_periods_one_running(dormancy, sure):
    # What each may do is told apart: answer a call and fail later, or be
    # found then to have been lost as it waited, which it is not where a
    # switch before it fails. With one running there is another way to work it
    # out, a spare at a time.
    units = [
        W([100.0, 2.0]),
        W([134.0, 2.0], gamma=88.0),
        LN([3.6, 1.2], gamma=19.0, f0=0.13),
        LN([3.9, 0.45], gamma=8.0, f0=0.24),
    ]
    given = [1.0] * 3 if sure else [0.82, 0.87, 0.94], [0.9, 1.0, 0.8]
    group = UnlikeSparesSurvival(units, 1, *given, dormancy)
    turns = InTurnSurvival(units, *given, dormancy)
    x = np.array([0.5, 5.0, 18.0, 45.0, 89.0, 150.0, 280.0, 500.0, 5000.0])
    close(group.sf(x), turns.sf(x), 1e-4)
    close(group.ff(x), turns.ff(x), 1e-4)
    close(group.df(x), turns.df(x), 5e-4)


def test_never_failing_with_switches_that_may_fail_and_guaranteed_periods():
    # When the last failure of all is has corners of its own, where a spare
    # may first have been lost as it waited: the chance that there is one was
    # once added up across them, and 3e-4 off.
    units = [
        W([133.0, 0.975]),
        G([3.0, 0.05], gamma=37.0, lfp_p=0.7),
        W([230.0, 2.9], gamma=8.0),
        G([1.1, 0.02], gamma=3.5, f0=0.23, lfp_p=0.96),
    ]
    given = [0.79, 0.96, 0.77], [0.99, 0.94, 0.72], 0.1
    group = UnlikeSparesSurvival(units, 1, *given)
    turns = InTurnSurvival(units, *given)
    assert group.never_fails == pytest.approx(turns.never_fails, abs=1e-6)
    x = np.array([8.6, 100.0, 1e3, 1e4])
    close(group.sf(x), turns.sf(x), 1e-5)


def test_a_group_that_may_never_fail_is_followed_to_the_last():
    # Beside a chance of never failing, what is still to fail is soon little:
    # how fast it does was once given as 0 from about 1e-5 of that chance on.
    units = [W([60.0 + 10.0 * i, 0.9 + i / 5], lfp_p=0.8) for i in range(5)]
    each = KOutOfNSurvival(units, 3)
    hot = UnlikeSparesSurvival(units, 3, [1.0] * 2, [1.0] * 2, 1.0)
    x = np.array([200.0, 500.0, 900.0, 1500.0])
    assert each.df(x)[-1] * x[-1] < 1e-6 * hot.never_fails
    close(hot.df(x), each.df(x), 1e-3)
    close(hot.life.later(x), each.sf(x) - hot.never_fails, 1e-3)


def test_every_stretch_between_guaranteed_periods_is_followed():
    # Until 27 only the unit of 20 can fail, so that with two dead on arrival
    # the group can. With so many times from which something may happen, that
    # first stretch was once left out (and a warning said that the chances did
    # not add up). How fast the spares age as they wait is nothing to it.
    units = [
        W([116.0, 2.7], gamma=48.0, f0=0.09),
        W([80.0, 1.5], gamma=20.0, f0=0.05),
        W([89.0, 1.8], gamma=27.0, f0=0.06),
        W([98.0, 2.1], gamma=34.0, f0=0.07),
        W([107.0, 2.4], gamma=41.0, f0=0.08),
    ]
    each = KOutOfNSurvival(units, 3)
    warm = UnlikeSparesSurvival(units, 3, [1.0] * 2, [1.0] * 2, 0.4)
    x = np.array([20.5, 23.0, 26.9])
    close(warm.ff(x), each.ff(x), 1e-5)
    close(warm.df(x), each.df(x), 1e-5)
    assert warm.life.settled


@pytest.mark.parametrize("dormancy", [0.0, 0.4])
def test_spares_all_alike_one_place_at_a_time(dormancy):
    units = [PUMP, W([80.0, 1.5]), LN([4.0, 0.7])] + [PUMP] * 3
    sure, x = ([0.9] * 3, [0.8] * 3), np.array([0.5, 20.0, 60.0, 150.0, 250.0])
    group = UnlikeSparesSurvival(units, 3, *sure, dormancy)
    places = AlikeSparesSurvival(units, 3, *sure, dormancy)
    close(group.sf(x), places.sf(x), 3e-4)
    close(group.ff(x), places.ff(x), 3e-4)


def test_two_running_by_when_each_is_to_fail():
    # The other method that takes these, of any lives.
    units = [PUMP, LN([4.0, 0.7]), W([80.0, 1.5]), W([90.0, 3.0], f0=0.1)]
    given = units, 2, [0.9, 1.0], [0.8, 0.9], 0.3
    by_failures, by_ends = (
        kind(*given) for kind in (UnlikeSparesSurvival, RoundedEndsSurvival)
    )
    x = np.array([0.0, 0.5, 20.0, 60.0, 150.0, 300.0])
    close(by_failures.sf(x), by_ends.sf(x), 3e-4)
    close(by_failures.ff(x), by_ends.ff(x), 3e-4)


@pytest.mark.parametrize("s", [1.0, 0.9])
def test_cold_units_that_start_to_fail_late(s):
    # Two running and a cold spare that is there with a chance `s`, against
    # the integral over which of the first fails, and when. The one of them
    # may fail from 30 hours on, the other from 50: what it was worked out by
    # before was up to 4,000 times out just after.
    a, b, spare = W([100.0, 2.0], gamma=30.0), W([90.0, 1.2], gamma=50.0), PUMP
    group = UnlikeSparesSurvival([a, b, spare], 2, [s], [1.0])
    x = np.array([30.001, 30.5, 40.0, 49.0, 50.01, 51.0, 60.0, 100.0, 250.0])

    def ends(t, last, other, first):
        """The density of ``first`` ending before the ``other`` or the spare
        in its place ends last."""

        def at(u):
            both = other.df(t) * spare.sf(t - u) + other.sf(t) * spare.df(
                t - u
            )
            return float(first.df(u) * both)

        return quad(at, first.gamma, t, epsabs=0, epsrel=1e-10, limit=200)[0]

    right = [
        (1.0 - s) * float(a.df(t) * b.sf(t) + b.df(t) * a.sf(t))
        + s * ends(t, None, b, a)
        + (s * ends(t, None, a, b) if t > 50.0 else 0.0)
        for t in x
    ]
    close(group.df(x), right, 1e-3)


LIVES = {
    "wearing": ([PUMP, *UNITS[2:3], W([60, 4]), W([80, 1.5]), W([90, 3])], 3),
    "of every kind": (UNITS, 3),
    "four running": ([*UNITS[:3], PUMP, W([60, 4]), LN([4, 0.3])], 4),
    "three spares": ([PUMP] * 3 + [W([80, 1.5]), W([90, 3]), E([0.02])], 3),
    "spares that start to fail late": (
        [PUMP, W([80.0, 1.5]), LN([4.0, 0.7])]
        + [W([50, 1.2], gamma=30), E([0.02], gamma=40, f0=0.14)],
        3,
    ),
}


@pytest.mark.parametrize("dormancy", [0.0, 0.3, 1.0])
@pytest.mark.parametrize("name", LIVES)
def test_they_fail_as_they_are_drawn(name, dormancy):
    units, k = LIVES[name]
    sure = [0.9, 0.95, 0.8][: len(units) - k]
    model = StandbyModel(
        units,
        k=k,
        dormancy_factor=dormancy,
        switching_probability=sure,
        start_probability=sure[::-1],
    )
    assert isinstance(model._sf_model, UnlikeSparesSurvival)
    assert model_route(model)[0] == "numerical"
    agrees_with_draws(model)


def test_lives_that_start_to_end_at_once():
    # Their first deaths come sooner after 0 than a float can say.
    units = [
        *(G([36.03, 0.0539]), W([0.164, 0.556]), LN([5.05, 1.446])),
        *(G([0.3916, 3.205e-4]), G([0.1368, 8.663e-5])),
    ]
    switching = [0.796, 0.7036]
    group = StandbyModel(units, 3, switching_probability=switching)
    x = np.array([0.001, 0.1, 1.0, 30.0, 300.0])
    drawn = group.random(200_000, seed=2)
    share = (drawn[:, None] <= x).mean(axis=0)
    ff = group.ff(x)
    off = np.sqrt(ff * (1.0 - ff) / len(drawn))
    assert np.all(np.abs(share - ff) <= 4.0 * off)
    close(ff + group.sf(x), 1.0, 1e-9)


def test_units_that_never_fail():
    # The first is perfect: the others serve in two places.
    units = [W([80.0, 1.5]), W([90.0, 3.0]), PUMP, LN([4.0, 0.7])]
    three = StandbyModel(
        [PerfectReliability, *units], k=3, dormancy_factor=0.3
    )
    two = StandbyModel(units, k=2, dormancy_factor=0.3)
    x = np.array([5.0, 40.0, 100.0, 200.0])
    close(three.sf(x), two.sf(x), 3e-4)
    close(three.ff(x), two.ff(x), 3e-4)
    # With as many of them as must run, it may never fail.
    some = [W([80.0, 1.5], lfp_p=0.6)] * 2 + [PerfectReliability, PUMP]
    never = StandbyModel([*some, W([90.0, 3.0])], k=3, dormancy_factor=0.3)
    assert float(never.sf(np.inf)) == pytest.approx(0.4**2, rel=1e-12)
    assert never.mean() == np.inf


@pytest.mark.parametrize("dormancy", [0.0, 0.4])
def test_that_it_never_fails_adds_up_with_when_it_does(dormancy):
    # Whichever are left when the last that can fail has: the spares' chances
    # of ever failing, one after the other. How likely it is to fail, added up
    # over when it does, is what is left, and so it is where a switch that
    # may fail makes it matter when each spare is lost.
    units = [
        W([100.0, 2.0], lfp_p=0.7),
        W([80.0, 1.5], lfp_p=0.5, f0=0.1),
        W([60.0, 1.0]),
        W([90.0, 3.0], lfp_p=0.8, gamma=5.0),
        W([70.0, 1.5], lfp_p=0.4),
    ]
    sure = UnlikeSparesSurvival(units, 3, [1.0] * 2, [0.9] * 2, dormancy)
    # (Of the first three two may last, and the third not: one of the spares.)
    lasting = 0.3 * 0.5 * (0.9 * 0.2 + (1.0 - 0.9 * 0.2) * 0.9 * 0.6)
    one = 0.3 * 0.5 + 0.7 * 0.5
    lasting += one * 0.9 * 0.2 * 0.9 * 0.6
    assert sure.never_fails == pytest.approx(lasting, rel=1e-12)
    all_but = UnlikeSparesSurvival(
        units, 3, [1.0 - 1e-9] * 2, [0.9] * 2, dormancy
    )
    assert all_but.never_fails == pytest.approx(lasting, rel=2e-5)
    unsure = UnlikeSparesSurvival(units, 3, [0.8] * 2, [0.9] * 2, dormancy)
    for group in (sure, unsure):
        curve = group._curve
        fails = np.diff(curve._by).sum()
        assert fails + curve.now + curve.never == pytest.approx(1.0, abs=2e-5)


@pytest.mark.parametrize("unit", [1e-6, 1e6])
def test_no_answer_depends_on_the_unit_of_time(unit):
    x, pace = np.array([1.0, 10.0, 30.0, 80.0]), paces(4, 1.5, 0.5, 2.0, 1.0)
    lives = [(100.0, 2.0), (60.0, 0.6), (300.0, 5.0), (90.0, 1.0)]
    for build in (
        lambda units: UnlikeLoadSurvival(units, pace, 2),
        lambda units: UnlikeSparesSurvival(units, 3, [0.9], [0.8], 0.4),
    ):
        group = build([W(life) for life in lives])
        other = build([W([scale * unit, shape]) for scale, shape in lives])
        close(other.sf(x * unit), group.sf(x), 1e-8)
        close(other.ff(x * unit), group.ff(x), 1e-8)
        assert other.mean() == pytest.approx(group.mean() * unit, rel=1e-8)


# -- what is left to simulate ------------------------------------------------


def test_lives_that_do_not_end_evenly():
    late = W([100.0, 2.0], gamma=30.0, f0=0.1)
    for life in (PUMP, LN([4.0, 0.7]), E([0.01], gamma=20.0, f0=0.2), late):
        assert ends_evenly(life)
    for life in (
        surv.Uniform.from_params([20.0, 90.0]),
        surv.ExactEventTime.from_params(50.0),
        surv.KaplanMeier.fit([10.0, 20.0, 40.0]),
    ):
        assert not ends_evenly(life)
        # With two running they are worked out all the same.
        units = [PUMP, life, PUMP, W([80.0, 1.5])]
        found = unlike_spares(units, 2, [1.0] * 2, [1.0] * 2, 0.5)
        assert isinstance(found, RoundedEndsSurvival)
        more = units + [PUMP]
        assert unlike_spares(more, 3, [1.0] * 2, [1.0] * 2, 0.5) is None


def test_guaranteed_periods_too_many_to_tell_apart_in_minutes():
    def spares(units, k):
        lost = len(units) - k
        return unlike_spares(units, k, [1] * lost, [1] * lost, 0.0)

    late = [W([80.0 + i, 1.5], gamma=20.0 + i) for i in range(8)]
    soon = [W([90.0 + i, 1.5]) for i in range(8)]
    # Three spares with every unit such, four with three, five with one.
    for units in (late[:6], late[:3] + soon[:4], late[:1] + soon[:7]):
        assert type(spares(units, 3)) is UnlikeSparesSurvival
    for units in (late[:7], late[:3] + soon[:5]):
        assert spares(units, 3) is None
    # With two running they are followed by when each is to fail.
    assert type(spares(late[:7], 2)) is RoundedEndsSurvival
    group = StandbyModel(late[:7], k=3)
    assert group.is_simulated
    with pytest.raises(NotImplementedError, match="guaranteed period.*hours"):
        group.sf(10.0)


def test_which_way_spares_that_differ_go():
    def way(units, k):
        spares = len(units) - k
        return type(unlike_spares(units, k, [1] * spares, [1] * spares, 0.5))

    many = [W([80.0 + i, 1.5]) for i in range(12)]
    # Two or three running, with more spares than that, by exponentials.
    for units, k in (many[:5], 2), (many, 2), (many[:7], 3), (many, 3):
        assert way(units, k) is ByExponentialsSurvival
    # With fewer, or more running, by when each has failed: up to five spares.
    for units, k in (many[:4], 2), (many[:6], 3), (many[:9], 4):
        assert way(units, k) is UnlikeSparesSurvival
    assert way(many[:10], 4) is type(None)
    # And where lives all but end at an age: with two running, those with more
    # than three spares are sooner worked out by when each is to fail, but
    # where some start to fail late.
    steep = [W([80.0 + i, 6.0]) for i in range(9)]
    assert way(steep[:5], 2) is way(steep[:8], 3) is UnlikeSparesSurvival
    assert way(steep[:6], 2) is way(steep, 2) is RoundedEndsSurvival
    late = W([100.0, 2.0], gamma=30.0)
    assert way([*many[:5], late], 2) is UnlikeSparesSurvival
    assert way(steep, 3) is way([*many[:8], late], 3) is type(None)


@pytest.mark.parametrize(
    "build, what, why",
    [
        (
            lambda: StandbyModel(
                [W([80.0 + i, 1.5]) for i in range(10)],
                k=4,
                dormancy_factor=0.5,
            ),
            "warm standby with 4 units operating and different spares",
            "up to 5",
        ),
        (
            lambda: LoadSharingModel(
                [
                    under_load(surv.WeibullAFT, 100.0 + i, 2.0, 0.5)
                    for i in range(7)
                ],
                load=3.0,
            ),
            "of which it can lose 6",
            "up to 5",
        ),
    ],
)
def test_what_is_only_simulated_says_why(build, what, why):
    group = build()
    assert group.is_simulated
    with pytest.raises(NotImplementedError) as refused:
        group.sf(10.0)
    assert what in str(refused.value) and why in str(refused.value)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        drawn = group.random(1000, seed=4)
    np.testing.assert_array_equal(drawn, group.random(1000, seed=4))
