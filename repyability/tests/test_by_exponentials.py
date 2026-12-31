"""Two or three units running with more spares than that, that differ, each
unit's life written as a sum of exponentials (``_by_exponentials``): against
the Markov chain of exponential units and of units that fail in stages, units
that fail independently, the methods that take what it takes too, and the
simulation."""

import math
import warnings

import numpy as np
import pytest
import surpyval as surv
from scipy.linalg import expm

from repyability import NonRepairableRBD, StandbyModel
from repyability.rbd._by_exponentials import (
    ByExponentialsSurvival,
    Life,
    _by,
    _evenly,
    _Fit,
    _rule,
    _solved,
)
from repyability.rbd._dependent_lifetimes import (
    AlikeSparesSurvival,
    KOutOfNSurvival,
)
from repyability.rbd._markov_standby import MarkovStandbySurvival
from repyability.rbd._rounded_ends import RoundedEndsSurvival
from repyability.rbd._unlike_groups import UnlikeSparesSurvival
from repyability.rbd.routes import model_route

E, W = surv.Exponential.from_params, surv.Weibull.from_params
LN, G = surv.LogNormal.from_params, surv.Gamma.from_params
PUMP = W([100.0, 2.0])
#: No answer here may say that it did not settle.
pytestmark = pytest.mark.filterwarnings("error:A life made of several")


def close(found, right, rtol=5e-4):
    np.testing.assert_allclose(found, right, rtol=rtol, atol=1e-15)


# -- against chains ----------------------------------------------------------


@pytest.mark.parametrize("dormancy", [0.0, 0.05, 0.4, 1.0])
@pytest.mark.parametrize("k", [2, 3])
def test_exponential_units_are_the_chain(k, dormancy):
    rates = [0.01, 0.03, 0.02, 0.005, 0.04, 0.015, 0.008]
    rates, sure = rates[: 2 * k + 1], ([0.9, 1, 0.8, 1], [0.7, 1, 1, 0.9])
    sure = [chances[: k + 1] for chances in sure]
    group = ByExponentialsSurvival([E([r]) for r in rates], k, *sure, dormancy)
    chain = MarkovStandbySurvival(rates, k, dormancy, *sure)
    x = np.array([1e-6, 1e-3, 1.0, 20.0, 80.0, 200.0, 600.0])
    close(group.sf(x), chain.sf(x))
    close(group.ff(x), chain.ff(x))
    close(group.df(x), chain.df(x), 1e-3)
    assert group.mean() == pytest.approx(chain.mean(), rel=1e-4)


def in_stages(stages, k, works, starts, x):
    """The chances of having failed, and not, by each time ``x`` of units that
    each go through so many stages at one rate (``(number, rate)`` for each),
    with cold spares: a chain of the stage that each running unit is in."""
    spares = len(stages) - k
    begins = (tuple((unit, 0) for unit in range(k)), 0)
    states, moves = {begins: 0}, []
    todo = [begins]
    while todo:
        running, called = todo.pop()
        here = states[running, called]
        for place, (unit, stage) in enumerate(running):
            others = running[:place] + running[place + 1 :]
            many, rate = stages[unit]
            to = []
            if stage + 1 < many:
                to.append((((unit, stage + 1),), called, 1.0))
            else:
                # The next that switches in and starts takes its place; a
                # switch that fails ends it all.
                chance = 1.0
                for i in range(called, spares):
                    runs = works[i] * starts[i]
                    to.append((((k + i, 0),), i + 1, chance * runs))
                    chance *= works[i] * (1.0 - starts[i])
            for more, after, share in to:
                state = (tuple(sorted(others + more)), after)
                if state not in states:
                    states[state] = len(states)
                    todo.append(state)
                moves.append((here, states[state], rate * share))
            moves.append((here, here, -rate))
    rates = np.zeros((len(states) + 1,) * 2)
    for one, two, rate in moves:
        rates[one, two] += rate
    rates[:-1, -1] = -rates[:-1, :-1].sum(axis=1)
    ends = np.array([expm(rates * t)[0] for t in x])
    return ends[:, -1], ends[:, :-1].sum(axis=1)


@pytest.mark.parametrize("k", [2, 3])
def test_units_that_fail_in_stages(k):
    # Gammas of a whole shape, and cold spares: a chain of 200 to 400 states.
    stages = [(3, 0.05), (2, 0.02), (4, 0.06), (1, 0.01), (3, 0.03), (2, 0.04)]
    stages = [*stages, (2, 0.05)][: 2 * k + 1]
    works, starts = [0.95, 1.0, 0.9, 1.0], [1.0, 0.8, 0.9, 1.0]
    group = ByExponentialsSurvival(
        [G([float(many), rate]) for many, rate in stages], k, works, starts
    )
    x = np.array([0.5, 5.0, 30.0, 100.0, 250.0, 500.0])
    fails, lasts = in_stages(stages, k, works, starts, x)
    close(group.ff(x), fails)
    close(group.sf(x), lasts)


# -- against units that fail independently -----------------------------------

#: Lives of every kind that it takes: some dead on arrival, some that never
#: end, and some that start to end at once.
LIVES = {
    "wearing": [PUMP, LN([4.5, 0.4]), W([80.0, 3.0]), G([5.0, 0.06])]
    + [W([150.0, 1.4]), LN([4.0, 0.7]), W([60.0, 2.5])],
    "dead on arrival": [PUMP, W([90.0, 1.5], f0=0.1), LN([4.0, 0.6], f0=0.3)]
    + [G([2.0, 0.02]), W([200.0, 2.8], f0=0.05), E([0.01]), PUMP],
    "may never fail": [W([90.0, 1.5], lfp_p=0.9), PUMP, LN([4.0, 0.6])]
    + [W([70.0, 2.5], lfp_p=0.6), G([3.0, 0.04], lfp_p=0.95)]
    + [W([120.0, 1.2]), W([50.0, 2.0], lfp_p=0.7)],
    "fail at once": [G([0.5, 0.005]), W([150.0, 0.7]), LN([4.0, 1.5])]
    + [W([90.0, 0.9]), E([0.02]), PUMP, G([0.8, 0.02])],
    "far apart": [W([1.0, 2.0]), LN([3.0, 0.5]), W([400.0, 1.5])]
    + [G([2.0, 0.5]), W([40.0, 3.0]), E([0.001]), W([7.0, 2.0])],
}


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("name", LIVES)
def test_hot_spares_leave_them_independent(name, k):
    units = LIVES[name][: 2 * k + 1]
    spares = [1.0] * (k + 1)
    hot = ByExponentialsSurvival(units, k, spares, spares, 1.0)
    each = KOutOfNSurvival(units, k)
    x = np.geomspace(0.01, 3000.0, 60)
    # Chances of having failed down to 1e-12, and of not down to 1e-9.
    soon, late = each.ff(x) > 1e-12, each.sf(x) > 1e-9
    assert soon.sum() >= 25 and late.sum() >= 25
    close(hot.ff(x[soon]), each.ff(x[soon]))
    close(hot.sf(x[late]), each.sf(x[late]))
    assert hot.never_fails == pytest.approx(float(each.sf(1e15)), abs=1e-5)
    fails = soon & late & (each.df(x) * x > 1e-9)
    close(hot.df(x[fails]), each.df(x[fails]), 1e-3)


def test_the_least_chances_early_on():
    # (Those below 1e-14 were once not told from it.)
    units = [G([2.0, 8.838e-4], lfp_p=0.5), E([5.374e-4])]
    units += [G([2.0, 8.908e-4], lfp_p=0.573), E([5.348e-4])]
    units += [G([2.0, 3.926e-3], lfp_p=0.623)]
    hot = ByExponentialsSurvival(units, 2, [1.0, 1.0, 0.9], [1.0] * 3, 1.0)
    # Where the last switch fails it is over when the third of the others is.
    x = np.geomspace(0.5, 2e4, 30)
    each = 0.9 * KOutOfNSurvival(units, 2).ff(x)
    each += 0.1 * KOutOfNSurvival(units[:4], 2).ff(x)
    assert each[0] < 1e-15 and each[10] < 1e-8
    np.testing.assert_allclose(hot.ff(x), each, rtol=5e-4, atol=1e-17)


def test_a_group_that_all_but_always_fails():
    # Two of the units never fail, once in some hundreds each.
    units = [E([4.0]), E([2e-3], lfp_p=0.998), G([2.0, 1e-3], lfp_p=0.997)]
    units += [G([2.0, 1.1e-3]), W([900.0, 1.3])]
    hot = ByExponentialsSurvival(units, 2, [1.0] * 3, [1.0] * 3, 1.0)
    assert hot.never_fails == pytest.approx(6e-6, rel=5e-4)
    each, x = KOutOfNSurvival(units, 2), np.array([1.0, 1e3, 5e3, 1e4, 5e4])
    np.testing.assert_allclose(hot.sf(x), each.sf(x), rtol=5e-4)
    assert hot.mean() == math.inf
    # The shares of two units that run come to 1e8 in the first stretch. With
    # a step that made thousands of times of their rounding it added up to
    # 1e-4 on one kind of processor and to 1e-2 on another, and never settled
    # there.
    early = [band.whole for band in hot._curve.bands if band.end < 3e3]
    assert len(early) >= 3 and max(early) < 1e-5


@pytest.mark.parametrize("points", [7, 9])
def test_a_step_makes_no_more_of_rounding(points):
    # What comes of large numbers, through the rule's directions and out, is
    # right to a few roundings of them. (Through the matrix's own directions
    # it is to hundreds of 7 points, and thousands of 9.)
    rule = _rule(points)
    rng = np.random.default_rng(1)
    long = rng.lognormal(0.0, 2.0, 400) * np.exp(1j * rng.uniform(-1, 1, 400))
    begun = rng.normal(size=(points, 400)) + 1j * rng.normal(
        size=(points, 400)
    )
    found = _by(rule.out, _solved(rule, long, _by(rule.out.T, begun)))
    left = begun - found - long * _by(rule.whole, found)
    sizes = np.abs(begun) + np.abs(found) + np.abs(long) * np.abs(found)
    assert np.max(np.abs(left) / sizes.max(axis=0)) < 1e-14


def test_what_two_stretches_differ_by_goes_to_the_least_of_them():
    # Each stretch that comes before the first, made a tenth too large at its
    # end, where its chances are its largest: nothing after it moves.
    units = [W([1000.0 + 50 * i, 1.5 + 0.1 * i]) for i in range(5)]
    curve = ByExponentialsSurvival(units, 2, [1.0] * 3, [1.0] * 3, 1.0)._curve
    first = curve._middle()
    j = next(i for i, b in enumerate(curve.bands) if b.end == first.end)
    assert j >= 2
    after = np.geomspace(curve.bands[0].end, curve.high, 50)
    before = curve.chances(after)
    read = curve.bands[0].read
    curve.bands[0].read = read._replace(logs=read.logs + math.log(1.1))
    curve._join(curve.bands[j])
    np.testing.assert_allclose(curve.chances(after), before, rtol=1e-12)
    # And that one comes to what the next has.
    meet = curve.bands[0].end
    ends = curve.chances(np.array([meet * (1.0 - 1e-9), meet * (1 + 1e-9)]))
    np.testing.assert_allclose(ends[1:, 0], ends[1:, 1], rtol=1e-6)


def test_units_of_which_most_never_fail():
    units = [G([2.0, 7.4e-4], lfp_p=0.78), E([6.8e-4]), G([2.0, 2.2e-3])]
    units += [G([2.0, 1e-3], lfp_p=0.29), G([2.0, 4e-3], lfp_p=0.31)]
    hot = ByExponentialsSurvival(units, 2, [1.0] * 3, [1.0] * 3, 1.0)
    each, x = KOutOfNSurvival(units, 2), np.geomspace(1.0, 4e4, 20)
    assert hot.life.settled
    assert hot.never_fails == pytest.approx(each.sf(np.array([1e7]))[0], 5e-4)
    np.testing.assert_allclose(hot.sf(x), each.sf(x), rtol=5e-4)
    np.testing.assert_allclose(hot.df(x), each.df(x), rtol=1e-3, atol=1e-15)


def test_the_least_chances_late_on():
    units = [W([1000.0 + 50 * i, 1.5 + 0.1 * i]) for i in range(4)]
    units += [G([2.0, 2e-3]), E([1e-3])]
    hot = ByExponentialsSurvival(units, 2, [1.0] * 4, [1.0] * 4, 1.0)
    each, x = KOutOfNSurvival(units, 2), np.linspace(3e3, 2e4, 30)
    assert each.sf(x[0]) > 1e-4 and each.sf(x[-1]) < 1e-15
    np.testing.assert_allclose(hot.sf(x), each.sf(x), rtol=5e-4, atol=2e-16)
    lasts = each.sf(x) > 1e-15
    np.testing.assert_allclose(hot.df(x)[lasts], each.df(x)[lasts], rtol=1e-3)


def test_a_group_whose_lives_have_long_tails():
    # Late on, a stretch's start asks more of a unit than its end does.
    lognormal = surv.LogNormal.from_params
    units = [W([1300.0, 2.2]), lognormal([6.53, 0.9], lfp_p=0.57), E([7e-4])]
    units += [E([5e-4]), lognormal([6.6, 1.0]), lognormal([6.2, 1.25])]
    hot = ByExponentialsSurvival(units, 2, [1.0] * 4, [1.0] * 4, 1.0)
    each, x = KOutOfNSurvival(units, 2), np.geomspace(1e4, 3e6, 20)
    np.testing.assert_allclose(hot.sf(x), each.sf(x), rtol=5e-4, atol=2e-16)
    assert hot.life.settled


# -- against the other methods -----------------------------------------------


@pytest.mark.parametrize("dormancy", [0.0, 0.3])
@pytest.mark.parametrize("name", LIVES)
def test_two_running_by_when_each_is_to_fail(name, dormancy):
    units = LIVES[name][:5]
    given = units, 2, [0.9, 1.0, 0.95], [0.8, 0.9, 1.0], dormancy
    here, other = ByExponentialsSurvival(*given), RoundedEndsSurvival(*given)
    x = np.array([0.0, 0.5, 5.0, 30.0, 90.0, 200.0, 400.0])
    x = x[other.sf(x) > 1e-9]
    close(here.sf(x), other.sf(x))
    close(here.ff(x), other.ff(x))
    assert here.never_fails == pytest.approx(other.never_fails, abs=1e-5)


@pytest.mark.parametrize("k", [2, 3])
def test_the_integral_over_when_each_has_failed(k):
    units, sure = LIVES["dead on arrival"][: 2 * k], [0.9, 1.0, 0.95][:k]
    given = units, k, sure, sure[::-1], 0.3
    here, other = ByExponentialsSurvival(*given), UnlikeSparesSurvival(*given)
    x = np.array([0.0, 0.5, 5.0, 30.0, 90.0, 200.0])
    close(here.sf(x), other.sf(x))
    close(here.ff(x), other.ff(x))


@pytest.mark.parametrize("dormancy", [0.0, 0.4])
def test_spares_all_alike_one_place_at_a_time(dormancy):
    units = [PUMP, W([80.0, 1.5])] + [LN([4.0, 0.7])] * 6
    sure = [0.9] * 6, [0.8] * 6
    group = ByExponentialsSurvival(units, 2, *sure, dormancy)
    places = AlikeSparesSurvival(units, 2, *sure, dormancy)
    x = np.array([0.5, 20.0, 60.0, 150.0, 250.0, 500.0])
    close(group.sf(x), places.sf(x))
    close(group.ff(x), places.ff(x))


# -- through the public model ------------------------------------------------


def many(count):
    """Units of four kinds, no two of them the same."""
    return [
        [
            lambda: W([80.0 + 7 * i, 1.5 + i / 8]),
            lambda: LN([4.0 + i / 10, 0.5 + i / 20]),
            lambda: G([1.5 + i / 2, 0.03]),
            lambda: W([120.0 - 5 * i, 1.2], f0=0.05),
        ][i % 4]()
        for i in range(count)
    ]


@pytest.mark.parametrize("k, spares, dormancy", [(3, 6, 0.0), (2, 8, 0.4)])
def test_more_spares_than_could_be_followed(k, spares, dormancy):
    model = StandbyModel(
        many(k + spares),
        k=k,
        dormancy_factor=dormancy,
        switching_probability=0.95,
        start_probability=0.9,
    )
    assert isinstance(model._sf_model, ByExponentialsSurvival)
    assert not model.is_simulated and model_route(model)[0] == "numerical"
    n = 400_000
    drawn = model.random(n, seed=11)
    for t in np.quantile(drawn, [0.001, 0.01, 0.1, 0.5, 0.9, 0.99]):
        chance = float(model.ff(t))
        error = math.sqrt(chance * (1.0 - chance) / n)
        assert abs(np.mean(drawn <= t) - chance) < 4.5 * error
    error = np.std(drawn) / math.sqrt(n)
    assert abs(model.mean() - np.mean(drawn)) < 4.5 * error
    # A diagram with it is worked out too, and given back as it was.
    rbd = NonRepairableRBD(
        [("s", "g"), ("g", "v"), ("v", "t")], {"g": model, "v": E([0.001])}
    )
    x = np.array([20.0, 150.0, 400.0])
    assert rbd.analysis_routes()["mean"].route == "numerical"
    close(rbd.sf(x), model.sf(x) * np.exp(-0.001 * x), 1e-9)
    close(NonRepairableRBD.from_json(rbd.to_json()).sf(x), rbd.sf(x), 1e-9)


@pytest.mark.parametrize("unit", [1e-6, 1e6])
def test_no_answer_depends_on_the_unit_of_time(unit):
    lives = [(100.0, 2.0), (60.0, 0.9), (300.0, 3.0), (90.0, 1.0), (50.0, 1.5)]
    x = np.array([1.0, 10.0, 60.0, 200.0, 500.0])
    sure = [0.9, 1.0, 0.95], [1.0, 0.8, 0.9], 0.4
    group = ByExponentialsSurvival([W(life) for life in lives], 2, *sure)
    other = ByExponentialsSurvival(
        [W([scale * unit, shape]) for scale, shape in lives], 2, *sure
    )
    close(other.sf(x * unit), group.sf(x), 1e-6)
    close(other.ff(x * unit), group.ff(x), 1e-6)
    assert other.mean() == pytest.approx(group.mean() * unit, rel=1e-6)


def test_no_value_depends_on_the_other_times_asked_for():
    group = ByExponentialsSurvival(many(5), 2, [1.0] * 3, [1.0] * 3)
    x = np.array([1e-3, 5.0, 100.0, 900.0])
    np.testing.assert_array_equal(group.sf(x), [group.sf(t) for t in x])
    np.testing.assert_array_equal(group.ff(x), [group.ff(t) for t in x])


# -- what it takes, and how it says that it is not sure ----------------------


def test_what_it_takes():
    takes = ByExponentialsSurvival.takes
    units = many(20)
    assert takes(units[:5], 2) and takes(units[:7], 3)
    assert ByExponentialsSurvival.most(3) == 16
    assert takes(units[:19], 3) and not takes(units, 3)
    # With fewer spares, or more running, there are other ways.
    assert not takes(units[:4], 2) and not takes(units[:9], 4)
    # One life may be all but fixed, but no two.
    steep = W([90.0, 4.5])
    assert takes([*units[:5], steep], 2)
    assert not takes([*units[:5], steep, steep], 2)
    assert not takes([*units[:5], W([90.0, 6.0])], 2)
    # A sum of exponentials goes evenly, for ever.
    for life in (
        W([100.0, 2.0], gamma=5.0),
        surv.Uniform.from_params([0.0, 150.0]),
        surv.Beta.from_params([2.0, 3.0]),
        surv.ExactEventTime.from_params(50.0),
        surv.KaplanMeier.fit([10.0, 20.0, 40.0]),
    ):
        assert not takes([*units[:5], life], 2)


@pytest.mark.parametrize(
    "life, spread",
    [
        (W([100.0, 4.0]), 1 / 4),
        (LN([4.0, 0.35]), 0.35),
        (G([16.0, 0.1]), 1 / 4),
        (surv.LogLogistic.from_params([90.0, 5.0]), math.sqrt(2) / 5),
    ],
)
def test_how_far_apart_the_ages_are_at_which_a_unit_fails(life, spread):
    assert Life(life).spread == pytest.approx(spread, rel=0.01)


def test_that_it_did_not_settle_is_said():
    # Lives that all but end at one age are more than sums of exponentials
    # that a float can add up are good for.
    units = [LN([4.6 + i / 50, 0.03]) for i in range(5)]
    group = ByExponentialsSurvival(units, 2, [1.0] * 3, [1.0] * 3)
    with pytest.warns(RuntimeWarning, match="A life made of several"):
        group.sf(200.0)


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("life", LIVES["may never fail"] + LIVES["wearing"])
def test_a_sum_is_as_close_as_it_says(life, late):
    # Between the ages that it was held to its life at.
    given, end = Life(life), 200.0
    fit = _Fit(given, 80.0, end, 0.4, _evenly, late)
    age = np.random.default_rng(1).uniform(0.0, end, 500)
    for off in (1e-2, 1e-4, 1e-6):
        some = fit.sum(off, 1e5)
        assert some.off <= off
        lasts = np.exp(-age[:, None] * some.rates) @ some.shares
        assert np.abs(lasts.imag).max() < 1e-9
        assert np.abs(lasts.real - given.works(age)).max() <= 2.0 * some.off


def test_that_nothing_is_worked_out_before_it_is_asked_for():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = StandbyModel(many(9), k=3)
    assert "_curve" not in vars(model._sf_model)
    assert RoundedEndsSurvival.takes(2, 8)
