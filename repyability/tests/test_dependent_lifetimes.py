"""Standby and load-sharing arrangements without simulation (#135, #138,
#139): hot standby exactly as k-out-of-n, warm standby with one unit
operating by integrals over when each unit is called on, standby with
several operating a place at a time where the spares are alike (cold or
warm, with imperfect switching) and two lives at a time where they differ
(two operating, cold), and load
sharing of identical units by integrals over the ages at their failures.

Each is checked against a closed form where there is one (parallel and
k-out-of-n units, Erlang and hypoexponential lives, a two-unit integral,
the expected order statistics) and against a million simulated lifetimes
from the model's own sampler.
"""

import itertools
import math
import pickle
import warnings

import numpy as np
import pytest
import scipy.integrate as si
import surpyval as surv
from scipy import special, stats

from repyability import (
    DegradingNode,
    LoadSharingModel,
    NonRepairableRBD,
    RepairableRBD,
    RepeatedStandbyNode,
    StandbyModel,
)
from repyability.rbd import routes
from repyability.rbd._dependent_lifetimes import (
    AlikeSparesSurvival,
    InTurnSurvival,
    KOutOfNSurvival,
)
from repyability.rbd._markov_standby import MarkovStandbySurvival
from repyability.rbd._two_times import two_times
from repyability.rbd._two_way_tables import LoadSharingSurvival
from repyability.rbd._unlike_groups import UnlikeSparesSurvival
from repyability.rbd.serialisation import rbd_from_dict, rbd_to_dict

W, E = surv.Weibull.from_params, surv.Exponential.from_params
LN = surv.LogNormal.from_params
PUMP = W([100.0, 2.0])
MILLION = 1_000_000
#: No table may say that it did not settle, but where a test expects it.
pytestmark = pytest.mark.filterwarnings("error:A life made of several")


def agrees_with_simulation(model, n=MILLION, seed=7, sigmas=4.5):
    """The model's sf at its lifetimes' percentiles, and its mean, agree
    with ``n`` lifetimes from its own sampler."""
    lives = model.random(n, seed=seed)
    t = np.quantile(lives, [0.01, 0.1, 0.5, 0.9, 0.99])
    found = (lives[:, None] > t).mean(axis=0)
    z = (np.asarray(model.sf(t), float) - found) / np.sqrt(
        found * (1 - found) / n
    )
    assert np.all(np.abs(z) < sigmas), z
    error = lives.std() / math.sqrt(n)
    assert abs(model.mean() - lives.mean()) < sigmas * error


def aft(baseline, seed=0):
    rng = np.random.default_rng(seed)
    load = rng.uniform(0.5, 3.0, size=2000)
    if baseline == "exponential":
        x = rng.exponential(100.0, size=2000) / load**1.2
        return surv.ExponentialAFT.fit(x, Z=load.reshape(-1, 1))
    x = rng.weibull(2.0, size=2000) * 200.0 / load**1.5
    return surv.WeibullAFT.fit(x, Z=load.reshape(-1, 1))


# -- hot standby: k-out-of-n, exactly --------------------------------------


def test_hot_standby_is_k_out_of_n_of_any_units():
    a, b, c = PUMP, W([80.0, 1.5]), E([0.01])
    t = np.array([0.0, 20.0, 50.0, 150.0, 300.0])
    parallel = StandbyModel([a, b], dormancy_factor=1.0)
    np.testing.assert_allclose(
        parallel.sf(t), 1 - a.ff(t) * b.ff(t), rtol=1e-12, atol=1e-300
    )
    p, q, r = a.sf(t), b.sf(t), c.sf(t)
    two = StandbyModel([a, b, c], k=2, dormancy_factor=1.0)
    np.testing.assert_allclose(
        two.sf(t),
        p * q * r + p * q * (1 - r) + p * (1 - q) * r + (1 - p) * q * r,
        rtol=1e-13,
    )
    assert not two.is_simulated
    assert routes.model_route(two)[0] == routes.EXACT
    # A small probability of failing keeps its precision.
    assert parallel.ff(1e-3) == pytest.approx(a.ff(1e-3) * b.ff(1e-3), 1e-12)
    # The mean is the area under the exact reliability.
    area = si.quad(lambda x: float(two.sf(x)), 0, np.inf, limit=200)[0]
    assert two.mean() == pytest.approx(area, rel=1e-8)
    assert routes.mean_route(two)[0] == routes.NUMERICAL
    agrees_with_simulation(two)


# -- warm standby, one unit operating ----------------------------------------


def two_unit_warm(first, second, kappa, x):
    """R(x) = S1(x) + integral of f1(u) S2(x - (1 - kappa) u) from 0 to x."""
    return (
        first.sf(x)
        + si.quad(
            lambda u: first.df(u) * second.sf(kappa * u + x - u),
            0,
            x,
            epsabs=1e-14,
            epsrel=1e-12,
            limit=500,
        )[0]
    )


@pytest.mark.parametrize(
    "first, second",
    [(PUMP, PUMP), (E([0.01]), E([0.01])), (PUMP, LN([4.0, 0.8]))],
    ids=["weibull", "exponential", "weibull then lognormal"],
)
def test_a_warm_pair_is_its_integral(first, second):
    x = np.array([5.0, 20.0, 50.0, 150.0, 300.0, 600.0])
    warm = InTurnSurvival([first, second], dormancy=0.3)
    expected = [two_unit_warm(first, second, 0.3, v) for v in x]
    np.testing.assert_allclose(warm.sf(x), expected, rtol=1e-5)
    np.testing.assert_allclose(warm.sf(x) + warm.ff(x), 1.0, atol=1e-12)


def test_the_issues_numbers():
    # #135's example: the guide's warm.sf(150) was 0.4735, the exact 0.4815.
    t = np.array([50.0, 150.0, 300.0])
    warm = StandbyModel([PUMP, PUMP], dormancy_factor=0.3)
    np.testing.assert_allclose(warm.sf(t), [0.9830, 0.4815, 0.0098], atol=1e-4)
    assert not warm.is_simulated
    assert routes.model_route(warm)[0] == routes.NUMERICAL


def test_warm_standby_tends_to_cold_and_matches_exponential_stages():
    x = np.array([1.0, 20.0, 80.0, 200.0, 800.0])
    units = [PUMP, W([80.0, 1.5])]
    nearly_cold = InTurnSurvival(units, dormancy=1e-12)
    cold = InTurnSurvival(units)
    np.testing.assert_allclose(nearly_cold.sf(x), cold.sf(x), rtol=1e-5)
    np.testing.assert_allclose(nearly_cold.ff(x), cold.ff(x), rtol=1e-5)
    # Three identical exponential units: hypoexponential stages.
    three = InTurnSurvival([E([0.01])] * 3, dormancy=0.4)
    stages = surv.Hypoexponential.from_params(
        [0.01 * (1 + 2 * 0.4), 0.01 * (1 + 0.4), 0.01]
    )
    np.testing.assert_allclose(three.sf(x), stages.sf(x), rtol=1e-5)
    assert three.mean() == pytest.approx(stages.mean(), rel=1e-6)


def test_warm_standby_of_different_units_agrees_with_simulation():
    model = StandbyModel(
        [PUMP, LN([4.2, 0.6]), E([0.012])], dormancy_factor=0.4
    )
    assert not model.is_simulated
    agrees_with_simulation(model)


def test_a_warm_spare_that_never_fails_keeps_the_arrangement_going():
    lasting = surv.Weibull.from_params([100.0, 2.0], lfp_p=0.8)
    model = StandbyModel([PUMP, lasting], dormancy_factor=0.5)
    # The spare is a never-failing unit with probability 0.2.
    assert model.sf(1e6) == pytest.approx(0.2, rel=1e-6)
    assert model.mean() == np.inf


# -- cold standby, several operating -----------------------------------------


def test_cold_units_operating_together_with_spares_all_alike():
    x = np.array([0.1, 20.0, 80.0, 200.0, 400.0])
    # Exponential: two at a time, two spares, is Erlang(3, 2 * rate). The
    # closed form is used for those, so ask for the places' own directly.
    places = AlikeSparesSurvival([E([0.01])] * 4, 2, [1.0] * 2, [1.0] * 2)
    erlang = stats.gamma(a=3, scale=50.0)
    np.testing.assert_allclose(places.sf(x), erlang.sf(x), rtol=1e-5)
    np.testing.assert_allclose(places.ff(x), erlang.cdf(x), rtol=1e-5)
    assert places.mean() == pytest.approx(150.0, rel=1e-6)
    # As many operating as units: a series of them, exactly.
    series = StandbyModel([PUMP, PUMP], k=2)
    np.testing.assert_allclose(series.sf(x), PUMP.sf(x) ** 2, rtol=1e-12)
    model = StandbyModel([PUMP] * 4, k=2)
    assert not model.is_simulated
    assert routes.model_route(model)[0] == routes.NUMERICAL
    agrees_with_simulation(model)


def test_one_spare_for_two_places_is_its_integral():
    # Two operating and one spare: both first units run to t, or one fails
    # at u and the spare runs on from there beside the other. The spare is
    # of its own kind, and so are the first two.
    a, b, spare = PUMP, LN([4.2, 0.6]), W([80.0, 0.7])
    model = StandbyModel([a, b, spare], k=2)

    def one(first, other, t):
        # u back from t in v ** 4 there, where the spare's life starts.
        def inner(v):
            left = t * v**4
            return first.df(t - left) * spare.sf(left) * 4 * t * v**3

        return other.sf(t) * si.quad(inner, 0, 1, epsrel=1e-11, limit=500)[0]

    t = np.array([5.0, 40.0, 90.0, 200.0])
    right = [a.sf(v) * b.sf(v) + one(a, b, v) + one(b, a, v) for v in t]
    np.testing.assert_allclose(model.sf(t), right, rtol=1e-5)


def test_places_with_first_units_of_other_kinds_are_the_chains():
    # Three operating, all different, and three spares alike.
    rates, s, p = [0.01, 0.03, 0.005] + [0.02] * 3, [0.9, 1.0, 0.8], [0.7] * 3
    places = AlikeSparesSurvival([E([r]) for r in rates], 3, s, p)
    chain = MarkovStandbySurvival(rates, 3, 0.0, s, p)
    x = np.array([1e-3, 1.0, 20.0, 80.0, 200.0, 600.0])
    np.testing.assert_allclose(places.sf(x), chain.sf(x), rtol=1e-5)
    np.testing.assert_allclose(places.ff(x), chain.ff(x), rtol=1e-5)
    assert places.mean() == pytest.approx(chain.mean(), rel=1e-6)


# -- warm standby, several operating, the spares all alike -------------------


@pytest.mark.parametrize("dormancy", [0.05, 0.4, 1.0])
@pytest.mark.parametrize("s, p", [(1.0, 1.0), (0.9, 0.7), (0.8, 1.0)])
def test_warm_places_are_the_chains(dormancy, s, p):
    # Three operating, all different, and three spares alike: of
    # exponential units the chain is exact, so ask for the places' own.
    rates = [0.01, 0.03, 0.005] + [0.02] * 3
    places = AlikeSparesSurvival(
        [E([r]) for r in rates], 3, [s] * 3, [p] * 3, dormancy
    )
    chain = MarkovStandbySurvival(rates, 3, dormancy, [s] * 3, [p] * 3)
    x = np.array([1e-3, 1.0, 20.0, 80.0, 200.0, 600.0])
    np.testing.assert_allclose(places.sf(x), chain.sf(x), rtol=1e-5)
    np.testing.assert_allclose(places.ff(x), chain.ff(x), rtol=1e-5)
    assert places.mean() == pytest.approx(chain.mean(), rel=1e-6)


def test_warm_places_meet_hot_and_cold_standby():
    x = np.array([0.5, 20.0, 60.0, 150.0, 300.0])
    # As hot spares age as those running, k of the n are to last.
    hot = AlikeSparesSurvival([PUMP] * 5, 2, [1.0] * 3, [1.0] * 3, 1.0)
    each = KOutOfNSurvival([PUMP] * 5, 2)
    np.testing.assert_allclose(hot.sf(x), each.sf(x), rtol=1e-5)
    np.testing.assert_allclose(hot.ff(x), each.ff(x), rtol=1e-5)
    # Spares that hardly age are as good as cold.
    cold = StandbyModel([PUMP] * 5, k=2)
    nearly = StandbyModel([PUMP] * 5, k=2, dormancy_factor=1e-9)
    np.testing.assert_allclose(nearly.sf(x), cold.sf(x), rtol=1e-6)
    np.testing.assert_allclose(nearly.ff(x), cold.ff(x), rtol=1e-6)


def test_one_warm_spare_for_two_places_is_its_integral():
    # Called on at u, the spare has aged by d u: it is dead by then, or runs
    # to t if its life is longer than d u + (t - u).
    a, b, spare, d = PUMP, LN([4.2, 0.6]), W([80.0, 0.7]), 0.35
    model = StandbyModel([a, b, spare], k=2, dormancy_factor=d)

    def one(first, other, t):
        def at(u):
            return first.df(u) * spare.sf(t - (1.0 - d) * u)

        return other.sf(t) * si.quad(at, 0, t, epsrel=1e-11, limit=500)[0]

    t = np.array([5.0, 40.0, 90.0, 200.0])
    right = [a.sf(v) * b.sf(v) + one(a, b, v) + one(b, a, v) for v in t]
    np.testing.assert_allclose(model.sf(t), right, rtol=1e-5)


def in_powers(shape, dormancy, spares, x, terms=60):
    """The chance that one place, of units of the Weibull life ``1 -
    exp(-t ** shape)``, has ended by the times ``x`` with 0, 1, ...
    ``spares`` warm spares: a power series in ``t ** shape``, term by term.

    ``1 - exp(-t ** b)`` is the sum of ``f_i t ** (b i)``. Where the place
    ends by ``u`` with chance ``u ** (b j)``, one spare more ends by ``t``
    with the integral of ``f_i (t - r u) ** (b i)`` over that chance, ``r``
    one less the dormancy: ``f_i 2F1(-b i, b j; b j + 1; r)`` times
    ``t ** (b (i + j))``."""
    n = np.arange(terms)
    first = -((-1.0) ** n) / special.factorial(n)
    first[0] = 0.0
    i, j = np.meshgrid(n, n[1:], indexing="ij")
    each = first[:, None] * special.hyp2f1(
        -shape * i, shape * j, shape * j + 1.0, 1.0 - dormancy
    )
    series, powers = [first], np.asarray(x)[:, None] ** (shape * n)
    for _ in range(spares):
        after = np.zeros(terms)
        for a, b in zip(i.ravel(), j.ravel()):
            if a + b < terms:
                after[a + b] += each[a, b - 1] * series[-1][b]
        series.append(after)
    return [powers @ s for s in series]


@pytest.mark.parametrize("shape, dormancy", [(2.0, 0.5), (0.8, 0.2), (3, 0.9)])
@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
def test_warm_weibull_spares_are_their_power_series(shape, dormancy, unit):
    # No integral is added up in it: each term has its closed form. And two
    # places alive with two spares or fewer taken between them.
    x = np.array([0.02, 0.2, 0.6, 1.0, 1.5])
    by = np.array(in_powers(shape, dormancy, 2, x))
    taken = np.diff(1.0 - by, axis=0, prepend=0.0)
    right = sum(
        taken[a] * taken[b] for a in range(3) for b in range(3) if a + b <= 2
    )
    model = StandbyModel(
        [W([100.0 * unit, shape])] * 4, k=2, dormancy_factor=dormancy
    )
    np.testing.assert_allclose(model.sf(100.0 * unit * x), right, rtol=1e-5)
    place = StandbyModel(
        [W([100.0 * unit, shape])] * 3, dormancy_factor=dormancy
    )
    np.testing.assert_allclose(place.ff(100.0 * unit * x), by[2], rtol=1e-5)


@pytest.mark.parametrize(
    "units, k, given",
    [
        ([PUMP] * 6, 3, {"dormancy_factor": 0.2}),
        (
            [W([50.0, 1.5]), W([200.0, 3.0])] + [LN([4.0, 0.6])] * 2,
            2,
            {"dormancy_factor": 0.7, "start_probability": 0.8},
        ),
        # Some dead on arrival, and some that never fail.
        (
            [W([100.0, 2.0], f0=0.05, lfp_p=0.9)] * 5,
            2,
            {"dormancy_factor": 0.5, "switching_probability": 0.9},
        ),
    ],
    ids=["three of six", "of different kinds", "dead or never to fail"],
)
def test_warm_places_agree_with_simulation(units, k, given):
    model = StandbyModel(units, k=k, **given)
    assert routes.model_route(model)[0] == routes.NUMERICAL
    if math.isfinite(model.mean()):
        return agrees_with_simulation(model)
    lives = model.random(MILLION, seed=7)
    for t in (0.0, 20.0, 80.0, 300.0, 1e4):
        q = float(model.ff(t))
        error = math.sqrt(q * (1.0 - q) / MILLION)
        assert abs(np.mean(lives <= t) - q) < 4.5 * error


@pytest.mark.parametrize(
    "units, k, switching",
    [([PUMP] * 4, 2, 0.9), ([LN([4.2, 0.6])] * 5, 3, [0.9, 0.8])],
    ids=["two of four", "three of five, one per spare"],
)
def test_cold_standby_with_imperfect_switching(units, k, switching):
    model = StandbyModel(units, k=k, switching_probability=switching)
    assert not model.is_simulated
    agrees_with_simulation(model)
    perfect = StandbyModel(units, k=k)
    t = np.array([50.0, 100.0])
    assert np.all(model.sf(t) < perfect.sf(t))


def test_the_switching_probabilities_are_one_per_spare():
    with pytest.raises(ValueError, match="length 2"):
        StandbyModel([PUMP] * 4, k=2, switching_probability=[0.9, 0.9, 0.9])
    with pytest.raises(ValueError, match="length 2"):
        StandbyModel([PUMP] * 4, k=2, start_probability=[0.9])
    with pytest.raises(ValueError, match=r"start_probability values"):
        StandbyModel([PUMP] * 2, dormancy_factor=0.5, start_probability=1.5)


def test_the_two_samplers_draw_alike_under_imperfect_switching(monkeypatch):
    model = StandbyModel([PUMP] * 4, k=2, switching_probability=0.8)
    batched = model.random(500, seed=3)
    monkeypatch.setattr(StandbyModel, "_row_sampler", lambda self: None)
    one_at_a_time = model.random(500, seed=3)
    np.testing.assert_array_equal(batched, one_at_a_time)


@pytest.mark.parametrize(
    "units, switching",
    [
        ([PUMP, LN([4.2, 0.6]), E([0.012]), PUMP], 1.0),
        ([PUMP, LN([4.2, 0.6]), E([0.012]), PUMP], [0.9, 0.7]),
        ([LN([4.2, 0.6]), PUMP, E([0.012])], 1.0),
    ],
    ids=["four", "four, switching", "three"],
)
def test_two_different_cold_units_operating(units, switching):
    model = StandbyModel(units, k=2, switching_probability=switching)
    assert not model.is_simulated
    assert routes.model_route(model)[0] == routes.NUMERICAL
    agrees_with_simulation(model)


@pytest.mark.parametrize(
    "units",
    [
        [LN([7.0, 1.5]), LN([6.5, 1.5]), LN([7.5, 1.5]), LN([6.0, 1.5])],
        [
            surv.Weibull.from_params([1000.0, 2.0], f0=0.2),
            surv.LogNormal.from_params([7.0, 1.0], f0=0.1),
            surv.Weibull.from_params([800.0, 1.5], f0=0.3),
            surv.Gamma.from_params([2.0, 3e-3], f0=0.4),
        ],
        [
            surv.Gamma.from_params([0.2, 3e-4]),
            surv.Gamma.from_params([6.0, 7.5e-3]),
            LN([5.9, 1.5]),
            LN([6.5, 0.9]),
        ],
    ],
    ids=["lognormals of spread 1.5", "dead on arrival", "a steep start"],
)
def test_two_operating_with_spares_that_differ(units):
    model = StandbyModel(units, k=2)
    assert isinstance(model._sf_model, UnlikeSparesSurvival)
    lives = model.random(MILLION, seed=7)
    # Dead on arrival at once as often as it is so of three of them.
    assert abs(model.ff(0.0) - np.mean(lives == 0.0)) < 1e-3
    agrees_with_simulation(model)


def test_two_operating_followed_through_where_they_are_as_likely_to_last():
    # The first unit's life is over within the hour, the others' last
    # thousands. On the first lines, far apart, the chance of having failed
    # and that of not, integrals of their own, did not make up one, and what
    # is kept of the less of the two jumped at a half: more and more lines
    # were put there until two were one, and `sf` raised a ValueError.
    units = [
        LN([-0.39707035, 0.42128293]),
        surv.MixtureModel.from_params(
            surv.Weibull,
            [[2761.72907, 1.57719832], [258.71586, 0.504857054]],
            [0.08089449, 0.91910551],
        ),
        LN([5.65185503, 1.4194909]),
        E([0.00048263]),
    ]
    switches = [0.8602060810353382, 0.5241488061449318]
    model = StandbyModel(units, k=2, switching_probability=switches)
    # By integrals over when the first two fail, on 10 and on 14 points to a
    # panel, which agree to 1e-9 of themselves.
    t = np.array([1315.53795113, 3359.7362318, 9685.91777687])
    right = [8.85495598e-02, 1.14084388e-02, 7.64630177e-05]
    np.testing.assert_allclose(model.sf(t), right, rtol=1e-5)
    np.testing.assert_allclose(model.ff(t) + model.sf(t), 1.0, rtol=1e-12)


@pytest.mark.parametrize(
    "rates, s, p",
    [
        ([0.01, 0.02, 0.03, 0.04], [1.0, 1.0], [1.0, 1.0]),
        ([0.01, 0.001, 0.03, 0.2], [0.9, 0.7], [0.8, 1.0]),
        ([0.01, 0.02, 0.005, 0.02, 0.05], [1.0, 0.9, 0.8], [0.7, 1.0, 0.9]),
    ],
)
def test_two_operating_with_exponential_spares_are_the_chain(rates, s, p):
    pair = UnlikeSparesSurvival([E([r]) for r in rates], 2, s, p)
    chain = MarkovStandbySurvival(rates, 2, 0.0, s, p)
    x = 150.0 * np.array([1e-4, 0.01, 0.2, 1.0, 3.0, 8.0])
    np.testing.assert_allclose(pair.sf(x), chain.sf(x), rtol=5e-5)
    np.testing.assert_allclose(pair.ff(x), chain.ff(x), rtol=5e-5)
    assert pair.mean() == pytest.approx(chain.mean(), rel=1e-5)


@pytest.mark.parametrize(
    "units, s, p",
    [
        ([PUMP] * 4, 1.0, 1.0),
        ([LN([4.0, 0.25])] * 4, 1.0, 1.0),
        ([E([0.01]), PUMP, W([60.0, 0.7]), W([60.0, 0.7])], 0.9, 0.8),
    ],
    ids=["alike", "narrow", "steep starts"],
)
def test_two_operating_by_who_has_failed_or_a_place_at_a_time(units, s, p):
    # Of spares that are alike both ways give the same.
    pair = UnlikeSparesSurvival(units, 2, [s] * 2, [p] * 2)
    places = AlikeSparesSurvival(units, 2, [s] * 2, [p] * 2)
    x = places.mean() * np.array([0.02, 0.2, 0.7, 1.0, 1.5, 3.0])
    np.testing.assert_allclose(pair.sf(x), places.sf(x), rtol=1e-4, atol=1e-15)
    np.testing.assert_allclose(pair.ff(x), places.ff(x), rtol=1e-4, atol=1e-15)
    assert pair.mean() == pytest.approx(places.mean(), rel=1e-5)


def test_lives_all_but_fixed_are_not_told_to_the_least_chances():
    # By when each unit has failed, where the lives hardly vary a chance of
    # 1e-8 is off by a thousandth of itself, and says so; the likelier ones
    # are right.
    units, sure = [LN([4.0, 0.1])] * 4, [1.0, 1.0]
    pair = UnlikeSparesSurvival(units, 2, sure, sure)
    places = AlikeSparesSurvival(units, 2, sure, sure)
    x = places.mean() * np.array([0.8, 0.9, 1.0, 1.1, 1.2])
    with pytest.warns(RuntimeWarning, match="all but fixed"):
        got = np.stack([pair.ff(x), pair.sf(x), pair.df(x)])
    right = np.stack([places.ff(x), places.sf(x), places.df(x)])
    np.testing.assert_allclose(got, right, rtol=5e-5)


def test_two_operating_that_end_faster_than_any_of_their_units():
    # Late on all four must have run nearly as long as they ever do. Worked
    # out apart, over which units have failed: one integral in another.
    units = [
        G([46.0, 0.1]),
        G([0.3, 0.2]),
        W([2000.0, 4.0]),
        W([1200.0, 12.0]),
    ]
    x = [1000.0, 1700.0, 1900.0, 2200.0, 2300.0]
    right = [0.93961456, 0.15327016, 3.4258169e-3, 3.6448045e-8, 2.1924553e-10]
    np.testing.assert_allclose(
        StandbyModel(units, k=2).sf(x), right, rtol=5e-5
    )


def test_two_operating_with_units_that_never_fail():
    # The arrangement never fails once two that never fail are running.
    lasting = surv.Weibull.from_params([100.0, 2.0], lfp_p=0.8)
    units = [PUMP, lasting, W([80.0, 1.5]), lasting]
    model = StandbyModel(units, k=2, start_probability=0.5)
    never = 0.2 * 0.5 * 0.2
    assert model.sf(np.inf) == pytest.approx(never, rel=1e-12)
    assert model.sf(1e7) == pytest.approx(never, rel=1e-4)
    assert model.mean() == np.inf
    drawn = model.random(MILLION, seed=3)
    for x in (30.0, 80.0, 200.0):
        q = float(model.ff(x))
        assert abs(np.mean(drawn <= x) - q) < 4.5 * math.sqrt(q / MILLION)


def test_three_operating_with_different_spares():
    units = [PUMP, W([80.0, 1.5]), PUMP, W([90.0, 3.0]), PUMP]
    model = StandbyModel(units, k=3)
    assert not model.is_simulated
    assert routes.model_route(model)[0] == routes.NUMERICAL
    agrees_with_simulation(model)
    # With one spare, or spares that are alike, a place at a time.
    assert not StandbyModel(units[:4], k=3).is_simulated
    agrees_with_simulation(StandbyModel(units[:4] + units[3:4], k=3))


# -- load sharing of identical units -----------------------------------------


@pytest.mark.parametrize(
    "baseline", [PUMP, E([0.01]), LN([4.0, 0.8]), W([100.0, 0.6])]
)
@pytest.mark.parametrize("n, k", [(3, 1), (4, 2)])
def test_without_a_load_effect_sharing_is_k_out_of_n(baseline, n, k):
    x = np.array([0.5, 10.0, 30.0, 60.0, 100.0, 150.0, 300.0])
    sharing = LoadSharingSurvival(baseline, [1.0] * n, n, k)
    exact = KOutOfNSurvival([baseline] * n, k)
    np.testing.assert_allclose(sharing.sf(x), exact.sf(x), rtol=1e-5)
    np.testing.assert_allclose(
        sharing.ff(x), exact.ff(x), rtol=1e-5, atol=1e-19
    )


def test_exponential_units_sharing_a_load_are_hypoexponential():
    x = np.array([0.1, 5.0, 20.0, 50.0, 100.0, 150.0, 300.0])
    sharing = LoadSharingSurvival(E([0.01]), [1.0, 2.0, 5.0], 3, 1)
    stages = surv.Hypoexponential.from_params([0.03, 0.04, 0.05])
    np.testing.assert_allclose(sharing.sf(x), stages.sf(x), rtol=1e-5)
    assert sharing.mean() == pytest.approx(stages.mean(), rel=1e-6)
    # Three failures by x: 0.03 0.04 0.05 x^3 / 6 (1 - (0.12) x / 4 + ...).
    early = float(sharing.ff(1e-3))
    assert early == pytest.approx(1e-5 * 1e-9 * (1 - 3e-5), rel=1e-5)


def test_the_last_of_ten_units_that_share_a_load():
    # Ten stages, the i-th left at (10 - i) times the rate of each unit
    # then: the chance of having failed is of the tenth power of the time.
    rates = 1.0 + 0.3 * np.arange(10.0)
    group = LoadSharingSurvival(E([0.01]), rates, 10, 1)
    stages = surv.Hypoexponential.from_params(
        list(0.01 * rates * np.arange(10, 0, -1))
    )
    x = np.array([1.0, 10.0, 50.0, 100.0, 200.0, 500.0])
    np.testing.assert_allclose(group.ff(x), stages.ff(x), rtol=1e-5)
    np.testing.assert_allclose(group.sf(x), stages.sf(x), rtol=1e-5)


@pytest.mark.parametrize("life", [LN([4.0, 0.5]), W([60.0, 0.6])])
@pytest.mark.parametrize("faster", [0.5, 2.5])
def test_two_units_sharing_a_load_are_their_integral(life, faster):
    # The first of the two fails at u, and from there the other ages
    # ``faster`` times as fast: it fails by t if its life is under
    # u + faster (t - u).
    group = LoadSharingSurvival(life, [1.0, faster], 2, 1)

    def integral(tail, t):
        def inner(v):
            u = t * v**4
            return 2 * life.df(u) * tail(u, t) * 4 * t * v**3

        return si.quad(inner, 0, 1, epsabs=0, epsrel=1e-10, limit=500)[0]

    def fails(u, t):
        return life.ff(u + faster * (t - u)) - life.ff(u)

    def lasts(u, t):
        return life.sf(u + faster * (t - u))

    t = np.array([3.0, 30.0, 80.0, 250.0])
    ff = [integral(fails, v) for v in t]
    sf = [float(life.sf(v)) ** 2 + integral(lasts, v) for v in t]
    np.testing.assert_allclose(group.ff(t), ff, rtol=1e-5)
    np.testing.assert_allclose(group.sf(t), sf, rtol=1e-5)


def test_weibull_units_sharing_a_load():
    unit = aft("weibull")
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        group = LoadSharingModel([unit] * 4, load=4.0, k=2)
    assert not group.is_simulated
    assert routes.model_route(group)[0] == routes.NUMERICAL
    # The mean exactly: the failures' exposures are the baseline lives'
    # order statistics, each spacing run at its stage's rate.
    base = group._baselines[0]
    phis = [group._phi_table[0, s - 1] for s in (4, 3, 2)]

    def order_statistic_mean(i, n=4):
        c = math.factorial(n) / (math.factorial(i - 1) * math.factorial(n - i))
        return si.quad(
            lambda v: v
            * c
            * base.ff(v) ** (i - 1)
            * base.sf(v) ** (n - i)
            * base.df(v),
            0,
            np.inf,
            epsabs=1e-12,
            limit=500,
        )[0]

    means = [0.0] + [order_statistic_mean(i) for i in (1, 2, 3)]
    exact = sum((means[i] - means[i - 1]) / phis[i - 1] for i in (1, 2, 3))
    assert group.mean() == pytest.approx(exact, rel=1e-6)
    agrees_with_simulation(group)


def test_many_different_units_sharing_a_load_are_only_simulated():
    units = [aft("weibull")] * 6 + [aft("exponential")]
    assert not LoadSharingModel(units, load=2.0, k=2).is_simulated
    group = LoadSharingModel(units, load=2.0)
    assert group.is_simulated
    with pytest.raises(NotImplementedError, match="of which it can lose 6"):
        group.sf(10.0)


# -- how fast each fails -----------------------------------------------------

G = surv.Gamma.from_params
#: Lives of mean 100, and one of shape 2 a fifth of which are dead on arrival.
RATES, DEAD = np.array([0.01, 0.03, 0.02]), G([2.0, 0.02], f0=0.2)


def in_stages(*rates):
    """The density of exponential stages one after another, of different
    rates."""
    rates = np.array(rates)

    def density(t):
        out = 0.0
        for i, rate in enumerate(rates):
            others = np.delete(rates, i)
            out = out + np.prod(others / (others - rate)) * rate * np.exp(
                -rate * t
            )
        return out

    return density


def gammas(*shapes, scale=50.0):
    """The density of lives of gamma shapes, one after another."""
    return lambda t: stats.gamma.pdf(t, sum(shapes), scale=scale)


DENSITIES = {
    "one after another": (
        lambda: InTurnSurvival([G([2.0, 0.02]), G([0.7, 0.02])]),
        gammas(2.0, 0.7),
    ),
    "steep starts": (
        lambda: InTurnSurvival([G([0.35, 0.02])] * 3),
        gammas(1.05),
    ),
    "dead on arrival": (
        lambda: InTurnSurvival([DEAD, DEAD]),
        lambda t: 0.32 * gammas(2.0)(t) + 0.64 * gammas(4.0)(t),
    ),
    "alike, two operating": (
        lambda: AlikeSparesSurvival([E([0.01])] * 4, 2, [1.0] * 2, [1.0] * 2),
        gammas(3.0),
    ),
    "alike, warm, two operating": (
        lambda: AlikeSparesSurvival(
            [E([0.01])] * 4, 2, [1.0] * 2, [1.0] * 2, 0.5
        ),
        in_stages(0.03, 0.025, 0.02),
    ),
    "all at once": (
        lambda: KOutOfNSurvival([PUMP] * 3, 2),
        lambda t: 6 * PUMP.df(t) * PUMP.sf(t) * PUMP.ff(t),
    ),
    "a chain": (
        lambda: MarkovStandbySurvival(RATES, 1, 0.0, [1.0] * 2, [1.0] * 2),
        in_stages(*RATES),
    ),
    "a shared load": (
        lambda: LoadSharingSurvival(E([0.01]), [1.0, 2.0, 5.0], 3, 1),
        in_stages(0.03, 0.04, 0.05),
    ),
}


@pytest.mark.parametrize("build, density", DENSITIES.values(), ids=DENSITIES)
def test_how_fast_each_fails(build, density):
    life = build()
    x = np.array([0.01, 0.3, 5.0, 20.0, 60.0, 150.0, 400.0])
    np.testing.assert_allclose(life.df(x), density(x), rtol=2e-5)


def test_two_operating_with_different_spares_fail_as_fast_as_their_chain():
    rates, sure = [0.01, 0.03, 0.02, 0.005], [1.0] * 2
    pair = UnlikeSparesSurvival([E([rate]) for rate in rates], 2, sure, sure)
    chain = MarkovStandbySurvival(rates, 2, 0.0, sure, sure)
    x = np.array([0.3, 5.0, 20.0, 60.0, 150.0, 300.0])
    np.testing.assert_allclose(pair.df(x), chain.df(x), rtol=5e-4)


def test_how_fast_it_fails_just_after_it_may_fail_at_once():
    # What fails later is told from what failed at once, however soon: of
    # two units, f0 of each dead on arrival, it is one of life 1 / 0.01
    # with probability 2 f0 (1 - f0).
    pair = StandbyModel([E([0.01], f0=0.2)] * 2)
    x = np.array([1e-9, 1e-5, 1e-2])
    right = 0.32 * 0.01 * np.exp(-0.01 * x) + 0.64 * 1e-4 * x
    np.testing.assert_allclose(pair.df(x), right, rtol=5e-5)
    # At 0, as a surpyval model does: the chance of failing at once, or how
    # fast it fails from there.
    assert pair.df(0.0) == pytest.approx(0.04, rel=1e-12)
    assert pair.df(0.0, continuous=True) == pytest.approx(0.0032, rel=5e-5)
    # With no unit dead on arrival, how fast it fails: for units of shape
    # 1/2, (pi / 4) / 100 at 0, and next to nothing for two of shape 2.
    # pi / 4 = Gamma(3 / 2)^2 / Gamma(2), each life's (t / 100)^(1 / 2).
    steep = StandbyModel([W([100.0, 0.5])] * 2)
    assert steep.df(0.0) == pytest.approx(math.pi / 400.0, rel=1e-5)
    assert StandbyModel([PUMP] * 2).df(0.0) == 0.0


def test_how_fast_it_fails_however_little_it_has_since_it_might_at_once():
    # Half the units that run first are dead on arrival, and the rest last
    # for ages; half the spares called on do not start. One that runs from 0
    # has failed by 0.5 with probability 1e-11, next to nothing beside the
    # chance that all has failed at 0.
    lasting = W([1e6, 3.0], f0=0.5)
    spare, other = LN([6.0, 1.0]), LN([6.5, 1.0])
    x = np.array([0.5, 1.0, 3.0])
    a, b = spare.df(x), other.df(x)
    for units, k, right in (
        ([lasting, spare], 1, a / 4.0),
        ([lasting] * 2 + [spare] * 2, 2, a * 3.0 / 8.0),
        ([lasting] * 2 + [spare, other], 2, (a + b) * 3.0 / 16.0),
    ):
        rate = StandbyModel(units, k=k, start_probability=0.5).df(x)
        np.testing.assert_allclose(rate, right, rtol=5e-5)


def test_two_operating_some_dead_on_arrival_are_those_that_are_not():
    # Over which are dead: the same of those left, that fails at once with
    # fewer than two. One of the lives is all but fixed.
    units = [
        (surv.Weibull, [100.0, 12.0], 0.2),
        (surv.LogNormal, [5.0, 0.5], 0.1),
        (surv.Weibull, [150.0, 1.5], 0.05),
        (surv.Gamma, [30.0, 0.2], 0.3),
    ]
    x = np.array([1e-4, 0.1, 3.0, 30.0, 100.0, 300.0])
    right = np.zeros((3, len(x)))
    for dead in itertools.product([False, True], repeat=4):
        chance = np.prod(
            [f if d else 1 - f for d, (*_, f) in zip(dead, units)]
        )
        left = [
            life.from_params(params)
            for d, (life, params, _) in zip(dead, units)
            if not d
        ]
        if len(left) < 2:
            right[0] += chance
        elif len(left) == 2:
            pair = KOutOfNSurvival(left, 2)
            right += chance * np.stack([pair.ff(x), pair.sf(x), pair.df(x)])
        else:
            rest = StandbyModel(left, k=2)
            right += chance * np.stack([rest.ff(x), rest.sf(x), rest.df(x)])
    model = StandbyModel(
        [life.from_params(params, f0=f) for life, params, f in units], k=2
    )
    got = np.stack([model.ff(x), model.sf(x), model.df(x)])
    np.testing.assert_allclose(got, right, rtol=1e-4)


def test_how_fast_it_fails_between_two_ways_of_failing():
    # A hundredth of the units that run first are dead on arrival, and their
    # spares last for an hour or so; the others wear out long after. What has
    # failed stands still in between, to 1e-7 of itself an hour or less: how
    # fast it fails is told by a sum of its own alone.
    dead, x = 0.01, np.array([5.0, 10.0, 15.0, 20.0, 25.0, 40.0])
    lasting, quick = W([1000.0, 6.0], f0=dead), E([1.0])
    runs = W([1000.0, 6.0])

    def spares_end(n):
        """How fast ``n`` spares, one after another, end: from 0 on, and from
        when a unit wears out."""
        worn = [
            si.quad(
                lambda u: runs.df(u) * stats.gamma.pdf(t - u, n),
                0.0,
                t,
                points=[t / 2.0, max(t - 5.0, 0.0)],
                epsabs=0.0,
                epsrel=1e-10,
            )[0]
            for t in x
        ]
        return stats.gamma.pdf(x, n), np.array(worn)

    for n in (1, 2):
        now, worn = spares_end(n)
        right = dead * now + (1.0 - dead) * worn
        units = [lasting] + [quick] * n
        in_turn = StandbyModel(units)
        np.testing.assert_allclose(in_turn.df(x), right, rtol=1e-6)
        stages = DegradingNode([(1.0, unit) for unit in units])
        np.testing.assert_allclose(stages.df(x), right, rtol=1e-6)
    # Two run, with two spares: with one of them dead they are both called on
    # one after the other, with neither only once one wears out (they do not
    # both), and with both the first of the two spares to end ends it.
    right = 2.0 * dead * (1.0 - dead) * now + 2.0 * (1.0 - dead) ** 2 * worn
    right += dead**2 * 2.0 * np.exp(-2.0 * x)
    alike = StandbyModel([lasting] * 2 + [quick] * 2, k=2)
    np.testing.assert_allclose(alike.df(x), right, rtol=1e-6)

    # Two run and the spares differ, which end one after the other as a sum of
    # two exponentials.
    def both_end(t):
        return 2.0 * (np.exp(-t) - np.exp(-2.0 * t))

    worn = [
        si.quad(
            lambda u: runs.df(u) * both_end(t - u),
            0.0,
            t,
            points=[t / 2.0, max(t - 5.0, 0.0)],
            epsabs=0.0,
            epsrel=1e-10,
        )[0]
        for t in x
    ]
    right = 2.0 * dead * (1.0 - dead) * both_end(x)
    right += 2.0 * (1.0 - dead) ** 2 * np.array(worn)
    right += dead**2 * 3.0 * np.exp(-3.0 * x)
    differ = StandbyModel([lasting] * 2 + [quick, E([2.0])], k=2)
    np.testing.assert_allclose(differ.df(x), right, rtol=1e-5)


class NoDensity:
    """A life that has no density of its own."""

    def __init__(self, model):
        self.sf, self.ff, self.mean = model.sf, model.ff, model.mean


def test_how_fast_it_fails_is_not_told_where_next_to_nothing_does():
    # As above, but of units with no density of their own, whose chances how
    # fast they fail is read off.
    units = [NoDensity(W([1000.0, 6.0], f0=0.01))] * 2 + [E([1.0])] * 2
    model = StandbyModel(units, k=2)
    x = np.array([5.0, 10.0, 15.0, 20.0, 25.0, 40.0])
    with pytest.warns(RuntimeWarning, match="next to nothing fails"):
        model.df(x)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.df(np.array([0.0, 0.1, 1.0, 500.0, 1000.0, 1e5]))
        model.sf(x), model.ff(x)


def test_how_fast_it_fails_at_first_where_some_lives_end_before_0():
    # Of these normal lives 4 in 10,000 end before 0: those units are dead on
    # arrival. A third unit is called on at 0 only after two such.
    unit, x = surv.Normal.from_params([100.0, 30.0]), np.array(
        [1e-9, 1e-3, 0.1]
    )
    rate, dead = stats.norm(100.0, 30.0).pdf, stats.norm.cdf(-100.0 / 30.0)
    # Two lives in one so short: the density of each hardly changes in it.
    two = rate(x / 2.0) ** 2 * x
    right = 3.0 * dead**2 * rate(x) + 3.0 * dead * two
    right += rate(x / 3.0) ** 3 * x**2 / 2.0
    given = StandbyModel([unit] * 3).df(x)
    np.testing.assert_allclose(given, right, rtol=1e-5)


def test_a_spare_many_of_which_end_just_as_they_start():
    # Two gammas of one rate make a gamma. Of the spares, 6 in 10,000 end
    # within e^-37 of its mean life.
    rate, x = 0.02, np.array([1e-6, 1e-3, 0.1, 5.0, 50.0, 300.0, 1000.0])
    unit, spare = (surv.Gamma.from_params([a, rate]) for a in (0.7, 0.2))
    model = StandbyModel([unit, spare])
    right = stats.gamma(0.9, scale=1.0 / rate)
    np.testing.assert_allclose(model.df(x), right.pdf(x), rtol=1e-6)
    np.testing.assert_allclose(model.ff(x), right.cdf(x), rtol=1e-6)
    np.testing.assert_allclose(model.sf(x), right.sf(x), rtol=1e-6)


@pytest.mark.parametrize("switches", [0.0, 1e-20])
def test_how_fast_it_fails_with_a_spare_all_but_never_switched_in(switches):
    # It is its first unit, from 0 on, and nothing is said on the way.
    unit, x = W([100.0, 2.0]), np.array([0.0, 1e-9, 1.0, 50.0, 400.0])
    model = StandbyModel([unit] * 2, switching_probability=switches)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        given = model.df(x)
    np.testing.assert_allclose(given, unit.df(x), rtol=1e-6)


def test_what_may_fail_at_one_given_instant_has_no_density():
    # Fixed lives: beside a pump, two in turn, and one whose spare may not
    # be switched in. A step function's lives are the same.
    fixed = surv.ExactEventTime.from_params(100.0)
    steps = surv.KaplanMeier.fit([10.0, 20.0, 30.0, 50.0])
    for node in (
        StandbyModel([PUMP, fixed], dormancy_factor=1.0),
        StandbyModel([PUMP, steps], dormancy_factor=1.0),
        StandbyModel([fixed, fixed]),
        StandbyModel([fixed, PUMP], switching_probability=0.9),
    ):
        with pytest.raises(NotImplementedError, match="no density"):
            node.df(50.0)
    # A pump that is sure to follow a fixed life only starts later.
    x = np.array([50.0, 120.0, 250.0])
    right = PUMP.df(np.maximum(x - 100.0, 0.0))
    found = StandbyModel([fixed, PUMP]).df(x)
    np.testing.assert_allclose(found, right, rtol=1e-6)


#: One of each way in which such a life is worked out.
EACH = {
    "Erlang": lambda: StandbyModel([E([0.01])] * 2),
    "hypoexponential": lambda: StandbyModel(
        [E([0.01])] * 2, dormancy_factor=0.5
    ),
    "chain": lambda: StandbyModel([E([0.01]), E([0.02])]),
    "in turn": lambda: StandbyModel([PUMP] * 2),
    "warm": lambda: StandbyModel([PUMP] * 2, dormancy_factor=0.5),
    "hot": lambda: StandbyModel([PUMP] * 2, dormancy_factor=1.0),
    "two operating": lambda: StandbyModel([PUMP] * 3, k=2),
    "two operating, different spares": lambda: StandbyModel(
        [PUMP, PUMP, W([80.0, 3.0]), W([90.0, 1.5])], k=2
    ),
    "exponential stages": lambda: DegradingNode(
        [(2, E([0.01])), (1, E([0.02]))]
    ),
    "stages": lambda: DegradingNode([(2, PUMP), (1, E([0.02]))]),
    "repeated": lambda: RepeatedStandbyNode(PUMP, 2),
    "sharing a load": lambda: LoadSharingModel([aft("weibull")] * 2, 2.0),
    "two times": lambda: two_times(PUMP, W([80.0, 3.0])),
}


@pytest.mark.parametrize("build", EACH.values(), ids=EACH)
def test_times_of_any_shape_and_at_the_ends(build):
    node = build()
    times = np.array([[0.0, 50.0], [np.inf, np.nan], [-1.0, 5000.0]])
    for f, ends in ((node.sf, (1, 0)), (node.ff, (0, 1)), (node.df, (0, 0))):
        found = f(times)
        assert found.shape == times.shape
        assert np.shape(f(50.0)) == ()
        assert f(50.0) == pytest.approx(found[0, 1], rel=1e-12)
        assert np.shape(f(np.array([]))) == (0,)
        assert (found[2, 0], found[1, 0]) == ends
        assert np.isnan(found[1, 1]) and np.isfinite(found[2, 1])
    # At 0 none has failed, exactly: each unit works when it starts.
    assert (node.sf(0.0), node.ff(0.0)) == (1.0, 0.0)


def test_a_repaired_part_of_exponential_stages_has_expected_failures():
    # What is asked over a window asks for a curve at no times at all. Two
    # stages of rates 1/100 and 1/50, repaired in no time: a renewal process
    # whose mean count, from the chain's transform, is t / 150 - 2 / 9 (1 -
    # exp(-0.03 t)).
    part = DegradingNode([(100, E([0.01])), (50, E([0.02]))])
    rbd = RepairableRBD(
        [("s", "part"), ("part", "t")],
        {"part": {"reliability": part, "repairability": "instant"}},
    )
    t = 200.0
    right = t / 150.0 - 2.0 / 9.0 * -math.expm1(-0.03 * t)
    assert rbd.expected_failures(t) == pytest.approx(right, rel=1e-5)


# -- in a diagram, and saved -------------------------------------------------


def test_they_can_be_sent_to_another_process_once_worked_out():
    # As a simulation in several processes sends its diagram.
    units = [PUMP, W([150.0, 1.5]), W([80.0, 3.0]), W([200.0, 1.2])]
    x = np.array([1.0, 50.0, 150.0])
    for node in (
        StandbyModel(units),
        StandbyModel([PUMP] * 3, k=2),
        StandbyModel(units, k=2),
        LoadSharingModel([aft("weibull")] * 2, load=2.0),
    ):
        found = node.sf(x)
        again = pickle.loads(pickle.dumps(node))
        np.testing.assert_array_equal(again.sf(x), found)


def test_they_reload_exactly_and_are_not_simulated_nodes():
    nodes = {
        "warm": StandbyModel([PUMP, PUMP], dormancy_factor=0.3),
        "hot": StandbyModel([PUMP, W([80.0, 1.5])], dormancy_factor=1.0),
        "cold": StandbyModel([PUMP] * 3, k=2, switching_probability=0.9),
    }
    rbd = NonRepairableRBD(
        [("s", "warm"), ("warm", "hot"), ("hot", "cold"), ("cold", "t")],
        nodes,
    )
    assert rbd.is_analytically_solvable()
    restored = rbd_from_dict(rbd_to_dict(rbd))
    x = np.array([10.0, 50.0, 100.0])
    np.testing.assert_array_equal(restored.sf(x), rbd.sf(x))
    assert rbd.analysis_routes()["sf"].route == routes.NUMERICAL
