"""Tests for the load-sharing dynamic node (issue #38): coupled units that
share a load and age faster as siblings fail.

The exact anchor is the ``phi == 1`` limit (no load effect), where the group
lifetime is the ``(N-k+1)``-th order statistic of ``N`` i.i.d. Exponentials --
the ordinary k-out-of-n parallel result -- which the chain of the group's
exponential stages must reproduce exactly.
"""

import numpy as np
import pytest
import surpyval as surv
from scipy.special import comb

from repyability import LoadSharingModel, NonRepairableRBD


@pytest.fixture(scope="module")
def exp_aft():
    """An Exponential-AFT unit fitted with load as the covariate (higher load
    -> shorter life), so the identical-unit closed form applies."""
    rng = np.random.default_rng(0)
    load = rng.uniform(0.5, 2.0, size=800)
    x = rng.exponential(scale=100.0 / np.exp(0.6 * (load - 1.0)), size=800)
    return surv.ExponentialAFT.fit(x + 1e-3, Z=load.reshape(-1, 1))


def _k_of_n_sf(t, n, k, lam):
    """P(>= k of n i.i.d. Exp(lam) units still alive at t)."""
    p = np.exp(-lam * t)
    return sum(comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(k, n + 1))


# -- exact validation: phi == 1 reproduces k-out-of-n --------------------


@pytest.mark.parametrize("k", [1, 2, 3])
def test_phi1_hypoexponential_is_exact_k_of_n(k, exp_aft):
    # With no load effect the stage rates are s*lambda (s = N..k): the sum of
    # exponential times of those rates is exactly the (N-k+1)-th order
    # statistic of N i.i.d. Exponentials.
    lam, n = 0.02, 4
    rates = np.array([s * lam for s in range(n, k - 1, -1)])
    unit = exp_aft.with_params([lam, 0.0])
    group = LoadSharingModel([unit] * n, load=3.0, k=k)
    t = np.array([10.0, 40.0, 90.0, 180.0])
    expected = np.array([_k_of_n_sf(ti, n, k, lam) for ti in t])
    np.testing.assert_allclose(group.sf(t), expected, rtol=1e-12)
    assert group.sf(0.0) == 1.0
    assert group.mean() == pytest.approx(np.sum(1.0 / rates), rel=1e-12)


def test_stages_of_nearly_one_rate_have_a_mean_in_a_diagram(exp_aft):
    # Two units left fail about as fast as one that carries twice as much.
    # surpyval's closed form for such rates is not a number at some times
    # long after the end, where the diagram's mean looks for units that never
    # fail.
    rate, effect, load = 0.00135, 0.3516, 3.8136353
    unit = exp_aft.with_params([rate, effect])
    group = LoadSharingModel([unit] * 3, load=load, k=1)
    stages = [s * rate * np.exp(effect * load / s) for s in (3, 2, 1)]
    assert stages[1] == pytest.approx(stages[2], rel=0.03)
    diagram = NonRepairableRBD([("s", "g"), ("g", "t")], {"g": group})
    right = sum(1.0 / stage for stage in stages)
    assert group.mean() == pytest.approx(right, rel=1e-12)
    assert diagram.mean() == pytest.approx(right, rel=1e-6)
    far = np.array([1e29, 1e88, 1e300, np.inf])
    assert np.all(group.sf(far) == 0.0) and np.all(group.ff(far) == 1.0)


# -- closed form <-> Monte-Carlo agreement --------------------------------


def test_closed_form_matches_monte_carlo(exp_aft):
    ls = LoadSharingModel([exp_aft] * 3, load=3.0, k=1)
    assert ls.is_simulated is False  # identical Exp baseline -> closed form
    mc = surv.KaplanMeier.fit(ls.random(15000, seed=1))
    t = np.array([40.0, 120.0, 300.0])
    assert np.allclose(ls.sf(t), mc.sf(t), atol=0.025)


def _weibull_aft(seed, scale):
    rng = np.random.default_rng(seed)
    load = rng.uniform(0.5, 2.0, size=400)
    x = rng.weibull(2.0, size=400) * scale / np.exp(0.4 * (load - 1)) + 1e-3
    return surv.WeibullAFT.fit(x, Z=load.reshape(-1, 1))


@pytest.fixture(scope="module")
def weibull_aft():
    """A Weibull-AFT unit: identical ones are worked out numerically."""
    return _weibull_aft(1, 80.0)


@pytest.fixture(scope="module")
def other_aft():
    """A different Weibull-AFT unit: with six of ``weibull_aft``, a group of
    different units that can lose six, which only the simulations take."""
    return _weibull_aft(2, 120.0)


def test_draws_are_reproducible_with_a_seed(weibull_aft, other_aft):
    units = [weibull_aft] * 6 + [other_aft]
    group = LoadSharingModel(units, load=2.0, k=1)
    assert group.is_simulated is True
    assert np.array_equal(group.random(50, seed=7), group.random(50, seed=7))


def test_a_group_of_different_units_estimates_its_mean(weibull_aft, other_aft):
    # From new draws, asked for, without touching numpy's global RNG.
    units = [weibull_aft] * 6 + [other_aft]
    group = LoadSharingModel(units, load=2.0, k=1)
    assert group.is_simulated
    with pytest.raises(
        NotImplementedError, match=r"mean\(method='simulate', mc_samples="
    ):
        group.mean()
    before = np.random.get_state()[1].copy()
    estimate = group.mean(mc_samples=500, seed=7)
    assert estimate == group.random(500, seed=7).mean()
    assert estimate == group.mean(method="simulate", mc_samples=500, seed=7)
    assert np.array_equal(np.random.get_state()[1], before)
    assert group.mean(mc_samples=500, seed=8) != estimate


# -- dependent failure: sharing shortens life -----------------------------


def test_more_shared_load_shortens_life(exp_aft):
    light = LoadSharingModel([exp_aft] * 3, load=1.5, k=1).mean()
    heavy = LoadSharingModel([exp_aft] * 3, load=6.0, k=1).mean()
    assert heavy < light


def test_higher_k_shortens_life(exp_aft):
    # Needing more survivors (higher k) fails the group sooner.
    k1 = LoadSharingModel([exp_aft] * 3, load=3.0, k=1).mean()
    k3 = LoadSharingModel([exp_aft] * 3, load=3.0, k=3).mean()
    assert k3 < k1


def test_is_simulated_flag(exp_aft):
    # Identical Exponential baseline -> exact closed form.
    assert LoadSharingModel([exp_aft] * 2, load=2.0).is_simulated is False


# -- inside an RBD --------------------------------------------------------


@pytest.fixture(scope="module")
def rbd(exp_aft):
    grp = LoadSharingModel([exp_aft] * 3, load=3.0, k=2)
    return NonRepairableRBD(
        [("s", "g"), ("g", "c"), ("c", "t")],
        {"g": grp, "c": surv.Weibull.from_params([300.0, 2.0])},
    )


def test_rbd_is_time_varying_and_analytic(rbd, weibull_aft, other_aft):
    assert rbd.is_time_varying
    # Identical Exponential baselines: a closed form, not a simulation.
    assert rbd.is_analytically_solvable() is True
    # Identical Weibull ones: numerical, not a simulation either.
    numerical = NonRepairableRBD(
        [("s", "g"), ("g", "t")],
        {"g": LoadSharingModel([weibull_aft] * 2, load=2.0)},
    )
    assert numerical.is_analytically_solvable() is True
    simulated = NonRepairableRBD(
        [("s", "g"), ("g", "t")],
        {"g": LoadSharingModel([weibull_aft] * 6 + [other_aft], load=2.0)},
    )
    assert simulated.get_non_analytic_nodes() == {"g": "LoadSharingModel"}


def test_rbd_evaluates_and_mttf(rbd):
    assert 0.0 < float(rbd.sf(60.0)) < 1.0
    assert rbd.mean() > 0.0
    mttf = rbd.node_mttf()
    assert mttf["g"] > 0.0 and mttf["c"] > 0.0


# -- serialisation --------------------------------------------------------


def test_rbd_with_load_sharing_json_roundtrip(rbd):
    restored = NonRepairableRBD.from_json(rbd.to_json())
    g = restored.reliabilities["g"]
    assert isinstance(g, LoadSharingModel)
    assert g.load == 3.0 and g.k == 2 and g.N == 3
    t = np.array([40.0, 120.0])
    np.testing.assert_allclose(
        restored.reliabilities["g"].sf(t),
        rbd.reliabilities["g"].sf(t),
    )


# -- construction validation ----------------------------------------------


def test_non_aft_unit_rejected():
    with pytest.raises(ValueError, match="accelerated-failure-time|AFT"):
        LoadSharingModel([surv.Weibull.from_params([100.0, 2.0])], load=1.0)


def test_k_bounds(exp_aft):
    with pytest.raises(ValueError, match="k"):
        LoadSharingModel([exp_aft, exp_aft], load=1.0, k=3)
    with pytest.raises(ValueError, match="k"):
        LoadSharingModel([exp_aft], load=1.0, k=0)


def test_empty_units_rejected():
    with pytest.raises(ValueError, match="at least one"):
        LoadSharingModel([], load=1.0)


@pytest.mark.parametrize(
    "x, shape",
    [
        (60.0, ()),
        ([60.0], (1,)),
        ([30.0, 90.0], (2,)),
        ([[30.0], [90.0]], (2, 1)),
    ],
)
def test_a_group_gives_the_shape_it_is_given(x, shape):
    """A numerical group answers in the shape of its query, a float for one
    time, as the closed forms do (surpyval#381)."""
    units = [_weibull_aft(1, 80.0), _weibull_aft(1, 80.0)]
    group = LoadSharingModel(units, load=2.0, k=1)
    assert group.is_simulated is False
    for function in (group.sf, group.ff):
        assert np.shape(function(x)) == shape
    assert isinstance(group.sf(60.0), float)
    one_by_one = [float(group.sf(t)) for t in np.ravel(x)]
    assert np.ravel(group.sf(x)) == pytest.approx(one_by_one)
