"""``"fit"`` uncertainty for every fitted kind of block, not only a plain
distribution: a regression node, a degradation process, a mixture, an
offset fit and the fitted repairable-unit processes (Crow-AMSAA, a
generalised renewal process). Each is drawn from its fit's covariance
and rebuilt by surpyval's ``with_params`` (an offset fit, from surpyval's
refits to resampled data), so its band is checked against surpyval's
own where surpyval gives one, and its draws against what they must be.
"""

import warnings

import numpy as np
import pytest
import surpyval as surv

from repyability import NonRepairableRBD, RegressionNode, RepairableRBD
from repyability.rbd import _repairable_uncertainty as repairable
from repyability.rbd.uncertainty import draw_models, is_fit

SINGLE = [("s", "c"), ("c", "t")]
SERIES = [("s", "a"), ("a", "b"), ("b", "t")]


def one_node(model):
    return NonRepairableRBD(SINGLE, {"c": model})


def regression():
    """A Weibull proportional-hazards fit to 80 lives at two loads."""
    rng = np.random.default_rng(1)
    Z = rng.binomial(1, 0.5, 80).reshape(-1, 1).astype(float)
    x = 10 * rng.weibull(2, 80) * np.exp(-0.5 * Z[:, 0])
    return surv.WeibullPH.fit(x=x, Z=Z)


def wiener():
    """A Wiener degradation process fitted to five units' paths."""
    rng = np.random.default_rng(1)
    t = np.tile(np.arange(0, 110, 10.0), 5)
    i = np.repeat(np.arange(5), 11)
    steps = rng.normal(5, np.sqrt(10), size=(5, 10))
    y = np.hstack([np.r_[0.0, np.cumsum(s)] for s in steps])
    return surv.WienerProcess.fit(t, y, i, threshold=100)


def generalised_renewal():
    """A Kijima I process fitted to ten units' simulated histories (its
    restoration factor about 0.5, well inside its range)."""
    np.random.seed(3)
    truth = surv.GeneralizedRenewal.from_params([10.0, 2.0], 0.5, kijima="i")
    data = truth.time_terminated_simulation_data(T=100, items=10)
    return surv.GeneralizedRenewal.fit(data.x, i=data.i, c=data.c, kijima="i")


def crow_amsaa():
    gaps = np.random.default_rng(1).exponential(10, 30)
    return surv.CrowAMSAA.fit(np.cumsum(gaps))


# -- a band against surpyval's own -------------------------------------------


def test_a_regression_nodes_band_is_surpyvals_wald_band():
    # Drawn from the regression's covariance, the node's 90% band on its
    # reliability is surpyval's own delta-method (Wald) band at the same
    # covariates, to the skew of the normal approximation over the draws.
    model = regression()
    node = RegressionNode(model, covariates=[0.0])
    result = one_node(node).sf_uncertainty(
        5.0, {"c": "fit"}, n_draws=10_000, seed=0
    )
    lower, upper = result.interval(0.9)
    bounds = np.ravel(model.cb(5.0, [[0.0]], alpha_ci=0.1))
    assert result.nominal == pytest.approx(
        float(np.ravel(model.sf(5.0, [[0.0]]))[0])
    )
    assert result.band == "confidence"
    assert lower == pytest.approx(bounds[0], abs=0.01)
    assert upper == pytest.approx(bounds[1], abs=0.01)


def test_a_degradation_process_band_is_surpyvals_wald_band():
    model = wiener()
    result = one_node(model).sf_uncertainty(
        200.0, {"c": "fit"}, n_draws=10_000, seed=0
    )
    lower, upper = result.interval(0.9)
    bounds = np.ravel(model.cb(200.0, alpha_ci=0.1))
    assert result.nominal == pytest.approx(float(np.ravel(model.sf(200.0))[0]))
    # surpyval forms its band on the logit of F: about as wide.
    assert lower == pytest.approx(bounds[0], abs=0.05)
    assert upper == pytest.approx(bounds[1], abs=0.05)


@pytest.fixture(scope="module")
def offset_fit():
    """A Weibull fitted with an estimated offset to 50 lives (surpyval
    keeps its refits on it, so the tests share them)."""
    return surv.Weibull.fit(np.linspace(200, 1800, 50) + 100, offset=True)


def refits_of(model):
    """surpyval's own refits behind an offset fit's draws, its cautions
    about them left out (the draws say them again)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.bootstrap(200, random_state=0)


def drawn_with_warnings(draw):
    """What ``draw()`` returns, and the warnings it gives."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = draw()
    return out, caught


def test_an_offset_fit_is_drawn_from_surpyvals_refits(offset_fit):
    # The draws are surpyval's refits to resampled data, each with its own
    # offset (which the covariance leaves out), so before the smallest
    # refit's offset nothing fails, and after the fitted one some draws
    # have failed less: the band is close to surpyval's own bootstrap
    # band, not the same (surpyval's counts a refit with no finite maximum
    # at the limit it ran to, the draws at the estimate it reached).
    model = offset_fit
    drawn, _ = drawn_with_warnings(
        lambda: draw_models(model, "fit", 400, np.random.default_rng(0), "c")
    )
    offsets = np.array([m.gamma for m in drawn])
    assert offsets.std() > 0
    assert set(offsets) <= set(refits_of(model).gamma)
    result, _ = drawn_with_warnings(
        lambda: one_node(model).sf_uncertainty(
            800.0, {"c": "fit"}, n_draws=4_000, seed=1
        )
    )
    # A band from refits is a confidence band (if, at an estimated offset,
    # not a consistent one: the draws warn).
    assert result.band == "confidence"
    lower, upper = result.interval(0.9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        boot = np.ravel(
            model.cb(800.0, alpha_ci=0.1, method="bootstrap", random_state=0)
        )
    assert lower == pytest.approx(boot[0], abs=0.02)
    assert upper == pytest.approx(boot[1], abs=0.02)


def test_an_estimated_offset_is_warned_of_once_in_repyabilitys_words(
    offset_fit,
):
    # surpyval warns that the case bootstrap is inconsistent at an offset,
    # and of refits with no finite maximum, from inside RePyability: the
    # draws say both once, in their own words, pointing at the caller, and
    # pass on none of surpyval's.
    model = offset_fit
    refits = refits_of(model)
    _, caught = drawn_with_warnings(
        lambda: one_node(model).sf_uncertainty(
            800.0, {"c": "fit"}, n_draws=200, seed=1
        )
    )
    assert caught and all(w.filename == __file__ for w in caught)
    assert all("'c'" in str(w.message) for w in caught)
    texts = [str(w.message) for w in caught]
    assert not any("case bootstrap" in t for t in texts)
    inconsistent = [t for t in texts if "not a consistent one" in t]
    assert len(inconsistent) == 1
    assert "Bickel and Freedman" in inconsistent[0]
    assert "fixed={'gamma': value}" in inconsistent[0]
    # How many refits put the offset past the data's first failure, 300,
    # from surpyval's refits themselves.
    past = int(np.sum(np.asarray(refits.gamma) > 300.0))
    assert past > 0
    assert (
        f"Here {past} of the {len(refits.models)} refits put the offset "
        "past the data's first failure (300)"
    ) in inconsistent[0]
    # The refits' own counts, as surpyval records them.
    assert refits.no_maximum > 0
    rough = [t for t in texts if "refits of its model" in t]
    assert len(rough) == 1
    assert f"{refits.no_maximum} had no finite maximum" in rough[0]
    assert len(caught) == 2


def test_an_offset_held_fixed_in_the_fit_is_drawn_with_no_warning():
    # Fixed when fitting, as the warning says, the offset is every refit's,
    # so the draws hold it with nothing to warn of.
    lives = np.linspace(200, 1800, 50) + 100
    model = surv.Weibull.fit(lives, offset=True, fixed={"gamma": 250.0})
    drawn, caught = drawn_with_warnings(
        lambda: draw_models(model, "fit", 100, np.random.default_rng(0), "c")
    )
    assert {m.gamma for m in drawn} == {250.0}
    assert len({m.params[0] for m in drawn}) > 1
    assert not caught


def test_an_interval_censored_offset_fit_is_drawn_from_its_refits():
    # surpyval resamples interval-censored data (its case bootstrap): the
    # offset is drawn with the rest, from surpyval's own refits.
    lives = np.linspace(200, 1800, 30) + 100
    xl, xr = lives - 20, lives + 20
    model = surv.Weibull.fit(
        xl=np.r_[lives[:20], xl[20:]],
        xr=np.r_[lives[:20], xr[20:]],
        offset=True,
    )
    drawn, caught = drawn_with_warnings(
        lambda: draw_models(model, "fit", 200, np.random.default_rng(0), "c")
    )
    offsets = {m.gamma for m in drawn}
    assert len(offsets) > 1
    assert offsets <= set(refits_of(model).gamma)
    assert not [w for w in caught if "held" in str(w.message)]
    assert all(w.filename == __file__ for w in caught)


def test_an_offset_fit_surpyval_cannot_resample_holds_its_offset():
    # A fit restored from a dict saved without its data cannot be
    # resampled: the offset is held where it was fitted, and the draws say
    # so, pointing at the caller.
    lives = np.linspace(200, 1800, 30) + 100
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.from_dict(surv.Weibull.fit(lives, offset=True).to_dict())
    with pytest.raises(ValueError, match="needs the data"):
        model.bootstrap(10, random_state=0)
    drawn, caught = drawn_with_warnings(
        lambda: draw_models(model, "fit", 50, np.random.default_rng(0), "c")
    )
    assert {m.gamma for m in drawn} == {model.gamma}
    assert len({m.params[0] for m in drawn}) > 1
    assert len(caught) == 1 and caught[0].filename == __file__
    assert "offset is held where it was" in str(caught[0].message)


def rough_caution(model, label="c"):
    """The draws' one warning of rough refits for ``model``, and
    surpyval's own refits."""
    _, caught = drawn_with_warnings(
        lambda: draw_models(model, "fit", 50, np.random.default_rng(0), label)
    )
    assert all(w.filename == __file__ for w in caught)
    rough = [
        str(w.message)
        for w in caught
        if "refits of its model" in str(w.message)
    ]
    assert len(rough) == 1
    return rough[0], refits_of(model)


def test_refits_that_fail_are_counted_as_left_out():
    # Six lives: some resamples have too few distinct failures to fit, and
    # surpyval leaves them out; the draws say how many, as surpyval counts.
    model = surv.Weibull.fit(
        [567.0, 749.0, 1003.0, 1203.0, 1312.0, 1547.0], offset=True
    )
    text, refits = rough_caution(model)
    assert refits.failed > 0
    assert f"of the {refits.n_boot} refits" in text
    assert f"{refits.failed} failed and are left out" in text
    assert f"{refits.no_maximum} had no finite maximum" in text


def test_refits_at_an_unverified_maximum_are_counted():
    # Zero-inflated, with five units dead on arrival: some refits stop at
    # an unverified maximum, kept; none fails.
    model = surv.Weibull.fit(
        np.r_[np.linspace(200, 1800, 50), [0.0] * 5], offset=True, zi=True
    )
    text, refits = rough_caution(model)
    assert refits.unverified > 0 and refits.failed == 0
    assert f"{refits.unverified} stopped at an unverified maximum" in text
    assert "left out" not in text


def test_an_offset_fit_with_no_finite_maximum_is_refused():
    # Three lives: the likelihood has no finite maximum (surpyval's
    # maximum), so there is no estimate whose uncertainty could be drawn:
    # not from refits, not from the covariance, not by default.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.Weibull.fit([300.0, 700.0, 1500.0], offset=True)
    assert model.maximum == "no finite maximum"
    with pytest.raises(ValueError, match="no finite maximum"):
        draw_models(model, "fit", 10, np.random.default_rng(0), "c")
    assert not is_fit(model)
    with pytest.raises(ValueError, match="no finite maximum"):
        one_node(model).uncertainty_importance(
            500.0, {"c": "fit"}, method="delta"
        )


def test_the_delta_method_says_why_it_holds_an_estimated_offset():
    # The delta method moves the parameters in their covariance, which
    # has no row for the offset: it holds it, and says that (not that
    # surpyval cannot resample), with method='sobol' to draw it.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.Weibull.fit(np.linspace(200, 1800, 30) + 100, offset=True)
    _, caught = drawn_with_warnings(
        lambda: one_node(model).uncertainty_importance(
            500.0, {"c": "fit"}, method="delta"
        )
    )
    assert len(caught) == 1 and caught[0].filename == __file__
    text = str(caught[0].message)
    assert "the delta method moves the parameters" in text
    assert "method='sobol'" in text
    assert "cannot" not in text


class _Unverified:
    """Refits of which 57 stopped at an unverified maximum and none had
    no finite maximum or failed (as surpyval reported for a zero-inflated
    offset fit)."""

    def __init__(self, refits):
        self.models = refits.models
        self.n_boot, self.failed, self.no_estimate = 200, 0, 0
        self.no_maximum, self.unverified = 0, 57


def test_refits_surpyval_finds_rough_for_unverified_maxima_alone(
    offset_fit, monkeypatch
):
    # Whether the refits are rough is surpyval's to say (its warning):
    # with no refit failed or without a maximum, unverified ones past its
    # share are still said again, with their count.
    refits = _Unverified(refits_of(offset_fit))

    def bootstrap(*args, **kwargs):
        warnings.warn(
            "57 of the 200 bootstrap refits did not reach a verified "
            "maximum of the likelihood: 57 at an unverified maximum, kept.",
            UserWarning,
        )
        return refits

    monkeypatch.setattr(offset_fit, "bootstrap", bootstrap)
    _, caught = drawn_with_warnings(
        lambda: draw_models(
            offset_fit, "fit", 5, np.random.default_rng(0), "c"
        )
    )
    texts = [str(w.message) for w in caught]
    assert not any(t.startswith("57 of the 200") for t in texts)
    rough = [t for t in texts if "refits of its model" in t]
    assert len(rough) == 1
    assert "57 stopped at an unverified maximum and are kept" in rough[0]
    assert "no finite maximum" not in rough[0]
    assert "left out" not in rough[0]


class _NoneKept:
    """A bootstrap whose every refit failed."""

    models: list = []
    n_boot, failed, no_estimate, no_maximum, unverified = 200, 200, 180, 0, 0


def test_an_offset_is_held_where_every_refit_fails(monkeypatch):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.Weibull.fit(np.linspace(200, 1800, 30) + 100, offset=True)
    monkeypatch.setattr(
        model, "bootstrap", lambda *args, **kwargs: _NoneKept()
    )
    drawn, caught = drawn_with_warnings(
        lambda: draw_models(model, "fit", 20, np.random.default_rng(0), "c")
    )
    assert {m.gamma for m in drawn} == {model.gamma}
    assert len(caught) == 1 and caught[0].filename == __file__
    text = str(caught[0].message)
    assert "every one of surpyval's 200 refits" in text
    assert "180 on resamples" in text
    assert "cannot refit" not in text


@pytest.mark.parametrize("category", [DeprecationWarning, FutureWarning])
def test_surpyvals_other_warnings_in_its_refits_pass(monkeypatch, category):
    # Only surpyval's cautions about the refits are said again; any other
    # warning from its bootstrap() (a name it is removing, say) passes as
    # it is, so that a filter turning it into an error still sees it.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.Weibull.fit(np.linspace(200, 1800, 30) + 100, offset=True)

    def bootstrap(*args, **kwargs):
        warnings.warn("x will be removed in v9.0", category)
        return _NoneKept()

    monkeypatch.setattr(model, "bootstrap", bootstrap)
    _, caught = drawn_with_warnings(
        lambda: draw_models(model, "fit", 5, np.random.default_rng(0), "c")
    )
    assert [w.category for w in caught].count(category) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error", category)
        with pytest.raises(category, match="will be removed"):
            draw_models(model, "fit", 5, np.random.default_rng(0), "c")


def test_a_mixtures_draws_are_its_fits_with_weights_summing_to_one():
    rng = np.random.default_rng(2)
    x = np.r_[rng.weibull(3, 60) * 10, rng.weibull(3, 60) * 50]
    model = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
    assert is_fit(model)
    drawn = draw_models(model, "fit", 500, np.random.default_rng(0), "c")
    weights = np.array([m.w for m in drawn])
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    assert np.all(weights >= 0) and weights[:, 0].std() > 0
    # The draws' parameters centre on the fit's.
    params = np.array([np.ravel(m.params) for m in drawn])
    np.testing.assert_allclose(
        params.mean(axis=0), np.ravel(model.params), rtol=0.05
    )


# -- nodes of one fit ---------------------------------------------------------


def test_regression_nodes_of_one_fit_share_its_draws():
    # Two pumps at different loads, from one regression fit: drawn once,
    # each at its own covariates. Drawn apart they would lose that the
    # fit's error moves both together.
    model = regression()
    a = RegressionNode(model, covariates=[0.0])
    b = RegressionNode(model, covariates=[1.0])
    rbd = NonRepairableRBD(SERIES, {"a": a, "b": b})
    assert rbd._fitted_uncertainty() == {("a", "b"): "fit"}
    drawn, _ = rbd._uncertain_draws(None, 20, 0)
    for one, other in zip(drawn["a"], drawn["b"]):
        assert one.model is other.model
        assert list(one.covariates) == [0.0]
        assert list(other.covariates) == [1.0]
    together = rbd.sf_uncertainty(5.0, n_draws=20, seed=0)
    expected = [
        float(one.sf(5.0) * other.sf(5.0))
        for one, other in zip(drawn["a"], drawn["b"])
    ]
    np.testing.assert_allclose(together.samples, expected, rtol=1e-12)
    # Given alone, the other node keeps the fit as it is, and is named.
    with pytest.warns(UserWarning, match="hold the same model"):
        rbd.sf_uncertainty(5.0, {"a": "fit"}, n_draws=10, seed=0)


# -- repairable-unit processes ------------------------------------------------


def test_a_fitted_crow_amsaa_life_is_drawn_from_its_fit():
    # Given as a component's life, a Crow-AMSAA fit is minimal repair of a
    # Weibull: each draw is the process at drawn parameters, made that
    # Weibull and minimal repair again. Its scale's standard error is
    # two-thirds of it: drawn on the log scale, no draw is negative, so
    # surpyval refuses none (on its own scale about one in ten was).
    process = crow_amsaa()
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": process,
                "repairability": surv.Exponential.from_params([1.0]),
            }
        },
    )
    assert repairable.fitted(rbd) == {"a": {"reliability": "fit"}}
    inputs, groups = repairable.sources(rbd, None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        drawn, drawn_groups = repairable.draws(rbd, inputs, groups, 30, 0)
    alphas = []
    for i in range(30):
        built = repairable.build(rbd, inputs, drawn, drawn_groups, i)
        spec = built._init_args["components"]["a"]
        process_i = drawn[0]["reliability"][i]
        np.testing.assert_allclose(
            np.ravel(spec["reliability"].params), np.ravel(process_i.params)
        )
        assert spec["repair"] == {"model": "kijima1", "q": 1.0}
        alphas.append(float(np.ravel(process_i.params)[0]))
    assert np.std(alphas) > 0
    result = rbd.point_availability_uncertainty(50.0, n_draws=40, seed=0)
    again = rbd.point_availability_uncertainty(50.0, n_draws=40, seed=0)
    assert result.nominal == pytest.approx(rbd.point_availability(50.0))
    assert result.std > 0
    np.testing.assert_array_equal(result.samples, again.samples)


def test_a_generalised_renewal_life_draws_its_restoration_factor():
    process = generalised_renewal()
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": process,
                "repairability": surv.Exponential.from_params([1.0]),
            }
        },
    )
    inputs, groups = repairable.sources(rbd, None)
    drawn, drawn_groups = repairable.draws(rbd, inputs, groups, 200, 0)
    qs = []
    for i in range(200):
        built = repairable.build(rbd, inputs, drawn, drawn_groups, i)
        repair = built._init_args["components"]["a"]["repair"]
        assert repair["model"] == "kijima1"
        assert repair["q"] == pytest.approx(drawn[0]["reliability"][i].q)
        qs.append(repair["q"])
    # Drawn from the fit's covariance: about its standard error.
    sd = float(np.sqrt(process.covariance()[0, 0]))
    assert np.std(qs) == pytest.approx(sd, rel=0.2)
    assert np.mean(qs) == pytest.approx(process.restoration, abs=0.5 * sd)


def test_parameter_distributions_of_a_process_life_still_vary_its_weibull():
    # Distributions over parameters keep working on the life the process
    # is (a Weibull), as before.
    import scipy.stats as st

    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": crow_amsaa(),
                "repairability": surv.Exponential.from_params([1.0]),
            }
        },
    )
    result = rbd.point_availability_uncertainty(
        50.0,
        {"a": {"reliability": {"alpha": st.uniform(8.0, 4.0)}}},
        n_draws=10,
        seed=0,
    )
    assert result.std > 0


# -- refusals, said plainly ---------------------------------------------------


def test_a_model_without_a_covariance_is_refused_plainly():
    built = regression().with_params(regression().params)
    node = RegressionNode(built, covariates=[0.0])
    assert not is_fit(node)
    with pytest.raises(ValueError, match="covariance.*list of models"):
        one_node(node).sf_uncertainty(5.0, {"c": "fit"}, n_draws=5)


def test_a_joint_prediction_needs_a_surpyval_that_rebuilds_it(monkeypatch):
    # A surpyval before 0.32 has no DynamicPrediction.with_params.
    from repyability.rbd import joint_node
    from repyability.rbd.uncertainty import _redrawable

    fake = object()
    monkeypatch.setattr(joint_node, "is_joint", lambda m: m is fake)
    with pytest.raises(ValueError, match="joint model.*surpyval 0.32"):
        _redrawable(fake, "Node 'c'")


@pytest.mark.parametrize(
    "make",
    [
        crow_amsaa,
        generalised_renewal,
        wiener,
        lambda: RegressionNode(regression(), covariates=[1.0]),
    ],
    ids=["Crow-AMSAA", "generalised renewal", "Wiener", "regression"],
)
def test_each_parameter_is_drawn_on_its_scale(make):
    # The ranges, read from what surpyval refuses: scales, shapes and
    # rates are positive (the log scale); a renewal process's restoration
    # factor is in (0, 1), as a diagram takes it (the logit scale);
    # regression coefficients and a Wiener drift are not bounded. Drawn
    # so, surpyval refuses none of 4,000 draws.
    from repyability.rbd.uncertainty import _redrawable

    fit = make()
    rebuilt = _redrawable(fit, "c")
    expected = {
        "alpha": (0.0, None),
        "beta": (0.0, None),
        "q": (0.0, 1.0),
        "sigma": (0.0, None),
        "mu": (None, None),
        "coef_0": (None, None),
    }
    for name, bounds in zip(rebuilt.names, rebuilt.bounds):
        assert bounds == expected[name], name
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        drawn = draw_models(fit, "fit", 4_000, np.random.default_rng(0), "c")
    assert len(drawn) == 4_000


def test_a_draw_surpyval_still_refuses_is_drawn_again_and_counted():
    # A constraint tying parameters together (as a spline's are) is not a
    # range of one parameter: a draw surpyval refuses is drawn again and
    # counted, and past 2% of the draws "fit" refuses. Here surpyval is
    # made to refuse a coefficient past its estimate plus 3 or 1 standard
    # errors (0.1% and 16% of the draws).
    model = regression()
    node = RegressionNode(model, covariates=[0.0])
    centre = float(model.params[2])
    sd = float(np.sqrt(model.covariance()[2, 2]))
    original = model.with_params

    def refusing(limit):
        def with_params(values):
            if values[2] > centre + limit * sd:
                raise ValueError("refused")
            return original(values)

        return with_params

    model.with_params = refusing(3.0)
    with pytest.warns(UserWarning, match=r"refused \d+ of the 2000"):
        drawn = draw_models(node, "fit", 2_000, np.random.default_rng(0), "c")
    assert len(drawn) == 2_000
    model.with_params = refusing(1.0)
    with pytest.raises(ValueError, match="more than 2%.*list of models"):
        draw_models(node, "fit", 2_000, np.random.default_rng(0), "c")


def test_the_delta_method_varies_a_regressions_parameters():
    # The delta method's variance of the reliability, from the regression's
    # covariance and the derivatives in its parameters, is the variance of
    # the draws, to the curvature over them; with two nodes of one fit, the
    # fit is one input.
    model = regression()
    node = RegressionNode(model, covariates=[0.0])
    rbd = one_node(node)
    parts = rbd.uncertainty_importance(5.0, {"c": "fit"})
    drawn = rbd.sf_uncertainty(5.0, {"c": "fit"}, n_draws=20_000, seed=0)
    assert parts.variance == pytest.approx(drawn.std**2, rel=0.1)
    pair = NonRepairableRBD(
        SERIES,
        {"a": node, "b": RegressionNode(model, covariates=[1.0])},
    )
    shares = pair.uncertainty_importance(5.0)
    assert shares.first_order == {("a", "b"): pytest.approx(1.0)}


def test_a_repairable_diagrams_delta_method_sends_a_process_to_sobol():
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": crow_amsaa(),
                "repairability": surv.Exponential.from_params([1.0]),
            }
        },
    )
    assert (
        "method='sobol' takes them"
        in (rbd.analysis_routes()["uncertainty_importance"].reason)
        or rbd.analysis_routes()["uncertainty_importance"].route == "refused"
    )
    with pytest.raises(ValueError, match="method='sobol'"):
        repairable.delta(
            rbd,
            "point_availability",
            50.0,
            None,
            repairable.sources(rbd, None)[0],
            {},
            1e-4,
        )


# -- seeded and quasi-random draws --------------------------------------------


@pytest.mark.parametrize(
    "make, cautions",
    [
        (lambda: RegressionNode(regression(), covariates=[1.0]), 0),
        (wiener, 0),
        # An estimated offset's draws warn that their band is not a
        # consistent one, and of its rough refits, at every call.
        (
            lambda: surv.Weibull.fit(
                np.linspace(200, 1800, 50) + 100, offset=True
            ),
            2,
        ),
    ],
    ids=["regression", "degradation", "offset"],
)
def test_seeded_draws_repeat_and_sobol_points_draw_them(make, cautions):
    rbd = one_node(make())
    at = (
        400.0
        if not isinstance(rbd.reliabilities["c"], RegressionNode)
        else 5.0
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        one = rbd.sf_uncertainty(at, n_draws=64, seed=3)
        two = rbd.sf_uncertainty(at, n_draws=64, seed=3)
        sobol = rbd.sf_uncertainty(at, n_draws=64, seed=3, sampling="sobol")
        again = rbd.sf_uncertainty(at, n_draws=64, seed=3, sampling="sobol")
    np.testing.assert_array_equal(one.samples, two.samples)
    np.testing.assert_array_equal(sobol.samples, again.samples)
    assert sobol.std > 0
    assert len(caught) == 4 * cautions
    assert all(w.filename == __file__ for w in caught)


# -- a joint model's unit ---------------------------------------------------


def _rebuilds_joint():
    from surpyval.univariate.joint import DynamicPrediction

    return hasattr(DynamicPrediction, "with_params")


needs_joint = pytest.mark.skipif(
    not _rebuilds_joint(),
    reason="surpyval before 0.32 cannot rebuild a joint prediction",
)


@needs_joint
def test_a_joint_unit_is_drawn_from_its_fits_covariance():
    # Each draw is the same pump's prediction from the joint model at
    # drawn parameters; their spread of R(20 h from now) on the scale of
    # surpyval's own Wald band (log of the cumulative hazard) matches
    # the band's: the 90% band from 2,000 draws against surpyval's
    # pred.cb at alpha_ci 0.1, to within 10% of its width.
    from repyability.tests.catalogue import joint_unit

    node = joint_unit()
    drawn = draw_models(node, "fit", 2000, np.random.default_rng(1), "c")
    assert all(isinstance(m, type(node)) for m in drawn)
    assert all(m.age == node.age and m.i == node.i for m in drawn[:5])
    t = node.age + 20.0
    sf = np.array([float(m.prediction.sf(t)) for m in drawn])
    lo, hi = np.quantile(sf, [0.05, 0.95])
    band = node.prediction.cb([t], alpha_ci=0.1)[0]
    width = band[1] - band[0]
    assert abs(lo - band[0]) < 0.1 * width
    assert abs(hi - band[1]) < 0.1 * width
    assert is_fit(node)


@needs_joint
def test_two_units_of_one_joint_fit_share_its_draws():
    # Two pumps of one fitted joint model are drawn together: in each
    # draw both predictions come from the same parameters.
    from repyability import JointNode
    from repyability.tests.catalogue import PUMP, joint_model

    model = joint_model()
    a = JointNode(model, **PUMP)
    b = JointNode(model, Z={"load": 0.0}, markers={0: 1.9, 30: 2.4}, age=30)
    rbd = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")], {"a": a, "b": b}
    )
    result = rbd.sf_uncertainty(10.0, n_draws=40, seed=3)
    assert result.std > 0
    from repyability.rbd.uncertainty import carried

    drawn = draw_models(a, "fit", 5, np.random.default_rng(0), "a")
    others = carried(drawn, a, b)
    for one, other in zip(drawn, others):
        np.testing.assert_array_equal(
            one.prediction.params, other.prediction.params
        )
        assert other.age == 30.0
        assert float(other.prediction.sf(40.0)) == pytest.approx(
            float(b.prediction.with_params(one.prediction.params).sf(40.0)),
            rel=1e-12,
        )


def test_entries_a_joint_fit_holds_get_no_variance():
    # A covariance row of nan (an aliased coefficient, a spread held at 0)
    # becomes a row and column of 0, and a missing value 0, which
    # surpyval's with_params holds at its fitted value anyway.
    from repyability.rbd.uncertainty import _held_at_fit

    nan = np.nan
    cov = np.array([[4.0, 1.0, nan], [1.0, 9.0, nan], [nan, nan, nan]])
    out, params = _held_at_fit(cov, np.array([2.0, 3.0, nan]))
    np.testing.assert_array_equal(
        out, [[4.0, 1.0, 0.0], [1.0, 9.0, 0.0], [0.0, 0.0, 0.0]]
    )
    np.testing.assert_array_equal(params, [2.0, 3.0, 0.0])
