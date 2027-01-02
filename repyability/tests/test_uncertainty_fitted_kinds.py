"""``"fit"`` uncertainty for every fitted kind of block, not only a plain
distribution: a regression node, a degradation process, a mixture, an
offset fit and the fitted repairable-unit processes (Crow-AMSAA, a
generalised renewal process). Each is drawn from its fit's covariance
and rebuilt by surpyval's ``with_params`` (an offset fit, from surpyval's
refits to resampled data), so its band is checked against surpyval's
own where surpyval gives one, and its draws against what they must be.
"""

import re
import warnings

import numpy as np
import pytest
import surpyval as surv

from repyability import (
    FaultTree,
    Network,
    NonRepairableRBD,
    RegressionNode,
    RepairableRBD,
)
from repyability.rbd import _repairable_uncertainty as repairable
from repyability.rbd.uncertainty import _redrawable, draw_models, is_fit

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


@pytest.fixture(scope="module")
def zero_inflated_fit():
    """A zero-inflated Weibull fitted with an offset to 50 lives and five
    units dead on arrival (surpyval keeps its refits on it)."""
    return surv.Weibull.fit(
        np.r_[np.linspace(200, 1800, 50), [0.0] * 5], offset=True, zi=True
    )


def test_refits_short_of_a_maximum_are_counted(zero_inflated_fit):
    # Zero-inflated, with five units dead on arrival: some refits have no
    # finite maximum, and none fails. surpyval 0.34 calls three of them
    # unverified; 0.35 sees that their likelihood grows without limit as
    # the offset nears the first failure.
    text, refits = rough_caution(zero_inflated_fit)
    assert refits.no_maximum > 0 and refits.failed == 0
    assert refits.no_maximum + refits.unverified == 9
    assert f"{refits.no_maximum} had no finite maximum" in text
    said = f"{refits.unverified} stopped at an unverified maximum" in text
    assert said == (refits.unverified > 0)
    assert "left out" not in text


#: surpyval's count of refits with the offset past the data's first
#: failure, in its own caution (read from its text: no attribute has it).
SURPYVALS_PAST = re.compile(
    r"([0-9]+) of the ([0-9]+) refits put the offset beyond the data's "
    r"first failure \(([^)]+)\)"
)
OURS_PAST = re.compile(
    r"Here ([0-9]+) of the ([0-9]+) refits put the offset past the data's "
    r"first failure \(([^)]+)\)"
)


def past_the_first_failure(model):
    """surpyval's count of refits past the first failure (from its own
    bootstrap's caution), and the draws' (from theirs)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.bootstrap(200, random_state=0)
    theirs = [SURPYVALS_PAST.search(str(w.message)) for w in caught]
    _, said = drawn_with_warnings(
        lambda: draw_models(model, "fit", 5, np.random.default_rng(0), "c")
    )
    ours = [OURS_PAST.search(str(w.message)) for w in said]
    (theirs,) = [m.groups() for m in theirs if m]
    (ours,) = [m.groups() for m in ours if m]
    return theirs, ours


def test_the_first_failure_of_a_zero_inflated_fit_leaves_out_the_dead(
    zero_inflated_fit,
):
    # The units dead on arrival (at 0) are the zero-inflated share, not
    # failures of the life: the first failure is 200, as surpyval has it.
    theirs, ours = past_the_first_failure(zero_inflated_fit)
    assert ours == theirs
    assert ours[2] == "200" and int(ours[0]) > 0


def test_the_first_failure_of_an_interval_is_its_upper_end():
    # The first failure is known only to lie in (300, 350]: an offset up
    # to 350 is possible, so the count is of refits past 350, as
    # surpyval's.
    lives = np.linspace(400, 2000, 29)
    model = surv.Weibull.fit(
        xl=np.r_[300.0, lives], xr=np.r_[350.0, lives], offset=True
    )
    theirs, ours = past_the_first_failure(model)
    assert ours == theirs
    assert ours[2] == "350" and int(ours[0]) > 0


def lives_with_no_finite_maximum(seed=0):
    """A Weibull of shape 0.8 fitted with an offset to 20 lives drawn at a
    shape of 1.5: its likelihood has no finite maximum (the offset at the
    first life, whose density is then without bound). From 0.37 surpyval
    refuses such a fit where the shape is fitted too, and fits this one."""
    x = np.random.default_rng(seed).weibull(1.5, 20) * 1000 + 200
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return surv.Weibull.fit(x, offset=True, fixed={"beta": 0.8})


def test_an_offset_fit_with_no_finite_maximum_is_drawn_with_a_warning():
    # Its parameters are where the fit's search stopped, not an estimate:
    # it is drawn all the same, from its refits, and the draws say so in
    # their own words, once, from the caller's line.
    model = lives_with_no_finite_maximum()
    assert model.maximum == "no finite maximum"
    assert is_fit(model)
    drawn, caught = drawn_with_warnings(
        lambda: draw_models(model, "fit", 50, np.random.default_rng(0), "c")
    )
    assert len({m.gamma for m in drawn}) > 1
    assert all(w.filename == __file__ for w in caught)
    texts = [str(w.message) for w in caught]
    said = [t for t in texts if "not the uncertainty of an estimate" in t]
    assert len(said) == 1 and "no finite maximum" in said[0]
    assert said[0].startswith("c: fitted with an offset")
    assert "fixed={'gamma': value}" in said[0]
    assert "distributions over the parameters, or a list of models" in said[0]
    assert not any(t.startswith("This model") for t in texts)


def test_a_default_band_keeps_an_offset_fit_with_no_finite_maximum():
    # In series with an ordinary fit, the default band draws both: wider
    # than the ordinary fit's alone, with the warning.
    a = lives_with_no_finite_maximum()
    b = surv.Weibull.fit(np.linspace(200, 1800, 50))
    rbd = NonRepairableRBD(SERIES, {"a": a, "b": b})
    both, caught = drawn_with_warnings(
        lambda: rbd.sf_uncertainty(500.0, n_draws=400, seed=1)
    )
    alone, _ = drawn_with_warnings(
        lambda: rbd.sf_uncertainty(500.0, {"b": "fit"}, n_draws=400, seed=1)
    )
    assert any(
        "not the uncertainty of an estimate" in str(w.message) for w in caught
    )
    lower, upper = both.interval(0.9)
    low, high = alone.interval(0.9)
    assert upper - lower > 2 * (high - low)


def test_offset_fits_with_no_finite_maximum_are_named_in_one_warning():
    # Two such fits in series with an ordinary one: one warning a call,
    # naming both and counting them, by default and by the delta method.
    rbd = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "c"), ("c", "t")],
        {
            "a": lives_with_no_finite_maximum(0),
            "b": surv.Weibull.fit(np.linspace(200, 1800, 50)),
            "c": lives_with_no_finite_maximum(3),
        },
    )
    for call in (
        lambda: rbd.sf_uncertainty(500.0, n_draws=100, seed=1),
        lambda: rbd.sf_uncertainty(
            500.0, n_draws=64, seed=1, sampling="sobol"
        ),
        lambda: rbd.uncertainty_importance(500.0, method="delta"),
    ):
        _, caught = drawn_with_warnings(call)
        said = [
            str(w.message)
            for w in caught
            if "not the uncertainty of an estimate" in str(w.message)
        ]
        assert len(said) == 1
        assert said[0].startswith("2 models (Node 'a'; Node 'c'): ")
        assert all(w.filename == __file__ for w in caught)


def test_the_other_ways_named_draw_an_offset_fit_with_no_finite_maximum():
    # What the warning offers instead: the offset fixed in the fit, or the
    # node's uncertainty given as distributions or a list of models.
    import scipy.stats as st

    x = np.random.default_rng(0).weibull(1.5, 20) * 1000 + 200
    model = lives_with_no_finite_maximum(0)
    fixed = surv.Weibull.fit(x, offset=True, fixed={"gamma": 150.0})
    assert fixed.maximum != "no finite maximum"
    for node, spec in (
        (fixed, "fit"),
        (model, {"beta": st.uniform(0.8, 0.6)}),
        (
            model,
            [
                surv.Weibull.from_params([900.0, 1.2], gamma=200.0),
                surv.Weibull.from_params([1000.0, 1.5], gamma=150.0),
            ],
        ),
    ):
        result, caught = drawn_with_warnings(
            lambda: one_node(node).sf_uncertainty(
                500.0, {"c": spec}, n_draws=50, seed=0
            )
        )
        assert result.std > 0
        assert not [
            w
            for w in caught
            if "not the uncertainty of an estimate" in str(w.message)
        ]


@pytest.mark.parametrize("maximum", ["no finite maximum", "unverified"])
def test_a_fit_not_at_a_maximum_is_said_once_naming_its_component(maximum):
    # From 0.36, surpyval's covariance() cautions of a fit that is not at a
    # maximum of its likelihood, from the line that asked for it, which is
    # this package's: the draws and the delta method say it as their own,
    # once, from the caller's line; whether the fit can be drawn is asked
    # without a word. (The caution is given here too, for a surpyval that
    # gives none.)
    model = surv.Weibull.fit(np.linspace(200, 1800, 50))
    model.maximum = maximum
    given = model.covariance

    def covariance():
        warnings.warn(
            "This Weibull fit is not at a maximum (model.maximum is "
            f"{maximum!r}): the covariance is the inverse of the curvature "
            "there.",
            UserWarning,
        )
        return given()

    model.covariance = covariance
    assert drawn_with_warnings(lambda: is_fit(model)) == (True, [])
    rbd = one_node(model)
    for call in (
        lambda: rbd.sf_uncertainty(500.0, n_draws=20, seed=1),
        lambda: rbd.uncertainty_importance(500.0, method="delta"),
    ):
        _, caught = drawn_with_warnings(call)
        assert [w.filename for w in caught] == [__file__]
        text = str(caught[0].message)
        assert text.startswith("Node 'c': the fit is not at a maximum")
        assert repr(maximum) in text and "a list of models" in text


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
    # With no refit failed or without a maximum, unverified ones past 2%
    # of them (where surpyval warns) are still said, with their count.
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


@pytest.mark.parametrize("unverified, said", [(4, False), (5, True)])
def test_unverified_maxima_are_said_past_2_percent_of_the_refits(
    offset_fit, monkeypatch, unverified, said
):
    # UNVERIFIED_SHARE: of 200 refits, 4 at an unverified maximum (2%)
    # are not said, 5 are.
    refits = _Unverified(refits_of(offset_fit))
    refits.unverified = unverified
    monkeypatch.setattr(offset_fit, "bootstrap", lambda *a, **k: refits)
    _, caught = drawn_with_warnings(
        lambda: draw_models(
            offset_fit, "fit", 5, np.random.default_rng(0), "c"
        )
    )
    rough = [
        str(w.message)
        for w in caught
        if "refits of its model" in str(w.message)
    ]
    assert len(rough) == int(said)
    if said:
        assert f"{unverified} stopped at an unverified maximum" in rough[0]


def test_a_call_that_fails_mid_draw_leaves_no_call_under_way(monkeypatch):
    # The first node's fit, with no finite maximum, is noted for the
    # call's one warning; the second's draws then fail. The call is over:
    # nothing is left gathering, and the next call warns of its own fit,
    # alone.
    from repyability.rbd import uncertainty

    rbd = NonRepairableRBD(
        SERIES,
        {
            "a": lives_with_no_finite_maximum(0),
            "b": surv.Weibull.fit(np.linspace(200, 1800, 50)),
        },
    )

    draws = uncertainty._covariance_draws

    def fail(model, n, *args, **kwargs):
        if n > 0:  # not the check that a model can be drawn (n = 0)
            raise RuntimeError("a draw failed")
        return draws(model, n, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(uncertainty, "_covariance_draws", fail)
        with pytest.raises(RuntimeError, match="a draw failed"):
            drawn_with_warnings(
                lambda: rbd.sf_uncertainty(500.0, n_draws=10, seed=1)
            )
    assert uncertainty._NO_ESTIMATE.get() is None
    _, caught = drawn_with_warnings(
        lambda: one_node(lives_with_no_finite_maximum(3)).sf_uncertainty(
            500.0, n_draws=10, seed=1
        )
    )
    said = [
        str(w.message)
        for w in caught
        if "not the uncertainty of an estimate" in str(w.message)
    ]
    assert len(said) == 1 and said[0].startswith("Node 'c': ")


class _NoneKept:
    """A bootstrap whose every refit failed, ``no_estimate`` of them on
    resamples whose likelihood has no maximum at all."""

    models: list = []
    n_boot, failed, no_maximum, unverified = 200, 200, 0, 0

    def __init__(self, no_estimate=180):
        self.no_estimate = no_estimate


@pytest.mark.parametrize("no_estimate", [180, 0])
def test_an_offset_is_held_where_every_refit_fails(monkeypatch, no_estimate):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.Weibull.fit(np.linspace(200, 1800, 30) + 100, offset=True)
    monkeypatch.setattr(
        model, "bootstrap", lambda *args, **kwargs: _NoneKept(no_estimate)
    )
    drawn, caught = drawn_with_warnings(
        lambda: draw_models(model, "fit", 20, np.random.default_rng(0), "c")
    )
    assert {m.gamma for m in drawn} == {model.gamma}
    assert len(caught) == 1 and caught[0].filename == __file__
    text = str(caught[0].message)
    assert "every one of surpyval's 200 refits" in text
    if no_estimate:
        assert "180 on resamples" in text
    else:
        assert "failed, so the offset is held" in text
        assert "on resamples" not in text
    assert "cannot refit" not in text


class _LeftOutWarning(UserWarning):
    """A stand-in for the subclass of UserWarning surpyval's bootstrap
    warns of its refits with."""


class _LeftOut:
    """Refits of which three failed for a reason of their own and were
    left out, none without a maximum or unverified."""

    def __init__(self, refits):
        self.models = refits.models[:197]
        self.n_boot, self.failed, self.no_estimate = 200, 3, 0
        self.no_maximum, self.unverified = 0, 0


def test_refits_left_out_for_another_reason_are_counted(
    offset_fit, monkeypatch
):
    # surpyval says a few refits that failed (2% or fewer) in a warning of
    # its own wording; the draws count them all the same, from the refits'
    # counts, and pass surpyval's on no more than its other cautions.
    refits = _LeftOut(refits_of(offset_fit))

    def bootstrap(*args, **kwargs):
        warnings.warn(
            _LeftOutWarning(
                "3 of the 200 bootstrap refits failed and were left out "
                "(LinAlgError: 3), so the refits' spread are from the other "
                "197. The data barely determine the estimate: their spread "
                "is a rough guide to its uncertainty."
            )
        )
        return refits

    monkeypatch.setattr(offset_fit, "bootstrap", bootstrap)
    _, caught = drawn_with_warnings(
        lambda: draw_models(
            offset_fit, "fit", 5, np.random.default_rng(0), "c"
        )
    )
    texts = [str(w.message) for w in caught]
    assert not any(t.startswith("3 of the 200") for t in texts)
    rough = [t for t in texts if "refits of its model" in t]
    assert len(rough) == 1
    assert "3 failed and are left out" in rough[0]
    assert "no finite maximum" not in rough[0]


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
    node = RegressionNode(regression(), covariates=[0.0])
    model = node.model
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


# -- a parameter that the fit put at the end of its range ---------------------


def with_a_share(share):
    """A Weibull fitted to 40 failures with a share that never fails
    (``lfp_p``) or is dead on arrival (``f0``), and the fit without it.
    Every unit failed and none at 0, so the share is at the end of its
    range."""
    x = 100 * np.random.default_rng(1).weibull(2, 40)
    fit = surv.Weibull.fit(x, lfp=share == "lfp_p", zi=share == "f0")
    assert getattr(fit, share) in (0.0, 1.0)
    return fit, surv.Weibull.fit(x)


def said_held(caught):
    """The warnings that a parameter is held at its end, all from here."""
    said = [w for w in caught if "at the end of its range" in str(w.message)]
    assert all(w.filename == __file__ for w in said)
    return [str(w.message) for w in said]


@pytest.mark.parametrize(
    "share, end, others, option",
    [
        ("lfp_p", 1.0, "some units may never fail", "lfp=True"),
        ("f0", 0.0, "some units may be dead on arrival", "zi=True"),
    ],
)
def test_a_share_at_its_end_is_held_and_the_life_drawn(
    share, end, others, option
):
    # surpyval's covariance gives the share no spread and the life's
    # parameters the plain fit's, so the draws are the plain fit's.
    fit, plain = with_a_share(share)
    drawn, caught = drawn_with_warnings(
        lambda: draw_models(fit, "fit", 200, np.random.default_rng(0), "c")
    )
    of_plain = draw_models(plain, "fit", 200, np.random.default_rng(0), "c")
    assert {float(getattr(m, share)) for m in drawn} == {end}
    np.testing.assert_allclose(
        [m.params for m in drawn], [m.params for m in of_plain], rtol=1e-6
    )
    (said,) = said_held(caught)
    assert said.startswith(f"c: its fit puts {share} at the end of its range")
    assert others in said and option in said


def series(a, b):
    return NonRepairableRBD(SERIES, {"a": a, "b": b})


def repaired(a, b):
    repair = surv.Exponential.from_params([0.1])
    return RepairableRBD(
        SERIES,
        {
            node: {"reliability": life, "repairability": repair}
            for node, life in {"a": a, "b": b}.items()
        },
    )


def linked(a, b):
    links = {"a": ("s", "m", a), "b": ("m", "t", b)}
    return Network(links, source="s", target="t")


def either(a, b):
    return FaultTree({"top": ("or", ["a", "b"])}, {"a": a, "b": b})


SPREADS = {
    "a diagram": lambda a, b: (
        series(a, b).sf_uncertainty(60, n_draws=50, seed=0).samples
    ),
    "a repaired diagram": lambda a, b: (
        repaired(a, b)
        .mean_availability_uncertainty(n_draws=20, seed=0)
        .samples
    ),
    "a network": lambda a, b: (
        linked(a, b).sf_uncertainty(60, n_draws=50, seed=0).samples
    ),
    "a fault tree": lambda a, b: (
        either(a, b)
        .top_event_probability_uncertainty(60, n_draws=50, seed=0)
        .samples
    ),
    "the delta method": lambda a, b: [
        *series(a, b)
        .uncertainty_importance(60, method="delta")
        .first_order.values()
    ],
    "a repaired diagram's delta method": lambda a, b: [
        *repaired(a, b)
        .uncertainty_importance(method="delta")
        .first_order.values()
    ],
}


@pytest.mark.parametrize("spread", SPREADS.values(), ids=SPREADS)
def test_the_default_takes_in_a_fit_whose_share_is_at_its_end(spread):
    # Left out without a word (the share on the edge of its range), the
    # band was the other part's alone, and too narrow.
    fit, plain = with_a_share("lfp_p")
    other = surv.Weibull.fit(np.linspace(20, 180, 30))
    drawn, caught = drawn_with_warnings(lambda: spread(fit, other))
    np.testing.assert_allclose(drawn, spread(plain, other), rtol=1e-6)
    assert len(said_held(caught)) == 1


def test_a_repair_factor_at_its_end_is_held():
    # Repairs that leave each unit as new: the fit puts the restoration
    # factor at 0, surpyval gives it no variance (nan), and the rest is
    # the Weibull fit of the times between failures.
    rng = np.random.default_rng(1)
    x, i, c, gaps = [], [], [], []
    for unit in range(4):
        t = 0.0
        while t < 400:
            gap = 100 * rng.weibull(2)
            gaps.append(min(gap, 400 - t))
            t += gap
            x.append(min(t, 400))
            i.append(unit)
            c.append(int(t > 400))
    fit = surv.GeneralizedRenewal.fit(x, i=i, c=c, kijima="i")
    renewals = surv.Weibull.fit(gaps, c=c)
    rebuilt, caught = drawn_with_warnings(lambda: _redrawable(fit, "c"))
    assert rebuilt.names[0] == "q" and rebuilt.params[0] < 1e-9
    np.testing.assert_array_equal(rebuilt.covariance[0], 0.0)
    np.testing.assert_array_equal(rebuilt.covariance[:, 0], 0.0)
    np.testing.assert_allclose(
        rebuilt.covariance[1:, 1:], renewals.covariance(), rtol=1e-4
    )
    (said,) = said_held(caught)
    assert said.startswith("c: its fit puts q at the end of its range")
    drawn = draw_models(fit, "fit", 50, np.random.default_rng(0), "c")
    assert {m.params[0] for m in drawn} == {fit.params[0]}


def without_its_covariance():
    """A likelihood fit restored from a dict saved without its covariance:
    "fit" cannot draw it."""
    saved = surv.Weibull.fit(np.linspace(20, 180, 30)).to_dict()
    return surv.from_dict(
        {k: v for k, v in saved.items() if k not in ("covariance", "hess_inv")}
    )


@pytest.mark.parametrize("spread", SPREADS.values(), ids=SPREADS)
def test_a_fit_the_default_leaves_out_is_named(spread):
    # It has no covariance to draw it from, so the band is the other
    # part's alone, as with a model given by its parameters: said, where
    # a model that no likelihood fit made is not.
    a = without_its_covariance()
    given = surv.Weibull.from_params(a.params)
    other = surv.Weibull.fit(np.linspace(30, 300, 30))
    drawn, caught = drawn_with_warnings(lambda: spread(a, other))
    np.testing.assert_allclose(drawn, spread(given, other), rtol=1e-12)
    (said,) = [str(w.message) for w in caught]
    assert "'a'" in said and "covariance" in said
    assert said.endswith("it makes the band drawn by default too narrow.")
    assert caught[0].filename == __file__
    _, caught = drawn_with_warnings(lambda: spread(given, other))
    assert not caught


def test_an_offset_fit_needs_no_covariance(offset_fit, monkeypatch):
    # Its draws are refits to resampled data (10 here, to be quick). From
    # surpyval 0.36 an offset fit that stopped at no maximum has no
    # covariance; here, one saved with its data and without it.
    from repyability.rbd import uncertainty

    monkeypatch.setattr(uncertainty, "BOOTSTRAP_REFITS", 10)
    saved = offset_fit.to_dict(with_data=True)
    bare = surv.from_dict(
        {k: v for k, v in saved.items() if k not in ("covariance", "hess_inv")}
    )
    with pytest.raises(ValueError):
        bare.covariance()
    assert is_fit(bare)
    other = surv.Weibull.fit(np.linspace(30, 300, 30))
    for name, spread in SPREADS.items():
        if "delta" in name:
            # It needs a covariance, and says what to ask for instead.
            with pytest.raises(ValueError, match="'sobol' draws the offset"):
                spread(bare, other)
            continue
        drawn, caught = drawn_with_warnings(lambda: spread(bare, other))
        whole, _ = drawn_with_warnings(lambda: spread(offset_fit, other))
        np.testing.assert_allclose(drawn, whole)
        assert not any("covariance" in str(w.message) for w in caught)


def test_an_offset_fit_whose_every_refit_fails_is_left_out(monkeypatch):
    # Three failures, as many as the fit has parameters, and no covariance.
    # (10 refits, to be quick.)
    from repyability.rbd import uncertainty

    monkeypatch.setattr(uncertainty, "BOOTSTRAP_REFITS", 10)
    bare = surv.Gamma.fit([100.0, 200.0, 300.0], offset=True)
    with pytest.raises(ValueError):
        bare.covariance()
    given = surv.Gamma.from_params(bare.params, gamma=bare.gamma)
    other = surv.Weibull.fit(np.linspace(30, 300, 30))
    # (Its shape, near 0, gives a repaired diagram no long run to compare.)
    for name in ("a diagram", "a network", "a fault tree", "the delta method"):
        spread = SPREADS[name]
        drawn, caught = drawn_with_warnings(lambda: spread(bare, other))
        assert np.all(np.isfinite(drawn))
        np.testing.assert_allclose(drawn, spread(given, other), rtol=1e-12)
        (said,) = [str(w.message) for w in caught]
        assert "'a'" in said and "stopped at no maximum" in said
        assert said.endswith("it makes the band drawn by default too narrow.")
    # By name, it is refused.
    with pytest.raises(ValueError, match="which this model does not have"):
        draw_models(bare, "fit", 5, np.random.default_rng(0), "c")


@pytest.mark.parametrize("how", ["MSE", "MPS", "MOM", "MPP"])
def test_a_fit_made_another_way_is_left_out_and_said(how):
    # Fitted to data all the same: the band has none of its uncertainty.
    x = np.linspace(30, 300, 30)
    fitted, other = surv.Weibull.fit(x, how=how), surv.Weibull.fit(x)
    given = surv.Weibull.from_params(fitted.params)
    for spread in SPREADS.values():
        drawn, caught = drawn_with_warnings(lambda: spread(fitted, other))
        whole, none = drawn_with_warnings(lambda: spread(given, other))
        np.testing.assert_allclose(drawn, whole, rtol=1e-12)
        assert none == []
        (said,) = [str(w.message) for w in caught]
        assert "'a'" in said and f"fitted another way, {how!r}" in said
        assert "Fit it by maximum likelihood (how='MLE')" in said
        assert said.endswith("it makes the band drawn by default too narrow.")


def left_out(fitted, given, *words):
    """Check that the band drawn by default leaves ``fitted`` out, as it
    would ``given``, the same life from its parameters, and that one warning,
    from here, says so with ``words``; and that by name it is refused."""
    other = surv.Weibull.fit(np.linspace(30, 300, 30))
    for name, spread in SPREADS.items():
        if "repaired" in name and isinstance(fitted, RegressionNode):
            continue  # (Such a diagram takes no RegressionNode.)
        drawn, caught = drawn_with_warnings(lambda: spread(fitted, other))
        whole, none = drawn_with_warnings(lambda: spread(given, other))
        np.testing.assert_allclose(drawn, whole, rtol=1e-9)
        assert none == []
        (said,) = [str(w.message) for w in caught]
        assert caught[0].filename == __file__
        for word in ("'a'", *words, "drawn by default too narrow."):
            assert word in said, said
    with pytest.raises(ValueError, match=re.escape(words[0])):
        draw_models(fitted, "fit", 5, np.random.default_rng(0), "c")


def at(model, covariates, scale):
    """A Weibull regression's life at ``covariates``, and the same one from
    its parameters, its scale given."""
    life = surv.Weibull.from_params([scale, model.params[1]])
    node = RegressionNode(model, covariates)
    np.testing.assert_allclose(node.sf([20.0]), life.sf([20.0]), rtol=1e-9)
    return node, life


@pytest.mark.parametrize("how", ["MPS", "MOM"])
def test_a_regression_fitted_another_way_is_left_out_and_said(how):
    # surpyval 0.37 fits a regression by these too, with no covariance.
    full = regression()
    data = full.data
    model = surv.WeibullPH.fit(x=data.x, Z=data.Z, how=how)
    alpha, beta, b = model.params
    left_out(
        *at(model, [1.0], alpha * np.exp(-b / beta)),
        f"fitted another way, {how!r}",
        "how='MLE'",
    )


#: Ten lives, of which one alone is in the second group.
TEN = np.array([10.0, 20, 35, 50, 80, 15, 42, 61, 33, 28])
GROUPS = np.array([[1.0, 0]] * 5 + [[0, 0]] * 4 + [[0, 1]])


def test_a_coefficient_that_one_weighted_unit_fixes_is_not_held():
    # From 0.37 surpyval gives such a coefficient no standard error (nan),
    # where 0.36 gave one far too small. It is at no end of its range: held
    # where it is, as a share at its end is, the band would say that it is
    # known.
    model = surv.WeibullPH.fit(TEN, GROUPS, w=[1.0, 2, 1, 1, 3, 1, 1, 2, 1, 1])
    with pytest.warns(UserWarning, match="no standard error"):
        assert np.isnan(model.covariance()[3, 3])
    alpha, beta, _, b = model.params
    left_out(
        *at(model, [0.0, 1.0], alpha * np.exp(-b / beta)),
        "fitted with weights (w)",
        "too few units",
    )


def test_a_fit_of_too_few_weighted_units_is_left_out_and_said():
    # As many units as parameters: how they differ tells no spread.
    fitted = surv.Weibull.fit([10.0, 20.0], w=[1.0, 2.0])
    words = "fitted with weights (w)", "too few units"
    left_out(fitted, surv.Weibull.from_params(fitted.params), *words)
    model = surv.WeibullPH.fit(TEN[3:6], GROUPS[3:6, :1], w=[1.0, 2.0, 1.0])
    with pytest.raises(ValueError, match="too few units"):
        draw_models(
            RegressionNode(model, [1.0]),
            "fit",
            5,
            np.random.default_rng(0),
            "c",
        )


def test_a_covariate_that_the_others_determine_is_named():
    # Its coefficient has no value, and so no spread: it is at no end of its
    # range, which is what was said of it.
    both = np.c_[GROUPS[:, 0], 2 * GROUPS[:, 0]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.WeibullPH.fit(TEN, both)
    assert np.isnan(model.params[3])
    with pytest.raises(ValueError, match="with nothing of coef_1"):
        draw_models(
            RegressionNode(model, [1.0, 2.0]),
            "fit",
            5,
            np.random.default_rng(0),
            "c",
        )


def test_a_fit_left_out_is_named_once_for_all_that_hold_it():
    held = without_its_covariance()
    other = surv.Weibull.fit(np.linspace(30, 300, 30))
    repair = surv.Exponential.from_params([0.1])
    edges = [("s", "a"), ("a", "b"), ("b", "c"), ("c", "t")]
    lives = {"a": held, "b": held, "c": other}
    specs = {
        node: {"reliability": life, "repairability": repair}
        for node, life in lives.items()
    }
    ask = {"n_draws": 5, "seed": 0}
    for named, run in (
        (
            "Nodes ['a', 'b']: ",
            lambda: NonRepairableRBD(edges, lives).sf_uncertainty(60, **ask),
        ),
        (
            "The reliability of nodes ['a', 'b']: ",
            lambda: RepairableRBD(edges, specs).mean_availability_uncertainty(
                **ask
            ),
        ),
    ):
        _, caught = drawn_with_warnings(run)
        (said,) = [str(w.message) for w in caught]
        assert said.startswith(named)


def test_a_report_does_not_warn_of_what_the_default_leaves_out():
    a, b = without_its_covariance(), surv.Weibull.fit(np.linspace(30, 300, 30))
    for diagram in (series(a, b), repaired(a, b), linked(a, b), either(a, b)):
        _, caught = drawn_with_warnings(diagram.analysis_routes)
        assert not caught


def test_a_covariance_of_nothing_but_nan_is_still_refused(monkeypatch):
    # Held, every parameter would give a band of no width.
    fit = crow_amsaa()
    monkeypatch.setattr(
        fit, "covariance", lambda: np.full((2, 2), np.nan), raising=False
    )
    assert not is_fit(fit)
    with pytest.raises(ValueError, match="not a finite 2 x 2 matrix"):
        draw_models(fit, "fit", 5, np.random.default_rng(0), "c")
