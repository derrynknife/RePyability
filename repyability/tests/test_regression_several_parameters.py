"""Regression nodes of models with coefficients on several parameters: a
mixture cure or a promotion time (a share that never fails), a zero
inflation (a share dead on arrival) and a distributional model."""

import numpy as np
import pytest
import surpyval as surv

from repyability import (
    FaultTree,
    Network,
    NonRepairableRBD,
    RegressionNode,
    RepairableRBD,
    covariate_count,
)

Z = np.random.default_rng(0).uniform(0, 1, (80, 2))
X = 1000 * np.random.default_rng(1).weibull(2, 80)
C = np.r_[np.ones(10, int), np.zeros(70, int)]
NEVER = np.r_[np.full(10, 3000.0), X[10:]]
AT_ONCE = np.r_[np.zeros(8), X[8:]]
AT = [0.3, 0.7]

FITS = {
    "cure": lambda: surv.WeibullMixtureCure.fit(NEVER, Z, c=C),
    "cure, one covariate in one part": lambda: surv.MixtureCure(
        surv.Weibull, covariates={"lfp_p": [0]}
    ).fit(NEVER, Z, c=C),
    "promotion time": lambda: surv.WeibullPromotionTimeCure.fit(NEVER, Z, c=C),
    "zero inflated": lambda: surv.WeibullZeroInflated.fit(AT_ONCE, Z),
    "distributional": lambda: surv.WeibullDistributional.fit(X, Z),
}


@pytest.fixture(scope="module", params=FITS)
def fit(request):
    return FITS[request.param]()


def test_the_covariates_are_counted_without_the_data(fit):
    # Two columns of Z, however many coefficients they have.
    assert covariate_count(fit) == 2
    for model in (surv.from_dict(fit.to_dict()), fit.with_params(fit.params)):
        assert covariate_count(model) == 2
        node = RegressionNode(model, covariates=AT)
        assert node.sf(500.0) == pytest.approx(float(fit.sf([500.0], [AT])[0]))
        with pytest.raises(ValueError, match="fitted with 2 covariate"):
            RegressionNode(model, covariates=[1.0, 2.0, 3.0, 4.0])


def test_what_holds_one_is_saved_and_loaded(fit):
    node = RegressionNode(fit, covariates=AT)
    right = float(node.ff(500.0))
    edges = [("s", "a"), ("a", "t")]
    rbd = NonRepairableRBD.from_json(
        NonRepairableRBD(edges, {"a": node}).to_json()
    )
    assert float(rbd.ff(500.0)) == pytest.approx(right)
    network = Network.from_dict(
        Network({"a": ("s", "t", node)}, "s", "t").to_dict()
    )
    assert float(network.ff(500.0)) == pytest.approx(right)
    tree = FaultTree.from_dict(
        FaultTree({"top": ("or", ["a"])}, {"a": node}).to_dict()
    )
    assert float(tree.ff(500.0)) == pytest.approx(right)
    # A component that is replaced takes the regression at its covariates.
    spec = {
        "reliability": fit.at(AT),
        "repairability": surv.Exponential.from_params([0.1]),
    }
    repairable = RepairableRBD(edges, {"a": spec})
    loaded = RepairableRBD.from_json(repairable.to_json())
    assert float(loaded.point_unavailability(500.0)) == pytest.approx(
        float(repairable.point_unavailability(500.0))
    )


def test_a_share_dead_on_arrival_is_in_the_mean_and_the_draws():
    # Each parameter by its link: the scale's coefficients shorten a life.
    model = FITS["zero inflated"]()
    node = RegressionNode(model, covariates=AT)
    numbers = dict(zip(model.parameter_names, model.params))
    odds = np.log(numbers["f0"] / (1 - numbers["f0"]))
    odds += AT @ np.array([numbers["f0_coef_0"], numbers["f0_coef_1"]])
    dead = 1 / (1 + np.exp(-odds))
    by_load = AT @ np.array([numbers[f"alpha_coef_{i}"] for i in (0, 1)])
    scale = numbers["alpha"] * np.exp(-by_load)
    life = surv.Weibull.from_params([scale, numbers["beta"]])
    mean = (1 - dead) * life.mean()
    assert dead > 0.02
    assert node.mean() == pytest.approx(mean, rel=1e-9)
    rbd = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": node})
    assert rbd.mean() == pytest.approx(mean, rel=1e-9)
    np.random.seed(1)
    for lives in (node.random(20_000), rbd.random(20_000, seed=2)):
        error = np.sqrt(dead * (1 - dead) / 20_000)
        assert abs(np.mean(lives == 0.0) - dead) < 4 * error
        error = lives.std() / np.sqrt(20_000)
        assert abs(lives.mean() - mean) < 4 * error


def test_a_share_that_never_fails_is_in_the_mean_and_the_draws():
    node = RegressionNode(FITS["cure"](), covariates=AT)
    never = float(node.sf(1e9))
    assert 0.02 < never < 0.5
    assert node.mean() == np.inf
    np.random.seed(1)
    share = np.mean(np.isinf(node.random(20_000)))
    assert abs(share - never) < 4 * np.sqrt(never * (1 - never) / 20_000)


def test_a_model_with_no_tail_is_still_refused():
    node = RegressionNode(surv.CoxPH.fit(X, Z), covariates=AT)
    for ask in (node.mean, lambda: node.random(3)):
        with pytest.raises(ValueError, match="semiparametric Cox"):
            ask()
