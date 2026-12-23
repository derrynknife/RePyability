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
