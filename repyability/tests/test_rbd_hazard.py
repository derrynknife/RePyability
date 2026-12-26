"""Tests for the system-level failure density (df), hazard rate (hf) and
cumulative hazard (Hf), validated against closed-form relationships and
surpyval's own distribution functions.
"""

import numpy as np
import pytest
import surpyval as surv

from repyability import BetaFactor, CCFGroup, Network
from repyability.rbd.non_repairable_rbd import NonRepairableRBD

X = np.array([10.0, 50.0, 100.0, 200.0])


def _single_weibull_rbd():
    # s -> 1 -> t; with a single intermediate node the system reliability
    # equals that node's reliability, giving an exact reference.
    return NonRepairableRBD(
        [("s", 1), (1, "t")], {1: surv.Weibull.from_params([100, 2])}
    )


def test_Hf_matches_negative_log_sf():
    rbd = _single_weibull_rbd()
    np.testing.assert_allclose(rbd.Hf(X), -np.log(rbd.sf(X)))


def test_hf_equals_df_over_sf():
    rbd = _single_weibull_rbd()
    np.testing.assert_allclose(rbd.hf(X), rbd.df(X) / rbd.sf(X), rtol=1e-9)


def test_df_matches_node_density_for_single_node():
    rbd = _single_weibull_rbd()
    w = surv.Weibull.from_params([100, 2])
    np.testing.assert_allclose(rbd.df(X), w.df(X), rtol=1e-3)


def test_hf_matches_node_hazard_for_single_node():
    rbd = _single_weibull_rbd()
    w = surv.Weibull.from_params([100, 2])
    np.testing.assert_allclose(rbd.hf(X), w.hf(X), rtol=1e-3)


def test_series_hazard_is_sum_of_node_hazards():
    # For a pure series system the system hazard rate is the sum of the node
    # hazard rates.
    w1 = surv.Weibull.from_params([100, 2])
    w2 = surv.Weibull.from_params([50, 1.5])
    rbd = NonRepairableRBD([("s", 1), (1, 2), (2, "t")], {1: w1, 2: w2})
    np.testing.assert_allclose(rbd.hf(X), w1.hf(X) + w2.hf(X), rtol=1e-3)


def test_density_is_nonnegative():
    rbd = _single_weibull_rbd()
    assert np.all(rbd.df(X) >= 0.0)


OFFSET = surv.Exponential.from_params([0.01], gamma=100.0)
DEAD_TOO = surv.Exponential.from_params([0.01], gamma=100.0, f0=0.1)


@pytest.mark.parametrize("life, share", [(OFFSET, 1.0), (DEAD_TOO, 0.9)])
def test_density_from_the_time_a_life_starts_at(life, share):
    # Nothing fails before 100 h, and then at 0.01 an hour: the density at
    # 100 h is the one just after it (a difference across it gave half), and
    # is 0 just before.
    chain = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": life})
    systems = [
        chain,
        NonRepairableRBD([("s", "x"), ("x", "t")], {"x": chain}),
        Network({"a": ("s", "t", life)}, "s", "t"),
    ]
    for system in systems:
        assert system.df(100.0) == pytest.approx(0.01 * share, rel=1e-5)
        assert system.hf(100.0) == pytest.approx(0.01, rel=1e-5)
        near = [99.99999, 100.00001, 150.0]
        right = [0.0, 0.01, 0.01 * np.exp(-0.5)]
        assert system.df(near) == pytest.approx(
            np.array(right) * share, rel=1e-5
        )


def test_density_soon_after_a_life_with_an_infinite_one_starts():
    life = surv.Weibull.from_params([1000.0, 0.4], gamma=100.0)
    rbd = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": life})
    since = np.array([1e-5, 1e-3, 1.0])
    z = (((100 + since) - 100) / 1000.0) ** 0.4
    right = 0.4 * z / ((100 + since) - 100) * np.exp(-z)
    assert rbd.df(100 + since) == pytest.approx(right, rel=1e-4)


def test_density_of_a_common_cause_group_from_the_start_of_its_lives():
    # Two in series that share a tenth of their failures: they fail at
    # (2 - 0.1) times the rate, from 100 h on.
    rbd = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {"a": OFFSET, "b": OFFSET},
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1, basis="rate"))],
    )
    assert rbd.df(100.0) == pytest.approx(0.019, rel=1e-5)
    found = rbd.reliability_rate(100.0).node_rate[("a", "b")]
    assert found == pytest.approx(-0.019, rel=1e-5)
