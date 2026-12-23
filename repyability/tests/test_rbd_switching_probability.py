"""
Tests imperfect switching for cold-standby nodes.

The key checks use the closed form for a single switch between two Exp(1)
components with switch probability p:

    S(t) = (1 - p) e^-t + p * Erlang(2,1).sf(t) = e^-t (1 + p t)

and the corresponding mean for three Exp(1) components, E[T] = 1 + p + p^2.
"""

import numpy as np
import pytest
from surpyval import Exponential

from repyability.rbd._dependent_lifetimes import InTurnSurvival
from repyability.rbd.repeated_standby_node import RepeatedStandbyNode
from repyability.rbd.standby_node import StandbyModel

TOL = dict(rel=1e-2, abs=1e-4)
EXP = Exponential.from_params([1])


def test_single_switch_closed_form():
    t = np.array([0.5, 1, 3, 6])
    for p in [0.0, 0.3, 0.7, 1.0]:
        life = InTurnSurvival([EXP, EXP], [p])
        np.testing.assert_allclose(
            life.sf(t), np.exp(-t) * (1 + p * t), rtol=1e-5
        )


def test_perfect_switching_matches_default():
    a = InTurnSurvival([EXP, EXP, EXP], [1.0, 1.0])
    b = InTurnSurvival([EXP, EXP, EXP])
    t = np.array([1.0, 3.0, 7.0])
    np.testing.assert_array_equal(a.sf(t), b.sf(t))


def test_zero_switching_is_primary_only():
    life = InTurnSurvival([EXP, EXP, EXP], [0.0, 0.0])
    t = np.array([0.5, 1, 3])
    np.testing.assert_allclose(life.sf(t), np.exp(-t), rtol=1e-5)


def test_mean_three_components_closed_form():
    # E[T] = (1-p)*1 + p(1-p)*2 + p^2*3 = 1 + p + p^2
    for p in [0.0, 0.4, 0.9, 1.0]:
        life = InTurnSurvival([EXP, EXP, EXP], [p, p])
        assert life.mean() == pytest.approx(1 + p + p**2, rel=1e-6)


def test_per_switch_sequence():
    # switches [1.0, 0.0]: first always works, second never -> exactly the
    # first two components run -> Erlang(2, 1).
    life = InTurnSurvival([EXP, EXP, EXP], [1.0, 0.0])
    t = np.array([0.5, 1, 3])
    np.testing.assert_allclose(life.sf(t), np.exp(-t) * (1 + t), rtol=1e-5)


def test_standby_model_switching_sf():
    standby = StandbyModel([EXP, EXP], k=1, switching_probability=0.5)
    for t in [0.5, 1, 3]:
        expected = np.exp(-t) * (1 + 0.5 * t)
        assert standby.sf(t) == pytest.approx(expected, **TOL)


def test_standby_model_switching_random_mean():
    # random() should also reflect imperfect switching: mean ~ 1 + p (n=2).
    standby = StandbyModel([EXP, EXP], k=1, switching_probability=0.5)
    assert standby.random(200_000).mean() == pytest.approx(1.5, abs=5e-2)


def test_repeated_standby_switching_sf():
    node = RepeatedStandbyNode(EXP, 2, switching_probability=0.5)
    for t in [0.5, 1, 3]:
        assert node.sf(t) == pytest.approx(np.exp(-t) * (1 + 0.5 * t), **TOL)


def test_standby_k2_switching():
    # Cold with two operating: each spare's switch succeeds with 0.5. With
    # identical exponential units the failures by t are Poisson(2 rate t),
    # and the arrangement works with m of them with P(m) * 0.5 ** m.
    model = StandbyModel([EXP, EXP, EXP], k=2, switching_probability=0.5)
    rate = 1.0 / float(EXP.mean())
    t = np.array([0.5, 2.0, 5.0])
    expected = np.exp(-2 * rate * t) * (1 + 0.5 * 2 * rate * t)
    np.testing.assert_allclose(model.sf(t), expected, atol=1e-6)
    # Warm standby takes imperfect switching too (#339): with two
    # exponential units the spare is alive at the switch with
    # exp(-kappa rate u), so sf = e^-rt + s r e^-rt (1 - e^-kappa r t) /
    # kappa r.
    warm = StandbyModel(
        [EXP, EXP], dormancy_factor=0.5, switching_probability=0.5
    )
    kr = 0.5 * rate
    expected = np.exp(-rate * t) * (
        1 + 0.5 * rate * (1 - np.exp(-kr * t)) / kr
    )
    np.testing.assert_allclose(warm.sf(t), expected, rtol=1e-12)


def test_invalid_switching_probability():
    with pytest.raises(ValueError, match="switch"):
        StandbyModel([EXP, EXP], switching_probability=1.5)
    with pytest.raises(ValueError, match="switch"):
        StandbyModel([EXP, EXP, EXP], switching_probability=[0.5])
    with pytest.raises(ValueError, match="switch"):
        RepeatedStandbyNode(EXP, 2, switching_probability=1.5)
