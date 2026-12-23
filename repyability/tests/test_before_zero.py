"""Lives and times that a model lets end before 0.

A unit cannot fail before it is put in, so what a model puts below 0 (a
negative offset, a Normal) is units dead on arrival. An exponential life
shows it exactly: past 0 it has no memory, so with an offset ``-g`` it is
the ordinary one with the share ``1 - exp(-g / mean)`` dead on arrival
(``f0``), and one uniform gives both the same life. Every route must give
the two the same value.
"""

import copy
import math
import pickle

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad

from repyability import (
    NonRepairableRBD,
    PosteriorPredictive,
    RepairableRBD,
)
from repyability.rbd._from_zero import from_zero
from repyability.rbd._model_utils import model_mean

ONE = [("s", "a"), ("a", "t")]


def weibull(t, f0=0.0):
    """The survival function of the life below, from 0 on."""
    return (1.0 - f0) * math.exp(-(((t + 300.0) / 1000.0) ** 2))


@pytest.mark.parametrize("f0", [0.0, 0.1])
def test_every_route_takes_the_life_from_zero(f0):
    # Weibull(1000, 2) from -300: 8.6% of the units would fail before 0.
    life = surv.Weibull.from_params([1000.0, 2.0], gamma=-300.0, f0=f0)
    mean = quad(weibull, 0.0, 2e4, args=(f0,), points=[1e3, 3e3])[0]
    assert mean == pytest.approx({0.0: 594.989043, 0.1: 535.490139}[f0])
    rbd = NonRepairableRBD(ONE, {"a": life})
    assert rbd.mean() == pytest.approx(mean, rel=1e-9)
    assert rbd.node_mttf()["a"] == pytest.approx(mean, rel=1e-9)
    lives = rbd.random(100_000, seed=1)
    assert np.min(lives) == 0.0
    assert np.mean(lives == 0.0) == pytest.approx(
        1 - weibull(0.0, f0), abs=0.005
    )
    assert abs(np.mean(lives) - mean) < 4 * np.std(lives) / 100_000**0.5
    repaired = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": life,
                "repairability": surv.Exponential.from_params([0.1]),
            }
        },
    )
    down = 10.0 / (mean + 10.0)
    assert repaired.mean_unavailability() == pytest.approx(down, rel=1e-9)
    exact = repaired.mission_unavailability(20_000.0)
    run = repaired.availability(
        20_000.0, mc_samples=2000, seed=1, control_variate=False
    )
    seen = 1.0 - np.asarray(run.uptimes) / 20_000.0
    error = np.std(seen, ddof=1) / 2000**0.5
    assert abs(np.mean(seen) - exact) < 4 * error


@pytest.mark.parametrize(
    "model",
    [
        surv.Normal.from_params([10.0, 8.0]),
        surv.MixtureModel.from_params(
            surv.Normal, [[10.0, 8.0], [30.0, 5.0]], [0.5, 0.5]
        ),
        surv.Weibull.from_params([100.0, 1.5], gamma=-20.0, hr=2.0),
        PosteriorPredictive(
            surv.bayes.BayesianParametric.from_draws(
                surv.Weibull,
                np.array([[100.0, 2.0, -20.0], [110.0, 1.8, -25.0]]),
                ["alpha", "beta", "gamma"],
            )
        ),
    ],
    ids=["Normal", "mixture", "hazard ratio", "Bayesian fit"],
)
def test_each_kind_of_model_is_cut_at_zero(model):
    rbd = NonRepairableRBD(ONE, {"a": model})
    life = rbd.reliabilities["a"]
    mean = quad(
        lambda t: float(np.ravel(model.sf(np.array([t])))[0]),
        0.0,
        2000.0,
        points=[20.0, 60.0, 150.0, 400.0],
        epsrel=1e-11,
        limit=500,
    )[0]
    assert model_mean(life) == pytest.approx(mean, rel=1e-7)
    lives = rbd.random(50_000, seed=2)
    assert np.min(lives) == 0.0
    assert abs(np.mean(lives) - mean) < 4 * np.std(lives) / 50_000**0.5
    # The same model saved, copied and sent to another process.
    for again in (
        copy.deepcopy(life),
        pickle.loads(pickle.dumps(life)),
        NonRepairableRBD.from_dict(rbd.to_dict()).reliabilities["a"],
    ):
        assert model_mean(again) == pytest.approx(mean, rel=1e-7)


def test_a_model_that_starts_at_zero_is_left_as_it_is():
    for model in (
        surv.Weibull.from_params([1000.0, 2.0]),
        surv.Weibull.from_params([1000.0, 2.0], gamma=300.0, f0=0.1),
        surv.FixedEventProbability.from_params(0.1),
        surv.ExactEventTime.from_params([5.0]),
        # None of it is below 0, to the last digit.
        surv.Normal.from_params([1000.0, 1.0]),
    ):
        assert from_zero(model) is model
    early = surv.Weibull.from_params([1000.0, 2.0], gamma=-300.0)
    assert from_zero(early) is from_zero(early)
    assert from_zero(from_zero(early)) is from_zero(early)
    assert isinstance(from_zero(early), surv.Parametric)
    assert from_zero(early).to_dict() == early.to_dict()


def test_a_solver_that_takes_no_dead_units_refuses_these():
    # By the refusal it has for f0, unless they are next to none.
    def blocks(life):
        return RepairableRBD(
            ONE,
            {
                "a": {
                    "reliability": life,
                    "repairability": surv.Exponential.from_params([0.5]),
                    "preventive": {"interval": 50.0, "policy": "block"},
                }
            },
        )

    for life in (
        surv.Weibull.from_params([100.0, 2.0], gamma=-10.0),
        surv.Weibull.from_params([100.0, 2.0], f0=0.01),
        surv.Normal.from_params([100.0, 40.0]),
    ):
        with pytest.raises(NotImplementedError, match="dead on arrival"):
            blocks(life).mean_availability()
    assert (
        0.9
        < blocks(surv.Normal.from_params([100.0, 10.0])).mean_availability()
        < 1.0
    )


def test_a_sharded_run_is_the_whole_run():
    # A shard's system is saved, and must load as the system it is.
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": surv.Weibull.from_params(
                    [100.0, 2.0], gamma=-30.0
                ),
                "repairability": surv.Normal.from_params([2.0, 1.0]),
            }
        },
    )
    alone = rbd.availability(500.0, mc_samples=40, seed=3)
    shared = rbd.availability(500.0, mc_samples=40, seed=3, shard_map=map)
    np.testing.assert_array_equal(alone.uptimes, shared.uptimes)
