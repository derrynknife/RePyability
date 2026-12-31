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
from scipy.stats import norm

from repyability import (
    NonRepairable,
    NonRepairableRBD,
    PosteriorPredictive,
    RepairableRBD,
    StandbyModel,
)
from repyability.maintenance import optimal_failure_finding_interval
from repyability.rbd._from_zero import from_zero
from repyability.rbd._measures import density
from repyability.rbd._model_utils import model_mean
from repyability.tests import catalogue
from repyability.utils.own_models import own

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


@pytest.mark.parametrize("ratio", [None, 3.0])
@pytest.mark.parametrize("t", [1e-3, 100.0, 900.0])
def test_a_share_dead_beside_lives_that_end_before_zero(ratio, t):
    """A cold spare after its unit, each dead on arrival with both chances
    (and the hazard ratio on them): neither is counted twice."""
    given = {} if ratio is None else {"hr": ratio}
    life = surv.Weibull.from_params(
        [1000.0, 2.0], gamma=-300.0, f0=0.1, **given
    )
    power = ratio or 1.0

    def fails(t):
        return 1.0 - weibull(t, 0.1) ** power

    def rate(t):
        return 2e-6 * (t + 300.0) * power * (1.0 - fails(t))

    dead = fails(0.0)
    later = quad(lambda x: rate(x) * (fails(t - x) - dead), 0.0, t)[0]
    right = dead**2 + 2.0 * dead * (fails(t) - dead) + later
    pair = StandbyModel([life, life], k=1)
    assert pair.ff([t])[0] == pytest.approx(right, rel=1e-7)


def test_a_share_dead_on_arrival_is_no_density_at_zero():
    # Beside a share given (f0), the density at 0 is the life's there.
    life = from_zero(
        surv.Weibull.from_params([1000.0, 2.0], gamma=-300.0, f0=0.1)
    )
    x = np.array([0.0, 1.0, 500.0])
    aged = x + 300.0
    right = 0.9 * 2.0 * aged / 1e6 * np.exp(-((aged / 1000.0) ** 2))
    np.testing.assert_allclose(density(life, x), right, rtol=1e-12)
    np.testing.assert_allclose(life.df(x, continuous=True), right, rtol=1e-12)


def test_a_model_that_starts_at_zero_is_left_as_it_is():
    for model in (
        surv.Weibull.from_params([1000.0, 2.0]),
        surv.Weibull.from_params([1000.0, 2.0], gamma=300.0, f0=0.1),
        surv.FixedEventProbability.from_params(0.1),
        surv.ExactEventTime.from_params([5.0]),
        # None of it is below 0, to the last digit.
        surv.Normal.from_params([1000.0, 1.0]),
    ):
        assert from_zero(model) is own(model)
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


@pytest.mark.parametrize(
    "spread, right", [(300.0, 20.193686), (700.0, 19.2057)]
)
def test_the_test_interval_of_a_normal_life(spread, right):
    # A trip found failed at a test is new again: a unit is in service until
    # the first test after its life, those dead on arrival until the first.
    part = NonRepairable(surv.Normal.from_params([1000.0, spread]))
    tau = optimal_failure_finding_interval(
        part, target_unavailability=0.01
    ).interval
    assert tau == pytest.approx(right, rel=1e-5)
    mean = quad(
        lambda t: norm.sf(t, 1000.0, spread), 0.0, 1e4, points=[1e3, 3e3]
    )[0]
    passed = norm.sf(tau * np.arange(1, 1000), 1000.0, spread).sum()
    assert 1.0 - mean / (tau * (1.0 + passed)) == pytest.approx(0.01)


def inspected(life, repair, **tests):
    """A unit with hidden failures, tested every 100."""
    return RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": life,
                "repairability": repair,
                "inspection": {"interval": 100.0, **tests},
            }
        },
    )


@pytest.mark.parametrize(
    "life, sf",
    [
        (
            surv.Weibull.from_params([1000.0, 2.0], gamma=-300.0),
            lambda t: np.exp(-(((t + 300.0) / 1000.0) ** 2)),
        ),
        (
            surv.Weibull.from_params([1000.0, 2.0], gamma=-300.0, hr=3.0),
            lambda t: np.exp(-3.0 * ((t + 300.0) / 1000.0) ** 2),
        ),
        (
            surv.Weibull.from_params([1000.0, 2.0], gamma=-300.0, f0=0.1),
            lambda t: 0.9 * np.exp(-(((t + 300.0) / 1000.0) ** 2)),
        ),
        (
            surv.Normal.from_params([500.0, 400.0]),
            lambda t: norm.sf(t, 500.0, 400.0),
        ),
        (
            surv.MixtureModel.from_params(
                surv.Normal, [[100.0, 80.0], [900.0, 200.0]], [0.3, 0.7]
            ),
            lambda t: 0.3 * norm.sf(t, 100.0, 80.0)
            + 0.7 * norm.sf(t, 900.0, 200.0),
        ),
    ],
    ids=["Weibull", "hazard ratio", "f0 too", "Normal", "mixture"],
)
def test_a_unit_with_hidden_failures(life, sf):
    # From the test that finds one unit failed to the one that finds the
    # next: the repair takes 30, the new unit fails at its life (at once if
    # it is dead on arrival), and the next test finds it.
    unit = inspected(life, surv.ExactEventTime.from_params([30.0]))
    mean = quad(sf, 0.0, 5000.0, points=[100.0, 300.0, 1000.0, 2000.0])[0]
    passed = sf(100.0 * np.arange(1, 60) - 30.0).sum()
    cycle = 100.0 * (1.0 + passed)
    assert unit.mean_unavailability() == pytest.approx(
        1.0 - mean / cycle, rel=1e-4
    )
    # From new, before the first test: down is failed.
    t = np.array([0.0, 1.0, 50.0, 99.0])
    np.testing.assert_allclose(
        unit.point_unavailability(t), 1.0 - sf(t), rtol=1e-6
    )


def test_hidden_failures_against_the_simulation():
    unit = inspected(
        surv.Weibull.from_params([400.0, 1.7], gamma=-120.0),
        surv.LogNormal.from_params([2.0, 0.5]),
        coverage=0.8,
        full_test=400.0,
        duration=surv.Uniform.from_params([1.0, 5.0]),
    )
    run = unit.availability(
        1500.0, mc_samples=6000, seed=5, control_variate=False
    )
    down = 1.0 - np.asarray(run.uptimes) / 1500.0
    error = np.std(down, ddof=1) / 6000**0.5
    exact = unit.mission_unavailability(1500.0)
    assert abs(np.mean(down) - exact) < 4 * error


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


def exponential(saved, early):
    """A diagram's saved form with each life and time that is a plain
    surpyval distribution's an exponential one that starts 0.3 of its scale
    before 0 (``early``), or that life with those units dead on arrival."""
    if isinstance(saved, (list, tuple)):
        return [exponential(value, early) for value in saved]
    if not isinstance(saved, dict):
        return saved
    kind = saved.get("distribution")
    if (
        kind in ("Weibull", "Exponential", "LogNormal")
        and saved.get("parameterization") == "parametric"
        and not saved["gamma"]
        and not saved["f0"]
        and saved["p"] == 1.0
        and "hr" not in saved
        and "covariance" not in saved
    ):
        scale = float(np.ravel(saved["params"])[0])
        if kind == "Exponential":
            scale = 1.0 / scale
        elif kind == "LogNormal":
            scale = math.exp(scale)
        dead = {"gamma": -0.3 * scale} if early else {"f0": -math.expm1(-0.3)}
        return surv.Exponential.from_params([1.0 / scale], **dead).to_dict()
    # (A cost is an amount, not a time.)
    return {
        key: value if "cost" in key else exponential(value, early)
        for key, value in saved.items()
    }


def given(rbd):
    """What a diagram gives: its values, or the kind of its refusal."""
    if isinstance(rbd, NonRepairableRBD):
        asked = {
            "reliability": lambda: rbd.sf([10.0, 100.0]),
            "node_mttf": lambda: list(rbd.node_mttf().values()),
            "random": lambda: rbd.random(50, seed=1),
        }
    else:
        asked = {
            "node_availability": lambda: list(
                rbd.node_availability().values()
            ),
            "point": lambda: rbd.point_unavailability([10.0, 100.0]),
            "simulated": lambda: rbd.availability(
                100.0, mc_samples=5, seed=1, control_variate=False
            ).uptimes,
        }
    out = {}
    for name, ask in asked.items():
        try:
            out[name] = np.asarray(ask(), dtype=float)
        except (NotImplementedError, ValueError) as refusal:
            out[name] = type(refusal).__name__
    return out


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("kinds", ["nonrepairable_kinds", "repairable_kinds"])
def test_every_diagram_takes_them_as_dead_on_arrival(kinds):
    compared = 0
    for name, rbd in getattr(catalogue, kinds)().items():
        try:
            saved = rbd.to_dict()
        except (NotImplementedError, TypeError, ValueError):
            continue
        both = []
        for early in (True, False):
            try:
                both.append(
                    given(type(rbd).from_dict(exponential(saved, early)))
                )
            except (NotImplementedError, ValueError) as refusal:
                both.append({"built": type(refusal).__name__})
        one, other = both
        assert set(one) == set(other), name
        for asked, right in other.items():
            if isinstance(right, str):
                assert one[asked] == right, (name, asked)
                continue
            np.testing.assert_allclose(
                one[asked],
                right,
                rtol=1e-6,
                atol=1e-11,
                err_msg=f"{name}: {asked}",
            )
            compared += 1
    assert compared > 80
