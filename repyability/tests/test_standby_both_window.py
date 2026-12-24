"""A cold standby pair with general lives and repairs whose units are both
repaired at once, over time from new (UC-205:
``repyability.rbd._standby_both_cycle``). ``accuracy/standby_pairs.py`` has
pairs drawn at random, against the chain of their stages."""

import math
import warnings

import numpy as np
import pytest
import surpyval as surv
from scipy.linalg import expm

from repyability import NodeState, RepairableRBD
from repyability.rbd import _curves, _lagged

E = surv.Exponential.from_params
W = surv.Weibull.from_params
LN = surv.LogNormal.from_params


def pair(life, repair, crews=None, **standby):
    return RepairableRBD(
        [("s", "p"), ("p", "t")],
        {
            "p": {
                "reliability": life,
                "repairability": repair,
                "standby": {"units": 2, "k": 1, **standby},
            }
        },
        repair_crews=crews,
    )


@pytest.mark.parametrize(
    "lam, mu, standby",
    [
        (1e-3, 0.05, {}),
        (1e-3, 1 / 300, {}),
        (1e-3, 1 / 1000, {"switching_probability": 0.6}),
        (1e-3, 10.0, {}),
    ],
)
def test_exponential_units_are_the_chain(lam, mu, standby):
    # The chain of exponential units, followed by uniformization, against
    # the same laws followed start by start: early values, which are small,
    # to as large a share of themselves as late ones.
    rbd = pair(E([lam]), E([mu]), **standby)
    x = np.array([0.02, 0.5, 5.0, 60.0, 400.0, 1500.0, 9000.0, 1e5])
    chain = _curves._standby_curve(rbd, "p")
    curve = _curves._pair_curve(rbd, "p", 1e5)
    assert curve.down_at(x) == pytest.approx(chain.down_at(x), rel=2e-4)
    found, expected = curve.events(x), chain.events(x)
    for count in ("failures", "corrective"):
        assert found[count] == pytest.approx(expected[count], rel=2e-4)


@pytest.mark.parametrize("seed", [223, 228])
def test_what_is_left_of_units_dead_on_arrival(seed):
    # Many repairs after both units were dead on arrival, before a live one
    # is worn: the pair is down as rarely as 1e-9 and less, and each such
    # value is followed as closely as a large one (these pairs were 0.7% and
    # 15% off).
    from repyability.tests.accuracy import standby_pairs

    rng = np.random.default_rng(seed)
    for answer in standby_pairs.cold_with_a_crew_each(rng):
        check = answer.check()
        assert not check.missed and not check.warned, str(check)


def test_the_first_hours_by_hand():
    # Soon after both are new neither is back: the pair is down at t if two
    # lives in turn are over. With lives of shape 2, F(x) = x^2 / 1000^2
    # but for higher terms, their sum's is int 2 x (t - x)^2 dx / 1000^4 =
    # t^4 / 6 / 1000^4. Repairs of shape 4 and 100 h: by 1 h one in 10^8
    # is over.
    rbd = pair(W([1000.0, 2.0]), W([100.0, 4.0]))
    t = np.array([0.05, 0.3, 1.0])
    by_hand = t**4 / 6e12
    assert rbd.point_unavailability(t) == pytest.approx(by_hand, rel=5e-4)
    assert rbd.expected_failures(t) == pytest.approx(by_hand, rel=5e-4)
    # And the downtime by then is t^5 / 30 / 1000^4.
    assert rbd.mission_unavailability(t) == pytest.approx(
        by_hand / 5, rel=5e-4
    )


@pytest.mark.parametrize(
    "life, repair, standby, window, seed",
    [
        (W([1000.0, 2.5]), W([600.0, 1.5]), {}, 2500.0, 7),
        (
            W([1000.0, 1.4], f0=0.2),
            LN([5.0, 1.2]),
            {"switching_probability": 0.8},
            1200.0,
            11,
        ),
    ],
)
def test_against_the_simulation(life, repair, standby, window, seed):
    # 20,000 runs from new: the mission availability and the failures within
    # four standard errors (a count's is its square root at most).
    rbd = pair(life, repair, **standby)
    runs = 20_000
    run = rbd.availability(
        window,
        mc_samples=runs,
        seed=seed,
        control_variate=False,
        conditional=False,
    )
    up = np.asarray(run.uptimes) / window
    exact = rbd.mission_availability(window)
    assert abs(up.mean() - exact) < 4 * up.std(ddof=1) / math.sqrt(runs)
    expected = float(rbd.expected_failures([window])[0])
    count = run.system_failures
    # (A pair with units dead on arrival may fail more than once at a time.)
    spread = math.sqrt((1.5 if standby else 1.0) * count) / runs
    assert abs(count / runs - expected) < 4 * spread


def test_it_settles_at_the_long_run():
    rbd = pair(W([1000.0, 4.0]), W([300.0, 1.5]))
    late = np.array([1e5, 1e6])
    assert rbd.point_unavailability(late) == pytest.approx(
        rbd.mean_unavailability(), rel=2e-4
    )
    assert np.diff(rbd.expected_failures(late))[0] / 9e5 == pytest.approx(
        rbd.system_failure_frequency(), rel=2e-4
    )
    state = {"p": NodeState(stationary=True)}
    assert rbd.point_unavailability(1.0, state=state) == pytest.approx(
        rbd.mean_unavailability(), rel=1e-12
    )
    route = rbd.analysis_routes()["point_availability"]
    assert route.route == "numerical"


def test_the_unit_of_time_does_not_matter():
    scale = 1e-6
    hours = pair(W([1000.0, 2.5]), LN([5.0, 0.6]))
    other = pair(W([1000.0 * scale, 2.5]), LN([5.0 + math.log(scale), 0.6]))
    x = np.array([30.0, 300.0, 1500.0, 4000.0])
    assert other.point_unavailability(x * scale) == pytest.approx(
        hours.point_unavailability(x), rel=1e-7
    )
    assert other.expected_failures(x * scale) == pytest.approx(
        hours.expected_failures(x), rel=1e-7
    )


def test_a_second_crew_is_never_worse():
    # Until a second failure they are the same: then one job waits.
    life, repair = W([1000.0, 2.5]), W([600.0, 1.5])
    x = np.array([5.0, 1000.0, 2500.0, 8000.0])
    both = pair(life, repair).point_unavailability(x)
    one = pair(life, repair, crews=1).point_unavailability(x)
    assert np.all(both <= one * (1 + 1e-4))
    assert both[0] == pytest.approx(one[0], rel=1e-3)
    assert both[-1] < 0.9 * one[-1]


def test_a_solution_that_does_not_settle_warns(monkeypatch):
    monkeypatch.setattr(_lagged, "SOLUTIONS", 3)
    monkeypatch.setattr(_lagged, "RTOL", 1e-9)
    with pytest.warns(UserWarning, match="did not settle to 1e-09"):
        pair(W([1000.0, 2.5]), LN([5.0, 0.6])).point_unavailability([500.0])
    monkeypatch.undo()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pair(W([1000.0, 2.5]), LN([5.0, 0.6])).point_unavailability([500.0])


def test_a_pair_of_which_some_never_fail_many_lives_on():
    # Three units in ten never fail, and once one is in the pair is up for
    # good, so that it is down ever more rarely: by a chain of whether the
    # unit in service will fail, and how far the repairs, of two stages,
    # have come.
    fails, share, stage = 1e-3, 0.7, 3e-4
    ready, first, second, both_new, one_each, both_late = range(6)
    rates = np.zeros((6, 6))
    out = np.array([fails, fails + stage, fails + stage] + [2 * stage] * 3)
    rates[ready, first] = share * fails
    rates[first, both_new], rates[first, second] = fails, stage
    rates[second, one_each], rates[second, ready] = fails, stage
    rates[both_new, one_each] = 2 * stage
    rates[one_each, both_late], rates[one_each, first] = stage, share * stage
    rates[both_late, second] = 2 * share * stage
    rates -= np.diag(out)
    t = np.array([1e4, 3e4, 8e4])
    right = [share * expm(rates * x)[ready, both_new:].sum() for x in t]
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": surv.Exponential.from_params(
                    [fails], lfp_p=share
                ),
                "repairability": surv.Gamma.from_params([2.0, stage]),
                "standby": {"units": 2, "k": 1},
            }
        },
    )
    np.testing.assert_allclose(rbd.point_unavailability(t), right, rtol=2e-4)
