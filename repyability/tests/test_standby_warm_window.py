"""A warm standby pair with general lives and repairs, one repair at a time,
over time from new (UC-206: ``repyability.rbd._standby_warm_window``).
``accuracy/standby_pairs.py`` has pairs drawn at random, against the chain of
their stages."""

import math

import numpy as np
import pytest
import surpyval as surv

from repyability import NodeState, RepairableRBD
from repyability.rbd import _curves, _lagged
from repyability.tests.accuracy.standby_pairs import Standby, down
from repyability.tests.accuracy.systems import Stages

E = surv.Exponential.from_params
W = surv.Weibull.from_params
LN = surv.LogNormal.from_params


def pair(life, repair, dormancy=0.5, crews=1, **standby):
    return RepairableRBD(
        [("s", "p"), ("p", "t")],
        {
            "p": {
                "reliability": life,
                "repairability": repair,
                "standby": {
                    "units": 2,
                    "k": 1,
                    "dormancy_factor": dormancy,
                    **standby,
                },
            }
        },
        repair_crews=crews,
    )


@pytest.mark.parametrize(
    "lam, mu, dormancy",
    [(1e-3, 0.05, 0.3), (1e-3, 1 / 300, 1.0), (1e-3, 1 / 1000, 0.05)],
)
def test_exponential_units_are_the_chain(lam, mu, dormancy):
    # The chain of exponential units, followed by uniformization, against
    # the same laws followed run by run: early values, which are small, to
    # as large a share of themselves as late ones.
    rbd = pair(E([lam]), E([mu]), dormancy)
    x = np.array([0.5, 5.0, 60.0, 400.0, 1500.0, 9000.0, 1e5])
    chain = _curves._standby_curve(rbd, "p")
    curve = _curves._pair_curve(rbd, "p", 1e5)
    assert curve.down_at(x) == pytest.approx(chain.down_at(x), rel=5e-4)
    found, expected = curve.events(x), chain.events(x)
    for count in ("failures", "corrective"):
        assert found[count] == pytest.approx(expected[count], rel=2e-4)


@pytest.mark.parametrize(
    "life, repair, dormancy, dead",
    [
        # Lives and repairs both narrow, and about as long: what is left of a
        # repair, however little, is as likely as more (2% off once).
        (((1.0, 24, 0.024),), ((1.0, 24, 0.024),), 0.5, 0.0),
        # A repair of an hour or two between lives of 1,000 h.
        (((1.0, 6, 0.006),), ((1.0, 2, 1.5),), 0.3, 0.0),
        # Units dead on arrival: at 0, and as each is put in; with repairs
        # that go on for days.
        (((1.0, 3, 0.003),), ((1.0, 2, 0.02),), 0.7, 0.3),
        (((1.0, 1, 0.001),), ((1.0, 1, 0.002),), 1.0, 0.45),
    ],
)
def test_lives_in_stages_are_their_chain(life, repair, dormancy, dead):
    units = Stages(life, at_once=dead)
    states = Standby(units, Stages(repair), dormancy, crews=1)
    at = np.array([1, 4, 20, 40, 64, 100, 160, 400])
    step, rbd = 1000 / 64, states.rbd()
    chain, t = states.chain().follow(at, step), at * step
    expected = rbd.expected_events(t)
    assert rbd.point_unavailability(t) == pytest.approx(
        chain.probability(down), rel=1e-3, abs=1e-14
    )
    assert expected.system_failures == pytest.approx(
        chain.count("pair"), rel=1e-3, abs=1e-14
    )
    assert expected.node_corrective["pair"] == pytest.approx(
        chain.count("units"), rel=1e-3
    )
    assert expected.system_downtime == pytest.approx(
        chain.count("downtime"), rel=1e-3, abs=1e-11
    )


@pytest.mark.parametrize("crews", [1, 2])
def test_a_spare_that_has_hardly_aged_by_the_first_failures(crews):
    # What the spare has used by then is under every node of the life used
    # but the first two: 3% too much once, however fine the rest.
    units = Stages(((1.0, 5, 0.01),))
    states = Standby(units, Stages(((1.0, 2, 0.005),)), 0.08, crews=crews)
    at, step = np.array([4, 10, 15]), 10.0
    chain, t = states.chain().follow(at, step), at * step
    rbd = states.rbd()
    expected = rbd.expected_events(t)
    assert rbd.point_unavailability(t) == pytest.approx(
        chain.probability(down), rel=1e-3, abs=0
    )
    assert expected.system_failures == pytest.approx(
        chain.count("pair"), rel=1e-3, abs=0
    )


def test_the_first_hours_by_hand():
    # Before a repair can be over (from 100 h), the pair is down at t if both
    # units have failed. The spare ages at half the pace until the first
    # does. At a rate a of failing in use and a / 2 waiting, in the first hour
    # that is 1 - exp(-1.5 a t) for one, and a for the other after it.
    a = 1e-3
    rbd = pair(E([a]), E([0.1], gamma=100.0))
    t = np.array([0.5, 5.0, 90.0])
    x, y = 1.5 * a * t, a * t
    # Hypoexponential: the sum of times at the rates 1.5 a and a.
    by_hand = 1 - (1.5 * np.exp(-y) - np.exp(-x)) / 0.5
    assert rbd.point_unavailability(t) == pytest.approx(by_hand, rel=1e-3)
    assert rbd.expected_failures(t) == pytest.approx(by_hand, rel=1e-3)


@pytest.mark.parametrize(
    "life, repair, dormancy, seed",
    [
        (W([1000.0, 2.5]), W([600.0, 1.5]), 0.5, 7),
        (W([1000.0, 0.7], f0=0.2), LN([5.0, 1.0]), 1.0, 11),
    ],
)
def test_against_the_simulation(life, repair, dormancy, seed):
    # 20,000 runs from new: the mission availability and the failures within
    # four standard errors (a count's is its square root at most, but for
    # units dead on arrival, which fail more than once at a time).
    rbd, runs, window = pair(life, repair, dormancy), 20_000, 2500.0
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
    spread = math.sqrt(1.5 * count) / runs
    assert abs(count / runs - expected) < 4 * spread


def test_it_settles_at_the_long_run():
    rbd = pair(W([1000.0, 3.0]), W([300.0, 1.5]))
    late = np.array([1e5, 1e6])
    # From its long run, by the pair's Markov renewal process.
    assert rbd.point_unavailability(late) == pytest.approx(
        rbd.mean_unavailability(), rel=5e-4
    )
    assert np.diff(rbd.expected_failures(late))[0] / 9e5 == pytest.approx(
        rbd.system_failure_frequency(), rel=5e-4
    )
    # What a run ends in adds up to one: else the pair would dwindle, and
    # never be seen to settle.
    curve = _curves._pair_curve(rbd, "p", 1e6)
    assert curve.settle < 3e4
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
        hours.point_unavailability(x), rel=1e-6
    )


def test_a_solution_that_does_not_settle_warns(monkeypatch):
    monkeypatch.setattr(_lagged, "SOLUTIONS", 3)
    monkeypatch.setattr("repyability.rbd._standby_warm_window.RTOL", 1e-9)
    with pytest.warns(UserWarning, match="did not settle to 1e-09"):
        pair(W([1000.0, 2.5]), LN([5.0, 0.6])).point_unavailability([500.0])
