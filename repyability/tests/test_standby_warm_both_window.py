"""A warm standby pair with general lives and repairs, both units repaired at
once, over time from new (UC-114:
``repyability.rbd._standby_warm_both_window``). ``accuracy/standby_pairs.py``
has pairs drawn at random, against the chain of their stages."""

import math

import numpy as np
import pytest

from repyability import NodeState, RepairableRBD
from repyability.tests.accuracy.standby_pairs import Standby, down
from repyability.tests.accuracy.systems import Stages
from repyability.tests.test_standby_warm_window import LN, E, W, pair


@pytest.mark.parametrize(
    "life, repair",
    [
        (W([1000.0, 2.5]), LN([4.0, 1.0])),
        (W([1000.0, 0.7]), W([200.0, 2.0])),
        (W([1000.0, 1.5], f0=0.2), W([300.0, 1.5])),
    ],
)
def test_a_hot_pair_is_its_two_units_on_their_own(life, repair):
    # Both age as if they operated, and each has a crew: two pumps in
    # parallel, whose values come from a unit's renewal equation.
    t = np.array([5.0, 60.0, 400.0, 1500.0, 6000.0, 4e4])
    one = {"reliability": life, "repairability": repair}
    both = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": one, "b": one},
    )
    hot = pair(life, repair, 1.0, crews=None)
    assert hot.point_unavailability(t) == pytest.approx(
        both.point_unavailability(t), rel=1e-3
    )
    found, right = hot.expected_events(t), both.expected_events(t)
    assert found.system_failures == pytest.approx(
        right.system_failures, rel=1e-3
    )
    assert found.system_downtime == pytest.approx(
        right.system_downtime, rel=1e-3
    )
    assert found.node_corrective["p"] == pytest.approx(
        2 * right.node_corrective["a"], rel=1e-3
    )


@pytest.mark.parametrize("shape", [1.5, 3.0, 5.0])
@pytest.mark.parametrize("crews", [1, None])
def test_the_first_failures_rise_as_the_lives_have_them(shape, crews):
    # Hardly a unit fails again, or is back, so soon: each one's first failure
    # is all there is, the spare's of a life used at the pace 0.4. They rise
    # as a power of the time, before the first point of any grid as between
    # two of them.
    t = np.geomspace(0.01, 10.0, 100)
    t = t[(t / 1000.0) ** shape > 1e-13]
    found = pair(W([1000.0, shape]), E([0.05]), 0.4, crews=crews)
    each = (t / 1000.0) ** shape
    right = -np.expm1(-each) - np.expm1(-each * 0.4**shape)
    counts = found.expected_events(t).node_corrective["p"]
    assert counts == pytest.approx(right, rel=1e-3, abs=0.0)


@pytest.mark.parametrize(
    "life, repair, dormancy, dead",
    [
        # Lives and repairs both narrow, and about as long.
        (((1.0, 24, 0.024),), ((1.0, 24, 0.024),), 0.5, 0.0),
        # A repair of an hour or two between lives of 1,000 h.
        (((1.0, 6, 0.006),), ((1.0, 2, 1.5),), 0.3, 0.0),
        # Units dead on arrival: at 0, and as each is put in.
        (((1.0, 3, 0.003),), ((1.0, 2, 0.02),), 0.7, 0.3),
        (((1.0, 1, 0.001),), ((1.0, 1, 0.002),), 0.4, 0.45),
    ],
)
def test_lives_in_stages_are_their_chain(life, repair, dormancy, dead):
    units = Stages(life, at_once=dead)
    states = Standby(units, Stages(repair), dormancy, crews=2)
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


def test_the_first_hours_by_hand():
    # Before a repair can be over (from 100 h) a second crew changes nothing.
    # The first of the two fails at the rate 1.5 a, and the other then at a.
    a = 1e-3
    rbd = pair(E([a]), E([0.1], gamma=100.0), 0.5, crews=None)
    t = np.array([0.5, 5.0, 90.0])
    by_hand = 1 - (1.5 * np.exp(-a * t) - np.exp(-1.5 * a * t)) / 0.5
    assert rbd.point_unavailability(t) == pytest.approx(by_hand, rel=1e-3)
    assert rbd.expected_failures(t) == pytest.approx(by_hand, rel=1e-3)


@pytest.mark.parametrize(
    "life, repair, dormancy, seed",
    [
        (W([1000.0, 2.5]), W([600.0, 1.5]), 0.5, 7),
        (W([1000.0, 0.7], f0=0.2), LN([5.0, 1.0]), 0.3, 11),
    ],
)
def test_against_the_simulation(life, repair, dormancy, seed):
    # 20,000 runs from new, within four standard errors.
    rbd = pair(life, repair, dormancy, crews=None)
    runs, window = 20_000, 2500.0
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
    spread = math.sqrt(1.5 * run.system_failures) / runs
    assert abs(run.system_failures / runs - expected) < 4 * spread


def test_it_settles_at_the_long_run_and_is_better_than_one_crew():
    life, repair = W([1000.0, 3.0]), W([300.0, 1.5])
    rbd, alone = pair(life, repair, crews=None), pair(life, repair)
    late = np.array([1e5, 1e6])
    assert rbd.point_unavailability(late) == pytest.approx(
        rbd.mean_unavailability(), rel=5e-4
    )
    assert np.diff(rbd.expected_failures(late))[0] / 9e5 == pytest.approx(
        rbd.system_failure_frequency(), rel=5e-4
    )
    t = np.array([500.0, 1500.0, 2500.0, 1e4])
    assert np.all(rbd.point_unavailability(t) < alone.point_unavailability(t))


def test_the_unit_of_time_does_not_matter():
    t, found = np.array([10.0, 800.0, 5000.0]), []
    for unit in (1.0, 1e-6, 1e6):
        rbd = pair(W([1000.0 * unit, 2.0]), W([200.0 * unit, 1.5]), crews=None)
        found.append(rbd.point_unavailability(t * unit))
    assert found[1] == pytest.approx(found[0], rel=1e-6)
    assert found[2] == pytest.approx(found[0], rel=1e-6)


def test_long_in_service_it_is_in_its_long_run_state():
    rbd = pair(W([1000.0, 2.5]), W([300.0, 1.5]), crews=None)
    state = {"p": NodeState(stationary=True)}
    assert rbd.point_unavailability(
        [0.0, 500.0], state=state
    ) == pytest.approx(rbd.mean_unavailability(), rel=1e-9)
