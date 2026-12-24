"""Standby pairs whose units can be dead on arrival, against chains worked
by hand.

With exponential lives (rate ``a``, a share ``d`` of the units dead on
arrival) and repairs (rate ``m``) a pair is in one of three states: both
units good, one under repair, both failed. A unit is dead or not as it is
put to work: a cold spare when it is switched in, a warm one as it starts
to wait; and a unit that comes back from repair with the other failed goes
to work at once. A unit found dead then is a failure, the unit's and the
system's, and its repair starts.

- Cold, both good: at ``a`` the operating unit fails, and the pair is down
  if the spare is dead (``d``).
- Warm (the spare failing at ``w a``), both good: at ``(1 + w) a`` one of
  them fails, and the other, which works, operates.
- One under repair: at ``a`` the pair goes down; at ``m`` the repair is
  over, and a warm unit that is dead starts another.
- Both failed: a repair is over at ``m``, or ``2 m`` with both repaired at
  once, and the pair is up again unless that unit is dead (``d``).
"""

import warnings

import numpy as np
import pytest
import surpyval as surv
from scipy.linalg import expm

from repyability import RepairableRBD

LIFE, REPAIR, DEAD = 1000.0, 50.0, 0.2


def pair(life, repair, crews=None, **standby):
    options = {} if crews is None else {"repair_crews": crews}
    return RepairableRBD(
        [("s", "p"), ("p", "t")],
        {
            "p": {
                "reliability": life,
                "repairability": repair,
                "standby": {"units": 2, "k": 1, **standby},
                "repair_cost": 1.0,
            }
        },
        **options,
    )


def dead_pair(crews=None, **standby):
    return pair(
        surv.Exponential.from_params([1.0 / LIFE], f0=DEAD),
        surv.Exponential.from_params([1.0 / REPAIR]),
        crews,
        **standby,
    )


def by_hand(crews, dormancy):
    """The pair's rates from state to state (both good, one under repair,
    both failed), and the rate in each at which the system fails and at
    which units do."""
    a, m, d, w = 1.0 / LIFE, 1.0 / REPAIR, DEAD, dormancy
    back = m if crews == 1 else 2.0 * m
    if w == 0.0:
        moves = [[0, a * (1 - d), a * d], [m, 0, a], [0, back * (1 - d), 0]]
        system = [a * d, a, back * d]
        units = [a * (1 + d), a, back * d]
    else:
        moves = [[0, a * (1 + w), 0], [m * (1 - d), 0, a]]
        moves.append([0, back * (1 - d), 0])
        system = [0, a, back * d]
        units = [a * (1 + w), a + m * d, back * d]
    Q = np.array(moves, dtype=float)
    return Q - np.diag(Q.sum(axis=1)), np.array(system), np.array(units)


@pytest.mark.parametrize("dormancy", [0.0, 0.3])
@pytest.mark.parametrize("crews", [1, None])
def test_the_long_run_counts_the_units_dead_on_arrival(crews, dormancy):
    Q, system, units = by_hand(crews, dormancy)
    steady = np.linalg.solve(np.vstack([Q.T[:2], np.ones(3)]), [0.0, 0.0, 1.0])
    rbd = dead_pair(crews, dormancy_factor=dormancy)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = (
            rbd.mean_unavailability(),
            rbd.system_failure_frequency(),
            rbd.expected_cost_rate(),  # 1 for each unit's repair
        )
    right = (steady[2], steady @ system, steady @ units)
    assert found == pytest.approx(right, rel=1e-6)


def test_a_pair_over_time_counts_them_from_0():
    # At 0 the first unit is dead with d, and the spare then switched in is
    # with d too: two units' failures and one of the system's.
    Q, system, units = by_hand(1, 0.0)
    d = DEAD
    start = np.array([1 - d, d * (1 - d), d * d])
    # With the counts, and the time down, as states never left.
    wide = np.zeros((6, 6))
    wide[:3, :3] = Q
    wide[:3, 3], wide[:3, 4], wide[2, 5] = system, units, 1.0
    t = np.array([1e-3, 1.0, 30.0, 400.0, 20000.0])
    right = np.array(
        [np.append(start, np.zeros(3)) @ expm(wide * x) for x in t]
    )
    rbd = dead_pair(1)
    assert rbd.point_unavailability(0.0) == pytest.approx(d * d, rel=1e-12)
    # The earliest time asked with the latest: each is right.
    assert rbd.point_unavailability(t) == pytest.approx(right[:, 2], rel=1e-4)
    events = rbd.expected_events(t)
    assert events.system_failures == pytest.approx(
        d * d + right[:, 3], rel=1e-6
    )
    assert events.node_corrective["p"] == pytest.approx(
        d * (1 + d) + right[:, 4], rel=1e-6
    )
    assert events.system_downtime == pytest.approx(right[:, 5], rel=1e-4)


def test_a_switch_that_can_fail_beside_a_dead_spare():
    # Cold, one crew. With the other unit good, the operating one's failure
    # puts the pair down if the switch fails (1 - p) or the spare is dead
    # (p d); after a failed switch the spare is still good, and the unit
    # repaired goes back to work: a fourth state.
    a, m, d, p = 1.0 / LIFE, 1.0 / REPAIR, DEAD, 0.7
    # Both good; one under repair; both failed; down with a good spare. A
    # unit back from repair with the spare good is dead with d, and is then
    # switched away from as the operating unit's failure is.
    on, off, stuck = p * (1 - d), p * d, 1 - p
    Q = np.array(
        [
            [0, a * on, a * off, a * stuck],
            [m, 0, a, 0],
            [0, m * (1 - d), 0, 0],
            [m * (1 - d), m * d * on, m * d * off, 0],
        ]
    )
    Q -= np.diag(Q.sum(axis=1))
    steady = np.linalg.solve(np.vstack([Q.T[:3], np.ones(4)]), [0, 0, 0, 1.0])
    # A dead unit switched away from puts the pair down no more than it is:
    # no failure of the system's but those that leave it down.
    rbd = dead_pair(1, switching_probability=p)
    assert rbd.mean_unavailability() == pytest.approx(
        steady[2] + steady[3], rel=1e-6
    )


def test_a_pair_with_a_unit_that_never_fails_is_up_for_good():
    # Sooner or later a unit that never fails operates.
    life = surv.Weibull.from_params([1000.0, 2.0], lfp_p=0.8)
    repair = surv.Weibull.from_params([50.0, 1.5])
    for crews in (1, None):
        for dormancy in (0.0, 0.5):
            rbd = pair(life, repair, crews, dormancy_factor=dormancy)
            assert rbd.mean_unavailability() == 0.0
            assert rbd.system_failure_frequency() == 0.0
    # Until then it can go down.
    rbd = pair(life, repair, 1)
    early = rbd.expected_events(np.array([3000.0, 1e6, 2e6])).system_failures
    assert 0.0 < early[0] < early[1] == pytest.approx(early[2], rel=1e-9)


def test_a_rare_pair_is_right_and_says_nothing():
    # A Weibull life of shape 3 against repairs of 10 hours: a repair
    # outlasts a life with 6 / (rate x scale)^3, as E[exp(-m X)] is for a
    # short repair, and is then 10 hours more.
    scale = 1e6
    rbd = pair(
        surv.Weibull.from_params([scale, 3.0]),
        surv.Exponential.from_params([0.1]),
        1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = rbd.mean_unavailability()
    mean = surv.Weibull.from_params([scale, 3.0]).mean()
    assert found == pytest.approx(
        6.0 / (0.1 * scale) ** 3 * 10.0 / mean, rel=1e-8
    )


@pytest.mark.parametrize("dormancy", [0.0, 0.5])
def test_a_fixed_life_is_refused_by_name(dormancy):
    fixed = surv.ExactEventTime.from_params([1000.0])
    repair = surv.Weibull.from_params([50.0, 1.5])
    rbd = pair(fixed, repair, 1, dormancy_factor=dormancy)
    with pytest.raises(NotImplementedError, match="its life is a fixed time"):
        rbd.mean_unavailability()
    assert rbd.analysis_routes()["mean_unavailability"].route == "refused"


def test_a_fixed_repair_is_worked_out_in_the_long_run_and_over_time():
    # Up through a life of rate a, a repair of r outlasts it with
    # 1 - exp(-a r), and the pair is down for what is left of it.
    a, r = 1e-3, 50.0
    rbd = pair(
        surv.Weibull.from_params([1.0 / a, 1.0]),
        surv.ExactEventTime.from_params([r]),
        1,
    )
    down = r - (1.0 - np.exp(-a * r)) / a
    ever = down / (1.0 / a + down)
    assert rbd.mean_unavailability() == pytest.approx(ever, rel=1e-8)
    assert rbd.point_unavailability(1e5) == pytest.approx(ever, rel=1e-7)
    # Over time: ``R(t)``, down ``t`` after a repair starts, is ``1 - exp(-a
    # t)`` until it ends, and then what it is from both ready, or from a
    # repair starting, as the other unit has lasted it or not; and from both
    # ready it is ``R`` averaged over when the first of them fails, which was
    # integrated by quadrature.
    np.testing.assert_allclose(
        rbd.point_unavailability(np.array([30.0, 75.0, 100.0, 130.0])),
        [4.411004450e-4, 1.1966717148e-3, 1.2281930647e-3, 1.2268660393e-3],
        rtol=1e-4,
    )
