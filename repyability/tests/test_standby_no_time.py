"""Standby pairs of whose repairs a share takes no time (a repair model's
``f0``, or what it has below 0).

Such a repair is over as soon as whatever fails at the same instant has
failed: the pair may fail then, though it is down for no time. The right
values are a chain's (``accuracy.standby_pairs.Standby``, in which it is a
state left at once), here checked against one worked by hand, and a plain
simulation's.

By hand, exponential lives (rate ``a``) and repairs (rate ``m``, a share ``z``
of no time), a sure switch and no unit dead on arrival: both units good, one
under repair, both failed. The pair leaves the first at ``(1 + w) a``, ``w``
the spare's pace, but for ``z`` of the times, and the second at ``a`` each a
failure of the pair, but is down after ``1 - z`` of them: with a crew each the
unit that failed is mended at once. One crew has the other's repair to end
first, and then takes no time over this one ``z`` of the times.
"""

import functools

import numpy as np
import pytest
import surpyval as surv

from repyability import RepairableRBD
from repyability.tests.accuracy.standby_pairs import Standby, down
from repyability.tests.accuracy.systems import Stages

A, M = 1 / 1000.0, 1 / 300.0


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


@pytest.mark.parametrize("crews", [1, 2])
@pytest.mark.parametrize("pace", [0.0, 0.3])
@pytest.mark.parametrize("z", [0.0, 0.3, 0.5])
def test_the_chain_of_the_problems_against_one_by_hand(z, pace, crews):
    if crews == 1:
        # From both failed one repair ends, and the next takes time or not.
        up_again = [M * z, M * (1 - z)]
        falls = A
    else:
        up_again = [0.0, 2 * M]
        falls = A * (1 - z)
    leaves = (1 + pace) * A * (1 - z)
    # The balance of the three states' long-run chances.
    rates = np.array(
        [
            [-leaves, M, up_again[0]],
            [leaves, -M - falls, up_again[1]],
            [1.0, 1.0, 1.0],
        ]
    )
    good, one, both = np.linalg.solve(rates, [0.0, 0.0, 1.0])
    units = Standby(
        Stages(((1.0, 1, A),)),
        Stages(((1.0, 1, M),), at_once=z),
        ageing=pace,
        crews=crews,
    )
    ever = units.chain().long_run()
    assert ever["downtime"] == pytest.approx(both, rel=1e-12)
    assert ever["pair"] == pytest.approx(one * A, rel=1e-12)
    rbd = units.rbd()
    assert rbd.mean_unavailability() == pytest.approx(both, rel=1e-6)
    assert rbd.system_failure_frequency() == pytest.approx(one * A, rel=1e-6)


@pytest.mark.parametrize("unit", [1.0, 1e-4])
@pytest.mark.parametrize("dead", [0.0, 0.3])
@pytest.mark.parametrize(
    "pace, crews, switch",
    [
        (0.0, 1, 1.0),
        (0.0, 1, 0.8),
        (0.0, 2, 1.0),
        (0.0, 2, 0.8),
        (0.3, 1, 1.0),
        (0.3, 2, 1.0),
    ],
)
def test_over_time_and_for_ever_as_the_chain(pace, crews, switch, dead, unit):
    if unit != 1.0 and (dead or switch < 1.0):
        pytest.skip("one of each kind in another unit")
    units = Standby(
        Stages(((1.0, 2, 2 * A / unit),), at_once=dead),
        Stages(((1.0, 1, M / unit),), at_once=0.4),
        ageing=pace,
        crews=crews,
        switches=switch,
    )
    rbd, chain = units.rbd(), units.chain()
    steps, step = np.array([1, 64, 512, 2048, 16384]), unit * 2.0**-3
    at, t = chain.follow(steps, step), steps * step
    events = rbd.expected_events(t)
    for found, right in (
        (rbd.point_unavailability(t), at.probability(down)),
        (rbd.mission_unavailability(t), at.count("downtime") / t),
        (events.system_failures, at.count("pair")),
        (events.node_corrective["pair"], at.count("units")),
    ):
        assert found == pytest.approx(right, rel=3e-4, abs=0)
    ever = chain.long_run()
    assert rbd.mean_unavailability() == pytest.approx(
        ever["downtime"], rel=1e-6
    )
    assert rbd.system_failure_frequency() == pytest.approx(
        ever["pair"], rel=1e-6
    )


@functools.lru_cache(None)
def a_repair(wait):
    shares = {"gamma": wait} if wait else {}
    return surv.Exponential.from_params([M], f0=0.4, **shares)


@pytest.mark.parametrize("crews", [None, 1])
@pytest.mark.parametrize("pace", [0.0, 0.3])
def test_repairs_of_no_time_or_a_guaranteed_one_against_simulation(
    pace, crews
):
    # The rest of the repairs take 200 h or more, and the lives, but for the
    # dead on arrival, 300: the kinds the chain does not have.
    life = surv.Weibull.from_params([700.0, 2.0], gamma=300.0, f0=0.3)
    rbd = pair(life, a_repair(200.0), crews, dormancy_factor=pace)
    t, runs = 1500.0, 6000
    run = rbd.availability(
        t, mc_samples=runs, seed=4, engine="python", control_variate=False
    )
    with np.testing.suppress_warnings() as quiet:
        quiet.filter(UserWarning)  # how far out it may be just after 300 h
        events = rbd.expected_events(t)
        unavailability = rbd.mission_unavailability(t)
    assert run.system_failures / runs == pytest.approx(
        float(np.ravel(events.system_failures)[0]), rel=0.06
    )
    assert run.system_downtime / runs / t == pytest.approx(
        float(np.ravel(unavailability)[0]), rel=0.08
    )


@pytest.mark.parametrize("tiny", [1e-9, 1e-4])
def test_repairs_too_short_for_any_grid_are_as_those_of_no_time(tiny):
    # Beside units dead on arrival: a cold pair with a crew each was 4% off.
    life = Stages(((1.0, 2, 2 * A),), at_once=0.3)
    units = Standby(life, Stages(((0.5, 1, 1 / tiny), (0.5, 1, M))))
    ever, rbd = units.chain().long_run(), units.rbd()
    assert rbd.mean_unavailability() == pytest.approx(
        ever["downtime"], rel=1e-5
    )
    assert rbd.system_failure_frequency() == pytest.approx(
        ever["pair"], rel=1e-5
    )


@pytest.mark.parametrize("switch", [1.0, 0.8])
def test_a_dead_unit_fails_the_pair_however_long_the_others_last(switch):
    # Repairs are nearly all over by the 2,000 h that a unit lasts if it is
    # not dead on arrival (0.3). So with the switch sure the pair fails if
    # the unit switched in is dead, and then as each put in as the other's
    # repair starts is: 0.3 / 0.7 times a cycle. Its frequency was next to 0,
    # as if no unit dead could be switched in while a repair goes on.
    dead = 0.3
    life = surv.Weibull.from_params([800.0, 2.0], gamma=2000.0, f0=dead)
    repair = surv.Exponential.from_params([1 / 50.0])
    rbd = pair(life, repair, 1, switching_probability=switch)
    lasts = 2000.0 + 800.0 * np.sqrt(np.pi) / 2
    # The pair's failures from the end of a life that lasted to the next that
    # does: each switch that fails is one, and the unit is then put in again
    # with the other ready; and each dead unit put in beside a repair is.
    beside = dead / (1 - dead)
    x = (switch * beside + 1 - switch) / (1 - (1 - switch) * dead)
    hours = lasts + x * 50.0
    assert rbd.system_failure_frequency() == pytest.approx(x / hours, rel=1e-6)
    assert rbd.mean_unavailability() == pytest.approx(
        x * 50.0 / hours, rel=1e-6
    )
