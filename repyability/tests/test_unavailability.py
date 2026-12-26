"""Unavailability over time to its own precision (#237):
``point_unavailability`` and ``mission_unavailability`` are not
``1 - point_availability`` and ``1 - mission_availability``, which round to
0 below about 1e-16, but agree with them where both are representable."""

import math

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad

from repyability import BetaFactor, CCFGroup, NodeState, RepairableRBD

W, E, LN, FIXED = (
    surv.Weibull.from_params,
    surv.Exponential.from_params,
    surv.LogNormal.from_params,
    surv.ExactEventTime.from_params,
)
PAIR = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
SERIES = [("s", "a"), ("a", "b"), ("b", "t")]
FAIL, MTTR = 1e-9, 8.0


def valve(rate=FAIL, mttr=MTTR):
    return {"reliability": E([rate]), "repairability": E([1 / mttr])}


def one_down(t, rate=FAIL, mttr=MTTR):
    """An exponential unit's probability of being down at ``t``, from new."""
    total = rate + 1 / mttr
    return -(rate / total) * np.expm1(-total * np.asarray(t, float))


def pair_mission(t, rate=FAIL, mttr=MTTR):
    """The mean over ``[0, t]`` of ``one_down`` squared."""
    total = rate + 1 / mttr
    steady = rate / total
    s = total * t
    return steady**2 * (
        1 - 2 * (-np.expm1(-s)) / s + (-np.expm1(-2 * s)) / (2 * s)
    )


def test_a_pair_of_valves_to_its_own_precision():
    pair = RepairableRBD(PAIR, {"a": valve(), "b": valve()})
    times = np.array([0.0, 1.0, 10.0, 100.0, 1000.0, 87600.0])
    got = pair.point_unavailability(times)
    assert got[0] == 0.0
    assert got[1:] == pytest.approx(one_down(times[1:]) ** 2, rel=1e-9)
    for t in (100.0, 8760.0):
        assert pair.mission_unavailability(t) == pytest.approx(
            pair_mission(t), rel=1e-6
        )
    assert pair.mission_unavailability(0.0) == 0.0


def test_a_unit_that_is_down_counts_in_full():
    pair = RepairableRBD(PAIR, {"a": valve(), "b": valve()})
    times = np.array([1.0, 50.0, 500.0])
    assert pair.point_unavailability(times, broken_nodes=["a"]) == (
        pytest.approx(one_down(times), rel=1e-9)
    )
    assert np.all(pair.point_unavailability(times, working_nodes=["a"]) == 0)


def test_a_series_pair_is_the_union():
    series = RepairableRBD(SERIES, {"a": valve(1e-3), "b": valve(2e-3)})
    times = np.array([5.0, 50.0, 5000.0])
    a, b = one_down(times, 1e-3), one_down(times, 2e-3)
    assert series.point_unavailability(times) == pytest.approx(
        a + b - a * b, rel=1e-9
    )


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"repair_crews": 1},
        {"ccf_groups": [CCFGroup(["a", "b"], BetaFactor(0.1))]},
    ],
    ids=["independent", "one repair crew", "a common-cause group"],
)
def test_it_is_one_less_the_availability_where_both_hold(options):
    if options:
        # Shared crews and common causes are worked out by Markov chains,
        # of exponential units; a group's members are alike.
        unit = {"reliability": E([1 / 200]), "repairability": E([0.3])}
        units = {"a": unit, "b": unit}
    else:
        units = {
            "a": {"reliability": W([200, 1.5]), "repairability": LN([1, 0.5])},
            "b": {"reliability": E([1 / 150]), "repairability": E([0.2])},
        }
    rbd = RepairableRBD(PAIR, units, **options)
    times = np.array([0.0, 3.0, 40.0, 400.0])
    down = rbd.point_unavailability(times)
    assert np.all(down >= 0.0)
    # The availability's curves are good to about 1e-6, and its early
    # values' small complements to about 1e-4 of themselves.
    assert down == pytest.approx(
        1 - rbd.point_availability(times), rel=1e-4, abs=1e-9
    )
    for t in (50.0, 400.0):
        assert rbd.mission_unavailability(t) == pytest.approx(
            1 - rbd.mission_availability(t), rel=1e-4, abs=1e-9
        )


def test_an_instant_repair_is_never_down():
    rbd = RepairableRBD(
        PAIR,
        {
            "a": {"reliability": E([1e-3]), "repairability": "instant"},
            "b": valve(1e-3, 10.0),
        },
    )
    assert np.all(rbd.point_unavailability([0.0, 10.0, 1000.0]) == 0.0)
    assert rbd.mission_unavailability(1000.0) == 0.0


def test_the_routes_say_how_each_is_worked_out():
    routes = RepairableRBD(
        PAIR, {"a": valve(), "b": valve()}
    ).analysis_routes()
    for name in ("point_unavailability", "mission_unavailability"):
        assert routes[name].route == routes[name.replace("un", "", 1)].route
    assert not math.isnan(
        RepairableRBD(PAIR, {"a": valve(), "b": valve()}).mean_unavailability()
    )


ONE = [("s", "a"), ("a", "t")]
SAME = E([FAIL])
WRAPPED = {
    "block": (
        {"preventive": {"interval": 100.0, "policy": "block"}},
        {},
        None,
    ),
    "given times": (
        {"preventive": {"replace_at": [100.0, 150.0, 400.0]}},
        {},
        None,
    ),
    "on condition": (
        {
            "preventive": {
                "interval": 100.0,
                "policy": "condition",
                "threshold": 1e-9,
            }
        },
        {},
        None,
    ),
    "block, from a state": (
        {"preventive": {"interval": 100.0, "policy": "block"}},
        {},
        {"a": NodeState(age=70.0, since_scheduled=30.0)},
    ),
    "upgraded in service": (
        {
            "upgrade": {
                "at": 300.0,
                "reliability": SAME,
                "replace_in_service": True,
            }
        },
        {},
        None,
    ),
    "upgraded at its next failure": (
        {"upgrade": {"at": 300.0, "reliability": SAME}},
        {},
        None,
    ),
    "replaced at a shutdown": (
        {"preventive": {"shutdown": "line"}},
        {"shutdowns": {"line": {"period": 200.0, "duration": 0.0}}},
        None,
    ),
}


@pytest.mark.parametrize("name", WRAPPED)
def test_a_small_probability_keeps_its_digits_through_every_wrapping(name):
    # An exponential unit is as good as new at any age: replacing it in no
    # time, on any plan, and upgrading it to the same life change nothing,
    # and its probability of being down is its closed form, as small as it
    # is (one less its availability keeps some 7 digits of it).
    more, system, state = WRAPPED[name]
    rbd = RepairableRBD(
        ONE,
        {"a": {"reliability": SAME, "repairability": E([1 / MTTR]), **more}},
        **system,
    )
    given = {} if state is None else {"state": state}
    times = np.array([50.0, 99.0, 101.0, 200.0, 299.0, 301.0, 450.0, 900.0])
    got = rbd.point_unavailability(times, **given)
    np.testing.assert_allclose(got, one_down(times), rtol=1e-6)
    t = 900.0
    total = FAIL + 1 / MTTR
    mean = FAIL / total * (1 + np.expm1(-total * t) / (total * t))
    assert rbd.mission_unavailability(t, **given) == pytest.approx(
        mean, rel=1e-6
    )


def exponential(**more):
    return {"reliability": E([FAIL]), "repairability": E([1 / MTTR]), **more}


def failed_since(t, rate=FAIL):
    return -np.expm1(-rate * np.asarray(t, float))


def held_by_a_shutdown():
    # Off line for 10 of every 200 hours, and otherwise its closed form.
    times = np.array([2.0, 50.0, 199.0, 213.0, 390.0])
    rbd = RepairableRBD(
        ONE,
        {"a": {"reliability": E([1e-14]), "repairability": E([1 / MTTR])}},
        shutdowns={"line": {"period": 200.0, "duration": 10.0}},
    )
    return rbd, times, one_down(times, 1e-14)


def tested():
    # Tested for 2 hours every 100, and repaired in no time: soon after 0,
    # or after a test, it is down if it has failed since.
    soon = 1e-3
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": E([FAIL]),
                "repairability": FIXED([0.0]),
                "inspection": {"interval": 100.0, "duration": FIXED([2.0])},
            }
        },
    )
    times = np.array([0.0, 102.0, 302.0]) + soon
    return rbd, times, np.full(3, failed_since(soon))


def one_crew():
    # A pair, one of them waiting: the first failed at some ``u``, at twice
    # the rate, and is still in its repair at ``t``, and the other failed
    # since; or the first is back, and the other in its repair.
    times, mu = np.array([5.0, 50.0, 500.0]), 1 / MTTR
    gone = np.exp(-mu * times)
    rbd = RepairableRBD(
        PAIR, {"a": exponential(), "b": exponential()}, repair_crews=1
    )
    by_hand = 2 * FAIL**2 / mu * ((1 - gone) / mu - times * gone)
    return rbd, times, by_hand


def common_cause():
    # Struck together, a ten-millionth of their failures, and neither back;
    # or failed one by one.
    beta = 1e-7
    times, mu = np.array([5.0, 50.0, 500.0]), 1 / MTTR
    rbd = RepairableRBD(
        PAIR,
        {"a": exponential(), "b": exponential()},
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(beta))],
    )
    struck = beta * FAIL * (1 - np.exp(-2 * mu * times)) / (2 * mu)
    return rbd, times, struck + (FAIL * (1 - np.exp(-mu * times)) / mu) ** 2


def standby_pair():
    # A cold spare, one repair at a time: the first failed ``u`` ago, is
    # still in its repair, and the spare has failed since. Every repair is
    # over by the first of the times.
    times, repair = np.array([50.0, 500.0]), W([9.0, 3.0])
    since = quad(lambda u: u * repair.sf(u), 0.0, times[0])[0]
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": E([FAIL]),
                "repairability": repair,
                "standby": {"units": 2, "k": 1},
            }
        },
        repair_crews=1,
    )
    return rbd, times, np.full(2, FAIL**2 * since)


@pytest.mark.parametrize(
    "case",
    [held_by_a_shutdown, tested, one_crew, common_cause, standby_pair],
    ids=lambda case: case.__name__,
)
def test_a_small_probability_keeps_its_digits_in_every_kind_of_curve(case):
    # Of 1e-12 or less: one less the probability of being up would keep
    # four digits of it, or none.
    rbd, times, by_hand = case()
    assert by_hand.max() < 1e-11
    np.testing.assert_allclose(
        rbd.point_unavailability(times), by_hand, rtol=1e-5
    )


def test_a_part_s_time_failed_is_integrated_to_its_own_size():
    # Replaced every 300 hours for 5, the 33 times by 10,000, it is in
    # service for 9,835 of them, and down for half an hour a failure, but
    # for what is left of a repair at the end: however few those are beside
    # the hours its replacements take.
    rate, mend = 1e-12, 0.5
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": E([rate]),
                "repairability": E([1 / mend]),
                "preventive": {
                    "interval": 300.0,
                    "policy": "block",
                    "duration": FIXED([5.0]),
                },
            }
        },
    )
    events = rbd.expected_events(10_000.0)
    assert events.node_unplanned_downtime["a"] == pytest.approx(
        rate * mend * (9835.0 - mend), rel=1e-6, abs=0.0
    )
    assert events.node_downtime["a"] == pytest.approx(165.0, rel=1e-9)


def test_an_upgrade_of_a_unit_with_a_lognormal_repair():
    # Failures at a constant 1e-12 an hour, each repaired in a lognormal
    # time: down with probability 1e-12 times its mean once 0.1 has passed.
    life, repair = W([1e12, 1.0]), LN([0.1, 0.1])
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": life,
                "repairability": repair,
                "upgrade": {
                    "at": 300.0,
                    "reliability": life,
                    "replace_in_service": True,
                },
            }
        },
    )
    expected = 1e-12 * np.exp(0.1 + 0.1**2 / 2)
    np.testing.assert_allclose(
        rbd.point_unavailability([50.0, 150.0, 299.0, 302.0, 400.0]),
        expected,
        rtol=1e-6,
    )


@pytest.mark.parametrize("longer", [1e3, 1e5])
def test_a_small_unavailability_is_followed_until_it_has_settled(longer):
    # A life of a small spread: its renewals still swing after 20 of them.
    # Down for a repair of 1e-9 or longer: the same curve, over the repair.
    def swings(mean):
        rbd = RepairableRBD(
            ONE,
            {
                "a": {
                    "reliability": W([1000.0, 10.0]),
                    "repairability": LN([np.log(mean), 0.1]),
                }
            },
        )
        times = [8500.0, 9000.0, 9500.0, 12000.0, 15000.0, 20000.0]
        return rbd.point_unavailability(times) / mean

    np.testing.assert_allclose(swings(1e-9), swings(longer * 1e-9), rtol=1e-6)
