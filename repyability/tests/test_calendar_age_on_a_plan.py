"""The age of a unit repaired imperfectly, on a duty plan that changes over
time: a task on the calendar counts its time in service since it was renewed,
and one in operating time what the plan has run of that, whatever fails in
between. With repairs in no time the replacements fall on dates that no
failure moves, so every simulation has the same ones, worked out by hand."""

import math

import numpy as np
import pytest
import surpyval as surv

from repyability import (
    NonRepairable,
    Opportunities,
    Opportunity,
    RepairableRBD,
)
from repyability.rbd import _event_loop
from repyability.schedule import DutySchedule

E = surv.Exponential.from_params
FIXED = surv.ExactEventTime.from_params
ONE = [("in", "unit"), ("unit", "out")]
#: As bad as old after each failure, one every 2 h of running.
OFTEN = {
    "reliability": E([0.5]),
    "repairability": "instant",
    "repair": {"model": "kijima1", "q": 1.0},
}
#: Runs to 10 h, stands still to 20 h, and runs on.
STANDS = DutySchedule("hours", (0.0, 10.0, 20.0), (1.0, 0.0, 1.0))
#: Sixty days of 8 h run and 16 h stood.
DAYS = DutySchedule(
    "hours",
    tuple(float(24 * d + h) for d in range(60) for h in (0, 8)),
    (1.0, 0.0) * 60,
)


def replaced(preventive, times, duty=STANDS, **options):
    """How many planned replacements each of 50 simulations has had by each
    of ``times``: the same in every one."""
    spec = {**OFTEN, "preventive": {"cost": 1.0, **preventive}}
    if duty is not None:
        spec["duty"] = duty
    rbd = RepairableRBD(ONE, {"unit": spec}, **options)
    return spent(rbd, times)


def spent(rbd, times):
    """What each simulation has cost by each of ``times``."""
    out = []
    for t in times:
        cost = rbd.cost(
            t, mc_samples=50, seed=1, engine="python", control_variate=False
        )
        assert np.ptp(cost.samples) == 0.0
        out.append(cost.sample_mean)
    return out


def test_every_7_h_of_the_calendar():
    dates = [7.0 * k for k in range(1, 8)]
    before = [d - 0.01 for d in dates]
    after = [d + 0.01 for d in dates]
    assert replaced({"policy": "age", "interval": 7.0}, before) == [
        *range(0, 7)
    ]
    assert replaced({"policy": "age", "interval": 7.0}, after) == [
        *range(1, 8)
    ]


def test_every_100_h_of_the_calendar_in_day_shifts():
    task = {"policy": "age", "interval": 100.0}
    assert replaced(task, [99.0, 101.0, 699.0, 1399.0], DAYS) == [0, 1, 6, 13]


def test_every_7_h_of_running():
    """At 7 h, at 14 h of running (24 h) and at 21 (31 h)."""
    task = {"policy": "age", "interval": 7.0, "basis": "operating"}
    times = [6.9, 7.1, 23.9, 24.1, 30.9, 31.1]
    assert replaced(task, times) == [0, 1, 1, 2, 2, 3]


@pytest.mark.parametrize("duty", [None, STANDS], ids=["off", "on a plan"])
def test_at_a_shut_once_old_enough(duty):
    """At the shuts, every 7 h, from 10 h of the calendar old: at the second
    after each replacement, 14, 28 and 42 h."""
    task = {"shutdown": "stop", "older_than": 10.0}
    shuts = {"stop": {"period": 7.0, "duration": 0.0}}
    times = [13.9, 14.1, 27.9, 28.1, 41.9, 42.1]
    right = [0, 1, 1, 2, 2, 3]
    assert replaced(task, times, duty, shutdowns=shuts) == right


def test_at_a_shut_once_it_has_run_long_enough():
    """From 9 h of running old: 10 by the shut at 14 h, and 15 more by the
    one at 35 h (8 by 28 h); then 14 more at 49 h."""
    task = {"shutdown": "stop", "older_than": 9.0, "basis": "operating"}
    shuts = {"stop": {"period": 7.0, "duration": 0.0}}
    times = [13.9, 14.1, 34.9, 35.1, 48.9, 49.1]
    assert replaced(task, times, shutdowns=shuts) == [0, 1, 1, 2, 2, 3]


@pytest.mark.parametrize("basis", ["calendar", "operating"])
def test_early_at_a_shut(basis):
    """Its own task far off, on either clock: renewed at the shut from 10 h
    of the calendar old, as above."""
    task = {"policy": "age", "interval": 1000.0, "basis": basis}
    stop = {"period": 7.0, "duration": 0.0, "opportunistic": 10.0}
    times = [13.9, 14.1, 27.9, 28.1, 41.9, 42.1]
    right = [0, 1, 1, 2, 2, 3]
    assert replaced(task, times, shutdowns={"stop": stop}) == right


def test_on_a_calendar_policy():
    """At the shut every 7 h once the policy's threshold is reached: at the
    dates it gives for units put in at each other's replacement."""
    shuts = Opportunities([Opportunity("shut", period=7.0)], any_day=False)
    part = NonRepairable(
        surv.Weibull.from_params([25.0, 3.0]),
        unplanned_cost=10.0,
        opportunity_cost=2.0,
    )
    policy = part.optimal_opportunity_policy(shuts)
    dates = [0.0]
    for _ in range(4):
        dates.append(policy._next_planned(dates[-1], dates[-1])[0])
    assert dates == pytest.approx([0.0, 14.0, 28.0, 42.0, 56.0])
    times = [d + side for d in dates[1:] for side in (-0.01, 0.01)]
    task = {"policy": "calendar", "calendar": policy}
    spec = {**OFTEN, "preventive": task, "duty": STANDS}
    # (Each at its price in a shut, 2.)
    rbd = RepairableRBD(ONE, {"unit": spec})
    assert spent(rbd, times) == [0, 2, 2, 4, 4, 6, 6, 8]


@pytest.mark.parametrize("basis", ["calendar", "operating"])
def test_the_time_in_repair_is_no_age(basis):
    """Each life that a unit has had since it was renewed counts for the
    time it took, on the calendar or run, and its repairs for none."""
    spec = {
        **OFTEN,
        "repairability": FIXED([3.0]),
        "duty": STANDS,
        "preventive": {"policy": "age", "interval": 500.0, "basis": basis},
    }
    rbd = RepairableRBD(ONE, {"unit": spec})
    np.random.seed(1)
    source = _event_loop._own_sources(rbd, {})["unit"]
    plan = rbd.components["unit"].reliability
    clock = rbd._preventive["unit"].clock
    assert (clock is None) == (basis == "calendar")
    source.reset()
    t = served = ran = 0.0
    for _ in range(12):
        _event_loop._clock(source, t)
        life, _ = source.next_event()
        served += life
        ran += plan.operating(t + life) - plan.operating(t)
        repair, _ = source.next_event()
        t += life + repair
        start = source.renewed_before(t, clock is not None)
        if clock is None:
            assert t - start == pytest.approx(served)
        else:
            assert plan.operating(t) - plan.operating(start) == (
                pytest.approx(ran)
            )
    assert not math.isclose(served, ran)
    source.maintained(t)
    assert source.renewed_before(t, False) == t
