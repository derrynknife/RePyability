"""A plan's value kept current as events come in
(``RepairableRBD.value_now``, UC-132).

Checked against closed forms (an exponential unit with and without repair
times; a life spread evenly over an interval, whose renewals are known), by
counting dates (a unit that cannot fail), against ``plan_vs_actual`` on the
same history, and by a relation that holds at every moment for any lives:
what an hour with nothing happening gains is the chance of each thing that
could have happened in it, times what it would have lost.
"""

import json
import math
import random

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad

from repyability import (
    BlockPolicy,
    FunctionalDependency,
    MarkovComponent,
    NodeState,
    PlanEvent,
    Prices,
    RepairableRBD,
    Timeline,
    UnitPlan,
    ValueSchedule,
)
from repyability.rbd.routes import Refused

W = surv.Weibull.from_params
E = surv.Exponential.from_params
L = surv.LogNormal.from_params

ONE = [("s", "a"), ("a", "t")]
PAIR = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]


def one(reliability, repairability="instant", **more):
    downtime = more.pop("downtime_cost_rate", 0.0)
    return RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": reliability,
                "repairability": repairability,
                **more,
            }
        },
        downtime_cost_rate=downtime,
    )


def failed(at, node="a", **more):
    return PlanEvent(at, "failed", node, **more)


def restored(at, node="a", **more):
    return PlanEvent(at, "restored", node, **more)


def replaced(at, node="a", **more):
    return PlanEvent(at, "replaced", node, **more)


def effects(value):
    """Its lines as (time, what, effect), None for time passing."""
    return [
        (line.at, line.event and line.event.what, line.effect)
        for line in value.lines
    ]


def adds_up(value):
    """The lines run from 0 to now, one from the end of the one before, each
    its money and its outlook, and together the whole change."""
    npv, at = value.plan_npv, 0.0
    for line in value.lines:
        assert line.start == at or line.event is not None
        at = line.at
        npv += line.effect
        np.testing.assert_allclose(line.npv, npv, rtol=1e-12)
        np.testing.assert_allclose(
            line.effect, line.cash + line.outlook, atol=1e-9 * abs(npv)
        )
    assert at == value.now
    np.testing.assert_allclose(value.npv, npv, rtol=1e-12)
    np.testing.assert_allclose(
        value.change, value.npv - value.plan_npv, atol=1e-9 * abs(npv)
    )
    np.testing.assert_allclose(
        value.npv, value.so_far + value.rest_npv, rtol=1e-12
    )
    np.testing.assert_allclose(
        value.time_passed + sum(value.by_component.values()),
        value.change,
        atol=1e-9 * abs(npv),
    )
    return value


# -- one unit, by closed forms -----------------------------------------------


@pytest.mark.parametrize("rate", [0.0, 1e-4])
def test_a_pump_that_does_not_age(rate):
    # The guide's: 500 a failure, one in 1,000 h, 5,000 h, bought for 2,000.
    pump = one(E([1e-3]), replace_cost=500.0, acquisition_cost=2000.0)

    def left(t):  # what the failures from t on are expected to cost
        if rate == 0.0:
            return -0.5 * (5000.0 - t)
        return -0.5 / rate * (math.exp(-rate * t) - math.exp(-rate * 5000.0))

    value = adds_up(
        pump.value_now(
            [failed(800.0, paid=620.0)], 2000.0, 5000.0, discount_rate=rate
        )
    )
    paid = -620.0 * math.exp(-800.0 * rate)
    np.testing.assert_allclose(value.plan_npv, -2000.0 + left(0.0))
    expected = [left(800.0) - left(0.0), paid, left(2000.0) - left(800.0)]
    assert [(at, what) for at, what, _ in effects(value)] == [
        (800.0, None),
        (800.0, "failed"),
        (2000.0, None),
    ]
    np.testing.assert_allclose([e for *_, e in effects(value)], expected)
    np.testing.assert_allclose(value.so_far, -2000.0 + paid)
    np.testing.assert_allclose(value.undiscounted_so_far, -2620.0)
    np.testing.assert_allclose(value.rest_npv, left(2000.0))
    np.testing.assert_allclose(
        value.rest.npv, left(2000.0) * math.exp(2000.0 * rate)
    )
    np.testing.assert_allclose(value.by_component["a"], paid)
    assert value.states == {"a": NodeState(age=1200.0)}
    assert value.assumed == {}
    # Unrecorded prices are the plan's.
    plain = pump.value_now([failed(800.0)], 2000.0, 5000.0)
    np.testing.assert_allclose(plain.by_component["a"], -500.0)


def test_a_repair_that_takes_time_step_by_step():
    # Up and down at constant rates: from either, the chance of being up s
    # later is the long run's and an exponential's.
    fails, mends, rate, end = 1e-3, 0.1, 2e-4, 6000.0
    both = fails + mends
    unit = one(
        E([fails]),
        E([mends]),
        repair_cost=500.0,
        downtime_cost=8.0,
        downtime_cost_rate=12.0,
    )

    def paid_over(x, T):  # the integral of exp(-x s) to T
        return -math.expm1(-x * T) / x

    def left(t, up):
        T = end - t
        settled, all_of_it = mends / both, paid_over(rate, T)
        lost = (settled - 1.0 if up else settled) * paid_over(rate + both, T)
        works = settled * all_of_it - lost
        flow = (3.0 - 500.0 * fails) * works - 20.0 * (all_of_it - works)
        return math.exp(-rate * t) * flow

    def over(a, b, per_hour):
        return per_hour * (math.exp(-rate * a) - math.exp(-rate * b)) / rate

    value = adds_up(
        unit.value_now(
            [failed(700.0), restored(706.0)],
            2000.0,
            end,
            discount_rate=rate,
            value_rate=3.0,
        )
    )
    np.testing.assert_allclose(value.plan_npv, left(0.0, True), rtol=1e-9)
    expected = [
        over(0.0, 700.0, 3.0) + left(700.0, True) - left(0.0, True),
        -500.0 * math.exp(-0.14) + left(700.0, False) - left(700.0, True),
        over(700.0, 706.0, -20.0) + left(706.0, False) - left(700.0, False),
        left(706.0, True) - left(706.0, False),
        over(706.0, 2000.0, 3.0) + left(2000.0, True) - left(706.0, True),
    ]
    np.testing.assert_allclose(
        [e for *_, e in effects(value)], expected, rtol=1e-6
    )
    assert [line.event is None for line in value.lines] == [1, 0, 1, 0, 1]
    # Asked while it is down.
    down = unit.value_now([failed(700.0)], 703.0, end)
    assert down.states["a"] == NodeState(alive=False, down_for=3.0)


def spread(span=1000.0, cost=1000.0, **more):
    """A unit that lasts anything up to ``span``, each time as likely, new
    again at each failure for ``cost``."""
    return one(surv.Uniform.from_params([0, span]), replace_cost=cost, **more)


def costs(age, T):
    """The expected cost of its failures in the next ``T`` hours at an age,
    at 1,000 each, where ``T`` is less than the 1,000 h it can last: a new
    one's renewals are ``exp(t / 1000) - 1``."""
    lasts = min(T, 1000.0 - age)
    return (
        1000.0
        * 1000.0
        / (1000.0 - age)
        * (math.exp(T / 1000.0) - math.exp((T - lasts) / 1000.0))
    )


def test_a_plan_that_starts_with_the_unit_down():
    # Down for 5 h already, and back 30 h on, which are paid for by the hour.
    fails, mends, hour = 1e-3, 0.1, 90.0
    either = fails + mends

    def down(T, first):
        """The hours down of the next T, from up (0) or down (1)."""
        steady = fails / either
        settling = -math.expm1(-either * T) / either
        return steady * T + (first - steady) * settling

    unit = one(E([fails]), E([mends]), downtime_cost_rate=hour)
    start = {"a": NodeState(alive=False, down_for=5.0)}
    value = adds_up(
        unit.value_now([restored(30.0)], 100.0, 1000.0, start_state=start)
    )
    np.testing.assert_allclose(value.so_far, -hour * 30.0)
    np.testing.assert_allclose(
        [value.plan_npv, value.rest_npv],
        [-hour * down(1000.0, 1), -hour * down(900.0, 0)],
        rtol=1e-6,
    )


@pytest.mark.parametrize("policy", ["block", "age"])
@pytest.mark.parametrize(
    "every, horizon, dates, done",
    [(1 / 12, 1.0, 11, 7), (0.7, 2.1, 3, 1)],
    ids=["at the end", "just before it"],
)
def test_a_plan_kept_to_the_day_is_worth_what_it_was(
    policy, every, horizon, dates, done
):
    # A unit that cannot fail, replaced on dates, one of them at the very end
    # of the plan (or, by its last digits, just before it): it is outside it,
    # or in it, whatever day the plan is valued on. It earns all the time, at
    # one rate and then at another.
    unit = one(
        W([1e9, 3.0]),
        preventive={"interval": every, "policy": policy, "cost": 100.0},
    )
    history = [replaced(k * every) for k in range(1, done + 1)]
    value = adds_up(
        unit.value_now(
            history,
            (done + 0.4) * every,
            horizon,
            value_rate=ValueSchedule([0.0, 0.5], [30.0, 40.0]),
        )
    )
    worth = 30.0 * 0.5 + 40.0 * (horizon - 0.5) - 100.0 * dates
    np.testing.assert_allclose(value.plan_npv, worth)
    np.testing.assert_allclose([line.npv for line in value.lines], worth)


def test_a_unit_that_wears_out_is_worth_more_once_it_has_failed():
    unit = spread()
    history = [failed(300.0), PlanEvent(400.0, "aged", "a", age=250.0)]
    value = adds_up(unit.value_now(history, 500.0, 900.0))
    np.testing.assert_allclose(value.plan_npv, -costs(0.0, 900.0), rtol=1e-5)
    expected = [
        costs(0.0, 900.0) - costs(300.0, 600.0),
        -1000.0 + costs(300.0, 600.0) - costs(0.0, 600.0),
        costs(0.0, 600.0) - costs(100.0, 500.0),
        costs(100.0, 500.0) - costs(250.0, 500.0),
        costs(250.0, 500.0) - costs(350.0, 400.0),
    ]
    assert expected[1] > -1000.0  # new again: that much is had back
    np.testing.assert_allclose(
        [e for *_, e in effects(value)], expected, rtol=1e-4
    )
    assert value.states["a"].age == 350.0


def test_a_used_unit_put_in_is_as_old_as_it_is():
    unit = spread()
    fitted = unit.value_now([failed(300.0, age=200.0)], 300.0, 900.0)
    np.testing.assert_allclose(
        fitted.lines[-1].effect,
        -1000.0 + costs(300.0, 600.0) - costs(200.0, 600.0),
        rtol=1e-4,
    )
    # Back from work that took 10 h with a used part in it.
    ten = surv.ExactEventTime.from_params(10.0)
    slow = one(W([1000.0, 3.0]), ten, replace_cost=50.0)
    back = [failed(300.0), restored(310.0, age=200.0)]
    mended = slow.value_now(back, 350.0, 900.0)
    assert mended.states["a"] == NodeState(age=240.0)
    # From a state at the start, and a unit with a life of its own.
    used = unit.value_now([], 0.0, 900.0, start_state={"a": NodeState(age=50)})
    np.testing.assert_allclose(used.plan_npv, -costs(50.0, 900.0), rtol=1e-4)
    own = surv.Uniform.from_params([0, 2000])
    start = {"a": NodeState(age=500.0, model=own)}
    kept = unit.value_now([], 100.0, 400.0, start_state=start)
    assert kept.states["a"] == NodeState(age=600.0, model=own)
    # It fails at 1 / 1,500 an hour of the first 400, then as new ones do.
    np.testing.assert_allclose(
        kept.plan_npv, -1000.0 / 1.5 * math.expm1(0.4), rtol=1e-4
    )
    gone = unit.value_now([failed(100.0)], 100.0, 400.0, start_state=start)
    assert gone.states["a"] == NodeState(age=0.0)
    np.testing.assert_allclose(gone.rest_npv, -costs(0.0, 300.0), rtol=1e-4)


# -- planned replacements ----------------------------------------------------


def dated(**more):
    """A unit that cannot fail in the time looked at, replaced every 800 h
    for 100."""
    task = {"interval": 800.0, "policy": "block", "cost": 100.0, **more}
    return one(W([1e9, 3.0]), replace_cost=7.0, preventive=task)


def moved(at, due):
    return PlanEvent(at, "rescheduled", "a", due=due)


def skipped(at):
    return PlanEvent(at, "skipped", "a")


@pytest.mark.parametrize(
    "history, now, left, spent, due",
    [
        # As planned, whether it is recorded or not: 1,600, 2,400, 3,200.
        ([], 700.0, 4, 0.0, None),
        ([], 1000.0, 3, 100.0, None),
        ([replaced(800.0)], 1000.0, 3, 100.0, None),
        ([replaced(800.0, paid=130.0)], 1000.0, 3, 130.0, None),
        # Early, late, and left out: the calendar stays.
        ([replaced(700.0)], 750.0, 3, 100.0, 850.0),
        ([replaced(900.0)], 1000.0, 3, 100.0, None),
        ([skipped(750.0)], 760.0, 3, 0.0, 840.0),
        ([skipped(750.0)], 1000.0, 3, 0.0, None),
        # Moved: before the next date, onto it, and past it.
        ([moved(750.0, 900.0)], 850.0, 4, 0.0, (50.0, 750.0)),
        ([moved(750.0, 900.0), replaced(900.0)], 950.0, 3, 100.0, None),
        ([moved(750.0, 1600.0)], 850.0, 3, 0.0, None),
        ([moved(750.0, 1700.0)], 850.0, 3, 0.0, 850.0),
        ([moved(750.0, 1700.0), replaced(1700.0)], 1800.0, 2, 100.0, None),
        ([moved(100.0, 500.0)], 300.0, 4, 0.0, (200.0, 1300.0)),
        # Moved twice, and moved and then left out.
        ([moved(100, 500), moved(200, 950)], 600.0, 4, 0.0, (350.0, 1000.0)),
        ([moved(100, 500), skipped(200)], 600.0, 3, 0.0, 1000.0),
        # Two dates gone by with nothing recorded: one done now.
        ([], 1700.0, 2, 100.0, None),
        # A failure on the date, before or after the planned work.
        ([failed(800.0), replaced(800.0)], 900.0, 3, 107.0, None),
        ([replaced(800.0), failed(800.0)], 900.0, 3, 107.0, None),
        ([failed(800.0), skipped(800.0)], 900.0, 3, 7.0, None),
        # Failed after a date on which nothing was recorded, or two: not done.
        ([failed(850.0)], 900.0, 3, 7.0, None),
        ([failed(1700.0)], 1750.0, 2, 7.0, None),
    ],
)
def test_dates_kept_moved_and_left_out(history, now, left, spent, due):
    value = adds_up(dated().value_now(history, now, 4000.0))
    np.testing.assert_allclose(value.plan_npv, -400.0, atol=1e-6)
    np.testing.assert_allclose(value.npv, -100.0 * left - spent, atol=1e-6)
    np.testing.assert_allclose(
        value.rest.cost_by_component["a"], 100.0 * left, atol=1e-6
    )
    state = value.states["a"]
    if due is None:
        assert state.due_in is None
    else:
        np.testing.assert_allclose(state.due_in, due)
    assert state.since_scheduled == now % 800.0


@pytest.mark.parametrize(
    "on_the_date, left, due",
    [
        ([], 3, None),
        ([skipped(800.0)], 3, None),
        ([moved(800.0, 1000.0)], 4, (180.0, 780.0)),
    ],
    ids=["nothing recorded", "left out", "moved"],
)
def test_a_date_on_which_the_unit_is_down(on_the_date, left, due):
    # Down from 750 h to 850: the replacement of 800 is missed, unless it is
    # moved that day, and those from 1,600 on stay.
    unit = one(
        W([1e9, 3.0]),
        surv.ExactEventTime.from_params(100.0),
        replace_cost=7.0,
        preventive={"interval": 800.0, "policy": "block", "cost": 100.0},
    )
    history = [failed(750.0), *on_the_date]
    value = adds_up(unit.value_now(history, 820.0, 4000.0))
    np.testing.assert_allclose(value.npv, -100.0 * left - 7.0, atol=1e-6)
    state = value.states["a"]
    assert (state.alive, state.down_for) == (False, 70.0)
    assert state.since_scheduled == 20.0
    if due is None:
        assert state.due_in is None
    else:
        np.testing.assert_allclose(state.due_in, due)


@pytest.mark.parametrize(
    "start, since",
    [
        (NodeState(age=800.0, since_scheduled=800.0), 300.0),
        (
            NodeState(age=300.0, since_scheduled=300.0, due_in=(0.0, 1300.0)),
            600.0,
        ),
    ],
    ids=["on its calendar", "moved to it"],
)
def test_a_plan_that_starts_on_the_day_of_a_replacement(start, since):
    # Due at 0 and still to be done: with it, five before 4,000 h.
    for history, now, left, spent in (
        ([], 0.0, 5, 0.0),
        ([replaced(0.0)], 0.0, 4, 100.0),
        ([replaced(0.0)], 300.0, 4, 100.0),
        ([skipped(0.0)], 300.0, 4, 0.0),
        ([], 300.0, 5, 0.0),  # late, and taken as done now
    ):
        value = adds_up(
            dated().value_now(history, now, 4000.0, start_state={"a": start})
        )
        np.testing.assert_allclose(value.plan_npv, -500.0, atol=1e-6)
        np.testing.assert_allclose(value.npv, -100.0 * left - spent, atol=1e-6)
        np.testing.assert_allclose(value.so_far, -spent)
    assert value.states["a"].since_scheduled == since
    assert value.assumed == {"a": "replaced"}


def test_a_replacement_at_an_age_follows_the_unit():
    # Replaced at 800 h of age for 100: the uniform life, as before.
    unit = spread(preventive={"interval": 800.0, "cost": 100.0})

    def planned(age, due, T):  # one more replacement within T at most
        """What T hours cost a unit of an age whose replacement is in due
        hours (due <= T <= due + 800)."""
        if due >= T:
            return costs(age, T)
        reached = 1.0 - due / (1000.0 - age)
        first = costs(age, T) - reached * costs(age + due, T - due)
        return first + reached * (100.0 + costs(0.0, T - due))

    now = adds_up(unit.value_now([], 600.0, 1000.0))
    np.testing.assert_allclose(
        now.rest_npv, -planned(600.0, 200.0, 400.0), rtol=1e-4
    )
    # Replaced early: due again at the new one's own age, past the end.
    early = unit.value_now([replaced(600.0)], 700.0, 1000.0)
    np.testing.assert_allclose(early.so_far, -100.0)
    np.testing.assert_allclose(early.rest_npv, -costs(100.0, 300.0), rtol=1e-4)
    # Put off, and left out (due at 1,600 h of age, which none reaches).
    late = unit.value_now([moved(650.0, 900.0)], 700.0, 1000.0)
    np.testing.assert_allclose(
        late.rest_npv, -planned(700.0, 200.0, 300.0), rtol=1e-4
    )
    assert late.states["a"] == NodeState(age=700.0, due_in=200.0)
    out = unit.value_now([skipped(650.0)], 700.0, 1000.0)
    np.testing.assert_allclose(out.rest_npv, -costs(700.0, 300.0), rtol=1e-4)
    assert out.states["a"].due_in == 900.0
    # Its age read off a meter moves its date, unless it was moved itself.
    read = PlanEvent(650.0, "aged", "a", age=500.0)
    slow = unit.value_now([read], 700.0, 1000.0)
    np.testing.assert_allclose(
        slow.rest_npv, -planned(550.0, 250.0, 300.0), rtol=1e-4
    )
    both = unit.value_now([moved(640.0, 900.0), read], 700.0, 1000.0)
    assert both.states["a"] == NodeState(age=550.0, due_in=200.0)
    # The next unit's is the policy's own again.
    failed_since = unit.value_now(
        [moved(640.0, 900.0), failed(660.0)], 700.0, 1000.0
    )
    assert failed_since.states["a"] == NodeState(age=40.0)


def test_what_the_history_leaves_open_the_plan_settles():
    # Overdue, it is taken as done now: so doing it when it is due, at the
    # plan's price, changes nothing.
    unit = spread(preventive={"interval": 800.0, "cost": 100.0})
    due = unit.value_now([], 800.0, 1000.0)
    assert due.assumed == {"a": "replaced"}
    assert due.states["a"] == NodeState(age=0.0)
    np.testing.assert_allclose(due.rest_npv, due.rest.npv - 100.0)
    done = unit.value_now([replaced(800.0)], 800.0, 1000.0)
    assert done.assumed == {}
    np.testing.assert_allclose(done.lines[-1].effect, 0.0, atol=1e-9)
    np.testing.assert_allclose(done.npv, due.npv, rtol=1e-12)
    # Repairs of 10 h: one that has gone on for 14 is taken as over now.
    ten = surv.ExactEventTime.from_params(10.0)
    slow = one(W([1000.0, 3.0]), ten, replace_cost=50.0)
    during = slow.value_now([failed(500.0)], 504.0, 2000.0)
    assert during.assumed == {}
    assert during.states["a"] == NodeState(alive=False, down_for=4.0)
    after = slow.value_now([failed(500.0)], 514.0, 2000.0)
    assert after.assumed == {"a": "restored"}
    assert after.states["a"] == NodeState(age=0.0)
    np.testing.assert_allclose(
        slow.value_now([failed(500.0), restored(514.0)], 514.0, 2000.0).npv,
        after.npv,
        rtol=1e-12,
    )


# -- systems -----------------------------------------------------------------


def pair():
    """Two pumps side by side, repaired and replaced in times of their own:
    one at an age, one on dates."""
    return RepairableRBD(
        PAIR,
        {
            "a": {
                "reliability": W([900.0, 2.2]),
                "repairability": L([2.0, 0.6]),
                "repair_cost": 300.0,
                "replace_cost": 200.0,
                "downtime_cost": 2.0,
                "preventive": {
                    "interval": 700.0,
                    "duration": W([8.0, 2.0]),
                    "cost": 150.0,
                },
            },
            "b": {
                "reliability": W([700.0, 1.6]),
                "repairability": L([2.5, 0.4]),
                "replace_cost": 400.0,
                "preventive": {
                    "interval": 600.0,
                    "policy": "block",
                    "duration": L([1.5, 0.3]),
                    "cost": 120.0,
                },
            },
        },
        downtime_cost_rate=90.0,
    )


def steady(**more):
    """Two side by side that do not age and are repaired at a constant rate
    (their chances at any time are exponentials, and so quick to work out)."""
    return RepairableRBD(
        PAIR,
        {
            "a": {
                "reliability": E([1e-3]),
                "repairability": E([0.1]),
                "repair_cost": 300.0,
                "replace_cost": 200.0,
                "downtime_cost": 2.0,
            },
            "b": {
                "reliability": E([2e-3]),
                "repairability": E([0.05]),
                "replace_cost": 400.0,
            },
        },
        downtime_cost_rate=90.0,
        **more,
    )


#: What happened to those that do not age, to 1,500 h, both down from 505.
HISTORY = [
    failed(500.0, "a"),
    failed(505.0, "b"),
    restored(512.0, "a"),
    restored(520.0, "b"),
    failed(1490.0, "b"),
]


def logs(end, a, b=((), ())):
    """The outage logs of ``a`` and ``b``, each its changes and which of them
    are planned."""
    return {
        node: Timeline(changes, end, planned=planned)
        for node, (changes, planned) in {"a": a, "b": b}.items()
    }


@pytest.mark.parametrize(
    "system, history, now, record, terms",
    [
        (
            pair,
            [failed(310.0, "a"), restored(318.0, "a"), replaced(600.0, "b")],
            603.0,
            (([310.0, 318.0], [False, False]), ([600.0], [True])),
            {},
        ),
        (
            steady,
            HISTORY,
            1500.0,
            (
                ([500.0, 512.0], [False, False]),
                ([505.0, 520.0, 1490.0], [False] * 3),
            ),
            {"discount_rate": 1e-4, "value_rate": 6.0},
        ),
        (
            steady,
            HISTORY,
            1500.0,
            (
                ([500.0, 512.0], [False, False]),
                ([505.0, 520.0, 1490.0], [False] * 3),
            ),
            {
                "discount_rate": 1e-4,
                "rates": "real",
                "inflation": 3e-5,
                "escalation": {"repair": 5e-5, "b": 2e-5, "value": -1e-5},
                "value_rate": ValueSchedule(
                    [0.0, 700.0, 2000.0], [6.0, 2.0, 9.0]
                ),
            },
        ),
    ],
    ids=["planned work", "discounted", "real terms, steps and escalation"],
)
def test_the_same_history_as_logs_against_the_plan(
    system, history, now, record, terms
):
    # plan_vs_actual prices the logs, and values the rest from the states
    # they give.
    rbd = system()
    value = adds_up(rbd.value_now(history, now, 2500.0, **terms))
    other = rbd.plan_vs_actual(logs(now, *record), now, 2500.0, **terms)
    assert other.not_compared == []
    assert value.states == other.states
    np.testing.assert_allclose(value.plan_npv, other.plan_npv, rtol=1e-9)
    np.testing.assert_allclose(value.npv, other.revalued_npv, rtol=1e-9)
    np.testing.assert_allclose(value.so_far, other.actual_so_far, rtol=1e-9)
    np.testing.assert_allclose(
        value.undiscounted_so_far, other.undiscounted_actual_so_far, rtol=1e-9
    )
    np.testing.assert_allclose(value.rest_npv, other.rest_npv, rtol=1e-9)
    assert (value.rate_basis, value.inflation) == (
        other.rate_basis,
        other.inflation,
    )
    assert value.escalation == other.escalation
    assert value.value_schedule == other.value_schedule


@pytest.mark.parametrize("taking", ["time", "no time"])
def test_on_the_day_a_replacement_is_due(taking):
    # Asked on its date, it is taken as begun then. For a log that is the
    # same money: due now, and all in the rest.
    task = {"interval": 800.0, "policy": "block", "cost": 100.0}
    if taking == "time":
        task["duration"] = surv.ExactEventTime.from_params(10.0)
    unit = one(W([1000.0, 2.5]), E([0.1]), repair_cost=900.0, preventive=task)
    before, on, done = (
        unit.value_now(history, now, 2000.0)
        for history, now in (
            ([], 800.0 - 1e-6),
            ([], 800.0),
            ([replaced(800.0)], 800.0),
        )
    )
    assert (before.assumed, on.assumed, done.assumed) == (
        {},
        {"a": "replaced"},
        {},
    )
    new = NodeState(age=0.0, since_scheduled=0.0)
    if taking == "time":
        new = NodeState(alive=False, maintenance=True, since_scheduled=0.0)
        other = unit.plan_vs_actual({"a": Timeline([], 800.0)}, 800.0, 2000.0)
        assert other.states["a"].since_scheduled == 800.0  # still to do
        np.testing.assert_allclose(on.npv, other.revalued_npv, rtol=1e-7)
    assert on.states["a"] == done.states["a"] == new
    np.testing.assert_allclose(before.npv, on.npv, rtol=1e-6)
    np.testing.assert_allclose(done.npv, on.npv, rtol=1e-12)
    np.testing.assert_allclose(done.lines[-1].effect, 0.0, atol=1e-9)


def hazard(model, x):
    return float(model.df(np.array([x]))[0] / model.sf(np.array([x]))[0])


@pytest.mark.parametrize(
    "history, now, event, chance",
    [
        # Up, 194 h old; and down for 7 h.
        ([failed(310.0), restored(318.0)], 512.0, failed(512.0), (0, 194.0)),
        ([failed(505.0)], 512.0, restored(512.0), (1, 7.0)),
    ],
    ids=["it could have failed", "it could have been mended"],
)
def test_time_gains_what_the_thing_that_did_not_happen_would_have_lost(
    history, now, event, chance
):
    # For any life and repair: over a moment in which nothing happens the
    # value changes by the chance of what could have happened in it, times
    # what that would have changed it by, the other way.
    models = W([900.0, 2.2]), L([2.5, 0.4])
    unit = one(*models, repair_cost=300.0, downtime_cost=20.0)
    step = 0.5
    before, after = (
        unit.value_now(history, t, 2000.0, value_rate=6.0).npv
        for t in (now - step, now + step)
    )
    line = unit.value_now([*history, event], now, 2000.0, value_rate=6.0)
    effect = line.lines[-1].effect
    assert abs(effect) > 100.0
    model, age = models[chance[0]], chance[1]
    np.testing.assert_allclose(
        (after - before) / (2 * step),
        -hazard(model, age) * effect,
        rtol=2e-3,
    )


def test_events_in_any_order_as_dicts_and_by_component():
    rbd = steady()
    value = adds_up(rbd.value_now(HISTORY, 1500.0, 2500.0))
    mixed = [dict(event.to_dict()) for event in HISTORY]
    random.Random(5).shuffle(mixed)
    assert [event["at"] for event in mixed] != [e.at for e in HISTORY]
    again = rbd.value_now(mixed, 1500.0, 2500.0)
    assert again.lines == value.lines
    assert [line.event for line in value.lines if line.event] == HISTORY
    for node in "ab":
        np.testing.assert_allclose(
            value.by_component[node],
            sum(
                line.effect
                for line in value.lines
                if line.event is not None and line.event.component == node
            ),
        )


def test_money_paid_for_nothing_else():
    rbd = steady()
    terms = {"discount_rate": 1e-4, "escalation": {"repair": 5e-5}}
    history = [
        PlanEvent(200.0, "paid", paid=90.0),
        PlanEvent(300.0, "paid", "b", paid=-40.0),  # a refund
        failed(310.0, "a"),
        restored(318.0, "a"),
    ]
    value = adds_up(rbd.value_now(history, 400.0, 2000.0, **terms))
    # Money of its day: what was paid does not grow, the plan's prices do.
    np.testing.assert_allclose(
        value.by_component[None], -90.0 * math.exp(-0.02)
    )
    np.testing.assert_allclose(value.by_component["b"], 40.0 * math.exp(-0.03))
    cash = [line.cash for line in value.lines if line.event is not None]
    np.testing.assert_allclose(
        cash[2],
        -300.0 * math.exp(-5e-5 * 310.0) - 200.0 * math.exp(-1e-4 * 310.0),
    )
    np.testing.assert_allclose(
        value.undiscounted_so_far,
        -90.0 + 40.0 - 300.0 * math.exp(5e-5 * 310.0) - 200.0 - 2.0 * 8.0,
    )


def test_the_system_down_and_the_crews_are_in_the_time():
    # Both down from 505 to 510: 90 an hour, of which none is any event's.
    # The crews are paid all the time.
    rbd = RepairableRBD(
        PAIR,
        {
            node: {
                "reliability": E([1e-3]),
                "repairability": E([0.1]),
                "downtime_cost": 2.0,
            }
            for node in "ab"
        },
        downtime_cost_rate=90.0,
        repair_crews=2,
        crew_cost_rate=0.5,
    )
    history = [failed(500, "a"), failed(505, "b"), restored(510, "a")]
    value = adds_up(rbd.value_now(history, 600.0, 2000.0, value_rate=4.0))
    up = 600.0 - 5.0
    down = 10.0 + 95.0
    np.testing.assert_allclose(
        value.so_far, 4.0 * up - 90.0 * 5.0 - 2.0 * down - 2 * 0.5 * 600.0
    )
    assert [line.cash for line in value.lines if line.event] == [0, 0, 0]


@pytest.mark.parametrize("effect", ["runs", "stops", "fails"])
def test_the_system_is_down_for_what_a_component_needs(effect):
    # A pump that runs on a board: the board's twenty hours down are the
    # system's, whatever becomes of the pump in them.
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": E([0.01]),
                "repairability": E([0.1]),
                "repair_cost": 5.0,
            },
            "board": {
                "reliability": E([0.002]),
                "repairability": E([0.05]),
                "repair_cost": 20.0,
            },
        },
        downtime_cost_rate=2.0,
        dependencies=[FunctionalDependency("board", ["a"], effect=effect)],
    )
    history = [failed(100.0, "board"), restored(120.0, "board")]
    spent = 20.0
    if effect == "fails":
        history += [failed(100.0), restored(108.0)]
        spent += 5.0
    value = adds_up(rbd.value_now(history, 200.0, 1000.0, value_rate=1.0))
    np.testing.assert_allclose(
        value.so_far, 180.0 - 2.0 * 20.0 - spent, rtol=1e-12
    )
    # Lives that do not age: up, each is as good as new.
    rest = rbd.expected_npv(800.0, value_rate=1.0).npv
    np.testing.assert_allclose(value.rest_npv, rest, rtol=1e-9)


def test_a_plan_that_has_just_begun_is_worth_what_it_was():
    rbd = steady()
    value = rbd.value_now([], 0.0, 4000.0, discount_rate=1e-4)
    plan = rbd.expected_npv(4000.0, discount_rate=1e-4)
    assert (value.lines, value.time_passed, value.by_component) == ([], 0, {})
    np.testing.assert_allclose(value.plan_npv, plan.npv, rtol=1e-12)
    np.testing.assert_allclose(value.change, 0.0, atol=1e-9 * abs(plan.npv))
    # Something at the very start.
    bought = rbd.value_now(
        [PlanEvent(0.0, "paid", paid=75.0)], 0.0, 4000.0, discount_rate=1e-4
    )
    np.testing.assert_allclose(bought.change, -75.0, rtol=1e-9)
    assert [line.at for line in bought.lines] == [0.0]


def test_the_unit_of_time_changes_nothing():
    def plan(x):
        unit = one(
            W([900.0 * x, 2.2]),
            replace_cost=300.0,
            preventive={
                "interval": 700.0 * x,
                "policy": "block",
                "cost": 150.0,
            },
        )
        history = [
            moved(500.0 * x, 750.0 * x),
            replaced(750.0 * x),
            failed(910.0 * x),
        ]
        value = unit.value_now(
            history, 950.0 * x, 1600.0 * x, value_rate=0.7 / x
        )
        return [line.effect for line in value.lines]

    right = plan(1.0)
    for scale in (1e-6, 1e6):
        np.testing.assert_allclose(plan(scale), right, rtol=1e-6, atol=1e-6)


# -- a unit's plan -----------------------------------------------------------


def test_a_unit_s_plan_is_valued_as_its_diagram():
    plan = UnitPlan(
        W([1000.0, 2.5]),
        "instant",
        tasks=BlockPolicy(interval=800.0, cost=100.0),
        prices=Prices(replace=900.0),
        salvage=50.0,
        retire_at=3000.0,
    )
    # One component: the events need not name it.
    history = [PlanEvent(500.0, "failed"), PlanEvent(800.0, "replaced")]
    value = adds_up(plan.value_now(history, 1000.0, 4000.0))
    assert value.horizon == 3000.0  # it retires, sold for 50
    assert value.rest.undiscounted_salvage == 50.0
    rbd = plan.diagram()
    named = [
        PlanEvent(500.0, "failed", UnitPlan.NODE),
        PlanEvent(800.0, "replaced", UnitPlan.NODE),
    ]
    assert rbd.value_now(named, 1000.0, 4000.0).lines == value.lines
    routes = plan.analysis_routes()
    assert routes["value_now"].route == routes["expected_npv"].route


# -- what comes back, and what is refused ------------------------------------


def test_the_results_as_plain_data():
    value = steady().value_now(HISTORY[:2], 510.0, 2000.0)
    sent = json.loads(json.dumps(value.to_dict()))
    assert sent["lines"][1]["event"]["what"] == "failed"
    assert sent["states"]["b"]["down_for"] == 5.0
    assert repr(value).startswith("ValueNow(now=510, horizon=2000, plan_npv=")
    assert repr(PlanEvent(5, "rescheduled", "a", due=9)) == (
        "PlanEvent(5, 'rescheduled', 'a', due=9)"
    )


@pytest.mark.parametrize(
    "given, said",
    [
        ({"what": "broke"}, "PlanEvent.what must be"),
        ({"what": "failed", "at": -1.0}, "PlanEvent.at"),
        ({"what": "failed", "at": math.nan}, "PlanEvent.at"),
        ({"what": "failed", "at": True}, "PlanEvent.at"),
        ({"what": "failed", "due": 7.0}, "takes no due"),
        ({"what": "restored", "paid": 7.0}, "on the event that starts it"),
        ({"what": "skipped", "age": 7.0}, "takes no age"),
        ({"what": "rescheduled"}, "needs due: when its planned"),
        ({"what": "rescheduled", "due": 2.0}, "is before the event itself"),
        ({"what": "aged"}, "needs age"),
        ({"what": "aged", "age": -3.0}, "PlanEvent.age"),
        ({"what": "paid"}, "needs paid"),
        ({"what": "paid", "paid": math.inf}, "PlanEvent.paid"),
        ({"what": "failed", "paid": "620"}, "PlanEvent.paid"),
    ],
)
def test_an_event_that_says_too_little_or_too_much(given, said):
    with pytest.raises((ValueError, TypeError), match=said):
        PlanEvent(**{"at": 5.0, "component": "a", **given})


TAKES_TIME = {
    "preventive": {"interval": 800.0, "duration": W([5.0, 2.0]), "cost": 9.0}
}


@pytest.mark.parametrize(
    "history, said",
    [
        ([restored(5.0)], "is up then"),
        ([failed(5.0), failed(6.0)], "is down then, since 5"),
        ([failed(5.0), replaced(6.0)], "is down then, since 5"),
        ([replaced(5.0), PlanEvent(6.0, "aged", "a", age=1.0)], "is down the"),
        ([failed(5.0, age=3.0)], "on its 'restored' event"),
        ([replaced(5.0, age=3.0)], "on its 'restored' event"),
        ([failed(5.0), skipped(6.0)], "is down then"),
        ([failed(150.0)], "is after now"),
        ([failed(5.0, "z")], "'z'"),
        ([PlanEvent(5.0, "failed")], "does not say which component"),
        ([{"at": 5.0}], "must have at and what"),
        (
            [{"at": 5.0, "what": "failed", "cost": 9.0}],
            "must have at and what",
        ),
    ],
)
def test_a_history_that_cannot_be(history, said):
    unit = {"reliability": E([1e-3]), "repairability": E([0.1])}
    rbd = RepairableRBD(PAIR, {"a": {**unit, **TAKES_TIME}, "b": unit})
    with pytest.raises(ValueError, match=said):
        rbd.value_now(history, 100.0, 1000.0)


def test_a_component_with_nothing_planned_is_not_replaced_by_plan():
    unit = one(E([1e-3]), replace_cost=9.0)
    for event in (replaced(5.0), skipped(5.0), moved(5.0, 9.0)):
        with pytest.raises(ValueError, match="has no planned replacements"):
            unit.value_now([event], 100.0, 1000.0)


@pytest.mark.parametrize(
    "given, error, said",
    [
        ({"history": failed(5.0)}, TypeError, "history is a list"),
        ({"history": "failed"}, TypeError, "history is a list"),
        ({"history": None}, TypeError, "history is a list"),
        ({"history": [5.0]}, TypeError, "history holds PlanEvents"),
        ({"now": -1.0}, ValueError, "now"),
        ({"now": 1000.0}, ValueError, "is the end of the plan"),
        ({"now": 1200.0}, ValueError, "past the horizon"),
        ({"horizon": 0.0}, ValueError, "horizon"),
        ({"start_state": "stationary"}, TypeError, "start_state must be"),
        ({"start_state": {"z": NodeState()}}, ValueError, "'z'"),
        (
            {"start_state": {"a": NodeState(stationary=True)}},
            ValueError,
            "a start_state with stationary",
        ),
        (
            {"start_state": {"a": NodeState(start_probability=0.9)}},
            ValueError,
            "start_probability",
        ),
    ],
)
def test_what_a_plan_is_asked_with(given, error, said):
    unit = spread(preventive={"interval": 800.0, "cost": 100.0})
    asked = {"history": [], "now": 100.0, "horizon": 1000.0, **given}
    with pytest.raises(error, match=said):
        unit.value_now(**asked)


def refused_by():
    """Diagrams whose components a history does not follow, each with what
    the refusal says."""
    life, mend = W([900.0, 2.0]), E([0.1])
    plain = {"reliability": life, "repairability": mend}
    task = {"interval": 300.0, "cost": 5.0}
    block = {**task, "policy": "block"}
    yield "hidden failures", ONE, {
        "a": {**plain, "inspection": {"interval": 100.0}}
    }, {}, "hidden failures"
    yield "on condition", ONE, {
        "a": {
            **plain,
            "preventive": {**task, "policy": "condition", "threshold": 0.2},
        }
    }, {}, "replaced on condition"
    yield "imperfect", ONE, {
        "a": {
            **plain,
            "repair": {"model": "kijima2", "q": 0.5},
            "preventive": task,
        }
    }, {}, "repaired imperfectly"
    yield "one crew", PAIR, {
        n: {
            "reliability": E([1e-3]),
            "repairability": mend,
            "preventive": task,
        }
        for n in "ab"
    }, {"repair_crews": 1}, "wait for a repair crew"
    yield "a crew that takes time to come", ONE, {"a": plain}, {
        "repair_crews": 1,
        "crew_delay": 24.0,
    }, "wait for a repair crew"
    yield "a set-up cost", PAIR, {
        n: {**plain, "preventive": block, "group": "g"} for n in "ab"
    }, {"maintenance_groups": {"g": {"setup_cost": 40.0}}}, "a set-up cost"
    yield "given times", ONE, {
        "a": {**plain, "preventive": {"replace_at": [100.0, 700.0]}}
    }, {}, "the times of a plan"
    yield "nested", ONE, {
        "a": RepairableRBD(ONE, {"a": {**plain, "preventive": task}})
    }, {}, "nested RBD"
    yield "a Markov chain", PAIR, {
        "a": MarkovComponent(
            ["good", "worn", "failed"],
            {
                ("good", "worn"): 0.01,
                ("worn", "failed"): 0.05,
                ("failed", "good"): 0.5,
            },
            up=["good", "worn"],
        ),
        "b": {**plain, "preventive": task},
    }, {}, "is a MarkovComponent"
    yield "one that retires", PAIR, {
        "a": {**plain, "preventive": task, "retire_at": 500.0},
        "b": plain,
    }, {}, "retires at 500"
    yield "a salvage by age", ONE, {
        "a": {**plain, "preventive": task, "salvage": lambda age: 9.0 - age}
    }, {}, "a salvage by age"


@pytest.mark.parametrize(
    "edges, spec, more, said",
    [pytest.param(*case[1:], id=case[0]) for case in refused_by()],
)
def test_what_a_history_does_not_follow(edges, spec, more, said):
    rbd = RepairableRBD(edges, spec, **more)
    with pytest.raises((NotImplementedError, Refused), match=said) as why:
        rbd.value_now([], 50.0, 1000.0)
    route = rbd.analysis_routes()["value_now"]
    assert (route.route, route.reason) == ("refused", str(why.value))


def test_values_against_the_failures_worked_out_by_quadrature():
    # A unit of any life in the time to its replacement, renewed at most
    # once: an independent reading of the value now.
    life = W([1000.0, 3.0], gamma=350.0)  # cannot fail for 350 h
    unit = one(
        life,
        replace_cost=900.0,
        preventive={"interval": 800.0, "cost": 100.0},
    )

    def given(age, s):  # its density s after an age, given it got there
        return float(life.df(age + s) / life.sf(age))

    # 500 h old, with 340 h to go: replaced in 300, unless it fails first,
    # and neither the new one nor its replacement can fail in what is left.
    fails = quad(lambda s: given(500.0, s), 0.0, 300.0)[0]
    value = unit.value_now([], 500.0, 840.0)
    np.testing.assert_allclose(
        value.rest_npv, -900.0 * fails - 100.0 * (1.0 - fails), rtol=1e-5
    )
