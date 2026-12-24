"""A component whose next planned replacement has been moved: brought forward,
put off or left out (``NodeState(due_in=)``, UC-133).

Checked against closed forms (a unit replaced at an age reaches the moved
time with the chance ``R(a + due) / R(a)``, and new units that cannot fail in
the window leave nothing else to count); against the same diagram given every
time of its replacements (``"replace_at"``), exactly and draw for draw;
against the simulation; and against the state without it, where it says what
the policy has already.
"""

import json
import math

import numpy as np
import pytest
import surpyval as surv

from repyability import NodeState, RepairableRBD, SimulationChunk
from repyability.tests.accuracy.lives import Life, replacements

W = surv.Weibull.from_params
E = surv.Exponential.from_params
L = surv.LogNormal.from_params

ONE = [("s", "a"), ("a", "t")]
PAIR = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]


def pump(policy="age", interval=800.0, life=None, repair="instant", **more):
    """A pump replaced every 800 hours (at that age, or on those dates)."""
    task = {"interval": interval, "policy": policy, "cost": 70.0}
    if "duration" in more:
        task["duration"] = more.pop("duration")
    return {
        "reliability": W([1000.0, 3.0]) if life is None else life,
        "repairability": repair,
        "replace_cost": 900.0,
        "preventive": task,
        **more,
    }


def counts(spec, until, **state):
    rbd = RepairableRBD(ONE, {"a": spec})
    events = rbd.expected_events(until, state={"a": NodeState(**state)})
    return (
        events.node_failures["a"],
        events.node_preventive["a"],
        events.node_downtime["a"],
    )


# -- under age replacement ---------------------------------------------------


@pytest.mark.parametrize("due", [30.0, 250.0, 399.0, 1000.0, math.inf])
@pytest.mark.parametrize("age", [600.0, 900.0])
def test_a_unit_reaches_the_time_its_replacement_was_moved_to(age, due):
    # A life that is safe until 400 h, so that whatever is put in within
    # the 400 h looked at can neither fail nor come due: the unit in
    # service alone counts. At 900 h of age it is past the policy's 800:
    # its replacement was put off.
    life = W([1000.0, 3.0], gamma=400.0)

    def lasts(x):  # survives x more hours, given its age
        return math.exp(
            ((age - 400.0) / 1000.0) ** 3 - ((age + x - 400.0) / 1000.0) ** 3
        )

    failures, planned, down = counts(
        pump(life=life), 400.0, age=age, due_in=due
    )
    until = min(due, 400.0)
    np.testing.assert_allclose(failures, 1.0 - lasts(until), rtol=1e-4)
    np.testing.assert_allclose(
        planned, lasts(due) if due < 400.0 else 0.0, rtol=1e-6
    )
    assert down == 0.0


@pytest.mark.parametrize("due", [5.0, 12.0, 16.0, 20.0, 40.0])
@pytest.mark.parametrize("until", [18.0, 31.0, 50.0, 75.0])
def test_units_put_in_before_a_date_put_off_come_to_their_own_age(due, until):
    # At a constant rate, replaced in no time, a unit is put in for a failure
    # at that rate at any time, whatever has been planned. So after 12 h one
    # that lives comes to its age, 12 h after a failure's or a plan's.
    rate, age = 0.01, 12.0

    def planned(t):
        if t <= 0.0:
            return 0.0
        first = math.exp(-rate * due) * (t > due)
        put_in = rate * max(t - age, 0.0) + planned(t - age)
        return first + math.exp(-rate * age) * put_in

    life = E([rate])
    spec = pump(interval=age, life=life, duration="instant")
    failures, given, _ = counts(spec, until, age=4.0, due_in=due)
    np.testing.assert_allclose(failures, rate * until, rtol=1e-5)
    np.testing.assert_allclose(given, planned(until), rtol=1e-5)


def test_a_date_put_off_with_replacements_that_take_an_hour():
    # As above, each replacement now off line for an hour: by 31 h, the first
    # unit's at 20 h; and 12 h after each unit is put in by 19 h, for a
    # failure (of a unit in service: a replacement began for one put in by
    # 7 h, and those within the last hour are not over) or after one.
    lives = math.exp(-0.01 * 12.0)
    off_line = 0.01 * lives * (6.0 + 0.5)
    put_in = 0.01 * (19.0 - off_line) + 0.01 * lives * 6.0
    spec = pump(
        interval=12.0,
        life=E([0.01]),
        duration=surv.ExactEventTime.from_params(1.0),
    )
    _, planned, _ = counts(spec, 31.0, age=4.0, due_in=20.0)
    right = math.exp(-0.2) + lives * put_in
    np.testing.assert_allclose(planned, right, rtol=1e-5)


@pytest.mark.parametrize("age, interval", [(160.0, 20.0), (165.0, 10.0)])
def test_a_date_put_off_for_a_unit_all_but_sure_to_fail_before_it(
    age, interval
):
    # It reaches the date with a chance of 1e-14 or so, and what matters is
    # the one put in when it fails, and those after it as each comes to its
    # age. The right answer follows the unit's age step by step.
    life = Life(((1.0, "weibull", 30.0, 3.0),), 0.0, 0.0, 0.0)
    failed, right = replacements(life, 200.0, age, 0.0, interval, 1.0, 11.0)
    spec = pump(interval=interval, life=life.model(), duration="instant")
    failures, planned, _ = counts(spec, 200.0, age=age, due_in=11.0)
    np.testing.assert_allclose(failures, failed, rtol=1e-5)
    np.testing.assert_allclose(planned, right, rtol=1e-5)


def test_a_replacement_left_out_leaves_a_unit_run_to_its_failure():
    # Never replaced, and its next units at their age.
    spec = pump(life=E([1 / 500.0]), interval=1000.0)
    until = 900.0  # no unit put in since can be 1,000 h old
    failures, planned, _ = counts(spec, until, age=950.0, due_in=math.inf)
    np.testing.assert_allclose(failures, until / 500.0, rtol=1e-6)
    assert planned == 0.0
    # As it was, it is replaced in 50 h if it lasts.
    _, planned, _ = counts(spec, until, age=950.0)
    np.testing.assert_allclose(planned, math.exp(-50.0 / 500.0), rtol=1e-6)


def test_a_new_unit_s_replacement_moved():
    # Age 0 takes a road of its own: the first unit is then the node's.
    life = W([1000.0, 3.0], gamma=400.0)
    for due in (100.0, 390.0):
        failures, planned, _ = counts(pump(life=life), 400.0, due_in=due)
        assert failures == 0.0
        np.testing.assert_allclose(planned, 1.0, rtol=1e-9)
    # The next is due at its age, not at the policy's date.
    _, planned, _ = counts(pump(life=E([1e-9])), 1000.0, due_in=100.0)
    np.testing.assert_allclose(planned, 2.0, rtol=1e-4)  # at 100 and 900


def test_moved_to_the_end_of_the_guaranteed_life():
    # Its age now and the time to its replacement come to the 999.9 h it is
    # sure to last, but for their last digits, which put it just past them:
    # it is replaced before it can fail, and the rest is a new unit's.
    spec = pump(life=W([2000.0, 2.0], gamma=999.9), interval=1500.0)
    rbd = RepairableRBD(ONE, {"a": spec})
    for age, due in ((333.3, 666.6), (666.6, 333.3)):
        assert age + due > 999.9
        failures, planned, down = counts(spec, 4000.0, age=age, due_in=due)
        new = rbd.expected_events(4000.0 - due)
        np.testing.assert_allclose(failures, new.node_failures["a"], rtol=1e-6)
        np.testing.assert_allclose(
            planned, 1.0 + new.node_preventive["a"], rtol=1e-6
        )
        assert down == 0.0


def test_a_new_unit_that_may_be_dead_on_arrival():
    # One unit in five is dead when it is put in, and a repair outlasts the
    # window: the others reach the replacement if they last, and so again
    # with the unit put in then.
    dead, repair = 0.2, surv.ExactEventTime.from_params([5000.0])
    spec = pump(life=W([1000.0, 2.0], f0=dead), repair=repair)
    lasts = 0.8 * math.exp(-((100.0 / 1000.0) ** 2))
    after = 0.8 * math.exp(-((300.0 / 1000.0) ** 2))
    failures, planned, down = counts(spec, 400.0, due_in=100.0)
    np.testing.assert_allclose(planned, lasts, rtol=1e-6)
    np.testing.assert_allclose(
        failures, (1.0 - lasts) + lasts * (1.0 - after), rtol=1e-5
    )
    rbd = RepairableRBD(ONE, {"a": spec})
    np.testing.assert_allclose(
        rbd.point_availability(
            [0.0, 99.0, 400.0], state={"a": NodeState(due_in=100.0)}
        ),
        [0.8, 0.8 * math.exp(-(0.099**2)), lasts * after],
        rtol=1e-5,
    )


@pytest.mark.parametrize("policy", ["age", "block"])
def test_moved_to_when_it_was_due_is_not_moved(policy):
    spec = pump(policy, repair=L([3.0, 0.5]), duration=W([8.0, 3.0]))
    state = dict(age=500.0)
    if policy == "block":
        state["since_scheduled"] = 500.0
    np.testing.assert_allclose(
        counts(spec, 2000.0, **state, due_in=300.0),
        counts(spec, 2000.0, **state),
        rtol=1e-6,
    )


def test_a_unit_down_has_no_replacement_at_an_age_to_move():
    rbd = RepairableRBD(ONE, {"a": pump(repair=L([3.0, 0.5]))})
    state = {"a": NodeState(alive=False, down_for=5.0, due_in=40.0)}
    for call in (
        lambda: rbd.expected_events(100.0, state=state),
        lambda: rbd.availability(100.0, mc_samples=10, seed=1, state=state),
    ):
        with pytest.raises(ValueError, match="only the unit in service now"):
            call()


# -- on block dates ----------------------------------------------------------

#: What each ``due_in`` stands for on a calendar of 800 h, 500 h after its
#: last date, up to 3,000 h from now: every date from now on.
DATES = {
    300.0: (300.0, 1100.0, 1900.0, 2700.0),  # the calendar's own
    40.0: (40.0, 300.0, 1100.0, 1900.0, 2700.0),  # one more before it
    (40.0, 1100.0): (40.0, 1100.0, 1900.0, 2700.0),  # brought forward
    700.0: (700.0, 1100.0, 1900.0, 2700.0),  # put off
    1100.0: (1100.0, 1900.0, 2700.0),  # left out
    (450.0, 600.0, 2000.0): (450.0, 600.0, 2000.0, 2700.0),
    2900.0: (2900.0,),
    math.inf: (5000.0,),  # none in the window
}


@pytest.mark.parametrize("due", DATES, ids=str)
@pytest.mark.parametrize("takes", ["no time", "time"])
def test_dates_moved_are_the_diagram_given_every_date(due, takes):
    more = (
        {}
        if takes == "no time"
        else {"repair": L([3.0, 0.5]), "duration": W([8.0, 3.0])}
    )
    moved = pump("block", **more)
    written = pump("block", **more)
    written["preventive"] = {
        **{k: v for k, v in written["preventive"].items() if k == "duration"},
        "replace_at": DATES[due],
        "cost": 70.0,
    }
    moved, written = (
        RepairableRBD(ONE, {"a": spec}) for spec in (moved, written)
    )
    now = {"a": NodeState(age=420.0, since_scheduled=500.0, due_in=due)}
    then = {"a": NodeState(age=420.0)}
    a = moved.expected_events(3000.0, state=now)
    b = written.expected_events(3000.0, state=then)
    for field in ("node_failures", "node_preventive", "node_downtime"):
        np.testing.assert_allclose(
            getattr(a, field)["a"], getattr(b, field)["a"], rtol=1e-7
        )
    np.testing.assert_allclose(
        moved.point_availability([200.0, 310.0, 1500.0], state=now),
        written.point_availability([200.0, 310.0, 1500.0], state=then),
        rtol=1e-7,
    )
    # And draw for draw.
    a = moved.cost(3000.0, mc_samples=300, seed=4, state=now)
    b = written.cost(3000.0, mc_samples=300, seed=4, state=then)
    np.testing.assert_array_equal(a.samples, b.samples)


@pytest.mark.parametrize(
    "interval, now",
    [(496.3, 2230.8), (621.3, 4900.3), (456.3, 3292.4), (770.1, 4285.3)],
)
def test_a_replacement_put_off_to_the_next_date_is_done_once(interval, now):
    # Put off to be done with the calendar's next one: the two dates, worked
    # out from now in two ways, differ in their last digits.
    since = math.fmod(now, interval)
    next_date = (math.floor(now / interval) + 2) * interval - now
    assert next_date != 2 * interval - since
    never = W([1e9, 3.0])
    rbd = RepairableRBD(
        ONE, {"a": pump("block", interval=interval, life=never)}
    )
    state = {
        "a": NodeState(age=since, since_scheduled=since, due_in=next_date)
    }
    until = next_date + 1.5 * interval  # that one, and the one after it
    exact = rbd.expected_events(until, state=state)
    np.testing.assert_allclose(exact.node_preventive["a"], 2.0, rtol=1e-12)
    runs = rbd.cost(until, mc_samples=3, state=state, control_variate=False)
    np.testing.assert_array_equal(runs.samples, 2 * 70.0)


def test_a_date_moved_while_the_unit_is_down():
    # On a calendar the dates go on whatever the unit does.
    spec = pump("block", repair=L([3.0, 0.5]), duration=W([8.0, 3.0]))
    written = dict(spec)
    written["preventive"] = {
        "replace_at": (60.0, 1100.0, 1900.0),
        "duration": W([8.0, 3.0]),
        "cost": 70.0,
    }
    down = dict(alive=False, down_for=10.0)
    np.testing.assert_allclose(
        counts(spec, 2000.0, **down, since_scheduled=500.0, due_in=(60, 1100)),
        counts(written, 2000.0, **down),
        rtol=1e-7,
    )


# -- systems -----------------------------------------------------------------


@pytest.mark.parametrize("policy", ["age", "block"])
def test_the_simulation_agrees_with_the_exact_values(policy):
    spec = pump(policy, repair=L([4.0, 0.5]), duration=W([20.0, 3.0]))
    rbd = RepairableRBD(PAIR, {"a": spec, "b": spec})
    calendar = {} if policy == "age" else {"since_scheduled": 700.0}
    due = {"age": 260.0, "block": (260.0, 900.0)}[policy]
    state = {
        "a": NodeState(age=700.0, due_in=due, **calendar),
        "b": NodeState(age=300.0, due_in=math.inf, **calendar),
    }
    exact = rbd.expected_events(1500.0, state=state)
    n = 6000
    run = rbd.cost(
        1500.0, mc_samples=n, seed=12, state=state, control_variate=False
    )
    cost = sum(
        900.0 * exact.node_failures[c] + 70.0 * exact.node_preventive[c]
        for c in "ab"
    )
    error = float(np.std(run.samples, ddof=1)) / math.sqrt(n)
    assert abs(float(np.mean(run.samples)) - cost) < 4.0 * error


@pytest.mark.parametrize("coupled", ["one crew", "one stop for both"])
def test_moved_dates_in_a_diagram_that_is_simulated(coupled):
    # One crew, or a set-up cost shared by what is done together: the run
    # is the one of the diagram given every date, draw for draw.
    more = {"repair": L([4.0, 0.5]), "duration": W([20.0, 3.0])}
    dates = {"a": (260.0, 900.0, 1700.0), "b": (100.0, 900.0, 1700.0)}
    if coupled == "one crew":
        whole = {"repair_crews": 1}
    else:
        more["group"] = "both"
        whole = {"maintenance_groups": {"both": {"setup_cost": 500.0}}}
    moved = RepairableRBD(
        PAIR, {c: pump("block", **more) for c in "ab"}, **whole
    )
    written = RepairableRBD(
        PAIR,
        {
            c: {
                **pump("block", **more),
                "preventive": {
                    "replace_at": dates[c],
                    "duration": W([20.0, 3.0]),
                    "cost": 70.0,
                },
            }
            for c in "ab"
        },
        **whole,
    )
    ages = {"a": 700.0, "b": 650.0}
    now = {
        "a": NodeState(age=700.0, since_scheduled=700.0, due_in=(260, 900)),
        # (Its calendar's own date, in 100 h.)
        "b": NodeState(age=650.0, since_scheduled=700.0),
    }
    then = {c: NodeState(age=ages[c]) for c in "ab"}
    a = moved.cost(1500.0, mc_samples=200, seed=3, state=now)
    b = written.cost(1500.0, mc_samples=200, seed=3, state=then)
    np.testing.assert_array_equal(a.samples, b.samples)


def test_a_nested_diagram_s_component_with_its_date_moved():
    spec = pump("block", repair=L([3.0, 0.5]), duration=W([8.0, 3.0]))
    inner = RepairableRBD(ONE, {"a": spec})
    outer = RepairableRBD([("s", "n"), ("n", "t")], {"n": inner})
    state = {"a": NodeState(age=420.0, since_scheduled=500.0, due_in=700.0)}
    np.testing.assert_allclose(
        outer.point_availability([100.0, 702.0, 1300.0], state={"n": state}),
        inner.point_availability([100.0, 702.0, 1300.0], state=state),
        rtol=1e-12,
    )


def test_what_the_planned_work_does_leaves_the_moved_date_out_with_it():
    # Without its planned work the unit runs to failure from its age, and
    # there is no date to move.
    rbd = RepairableRBD(ONE, {"a": pump(repair=L([3.0, 0.5]), duration=8.0)})
    moved = {"a": NodeState(age=700.0, due_in=300.0)}
    effect = rbd.maintenance_effect(1000.0, state=moved)
    plain = rbd.maintenance_effect(1000.0, state={"a": NodeState(age=700.0)})
    assert effect.system_failures_without == plain.system_failures_without
    assert effect.system_downtime_without == plain.system_downtime_without
    assert effect.system_failures > plain.system_failures


def test_a_run_in_chunks_keeps_the_moved_dates():
    rbd = RepairableRBD(ONE, {"a": pump("block", repair=L([3.0, 0.5]))})
    state = {
        "a": NodeState(age=420.0, since_scheduled=500.0, due_in=(40.0, 1100.0))
    }
    whole = rbd.availability(1500.0, mc_samples=60, seed=2, state=state)
    first, rest = (
        SimulationChunk.from_json(
            rbd.simulate_chunk(1500.0, a, b, seed=2, state=state).to_json()
        )
        for a, b in ((0, 40), (40, 60))
    )
    merged = rbd.availability_from_chunks([first, rest])
    np.testing.assert_array_equal(merged.uptimes, whole.uptimes)
    assert json.loads(first.settings["state"])[0][1]["due_in"] == [40, 1100]
    # A run from another state is another run.
    other = {"a": NodeState(age=420.0, since_scheduled=500.0, due_in=40.0)}
    stray = rbd.simulate_chunk(1500.0, 40, 60, seed=2, state=other)
    with pytest.raises(ValueError, match="cannot be merged"):
        SimulationChunk.merge([first, stray])


@pytest.mark.parametrize("scale", [1e-6, 1e6])
@pytest.mark.parametrize("policy", ["age", "block"])
def test_the_unit_of_time_changes_nothing(policy, scale):
    def planned(s):
        spec = pump(
            policy,
            800.0 * s,
            W([1000.0 * s, 3.0]),
            L([3.0 + math.log(s), 0.5]),
            duration=8.0 * s,
        )
        state = dict(age=700.0 * s, due_in=250.0 * s)
        if policy == "block":
            state.update(since_scheduled=700.0 * s)
        failures, planned, down = counts(spec, 1500.0 * s, **state)
        return failures, planned, down / s

    np.testing.assert_allclose(planned(scale), planned(1.0), rtol=1e-6)


# -- what is refused ---------------------------------------------------------


@pytest.mark.parametrize(
    "given, error, said",
    [
        (dict(due_in=-5.0), ValueError, "0 where it is due now"),
        (dict(due_in=math.nan), ValueError, "0 where it is due now"),
        (dict(due_in=(300.0, 200.0)), ValueError, "in order"),
        (dict(due_in=(300.0, 300.0)), ValueError, "in order"),
        (dict(due_in=()), ValueError, "0 where it is due now"),
        (dict(due_in="300"), TypeError, "due_in"),
        (dict(due_in=300.0, stationary=True), ValueError, "stationary"),
        (
            dict(due_in=300.0, start_probability=0.9),
            ValueError,
            "start_probability",
        ),
    ],
)
def test_a_due_in_that_is_none(given, error, said):
    with pytest.raises(error, match=said):
        NodeState(**given)


@pytest.mark.parametrize(
    "spec, state, error, said",
    [
        # Nothing to move.
        ({"preventive": None}, {}, ValueError, "is not replaced at an age"),
        (
            {"preventive": None, "inspection": {"interval": 50.0}},
            {},
            ValueError,
            "is not replaced at an age",
        ),
        (
            {
                "preventive": {
                    "policy": "condition",
                    "interval": 400.0,
                    "threshold": 0.3,
                }
            },
            {},
            ValueError,
            "is not replaced at an age",
        ),
        # Times that are the diagram's own.
        (
            {"preventive": {"replace_at": [100.0, 300.0]}},
            {},
            ValueError,
            "give those times as they now are",
        ),
        # Under age replacement one unit has one date.
        ({}, {"due_in": (50.0, 100.0)}, ValueError, "one time"),
        # Clocks that a moved date is not followed with.
        (
            {"upgrade": {"at": 300.0, "reliability": W([2000.0, 3.0])}},
            {},
            NotImplementedError,
            "is upgraded at a time",
        ),
        (
            {"repair": {"model": "kijima2", "q": 0.5}},
            {},
            NotImplementedError,
            "is repaired imperfectly",
        ),
    ],
)
def test_a_component_with_no_such_replacement_to_move(
    spec, state, error, said
):
    spec = {**pump(), **spec}
    if spec["preventive"] is None:
        del spec["preventive"]
    rbd = RepairableRBD(ONE, {"a": spec})
    now = {"a": NodeState(**{"due_in": 50.0, **state})}
    with pytest.raises(error, match=said):
        rbd.expected_events(100.0, state=now)
    with pytest.raises(error, match=said):
        rbd.availability(100.0, mc_samples=10, seed=1, state=now)


def test_how_a_moved_replacement_reads():
    state = NodeState(age=700, due_in=300)
    assert repr(state) == "NodeState(age=700, alive=True, due_in=300.0)"
    assert not NodeState(due_in=300.0).new
    assert NodeState(due_in=np.array([50.0, 900.0])).due_in == (50.0, 900.0)
    assert hash(NodeState(due_in=[50, 900])) == hash(
        NodeState(due_in=(50.0, 900.0))
    )
