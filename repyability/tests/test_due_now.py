"""A planned replacement, an inspection or a test that is due now and has not
been done yet: ``NodeState(since_scheduled=)`` the whole interval, or
``due_in=0`` for a replacement moved to now (UC-133).

Checked against closed forms (a unit that cannot fail in the window leaves the
planned work alone to count; one due for a test is found failed with the
chance that it has failed since the last); against the state a moment before
the work is due; and against the simulation.
"""

import math

import numpy as np
import pytest
import surpyval as surv
from surpyval.degradation import GammaProcessModel

from repyability import BetaFactor, CCFGroup, NodeState, RepairableRBD
from repyability.schedule import DutySchedule

W = surv.Weibull.from_params
E = surv.Exponential.from_params
L = surv.LogNormal.from_params
X = surv.ExactEventTime.from_params

ONE = [("s", "a"), ("a", "t")]
T = 300.0
#: One that cannot fail in any window looked at here.
NEVER = W([1000.0, 3.0], gamma=1e5)
WORN = W([1000.0, 3.0])


def pump(policy, life=WORN, repair=None, **task):
    """A pump replaced every 300 hours (at that age, or on those dates), or
    inspected or tested then."""
    task = {"interval": T, "cost": 70.0, **task}
    if policy != "tests":
        task["policy"] = policy
    return {
        "reliability": life,
        "repairability": E([1 / 40.0]) if repair is None else repair,
        "repair_cost": 900.0,
        "downtime_cost": 2.0,
        "inspection" if policy == "tests" else "preventive": task,
    }


def one(*args, **more):
    return RepairableRBD(ONE, {"a": pump(*args, **more)})


def counts(rbd, until, **state):
    events = rbd.expected_events(until, state={"a": NodeState(**state)})
    return (
        events.node_failures["a"],
        events.node_preventive["a"],
        events.node_downtime["a"],
        events.node_inspections["a"],
    )


# -- against closed forms ----------------------------------------------------


@pytest.mark.parametrize(
    "policy, state",
    [
        ("block", dict(age=250.0, since_scheduled=T)),
        ("block", dict(age=0.0, since_scheduled=T)),
        ("block", dict(age=250.0, since_scheduled=100.0, due_in=0)),
        ("block", dict(age=250.0, since_scheduled=100.0, due_in=(0, 200))),
        ("age", dict(age=T)),
        ("age", dict(age=250.0, due_in=0)),
        ("age", dict(due_in=0)),
    ],
    ids=str,
)
def test_it_is_done_at_once(policy, state):
    # Nothing fails: the replacement at 0 takes 8 hours, and the next ones
    # fall 300 hours after it on the calendar (or 200 h after 0, where that is
    # the calendar's next), or 300 hours after the new unit is put in.
    rbd = one(policy, NEVER, duration=X([8.0]))
    after = {"age": 308.0, "block": T - state.get("since_scheduled", 0) % T}
    first = after[policy]
    for until, planned, down in (
        (1e-6, 1.0, 1e-6),
        (5.0, 1.0, 5.0),
        (first - 1.0, 1.0, 8.0),
        (first, 1.0, 8.0),  # (one at a window's end is the next's)
        (first + 3.0, 2.0, 11.0),
    ):
        got = counts(rbd, until, **state)
        np.testing.assert_allclose(got[:3], (0.0, planned, down), rtol=1e-9)
    np.testing.assert_allclose(
        rbd.point_availability(
            [0.0, 7.9, 8.1], state={"a": NodeState(**state)}
        ),
        [0.0, 0.0, 1.0],
        atol=1e-12,
    )


def test_what_is_put_in_may_be_dead_on_arrival():
    # Replaced at once, one new unit in five is dead: failures, not planned
    # work, and they are down until repaired.
    rbd = one("age", W([1e9, 1.0], f0=0.2), repair=X([1000.0]))
    failures, planned, down, _ = counts(rbd, 50.0, age=250.0, due_in=0)
    np.testing.assert_allclose(
        (failures, planned, down), (0.2, 1.0, 10.0), rtol=1e-6
    )


@pytest.mark.parametrize("known", ["last tested", "put into service"])
def test_a_test_due_now_finds_what_has_failed_since_the_last(known):
    # Up at its last test, 300 hours ago (or put into service 100 hours ago,
    # not tested since): it has failed by now with the chance that one of an
    # exponential life has, and the test now finds it.
    age = {"last tested": 1000.0, "put into service": 100.0}[known]
    rbd = one("tests", E([1e-3]), repair="instant")
    state = {"a": NodeState(age=age, since_scheduled=T)}
    events = rbd.expected_events(50.0, state=state)
    np.testing.assert_allclose(events.node_inspections["a"], 1.0, rtol=1e-9)
    np.testing.assert_allclose(
        events.node_corrective["a"],
        -math.expm1(-min(age, T) / 1000.0),
        rtol=1e-6,
    )
    # Up once tested, and down 50 hours later if it has failed since.
    np.testing.assert_allclose(
        rbd.point_unavailability([0.0, 50.0], state=state),
        [0.0, -math.expm1(-50.0 / 1000.0)],
        rtol=1e-9,
    )


# -- against a moment before -------------------------------------------------

#: A state in which it is due now, and one a moment before it is.
SLIGHTLY = 1e-9
STATES = {
    "at its age": lambda e: dict(age=T * (1 - e)),
    "moved": lambda e: dict(age=100.0, due_in=T * e),
    "due": lambda e: dict(age=400.0, since_scheduled=T * (1 - e)),
    "due, new": lambda e: dict(age=0.0, since_scheduled=T * (1 - e)),
    "moved, then the next": lambda e: dict(
        age=400.0, since_scheduled=100.0, due_in=(T * e, 250.0)
    ),
    "moved, then never": lambda e: dict(
        age=400.0, since_scheduled=100.0, due_in=(T * e, math.inf)
    ),
}
WORK = {
    "in no time": {},
    "taking time": dict(duration=W([5.0, 2.0])),
    # (Longer, at times, than the interval.)
    "taking long": dict(duration=W([150.0, 2.0])),
}
CASES = [
    ("age", {}, "taking time", state) for state in ("at its age", "moved")
]
CASES += [
    ("block", {}, work, state)
    for work in WORK
    for state in ("due", "due, new", "moved, then the next")
]
CASES += [("block", {}, "taking time", "moved, then never")]
CASES += [
    ("condition", dict(threshold=threshold), "taking time", state)
    for threshold in (0.05, 0.5)
    for state in ("due", "due, new")
]
CASES += [
    ("tests", {}, "in no time", "due"),
    ("tests", {}, "in no time", "due, new"),
    ("tests", dict(duration=X([4.0])), "in no time", "due"),
]


@pytest.mark.parametrize("policy, more, work, state", CASES, ids=str)
def test_it_is_worth_what_it_was_a_moment_before(policy, more, work, state):
    rbd = one(policy, **more, **WORK[work])
    now, before = (
        rbd.expected_npv(
            1000.0,
            discount_rate=1e-4,
            state={"a": NodeState(**STATES[state](e))},
        ).npv
        for e in (0.0, SLIGHTLY)
    )
    np.testing.assert_allclose(now, before, rtol=1e-6)


@pytest.mark.parametrize("policy", ["block", "condition", "tests"])
def test_a_unit_that_is_down_misses_it(policy):
    more = {"condition": dict(threshold=0.05)}.get(policy, {})
    rbd = one(policy, duration=W([5.0, 2.0]), **more)
    down = dict(alive=False, down_for=3.0)
    np.testing.assert_allclose(
        counts(rbd, 700.0, **down, since_scheduled=T),
        counts(rbd, 700.0, **down, since_scheduled=0.0),
        rtol=1e-6,
    )
    if policy == "block":
        np.testing.assert_allclose(
            counts(rbd, 700.0, **down, since_scheduled=100.0, due_in=0),
            counts(rbd, 700.0, **down, since_scheduled=100.0),
            rtol=1e-12,
        )


@pytest.mark.parametrize(
    "policy, more",
    [
        ("block", dict(duration=W([5.0, 2.0]))),
        ("condition", dict(threshold=0.05, duration=W([5.0, 2.0]))),
        ("tests", {}),
        ("tests", dict(duration=X([4.0]))),
    ],
    ids=str,
)
def test_from_the_long_run_too(policy, more):
    # Just before one of its dates, in the long run, against a moment sooner.
    repair = None if more else "instant"
    rbd = one(policy, repair=repair, **more)
    now, before, after = (
        counts(rbd, 700.0, stationary=True, since_scheduled=since)
        for since in (T, T * (1 - SLIGHTLY), 0.0)
    )
    np.testing.assert_allclose(now, before, rtol=1e-6)
    # (0 is just after it, with one fewer to come.)
    done = 3 if policy == "tests" else 1
    assert now[done] > after[done] + (0.5 if policy != "condition" else 0.1)


# -- against the simulation --------------------------------------------------


@pytest.mark.parametrize(
    "policy, more, state",
    [
        ("age", {}, "moved"),
        ("block", {}, "due"),
        ("block", {}, "moved, then the next"),
        ("condition", dict(threshold=0.05), "due"),
        ("tests", {}, "due"),
    ],
    ids=str,
)
def test_the_simulation_does_it_too(policy, more, state):
    rbd = one(policy, duration=W([5.0, 2.0]), **more)
    state = {"a": NodeState(**STATES[state](0.0))}
    exact = -rbd.expected_npv(900.0, discount_rate=0.0, state=state).npv
    n = 4000
    run = rbd.cost(
        900.0, mc_samples=n, seed=21, state=state, control_variate=False
    )
    error = float(np.std(run.samples, ddof=1)) / math.sqrt(n)
    assert abs(float(np.mean(run.samples)) - exact) < 4.0 * error


@pytest.mark.parametrize("policy", ["block", "tests"])
def test_every_run_does_it_at_0(policy):
    # Nothing fails, and everything takes a fixed time: every run is the same.
    rbd = one(policy, NEVER, duration=X([8.0]))
    state = {"a": NodeState(age=250.0, since_scheduled=T)}
    exact = rbd.expected_events(650.0, state=state)
    done = getattr(
        exact, "node_preventive" if policy == "block" else "node_inspections"
    )
    np.testing.assert_allclose(done["a"], 3.0, rtol=1e-12)  # 0, 300, 600
    run = rbd.cost(650.0, mc_samples=3, state=state, control_variate=False)
    np.testing.assert_allclose(run.samples, 3 * 70.0 + 24.0 * 2.0, rtol=1e-12)


# -- systems -----------------------------------------------------------------


def test_two_due_now_share_one_stop():
    part = {**pump("block", NEVER, duration=X([8.0])), "group": "both"}
    rbd = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {"a": part, "b": part},
        maintenance_groups={"both": {"setup_cost": 500.0}},
    )
    due = NodeState(age=250.0, since_scheduled=T)
    later = NodeState(age=250.0, since_scheduled=100.0)
    for state, setups in (
        ({"a": due, "b": due}, 1),
        (
            {"a": due, "b": NodeState(age=1.0, since_scheduled=1.0, due_in=0)},
            1,
        ),
        ({"a": due, "b": later}, 2),  # b's in 200 hours
    ):
        want = 2 * (70.0 + 8.0 * 2.0) + setups * 500.0
        npv = rbd.expected_npv(250.0, discount_rate=0.0, state=state).npv
        np.testing.assert_allclose(-npv, want, rtol=1e-9)
        run = rbd.cost(250.0, mc_samples=3, state=state, control_variate=False)
        np.testing.assert_allclose(run.samples, want, rtol=1e-9)


def test_a_nested_diagram_s_component_due_now():
    inner = one("block", duration=W([5.0, 2.0]))
    outer = RepairableRBD([("s", "n"), ("n", "t")], {"n": inner})
    state = {"a": NodeState(age=250.0, since_scheduled=T)}
    x = [0.0, 3.0, 320.0]
    np.testing.assert_allclose(
        outer.point_availability(x, state={"n": state}),
        inner.point_availability(x, state=state),
        rtol=1e-12,
    )


def test_on_a_duty_plan_it_is_due_by_the_operating_time():
    # Off for 100 hours, then on: 300 operating hours since the last, it is
    # due now and done now, and the next one is after 300 more of them.
    plan = DutySchedule("hours", (0.0, 100.0), (0.0, 1.0))
    state = {"a": NodeState(age=250.0, since_scheduled=T)}
    for work, price in (({}, 70.0), (dict(duration=X([8.0])), 86.0)):
        spec = pump(
            "block", NEVER, repair="instant", basis="operating", **work
        )
        rbd = RepairableRBD(ONE, {"a": {**spec, "duty": plan}})
        for until, times in ((50.0, 1), (399.0, 1), (420.0, 2)):
            run = rbd.cost(
                until, mc_samples=2, state=state, control_variate=False
            )
            np.testing.assert_allclose(run.samples, times * price, rtol=1e-12)
            if not work:  # (Taking no time, exactly too.)
                events = rbd.expected_events(until, state=state)
                np.testing.assert_allclose(
                    events.node_preventive["a"], times, rtol=1e-12
                )


# -- what is refused ---------------------------------------------------------


def test_past_the_interval_is_no_place_on_a_calendar():
    for policy in ("block", "tests"):
        with pytest.raises(ValueError, match="at most its interval, 300"):
            counts(one(policy), 10.0, age=T, since_scheduled=T * (1 + 1e-9))


def test_an_inspection_of_the_level_is_the_reading_itself():
    process = GammaProcessModel(alpha=0.5, beta=1.0, threshold=100.0)
    rbd = one("condition", process, level=60.0)
    state = {"a": NodeState(level=30.0, since_scheduled=T)}
    for call in (rbd.expected_events, rbd.availability):
        with pytest.raises(ValueError, match="give since_scheduled=0"):
            call(100.0, state=state)


def test_a_group_s_test_that_takes_time():
    # Its chain counts the outages of the tests from after now alone.
    unit = pump("tests", E([1e-3]), duration=X([4.0]))
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": unit, "b": unit},
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1))],
    )
    due = {c: NodeState(age=T, since_scheduled=T) for c in "ab"}
    with pytest.raises(NotImplementedError, match="simulate it"):
        rbd.expected_events(100.0, state=due)
    run = rbd.cost(100.0, mc_samples=20, seed=1, state=due)
    assert np.all(run.samples >= 140.0)  # both tested at 0
