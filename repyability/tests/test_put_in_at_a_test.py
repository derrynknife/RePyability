"""A unit put into service at the very instant of a test waits for the next
one: dead on arrival (or failed at once, to the last bit), it is down until
then, on a duty plan that changes over time as off one, in both simulation
loops. Each right answer is worked out here on its own: a recursion over the
tests with the life's distribution in operating time, or a count by hand of a
unit that is always dead."""

import math

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad

from repyability import RepairableRBD
from repyability.rbd import _event_loop
from repyability.rbd._duty import PlannedLife
from repyability.schedule import DutySchedule
from repyability.tests.test_simulation_engines import identical, needs_numba

W = surv.Weibull.from_params
FIXED = surv.ExactEventTime.from_params
ONE = [("in", "valve"), ("valve", "out")]

EVERY, END = 0.7, 14.0
#: The plan, which stands still from 9 to 11 h, and its operating time.
PLAN = DutySchedule("hours", (0.0, 5.0, 9.0, 11.0), (0.9, 0.3, 0.0, 0.7))
BENDS = [0.0, 5.0, 9.0, 11.0, 211.0]
RUN = [0.0, 4.5, 5.7, 5.7, 145.7]

ENGINES = ["python", pytest.param("numba", marks=needs_numba)]


def valve(life, after=0, plan=PLAN, **inspection):
    """One tested valve, its repair as long as ``after`` intervals."""
    spec = {
        "reliability": life,
        "repairability": FIXED([after * EVERY]) if after else "instant",
        "inspection": {"interval": EVERY, **inspection},
    }
    if plan is not None:
        spec["duty"] = plan
    return spec


def expected_downtime(life, after, plan, tests):
    """The expected downtime to ``END`` of a valve put in new at 0 and
    tested at ``tests``: ``left[k]`` that of one put in new at test ``k``,
    which fails by the end of each interval after it with the chance its
    life gives the operating time since, is down to the test there, and in
    its repair ``after`` tests more, where the next is put in."""

    def operated(t):
        return t if plan is None else float(np.interp(t, BENDS, RUN))

    edges = [0.0, *tests, END]
    last = len(edges) - 1
    left = [0.0] * (last + after + 1)
    for k in range(last - 1, -1, -1):
        start, before = operated(edges[k]), 0.0

        def failed(t):
            return float(life.ff(max(operated(t) - start, 0.0)))

        for j in range(k + 1, last + 1):
            a, b = edges[j - 1], edges[j]
            bends = [x for x in BENDS if a < x < b] or None
            seen = quad(failed, a, b, points=bends, epsabs=1e-10)[0]
            left[k] += seen - before * (b - a)
            if j < last:
                fails = failed(b) - before
                back = min(after * EVERY, END - b)
                left[k] += fails * (back + left[j + after])
                before += fails
    return left[0]


def calendar_tests():
    return [k * EVERY for k in range(1, round(END / EVERY))]


def running_tests():
    """The tests every 0.7 h of running, on the calendar."""
    due = np.arange(1, 200) * EVERY
    at = np.interp(due, RUN, BENDS)
    return [float(t) for t in at if t < END]


HALF_DEAD = W([3.5, 2.0], f0=0.5)
#: One unit in six fails within the last bits of the time it is put in at.
AT_ONCE = W([50.0, 0.05])

CASES = {
    "on a plan": (HALF_DEAD, 0, PLAN, {}),
    "on a plan, a repair that ends at a test": (HALF_DEAD, 1, PLAN, {}),
    "on a plan, a repair of two intervals": (HALF_DEAD, 2, PLAN, {}),
    "on a plan, tests by running hours": (
        HALF_DEAD,
        0,
        PLAN,
        {"basis": "operating"},
    ),
    "off a plan": (HALF_DEAD, 0, None, {}),
    "off a plan, a repair that ends at a test": (HALF_DEAD, 1, None, {}),
    "failed at once, on a plan": (AT_ONCE, 0, PLAN, {}),
    "failed at once, off a plan": (AT_ONCE, 0, None, {}),
}


@pytest.mark.parametrize("name", CASES)
def test_the_downtime_is_the_expected_one(name):
    life, after, plan, more = CASES[name]
    rbd = RepairableRBD(ONE, {"valve": valve(life, after, plan, **more)})
    run = rbd.availability(
        END,
        mc_samples=20_000,
        seed=20261227,
        engine="python",
        control_variate=False,
    )
    tests = running_tests() if more else calendar_tests()
    right = expected_downtime(life, after, plan, tests)
    down = END - run.uptimes
    error = down.std(ddof=1) / math.sqrt(down.size)
    assert abs(down.mean() - right) < 5.0 * error


@needs_numba
@pytest.mark.parametrize("name", CASES)
def test_the_loops_agree(name):
    life, after, plan, more = CASES[name]
    rbd = RepairableRBD(ONE, {"valve": valve(life, after, plan, **more)})
    options = dict(mc_samples=2000, seed=1, control_variate=False)
    identical(
        rbd.availability(END, engine="python", **options),
        rbd.availability(END, engine="numba", **options),
    )


@needs_numba
@pytest.mark.parametrize(
    "spec",
    [
        {"repairability": surv.Exponential.from_params([2.0])},
        {
            "repairability": FIXED([0.7]),
            "preventive": {"policy": "age", "interval": 2.1},
        },
        {
            "repairability": FIXED([0.7]),
            "preventive": {
                "policy": "block",
                "interval": 2.1,
                "basis": "operating",
                "duration": FIXED([0.7]),
            },
        },
        {
            "repairability": FIXED([0.7]),
            "standby": {"units": 3, "k": 1, "dormancy_factor": 0.4},
        },
    ],
    ids=["plain", "by age", "block", "standby"],
)
def test_the_loops_agree_on_untested_units_dead_on_arrival(spec):
    spec = {"reliability": HALF_DEAD, "duty": PLAN, **spec}
    rbd = RepairableRBD(ONE, {"valve": spec})
    options = dict(mc_samples=1000, seed=1, control_variate=False)
    identical(
        rbd.availability(40.0, engine="python", **options),
        rbd.availability(40.0, engine="numba", **options),
    )


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("plan", [None, PLAN], ids=["off", "on a plan"])
@pytest.mark.parametrize(
    "after, more, failures",
    [
        # Put in at 0 and at every other test after: 0, 1.4, ..., 12.6.
        (1, {}, 10),
        # At 0 and every third: 0, 2.1, ..., 12.6.
        (2, {}, 7),
        # The same of a test that takes one interval and a repair of one.
        (1, {"duration": FIXED([EVERY])}, 7),
    ],
    ids=["one interval", "two intervals", "a test that takes time"],
)
def test_a_unit_always_dead_fails_once_a_cycle(
    after, more, failures, plan, engine
):
    """A valve that is always dead on arrival is never up, and fails as
    often as one is put in."""
    rbd = RepairableRBD(
        ONE, {"valve": valve(FIXED([0.0]), after, plan, **more)}
    )
    run = rbd.availability(
        END, mc_samples=1, seed=1, engine=engine, control_variate=False
    )
    assert run.system_failures == failures
    assert run.node_downtime["valve"] == pytest.approx(END)


@pytest.mark.parametrize("plan", [None, PLAN], ids=["off", "on a plan"])
@pytest.mark.parametrize(
    "tests, after, repairs",
    [
        # Found at 0.7, 2.1, ..., 13.3, and put in at 1.4, 2.8, ...: at 2.8
        # and 7 h just as a stop ends.
        ({"interval": EVERY}, 1, 10),
        # Found in every stop, and put in one interval after it.
        ({"shutdown": "stop"}, 1, 6),
        # Put in just as the next stop starts, for the one after: found at
        # 2.1, 6.3 and 10.5 h.
        ({"shutdown": "stop"}, 2, 3),
    ],
    ids=["as a stop ends", "after a stop", "as a stop starts"],
)
def test_a_unit_put_in_at_a_stop(tests, after, repairs, plan):
    """A valve that is always dead on arrival, in a system shut for 0.7 h
    every 2.1 h, the shut's tests taking as long: each repair at 1."""
    spec = {**valve(FIXED([0.0]), after, plan), "repair_cost": 1.0}
    spec["inspection"] = tests
    stop = {"period": 2.1, "duration": EVERY}
    rbd = RepairableRBD(ONE, {"valve": spec}, shutdowns={"stop": stop})
    options = dict(
        mc_samples=1, seed=1, engine="python", control_variate=False
    )
    assert rbd.cost(END, **options).sample_mean == repairs
    run = rbd.availability(END, **options)
    assert run.node_downtime["valve"] == pytest.approx(END)


def test_a_life_of_none_runs_no_time():
    """From any time, a life of none ends then, and an age of none started
    then, whatever the operating time rounds to and though the plan stands
    still."""
    life = PlannedLife(HALF_DEAD, PLAN)
    for t in np.random.default_rng(20261227).uniform(0.0, 40.0, 5000):
        assert life.run_on(t, 0.0) == 0.0
        assert life.life_left(t, 0.0, 0.25) == 0.0
        assert life.back_by(t, 0.0) == t


def test_a_unit_dead_on_arrival_keeps_no_age():
    """Repaired as bad as old, a unit dead on arrival is of age 0 still, and
    so may be dead again, whenever it was put in."""
    spec = {
        "reliability": HALF_DEAD,
        "repairability": "instant",
        "repair": {"model": "kijima1", "q": 1.0},
        "duty": PLAN,
    }
    rbd = RepairableRBD(ONE, {"valve": spec})
    source = _event_loop._own_sources(rbd)["valve"]
    np.random.seed(1)
    dead = 0
    for t in np.random.default_rng(20261227).uniform(0.0, 40.0, 300):
        source.reset()
        source.now = t
        x, _ = source.next_event()
        source.next_event()
        if x == 0.0:
            dead += 1
            assert source.age == 0.0
        else:
            assert x > 1e-9 and source.age > 0.0
    assert dead > 100


@pytest.mark.parametrize("q", [0.5, 1.0])
def test_an_age_counted_on_the_calendar_starts_now(q):
    """A unit repaired imperfectly, replaced every 7 h of the calendar on a
    plan that stands still from 10 to 20 h: at 7, 14, 21, 28 and 35 h. The
    one put in at 14 h was once taken as put in at 10 h, as the plan
    stopped, and the next was due again and again at 17 h, without end."""
    spec = {
        "reliability": FIXED([1000.0]),
        "repairability": "instant",
        "repair": {"model": "kijima1", "q": q},
        "duty": DutySchedule("hours", (0.0, 10.0, 20.0), (1.0, 0.0, 1.0)),
        "preventive": {"policy": "age", "interval": 7.0, "cost": 1.0},
    }
    rbd = RepairableRBD(ONE, {"valve": spec})
    spent = [
        rbd.cost(
            t, mc_samples=1, seed=1, engine="python", control_variate=False
        ).sample_mean
        for t in (6.0, 8.0, 13.0, 15.0, 20.0, 22.0, 27.0, 29.0, 36.0)
    ]
    assert spent == [0, 1, 1, 2, 2, 3, 3, 4, 5]
