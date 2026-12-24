"""The order of a ``RepairableRBD`` simulation's events at one instant
(``_events._EventQueue``).

Events at one time are taken by class (failures, then planned stops, then
restorations), then a shared cause's or a shutdown's before the nodes', in
the order first queued, then by the node's place in the diagram. Here: the
Python queue and the compiled engine's heap (``_kernel._push``, ``_pop``)
against that order written out plainly, for random batches of equal times
queued in a shuffled order; the crews' chain, which copies the order a
strike's members fail in, is checked against the simulation in
``test_crews_ccf``. The exact methods take the same order: a unit back as
its next planned stop falls due misses it."""

import itertools
import random

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad
from scipy.linalg import expm
from surpyval.degradation import GammaProcessModel

from repyability import (
    BetaFactor,
    Campaign,
    CCFGroup,
    FaultTree,
    Leg,
    Network,
    NodeState,
    NonRepairableRBD,
    PerfectReliability,
    PhasedMission,
    RepairableRBD,
    Shocks,
)
from repyability.rbd import _events
from repyability.rbd._events import Event
from repyability.rbd._point_availability import (
    block_place,
    chain_due,
    since_block,
)
from repyability.utils.vectors import WITHIN

FIXED = surv.ExactEventTime.from_params

#: Each kind of event, as (status, preventive, inspection, its class).
KINDS = [
    (False, False, False, _events.FAILURE),
    (False, True, False, _events.STOP),
    (False, False, True, _events.STOP),
    (True, False, False, _events.RESTORATION),
    (True, True, False, _events.RESTORATION),
    (True, False, True, _events.RESTORATION),
]


class Other:
    """A cause or a shutdown: no node of the diagram."""


def batches(seed: int, n_nodes: int = 7, size: int = 60):
    """Batches of events at a few equal times, each node at most once per
    class and time (a node has one event that is taken)."""
    rng = random.Random(seed)
    nodes: list = [f"n{k}" for k in range(n_nodes)]
    others: list = [Other(), Other()]
    for _ in range(40):
        seen: set = set()
        events: list = []
        while len(events) < size:
            t = float(rng.randrange(4))
            status, preventive, inspection, tie = rng.choice(KINDS)
            node = rng.choice(nodes + others)
            if (t, tie, id(node)) in seen:
                continue
            seen.add((t, tie, id(node)))
            events.append(Event(t, node, status, preventive, inspection))
        yield nodes, others, events


def expected(nodes, events):
    """The events in the stated order, written out plainly: the others in
    the order first queued, then the nodes in the diagram's."""
    first: dict = {}
    for event in events:
        if event.component not in nodes:
            first.setdefault(id(event.component), len(first))

    def key(event):
        node = event.component
        place = (
            (1, nodes.index(node)) if node in nodes else (0, first[id(node)])
        )
        return (event.time, _events.tie_class(event), place)

    return sorted(events, key=key)


def test_the_queue_takes_ties_in_the_stated_order():
    for nodes, _, events in batches(20261125):
        queue = _events._EventQueue(nodes)
        for event in events:
            queue.put(event)
        out = [queue.get() for _ in range(len(events))]
        # (Events compare by time alone: compare them as objects.)
        assert [id(e) for e in out] == [id(e) for e in expected(nodes, events)]


#: Shares of itself that a time is moved by: a few last bits, or up to
#: near ``ROUNDED`` (the instants below are a unit apart).
SHIFTS = [0.0, 2.0**-52, 3 * 2.0**-52, 2.0**-44, 2.0**-42]


def test_the_queue_takes_times_a_rounding_apart_as_one():
    # Each time moved by a rounding of its own: the order is that of the
    # times before they were, and each event is taken at the last time of its
    # instant, so that none is taken before its own.
    rng = random.Random(20261224)
    for nodes, _, events in batches(20261224):
        order = [id(event) for event in expected(nodes, events)]
        last: dict = {}
        instant = {id(event): event.time for event in events}
        own = {}
        for event in events:
            event.time *= 1.0 + rng.choice(SHIFTS)
            own[id(event)] = event.time
            at = instant[id(event)]
            last[at] = max(last.get(at, 0.0), event.time)
        queue = _events._EventQueue(nodes)
        for event in events:
            queue.put(event)
        out = drain(queue)
        assert [id(event) for event in out] == order
        for event in out:
            assert event.time == last[instant[id(event)]] >= own[id(event)]


def test_times_further_apart_than_a_rounding_are_two():
    queue = _events._EventQueue(["a", "b"])
    # b's failure would come first at one instant.
    queue.put(Event(1.0, "a", True))
    queue.put(Event(1.0 + 2.0**-40, "b", False))
    assert [(e.component, e.time) for e in drain(queue)] == [
        ("a", 1.0),
        ("b", 1.0 + 2.0**-40),
    ]


def test_the_class_of_each_kind():
    for status, preventive, inspection, tie in KINDS:
        event = Event(1.0, "a", status, preventive, inspection)
        assert _events.tie_class(event) == tie


def drain(queue):
    return [queue.get() for _ in range(queue.qsize())]


def test_a_group_s_event_takes_the_class_it_is_given():
    queue = _events._EventQueue(["a", "b"])
    restored = Event(1.0, "a", True)
    group = Event(1.0, "b", True)  # its status is the group's state
    failed = Event(1.0, "a", False)
    queue.put(restored)
    queue.put(group, _events.FAILURE)
    queue.put(failed)
    assert [id(e) for e in drain(queue)] == [
        id(failed),
        id(group),
        id(restored),
    ]


@pytest.mark.parametrize("engine", ["python", "numba"])
@pytest.mark.parametrize(
    "dead, repair, unavailability, frequency",
    [
        (0.3, 50.0, 0.3 * 50.0 / 251.6, 0.39 / 251.6),
        (0.5, 20.0, 0.5 * 20.0 / 205.0, 0.75 / 205.0),
    ],
)
def test_a_group_s_units_fail_before_the_next_is_back(
    engine, dead, repair, unavailability, frequency
):
    # A cold pair with a crew for each unit, every repair one fixed time,
    # and lives that end at once (dead on arrival) or outlast a repair:
    # two dead one after the other are back together, and where the first
    # back is dead too the pair fails before the second is in (a failure of
    # no length). By hand, from a unit switched in as the other fails to
    # the next one so, with p dead and lives of mean m (260 h): p + p**2
    # failures, p repairs down, in p * repair + (1 - p**2) * m hours. (The
    # same in ``test_standby_both``, worked out.)
    if engine == "numba":
        pytest.importorskip("numba")
    lives = surv.Exponential.from_params([1 / 200.0], gamma=60.0, f0=dead)
    pair = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": lives,
                "repairability": FIXED([repair]),
                "standby": {"units": 2, "k": 1},
            }
        },
    )
    runs, hours = 400, 50_000.0
    run = pair.availability(
        hours,
        mc_samples=runs,
        seed=20,
        engine=engine,
        control_variate=False,
        conditional=False,
    )
    down = 1.0 - run.uptimes / hours
    assert down.mean() == pytest.approx(
        unavailability, abs=5 * down.std() / runs**0.5
    )
    failures = run.system_failures
    assert failures / (runs * hours) == pytest.approx(
        frequency, rel=5 * 1.5 / failures**0.5
    )


#: The compiled engine's kinds of event, and their classes.
KERNEL_KINDS = {
    0: _events.FAILURE,  # _FAIL
    1: _events.RESTORATION,  # _RESTORE
    2: _events.STOP,  # _PM_START
    3: _events.RESTORATION,  # _PM_END
    4: _events.RESTORATION,  # _PM_IN_PLACE
    5: _events.RESTORATION,  # _TEST_UP
    6: _events.STOP,  # _TEST_DOWN
    7: _events.STOP,  # _TEST_MISSED
    8: _events.FAILURE,  # _GROUP: a unit failing
    10: _events.RESTORATION,  # _GROUP_UP: a unit's repair done
}


def test_the_compiled_heap_takes_ties_in_the_stated_order():
    pytest.importorskip("numba")
    from repyability.rbd import _kernel

    kinds = sorted(KERNEL_KINDS)
    assert [_kernel._tie_class(k) for k in kinds] == [
        KERNEL_KINDS[k] for k in kinds
    ]
    rng = np.random.default_rng(20261125)
    for case in range(80):
        size = 80
        instants = rng.integers(0, 4, size).astype(float)
        times = instants
        if case % 2:
            # Times a rounding apart are one, the last of theirs.
            times = instants * (1.0 + rng.choice(SHIFTS, size))
        last = {t: times[instants == t].max() for t in set(instants)}
        nodes = rng.integers(0, 9, size)
        states = rng.choice(kinds, size)
        heap = (
            np.empty(size),
            np.empty(size, np.int64),
            np.empty(size, np.int64),
            np.empty(size, np.int64),
        )
        n = 0
        for k in range(size):
            n = _kernel._push(heap, n, times[k], nodes[k], states[k], k)
        out = []
        instant = -1.0
        while n > 0:
            t, c, state, tag, n = _kernel._pop(heap, n)
            if t != instant and n > 0 and heap[0][0] <= t * WITHIN:
                t, c, state, tag, n = _kernel._at_one_time(
                    heap, n, t, c, state, tag
                )
            instant = t
            out.append((t, KERNEL_KINDS[state], c))
        assert out == sorted(
            (last[instants[k]], KERNEL_KINDS[states[k]], nodes[k])
            for k in range(size)
        )


# -- the exact methods take ties in the same order --------------------------

W = surv.Weibull.from_params
NEVER = W([1e12, 1.0])


def alone(life, repair, **preventive):
    return RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": life,
                "repairability": FIXED([repair]),
                "preventive": {"cost": 1.0, **preventive},
            }
        },
    )


@pytest.mark.parametrize(
    "takes, when, stops",
    [
        # Back at 200, as the second falls due, and so only replaced at
        # 100, 300, ... 900.
        (100.0, {"interval": 100.0, "policy": "block"}, 5),
        (200.0, {"interval": 100.0, "policy": "block"}, 3),  # 100, 400, 700
        (100.0, {"replace_at": [100.0, 200.0, 300.0]}, 2),  # 100 and 300
    ],
    ids=["one interval", "two intervals", "given times"],
)
def test_a_unit_back_as_its_next_replacement_falls_due_misses_it(
    takes, when, stops
):
    # A planned stop comes before a restoration at the same time: the unit
    # is still down as the stop is taken, and it is skipped. A unit that
    # never fails, by hand, exact and simulated.
    rbd = alone(NEVER, 1.0, duration=FIXED([takes]), **when)
    events = rbd.expected_events(1000.0)
    assert events.node_preventive["a"] == pytest.approx(stops, rel=1e-9)
    assert events.system_downtime == pytest.approx(stops * takes, rel=1e-9)
    run = rbd.availability(1000.0, mc_samples=2, seed=1, control_variate=False)
    assert run.system_downtime / 2 == pytest.approx(stops * takes, rel=1e-12)


TIED = {
    "on condition": (
        alone(
            W([300.0, 3.0]),
            20.0,
            interval=50.0,
            policy="condition",
            threshold=0.05,
            inspection_cost=1.0,
            duration=FIXED([50.0]),
        ),
        None,
    ),
    "a repair ends at the first block time": (
        alone(
            W([300.0, 3.0]),
            60.0,
            interval=100.0,
            policy="block",
            duration=FIXED([5.0]),
        ),
        {"a": NodeState(alive=False, down_for=10.0, since_scheduled=50.0)},
    ),
}


@pytest.mark.parametrize("name", TIED)
def test_the_exact_methods_take_ties_as_the_simulation_does(name):
    rbd, state = TIED[name]
    given = {} if state is None else {"state": state}
    exact = rbd.expected_cost(1000.0, **given).by_category
    run = rbd.cost(
        1000.0, mc_samples=2000, seed=11, control_variate=False, **given
    )
    for part in ("preventive", "inspection"):
        assert float(exact[part]) == pytest.approx(
            float(run.by_category[part]), rel=0.01
        )


@pytest.mark.parametrize("age", [30.8, 57.1, 101.3, 160.9])
def test_a_window_that_ends_as_a_replacement_falls_due_leaves_it_out(age):
    # Replaced every 168, from an age: the replacements fall due at sums of
    # floats, which the window's end is too, and one is counted once it is
    # past, never by a rounding before, or twice.
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": surv.Weibull.from_params([1000.0, 2.0]),
                "repairability": surv.ExactEventTime.from_params([8.0]),
                "preventive": {
                    "policy": "block",
                    "interval": 168.0,
                    "duration": surv.ExactEventTime.from_params([4.0]),
                },
            }
        },
    )
    state = {"a": NodeState(age=age, since_scheduled=age)}
    for k in range(1, 9):
        due = (168.0 - age) + k * 168.0
        ends = np.array([due - 1e-6, due, due + 1e-6])
        events = rbd.expected_events(ends, state=state)
        for counts in (
            events.system_planned_outages,
            events.node_preventive["a"],
        ):
            before, at, after = counts
            assert k - 0.1 < before <= k
            assert at == pytest.approx(before, rel=1e-9)
            assert 0.9 < after - at <= 1.0


@pytest.mark.parametrize(
    "every, age", [(0.7, 0.275), (30.4, 17.892), (720.0, 147.89)]
)
def test_a_system_s_planned_outages_go_on_being_counted(every, age):
    # A part that all but never fails, replaced every so often from an age:
    # each replacement is an outage of the system's, however long the
    # window and wherever the count starts to repeat (0.21 counted 2, over
    # 4,586 hours and over 29,016 alike, of one replaced every 720).
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": surv.Weibull.from_params([1e5 * every, 2.0]),
                "repairability": surv.ExactEventTime.from_params(
                    [0.01 * every]
                ),
                "preventive": {
                    "policy": "block",
                    "interval": every,
                    "duration": surv.ExactEventTime.from_params(
                        [0.001 * every]
                    ),
                },
            }
        },
    )
    ends = every * np.array([1.4, 2.8, 6.37, 40.3, 700.1])
    events = rbd.expected_events(
        ends, state={"a": NodeState(age=age, since_scheduled=age)}
    )
    due = np.floor((ends + age) / every)
    for counts in (
        events.system_planned_outages,
        events.node_preventive["a"],
    ):
        np.testing.assert_allclose(counts, due, rtol=1e-6)


@pytest.mark.parametrize("end", [100.0, 77.7, 1234.5])
@pytest.mark.parametrize("shape", [1.0, 2.0])
def test_a_window_that_ends_as_a_diagram_s_life_does_leaves_it_out(end, shape):
    # A life drawn as a diagram, of a wearing part and one that lasts
    # exactly so long: its quantiles come to rounding of the end, on either
    # side of it, and its end is the event at the time itself.
    wears = surv.Weibull.from_params([2.0 * end, shape])
    life = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {"a": wears, "b": FIXED([end])},
    )
    rbd = RepairableRBD(
        [("s", "part"), ("part", "t")],
        {"part": {"reliability": life, "repairability": FIXED([9 * end])}},
    )
    x = [end, end * (1.0 + 1e-11)]
    np.testing.assert_allclose(
        rbd.expected_failures(x), [wears.ff(end), 1.0], rtol=1e-9
    )
    up = rbd.point_availability([end * (1.0 - 1e-11), end])
    np.testing.assert_allclose(up, [wears.sf(end), 0.0], atol=1e-9)


#: Intervals of which some dates, less the first and divided by them, come to
#: a rounding less than a whole number.
EVERY = [0.1, 0.7, 100.1, 1 / 3]


@pytest.mark.parametrize("every", EVERY)
def test_a_date_starts_its_own_interval(every):
    # From new and from a state, whatever a difference and a quotient of
    # floats round to; and a hair before it is in the one before.
    k = np.arange(1000.0)
    for first in (every, 0.3 * every, 0.85 * every):
        dates = chain_due(first, every, k)
        since = since_block(dates, first, every)
        np.testing.assert_array_equal(since, k * every)
        np.testing.assert_array_equal(block_place(since, every), k)
        since = since_block(np.nextafter(dates, 0.0), first, every)
        assert since[0] < 0.0
        np.testing.assert_array_equal(
            block_place(since[1:], every), k[1:] - 1.0
        )


@pytest.mark.parametrize("engine", ["python", "numba"])
@pytest.mark.parametrize("every", [*EVERY, 247.47301339000353, 1000.1 / 3])
def test_a_task_falls_once_on_each_date(every, engine):
    # The next one after a date was that date again, a rounding later, where
    # the division put it in the interval before its own: a task in no time
    # was then done, and paid for, twice.
    if engine == "numba":
        pytest.importorskip("numba")
    task = {"policy": "block", "interval": every, "duration": "instant"}
    unit = {
        "reliability": surv.Exponential.from_params([1e-9 / every]),
        "repairability": "instant",
        "preventive": {**task, "cost": 1.0},
    }
    rbd = RepairableRBD([("s", "c"), ("c", "t")], {"c": unit})
    run = rbd.cost(
        500.5 * every,
        mc_samples=2,
        seed=1,
        control_variate=False,
        engine=engine,
    )
    assert run.mean == 500.0


@pytest.mark.parametrize("every", EVERY)
@pytest.mark.parametrize("policy", ["block", "age", "level", "tests"])
def test_a_date_asked_for_last_has_the_value_just_after_it(policy, every):
    # It was given that of the date before, for the dates that a division
    # puts in the interval before theirs, unless a later time was asked for
    # with it.
    life = surv.Weibull.from_params([8.0 * every, 3.0])
    how = {"policy": "condition", "interval": every}
    repair: object = "instant"
    if policy in ("block", "tests"):
        # (Down there only in a repair: replaced, or tested, in no time.)
        how = {"policy": "block", "interval": every}
        repair = surv.Exponential.from_params([2.0 / every])
    else:
        how["duration"] = surv.Exponential.from_params([5.0 / every])
    if policy == "age":
        how["threshold"] = 0.05
    elif policy == "level":
        how["level"] = 25.0
        life = GammaProcessModel(alpha=20.0 / every, beta=1.0, threshold=70.0)
    rbd = RepairableRBD(
        [("s", "c"), ("c", "t")],
        {
            "c": {
                "reliability": life,
                "repairability": repair,
                **(
                    {"inspection": {"interval": every}}
                    if policy == "tests"
                    else {"preventive": how}
                ),
            }
        },
    )
    before = [k for k in range(1, 31) if (k * every - every) / every < k - 1]
    dates = every * np.array([2, *before[:3]])
    after = rbd.point_unavailability(np.nextafter(dates, np.inf))
    for date, right in zip(dates, after):
        assert rbd.point_unavailability(date) == pytest.approx(right, rel=1e-9)


def worked_on(kind: str, every: float):
    """A diagram of one unit worked on at multiples of ``every``, for a time
    known exactly, its state at 0, and when the work ends."""
    k, takes = np.arange(1.0, 25.0), 0.05 * every
    if kind == "longer than its interval":
        # (The next one due falls in it, and is not done.)
        k, takes = k[::2], 1.3 * every
    ends = every * k + takes
    life: object = surv.Weibull.from_params([8.0 * every, 3.0])
    repair: object = surv.Exponential.from_params([3.0 / every])
    how = {"interval": every, "duration": FIXED(takes)}
    plan: dict = {"preventive": {"policy": "block", **how}}
    more, state = {}, None
    if kind == "from an age":
        state = NodeState(age=2 * every, since_scheduled=0.3 * every)
        ends = (every - 0.3 * every) + every * k + takes
    elif kind == "in a replacement":
        done = 0.5 * takes
        state = NodeState(
            alive=False, maintenance=True, down_for=done, since_scheduled=done
        )
        ends = (every - done) + every * k + takes
    elif kind == "at given times":
        given = {"replace_at": list(every * k), "duration": FIXED(takes)}
        plan = {"preventive": given}
    elif kind == "at an age":
        plan = {"preventive": {"policy": "age", **how}}
        ends = every * k + takes * k
    elif kind == "on condition":
        plan = {
            "preventive": {"policy": "condition", "threshold": 0.001, **how}
        }
        repair = "instant"
    elif kind == "by level":
        plan = {"preventive": {"policy": "condition", "level": 25.0, **how}}
        life = GammaProcessModel(alpha=20.0 / every, beta=1.0, threshold=70.0)
        repair = "instant"
    elif kind == "at a shutdown":
        plan = {"preventive": {"shutdown": "stop"}}
        more = {"shutdowns": {"stop": {"period": every, "duration": takes}}}
    elif kind == "tested":
        plan = {"inspection": how}
    elif kind == "repaired after its test":
        plan, repair = {"inspection": {"interval": every}}, FIXED(takes)
    spec = {"reliability": life, "repairability": repair, **plan}
    rbd = RepairableRBD([("s", "c"), ("c", "t")], {"c": spec}, **more)
    return rbd, None if state is None else {"c": state}, ends


@pytest.mark.parametrize("every", [*EVERY, 0.5])
@pytest.mark.parametrize(
    "kind",
    [
        "on a period",
        "longer than its interval",
        "from an age",
        "in a replacement",
        "at given times",
        "at an age",
        "on condition",
        "by level",
        "at a shutdown",
        "tested",
        "repaired after its test",
    ],
)
def test_a_unit_is_back_as_work_of_a_fixed_time_ends(kind, every):
    # At ``k * every + takes`` it is as it is just after, whatever that comes
    # to less its date, which may be a rounding less than ``takes``.
    rbd, state, ends = worked_on(kind, every)
    before, at, after = (
        rbd.point_unavailability(x, state=state)
        for x in (ends * (1.0 - 1e-12), ends, ends * (1.0 + 1e-12))
    )
    assert np.all(before - after > 1e-3)
    np.testing.assert_allclose(at, after, rtol=1e-9, atol=1e-12)


def test_a_unit_due_at_the_last_date_asked_for_is_replaced_there():
    # Inspected every 0.7, and replaced once its chance of failing by the next
    # inspection is 5%: from an age that its cumulative hazard, (t / 6)^3,
    # gives. At 2.1 that is a unit that has not failed yet, or has once, soon
    # enough.
    every, scale = 0.7, 6.0
    life = surv.Weibull.from_params([scale, 3.0])
    rbd = RepairableRBD(
        [("s", "c"), ("c", "t")],
        {
            "c": {
                "reliability": life,
                "repairability": "instant",
                "preventive": {
                    "policy": "condition",
                    "threshold": 0.05,
                    "interval": every,
                    "duration": surv.Exponential.from_params([1 / 0.14]),
                },
            }
        },
    )
    rise = -np.log(0.95) * scale**3 / every
    age = np.sqrt((rise - every**2) / 3.0 + (every / 2.0) ** 2) - every / 2.0
    date = 3 * every
    due = (
        life.sf(date)
        + quad(
            lambda u: float(life.df(u)) * float(life.sf(date - u)),
            0.0,
            date - age,
        )[0]
    )
    assert due == pytest.approx(0.95805, abs=1e-5)
    assert rbd.point_unavailability(date) == pytest.approx(due, rel=1e-7)


@pytest.mark.parametrize("every", EVERY)
@pytest.mark.parametrize("state", ["new", "since the last", "long run"])
@pytest.mark.parametrize("shape", [1.0, 3.0])
def test_a_unit_that_is_tested_is_up_at_its_test(shape, state, every):
    # Repaired in no time by the test that finds it failed: at the test's own
    # time, whatever the interval's multiples round to. A test that misses
    # some leaves them down, but for the third, a full one.
    life = surv.Weibull.from_params([4.0 * every, shape])
    if shape == 1.0:
        life = surv.Exponential.from_params([0.25 / every])
    first = every
    at_first: object = None
    if state == "since the last":
        first = every - 0.3 * every
        at_first = {"c": NodeState(age=2 * every, since_scheduled=0.3 * every)}
    elif state == "long run":
        at_first = "stationary"
    dates = chain_due(first, every, np.arange(30.0))
    specs = [{"interval": every}]
    if state == "new":
        specs.append(
            {"interval": every, "coverage": 0.6, "full_test": 3 * every}
        )
    for spec in specs:
        rbd = RepairableRBD(
            [("s", "c"), ("c", "t")],
            {
                "c": {
                    "reliability": life,
                    "repairability": "instant",
                    "inspection": spec,
                }
            },
        )
        full = dates if len(spec) == 1 else dates[2::3]
        before = full * (1.0 - 2.0**-40)
        down = rbd.point_unavailability(full, state=at_first)
        np.testing.assert_allclose(down, 0.0, atol=1e-12)
        assert rbd.point_unavailability(before, state=at_first).min() > 1e-3


@pytest.mark.parametrize("every", EVERY)
@pytest.mark.parametrize("kept", [False, True])
def test_a_tested_unit_is_up_at_its_tests_after_an_upgrade(kept, every):
    # The upgrade starts a clock of its own, on which a test is as long after
    # it as the difference says, but for rounding: 6.3 h and 8.4 - 2.1 h are
    # two times, and the unit is down at the first of them alone.
    life = surv.Weibull.from_params([6.0 * every, 3.0])
    better = surv.Weibull.from_params([3.0 * every, 2.0])
    upgrade = {"at": 3 * every, "reliability": better}
    if kept:
        upgrade["replace_in_service"] = False
    rbd = RepairableRBD(
        [("s", "c"), ("c", "t")],
        {
            "c": {
                "reliability": life,
                "repairability": "instant",
                "inspection": {"interval": every},
                "upgrade": upgrade,
            }
        },
    )
    dates = every * np.arange(1.0, 25.0)
    np.testing.assert_allclose(
        rbd.point_unavailability(dates), 0.0, atol=1e-12
    )
    before = dates * (1.0 - 2.0**-40)
    assert rbd.point_unavailability(before).min() > 1e-3
    # A test's failures are those found by it, not the next one's.
    found = rbd.expected_failures(dates)
    np.testing.assert_allclose(found, rbd.expected_failures(before), rtol=1e-9)


@pytest.mark.parametrize("every", EVERY)
@pytest.mark.parametrize("state", ["new", "since the last", "long run"])
def test_a_group_that_is_tested_changes_at_its_tests(state, every):
    # Two redundant units with a common cause, on the diagram's calendar,
    # which a third part's tests (it all but never fails) make six intervals
    # long. Repaired in no time at their tests' own times; or off line, both,
    # for a fixed time from then, exactly.
    first = every
    at_first: object = None
    if state == "since the last":
        first = every - 0.3 * every
        known = NodeState(age=2 * every, since_scheduled=0.3 * every)
        at_first = {"a": known, "b": known}
    elif state == "long run":
        at_first = "stationary"
    dates = chain_due(first, every, np.arange(25.0))
    before, after = dates * (1.0 - 2.0**-40), dates * (1.0 + 2.0**-40)
    for length in (0.0, 0.05 * every):
        tests: dict = {"interval": every}
        if length:
            tests["duration"] = FIXED([length])
        part = {
            "reliability": surv.Exponential.from_params([0.25 / every]),
            "repairability": "instant",
            "inspection": tests,
        }
        rest = {
            "reliability": surv.Exponential.from_params([1e-15 / every]),
            "repairability": "instant",
            "inspection": {"interval": 6 * every, "offset": 0.5 * every},
        }
        rbd = RepairableRBD(
            [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")],
            {"a": part, "b": part, "c": rest},
            ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.2))],
        )
        failed = rbd.point_unavailability(before, state=at_first)
        assert 1e-3 < failed.min() and failed.max() < 0.1
        down = rbd.point_unavailability(dates, state=at_first)
        np.testing.assert_allclose(down, 1.0 if length else 0.0, atol=1e-12)
        if length:
            ends = dates + length
            down = rbd.point_unavailability(ends, state=at_first)
            np.testing.assert_allclose(down, 0.0, atol=1e-12)
            # (A window leaves out the test that starts as it ends.)
            stops = [
                rbd.expected_events(x, state=at_first).system_planned_outages
                for x in (before, dates, after)
            ]
            np.testing.assert_allclose(stops[1], stops[0], rtol=1e-9)
            assert (stops[2] - stops[1]).min() > 0.9


@pytest.mark.parametrize("nested", [False, True])
def test_the_system_counts_each_of_its_parts_events_once(nested):
    # Two parts in series, replaced at different phases, that all but never
    # fail: the system's planned outages are theirs, at a window's end on
    # any of them, however long after they have settled into repeating.
    part = {
        "reliability": surv.Weibull.from_params([1e9, 2.0]),
        "repairability": surv.ExactEventTime.from_params([0.01]),
        "preventive": {
            "policy": "block",
            "interval": 0.7,
            "duration": surv.ExactEventTime.from_params([0.001]),
        },
    }
    rbd = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")], {"a": part, "b": part}
    )
    state = {
        "a": NodeState(age=0.567, since_scheduled=0.567),
        "b": NodeState(age=0.282, since_scheduled=0.282),
    }
    if nested:
        rbd = RepairableRBD([("s", "n"), ("n", "t")], {"n": rbd})
        state = {"n": state}
    k = np.array([0, 1, 2, 3, 7, 12, 25, 60])
    for first, other in (
        (0.7 - 0.567, 0.7 - 0.282),
        (0.7 - 0.282, 0.7 - 0.567),
    ):
        due = first + k * 0.7
        events = rbd.expected_events(
            np.concatenate([due - 1e-9, due, due + 1e-9]), state=state
        )
        # Its parts' own at every end: at a replacement's time by one float
        # or the next, on the same side of it.
        counts = events.system_planned_outages
        own = sum(events.node_preventive.values())
        np.testing.assert_allclose(counts, own, atol=1e-6)
        # This part's before then, and the other's.
        before = k + np.ceil((due - other) / 0.7)
        counts = counts.reshape(3, -1)
        np.testing.assert_allclose(counts[0], before, atol=1e-6)
        np.testing.assert_allclose(counts[2], before + 1, atol=1e-6)


# -- parts tested at one time -----------------------------------------------


@pytest.mark.parametrize("arranged", ["in parallel", "in series"])
def test_a_part_goes_off_line_before_another_s_test_renews_it(arranged):
    # Every 25, a's test takes it off line for 2, and b's, in no time,
    # renews it if it has failed. The planned stop comes before the
    # restoration: b is still down, if it has failed, as a goes off line.
    # So a's test takes a pair down with b failed (for no length), and the
    # two in series with b working.
    rbd = RepairableRBD(
        (
            [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
            if arranged == "in parallel"
            else [("s", "a"), ("a", "b"), ("b", "t")]
        ),
        {
            "a": {
                "reliability": NEVER,
                "repairability": "instant",
                "inspection": {"interval": 25.0, "duration": FIXED([2.0])},
            },
            "b": {
                "reliability": W([40.0, 2.0]),
                "repairability": "instant",
                "inspection": {"interval": 25.0},
            },
        },
    )
    # The chance that b is found failed at each test: its first unit's, and
    # those of the units put in at the tests before.
    fails = np.diff(1.0 - np.exp(-((25.0 * np.arange(4) / 40.0) ** 2)))
    first = fails[0]
    second = fails[1] + first * fails[0]
    failed = first + second + fails[2] + first * fails[1] + second * fails[0]
    stopped = failed if arranged == "in parallel" else 3.0 - failed
    events = rbd.expected_events(90.0)
    assert events.system_planned_outages == pytest.approx(stopped, rel=1e-9)
    run = rbd.availability(90.0, mc_samples=4000, seed=1, engine="python")
    assert run.system_planned_outages / 4000 == pytest.approx(
        stopped, abs=5 * np.sqrt(0.75 / 4000)
    )


@pytest.mark.parametrize("arranged", ["in parallel", "in series"])
def test_parts_renewed_at_one_test_come_back_one_at_a_time(arranged):
    # Two parts that do not fail for years but for the 0.4 dead on
    # arrival, tested together: at the k-th test each is down with
    # probability 0.4 ** k, and renewed. One dead on arrival fails before
    # the next is back, so a, first in the diagram, finds b as it was
    # before the test, and b finds a as it is after it.
    dead = 0.4
    part = {
        "reliability": W([1e4, 8.0], f0=dead),
        "repairability": "instant",
        "inspection": {"interval": 10.0},
    }
    if arranged == "in parallel":
        edges = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
        failures = dead**2  # at 0, together
    else:
        edges = [("s", "a"), ("a", "b"), ("b", "t")]
        failures = 1.0 - (1.0 - dead) ** 2
    # At 0 a fails before b: in series that is the system's failure.
    by_a = 0.0 if arranged == "in parallel" else dead
    for k in (1, 2, 3):
        before, after = dead**k, dead ** (k + 1)
        if arranged == "in parallel":
            first, second = after * before, after * after
        else:
            first, second = after * (1.0 - before), after * (1.0 - after)
        by_a, failures = by_a + first, failures + first + second
    rbd = RepairableRBD(edges, {"a": part, "b": part})
    events = rbd.expected_events(35.0)
    assert events.system_failures == pytest.approx(failures, rel=1e-9)
    shares = rbd.barlow_proschan_importance(window=35.0)
    assert shares["a"] == pytest.approx(by_a / failures, rel=1e-9)
    run = rbd.availability(35.0, mc_samples=20_000, seed=1, engine="python")
    assert run.system_failures / 20_000 == pytest.approx(failures, rel=0.02)


@pytest.mark.parametrize("crews, shock", [(None, 0.01), (1, 0.0), (1, 0.01)])
def test_units_dead_on_arrival_that_share_a_crew_or_shocks(crews, shock):
    # Two units in parallel, 0.6 and 0.1 of them dead on arrival, that one
    # crew repairs, or that shocks fail each with a chance of 1/2, or both.
    # The chain's states are those down, in the order they failed: the
    # crews take the first of them. One that ends a repair takes the next,
    # and then the unit is put in, which if dead waits its turn, and has
    # failed the system if the other is down.
    fails, mends = {"a": 1 / 100, "b": 1 / 150}, {"a": 1 / 20, "b": 1 / 30}
    dead, t = {"a": 0.6, "b": 0.1}, 400.0
    states = [(), ("a",), ("b",), ("a", "b"), ("b", "a")]
    chain = np.zeros((8, 8))  # and hours down, failures, the system's

    def move(rate, before, after, failures, system):
        i = states.index(before)
        chain[i, states.index(after)] += rate
        chain[i, i] -= rate
        chain[i, 6:] += rate * failures, rate * system

    causes = [(fails["a"], "a"), (fails["b"], "b")]
    causes += [(shock / 4, struck) for struck in ("a", "b", "ab")]
    for down in states:
        chain[states.index(down), 5] = len(down) == 2
        for rate, struck in causes:
            struck = [unit for unit in struck if unit not in down]
            if struck:
                after = (*down, *struck)
                move(rate, down, after, len(struck), len(after) == 2)
        for unit in down[:crews]:
            others = tuple(each for each in down if each != unit)
            move(mends[unit] * (1 - dead[unit]), down, others, 0, 0)
            again = (*others, unit)
            move(mends[unit] * dead[unit], down, again, 1, len(again) == 2)
    start = np.zeros(8)
    for lost in states[:4]:
        chance = np.prod([dead[u] if u in lost else 1 - dead[u] for u in "ab"])
        start[states.index(lost)] = chance
        start[6:] += chance * len(lost), chance * (len(lost) == 2)
    right = (start @ expm(chain * t))[5:]

    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {
            unit: {
                "reliability": surv.Exponential.from_params(
                    [fails[unit]], f0=dead[unit]
                ),
                "repairability": surv.Exponential.from_params([mends[unit]]),
            }
            for unit in "ab"
        },
        repair_crews=crews,
        ccf_groups=(
            [CCFGroup(["a", "b"], Shocks(shock, 0.5))] if shock else []
        ),
    )
    runs = rbd.simulate_timelines(t, mc_samples=1000, seed=1)
    given = [
        t - runs.system.uptime,
        sum(each.failures for each in runs.components.values()),
        runs.system.failures,
    ]
    for counted, expected in zip(given, right):
        error = np.std(counted) / np.sqrt(1000)
        assert np.mean(counted) == pytest.approx(expected, abs=4 * error)


def test_units_put_in_at_a_stop_are_maintained_at_it():
    # Two units maintained together, each replaced at any failure of the
    # other, however new. Half are dead on arrival: at 0 each fails with
    # chance 1/2, which is one stop if either does (3/4), and one that works
    # is replaced if the other failed (1/2 of one).
    unit = {
        "reliability": surv.Exponential.from_params([1e-9], f0=0.5),
        "repairability": surv.Exponential.from_params([1e-3]),
        "repair_cost": 1.0,
        "preventive": {
            "policy": "age",
            "interval": 1e9,
            "opportunity": 0.0,
            "duration": surv.Exponential.from_params([1e-3]),
            "cost": 1.0,
        },
        "group": "together",
    }
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": unit, "b": unit},
        maintenance_groups={"together": {"setup_cost": 1.0}},
    )
    run = rbd.availability(1e-3, mc_samples=4000, seed=1)
    spent = run.cost.by_category
    for what, expected in (
        ("repair", 1),
        ("preventive", 0.5),
        ("setup", 0.75),
    ):
        assert spent[what] == pytest.approx(
            expected, abs=4 * 0.5**0.5 / 4000**0.5
        )
    # The system is down at 0 where both failed, by a failure (1/4), and
    # where the one that worked is replaced, by planned work (1/2).
    assert run.system_failures / 4000 == pytest.approx(0.25, abs=0.03)
    assert run.system_planned_outages / 4000 == pytest.approx(0.5, abs=0.03)


@pytest.mark.parametrize("arranged", ["in parallel", "in series"])
def test_the_long_run_takes_the_tests_at_one_time_in_the_same_order(arranged):
    # a never fails, and is off line for 2 in every 25 for its test; b is
    # exponential, down as each test falls due with probability
    # 1 - exp(-1/2), and renewed after a has stopped.
    rate = 0.5 / 25.0
    failed = 1.0 - np.exp(-rate * 25.0)
    parts = {
        "a": {
            "reliability": NEVER,
            "repairability": "instant",
            "inspection": {"interval": 25.0, "duration": FIXED([2.0])},
        },
        "b": {
            "reliability": surv.Exponential.from_params([rate]),
            "repairability": "instant",
            "inspection": {"interval": 25.0},
        },
    }
    if arranged == "in parallel":
        rbd = RepairableRBD(
            [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")], parts
        )
        # Down where b fails with a off line, and at each test that finds
        # b failed, for no length.
        failures = (1.0 - np.exp(-rate * 2.0)) / 25.0
        stops = failed / 25.0
        down = 2.0 - (1.0 - np.exp(-rate * 2.0)) / rate
    else:
        rbd = RepairableRBD([("s", "a"), ("a", "b"), ("b", "t")], parts)
        failures = (np.exp(-rate * 2.0) - np.exp(-rate * 25.0)) / 25.0
        stops = (1.0 - failed) / 25.0
        down = 25.0 - (np.exp(-rate * 2.0) - np.exp(-rate * 25.0)) / rate
    assert rbd.system_failure_frequency() == pytest.approx(failures, rel=1e-8)
    assert rbd.mean_unavailability() == pytest.approx(down / 25.0, rel=1e-8)
    assert rbd.mean_down_time() == pytest.approx(
        down / 25.0 / (failures + stops), rel=1e-8
    )


@pytest.mark.parametrize("arranged", ["in parallel", "in series"])
def test_parts_come_back_one_at_a_time_in_the_long_run(arranged):
    # Tested every 10, a lasts 27 (to 1 in 200) and b 22, but for the 0.4
    # of the units dead on arrival. So a unit is renewed at the next test
    # with probability 0.4 and else at the third: at a test in S = 2.2, on
    # average. In the interval after a test each is dead from the start
    # with probability 0.4 / S, and b fails 2 into it, and a 7, with 0.6 / S.
    dead, S = 0.4, 2.2
    lives = {"a": W([27.0, 300.0], f0=dead), "b": W([22.0, 300.0], f0=dead)}
    parts = {
        name: {
            "reliability": life,
            "repairability": "instant",
            "inspection": {"interval": 10.0},
        }
        for name, life in lives.items()
    }
    # Each failure, and how likely the other part is to be down then: a's
    # and b's dead on arrival at the test (a first), then b's and a's.
    chances = [
        (dead / S, 1.0 / S),
        (dead / S, dead / S),
        ((1.0 - dead) / S, dead / S),
        ((1.0 - dead) / S, 1.0 / S),
    ]
    if arranged == "in parallel":
        edges = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
        failures = sum(fails * down for fails, down in chances)
    else:
        edges = [("s", "a"), ("a", "b"), ("b", "t")]
        failures = sum(fails * (1.0 - down) for fails, down in chances)
    rbd = RepairableRBD(edges, parts)
    assert rbd.system_failure_frequency() == pytest.approx(
        failures / 10.0, rel=1e-6
    )
    shares = rbd.barlow_proschan_importance()
    assert sum(shares.values()) == pytest.approx(1.0)


def test_a_part_goes_off_line_before_a_test_renews_a_group():
    # a and b share a tenth of their failures and are renewed at tests
    # every 100, at which c, which never fails, goes off line for 2: all
    # three in parallel, so the stop is an outage where the test finds a
    # and b both failed, and it fails where both then fail within it.
    rate, beta, every, off = 1.0 / 150.0, 0.1, 100.0, 2.0
    member = {
        "reliability": surv.Exponential.from_params([rate]),
        "repairability": "instant",
        "inspection": {"interval": every},
    }
    rbd = RepairableRBD(
        [("s", n) for n in "abc"] + [(n, "t") for n in "abc"],
        {
            "a": member,
            "b": member,
            "c": {
                "reliability": NEVER,
                "repairability": "instant",
                "inspection": {"interval": every, "duration": FIXED([off])},
            },
        },
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(beta))],
    )

    def both(t):
        """The chance that both have failed ``t`` after a test."""
        return 1.0 - 2.0 * np.exp(-rate * t) + np.exp(-(2 - beta) * rate * t)

    # The time both are down in the first ``off`` of an interval.
    down = (
        off
        - 2.0 * (1.0 - np.exp(-rate * off)) / rate
        + (1.0 - np.exp(-(2 - beta) * rate * off)) / ((2 - beta) * rate)
    )
    events = rbd.expected_events(350.0)
    assert events.system_planned_outages == pytest.approx(
        3 * both(every), rel=1e-9
    )
    assert events.system_failures == pytest.approx(3 * both(off), rel=1e-7)
    assert rbd.system_failure_frequency() == pytest.approx(
        both(off) / every, rel=1e-7
    )
    assert rbd.mean_down_time() == pytest.approx(
        down / (both(off) + both(every)), rel=1e-6
    )


def test_a_group_goes_off_line_before_a_test_renews_another_part():
    # The other way about: a and b, both needed, go off line for 2 at
    # their tests, and c, in parallel with them, is renewed at its own.
    rate, beta, every, off = 1.0 / 150.0, 0.1, 100.0, 2.0
    member = {
        "reliability": surv.Exponential.from_params([rate]),
        "repairability": "instant",
        "inspection": {"interval": every, "duration": FIXED([off])},
    }
    rbd = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t"), ("s", "c"), ("c", "t")],
        {
            "a": member,
            "b": member,
            "c": {
                "reliability": surv.Exponential.from_params([rate]),
                "repairability": "instant",
                "inspection": {"interval": every},
            },
        },
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(beta))],
    )
    failed = 1.0 - np.exp(-rate * every)
    # Both up as a test falls due: since 0, or since the last test ended.
    first = np.exp(-(2 - beta) * rate * every)
    later = np.exp(-(2 - beta) * rate * (every - off))
    events = rbd.expected_events(350.0)
    assert events.system_planned_outages == pytest.approx(
        failed * (first + 2 * later), rel=1e-7
    )
    # In the long run it goes down where c fails with a and b off line, or
    # either with the other down, and by the stop above; it is up while
    # any path is.
    up = 1.0 / rbd.mean_down_time() * rbd.mean_unavailability()
    assert up == pytest.approx(
        rbd.system_failure_frequency() + failed * later / every, rel=1e-7
    )


# -- times a rounding apart --------------------------------------------------

#: The hours in each unit of time.
UNITS = {
    "hours": 1.0,
    "days": 24.0,
    "weeks": 168.0,
    "months": 730.5,
    "years": 8766.0,
}


def arrange(arranged, *parts, **more):
    """``parts`` (a, b, ...) ``arranged``, as a diagram."""
    names = [chr(ord("a") + n) for n in range(len(parts))]
    if arranged == "in parallel":
        edges = [("s", n) for n in names] + [(n, "t") for n in names]
    else:
        edges = list(zip(["s", *names], [*names, "t"]))
    return RepairableRBD(edges, dict(zip(names, parts)), **more)


def stopped_and_renewed(every, hour, offset=0.0):
    """a, which never fails and is off line for 2 h every third interval of
    ``every`` hours, and b, tested every interval in no time (from
    ``offset``, if not at the first interval's end)."""
    a = {
        "reliability": NEVER,
        "repairability": "instant",
        "inspection": {
            "interval": 3 * every * hour,
            "duration": FIXED([2 * hour]),
        },
    }
    b = {
        "reliability": W([1.6 * every * hour, 2.0]),
        "repairability": "instant",
        "inspection": {"interval": every * hour},
    }
    if offset:
        b["inspection"]["offset"] = offset * hour
    return a, b


def found_failed(tests):
    """The chance that b (above) is found failed at each of ``tests``: its
    first unit, or one put in at an earlier test."""
    fails = np.diff(1.0 - np.exp(-((np.arange(tests + 1) / 1.6) ** 2)))
    renewed = [1.0]
    for n in range(1, tests + 1):
        renewed.append(sum(renewed[j] * fails[n - j - 1] for j in range(n)))
    return np.array(renewed[1:])


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("nested", [False, True])
def test_tasks_due_together_are_at_one_instant_in_any_unit(nested, unit):
    # Three in parallel: a and c never fail, and go off line for 2 h every
    # 163.5 h and every 109; b is tested every 54.5, in no time. All fall due
    # every 327 h, by sums of their own that in most units of time are floats
    # a rounding apart. They are one time: a and c go off line, which takes
    # the system down if b has failed, and then b's test renews it.
    hour, every = 1.0 / UNITS[unit], 54.5
    a, b = stopped_and_renewed(every, hour)
    c = {**a, "inspection": {**a["inspection"], "interval": 109.0 * hour}}
    rbd = arrange("in parallel", a, b, c)
    if nested:
        rbd = RepairableRBD([("s", "n"), ("n", "t")], {"n": rbd})
    first, second = found_failed(12)[[5, 11]]
    ends = np.array([326.0, 328.0, 681.25]) * hour
    counted = rbd.expected_events(ends).system_planned_outages
    np.testing.assert_allclose(
        counted, [0.0, first, first + second], rtol=0, atol=1e-8
    )


@pytest.mark.parametrize("unit", UNITS)
def test_a_window_ending_on_an_instant_ends_before_it_in_any_unit(unit):
    # Two in series that never fail, off line for 2 h every 163.5 h and every
    # 109. A window that ends as both go, by either's own sum, holds the
    # three stops before, whatever other windows are asked for.
    hour = 1.0 / UNITS[unit]
    a, _ = stopped_and_renewed(54.5, hour)
    c = {**a, "inspection": {**a["inspection"], "interval": 109.0 * hour}}
    rbd = arrange("in series", a, c)
    for times, part in ((2, a), (3, c)):
        end = times * part["inspection"]["interval"]
        for asked in ([end], [end, 2.0 * end]):
            events = rbd.expected_events(np.array(asked))
            stops = events.system_planned_outages[0]
            assert stops == pytest.approx(3.0, abs=1e-8)


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("arranged", ["in parallel", "in series"])
def test_units_put_in_together_are_at_one_instant_in_any_unit(arranged, unit):
    # Two parts that do not fail for years but for the 0.4 dead on arrival,
    # a tested every 163.5 h and b every 109: each test finds the part down
    # if every unit so far was dead, and puts in one that may be too. At
    # every 327 h a's is in, and found dead, before b's.
    hour, dead = 1.0 / UNITS[unit], 0.4
    parts = {
        name: {
            "reliability": W([5e4 * hour, 8.0], f0=dead),
            "repairability": "instant",
            "inspection": {"interval": every * hour},
        }
        for name, every in (("a", 163.5), ("b", 109.0))
    }
    parallel = arranged == "in parallel"
    down = {"a": dead, "b": dead}
    failures = dead**2 if parallel else 1.0 - (1.0 - dead) ** 2
    by_a = 0.0 if parallel else dead  # at 0, a before b
    for n in range(1, 13):  # every 54.5 h
        for name, other, every in (("a", "b", 3), ("b", "a", 2)):
            if n % every == 0:
                down[name] *= dead
                at = down[other] if parallel else 1.0 - down[other]
                failures += down[name] * at
                by_a += down[name] * at * (name == "a")
    rbd = arrange(arranged, *parts.values())
    window = 681.25 * hour
    events = rbd.expected_events(window)
    assert events.system_failures == pytest.approx(failures, rel=1e-9)
    shares = rbd.barlow_proschan_importance(window=window)
    assert shares["a"] == pytest.approx(by_a / failures, rel=1e-9)


@pytest.mark.parametrize("unit", UNITS)
def test_what_comes_back_at_an_instant_is_back_in_any_unit(unit):
    # Two in parallel: a never fails, and is back from its stop every
    # 163.5 h as b is tested, every 54.5. If b was dead on arrival its test
    # puts in another, which may be too: a, before it in the diagram, is back
    # by then, and the system does not fail.
    hour, dead = 1.0 / UNITS[unit], 0.4
    a, b = stopped_and_renewed(54.5, hour, offset=2.0)
    b["reliability"] = W([5e4 * hour, 8.0], f0=dead)
    events = arrange("in parallel", a, b).expected_events(681.25 * hour)
    assert events.system_failures == pytest.approx(0.0, abs=1e-8)
    # At a's stops, b has been tested 3, 6, 9 and 12 times.
    down = sum(dead ** (1 + tests) for tests in (3, 6, 9, 12))
    assert events.system_planned_outages == pytest.approx(down, rel=1e-6)


@pytest.mark.parametrize("unit", UNITS)
def test_a_value_at_a_date_is_the_one_at_it_in_any_unit(unit):
    # A unit is taken down on its date to be replaced, in a time that may be
    # as short as you like: at that instant, or a rounding before it, it is
    # not up, though a rounding later it may be. One tested then, and mended
    # in no time, is not down, though it may fail as soon after.
    hour = 1.0 / UNITS[unit]
    every = 163.5 * hour
    dates = every * np.arange(1, 8)
    takes = surv.Exponential.from_params([2.0 / hour])
    lasts = {"reliability": W([1e9 * hour, 8.0]), "repairability": "instant"}
    block = {"policy": "block", "interval": every, "duration": takes}
    given = {"replace_at": list(dates), "duration": takes}
    by_age = {"interval": every, "duration": takes}
    tested = {
        "reliability": W([5e3 * hour, 0.5]),
        "repairability": "instant",
        "inspection": {"interval": every},
    }
    for part, asked, on in (
        ({**lasts, "preventive": block}, "point_availability", dates),
        ({**lasts, "preventive": given}, "point_availability", dates),
        # (The next falls due as long after this one is over, whenever.)
        ({**lasts, "preventive": by_age}, "point_availability", dates[:1]),
        (tested, "point_unavailability", dates),
    ):
        values = getattr(arrange("in series", part), asked)
        for at in (on, np.nextafter(on, 0.0)):
            # (To the rounding of 1: read just after, it was some 1e-12.)
            np.testing.assert_allclose(values(at), 0.0, atol=1e-14)


@pytest.mark.parametrize("unit", UNITS)
def test_replacements_due_together_share_a_set_up_in_any_unit(unit):
    # Two parts that all but never fail, replaced every 163.5 h and every
    # 109: by 681.25 h they are due at 4 and 6 times, 2 of them the same.
    hour = 1.0 / UNITS[unit]
    parts = [
        {
            "reliability": W([1e9 * hour, 2.0]),
            "repairability": "instant",
            "preventive": {"policy": "block", "interval": every * hour},
            "group": "crane",
        }
        for every in (163.5, 109.0)
    ]
    crane = {"crane": {"setup_cost": 500}}
    rbd = arrange("in series", *parts, maintenance_groups=crane)
    spent = rbd.expected_cost(681.25 * hour).by_category
    assert spent["setup"] == pytest.approx(8 * 500, rel=1e-9)


@pytest.mark.parametrize("unit", UNITS)
def test_a_group_s_tests_are_at_one_instant_with_others_in_any_unit(unit):
    # a, b and d in parallel, in series with c. a and b share a tenth of
    # their failures, and are off line for 2 h at their tests, every 54.5 h;
    # d is tested then too, in no time; and c, which never fails, is off
    # line for 2 h every 163.5. A test takes the system down if d has failed
    # since its last, and every third does, with c: if it was up.
    hour, every, rate = 1.0 / UNITS[unit], 54.5, 1.0 / 150.0
    d = {
        "reliability": surv.Exponential.from_params([rate / hour]),
        "repairability": "instant",
        "inspection": {"interval": every * hour},
    }
    a = {**d, "inspection": {**d["inspection"], "duration": FIXED([2 * hour])}}
    c, _ = stopped_and_renewed(every, hour)
    rbd = RepairableRBD(
        [("s", n) for n in "abd"] + [(n, "c") for n in "abd"] + [("c", "t")],
        {"a": a, "b": a, "c": c, "d": d},
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1))],
    )
    failed = 1.0 - np.exp(-rate * every)
    # a and b, not failing in their tests, both since their last.
    in_use = np.append(every, np.full(11, every - 2.0))
    one = np.exp(-rate * in_use)
    both = 1.0 - 2.0 * one + np.exp(-1.9 * rate * in_use)
    outages = failed * (1.0 - both)
    outages[2::3] = 1.0 - failed * both[2::3]
    events = rbd.expected_events(12.5 * every * hour)
    assert events.system_planned_outages == pytest.approx(
        outages.sum(), rel=1e-7
    )


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("arranged", ["in parallel", "in series"])
def test_tasks_due_soon_together_are_at_one_instant_in_any_unit(
    arranged, unit
):
    # A task due in an hour is due at its interval, of years here, less what
    # has gone of it: its rounding is the interval's, not the hour's.
    hour, year = 1.0 / UNITS[unit], 8766.0
    rbd = arrange(arranged, *stopped_and_renewed(10 * year, hour))
    state = {
        name: NodeState(age=gone * hour, since_scheduled=gone * hour)
        for name, gone in (("a", 30 * year - 1), ("b", 10 * year - 1))
    }
    failed = found_failed(1)[0]
    if arranged == "in series":
        failed = 1.0 - failed
    events = rbd.expected_events(2 * hour, state=state)
    assert events.system_planned_outages == pytest.approx(failed, rel=1e-6)


@pytest.mark.parametrize("before", [True, False])
@pytest.mark.parametrize("longest", [1e3, 1e15])
def test_tasks_just_apart_are_two(before, longest):
    # Three in series: b's tests a millionth of an interval before a's stops,
    # or after them, so that as a goes off line b has been renewed, or is
    # still down if it has failed. How long a third part's interval is
    # changes nothing.
    every, little = 54.5, 1e-6
    offset = every * (1.0 - little if before else little)
    a, b = stopped_and_renewed(every, 1.0, offset)
    c = {**b, "reliability": NEVER, "inspection": {"interval": longest}}
    events = arrange("in series", a, b, c).expected_events(12.5 * every)
    failed = 0.0 if before else found_failed(12)[2::3].sum()
    assert events.system_planned_outages == pytest.approx(4 - failed, abs=1e-5)


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("arranged", ["in parallel", "in series"])
def test_the_long_run_is_the_same_in_any_unit(arranged, unit):
    # As at first, b's failures at a constant rate.
    hour, every = 1.0 / UNITS[unit], 54.5
    rate, off = 1.0 / 80.0, 2.0
    a, b = stopped_and_renewed(every, hour)
    b["reliability"] = surv.Exponential.from_params([rate / hour])
    c = {**a, "inspection": {**a["inspection"], "interval": 109.0 * hour}}
    rbd = arrange(arranged, a, b, c)
    # b fails in an interval between its tests, and in its first 2 h.
    failed = 1.0 - np.exp(-rate * every)
    soon = 1.0 - np.exp(-rate * off)
    if arranged == "in parallel":
        # Down where b fails with a and c off line, every sixth interval,
        # and at once if they go with it failed.
        failures, stops, down = soon, failed, off - soon / rate
    else:
        # Of six intervals four start with a stop: b's failures in it are
        # not the system's.
        failures = 4 * (failed - soon) + 2 * failed
        stops = 4 * (1.0 - failed)
        down = 6 * every - failures / rate
    assert rbd.system_failure_frequency() == pytest.approx(
        failures / (6 * every * hour), rel=1e-6
    )
    assert rbd.mean_down_time() == pytest.approx(
        down * hour / (failures + stops), rel=1e-6
    )


# -- the simulation, in any unit of time ------------------------------------


@pytest.mark.parametrize("engine", ["python", "numba"])
@pytest.mark.parametrize("unit", UNITS)
def test_a_simulation_takes_work_due_together_at_one_instant(unit, engine):
    # Either of two is enough: one off line for 24 h every 3,000 h, the other
    # tested every 1,000 h. The first goes off line just before the test that
    # would renew the second, so the system goes down if that has failed since
    # its last test: at each of the 9 dates before 30,000 h, the tenth being
    # at the end and so outside.
    if engine == "numba":
        pytest.importorskip("numba")
    hour, n = 1.0 / UNITS[unit], 4_000
    a = {
        "reliability": NEVER,
        "repairability": "instant",
        "inspection": {
            "interval": 3000 * hour,
            "duration": FIXED([24 * hour]),
        },
    }
    b = {
        "reliability": surv.Exponential.from_params([1e-4 / hour]),
        "repairability": "instant",
        "inspection": {"interval": 1000 * hour},
    }
    run = arrange("in parallel", a, b).availability(
        30_000 * hour, mc_samples=n, seed=1, engine=engine
    )
    failed = 1.0 - np.exp(-0.1)
    error = np.sqrt(9 * failed * (1.0 - failed) / n)
    assert abs(run.system_planned_outages / n - 9 * failed) < 3 * error


def fixed_works(hour):
    """Diagrams of work of fixed lengths and dates, in units of 1 / ``hour``
    hours, much of which falls at one time by sums of its own."""

    def tested(life, every, offset=0, **more):
        return {
            "reliability": life,
            "repairability": more.pop("repair", "instant"),
            "inspection": {
                "interval": every * hour,
                "offset": offset * hour,
                **{key: FIXED([x * hour]) for key, x in more.items()},
            },
        }

    def replaced(life, every, policy="block", **more):
        return {
            "reliability": life,
            "repairability": FIXED([100 * hour]),
            "preventive": {
                "interval": every * hour,
                "policy": policy,
                **{key: FIXED([x * hour]) for key, x in more.items()},
            },
        }

    def wears(x):
        return W([x * hour, 2.0])

    def lasts(x):
        return FIXED([x * hour])

    plain = {
        "reliability": FIXED([700 * hour]),
        "repairability": FIXED([100 * hour]),
    }
    # (Of the kinds tried, one whose failures do turn on the order.)
    spare = {
        "reliability": FIXED([700 * hour]),
        "repairability": FIXED([200 * hour]),
        "standby": {"units": 3, "k": 2, "dormancy_factor": 0.0},
    }
    tests = arrange(
        "in parallel",
        tested(wears(1600), 300, duration=2),
        tested(wears(1600), 100),
        tested(FIXED([500 * hour]), 100, duration=100),
    )
    tasks = arrange(
        "in series",
        replaced(wears(2000), 700, duration=100),
        replaced(wears(2000), 200, policy="age"),
        plain,
    )
    return {
        "tests": tests,
        "tasks": tasks,
        "a crew": arrange(
            "in parallel",
            replaced(FIXED([900 * hour]), 700, duration=100),
            plain,
            plain,
            tested(wears(500), 100, repair=FIXED([200 * hour])),
            repair_crews=1,
        ),
        "a group": arrange("in series", spare, tested(wears(900), 100)),
        "nested": arrange("in parallel", tests, tasks, plain),
        # On its own: back as its next task falls due, which it misses, or
        # failing as it does, which comes first.
        "back on a date": arrange(
            "in series", replaced(lasts(600), 700, duration=20)
        ),
        "back at a test": arrange(
            "in series", tested(lasts(450), 100, duration=100)
        ),
        "fails on a date": arrange("in series", replaced(lasts(600), 1300)),
        # At 300 h and every 600 after, the first of the nested pair goes
        # off line and the second is back: down, then up.
        "nested, twice at once": arrange(
            "in parallel",
            tested(NEVER, 100, duration=10),
            arrange(
                "in parallel",
                tested(NEVER, 600, offset=300, duration=100),
                tested(NEVER, 600, offset=200, duration=100),
            ),
        ),
        # The same of a cold pair, one unit failing as the other is back.
        "a group, twice at once": arrange(
            "in parallel",
            {"reliability": lasts(300), "repairability": lasts(100)},
            {
                "reliability": lasts(300),
                "repairability": lasts(300),
                "standby": {"units": 2, "k": 1, "dormancy_factor": 0.0},
            },
        ),
        "nested in nested": arrange(
            "in series", arrange("in parallel", tasks, plain), tests
        ),
    }


@pytest.mark.parametrize("engine", ["python", "numba"])
@pytest.mark.parametrize("unit", [unit for unit in UNITS if unit != "hours"])
@pytest.mark.parametrize("name", fixed_works(1.0))
def test_a_simulation_is_the_same_in_any_unit(name, unit, engine):
    # Counted in whole hours every time above is exact; in any other unit
    # they are roundings apart, and the same simulations have the same
    # events.
    if engine == "numba":
        pytest.importorskip("numba")
    hour = 1.0 / UNITS[unit]
    runs = [
        fixed_works(h)[name].availability(
            20_000 * h,
            mc_samples=200,
            seed=5,
            engine=how,
            control_variate=False,
        )
        for h, how in ((1.0, "python"), (hour, engine))
    ]
    whole, other = runs
    if engine == "numba":
        # To the last bit the Python loop's, in this unit too.
        python = fixed_works(hour)[name].availability(
            20_000 * hour,
            mc_samples=200,
            seed=5,
            engine="python",
            control_variate=False,
        )
        np.testing.assert_array_equal(other.uptimes, python.uptimes)
        np.testing.assert_array_equal(other.timeline, python.timeline)
        assert other.node_uptime == python.node_uptime
    for key in (
        "system_failures",
        "system_planned_outages",
        "system_restorations",
        "system_planned_downtime",
    ):
        assert getattr(other, key) == pytest.approx(
            getattr(whole, key) * (hour if key.endswith("time") else 1),
            rel=1e-9,
            abs=1e-6 * hour,
        ), key
    assert whole.system_failures + whole.system_planned_outages > 200
    np.testing.assert_allclose(other.uptimes, whole.uptimes * hour, rtol=1e-9)
    for node, uptime in whole.node_uptime.items():
        assert other.node_uptime[node] == pytest.approx(uptime * hour)


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("name", [n for n in fixed_works(1.0) if "twice" in n])
def test_no_event_is_taken_before_the_last(name, unit):
    # What is left of a nested diagram's, or a group's, own instant is not
    # before the event of another's, a rounding later, that it has met.
    end = 20_000 / UNITS[unit]
    rbd = fixed_works(1.0 / UNITS[unit])[name]
    rbd.initialize_event_queue(end)
    times = [rbd.next_event()[0]]
    while times[-1] < end:
        times.append(rbd.next_event()[0])
    assert len(times) > 60
    assert np.diff(times).min() == 0.0


# -- a window that ends on a date, in any unit ------------------------------


def alone_on_dates(kind, every, hour):
    """A unit whose work falls every ``every`` hours, and what does: never
    failing, its test or task taking 2 h, or in no time; or failing, of a
    fixed life, replaced in no time."""
    interval, two = every * hour, FIXED([2 * hour])
    never = {"reliability": NEVER, "repairability": "instant"}
    return {
        "off for tests": (
            {**never, "inspection": {"interval": interval, "duration": two}},
            "node_inspections",
        ),
        "off for tasks": (
            {
                **never,
                "preventive": {
                    "interval": interval,
                    "policy": "block",
                    "duration": two,
                },
            },
            "node_preventive",
        ),
        "tasks in no time": (
            {**never, "preventive": {"interval": interval, "policy": "block"}},
            "node_preventive",
        ),
        "a fixed life": (
            {"reliability": FIXED([interval]), "repairability": "instant"},
            "node_failures",
        ),
    }[kind]


ALONE = ["off for tests", "off for tasks", "tasks in no time", "a fixed life"]


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("kind", ALONE)
def test_what_falls_as_a_window_ends_is_outside_it_in_any_unit(kind, unit):
    # The n-th falls as the window of n intervals ends: n - 1 are in it,
    # though in most units of time n intervals added up round to either side
    # of the window's end. The windows' own counts, their costs and the
    # periods of a present value agree, and so does the simulation.
    hour = 1.0 / UNITS[unit]
    for every in (3000, 1100, 700, 130, 54.5):
        spec, key = alone_on_dates(kind, every, hour)
        priced = {**spec, "replace_cost": 1.0}
        for work in ("preventive", "inspection"):
            if work in spec:
                priced[work] = {**spec[work], "cost": 1.0}
        rbd = arrange("in series", priced)
        ends = np.array([(n * every) * hour for n in (3, 7, 10, 13)])
        whole = np.array([2.0, 6.0, 9.0, 12.0])
        given = rbd.expected_events(ends)
        np.testing.assert_allclose(getattr(given, key)["a"], whole, rtol=1e-9)
        if kind.startswith("off"):
            np.testing.assert_allclose(given.system_planned_outages, whole)
        inside = rbd.expected_events_by_window(ends)
        np.testing.assert_allclose(getattr(inside, key)["a"], [2, 4, 3, 3])
        np.testing.assert_allclose(rbd.expected_cost(ends).mean, whole)
        npv = rbd.expected_npv(ends[-1], discount_rate=0.0, periods=ends)
        flows = np.zeros(4)
        for row in npv.cash_flows:
            flows[row["period"] - 1] -= row["present_value"]
        np.testing.assert_allclose(flows, [2, 4, 3, 3])
        for end, count in zip(ends, whole):
            run = rbd.cost(end, mc_samples=2, seed=1, control_variate=False)
            assert run.sample_mean == pytest.approx(count)


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("known", [False, True])
@pytest.mark.parametrize("work", ["tests", "block", "condition"])
def test_a_value_at_a_date_is_the_one_just_after_it_in_any_unit(
    work, known, unit
):
    # Off line for 2 h from each date, and up just before it: new at 0, or 0.3
    # of an interval on from the last. (On condition, a unit that wears is as
    # good as sure to be replaced at each inspection.)
    hour = 1.0 / UNITS[unit]
    for every in (3000, 1100, 700, 130, 54.5):
        does = {"interval": every * hour, "duration": FIXED([2 * hour])}
        spec = {"reliability": NEVER, "repairability": "instant"}
        if work == "tests":
            spec["inspection"] = does
        else:
            spec["preventive"] = {**does, "policy": work}
        if work == "condition":
            spec["reliability"] = W([100.0 * every * hour, 6.0])
            spec["preventive"]["threshold"] = 1e-14
        since, state = 0.0, None
        if known:
            since = 0.3 * every
            state = {
                "a": NodeState(age=since * hour, since_scheduled=since * hour)
            }
        rbd = arrange("in series", spec)
        dates = (np.arange(1, 14) * every - since) * hour
        for at, up in ((0.0, 0.0), (1.9, 0.0), (2.0, 1.0), (-0.1, 1.0)):
            np.testing.assert_allclose(
                rbd.point_availability(dates + at * hour, state=state),
                up,
                atol=1e-9,
            )


@pytest.mark.parametrize("unit", UNITS)
def test_a_group_s_capacity_at_a_date_is_the_one_just_after_it(unit):
    # Two that carry 10 each, tested together and off line for 2 h.
    hour = 1.0 / UNITS[unit]
    for every in (1100, 700, 130, 54.5):
        part = {
            "reliability": surv.Exponential.from_params([1e-13 / hour]),
            "repairability": "instant",
            "inspection": {
                "interval": every * hour,
                "duration": FIXED([2 * hour]),
            },
        }
        rbd = arrange(
            "in parallel",
            part,
            part,
            capacity={"a": 10.0, "b": 10.0},
            ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.2))],
        )
        dates = (np.arange(1, 14) * every) * hour
        for at, carried in ((0.0, 0.0), (2.0, 20.0), (-0.1, 20.0)):
            np.testing.assert_allclose(
                rbd.point_capacity(dates + at * hour).mean, carried, atol=1e-6
            )


@pytest.mark.parametrize(
    "task",
    [
        {"replace_at": [71.71667999917653 * n for n in range(1, 41)]},
        # (Of a time that varies: the date is in its curve twice, summed in
        # two ways, a rounding apart at the 23rd.)
        {"policy": "block", "interval": 71.71667999917653},
    ],
)
def test_a_value_just_before_a_date_is_the_one_just_after(task):
    # Off line on each date, for more than a moment: a time a rounding before
    # one is at it, asked alone or with a later one. A little sooner is not.
    task["duration"] = surv.Exponential.from_params([1.7])
    unit = {
        "reliability": W([200.0, 3.0]),
        "repairability": surv.Gamma.from_params([2.0, 0.15]),
        "preventive": task,
    }
    rbd = arrange("in series", unit)
    for n in (1, 10, 23):
        date = n * 71.71667999917653
        for by in (0.0, 2e-16, 4e-16):
            t = date * (1.0 - by)
            for asked in ([t], [t, 2.0 * date]):
                down = rbd.point_unavailability(np.array(asked))[0]
                assert down == pytest.approx(1.0, abs=1e-9)
        assert rbd.point_unavailability(date * (1.0 - 1e-9)) < 0.9


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("method", ["exact", "simulate"])
def test_a_life_that_ends_as_a_mission_does_fails_it_in_any_unit(method, unit):
    # The chance of lasting past the end is none, however the phases' lengths,
    # or the missions', add up.
    hour = 1.0 / UNITS[unit]
    how: dict = {"method": method}
    if method == "simulate":
        how.update(mc_samples=20, seed=1)
    for every in (3000, 1100, 700, 130, 54.5):
        line = NonRepairableRBD(
            [("s", "a"), ("a", "t")], {"a": FIXED([7 * every * hour])}
        )
        for shares in ((1, 2, 4), (1,) * 7, (7,)):
            phases = [
                (n, x * every * hour, line) for n, x in enumerate(shares)
            ]
            assert PhasedMission(phases).reliability(**how) == 0.0
        # Six of the seven missions, and one failure, in the last.
        for age in (0, 2):
            leg = Leg(
                "flown",
                PhasedMission([("out", every * hour, line)]),
                count=7 - age,
            )
            campaign = Campaign([leg], {"A": {"a": age * every * hour}})
            done = campaign.missions_completed(**how).completed["A"]
            assert float(np.sum(done)) == 6 - age
            failed = campaign.failures(**how).failures["A"]["a"]
            assert float(np.sum(failed)) == 1.0


@pytest.mark.parametrize(
    "groups", [None, [CCFGroup(["a", "b"], BetaFactor(0.1))]]
)
def test_a_tree_s_and_a_network_s_values_are_read_at_the_date_too(groups):
    # Tested every 0.1, and repaired at once: just tested at 0.3, though the
    # third test's time is 0.30000000000000004, so that neither is down. A
    # little sooner each is down if it has failed in the last 0.1.
    unit = {
        "reliability": surv.Exponential.from_params([1e-3]),
        "repairability": "instant",
        "inspection": {"interval": 0.1},
    }
    units = {"a": unit, "b": unit}
    tree = FaultTree({"top": ("or", ["a", "b"])}, units, ccf_groups=groups)
    ends = {"a": ("s", "m"), "b": ("m", "t")}
    links = {n: (*ends[n], unit) for n in units}
    net = Network(links, "s", "t", capacity={"a": 1.0, "b": 1.0})
    asked = [
        lambda t: tree.gate_probabilities(t)["top"],
        tree.top_event_probability,
        tree.point_unavailability,
        net.point_unavailability,
        lambda t: 1.0 - net.point_capacity(t).meets(1.0),
    ]
    rate = 2e-3 if groups is None else 1.9e-3
    for k, value in enumerate(asked):
        assert value(0.3) == value(0.1 * 3) == pytest.approx(0.0, abs=1e-15)
        failing = 2e-3 if k > 2 else rate
        assert value(0.3 * (1.0 - 1e-9)) == pytest.approx(
            -np.expm1(-failing * 0.1), rel=1e-6
        )


@pytest.mark.parametrize(
    "kind, start",
    [
        *itertools.product(
            ["exponential", "wears", "timed"], ["new", "aged", "stationary"]
        ),
        ("misses", "new"),
    ],
)
def test_a_tested_unit_is_up_at_its_tests_from_any_start(kind, start):
    # A test k intervals after the last one, before 0, falls at that many
    # less what has gone by; or at the first and as many intervals after it.
    # In floats these are two times, a rounding apart: at either, the unit
    # has been tested.
    life = surv.Exponential.from_params([1.0 / 790.0])
    if kind == "wears":
        life = surv.Weibull.from_params([790.0, 1.8])
    rng = np.random.default_rng(8)
    k = np.arange(1, 13)
    for _ in range(12):
        every = float(rng.uniform(100.0, 900.0))
        gone = every * float(rng.uniform(0.05, 0.95))
        tested = {"interval": every, "duration": "instant"}
        if kind == "misses":
            tested.update(coverage=0.7, full_test=3 * every)
        if kind == "timed":
            tested["duration"] = FIXED([2.0**-9])
        state = None
        if start == "new":
            tested["offset"] = every - gone
        elif start == "aged":
            state = NodeState(age=gone, alive=True, since_scheduled=gone)
        else:
            state = NodeState(stationary=True, since_scheduled=gone)
        rbd = RepairableRBD(
            [("s", "a"), ("a", "t")],
            {
                "a": {
                    "reliability": life,
                    "repairability": "instant",
                    "inspection": tested,
                }
            },
        )
        given = {} if state is None else {"state": {"a": state}}
        ways = np.array([k * every - gone, (every - gone) + (k - 1) * every])
        at = rbd.point_unavailability(ways, **given)
        after = rbd.point_unavailability(ways * (1 + 1e-12), **given)
        np.testing.assert_allclose(at, after, rtol=0, atol=1e-9)


def voted(k, lives):
    """A vote of ``k`` of units of the ``lives``, each repaired in 50 h."""
    return RepairableRBD(
        [("s", n) for n in lives] + [(n, "v") for n in lives] + [("v", "t")],
        {
            **{
                n: {"reliability": life, "repairability": FIXED([50.0])}
                for n, life in lives.items()
            },
            "v": PerfectReliability,
        },
        k={"v": k},
    )


@pytest.mark.parametrize("k", [1, 2, 3])
def test_whose_failure_it_is_when_units_are_dead_on_arrival(k):
    # They fail at 0 one at a time in the diagram's order, so the one that
    # leaves too few is known in each of the eight cases. (Its order is not
    # the alphabet's; and none fails later, to speak of.)
    dead = {"c": 0.4, "a": 0.35, "b": 0.2}
    never = surv.Exponential.from_params
    rbd = voted(k, {n: never([1e-15], f0=q) for n, q in dead.items()})
    right = dict.fromkeys(dead, 0.0)
    for states in itertools.product((True, False), repeat=3):
        failed = [n for n, at_once in zip(dead, states) if at_once]
        if len(failed) > 3 - k:
            right[failed[3 - k]] += np.prod(
                [q if on else 1 - q for q, on in zip(dead.values(), states)]
            )
    total = sum(right.values())
    assert rbd.expected_failures(4.0) == pytest.approx(total)
    found = rbd.barlow_proschan_importance(window=4.0)
    assert found == pytest.approx({n: x / total for n, x in right.items()})
    run = rbd.availability(4.0, mc_samples=4000, seed=1, control_variate=False)
    index = run.criticalities.failure_criticality_index.per_system_failure
    for node, share in found.items():
        assert abs(index[node] - share) < 4 * (0.25 / (4000 * total)) ** 0.5


@pytest.mark.parametrize("k", [1, 2, 3])
def test_whose_failure_it_is_when_units_last_as_long(k):
    rbd = voted(k, {n: FIXED([30.0]) for n in "cab"})
    found = rbd.barlow_proschan_importance(window=[31.0, 60.0])
    for node in "cab":
        assert found[node] == pytest.approx([float(node == "cab"[3 - k])] * 2)
