"""Components whose cycles are made of fixed times alone never lose step
with each other (``_in_step``): what the long-run values give is then the
average over every way they could be in step, and each analysis says so,
once a call. Over a window they are followed as they are, each failure at its
exact time."""

import warnings
from fractions import Fraction

import numpy as np
import pytest
import surpyval as surv

from repyability import NodeState, RepairableRBD

E = surv.Exponential.from_params
W = surv.Weibull.from_params
PAIR = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]


def fixed(time):
    return surv.ExactEventTime.from_params([time])


def unit(life=fixed(10.0), repair=fixed(2.0), **more):
    return {"reliability": life, "repairability": repair, **more}


#: One whose lives vary.
VARIES = unit(W([50.0, 2.0]), E([0.5]))
#: Replaced at 10 hours, before which none fails.
TO_PLAN = {"policy": "age", "interval": 10.0, "duration": fixed(2.0)}


def pair(a, b, **more):
    return RepairableRBD(PAIR, {"a": a, "b": b}, **more)


def said(ask):
    """What ``ask()`` is warned of that is about keeping step."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ask()
    return [
        (str(w.message), w.filename)
        for w in caught
        if "never lose step" in str(w.message)
    ]


@pytest.mark.parametrize(
    "life, repair, up",
    [
        # Down together for ever.
        (10.0, 2.0, 10 / 12),
        # Up for 7 and down for 1: together for the last hour of 24.
        (7.0, 1.0, 23 / 24),
    ],
)
def test_the_long_run_is_the_average_and_a_window_the_way_they_start(
    life, repair, up
):
    rbd = pair(unit(), unit(fixed(life), fixed(repair)))
    assert rbd.mission_availability(2400.0) == pytest.approx(up, abs=1e-3)
    # Over every way: b's cycle begun at each time of its own, evenly.
    begun = (np.arange(4000) + 0.5) / 4000 * (life + repair)
    t = (np.arange(4800) + 0.5) / 200
    a_down = t % 12 > 10
    down = [
        np.mean(a_down & ((t + x) % (life + repair) > life)) for x in begun
    ]
    with pytest.warns(UserWarning, match="average over every way"):
        average = rbd.mean_availability()
    assert average == pytest.approx(1 - np.mean(down), abs=1e-4)


LONG_RUN = {
    "availability": lambda r: r.mean_availability(),
    "unavailability": lambda r: r.mean_unavailability(),
    "frequency": lambda r: r.system_failure_frequency(),
    "time between failures": lambda r: r.mean_time_between_failures(),
    "up time": lambda r: r.mean_up_time(),
    "down time": lambda r: r.mean_down_time(),
    "rate while up": lambda r: r.vesely_rate(),
    "cost": lambda r: r.expected_cost_rate(),
    "capacity": lambda r: r.capacity_distribution(),
    "importance": lambda r: r.birnbaum_importance(),
    "importances": lambda r: r.importances(),
    "slopes": lambda r: r.parameter_sensitivity(),
    "tornado": lambda r: r.tornado(),
    "kinds": lambda r: r.availability_kinds(),
    "shares": lambda r: r.pfd_breakdown(),
    "copies": lambda r: r.allocate_redundancy(1000.0, max_units=2),
}


@pytest.mark.parametrize("name", sorted(LONG_RUN))
def test_every_long_run_value_says_so_once_a_call(name):
    each = unit(repair_cost=3.0, acquisition_cost=5.0)
    rbd = pair(
        each,
        dict(each),
        downtime_cost_rate=5.0,
        capacity={"a": 50.0, "b": 50.0},
    )
    for _ in range(2):  # each call, on what the diagram has kept too
        ((message, where),) = said(lambda: LONG_RUN[name](rbd))
        assert where == __file__
        assert "component(s) 'a', 'b'" in message
        assert "with each other." in message
        assert "mission_availability()" in message


@pytest.mark.parametrize(
    "a, b",
    [
        (unit(), unit(repair="instant")),
        (unit(repair_delay=fixed(3.0)), unit()),
        # Dead on arrival, or 10 hours.
        (
            unit(
                surv.MixtureModel.from_params(
                    surv.ExactEventTime, [[0.0], [10.0]], [0.3, 0.7]
                )
            ),
            unit(),
        ),
        # Replaced before any can fail, whatever a repair would take.
        (
            unit(W([50.0, 3.0], gamma=20.0), E([0.5]), preventive=TO_PLAN),
            unit(),
        ),
        # Inside a node.
        (pair(unit(), VARIES), unit()),
    ],
    ids=["instant", "delay", "dead on arrival", "to plan", "nested"],
)
def test_what_keeps_step(a, b):
    assert len(said(pair(a, b).mean_availability)) == 1


@pytest.mark.parametrize(
    "a, b",
    [
        (unit(), VARIES),
        (unit(repair=E([0.5])), unit(repair=E([0.5]))),
        (unit(E([0.1])), unit(E([0.1]))),
        # Some fail before the replacement, and their repairs vary.
        (unit(W([50.0, 3.0]), E([0.5]), preventive=TO_PLAN), unit()),
        (pair(VARIES, dict(VARIES)), unit()),
    ],
    ids=["one", "repairs", "lives", "fail first", "nested"],
)
def test_one_at_most_beside_those_that_vary_says_nothing(a, b):
    assert said(pair(a, b).mean_availability) == []


def test_one_beside_work_on_a_calendar_keeps_step_with_that():
    # Tested every 12 hours, just as the other comes back from its repair.
    tested = unit(E([0.05]), "instant", inspection={"interval": 12.0})
    rbd = pair(unit(), tested)
    ((message, _),) = said(rbd.mean_availability)
    assert "with the work done on a calendar." in message
    # a is down in the last 2 hours before each test, when b is likeliest to
    # have failed.
    failed = 2 - (np.exp(-0.5) - np.exp(-0.6)) / 0.05
    window = rbd.mission_availability(1200.0)
    assert window == pytest.approx(1 - failed / 12, abs=1e-3)
    with pytest.warns(UserWarning):
        assert rbd.mean_availability() - window > 0.02


def test_a_component_keeps_step_with_its_copies():
    one = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {"a": unit(acquisition_cost=10.0)},
        downtime_cost_rate=50.0,
    )
    assert said(one.mean_availability) == []
    assert said(lambda: one.allocate_redundancy(1000.0, max_units=1)) == []
    ((message, _),) = said(
        lambda: one.allocate_redundancy(1000.0, max_units=3)
    )
    assert "with its copies." in message


def test_what_is_right_as_it_is_says_nothing():
    rbd = pair(unit(repair_cost=3.0), unit(repair_cost=3.0))
    for ask in (
        rbd.analysis_routes,
        rbd.node_availability,
        rbd.node_action_rates,
        rbd.expected_cost_rate,  # its repairs alone, however they fall
        lambda: rbd.mission_availability(100.0),
        lambda: rbd.availability(100.0, mc_samples=5, seed=1),
    ):
        assert said(ask) == []


# Over a window.

SERIES = [("s", "a"), ("a", "b"), ("b", "t")]


def walked(units, works, until):
    """The system's failures and time down before ``until``, one event at a
    time in fractions: at one instant the failures come first, and then
    those that are back. A unit is ``(its first failure, its life, its
    repair)``, and is up until the first."""
    due = [(Fraction(first), 0, k) for k, (first, *_) in enumerate(units)]
    up, now = [True] * len(units), Fraction(0)
    failures, down = 0, Fraction(0)
    while True:
        due.sort()
        t, back, k = due.pop(0)
        if t >= until:
            t = Fraction(until)
        down += 0 if works(up) else t - now
        if t == until:
            return failures, float(down)
        now, worked = t, works(up)
        up[k] = bool(back)
        failures += worked and not works(up)
        due.append((t + Fraction(units[k][1 if back else 2]), 1 - back, k))


@pytest.mark.parametrize("edges, works", [(PAIR, any), (SERIES, all)])
@pytest.mark.parametrize(
    "a, b",
    [
        (("10", "2"), ("10", "2")),
        (("10", "2"), ("7", "1")),
        # One is back just as the other fails.
        (("3", "3"), ("6", "3")),
        (("10", "0"), ("10", "0")),
        (("10", "0"), ("4", "1")),
        # Times that are no whole number of any power of a half.
        (("0.7", "0.1"), ("0.3", "0.1")),
    ],
)
def test_the_failures_of_units_in_step_are_taken_together(edges, works, a, b):
    each = {}
    for name, (life, repair) in zip("ab", (a, b)):
        takes = fixed(float(repair)) if repair != "0" else "instant"
        each[name] = unit(fixed(float(life)), takes)
    rbd = RepairableRBD(edges, each)
    lives = [(life, life, repair) for life, repair in (a, b)]
    ends = np.array([9.5, 23.0, 100.25, 1000.5]) * float(a[0]) / 10
    counts = [walked(lives, works, Fraction(end)) for end in ends]
    for end, (failures, down) in zip(ends, counts):
        events = rbd.expected_events(end)
        assert events.system_failures == pytest.approx(failures, abs=1e-9)
        assert events.system_downtime == pytest.approx(down, abs=1e-6 * end)
    assert rbd.expected_failures(ends) == pytest.approx(
        [failures for failures, _ in counts], abs=1e-9
    )


def test_units_in_step_from_what_they_are_in_now():
    # a, 4 hours old, fails at 6; b is back in 1.5 hours and fails at 11.5.
    state = {
        "a": NodeState(age=4.0),
        "b": NodeState(alive=False, down_for=0.5),
    }
    rbd = pair(unit(), unit())
    series = RepairableRBD(SERIES, {"a": unit(), "b": unit()})
    # In series: down at first, and then for 2 hours at 6, 11.5, 18, 23.5.
    events = series.expected_events(24.0, state=state)
    assert events.system_failures == pytest.approx(4.0, abs=1e-9)
    assert events.system_downtime == pytest.approx(1.5 + 6 + 0.5, abs=1e-9)
    assert rbd.expected_events(500.0, state=state).system_failures == 0.0


def test_a_unit_in_step_with_replacements_on_a_calendar():
    # b is taken off line for 2 hours every 12, just as a is back: the stop
    # comes first, so both are down for an instant, at 12, 24, ..., 108.
    block = {"policy": "block", "interval": 12.0, "duration": fixed(2.0)}
    b = unit(W([1e6, 3.0]), E([0.5]), preventive=block)
    events = pair(unit(), b).expected_events(120.0)
    assert events.system_planned_outages == pytest.approx(9.0, abs=1e-6)
    assert events.system_failures == pytest.approx(0.0, abs=1e-6)
    assert events.system_downtime == pytest.approx(0.0, abs=1e-6)


def test_units_in_step_inside_a_node():
    inner = pair(unit(), unit(fixed(7.0), fixed(1.0)))
    # Down for the last hour of every 24, as c is too.
    outer = pair(inner, unit(fixed(23.0), fixed(1.0)))
    events = outer.expected_events(240.0)
    assert events.system_failures == pytest.approx(10.0, abs=1e-9)
    assert events.system_downtime == pytest.approx(10.0, abs=1e-6)


def test_cycles_of_one_of_several_lengths_say_what_is_not_counted():
    some = surv.MixtureModel.from_params(
        surv.ExactEventTime, [[0.0], [10.0]], [0.3, 0.7]
    )
    ((message, _),) = said(
        lambda: pair(unit(some), unit(some)).expected_events(50.0)
    )
    assert "only a first failure is counted as at an exact time" in message
    both = pair(unit(some), unit(some))
    assert said(lambda: both.availability(50.0, mc_samples=5, seed=1)) == []
    assert said(lambda: pair(unit(some), VARIES).expected_events(50.0)) == []
    assert said(lambda: pair(unit(), unit()).expected_events(50.0)) == []
