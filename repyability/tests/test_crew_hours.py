"""Repair crews with working hours (``crew_hours``): UC-171.

A crew takes a job, and works on it, on shift only; the work under way at a
shift's end stops and goes on in the next, or runs over
(``_events._Hours``, in the simulation's queue). Here: the hours against a
clock walked an hour at a time; the rule by hand on units of fixed lives;
the simulation against a chain whose shifts start and end at set times;
and what is refused. More shifts, crews and delays are drawn in the
accuracy check (``accuracy/crews_buffers.py``)."""

import json
from fractions import Fraction

import numpy as np
import pytest
import surpyval as surv
from scipy.linalg import expm

from repyability import RepairableRBD
from repyability.rbd import _compiled, _event_loop
from repyability.rbd import routes as r
from repyability.rbd._events import _Hours
from repyability.tests.test_crew_delay import (
    fixed,
    on_a_clock,
    outages,
    series,
)

E = surv.Exponential.from_params
DAYS = {"period": 24.0, "on": [(8.0, 16.0)]}
OVER = {**DAYS, "run_over": True}


# -- the hours themselves -----------------------------------------------------


def walked(period, on, t, work, run_over):
    """When ``work`` ready at ``t`` is done, a step of a quarter at a time
    from the words of the guide."""
    step = Fraction(1, 4)

    def on_shift(at):
        return any(a <= at % period < b for a, b in on)

    while not on_shift(t):
        t += step
    if run_over:
        return t + work
    while work > 0:
        work -= step if on_shift(t) else 0
        t += step
    return t


def test_work_is_done_in_the_shifts_a_clock_gives():
    rng = np.random.default_rng(20261223)
    for _ in range(300):
        period = int(rng.integers(2, 13))
        shifts = int(rng.integers(1, min(period, 3) + 1))
        edges = np.sort(rng.choice(4 * period + 1, 2 * shifts, replace=False))
        on = [
            (Fraction(int(a), 4), Fraction(int(b), 4))
            for a, b in edges.reshape(-1, 2)
        ]
        t = Fraction(int(rng.integers(0, 40 * period)), 4)
        work = Fraction(int(rng.integers(0, 30 * period)), 4)
        for run_over in (False, True):
            hours = _Hours(
                float(period), [(float(a), float(b)) for a, b in on], run_over
            )
            right = walked(period, on, t, work, run_over)
            # (Quarters are exact in floating point.)
            assert hours.ends(float(t), float(work)) == float(right)
        starts = walked(period, on, t, Fraction(0), True)
        assert hours.on_from(float(t)) == float(starts)


def test_a_job_in_no_time_or_for_ever():
    hours = _Hours(24.0, [(8.0, 16.0)], False)
    assert hours.ends(3.0, 0.0) == 8.0 and hours.ends(9.0, 0.0) == 9.0
    assert hours.ends(16.0, 0.0) == 32.0  # the shift is over at 16
    assert hours.ends(8.0, 8.0) == 16.0  # and what ends then is done
    assert hours.ends(3.0, np.inf) == np.inf
    assert hours.on_from(np.inf) == np.inf
    # A hundred years of work, without walking through each day.
    assert hours.ends(8.0, 8.0 * 36500) == 24.0 * 36499 + 16.0


# -- the rule, on a clock ---------------------------------------------------


@pytest.mark.parametrize(
    "hours, down",
    [
        # Failed at 14, worked on to 16 and from 32: back at 34. Then at 48,
        # worked on from 56; and from there on it fails at 2 every night.
        (DAYS, [(14, 34), (48, 60), (74, 84), (98, 108)]),
        (OVER, [(14, 18), (32, 36), (50, 60), (74, 84), (98, 108)]),
        ({"period": 24.0, "on": [(0.0, 24.0)]}, [(14, 18), (32, 36)]),
    ],
)
def test_a_machine_and_a_day_shift(hours, down):
    rbd = on_a_clock({"m": 14.0}, {"m": 4.0}, repair_crews=1, crew_hours=hours)
    found = outages(rbd, 108.0)["m"]
    assert found[: len(down)] == [(float(a), float(b)) for a, b in down]


def test_what_waits_for_the_shift_is_taken_in_turn():
    # Three fail in the night, at 1, 2 and 3; two crews, from 8. The one of
    # the highest priority first, then the first to fail.
    rbd = on_a_clock(
        {"a": 1.0, "b": 2.0, "c": 3.0},
        {"a": 5.0, "b": 2.0, "c": 4.0},
        more={"c": {"priority": 1}},
        repair_crews=2,
        crew_hours=DAYS,
    )
    down = outages(rbd, 32.0)
    assert down["c"][0] == (3.0, 12.0)
    assert down["a"][0] == (1.0, 13.0)
    # Taken at 12, by the crew that comes free first; c fails again at 15.
    assert down["b"][0] == (2.0, 14.0)
    # A crew that ends its work as the shift does takes nothing more.
    rbd = on_a_clock(
        {"a": 8.0, "b": 9.0},
        {"a": 8.0, "b": 1.0},
        repair_crews=1,
        crew_hours=DAYS,
    )
    down = outages(rbd, 40.0)
    assert down["a"][0] == (8.0, 16.0)
    # a, back at 16, fails at 24: b waited first.
    assert down["b"][0] == (9.0, 33.0) and down["a"][1] == (24.0, 40.0)
    # Nor does one that ran over it, at 18: c fails in the night, and goes
    # before b in the morning.
    rbd = on_a_clock(
        {"a": 14.0, "b": 15.0, "c": 20.0},
        {"a": 4.0, "b": 2.0, "c": 3.0},
        more={"c": {"priority": 1}},
        repair_crews=1,
        crew_hours=OVER,
    )
    down = outages(rbd, 40.0)
    assert down["a"][0] == (14.0, 18.0)
    assert down["c"][0] == (20.0, 35.0) and down["b"][0] == (15.0, 37.0)


def test_a_delay_runs_day_and_night():
    # Called at 14, there at 20, at work from 32; called at 46 + ... and so
    # on. The delay that ends on shift is worked on at once.
    def back(delay, fails=14.0, hours=DAYS):
        rbd = on_a_clock(
            {"m": fails},
            {"m": 4.0},
            repair_crews=1,
            crew_delay=delay,
            crew_hours=hours,
        )
        return outages(rbd, 90.0)["m"][0][1]

    assert back(6.0) == 36.0
    assert back(19.0) == 37.0
    assert back(1.0) == 35.0 and back(1.0, hours=OVER) == 19.0
    # Called only once on shift: failed at 1, called at 8.
    assert back(2.0, fails=1.0) == 14.0


def test_planned_work_is_put_off_to_the_shift():
    def replaced(policy, interval, hours=DAYS, fails=1e6, **more):
        plan = {
            "policy": policy,
            "interval": interval,
            "duration": fixed(3.0),
        }
        rbd = on_a_clock(
            {"m": fails},
            {"m": 4.0},
            more={"m": {"preventive": plan, **more}},
            repair_crews=1,
            crew_hours=hours,
        )
        return outages(rbd, 80.0)["m"]

    # Every 20 h by the clock: 20 and 40 are off shift, 60 is on it.
    assert replaced("block", 20.0) == [(32, 35), (56, 59), (60, 63)]
    # By age, from when it was put in: 32 + 3 + 20 is 55, off shift.
    assert replaced("age", 20.0) == [(32, 35), (56, 59), (80, 80)][:2]
    # It works on until then, and may fail first: at 25, replaced from 32.
    assert replaced("block", 20.0, fails=25.0)[0] == (25.0, 36.0)
    # Done in the shift it is due in; past its end, on the next.
    assert replaced("block", 14.0)[:2] == [(14.0, 33.0), (56.0, 59.0)]
    assert replaced("block", 14.0, OVER)[:2] == [(14.0, 17.0), (32.0, 35.0)]


def test_a_test_in_no_time_needs_no_shift_and_its_repair_does():
    rbd = on_a_clock(
        {"m": 14.0},
        {"m": 4.0},
        more={"m": {"inspection": {"interval": 20.0}}},
        repair_crews=1,
        crew_hours=DAYS,
    )
    # Failed unseen at 14, found at 20, repaired from 32.
    assert outages(rbd, 48.0)["m"][0] == (14.0, 36.0)


def test_a_task_that_waits_for_its_spare_is_done_on_shift():
    plan = {"policy": "block", "interval": 12.0, "duration": fixed(1.0)}
    rbd = on_a_clock(
        {"m": 1e6},
        {"m": 4.0},
        more={
            "m": {
                "preventive": plan,
                "spares": {"stock": 1, "lead_time": 11.0},
            }
        },
        repair_crews=1,
        crew_hours=DAYS,
    )
    # Replaced at 12 with the one spare; the next, due at 24 and put off
    # to 32, has its spare by 23. The one due at 36, on shift, finds none:
    # it comes at 32 + 11 = 43, in the night, and is fitted at 56, the
    # unit working on until then.
    found = outages(rbd, 58.0)["m"]
    assert found[:3] == [(12.0, 13.0), (32.0, 33.0), (56.0, 57.0)]


def test_a_standby_group_and_a_system_inside_have_their_shifts():
    group = {
        "reliability": fixed(10.0),
        "repairability": fixed(3.0),
        "standby": {"units": 2, "k": 1},
    }
    rbd = RepairableRBD(
        series(["g"]), {"g": group}, repair_crews=1, crew_hours=DAYS
    )
    # The first fails at 10 and is back at 13; the spare at 20, back at 35;
    # the first again at 30, and only then is none left: until 35.
    assert outages(rbd, 40.0)["g"] == [(30.0, 35.0)]
    inner = on_a_clock(
        {"m": 14.0}, {"m": 4.0}, repair_crews=1, crew_hours=DAYS
    )
    outer = RepairableRBD([("s", "x"), ("x", "t")], {"x": inner})
    assert outages(outer, 90.0)["x"] == outages(inner, 90.0)["m"]


# -- against a chain ----------------------------------------------------------


@pytest.mark.parametrize("run_over", [False, True])
def test_the_simulation_agrees_with_a_chain_that_switches(run_over):
    # Two alike machines and one crew, all times exponential. On shift the
    # crew mends one after the other; off shift it takes none, and the one
    # in hand stops, or goes on. States: both up; one down, waiting (w) or
    # in hand (h); both down, likewise.
    fails, mends = 1 / 40, 1 / 6
    up, w, h, ww, wh = range(5)

    def rates(on):
        q = np.zeros((5, 5))
        q[up, h if on else w] = 2 * fails
        q[w, ww] = q[h, wh] = fails
        if on or run_over:
            q[h, up] = mends
            q[wh, h if on else w] = mends
        return q - np.diag(q.sum(axis=1))

    # The time both are down, over 20 days from new: by the chain's own
    # integral, [[Q, down], [0, 0]].
    def step(on, length):
        block = np.zeros((6, 6))
        block[:5, :5] = rates(on)
        block[[ww, wh], 5] = 1.0
        return expm(block * length)

    opens = np.eye(6)[[up, h, h, wh, wh, 5]]
    day = step(False, 8.0) @ opens @ step(True, 8.0) @ step(False, 8.0)
    down = (np.eye(6)[up] @ np.linalg.matrix_power(day, 20))[5]
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {
            node: {"reliability": E([fails]), "repairability": E([mends])}
            for node in "ab"
        },
        repair_crews=1,
        crew_hours={**DAYS, "run_over": run_over},
    )
    run = rbd.availability(480.0, mc_samples=3000, seed=20261223)
    band = run.mean_availability_interval()
    assert band.method == "simulated"
    assert abs((1 - band.estimate) * 480.0 - down) < (
        3.5 * 480.0 * band.standard_error
    )


def test_any_hour_is_no_hours():
    def rbd(hours):
        return RepairableRBD(
            [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
            {
                node: {"reliability": E([0.05]), "repairability": E([0.1])}
                for node in "ab"
            },
            repair_crews=1,
            crew_hours=hours,
        )

    runs = [
        rbd(hours).availability(
            300.0, mc_samples=50, seed=4, control_variate=False
        )
        for hours in (None, {"period": 24.0, "on": [(0.0, 24.0)]})
    ]
    assert runs[0].system_failures == runs[1].system_failures
    assert runs[0].system_uptime == pytest.approx(
        runs[1].system_uptime, rel=1e-12
    )


def test_in_minutes_or_in_years_it_is_the_same():
    def down(unit):
        rbd = on_a_clock(
            {"m": 14.0 * unit},
            {"m": 4.0 * unit},
            repair_crews=1,
            crew_delay=2.0 * unit,
            crew_hours={
                "period": 24.0 * unit,
                "on": [(8.0 * unit, 16.0 * unit)],
            },
        )
        run = rbd.availability(500.0 * unit, mc_samples=2, seed=1)
        return run.mean_availability

    assert down(60.0) == pytest.approx(down(1.0), rel=1e-12)
    assert down(1 / 8760) == pytest.approx(down(1.0), rel=1e-12)


# -- what it is given, saved and refused --------------------------------------


def machine(hours, more={}, **options):
    return on_a_clock(
        {"m": 14.0},
        {"m": 4.0},
        more={"m": more},
        **{"repair_crews": 1, "crew_hours": hours, **options},
    )


@pytest.mark.parametrize(
    "hours, match",
    [
        ([(8, 16)], "must be a dict"),
        ({"on": [(8, 16)]}, "takes 'period'"),
        ({**DAYS, "from": 0}, "takes 'period'"),
        ({"period": 0.0, "on": [(8, 16)]}, "'period'"),
        ({"period": 24, "on": []}, "list the shifts in order"),
        ({"period": 24, "on": [(16, 8)]}, "list the shifts in order"),
        ({"period": 24, "on": [(8, 30)]}, "list the shifts in order"),
        ({"period": 24, "on": [(8, 16), (12, 20)]}, "none starting before"),
        ({"period": 24, "on": (8, 16)}, "list the shifts in order"),
        ({"period": 24, "on": [("8", "16")]}, "list the shifts in order"),
        ({**DAYS, "run_over": 1}, "'run_over' must be True"),
    ],
)
def test_hours_that_are_not_ones_are_refused(hours, match):
    with pytest.raises(ValueError, match=match):
        machine(hours)


def test_they_need_crews():
    with pytest.raises(ValueError, match="repair_crews is None"):
        machine(DAYS, repair_crews=None)


@pytest.mark.parametrize(
    "more, options, match",
    [
        ({}, {"call_out": {"when_waiting": 1}}, "leave call_out out"),
        (
            {},
            {"shutdowns": {"yearly": {"period": 100.0, "duration": 5.0}}},
            "leave shutdowns out",
        ),
        (
            {"inspection": {"interval": 10.0, "duration": fixed(1.0)}},
            {},
            "make them 'instant'",
        ),
    ],
)
def test_what_they_are_not_followed_with(more, options, match):
    with pytest.raises(NotImplementedError, match=match) as said:
        machine(DAYS, more, **options)
    assert "crew_hours" in str(said.value)


def test_the_exact_methods_refuse_and_say_what_to_do():
    rbd = RepairableRBD(
        series("a"),
        {"a": {"reliability": E([0.01]), "repairability": E([0.1])}},
        repair_crews=1,
        crew_hours=DAYS,
    )
    with pytest.raises(NotImplementedError, match="working hours") as said:
        rbd.mean_availability()
    assert "availability()" in str(said.value)
    routes = rbd.analysis_routes()
    assert routes["mean_availability"].route == r.REFUSED
    assert routes["availability"].route == r.SIMULATED
    # One unit in series fails before any repair: its first failure is
    # still exact.
    assert rbd.mean_time_to_first_failure() == pytest.approx(100.0)
    plan = _event_loop._stream_plan(rbd, 1.0, 0, False)[0]
    assert _compiled.unsupported(rbd, plan, None, numba=True) == (
        "repair crews with working hours"
    )


def test_they_are_saved_and_loaded():
    rbd = machine(OVER, crew_delay=2.0)
    saved = json.loads(json.dumps(rbd.to_dict()))
    loaded = RepairableRBD.from_dict(saved)
    assert loaded.crew_hours == rbd.crew_hours
    assert loaded.to_dict() == rbd.to_dict()
    assert outages(loaded, 200.0) == outages(rbd, 200.0)
    assert "on shifts" in repr(rbd)
