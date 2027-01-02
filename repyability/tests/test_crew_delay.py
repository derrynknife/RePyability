"""Repair crews with a delay before they start on a repair (``crew_delay``,
and a call-out crew's own ``"delay"``): UC-170.

The queue has it (``_events._Crews``) in the simulation, and the crews'
Markov chain follows it in stages (``_crew_chain.Job``). Here: the rules on
a clock, by hand; the chain against its states solved by hand; the
simulation against the chain; how it is given, saved and moved; and what
refuses it. The chain against one written out apart, with priorities,
several crews, call-out crews and delays of several stages, over time and
until the first failure, is the accuracy check's
(``accuracy/crews_buffers.py``)."""

import json
import warnings
from fractions import Fraction

import numpy as np
import pytest
import surpyval as surv

from repyability import NodeState, RepairableRBD
from repyability.rbd import _compiled, _event_loop
from repyability.rbd import routes as r
from repyability.rbd._events import Event, _CrewDelays, _Crews

E = surv.Exponential.from_params
G = surv.Gamma.from_params


def fixed(time):
    return surv.ExactEventTime.from_params([time])


def parallel(nodes):
    return [("s", x) for x in nodes] + [(x, "t") for x in nodes]


def series(nodes):
    path = ["s", *nodes, "t"]
    return list(zip(path, path[1:]))


def on_a_clock(fails, lasts, structure=series, more={}, **options):
    """Units that fail after fixed times in service, repaired in fixed
    times."""
    return RepairableRBD(
        structure(list(fails)),
        {
            node: {
                "reliability": fixed(life),
                "repairability": fixed(lasts[node]),
                **more.get(node, {}),
            }
            for node, life in fails.items()
        },
        **options,
    )


def outages(rbd, until, **more):
    """When each node goes down and comes back, in one simulation."""
    run = rbd.simulate_timelines(until, mc_samples=1, seed=1, **more)
    return {
        node: [tuple(down) for down in history[0].down_intervals.tolist()]
        for node, history in run.components.items()
    }


# -- the rule, on a clock ---------------------------------------------------


def test_every_repair_waits_for_the_crew_s_delay():
    # ReliaSoft's example (System Analysis Reference, "Illustrating Crew
    # Use"): one crew, 20 hours away from every repair. C and D wait for it
    # as well.
    rbd = on_a_clock(
        {"A": 100.0, "B": 150.0, "C": 170.0, "D": 210.0},
        {"A": 10.0, "B": 20.0, "C": 20.0, "D": 10.0},
        repair_crews=1,
        crew_delay=20.0,
    )
    down = outages(rbd, 230.0)
    assert down["A"] == [(100.0, 130.0)]
    assert down["B"] == [(150.0, 190.0)]
    # Down at 170, taken at 190, worked on from 210.
    assert down["C"] == [(170.0, 230.0)]
    assert down["D"] == [(210.0, 230.0)]  # until 260, past the end


def test_per_call_a_crew_that_goes_on_to_the_next_has_no_delay():
    fails, lasts = {"a": 10.0, "b": 12.0, "c": 50.0}, dict.fromkeys("abc", 5.0)
    each = on_a_clock(fails, lasts, repair_crews=1, crew_delay=4.0)
    call = on_a_clock(
        fails,
        lasts,
        repair_crews=1,
        crew_delay={"time": 4.0, "per": "call"},
    )
    # a: called at 10, there at 14, done at 19. Then b: 4 hours more to
    # come to it, or at work at once.
    assert outages(each, 20.0)["a"] == outages(call, 20.0)["a"] == [(10, 19)]
    assert outages(each, 40.0)["b"][0] == (12.0, 28.0)
    assert outages(call, 40.0)["b"][0] == (12.0, 24.0)


def test_the_call_out_crew_has_its_own_delay():
    fails, lasts = {"a": 10.0, "b": 12.0}, {"a": 30.0, "b": 5.0}
    comes = {"when_waiting": 1}

    def b(call_out, **more):
        rbd = on_a_clock(
            fails, lasts, repair_crews=1, call_out=call_out, **more
        )
        return outages(rbd, 100.0)["b"][0][1]

    assert b(None) == 45.0  # it waits for the crew, busy with a until 40
    assert b(comes) == 17.0
    assert b({**comes, "delay": 8.0}) == 25.0
    # Left out, it comes as the crews do; at 0 it comes at once.
    assert b(comes, crew_delay=3.0) == 20.0
    assert b({**comes, "delay": 0.0}, crew_delay=3.0) == 17.0
    assert b({**comes, "delay": 8.0}, crew_delay=3.0) == 25.0


def test_planned_work_has_its_crew_booked():
    # Replaced at every 10 h, in 2 h; b fails at 24, under repair by 27.
    block = {"policy": "block", "interval": 10.0, "duration": fixed(2.0)}
    rbd = on_a_clock(
        {"a": 1e6, "b": 24.0},
        {"a": 1.0, "b": 1.0},
        more={"a": {"preventive": block}},
        repair_crews=2,
        crew_delay=3.0,
    )
    down = outages(rbd, 40.0)
    assert down["a"] == [(10.0, 12.0), (20.0, 22.0), (30.0, 32.0)]
    assert down["b"] == [(24.0, 28.0)]
    # Nor a test that takes time; the repair it finds has one.
    test = {"interval": 10.0, "duration": fixed(1.0)}
    rbd = on_a_clock(
        {"a": 14.0, "b": 1e6},
        {"a": 2.0, "b": 1.0},
        more={"a": {"inspection": test}},
        repair_crews=1,
        crew_delay=3.0,
    )
    # Off line at 10 for its test; failed unseen at 15, tested from 20 and
    # then repaired from 24.
    assert outages(rbd, 30.0)["a"] == [(10.0, 11.0), (15.0, 26.0)]


def test_a_standby_group_s_units_and_a_system_inside_have_their_crews():
    group = {
        "reliability": fixed(10.0),
        "repairability": fixed(2.0),
        "standby": {"units": 2, "k": 1},
    }
    rbd = RepairableRBD(
        series(["g"]), {"g": group}, repair_crews=1, crew_delay=5.0
    )
    # The spare takes over at 10, and has the first back at 17; at 20 the
    # other fails, and so on: never down.
    assert outages(rbd, 100.0)["g"] == []
    slow = RepairableRBD(
        series(["g"]), {"g": group}, repair_crews=1, crew_delay=9.0
    )
    # Back at 21, after the spare has failed at 20.
    assert outages(slow, 30.0)["g"] == [(20.0, 21.0)]
    # The same crew inside a system: a diagram as one node.
    inner = on_a_clock(
        {"a": 10.0, "b": 12.0},
        {"a": 5.0, "b": 5.0},
        repair_crews=1,
        crew_delay=4.0,
    )
    outer = RepairableRBD(
        [("s", "x"), ("x", "t")], {"x": inner}, downtime_cost_rate=1.0
    )
    assert outages(outer, 28.0)["x"] == [(10.0, 28.0)]
    assert outages(inner, 28.0)["b"] == [(12.0, 28.0)]


def test_started_failed_the_crew_is_called_at_once():
    rbd = on_a_clock(
        {"a": 100.0, "b": 100.0},
        {"a": 5.0, "b": 5.0},
        repair_crews=1,
        crew_delay=4.0,
    )
    failed = {"a": NodeState(alive=False)}
    assert outages(rbd, 50.0, state=failed)["a"] == [(0.0, 9.0)]
    with pytest.raises(NotImplementedError, match="how much of the work"):
        rbd.availability(
            50.0,
            mc_samples=2,
            seed=1,
            state={"a": NodeState(alive=False, down_for=2.0)},
        )


def test_the_queue_draws_a_delay_for_each_kind_of_start():
    class Draws:
        def __init__(self, *times):
            self.times = list(times)

        def draw(self):
            return self.times.pop(0)

    jobs = {node: Draws(1.0) for node in "abcd"}
    delays = _CrewDelays(jobs, calls=True, call_out=Draws(7.0))
    crews = _Crews(1, "abcd", {}, call_when=2, delays=delays)

    def due(node, t, length, planned=False):
        return crews.request(node, t, Event(t + length, node, True, planned))

    assert due("a", 0.0, 10.0).time == 11.0  # called to it
    assert due("b", 1.0, 5.0) is None and crews.call(1.0) is None
    assert due("c", 2.0, 5.0) is None
    node, late, ends = crews.call(2.0)  # the call-out crew, for b
    assert (node, late, ends.time) == ("b", 8.0, 14.0)
    node, late, ends = crews.release("a", 11.0)  # going on to c, at once
    assert (node, late, ends.time) == ("c", 9.0, 16.0)
    assert crews.release("b", 14.0) is None  # the call-out crew leaves
    assert crews.release("c", 16.0) is None
    assert due("d", 20.0, 3.0, planned=True).time == 23.0
    assert jobs["d"].times == [1.0]  # planned work drew none


# -- the chain --------------------------------------------------------------


def pair(delay, fails=0.01, mends=0.1, **options):
    """Two alike units, either enough, and one crew."""
    return RepairableRBD(
        parallel("ab"),
        {
            node: {"reliability": E([fails]), "repairability": E([mends])}
            for node in "ab"
        },
        repair_crews=1,
        crew_delay=delay,
        **options,
    )


def by_hand(fails, comes, mends, per):
    """The five states of ``pair``: both up, one down with the crew coming
    (c1) or at work (w1), both down likewise (c2, w2), each found from the
    ones before with "both up" as 1."""
    lam, d, mu = (
        Fraction(x).limit_denominator() for x in (fails, comes, mends)
    )
    w1 = 2 * lam / mu
    c1 = (mu + lam) * w1 / d if per == "job" else 2 * lam / (d + lam)
    c2 = lam * c1 / d
    w2 = (lam * w1 + d * c2) / mu
    total = 1 + c1 + w1 + c2 + w2
    return {
        "both": float((c2 + w2) / total),
        "one": float((c1 + w1) / total),
        "states": sorted(float(p / total) for p in (1, c1, w1, c2, w2)),
    }


@pytest.mark.parametrize("per", ["job", "call"])
@pytest.mark.parametrize(
    "fails, comes, mends", [(1e-3, 1 / 24, 1 / 12), (0.01, 0.25, 0.1)]
)
def test_the_chain_has_the_states_solved_by_hand(per, fails, comes, mends):
    rbd = pair({"time": E([comes]), "per": per}, fails, mends)
    hand = by_hand(fails, comes, mends, per)
    close = dict(rel=1e-12)
    assert rbd.mean_unavailability() == pytest.approx(hand["both"], **close)
    assert rbd.node_availability()["a"] == pytest.approx(
        1 - hand["both"] - hand["one"] / 2, **close
    )
    assert rbd.system_failure_frequency() == pytest.approx(
        fails * hand["one"], **close
    )
    # Alike units: each state but the first is there twice, and both down
    # with the crew coming to a or to b, too.
    found = np.array(rbd.crew_states().probabilities)
    assert len(found) == 9
    halves = [hand["states"][-1]] + [
        p / 2 for p in hand["states"][:-1] for _ in "ab"
    ]
    np.testing.assert_allclose(np.sort(found), np.sort(halves), rtol=1e-12)


def test_the_first_failure_of_a_pair_by_hand():
    fails, comes, mends = map(Fraction, ("1/100", "1/4", "1/10"))
    # From one down with the crew at work, coming, and from both up:
    # m = (what it lasts on average) + (where it goes next), and both down
    # ends it. With m_w = 1 / (fails + mends) + mends / (fails + mends) m_0
    # and so on, solved for m_0.
    work, come = fails + mends, fails + comes
    share = comes / come * mends / work  # back up before the other fails
    lasts = 1 / (2 * fails) + 1 / come + comes / come / work
    rbd = pair(E([0.25]))
    assert rbd.mean_time_to_first_failure() == pytest.approx(
        float(lasts / (1 - share)), rel=1e-12
    )


def test_more_stages_come_nearer_to_a_fixed_delay():
    # One unit and its crew: up for its life out of life, delay and
    # repair, whatever the delay's shape, and its mean alone.
    for delay in (E([0.25]), G([3.0, 0.75]), G([20.0, 5.0])):
        one = RepairableRBD(
            series("a"),
            {"a": {"reliability": E([0.01]), "repairability": E([0.1])}},
            repair_crews=1,
            crew_delay=delay,
        )
        assert one.mean_availability() == pytest.approx(100 / 114, rel=1e-12)
    # Of a pair, a fixed 4 hours leaves both down a little less.
    down = [
        pair(G([float(k), k / 4.0])).mean_unavailability()
        for k in (1, 2, 8, 32)
    ]
    assert down == sorted(down, reverse=True)
    run = pair(4.0).availability(5_000.0, mc_samples=400, seed=7)
    band = run.mean_availability_interval()
    assert abs(1 - band.estimate - down[-1]) < 4 * band.standard_error


@pytest.mark.parametrize(
    "delay, call_out",
    [
        ({"time": G([2.0, 0.5]), "per": "call"}, None),
        (E([0.25]), {"when_waiting": 1, "delay": G([3.0, 1.0])}),
    ],
)
def test_the_simulation_agrees_with_the_chain(delay, call_out):
    rbd = RepairableRBD(
        parallel("abc"),
        {
            "a": {
                "reliability": E([0.05]),
                "repairability": E([0.2]),
                "priority": 1,
            },
            "b": {"reliability": E([0.04]), "repairability": E([0.1])},
            "c": {"reliability": E([0.03]), "repairability": "instant"},
        },
        k={"t": 2},
        repair_crews=1,
        crew_delay=delay,
        call_out=call_out,
    )
    window = 400.0
    exact = rbd.mission_unavailability(window)
    run = rbd.availability(
        window, mc_samples=2000, seed=20261223, control_variate=False
    )
    down = 1 - np.asarray(run.uptimes) / window
    error = down.std(ddof=1) / np.sqrt(len(down))
    assert abs(down.mean() - exact) < 3.5 * error
    # And by default the run takes the exact value.
    given = rbd.availability(window, mc_samples=20, seed=1)
    assert given.mean_availability == pytest.approx(1 - exact, rel=1e-9)


def test_no_delay_is_none():
    plain, none = pair(None), pair(0)
    assert none.crew_delay is None
    assert none.to_dict() == plain.to_dict()
    assert none.mean_unavailability() == plain.mean_unavailability()
    # Nor does a delay that is always 0 change a simulation's draws.
    a, b = (
        rbd.availability(500.0, mc_samples=20, seed=3, control_variate=False)
        for rbd in (plain, pair(fixed(0.0)))
    )
    assert a.system_uptime == b.system_uptime
    assert a.system_failures == b.system_failures


def test_a_delay_that_can_only_be_drawn():
    class Drawn:
        """A model that gives draws alone."""

        def random(self, size):
            return np.random.uniform(1.0, 7.0, size)

        def mean(self):
            return 4.0

    rbd = pair(Drawn())
    assert rbd.analysis_routes()["mean_availability"].route == r.REFUSED
    one, again = (
        rbd.availability(2_000.0, mc_samples=100, seed=5) for _ in range(2)
    )
    assert one.system_uptime == again.system_uptime
    exact = pair(surv.Uniform.from_params([1.0, 7.0])).availability(
        2_000.0, mc_samples=400, seed=6
    )
    a, b = (x.mean_availability_interval() for x in (one, exact))
    assert abs(a.estimate - b.estimate) < 4 * np.hypot(
        a.standard_error, b.standard_error
    )


def test_with_a_crew_for_every_unit_only_the_delay_waits():
    # Each unit then has a repair of its own, the delay before it.
    delayed = RepairableRBD(
        parallel("ab"),
        {
            node: {"reliability": E([0.01]), "repairability": E([0.1])}
            for node in "ab"
        },
        repair_crews=2,
        crew_delay=E([0.25]),
    )
    assert delayed.crews_couple()
    down = 14 / 114
    assert delayed.mean_unavailability() == pytest.approx(down**2, rel=1e-12)
    with pytest.raises(NotImplementedError, match="With the crews' delay"):
        delayed.spares_stock(100.0, fill_rate=0.9)


# -- what it is given, saved and moved ----------------------------------------


@pytest.mark.parametrize(
    "delay, match",
    [
        ("a day", "crew_delay must be a time 0 or more"),
        (True, "crew_delay must be a time 0 or more"),
        (-1.0, "0 or more and finite"),
        (float("nan"), "0 or more"),
        ({"per": "job"}, "takes a time, or a dict with 'time'"),
        ({"time": 1.0, "every": "job"}, "takes a time, or a dict"),
        ({"time": 1.0, "per": "crew"}, "'per'"),
        (surv.Exponential, "crew_delay"),
    ],
)
def test_a_delay_that_is_not_one_is_refused(delay, match):
    with pytest.raises((ValueError, TypeError), match=match):
        pair(delay)


def test_it_needs_crews():
    with pytest.raises(ValueError, match="repair_crews is None"):
        RepairableRBD(
            parallel("a"),
            {"a": {"reliability": E([0.01]), "repairability": E([0.1])}},
            crew_delay=4.0,
        )
    with pytest.raises(ValueError, match="call_out's 'delay'"):
        pair(None, call_out={"when_waiting": 1, "delay": -2.0})


@pytest.mark.parametrize("per", ["job", "call", "call-out"])
def test_a_delay_of_any_kind_is_followed(per):
    """Three stages, as a time that does not say so, against the chain that
    has them; and a repair that is exponential, whose crew takes a fixed time
    to come, against the cycle of a pair by hand."""
    unsaid = surv.MixtureModel.from_params(
        surv.Gamma, [[3.0, 0.5]] * 2, [0.5, 0.5]
    )

    def of(delay):
        if per == "call-out":
            return pair(None, call_out={"when_waiting": 1, "delay": delay})
        return pair({"time": delay, "per": per})

    rbd, right = of(unsaid), of(G([3.0, 0.5]))
    routes = rbd.analysis_routes()
    for method in ("mean_availability", "first_failure_sf"):
        assert routes[method].route == r.NUMERICAL
    for method, *args in (
        ("mean_unavailability",),
        ("system_failure_frequency",),
        ("mission_unavailability", 200.0),
        ("point_unavailability", [5.0, 60.0]),
    ):
        np.testing.assert_allclose(
            getattr(rbd, method)(*args),
            getattr(right, method)(*args),
            rtol=3e-4,
        )
    # From one repair's start to the next, one unit is good as new and the
    # other down for the delay ``d`` and the repair.
    d, fails, mends = 4.0, 0.01, 0.1
    lasts = np.exp(-fails * d) * mends / (mends + fails)
    down = d + 1 / mends
    assert pair(d).mean_unavailability() == pytest.approx(
        (down - (1 - lasts) / fails) / (down + lasts / (2 * fails)), rel=1e-3
    )


def test_a_crew_that_may_never_come_is_simulated():
    rbd = pair(surv.Exponential.from_params([0.25], lfp_p=0.9))
    with pytest.raises(NotImplementedError, match="may never come"):
        rbd.mean_availability()
    with pytest.raises(NotImplementedError, match="may never come"):
        rbd.first_failure_sf(100.0)
    assert rbd.analysis_routes()["availability"].route == r.SIMULATED


def test_an_allocation_takes_a_delay_it_has_stages_for():
    # A redundancy allocation's chain has no delay in it.
    priced = RepairableRBD(
        series("a"),
        {
            "a": {
                "reliability": E([0.01]),
                "repairability": E([0.1]),
                "acquisition_cost": 10.0,
            }
        },
        repair_crews=1,
        crew_delay=E([0.25]),
        downtime_cost_rate=5.0,
    )
    with pytest.raises(NotImplementedError, match="crew_delay"):
        priced.allocate_redundancy(1_000.0, max_units=2)


def test_early_renewals_have_no_crew_booked():
    def grouped(**crews):
        age = {
            "policy": "age",
            "interval": 100.0,
            "duration": fixed(1.0),
            "opportunity": 50.0,
        }
        return on_a_clock(
            {"a": 60.0, "b": 500.0},
            {"a": 1.0, "b": 1.0},
            more={n: {"preventive": age, "group": "g"} for n in "ab"},
            maintenance_groups={"g": {}},
            **crews,
        )

    grouped(repair_crews=2)
    with pytest.raises(NotImplementedError, match="'opportunity' out"):
        grouped(repair_crews=2, crew_delay=4.0)


@pytest.mark.parametrize(
    "delay",
    [6.5, E([0.25]), {"time": G([2.0, 0.5]), "per": "call"}],
)
def test_it_is_saved_and_loaded(delay):
    rbd = pair(delay, call_out={"when_waiting": 1, "delay": G([3.0, 1.0])})
    saved = json.loads(json.dumps(rbd.to_dict()))
    loaded = RepairableRBD.from_dict(saved)
    assert loaded.crew_delay["per"] == rbd.crew_delay["per"]
    assert loaded.to_dict() == rbd.to_dict()
    a, b = (
        each.availability(500.0, mc_samples=20, seed=2)
        for each in (rbd, loaded)
    )
    assert a.system_uptime == b.system_uptime
    # A release before the delay reads the crews as a number, and refuses
    # these rather than leave their delay out.
    with pytest.raises(ValueError, match="repair_crews"):
        _event_loop._validate_crews(saved["repair_crews"])
    assert pair(None).to_dict()["repair_crews"] == 1


def test_its_levers():
    rbd = pair({"time": 4.0, "per": "call"})
    levers = {lever.name: lever for lever in rbd.levers() if lever.key is None}
    assert levers["crew_delay"].value == 4.0
    quicker = rbd.with_levers({(None, "crew_delay"): 1.0})
    assert quicker.crew_delay == {"time": 1.0, "per": "call"}
    with pytest.raises(ValueError, match="crew_delay"):
        rbd.with_levers({(None, "crew_delay"): -1.0})
    # Of a model, its parameters: what a delay an hour shorter is worth.
    rbd = pair(E([0.25]), call_out={"when_waiting": 1, "delay": E([0.5])})
    moves = rbd.parameter_sensitivity()[None]
    assert set(moves) == {
        "repair_crews",
        "crew_delay.failure_rate",
        "call_out.delay.failure_rate",
    }
    step = 1e-4
    up, down = (
        pair(
            E([0.25 * (1 + s)]),
            call_out={"when_waiting": 1, "delay": E([0.5])},
        ).mean_availability()
        for s in (step, -step)
    )
    assert moves["crew_delay.failure_rate"] == pytest.approx(
        (up - down) / (0.5 * step), rel=1e-4
    )


def test_a_delay_in_another_unit_is_warned_of():
    delay = surv.Exponential.fit([1.0, 2.0, 3.0], unit="days")
    life = surv.Exponential.fit([100.0, 200.0, 300.0], unit="hours")
    with pytest.warns(UserWarning, match="crew_delay"):
        RepairableRBD(
            series("a"),
            {"a": {"reliability": life, "repairability": E([0.1])}},
            repair_crews=1,
            crew_delay=delay,
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        RepairableRBD(
            series("a"),
            {"a": {"reliability": life, "repairability": E([0.1])}},
            repair_crews=1,
            crew_delay=surv.Exponential.fit([1.0, 2.0], unit="hours"),
        )


def test_the_compiled_engine_hands_it_to_python():
    rbd = pair(E([0.25]))
    plan = _event_loop._stream_plan(rbd, 1.0, 0, False)[0]
    assert _compiled.unsupported(rbd, plan, None, numba=True) == (
        "repair crews with a delay before they start"
    )
    assert rbd.analysis_routes()["availability"].engine == "python"
    assert "with a delay" in repr(rbd)
