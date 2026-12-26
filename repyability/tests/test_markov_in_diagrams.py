"""What a ``MarkovComponent`` in a ``RepairableRBD`` answers from its
chain: from the state it is in now (UC-210), its costs for ever at a
discount rate (UC-211), the spares its failures take (UC-212), its plan
against its log (UC-213) and, as a life that is repaired, what it carries in
each state (UC-214). Right answers come from matrix exponentials and closed
forms written out here."""

import json
import math

import numpy as np
import pytest
import surpyval as surv
from scipy import stats
from scipy.linalg import expm

from repyability import (
    BetaFactor,
    CCFGroup,
    MarkovComponent,
    NodeState,
    NonRepairableRBD,
    RepairableRBD,
    Timeline,
    value_plan,
)

E = surv.Exponential.from_params
EDGES = [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")]
LAM, MU = 0.02, 0.5
STATES = ["working", "degraded", "failed"]
RATES = {
    ("working", "degraded"): 0.05,
    ("degraded", "working"): 0.2,
    ("degraded", "failed"): 0.1,
    ("failed", "working"): 0.4,
}
LEVELS = {"working": 100.0, "degraded": 60.0, "failed": 0.0}


def unit(**more):
    return {"reliability": E([LAM]), "repairability": E([MU]), **more}


def pump(**more):
    if "capacity" not in more:
        more["up"] = STATES[:2]
    return MarkovComponent(STATES, RATES, **more)


def alone(component, **options):
    return RepairableRBD([("s", "a"), ("a", "t")], {"a": component}, **options)


def system(component, **options):
    return RepairableRBD(
        EDGES, {"a": component, "b": unit(), "c": unit()}, **options
    )


def generator(ended=()):
    """The chain's generator, the states in ``ended`` never left."""
    q = np.zeros((3, 3))
    for (a, b), rate in RATES.items():
        if a not in ended:
            q[STATES.index(a), STATES.index(b)] = rate
    return q - np.diag(q.sum(axis=1))


def one(state):
    return np.array([float(s == state) for s in STATES])


def now(state):
    return {"a": NodeState(state=state)}


# -- from the state it is in now (UC-210) ------------------------------------


@pytest.mark.parametrize("state", STATES)
def test_from_a_state_the_values_are_the_matrix_exponential(state):
    rbd = alone(pump(capacity=LEVELS))
    times = np.array([0.0, 0.5, 4.0, 60.0])
    q, begin = generator(), one(state)
    at = np.array([begin @ expm(q * t) for t in times])
    np.testing.assert_allclose(
        rbd.point_unavailability(times, state=now(state)),
        at[:, 2],
        atol=1e-12,
    )
    capacity = rbd.point_capacity(times, state=now(state))
    assert capacity.levels.tolist() == [0.0, 60.0, 100.0]
    np.testing.assert_allclose(
        capacity.probabilities, at[:, ::-1].T, atol=1e-12
    )
    # Its failures by 20: the time degraded, at 0.1 an hour, by a chain
    # with the time spent beside it.
    both = np.zeros((6, 6))
    both[:3, :3], both[:3, 3:] = q, np.eye(3)
    spent = np.append(begin, np.zeros(3)) @ expm(both * 20.0)
    assert rbd.expected_failures(20.0, state=now(state)) == pytest.approx(
        0.1 * spent[4], rel=1e-9
    )
    assert rbd.mission_unavailability(20.0, state=now(state)) == pytest.approx(
        spent[5] / 20.0, rel=1e-9
    )
    # Its first failure: with no way back, not failed yet.
    first = generator(ended=["failed"])
    np.testing.assert_allclose(
        rbd.first_failure_sf(times, state=now(state)),
        [1.0 - (begin @ expm(first * t))[2] for t in times],
        atol=1e-12,
    )


def test_the_mean_time_to_the_first_failure_from_each_state():
    # From degraded m, from working w: m = 1/0.3 + (2/3) w and
    # w = 20 + m, so m = 50 and w = 70.
    rbd = alone(pump())
    for state, right in (("working", 70.0), ("degraded", 50.0)):
        assert rbd.mean_time_to_first_failure(
            state=now(state)
        ) == pytest.approx(right, rel=1e-12)
    assert rbd.mean_time_to_first_failure(state=now("failed")) == 0.0


def plain(value):
    """All a result says but the engine that ran it: where the compiled loop
    is loaded, one from a named state is still Python's."""
    if hasattr(value, "to_dict"):
        said = value.to_dict()
        said.pop("engine", None)
        return json.dumps(said, default=str, sort_keys=True)
    return np.asarray(value).tolist()


ASKED = {
    "point_availability": ([1.0, 5.0],),
    "mission_availability": (30.0,),
    "failure_frequency": ([1.0, 5.0],),
    "vesely_rate": ([1.0, 5.0],),
    "expected_failures": (30.0,),
    "expected_events": (30.0,),
    "expected_events_by_window": ([10.0, 30.0],),
    "expected_cost": (30.0,),
    "expected_npv": (30.0,),
    "mission_capacity": (30.0,),
    "maintenance_effect": (30.0,),
    "availability": (30.0,),
    "cost": (30.0,),
    "simulate_timelines": (30.0,),
    "npv_distribution": (30.0,),
}
SAMPLED = ("availability", "cost", "simulate_timelines", "npv_distribution")


@pytest.mark.parametrize("name", ASKED)
@pytest.mark.parametrize("state", STATES)
def test_from_a_state_it_is_the_component_that_starts_there(name, state):
    # To the last bit, exact and simulated: one chain, one set of draws.
    options = {}
    if name in SAMPLED:
        options = dict(mc_samples=60, seed=5)
    if "npv" in name:
        options.update(discount_rate=0.01, value_rate=9.0)

    def priced(**start):
        component = pump(capacity=LEVELS, **start)
        spec = {"reliability": component, "repair_cost": 5.0}
        return system({**spec, "downtime_cost": 2.0}, downtime_cost_rate=3.0)

    built = getattr(priced(start=state), name)(*ASKED[name], **options)
    given = getattr(priced(), name)(*ASKED[name], state=now(state), **options)
    assert plain(given) == plain(built)


def test_from_a_state_beside_crews_and_inside_another_diagram():
    crewed = system(pump(), repair_crews=1)
    down = {"b": NodeState(alive=False), **now("failed")}
    x = np.array([0.0, 0.5, 2.0, 10.0])
    # One crew, on b at 0, for b and c alone: neither down, b, c, b with c
    # waiting, c with b waiting.
    queue = np.zeros((5, 5))
    for i, j, rate in (
        (0, 1, LAM),
        (0, 2, LAM),
        (1, 3, LAM),
        (2, 4, LAM),
        (1, 0, MU),
        (2, 0, MU),
        (3, 2, MU),
        (4, 1, MU),
    ):
        queue[i, j], queue[i, i] = rate, queue[i, i] - rate
    right = []
    for t in x:
        failed = (one("failed") @ expm(generator() * t))[2]
        jobs = np.array([0.0, 1.0, 0.0, 0.0, 0.0]) @ expm(queue * t)
        right.append(failed * jobs[1] + jobs[2:].sum())
    np.testing.assert_allclose(
        crewed.point_unavailability(x, state=down), right, atol=1e-12
    )
    np.testing.assert_array_equal(
        crewed.point_unavailability(x, state=down),
        system(pump(start="failed"), repair_crews=1).point_unavailability(
            x, state={"b": NodeState(alive=False)}
        ),
    )
    # Failed with b, the system has failed at 0; without b, not yet.
    assert crewed.first_failure_sf(1.0, state=down) == 0.0
    assert 0.9 < crewed.first_failure_sf(0.5, state=now("failed")) < 1.0
    outer = alone(system(pump()))
    np.testing.assert_array_equal(
        outer.point_availability(x, state={"a": now("degraded")}),
        system(pump()).point_availability(x, state=now("degraded")),
    )


@pytest.mark.parametrize("crews", [None, 1])
def test_the_simulation_from_a_state_agrees_with_the_chain(crews):
    # In series, so that the system's time up is the component's to lose.
    rbd = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "c"), ("c", "t")],
        {"a": pump(), "b": unit(), "c": unit()},
        repair_crews=crews,
    )
    state, window = now("failed"), 20.0
    run = rbd.availability(
        window, mc_samples=8_000, seed=210, state=state, control_variate=False
    )
    shares = np.asarray(run.uptimes) / window
    error = shares.std(ddof=1) / math.sqrt(len(shares))
    right = rbd.mission_availability(window, state=state)
    assert abs(shares.mean() - right) < 4 * error
    # Far from what it is from new, which it must not have simulated.
    assert abs(shares.mean() - rbd.mission_availability(window)) > 8 * error


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("built", [False, True])
def test_a_failure_at_0_of_a_system_that_starts_down_is_none(built, nested):
    # A unit dead on arrival (4 times in 10), simulated for its imperfect
    # repairs, in series with the component failed at 0: each run given the
    # unit's history counts no failure of the system at 0, as the plain
    # simulation does not.
    dead = {
        "reliability": surv.Weibull.from_params([100.0, 2.0], f0=0.4),
        "repairability": E([MU]),
        "repair": {"model": "kijima1", "q": 0.5},
    }
    node = pump(start="failed") if built else pump()
    state = None if built else now("failed")
    if nested:
        node, state = alone(node), None if built else {"a": state}
    rbd = RepairableRBD(
        [("s", "a"), ("a", "k"), ("k", "t")], {"a": node, "k": dead}
    )
    plain, given = (
        rbd.availability(
            5.0, mc_samples=4_000, seed=1, state=state, **options
        ).system_failures
        for options in (dict(control_variate=False), dict(conditional=True))
    )
    # (Counts of some 450: within four of their standard errors.)
    assert abs(given - plain) < 4 * math.sqrt(plain)


def test_a_run_shared_out_starts_from_the_state_too():
    # States named by pairs, which JSON holds as lists.
    named = {s: ("pump", s) for s in STATES}
    component = MarkovComponent(
        list(named.values()),
        {(named[a], named[b]): rate for (a, b), rate in RATES.items()},
        up=[named["working"], named["degraded"]],
    )
    rbd = system(component)
    state = {"a": NodeState(state=("pump", "failed"))}
    whole = rbd.availability(20.0, mc_samples=60, seed=3, state=state)
    parts = rbd.availability(
        20.0,
        mc_samples=60,
        seed=3,
        state=state,
        shard_map=lambda run, shards: [run(shard) for shard in shards],
    )
    assert np.array_equal(parts.uptimes, whole.uptimes)
    other = rbd.availability(20.0, mc_samples=60, seed=3)
    assert not np.array_equal(other.uptimes, whole.uptimes)


def test_a_state_in_plain_data():
    spec = {"reliability": pump(), "repair_cost": 5.0}
    rbd = alone(spec)
    answer = value_plan(
        {
            "schema": 1,
            "diagram": rbd.to_dict(),
            "analysis": "expected_npv",
            "inputs": {
                "horizon": 20.0,
                "discount_rate": 0.0,
                "state": {"a": {"state": "degraded"}},
            },
        }
    )
    right = 5.0 * rbd.expected_failures(20.0, state=now("degraded"))
    assert -answer["result"]["npv"] == pytest.approx(right, rel=1e-12)


def test_a_named_state_says_all_there_is_to_say():
    state = NodeState(state="failed")
    assert repr(state) == "NodeState(age=0.0, alive=True, state='failed')"
    assert not state.new and hash(state) == hash(NodeState(state="failed"))
    # Whether it works is the state's to say.
    rbd = alone(pump())
    down = {"a": NodeState(alive=False, state="failed")}
    assert rbd.point_availability(0.0, state=down) == 0.0
    assert rbd.point_availability(0.0, state=now("failed")) == 0.0
    for other in (
        dict(age=3.0),
        dict(alive=False, down_for=1.0),
        dict(since_scheduled=1.0),
        dict(stationary=True),
        dict(start_probability=0.5),
        dict(due_in=5.0),
    ):
        with pytest.raises(ValueError, match="without the other fields"):
            NodeState(state="failed", **other)
    with pytest.raises(TypeError, match="name of the state"):
        NodeState(state=["failed"])


@pytest.mark.parametrize(
    "state, error, said",
    [
        (dict(age=3.0), NotImplementedError, r"NodeState\(state=...\)"),
        (dict(alive=False), NotImplementedError, r"NodeState\(state=...\)"),
        (dict(start_probability=0.5), NotImplementedError, "'degraded'"),
        (dict(state="worn"), ValueError, "'worn', which is not in"),
        (dict(state="degraded", alive=False), ValueError, "leave alive out"),
    ],
)
@pytest.mark.parametrize("name", ["point_availability", "availability"])
def test_a_state_it_cannot_be_in_is_refused(name, state, error, said):
    with pytest.raises(error, match=said):
        getattr(alone(pump()), name)(5.0, state={"a": NodeState(**state)})


def test_a_named_state_is_a_markov_component_s_alone():
    with pytest.raises(ValueError, match="not a MarkovComponent"):
        system(pump()).point_availability(
            1.0, state={"b": NodeState(state="failed")}
        )
    life = MarkovComponent([0, 1], {(0, 1): 0.1}, up=[0])
    rbd = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": life})
    with pytest.raises(ValueError, match="model="):
        rbd.sf_given_state(1.0, {"a": NodeState(state=0)})


# -- its costs for ever, discounted (UC-211) ----------------------------------


def eac(rbd, rate):
    return rbd.optimal_replacement_intervals(
        objective="eac", discount_rate=rate, allowed=[50.0]
    )


def beside_a_pump(component, **options):
    """The component, and a pump on age replacement that costs nothing."""
    plan = {"preventive": {"interval": 50.0, "cost": 0.0}}
    return RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {"a": component, "b": unit(replace_cost=0.0, **plan)},
        **options,
    )


def test_two_states_cost_what_their_closed_form_says_for_ever():
    # The present value of its failures from up: F = lam D, of its time
    # down: D' = lam / (r (r + lam + mu)), and up: D = 1 / r - D'.
    rate = 0.01
    two = MarkovComponent(
        ["up", "down"], {("up", "down"): LAM, ("down", "up"): MU}, up=["up"]
    )
    spec = {"reliability": two, "repair_cost": 40.0, "downtime_cost": 7.0}
    down = LAM / (rate * (rate + LAM + MU))
    right = rate * (40.0 * LAM * (1.0 / rate - down) + 7.0 * down)
    plan = eac(beside_a_pump(spec), rate)
    assert plan.objective_value == pytest.approx(right, rel=1e-12)
    # At a rate that all but vanishes, the long-run cost rate.
    rbd = beside_a_pump(spec)
    assert eac(rbd, 1e-12).objective_value == pytest.approx(
        rbd.expected_cost_rate(), rel=1e-9
    )


@pytest.mark.parametrize("start", STATES)
def test_its_costs_for_ever_are_a_long_horizon_s_from_its_start(start):
    rate = 0.02
    spec = {
        "reliability": pump(start=start),
        "repair_cost": 40.0,
        "downtime_cost": 7.0,
    }
    rbd = beside_a_pump(spec)
    present = -rbd.expected_npv(40.0 / rate, discount_rate=rate).npv
    assert eac(rbd, rate).objective_value == pytest.approx(
        rate * present, rel=1e-9
    )


# -- the spares its failures take (UC-212) ------------------------------------


def numbered(begin, time, most=60):
    """The chances of 0, 1, ... failures by ``time``, by the matrix
    exponential of the chain with their number beside its state."""
    q, size = generator(), 3 * (most + 1)
    both = np.zeros((size, size))
    for n in range(most + 1):
        here = slice(3 * n, 3 * n + 3)
        both[here, here] = q
        if n < most:
            both[3 * n + 1, 3 * n + 2] = 0.0
            both[3 * n + 1, 3 * n + 5] = RATES["degraded", "failed"]
    start = np.zeros(size)
    start[:3] = begin
    return (start @ expm(both * time)).reshape(-1, 3).sum(axis=1)


def alike(got, right):
    """The chances ``got`` of each number are the ``right`` ones, as far as
    they go: what is left out is next to nothing."""
    assert right[len(got) :].sum() < 1e-15
    np.testing.assert_allclose(got, right[: len(got)], rtol=1e-10, atol=1e-15)


def steady():
    # degraded = 0.05 / 0.3 working, failed = 0.1 / 0.4 degraded.
    shares = np.array([1.0, 1.0 / 6.0, 1.0 / 24.0])
    return shares / shares.sum()


@pytest.mark.parametrize("start", STATES)
def test_the_spares_it_uses_are_its_failures_counted(start):
    rbd = alone(pump(start=start))
    demand = rbd.spares_demand(200.0)["a"]
    right = numbered(one(start), 200.0)
    alike(demand.probabilities, right)
    assert demand.mean == pytest.approx(rbd.expected_failures(200.0), rel=1e-9)
    # The simulation counts the same ones.
    runs = rbd.spares_demand(
        200.0, method="simulate", mc_samples=8_000, seed=212
    )["a"]
    error = demand.std / math.sqrt(8_000)
    assert abs(runs.mean - demand.mean) < 4 * error


def test_the_stock_for_its_spares_in_a_lead_time():
    stock = alone(pump()).spares_stock(60.0, fill_rate=0.9)["a"]
    right = numbered(steady(), 60.0)
    alike(stock.on_order, right)
    # Before a demand, those after one: from a failure on.
    after = numbered(one("failed"), 60.0)
    alike(stock.on_order_at_demand, after)
    met = [after[:s].sum() / after[: s + 1].sum() for s in range(12)]
    assert stock.stock == int(np.argmax(np.array(met) >= 0.9)) == 3
    assert stock.fill_rate == pytest.approx(met[3], rel=1e-12)
    # A lead time of many failures, whose shelf no simulation follows.
    long = alone(pump()).spares_stock(400.0, fill_rate=0.9)["a"]
    assert long.method == "approximate" and "as a state" in long.reason


def test_a_failure_rate_that_no_state_changes_is_a_constant_one():
    # Two working states, each failing at 0.02, and a repair too short to
    # count: a Poisson demand, with small chances to their last digits.
    quick = MarkovComponent(
        ["a", "b", "failed"],
        {
            ("a", "b"): 0.3,
            ("b", "a"): 0.1,
            ("a", "failed"): 0.02,
            ("b", "failed"): 0.02,
            ("failed", "a"): 1e9,
        },
        up=["a", "b"],
    )
    demand = alone(quick).spares_demand(100.0)["a"].probabilities
    n = np.arange(18)
    assert stats.poisson.pmf(17, 2.0) < 1e-10
    np.testing.assert_allclose(
        demand[:18], stats.poisson.pmf(n, 2.0), rtol=1e-6
    )
    long = alone(quick).spares_stock(300.0, fill_rate=0.9)["a"]
    assert long.method == "approximate" and "simulated" in long.reason


def test_its_spares_on_one_shelf_with_another_s_and_in_a_sub_system():
    rbd = system(pump())
    pooled = rbd.spares_demand(100.0, parts={"seal": ["a", "b"]})["seal"]
    apart = rbd.spares_demand(100.0)
    both = np.convolve(apart["a"].probabilities, apart["b"].probabilities)
    n = min(len(both), len(pooled.probabilities))
    np.testing.assert_allclose(
        pooled.probabilities[:n], both[:n], rtol=0, atol=1e-12
    )
    inside = alone(rbd).spares_demand(100.0)["a", "a"]
    np.testing.assert_array_equal(
        inside.probabilities, apart["a"].probabilities
    )


def test_more_failures_than_can_be_counted_are_refused():
    with pytest.raises(NotImplementedError, match="More than 2000"):
        alone(pump()).spares_demand(1e6)


# -- its plan against its log (UC-213) ----------------------------------------

PRICED = {"repair_cost": 40.0, "downtime_cost": 7.0}


def against(log, component=None, **options):
    rbd = alone({"reliability": component or pump(), **PRICED})
    return rbd, rbd.plan_vs_actual({"a": log}, 30.0, 100.0, **options)


@pytest.mark.parametrize("state", STATES[:2])
def test_the_rest_of_a_plan_is_from_the_state_its_log_names(state):
    log = Timeline([4.0, 6.0], end=30.0, end_state=state)
    rbd, found = against(log)
    # One failure and two hours down, against what was expected.
    assert found.actual_so_far == pytest.approx(-(40.0 + 14.0), rel=1e-12)
    planned = 40.0 * rbd.expected_failures(30.0) + 7.0 * 30.0 * (
        rbd.mission_unavailability(30.0)
    )
    assert found.expected_so_far == pytest.approx(-planned, rel=1e-9)
    rest = 40.0 * rbd.expected_failures(70.0, state=now(state)) + (
        7.0 * 70.0 * rbd.mission_unavailability(70.0, state=now(state))
    )
    assert found.rest_npv == pytest.approx(-rest, rel=1e-9)
    assert found.states["a"] == NodeState(state=state)
    assert found.derived_states == ["a"]


def test_a_log_that_says_enough_needs_no_name():
    # Down, it is in its one failed state.
    _, found = against(Timeline([4.0, 6.0, 25.0], end=30.0))
    assert found.states["a"] == NodeState(state="failed", alive=False)
    # Up, in one of two: which, or none is taken.
    with pytest.raises(
        NotImplementedError, match=r"Timeline\(..., end_state="
    ):
        against(Timeline([4.0, 6.0], end=30.0))
    # Given in state=, no log need say it.
    _, given = against(Timeline([4.0, 6.0], end=30.0), state=now("degraded"))
    _, named = against(Timeline([4.0, 6.0], end=30.0, end_state="degraded"))
    assert given.rest_npv == named.rest_npv


def test_a_log_is_held_to_the_state_it_names_and_starts_in():
    with pytest.raises(ValueError, match="not up in: name one of 'work"):
        against(Timeline([4.0, 6.0], end=30.0, end_state="failed"))
    with pytest.raises(ValueError, match="not in\\s+states"):
        against(Timeline([], end=30.0, end_state="worn"))
    with pytest.raises(ValueError, match="plan starts it up"):
        against(Timeline([4.0], end=30.0, up=False, end_state="working"))
    # Built failed, or put there at the start, its log starts down.
    log = Timeline([4.0], end=30.0, up=False, end_state="working")
    _, built = against(log, pump(start="failed"))
    _, put = against(log, start_state=now("failed"))
    assert built.variance_so_far == put.variance_so_far
    with pytest.raises(ValueError, match="plan starts it down"):
        against(
            Timeline([], end=30.0, end_state="working"), pump(start="failed")
        )
    # Either way, where it may have started in either.
    half = pump(start={"working": 0.5, "failed": 0.5})
    for one_log in (log, Timeline([], end=30.0, end_state="working")):
        against(one_log, half)
    rbd = system(pump())
    logs = {
        node: Timeline([], end=30.0, end_state="working") for node in "abc"
    }
    with pytest.raises(ValueError, match="'b' names a state"):
        rbd.plan_vs_actual(logs, 30.0, 100.0)


def test_a_log_keeps_the_state_it_names():
    log = Timeline.from_outages([(4, 6)], end=30.0, end_state=("pump", 1))
    assert log.end_state == ("pump", 1)
    assert "end_state=('pump', 1)" in repr(log)
    assert json.loads(json.dumps(log.to_dict()))["end_state"] == ["pump", 1]
    plain_log = Timeline.from_outages([(4, 6)], end=30.0)
    assert plain_log != log and "end_state" not in plain_log.to_dict()
    assert (~log).end_state is None and (log & plain_log).end_state is None
    spec = {"reliability": pump(), **PRICED}
    answer = value_plan(
        {
            "schema": 1,
            "diagram": alone(spec).to_dict(),
            "analysis": "plan_vs_actual",
            "inputs": {
                "timelines": {
                    "a": Timeline([], end=30.0, end_state="degraded").to_dict()
                },
                "now": 30.0,
                "horizon": 100.0,
            },
        }
    )
    _, found = against(Timeline([], end=30.0, end_state="degraded"))
    assert answer["result"]["rest_npv"] == found.rest_npv


# -- a life of states with capacities, repaired (UC-214) ----------------------


def wearing(moved=None):
    """A life: it degrades, is put right or fails."""
    rates = {
        ("working", "degraded"): 0.05,
        ("degraded", "working"): 0.2,
        ("degraded", "failed"): 0.1,
        **(moved or {}),
    }
    return MarkovComponent(STATES, rates, capacity=LEVELS)


def repaired(life, repair, **more):
    spec = {"reliability": life, "repairability": repair, **more}
    return RepairableRBD([("s", "a"), ("a", "t")], {"a": spec})


def test_a_life_s_states_are_followed_through_its_repairs():
    # Repaired at 0.4, it is the chain whose failed state goes back.
    rbd = repaired(wearing(), E([RATES["failed", "working"]]))
    shares = steady()
    long_run = rbd.capacity_distribution()
    assert long_run.levels.tolist() == [0.0, 60.0, 100.0]
    np.testing.assert_allclose(long_run.probabilities, shares[::-1], rtol=1e-9)
    times = np.array([0.0, 1.0, 10.0, 60.0, 500.0])
    at = np.array([one("working") @ expm(generator() * t) for t in times])
    np.testing.assert_allclose(
        rbd.point_capacity(times).probabilities, at[:, ::-1].T, atol=2e-6
    )
    both = np.zeros((6, 6))
    both[:3, :3], both[:3, 3:] = generator(), np.eye(3)
    spent = np.append(one("working"), np.zeros(3)) @ expm(both * 40.0)
    np.testing.assert_allclose(
        rbd.mission_capacity(40.0).probabilities,
        spent[:2:-1] / 40.0,
        atol=2e-6,
    )
    # In its long run it stays there, and what is not capacity is as ever.
    np.testing.assert_allclose(
        rbd.point_capacity(7.0, state="stationary").probabilities,
        shares[::-1],
        rtol=1e-9,
    )
    assert rbd.mean_availability() == pytest.approx(1.0 - shares[2], rel=1e-9)


def test_from_an_age_its_states_are_those_of_a_unit_that_has_lasted():
    rbd = repaired(wearing(), E([0.4]))
    lasted = one("working") @ expm(generator(ended=["failed"]) * 30.0)
    lasted[2] = 0.0
    lasted /= lasted.sum()
    right = lasted @ expm(generator() * 4.0)
    found = rbd.point_capacity(4.0, state={"a": NodeState(age=30.0)})
    np.testing.assert_allclose(found.probabilities, right[::-1], atol=2e-6)


def test_a_state_left_at_once_is_seen_through_the_repairs():
    # A state left in a thousandth of a life: its small share is right to
    # 0.1%, however few of the grid's steps it lasts.
    quick = {
        ("degraded", "working"): 20.0,
        ("degraded", "failed"): 10.0,
    }
    rbd = repaired(wearing(quick), E([0.4]))
    rates = {**RATES, **quick}
    q = np.zeros((3, 3))
    for (a, b), rate in rates.items():
        q[STATES.index(a), STATES.index(b)] = rate
    q -= np.diag(q.sum(axis=1))
    for t in (5.0, 90.0, 300.0):
        np.testing.assert_allclose(
            rbd.point_capacity(t).probabilities,
            (one("working") @ expm(q * t))[::-1],
            rtol=1e-3,
        )


def test_a_life_s_shares_of_its_states():
    life = wearing()
    # From working w and degraded d hours: w = 20 (1 + 0.2 d), d = 0.05 w
    # / 0.3, so d = 10 and w = 60.
    np.testing.assert_allclose(life.stage_fractions(), [6 / 7, 1 / 7])
    np.testing.assert_allclose(
        life.stage_probabilities([5.0])[:, 0],
        (one("working") @ expm(generator(ended=["failed"]) * 5.0))[:2],
    )
    assert life.stage_probabilities(-1.0).tolist() == [1.0, 0.0]


#: A life that fails at one rate from each state it works in.
EVEN = {("working", "failed"): 0.1}


@pytest.mark.parametrize(
    "more, options, why",
    [
        ({"preventive": {"interval": 50.0}}, {}, "on a schedule"),
        ({"standby": {"units": 2}}, {}, "is a standby group"),
        ({"repair": {"model": "kijima1", "q": 1.0}}, {}, "imperfectly"),
        ({}, {"repair_crews": 1}, "wait for a repair crew"),
        (
            {},
            {"ccf_groups": [CCFGroup(["a", "b"], BetaFactor(0.1))]},
            "common-cause group",
        ),
    ],
)
def test_where_a_repair_does_not_start_its_states_again_is_refused(
    more, options, why
):
    # (Its life is exponential: nothing else here refuses it.)
    life = wearing(EVEN)
    spec = {"reliability": life, "repairability": E([0.4]), **more}
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": spec, "b": dict(spec)},
        **options,
    )
    with pytest.raises(NotImplementedError, match=f"{why}.*(?s:.*)capacity"):
        rbd.point_capacity(5.0)
    route = rbd.analysis_routes()["point_capacity"]
    assert route.route == "refused" and why in route.reason
    # With a capacity of its own it is taken.
    given = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": spec, "b": dict(spec)},
        capacity={"a": 50.0, "b": 50.0},
        **options,
    )
    assert given.capacity == {"a": 50.0, "b": 50.0}


def test_the_simulation_does_not_follow_a_life_s_states():
    rbd = repaired(wearing(), E([0.4]))
    with pytest.raises(NotImplementedError, match="Give\\s+them a capacity"):
        rbd.availability(10.0, mc_samples=5, seed=1)


def test_one_with_no_capacities_is_simulated_in_a_diagram_that_has_them():
    # In series with a line of 80, which it alone takes down.
    rbd = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {"a": pump(), "b": {**unit(), "reliability": E([1e-12])}},
        capacity={"b": 80.0},
    )
    run = rbd.availability(200.0, mc_samples=50, seed=4, engine="python")
    assert set(run.capacity_time) == {0.0, 80.0}
    assert run.capacity_time[80.0] == pytest.approx(run.node_uptime["a"])


def test_held_broken_it_carries_nothing_and_held_working_is_refused():
    # Two lines side by side: the component's, and one of 80 that never
    # fails.
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {
            "a": pump(capacity=LEVELS),
            "b": {**unit(), "reliability": E([1e-12])},
        },
        capacity={"b": 80.0},
    )
    run = dict(mc_samples=4, seed=1, engine="python")
    held = rbd.availability(50.0, broken_nodes=["a"], **run)
    assert held.capacity_time == {80.0: 200.0}
    exact = rbd.mission_capacity(50.0, broken_nodes=["a"])
    assert exact.levels.tolist() == [0.0, 80.0]
    np.testing.assert_allclose(exact.probabilities, [0.0, 1.0], atol=1e-10)
    with pytest.raises(NotImplementedError, match="held working"):
        rbd.availability(50.0, working_nodes=["a"], **run)
    # What the message names weighs the states it works in.
    weighed = rbd.mission_capacity(50.0, working_nodes=["a"])
    assert weighed.levels.tolist() == [60.0, 100.0, 140.0, 180.0]
