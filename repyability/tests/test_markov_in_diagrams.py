"""What a ``MarkovComponent`` in a ``RepairableRBD`` answers from its
chain: from the state it is in now (UC-210). Right answers come from matrix
exponentials and closed forms written out here."""

import json
import math

import numpy as np
import pytest
import surpyval as surv
from scipy.linalg import expm

from repyability import (
    MarkovComponent,
    NodeState,
    NonRepairableRBD,
    RepairableRBD,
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
    if hasattr(value, "to_dict"):
        return json.dumps(value.to_dict(), default=str, sort_keys=True)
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
