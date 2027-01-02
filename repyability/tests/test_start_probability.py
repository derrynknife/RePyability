"""A component called on at 0 that may not start: ``NodeState``'s
``start_probability``.

Its definition is what is checked: every value from such states is the mean
of the values from the joint states of the components that start (each in
the rest of its state) and those that do not (``NodeState(alive=False)``),
weighted by their chances. ``weighed`` works that mean out by calling the
method from each joint state in turn, as a caller without the field has to.

Beside it: the closed forms of a two-state Markov chain; the chances 1 and 0,
which are the state without the field and a component down, to the last bit;
and the simulations, each of which must be, to the last bit, the same
simulation of the run from the joint state it drew.
"""

import json
import math
import warnings
from dataclasses import fields, replace
from itertools import product

import numpy as np
import pytest
import surpyval as surv
from scipy import stats

from repyability import (
    BetaFactor,
    CCFGroup,
    DegradingNode,
    MarkovComponent,
    NodeState,
    NonRepairableRBD,
    RepairableRBD,
    SimulationChunk,
    Timeline,
    run_shard,
    value_plan,
)
from repyability.rbd import _curves
from repyability.tests.catalogue import nonrepairable_kinds, repairable_kinds

E = surv.Exponential.from_params
G = surv.Gamma.from_params
L = surv.LogNormal.from_params
W = surv.Weibull.from_params

ONE = [("s", "a"), ("a", "t")]
SERIES = [("s", "a"), ("a", "b"), ("b", "t")]
PARALLEL = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
#: ``a`` and ``b`` in parallel, then ``c``.
PAIR_THEN_ONE = [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")]

#: The length of the windows, and the times the values are asked at.
T = 300.0
TIMES = np.array([0.0, 0.7, 6.0, 45.0, 160.0, T])

#: Values at a time read the same curves from the states with the field as
#: from each joint state, so they differ by rounding alone; a value over a
#: window is an integral each call works out to 1e-8 of itself, on pieces of
#: its own; and a rate of change is a difference quotient, good to 1e-5.
ROUNDING, INTEGRAL, RATE = 1e-10, 2e-8, 1e-5
#: A planned downtime is the whole downtime less the unplanned: 0 to this.
NOTHING = {ROUNDING: 1e-14, INTEGRAL: 1e-10, RATE: 1e-14}


def unit(life, repairs, **more) -> dict:
    return {"reliability": life, "repairability": repairs, **more}


def joint(state):
    """Each joint state the components may be in at 0, with its chance."""
    options = []
    for node, one in state.items():
        if isinstance(one, dict):  # a nested diagram's components
            options.append([(p, node, inner) for p, inner in joint(one)])
        elif one.start_probability < 1.0:
            p = one.start_probability
            options.append([(p, node, sure(one)), (1.0 - p, node, fails(one))])
        else:
            options.append([(1.0, node, one)])
    return [
        (math.prod(p for p, _, _ in each), {node: s for _, node, s in each})
        for each in product(*options)
    ]


def changed(state, change) -> dict:
    """``state`` with each one that may not start as ``change`` makes it."""
    return {
        node: (
            changed(one, change)
            if isinstance(one, dict)
            else change(one) if one.start_probability < 1.0 else one
        )
        for node, one in state.items()
    }


def sure(one) -> NodeState:
    """The rest of a component's state, which it is in if it starts."""
    return replace(one, start_probability=1.0)


def fails(one) -> NodeState:
    """The state a component is in if it does not start."""
    return replace(one, start_probability=0.0)


def given_down(one) -> NodeState:
    """Down from 0, its repair just begun, as one that does not start is. (But
    a hidden failure that a state gives was found, which says how likely the
    others of a common-cause group are to have failed unseen: see
    ``test_ccf_findings.py``.)"""
    return NodeState(alive=False, since_scheduled=one.since_scheduled)


def numbers(value, path=()) -> dict:
    """Every number (or array of them) in a result, by its place in it. A
    rate's jumps are placed by their times, which differ with the state."""
    if isinstance(value, dict):
        out = {}
        for key, one in value.items():
            out.update(numbers(one, path + (key,)))
        return out
    if hasattr(value, "jump_times"):
        out = {**numbers(value.rate, ("rate",))}
        out.update(numbers(value.node_rate, ("node_rate",)))
        for name, jumps in {"system": value.jumps, **value.node_jumps}.items():
            for time, jump in zip(value.jump_times, jumps):
                out["jump", name, round(float(time), 9)] = np.asarray(jump)
        return out
    if hasattr(value, "__dataclass_fields__"):
        return numbers({f.name: getattr(value, f.name) for f in fields(value)})
    if isinstance(value, (bool, str, type(None), list, tuple)):
        return {}
    return {path: np.asarray(value, dtype=float)}


def weighed(call, state) -> dict:
    """The mean of ``numbers(call(state))`` over the joint states."""
    out: dict = {}
    for chance, one in joint(state):
        for place, value in numbers(call(one)).items():
            out[place] = out.get(place, 0.0) + chance * value
    return out


def assert_the_mean(call, state, rtol):
    got, want = numbers(call(state)), weighed(call, state)
    assert want and got.keys() <= want.keys()
    for place, value in want.items():
        np.testing.assert_allclose(
            got.get(place, 0.0),
            value,
            rtol,
            NOTHING.get(rtol, 0.0),
            err_msg=str(place),
        )


# -- diagrams of each kind, and states with the field ------------------------


def lives_and_repairs():
    """Lives and repairs that are not exponential, two units part worn."""
    rbd = RepairableRBD(
        PAIR_THEN_ONE,
        {
            "a": unit(W([500.0, 1.8]), L([2.0, 0.5]), repair_cost=20.0),
            "b": unit(G([2.0, 0.01]), W([12.0, 1.5]), downtime_cost=2.0),
            "c": unit(L([7.0, 0.6]), E([1 / 5.0]), replace_cost=300.0),
        },
        downtime_cost_rate=50.0,
        capacity={"a": 60.0, "b": 50.0, "c": 100.0},
    )
    return rbd, {
        "a": NodeState(age=300.0, start_probability=0.7),
        "b": NodeState(start_probability=0.8),
        "c": NodeState(age=50.0, start_probability=0.95),
    }


def maintained():
    """Replacement at an age and in blocks, taking time, and on condition."""
    rbd = RepairableRBD(
        PAIR_THEN_ONE,
        {
            "a": unit(
                W([400.0, 2.5]),
                L([2.0, 0.5]),
                preventive={
                    "interval": 150.0,
                    "duration": W([6.0, 3.0]),
                    "cost": 5.0,
                },
                replace_cost=80.0,
            ),
            "b": unit(
                W([400.0, 2.0]),
                E([1 / 9.0]),
                preventive={
                    "policy": "block",
                    "interval": 120.0,
                    "duration": W([4.0, 2.0]),
                    "cost": 3.0,
                },
            ),
            "c": unit(
                W([900.0, 3.0]),
                E([1 / 4.0]),
                preventive={
                    "policy": "condition",
                    "interval": 100.0,
                    "threshold": 0.1,
                },
            ),
        },
        downtime_cost_rate=10.0,
    )
    return rbd, {
        "a": NodeState(age=90.0, start_probability=0.9),
        "b": NodeState(age=70.0, since_scheduled=70.0, start_probability=0.8),
        "c": NodeState(age=60.0, since_scheduled=60.0),
    }


def hidden():
    """Hidden failures, found at tests that take time or none."""
    rbd = RepairableRBD(
        PAIR_THEN_ONE,
        {
            "a": unit(
                E([1 / 400.0]), E([1 / 8.0]), inspection={"interval": 100.0}
            ),
            "b": unit(
                W([500.0, 2.0]),
                L([1.5, 0.4]),
                inspection={
                    "interval": 80.0,
                    "duration": E([1 / 2.0]),
                    "cost": 4.0,
                },
            ),
            "c": unit(E([1 / 900.0]), E([1 / 6.0])),
        },
        downtime_cost_rate=10.0,
    )
    return rbd, {
        "a": NodeState(age=250.0, since_scheduled=30.0, start_probability=0.9),
        "b": NodeState(age=40.0, since_scheduled=40.0, start_probability=0.85),
    }


def crews():
    """Two repair crews for three components, two of which may not start."""
    rbd = RepairableRBD(
        PAIR_THEN_ONE,
        {
            "a": unit(E([1 / 200.0]), E([1 / 15.0]), repair_cost=20.0),
            "b": unit(E([1 / 150.0]), E([1 / 25.0]), priority=1),
            "c": unit(E([1 / 700.0]), E([1 / 5.0])),
        },
        repair_crews=2,
        downtime_cost_rate=10.0,
    )
    return rbd, {
        "a": NodeState(age=40.0, start_probability=0.9),
        "b": NodeState(start_probability=0.75),
    }


def common_cause():
    """A group whose failures are revealed, one member's start unsure."""
    rbd = RepairableRBD(
        PAIR_THEN_ONE,
        {
            "a": unit(E([1 / 200.0]), E([1 / 15.0]), repair_cost=20.0),
            "b": unit(E([1 / 200.0]), E([1 / 15.0]), repair_cost=20.0),
            "c": unit(W([900.0, 1.5]), L([1.5, 0.5])),
        },
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.2))],
        downtime_cost_rate=10.0,
    )
    return rbd, {
        "a": NodeState(start_probability=0.9),
        "b": NodeState(start_probability=0.8),
        "c": NodeState(age=60.0, start_probability=0.95),
    }


def common_cause_tested():
    """A group of tested units, last known up at different times, whose
    failures one shared cause can have made before 0. (From a state its
    chain is read as settled after two of its intervals, or once a repair
    under way is all but surely over: past ``T``, whoever starts.)"""
    member = unit(
        E([1 / 400.0]), E([1 / 10.0]), inspection={"interval": 160.0}
    )
    rbd = RepairableRBD(
        PAIR_THEN_ONE,
        {"a": member, "b": member, "c": unit(E([1 / 900.0]), E([1 / 6.0]))},
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.2))],
    )
    return rbd, {
        "a": NodeState(age=250.0, since_scheduled=60.0, start_probability=0.9),
        "b": NodeState(age=250.0, since_scheduled=30.0, start_probability=0.8),
    }


def nested():
    """A sub-system whose own components may not start."""
    skid = RepairableRBD(
        [("s", "x"), ("s", "y"), ("x", "t"), ("y", "t")],
        {
            "x": unit(W([300.0, 1.5]), L([2.0, 0.5])),
            "y": unit(W([400.0, 2.0]), E([1 / 12.0])),
        },
    )
    rbd = RepairableRBD(
        [("in", "skid"), ("skid", "c"), ("c", "out")],
        {"skid": skid, "c": unit(W([900.0, 2.0]), L([1.5, 0.5]))},
        downtime_cost_rate=10.0,
    )
    return rbd, {
        "skid": {
            "x": NodeState(age=100.0, start_probability=0.8),
            "y": NodeState(start_probability=0.7),
        },
        "c": NodeState(start_probability=0.95),
    }


def degrading():
    """Pumps that lose capacity as they wear."""
    wears = DegradingNode([(60.0, W([400.0, 2.0])), (40.0, W([300.0, 2.0]))])
    pump = unit(wears, L([2.0, 0.5]))
    rbd = RepairableRBD(PARALLEL, {"a": pump, "b": pump})
    return rbd, {
        "a": NodeState(age=100.0, start_probability=0.8),
        "b": NodeState(start_probability=0.9),
    }


KINDS = {
    make.__name__: make
    for make in (
        lives_and_repairs,
        maintained,
        hidden,
        crews,
        common_cause,
        common_cause_tested,
        nested,
        degrading,
    )
}

#: Every analysis that takes a ``state`` and is linear in it, but the first
#: failure's (see also ``test_a_ratio_is_the_ratio_of_the_means``).
WAYS = {
    "point_availability": (
        lambda rbd, s: rbd.point_availability(TIMES, state=s),
        ROUNDING,
    ),
    "point_unavailability": (
        lambda rbd, s: rbd.point_unavailability(TIMES, state=s),
        ROUNDING,
    ),
    "birnbaum_importance": (
        lambda rbd, s: rbd.birnbaum_importance(x=6.0, state=s),
        ROUNDING,
    ),
    "improvement_potential": (
        lambda rbd, s: rbd.improvement_potential(x=6.0, state=s),
        ROUNDING,
    ),
    "point_capacity": (
        lambda rbd, s: rbd.point_capacity(TIMES, state=s),
        ROUNDING,
    ),
    "availability_rate": (
        lambda rbd, s: rbd.availability_rate(TIMES[2:], state=s),
        RATE,
    ),
    "mission_availability": (
        lambda rbd, s: rbd.mission_availability(TIMES[1:], state=s),
        INTEGRAL,
    ),
    "mission_unavailability": (
        lambda rbd, s: rbd.mission_unavailability(TIMES[1:], state=s),
        INTEGRAL,
    ),
    "expected_failures": (
        lambda rbd, s: rbd.expected_failures(TIMES[1:], state=s),
        INTEGRAL,
    ),
    "expected_events": (
        lambda rbd, s: rbd.expected_events(TIMES[1:], state=s),
        INTEGRAL,
    ),
    "expected_events_by_window": (
        lambda rbd, s: rbd.expected_events_by_window([45.0, T], state=s),
        INTEGRAL,
    ),
    "maintenance_effect": (
        lambda rbd, s: rbd.maintenance_effect(T, state=s),
        INTEGRAL,
    ),
    "expected_cost": (
        lambda rbd, s: rbd.expected_cost(TIMES[1:], state=s),
        INTEGRAL,
    ),
    "expected_npv": (
        lambda rbd, s: rbd.expected_npv(T, discount_rate=0.001, state=s),
        INTEGRAL,
    ),
    "mission_capacity": (
        lambda rbd, s: rbd.mission_capacity(T, state=s),
        INTEGRAL,
    ),
}


#: The kinds an analysis is checked on, where not all: those with a capacity
#: or a price; not a group's members, whose importance is a ratio; and a few
#: for the slow ones, which put together what the others work out.
ONLY = {
    "point_capacity": ("lives_and_repairs", "degrading"),
    "mission_capacity": ("lives_and_repairs", "degrading"),
    "birnbaum_importance": (
        "lives_and_repairs",
        "maintained",
        "hidden",
        "crews",
        "nested",
    ),
    "expected_cost": (
        "lives_and_repairs",
        "maintained",
        "hidden",
        "crews",
        "common_cause",
    ),
    "expected_events_by_window": ("lives_and_repairs", "crews"),
    "maintenance_effect": ("maintained", "crews"),
    "expected_npv": ("lives_and_repairs", "crews"),
}


# -- the definition, on the exact and numerical analyses ---------------------


@pytest.mark.parametrize(
    "kind, way",
    [
        (kind, way)
        for kind in KINDS
        for way in WAYS
        if kind in ONLY.get(way, KINDS)
    ],
)
def test_a_value_is_the_mean_over_who_starts(kind, way):
    rbd, state = KINDS[kind]()
    call, rtol = WAYS[way]
    assert_the_mean(lambda s: call(rbd, s), state, rtol)


def test_a_ratio_is_the_ratio_of_the_means():
    """A risk worth, a criticality or a share is worked out from the
    system's values, each the mean over who starts, as it is from any
    start: it is not itself a mean of ratios."""
    rbd, state = lives_and_repairs()
    x = 6.0
    down = weighed(lambda s: rbd.point_unavailability(x, state=s), state)[()]
    gain = weighed(lambda s: rbd.improvement_potential(x=x, state=s), state)
    critical = rbd.criticality_importance(x=x, state=state)
    raw = rbd.risk_achievement_worth(x=x, state=state)
    rrw = rbd.risk_reduction_worth(x=x, state=state)
    for node in rbd.components:
        assert critical[node] == pytest.approx(
            gain[(node,)] / down, rel=ROUNDING
        )
        others = {name: s for name, s in state.items() if name != node}
        failed, working = (
            weighed(
                lambda s: rbd.point_unavailability(x, state=s, **held), others
            )[()]
            for held in ({"broken_nodes": [node]}, {"working_nodes": [node]})
        )
        assert raw[node] == pytest.approx(failed / down, rel=ROUNDING)
        assert rrw[node] == pytest.approx(down / working, rel=ROUNDING)


def test_a_lever_moved_and_a_model_drawn():
    """What rebuilds the diagram starts each one from the state given: a
    lever's sensitivity is the mean over who starts, and so is the value
    of each draw of an uncertain model."""
    rbd, state = lives_and_repairs()
    assert_the_mean(
        lambda s: rbd.parameter_sensitivity(x=6.0, state=s), state, INTEGRAL
    )
    scale = {"a": {"reliability": {"alpha": stats.norm(500.0, 40.0)}}}
    assert_the_mean(
        lambda s: rbd.point_availability_uncertainty(
            6.0, scale, n_draws=20, seed=1, state=s
        ),
        state,
        ROUNDING,
    )


def test_a_group_member_s_importance_is_given_its_state():
    """The system's availability given a group's member up less that given
    it down (its shared causes tie the others to it): each a ratio, whose
    numerator and denominator are the means. Of a pair in parallel, then
    ``c``, ``P(b down) I(b)`` is the chance that both are down and ``c``
    is not."""
    rbd, state = common_cause()
    x, lam, mu = 6.0, 1 / 200.0, 1 / 15.0

    def b_down(s):
        """The member's own two-state chain."""
        gone = math.exp(-(lam + mu) * x)
        at_0 = 1.0 - s["b"].start_probability if s["b"].alive else 1.0
        return at_0 * gone + lam / (lam + mu) * (1.0 - gone)

    def both(s):
        return b_down(s) * rbd.birnbaum_importance(x=x, state=s)["b"]

    want = weighed(both, state)[()]
    assert both(state) == pytest.approx(want, rel=ROUNDING)


@pytest.mark.parametrize("kind", KINDS)
def test_one_sure_not_to_start_is_down(kind):
    """To the last bit. (One sure to start is its state without the field,
    see ``test_the_state``.)"""
    rbd, state = KINDS[kind]()
    never = changed(state, lambda s: replace(s, start_probability=0.0))
    down = changed(state, given_down)
    for call in (
        lambda s: rbd.point_unavailability(TIMES, state=s),
        lambda s: rbd.expected_events(T, state=s),
    ):
        got, want = numbers(call(never)), numbers(call(down))
        assert got.keys() == want.keys()
        assert all(np.array_equal(got[place], want[place]) for place in want)


# -- closed forms ------------------------------------------------------------


def test_a_two_state_unit():
    lam, mu, p = 1 / 1000.0, 1 / 10.0, 0.97
    rbd = RepairableRBD(
        ONE, {"a": unit(E([lam]), E([mu]), repair_cost=5.0, downtime_cost=2.0)}
    )
    # Its age does not matter: its life is exponential.
    state = {"a": NodeState(age=300.0, start_probability=p)}
    t = np.array([0.0, 0.01, 1.0, 5.0, 24.0, 1000.0])
    total = lam + mu
    long_run, gone = mu / total, np.exp(-total * t)
    np.testing.assert_allclose(
        rbd.point_availability(t, state=state),
        long_run + (p - long_run) * gone,
        rtol=1e-14,
    )
    down = lam / total * -np.expm1(-total * t) + (1.0 - p) * gone
    np.testing.assert_allclose(
        rbd.point_unavailability(t, state=state), down, rtol=1e-14
    )
    # The integral of its probability of being down, and the failures of
    # the time it is up.
    t = t[1:]
    downtime = (
        lam / total * t
        + (1.0 - p - lam / total) * -np.expm1(-total * t) / total
    )
    failures = lam * (t - downtime)
    window = rbd.expected_events(t, state=state)
    for name, want, rtol in (
        ("node_failures", failures, 1e-12),
        ("node_downtime", downtime, 1e-8),
    ):
        np.testing.assert_allclose(
            getattr(window, name)["a"], want, rtol, err_msg=name
        )
    np.testing.assert_allclose(window.system_failures, failures, rtol=1e-8)
    np.testing.assert_allclose(window.system_downtime, downtime, rtol=1e-8)
    np.testing.assert_allclose(
        rbd.expected_cost(t, state=state).mean,
        5.0 * failures + 2.0 * downtime,
        rtol=1e-8,
    )
    # It has failed at 0 if it does not start, and by its life if it does.
    np.testing.assert_allclose(
        rbd.first_failure_sf(t, state=state), p * np.exp(-lam * t), rtol=1e-14
    )
    assert rbd.mean_time_to_first_failure(state=state) == pytest.approx(
        p / lam, rel=1e-10
    )


def test_a_two_state_unit_down_is_its_grid_to_its_accuracy():
    """From a component down the two-state unit's curve is worked out on
    a grid, to about 1e-7, where the mixture keeps its closed form: the one
    kind whose values differ from the mean by more than rounding."""
    unit_a = unit(E([1 / 200.0]), E([1 / 10.0]))
    rbd = RepairableRBD(PARALLEL, {"a": unit_a, "b": unit_a})
    state = {
        "a": NodeState(start_probability=0.9),
        "b": NodeState(start_probability=0.8),
    }
    for way in ("point_availability", "expected_events"):
        call, _ = WAYS[way]
        assert_the_mean(lambda s: call(rbd, s), state, 1e-7)


# -- the first failure -------------------------------------------------------


def test_a_series_first_failure():
    """Each needed component has to start, and then to last."""
    lives = {"a": W([500.0, 1.8]), "b": G([2.0, 0.01])}
    rbd = RepairableRBD(
        SERIES,
        {name: unit(life, L([2.0, 0.5])) for name, life in lives.items()},
    )
    state = {
        "a": NodeState(age=300.0, start_probability=0.9),
        "b": NodeState(start_probability=0.8),
    }

    def survives(t):
        first = lives["a"].sf(300.0 + t) / lives["a"].sf(300.0)
        return 0.72 * first * lives["b"].sf(t)

    np.testing.assert_allclose(
        rbd.first_failure_sf(TIMES, state=state), survives(TIMES), rtol=1e-12
    )
    from scipy.integrate import quad

    mean = quad(survives, 0.0, 5000.0, epsabs=1e-10, limit=200)[0]
    assert rbd.mean_time_to_first_failure(state=state) == pytest.approx(
        mean, rel=1e-8
    )


@pytest.mark.parametrize("repair_crews", [None, 2])
def test_a_redundant_pair_s_first_failure(repair_crews):
    """The chain of a pair's states with both down absorbing, started from
    both up, one down or both down (failed at 0)."""
    from scipy.linalg import expm

    lam, mu, p = 1 / 50.0, 1 / 20.0, 0.9
    pump = unit(E([lam]), E([mu]))
    rbd = RepairableRBD(
        PARALLEL, {"a": pump, "b": pump}, repair_crews=repair_crews
    )
    state = {name: NodeState(start_probability=p) for name in "ab"}
    moves = np.array([[-2 * lam, 2 * lam], [mu, -(lam + mu)]])
    start = np.array([p**2, 2 * p * (1 - p)])
    want = [float(start @ expm(moves * t) @ np.ones(2)) for t in TIMES]
    np.testing.assert_allclose(
        rbd.first_failure_sf(TIMES, state=state), want, rtol=1e-11
    )
    mean = float(start @ np.linalg.solve(-moves, np.ones(2)))
    assert rbd.mean_time_to_first_failure(state=state) == pytest.approx(
        mean, rel=1e-11
    )


def phases():
    """Lives and repairs followed as phases, one unit in series."""
    return RepairableRBD(
        PAIR_THEN_ONE,
        {
            "a": unit(G([2.0, 0.01]), E([1 / 20.0])),
            "b": unit(E([1 / 200.0]), G([2.0, 0.1])),
            "c": unit(W([900.0, 2.0]), E([1 / 5.0])),
        },
    ), {
        "a": NodeState(start_probability=0.9),
        "b": NodeState(start_probability=0.8),
        "c": NodeState(age=60.0, start_probability=0.95),
    }


def groups_in_a_chain():
    """A common-cause pair, then a cold standby pair."""
    member = unit(E([1 / 200.0]), E([1 / 15.0]))
    return RepairableRBD(
        PAIR_THEN_ONE,
        {
            "a": member,
            "b": member,
            "c": unit(
                E([1 / 300.0]), E([1 / 10.0]), standby={"units": 2, "k": 1}
            ),
        },
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.2))],
    ), {
        "a": NodeState(start_probability=0.9),
        "b": NodeState(start_probability=0.8),
    }


@pytest.mark.parametrize("make", [phases, groups_in_a_chain, crews])
def test_a_first_failure_is_the_mean_over_who_starts(make):
    rbd, state = make()
    assert rbd.first_failure_sf(0.0, state=state) == pytest.approx(
        float(rbd.point_availability(0.0, state=state)), rel=1e-12
    )
    # Erlang times are phases of their own, so every chain is exact.
    assert_the_mean(
        lambda s: rbd.first_failure_sf(TIMES, state=s), state, 1e-10
    )
    assert_the_mean(
        lambda s: rbd.mean_time_to_first_failure(state=s), state, 1e-8
    )


def test_a_first_failure_is_bracketed():
    """A system down at 0 has failed at 0 in the bounds too."""
    rbd, state = crews()
    bounds = rbd.first_failure_bounds(TIMES, state=state)
    first = rbd.first_failure_sf(TIMES, state=state)
    # (To rounding: at 0 the three are one value, that enough start.)
    assert np.all(bounds.lower - 1e-12 <= first)
    assert np.all(first <= bounds.upper + 1e-12)
    assert first[0] == pytest.approx(1.0 - 0.1 * 0.25, rel=1e-14)
    assert bounds.lower[0] == pytest.approx(first[0], rel=1e-14)
    assert bounds.upper[0] == pytest.approx(first[0], rel=1e-14)
    bound = rbd.mean_time_to_first_failure_bound(state=state)
    assert bound <= rbd.mean_time_to_first_failure(state=state)


def test_a_simulated_first_failure():
    rbd, state = crews()
    n = 4000
    times = np.array([0.0, 20.0, T])
    want = rbd.first_failure_sf(times, state=state)
    got = rbd.first_failure_sf(
        times, state=state, method="simulate", mc_samples=n, seed=5
    )
    assert np.all(np.abs(got - want) < 4.0 * np.sqrt(want * (1 - want) / n))
    mean = rbd.mean_time_to_first_failure(state=state)
    run = rbd.mean_time_to_first_failure(
        state=state,
        method="simulate",
        t_simulation=20.0 * mean,
        mc_samples=n,
        seed=5,
    )
    assert abs(run.estimate - mean) < 4.0 * run.standard_error


# -- the simulations ---------------------------------------------------------


def imperfect():
    """A unit repaired imperfectly, whose state only a simulation takes:
    one that does not start is as new once repaired."""
    rbd = RepairableRBD(
        PAIR_THEN_ONE,
        {
            "a": unit(
                W([300.0, 2.0]),
                E([1 / 15.0]),
                repair={"model": "kijima1", "q": 0.5},
            ),
            "b": unit(W([200.0, 1.5]), L([2.0, 0.5])),
            "c": unit(E([1 / 700.0]), E([1 / 5.0])),
        },
    )
    return rbd, {
        "a": NodeState(age=40.0, virtual_age=80.0, start_probability=0.8),
        "b": NodeState(age=40.0, start_probability=0.7),
    }


#: (A simulation starts no unit that degrades part way.)
SIMULATED = {**KINDS, "imperfect": imperfect}
del SIMULATED["degrading"]


def outcomes(run, k) -> tuple:
    """Everything simulation ``k`` recorded."""
    return run.system[k], *(line[k] for line in run.components.values())


@pytest.mark.parametrize("kind", SIMULATED)
def test_a_simulation_is_the_one_from_the_states_it_drew(kind):
    """To the last bit: which components start is drawn from a stream of its
    own, so nothing else that is drawn moves."""
    rbd, state = SIMULATED[kind]()
    n = 60
    run = rbd.simulate_timelines(T, mc_samples=n, seed=11, state=state)
    each = [
        rbd.simulate_timelines(T, mc_samples=n, seed=11, state=one)
        for _, one in joint(state)
    ]
    drew = [
        [outcomes(run, k) == outcomes(one, k) for one in each]
        for k in range(n)
    ]
    assert np.all(np.any(drew, axis=1))
    # And not always the same ones.
    assert np.sum(np.any(drew, axis=0)) > 1
    # One sure not to start is down.
    never = changed(state, lambda s: replace(s, start_probability=0.0))
    down = rbd.simulate_timelines(
        T, mc_samples=n, seed=11, state=changed(state, given_down)
    )
    run = rbd.simulate_timelines(T, mc_samples=n, seed=11, state=never)
    assert run.system == down.system
    assert run.components == down.components


def test_who_starts_is_drawn_by_the_chances():
    """Each joint state as often as the product of its chances, the
    components' draws being independent; and one that does not start is
    down from 0, until it is repaired."""
    rbd, state = lives_and_repairs()
    n = 4000
    run = rbd.simulate_timelines(T, mc_samples=n, seed=3, state=state)
    up = np.array([run.components[name].up for name in state])
    for chance, one in joint(state):
        starts = [s.start_probability > 0.0 for s in one.values()]
        drawn = np.all(up.T == starts, axis=1).mean()
        spread = math.sqrt(chance * (1.0 - chance) / n)
        assert abs(drawn - chance) < 4.0 * spread
    k = int(np.argmin(up[0]))
    line = run.components["a"][k]
    assert isinstance(line, Timeline) and not line.up and not line.state(0.0)
    back = line.down_intervals[0]
    assert back[0] == 0.0 and back[1] == line.changes[0] > 0.0
    # Its failure to start is none of the window's: its changes are back
    # up, down, back up, ...
    assert line.failures == len(line.changes) // 2
    assert run.system.up.tolist() == ((up[0] | up[1]) & up[2]).tolist()


@pytest.mark.parametrize("kind", [k for k in SIMULATED if k in KINDS])
def test_the_simulation_estimates_the_exact_values(kind):
    rbd, state = KINDS[kind]()
    n, times = 3000, np.array([0.7, 45.0, T])
    run = rbd.simulate_timelines(T, mc_samples=n, seed=5, state=state)
    exact = rbd.expected_events(T, state=state)
    up = rbd.point_availability(times, state=state)
    checks = {
        "failures": (run.system.failures, exact.system_failures),
        "downtime": (run.system.downtime, exact.system_downtime),
        **{
            f"up at {t:g}": (run.system.state(t), a) for t, a in zip(times, up)
        },
        **{
            f"downtime of {name}": (line.downtime, exact.node_downtime[name])
            for name, line in run.components.items()
        },
    }
    for name, (values, want) in checks.items():
        values = np.asarray(values, dtype=float)
        error = values.std(ddof=1) / math.sqrt(n)
        assert abs(values.mean() - want) < 4.0 * error, name


def test_the_costs_of_a_run():
    """Those from the states it drew: a failure to start has no repair to
    pay for, and its downtime is charged."""
    rbd, state = lives_and_repairs()
    n = 2000
    run = rbd.cost(T, mc_samples=n, seed=5, state=state, control_variate=False)
    want = rbd.expected_cost(T, state=state).mean
    error = run.samples.std(ddof=1) / math.sqrt(n)
    assert abs(run.samples.mean() - want) < 4.0 * error
    value = rbd.npv_distribution(
        T, discount_rate=0.001, mc_samples=n, seed=5, state=state
    )
    want = rbd.expected_npv(T, discount_rate=0.001, state=state).npv
    error = value.samples.std(ddof=1) / math.sqrt(n)
    assert abs(value.samples.mean() - want) < 4.0 * error
    # The windows' means are exact, and their runs the same histories.
    windows = rbd.cost_by_window(
        [45.0, T], mc_samples=200, seed=5, state=state
    )
    np.testing.assert_allclose(
        np.cumsum(windows.mean),
        rbd.expected_cost([45.0, T], state=state).mean,
        rtol=INTEGRAL,
    )
    # A plan compared with itself starts the same components.
    same = rbd.compare_npv(rbd, T, mc_samples=50, seed=5, state=state)
    assert np.all(same.differences == 0.0)


def test_a_nested_diagram_s_costs_are_of_the_states_it_drew():
    """Its costs are priced from its own simulations, which draw which of
    its components start as the system's do."""
    skid = RepairableRBD(
        [("s", "x"), ("s", "y"), ("x", "t"), ("y", "t")],
        {
            "x": unit(W([300.0, 1.5]), L([2.0, 0.5]), repair_cost=7.0),
            "y": unit(W([400.0, 2.0]), E([1 / 12.0]), downtime_cost=3.0),
        },
        downtime_cost_rate=100.0,
    )
    rbd = RepairableRBD(
        [("in", "skid"), ("skid", "c"), ("c", "out")],
        {"skid": skid, "c": unit(W([900.0, 2.0]), L([1.5, 0.5]))},
        downtime_cost_rate=10.0,
    )
    state = {
        "skid": {
            "x": NodeState(age=100.0, start_probability=0.5),
            "y": NodeState(start_probability=0.6),
        }
    }
    n = 60

    def run(s):
        out = rbd.availability(
            T, mc_samples=n, seed=2, state=s, control_variate=False
        )
        return np.array([out.uptimes, out.cost.samples])

    mixed, each = run(state), [run(one) for _, one in joint(state)]
    drew = np.array([np.all(mixed == one, axis=0) for one in each])
    assert np.all(drew.any(axis=0)) and np.all(drew.any(axis=1))
    want = rbd.expected_cost(T, state=state).mean
    assert want == pytest.approx(
        weighed(lambda s: rbd.expected_cost(T, state=s).mean, state)[()],
        rel=INTEGRAL,
    )


def test_an_antithetic_pair_starts_by_u_and_1_less_u():
    rbd = RepairableRBD(ONE, {"a": unit(W([500.0, 1.8]), L([2.0, 0.5]))})
    state = {"a": NodeState(start_probability=0.5)}
    run = rbd.simulate_timelines(
        T, mc_samples=100, seed=1, state=state, antithetic=True
    )
    up = run.components["a"].up
    assert np.all(up[::2] != up[1::2])


def test_a_conditional_run_takes_the_others_starts_exactly():
    """Given the history of the unit that has to be simulated, each
    simulation's values are the means over which of the others start."""
    rbd, state = imperfect()
    n = 100

    def run(s):
        return rbd.availability(
            T, mc_samples=n, seed=5, state=s, conditional=True
        ).mean_availability

    others = {"a": NodeState(age=40.0, virtual_age=80.0), "b": state["b"]}
    want = weighed(run, others)[()]
    assert run(others) == pytest.approx(want, rel=INTEGRAL)
    # With the unit's own start drawn too, against a run that draws all.
    n = 2000
    ours, plain = (
        rbd.availability(
            T, mc_samples=n, seed=seed, state=state, conditional=conditional
        ).mean_availability_interval()
        for seed, conditional in ((5, True), (6, False))
    )
    error = math.hypot(ours.standard_error, plain.standard_error)
    assert ours.standard_error < plain.standard_error
    assert abs(ours.estimate - plain.estimate) < 4.0 * error


def test_a_run_in_chunks_is_the_run():
    """Its chunks carry the states as given, chances and all, so that they
    merge as they are."""
    rbd, state = lives_and_repairs()
    n = 150
    whole = rbd.availability(T, mc_samples=n, seed=3, state=state)
    first = rbd.simulate_chunk(T, 0, 70, seed=3, state=state)
    rest = rbd.simulate_chunk(T, 70, n, seed=3, state=state)
    saved = [
        SimulationChunk.from_json(rest.to_json()),
        SimulationChunk.from_npz(first.to_npz()),
    ]
    shards = rbd.shards(T, n, seed=3, state=state, size=64)
    for merged in (
        rbd.availability_from_chunks(saved),
        rbd.availability_from_chunks([run_shard(one) for one in shards], n),
        rbd.availability(T, mc_samples=n, seed=3, state=state, shard_map=map),
    ):
        assert np.array_equal(merged.uptimes, whole.uptimes)
        assert np.array_equal(merged.availability, whole.availability)
        assert np.array_equal(merged.cost.samples, whole.cost.samples)
        # (The exact value from the states, which the chunks give back.)
        assert merged.mean_availability == whole.mean_availability
    given = dict(json.loads(first.settings["state"]))
    chances = {name: given[repr(name)]["start_probability"] for name in state}
    assert chances == {n: s.start_probability for n, s in state.items()}
    # Chunks of another chance are of another run.
    other = {**state, "a": replace(state["a"], start_probability=0.6)}
    with pytest.raises(ValueError, match="cannot be merged"):
        SimulationChunk.merge(
            [first, rbd.simulate_chunk(T, 70, n, seed=3, state=other)]
        )


def test_the_state_travels_as_plain_data():
    """In a JSON request for a value, and in the states a result keeps."""
    rbd = RepairableRBD(
        ONE,
        {"a": unit(W([500.0, 1.8]), L([2.0, 0.5]), repair_cost=20.0)},
        downtime_cost_rate=5.0,
    )
    one = NodeState(age=40.0, start_probability=0.9)
    request = {
        "schema": 1,
        "diagram": rbd.to_dict(),
        "analysis": "expected_npv",
        "inputs": {
            "horizon": T,
            "state": {"a": {"age": 40.0, "start_probability": 0.9}},
        },
    }
    answer = value_plan(json.loads(json.dumps(request)))
    assert answer["result"]["npv"] == rbd.expected_npv(T, state={"a": one}).npv
    result = rbd.plan_vs_actual(
        {"a": Timeline([], end=20.0)}, 20.0, T, state={"a": one}
    )
    kept = json.loads(json.dumps(result.to_dict()))["states"]["a"]
    assert NodeState(**kept) == one


def test_a_log_says_whether_the_component_started():
    """A plan from such a start is valued over both; what happened is in
    the log, up or down at 0."""
    rbd = RepairableRBD(
        ONE,
        {"a": unit(W([500.0, 1.8]), L([2.0, 0.5]), repair_cost=20.0)},
        downtime_cost_rate=5.0,
    )
    state = {"a": NodeState(age=40.0, start_probability=0.9)}
    plan = rbd.expected_npv(T, discount_rate=0.001, state=state).npv
    for log, now in (
        (Timeline([], end=20.0), NodeState(age=60.0)),
        (
            Timeline([], end=20.0, up=False),
            NodeState(alive=False, down_for=20.0),
        ),
        (Timeline([6.0], end=20.0, up=False), NodeState(age=14.0)),
    ):
        result = rbd.plan_vs_actual(
            {"a": log}, 20.0, T, discount_rate=0.001, start_state=state
        )
        assert result.states == {"a": now}
        assert result.plan_npv == pytest.approx(plan, rel=INTEGRAL)


def test_the_engines_of_a_run():
    """No compiled engine starts a component from a state: they refuse
    one that may not start as they refuse any, and "auto" takes Python."""
    rbd, state = lives_and_repairs()
    with pytest.raises(NotImplementedError, match="started from a state"):
        rbd.availability(T, mc_samples=10, seed=1, state=state, engine="numba")
    runs = [
        rbd.simulate_timelines(
            T, mc_samples=50, seed=1, state=state, engine=engine
        )
        for engine in ("python", "auto")
    ]
    assert [run.engine for run in runs] == ["python", "python"]
    assert runs[0].system == runs[1].system


def test_stepping_from_a_start_that_is_drawn():
    """``initialize_event_queue`` draws who starts as it draws the first
    events: from numpy's global generator."""
    rbd = RepairableRBD(ONE, {"a": unit(W([500.0, 1.8]), L([2.0, 0.5]))})
    p, n, ups = 0.6, 1000, 0
    np.random.seed(4)
    for _ in range(n):
        rbd.initialize_event_queue(
            T, state={"a": NodeState(start_probability=p)}
        )
        ups += rbd.component_status["a"]
        assert rbd.system_state == rbd.component_status["a"]
    assert abs(ups / n - p) < 4.0 * math.sqrt(p * (1.0 - p) / n)


# -- what the state is, and what is refused ----------------------------------


def test_the_state():
    state = NodeState(age=300.0, start_probability=0.97)
    assert repr(state) == (
        "NodeState(age=300.0, alive=True, start_probability=0.97)"
    )
    assert repr(NodeState(start_probability=1.0)) == repr(NodeState())
    assert NodeState(start_probability=1.0) == NodeState() != state
    assert NodeState().new and not NodeState(start_probability=0.97).new
    assert replace(state, age=0.0) == NodeState(start_probability=0.97)
    assert NodeState(start_probability=np.float64(0.5)) == NodeState(
        start_probability=0.5
    )


@pytest.mark.parametrize(
    "bad", [1.1, -0.1, math.nan, math.inf, True, "0.9", None, [0.9]]
)
def test_the_chance_is_a_probability(bad):
    with pytest.raises(ValueError, match="starts when it is called on at 0"):
        NodeState(start_probability=bad)


@pytest.mark.parametrize(
    "given, why",
    [
        ({"alive": False}, "alive=False is down already"),
        ({"stationary": True}, "stationary=True may be down then"),
    ],
)
def test_only_a_component_up_is_called_on(given, why):
    with pytest.raises(ValueError, match=why):
        NodeState(start_probability=0.9, **given)
    assert NodeState(start_probability=1.0, **given) == NodeState(**given)


@pytest.mark.parametrize(
    "spec, error, why",
    [
        (
            unit(W([500.0, 1.8]), "instant"),
            ValueError,
            "its repair is always over by then",
        ),
        (
            unit(W([500.0, 1.8]), "instant", inspection={"interval": 100.0}),
            ValueError,
            "its repair is always over by then",
        ),
        (
            unit(E([0.01]), E([0.1]), standby={"units": 2, "k": 1}),
            NotImplementedError,
            "a standby group",
        ),
        (
            unit(
                surv.FixedEventProbability.from_params(0.1),
                E([0.1]),
                demand_times=[10.0, 20.0],
            ),
            NotImplementedError,
            "called on at set times",
        ),
    ],
    ids=["instant", "tested, instant", "standby", "demand times"],
)
def test_a_component_never_down_at_0_cannot_fail_to_start(spec, error, why):
    """What refuses ``alive=False`` refuses a chance of it, by name."""
    rbd = RepairableRBD(ONE, {"a": spec})
    with pytest.raises(error, match=why):
        rbd.point_availability(1.0, state={"a": NodeState(alive=False)})
    with pytest.raises(error, match=why) as refused:
        rbd.point_availability(
            1.0, state={"a": NodeState(start_probability=0.9)}
        )
    message = str(refused.value)
    assert message.startswith("Component 'a' may fail to start (its start_")
    assert "leave its start_probability at 1" in message
    # A chance of 1 is taken, as leaving it out is.
    sure = {"a": NodeState(start_probability=1.0)}
    assert rbd.point_availability(1.0, state=sure) == rbd.point_availability(
        1.0
    )


def test_a_markov_component_starts_as_it_is_built():
    pump = MarkovComponent(
        states=["up", "down"],
        rates={("up", "down"): 0.01, ("down", "up"): 0.1},
        up=["up"],
    )
    rbd = RepairableRBD(ONE, {"a": {"reliability": pump}})
    with pytest.raises(NotImplementedError, match="its own start"):
        rbd.point_availability(
            1.0, state={"a": NodeState(start_probability=0.9)}
        )


def test_no_more_may_be_down_than_there_are_crews():
    """A state does not say which of the jobs would wait."""
    pump = unit(E([1 / 200.0]), E([1 / 15.0]))
    rbd = RepairableRBD(PARALLEL, {"a": pump, "b": pump}, repair_crews=1)
    unsure = NodeState(start_probability=0.9)
    for state in (
        {"a": unsure, "b": unsure},
        {"a": NodeState(alive=False), "b": unsure},
    ):
        for call in (
            lambda s: rbd.point_availability(1.0, state=s),
            lambda s: rbd.first_failure_sf(1.0, state=s),
            lambda s: rbd.availability(10.0, mc_samples=2, state=s),
        ):
            with pytest.raises(
                ValueError, match="more than the 1 repair"
            ) as e:
                call(state)
            assert "to no more components than the crews left" in str(e.value)


def test_the_exact_methods_refuse_the_states_they_refuse():
    """An imperfectly repaired component's is a simulation's alone."""
    rbd, state = imperfect()
    with pytest.raises(NotImplementedError, match="taken by the simulations"):
        rbd.point_availability(1.0, state=state)


# -- a diagram that is not repaired ------------------------------------------


def one_shot():
    rbd = NonRepairableRBD(
        PAIR_THEN_ONE,
        {"a": W([500.0, 1.8]), "b": G([2.0, 0.01]), "c": L([7.0, 0.6])},
    )
    return rbd, lives_and_repairs()[1]


def test_a_diagram_that_is_not_repaired():
    """A component that does not start has failed: ``p R(a + x) / R(a)``."""
    rbd, state = one_shot()
    a, b, c = (
        one.start_probability
        * rbd.reliabilities[name].sf(one.age + TIMES)
        / rbd.reliabilities[name].sf(one.age)
        for name, one in state.items()
    )
    want = (1.0 - (1.0 - a) * (1.0 - b)) * c
    np.testing.assert_allclose(
        rbd.sf_given_state(TIMES, state), want, rtol=1e-12
    )
    for call in (
        lambda s: rbd.sf_given_state(TIMES, s),
        rbd.mean_residual_life,
        lambda s: rbd.importances_given_state(TIMES, s)["birnbaum"],
    ):
        assert_the_mean(call, state, 1e-9)
    # The time by which it has failed with a given probability, at least
    # the chance that it does not start.
    left = rbd.remaining_life(0.5, state)
    assert rbd.sf_given_state(left, state) == pytest.approx(0.5, rel=1e-6)
    never = {"c": NodeState(start_probability=0.0)}
    down = {"c": NodeState(alive=False)}
    assert np.array_equal(
        rbd.sf_given_state(TIMES, never), rbd.sf_given_state(TIMES, down)
    )


def test_a_group_that_shares_its_hazard_refuses_a_chance_of_starting():
    pump = W([500.0, 1.8])
    rbd = NonRepairableRBD(
        PARALLEL,
        {"a": pump, "b": pump},
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1, basis="rate"))],
    )
    aged = NodeState(age=40.0, start_probability=0.9)
    with pytest.raises(NotImplementedError, match="takes no start_prob"):
        rbd.sf_given_state(10.0, {"a": aged, "b": aged})


# -- every kind of diagram ---------------------------------------------------

#: The catalogue's diagrams, built once.
REPAIRED, NOT_REPAIRED = repairable_kinds(), nonrepairable_kinds()


def from_each_start(call) -> list:
    """``call(one)``, of a component's state, from it up at 0, down, and
    called on and up with probability 0.7: None where it is refused."""
    out = []
    for one in (
        NodeState(age=20.0),
        NodeState(alive=False),
        NodeState(age=20.0, start_probability=0.7),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                out.append(call(one))
            except (NotImplementedError, ValueError):
                out.append(None)
    return out


def placed(component, one):
    """The state of ``component``, or of a nested diagram's first."""
    inner = getattr(component, "components", None)
    return one if inner is None else {next(iter(inner)): one}


def assert_taken_as_one_down_is(call, rtol):
    """Refused where a component up at 0 or one down is refused, and
    otherwise the mean of the two."""
    up, down, mean = from_each_start(call)
    if up is None or down is None:
        assert mean is None
    else:
        np.testing.assert_allclose(mean, 0.7 * up + 0.3 * down, rtol, 1e-14)


@pytest.mark.parametrize("kind", REPAIRED)
def test_each_component_of_every_repairable_diagram(kind):
    """(To 1e-6: one of two rates is on a grid where it starts down. And to
    1e-4 where how far lives and repairs have gone is followed together, as
    closely as each start takes for itself.)"""
    rbd = REPAIRED[kind]
    rtol = 1e-4 if _curves.worn_together(rbd) else 1e-6
    for node, component in rbd.components.items():

        def down(one):
            return rbd.point_unavailability(
                [0.0, 2.0, 47.0], state={node: placed(component, one)}
            )

        assert_taken_as_one_down_is(down, rtol)


@pytest.mark.parametrize(
    "kind", [kind for kind in REPAIRED if kind != "Markov life, repaired"]
)
def test_each_component_of_every_diagram_simulated(kind):
    """Each simulation is the one from the component up at 0 or the one
    from it down, to the last bit. (Left out: a Markov chain's life, of
    which each draw takes a second.)"""
    rbd, n = REPAIRED[kind], 5
    for node, component in rbd.components.items():

        def run(one):
            return rbd.simulate_timelines(
                47.0,
                mc_samples=n,
                seed=1,
                state={node: placed(component, one)},
                engine="python",
            )

        up, down, mixed = from_each_start(run)
        if up is None or down is None:
            assert mixed is None
            continue
        for k in range(n):
            assert outcomes(mixed, k) in (outcomes(up, k), outcomes(down, k))


@pytest.mark.parametrize("kind", NOT_REPAIRED)
def test_each_component_of_every_diagram_not_repaired(kind):
    rbd = NOT_REPAIRED[kind]
    for node in rbd.nodes:

        def survives(one):
            return rbd.sf_given_state([0.0, 2.0, 47.0], {node: one})

        assert_taken_as_one_down_is(survives, 1e-9)
