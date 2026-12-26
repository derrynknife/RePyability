"""
Tests allocation cases for the RBD class.

Uses pytest fixtures located in conftest.py in the tests/ directory.
"""

import itertools
import math

import numpy as np
import pytest
from numpy.random import rand
from scipy.optimize import brentq, minimize

from repyability.rbd.rbd import RBD


# Test that allocation to a series system works.
def test_series_allocation():
    two_inputs_edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 6),
        (6, 7),
    ]
    rbd = RBD(two_inputs_edges)
    for i in range(10):
        target = rand()
        allocated_probs = rbd.simple_allocation(target)
        achieved = rbd.system_probability(allocated_probs)
        assert pytest.approx(achieved, rel=1e-3) == target

    for i in range(10):
        target = rand()
        allocated_probs = rbd.simple_allocation(target)
        assert pytest.approx(allocated_probs[1], rel=1e-3) == target ** (1 / 6)


# Test that allocation to a parallel system works.
def test_parallel_allocation():
    two_inputs_edges = [
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 4),
        (0, 5),
        (0, 6),
        (1, 7),
        (2, 7),
        (3, 7),
        (4, 7),
        (5, 7),
        (6, 7),
    ]
    rbd = RBD(two_inputs_edges)
    for i in range(10):
        target = rand()
        allocated_probs = rbd.simple_allocation(target)
        achieved = rbd.system_probability(allocated_probs)
        assert pytest.approx(achieved, rel=1e-3) == target

    for i in range(10):
        target = rand()
        allocated_probs = rbd.simple_allocation(target)
        assert pytest.approx(allocated_probs[1], rel=1e-3) == 1 - (
            1 - target
        ) ** (1 / 6)


def _series():
    return RBD([("s", 1), (1, 2), (2, 3), (3, "t")])


def test_improvement_allocation_below_the_current_reliability_stays_valid():
    # The current system probability is 0.9 * 0.8 * 0.7 = 0.504. A lower
    # target lowers the node probabilities, each capped at a failure
    # probability of 1; the old solver returned negative probabilities.
    rbd = _series()
    new = rbd.improvement_allocation(0.3, {1: 0.9, 2: 0.8, 3: 0.7})
    assert all(0.0 <= p <= 1.0 for p in new.values())
    assert rbd.system_probability(new).item() == pytest.approx(0.3)
    factors = {(1 - new[n]) / (1 - p) for n, p in {1: 0.9, 2: 0.8}.items()}
    assert max(factors) == pytest.approx(min(factors))


def test_improvement_allocation_raises_for_an_unreachable_target():
    # With nodes 1 and 2 fixed the system cannot beat 0.9 * 0.8 = 0.72.
    with pytest.raises(ValueError, match="cannot be reached.*0.72"):
        _series().improvement_allocation(
            0.9, {1: 0.9, 2: 0.8, 3: 0.7}, fixed=[1, 2]
        )


def test_allocation_to_a_target_of_one_makes_the_nodes_perfect():
    rbd = _series()
    assert rbd.equal_allocation(1.0) == {1: 1.0, 2: 1.0, 3: 1.0}
    assert rbd.res.x[0] == float("inf")
    assert rbd.equal_allocation(0.0) == {1: 0.0, 2: 0.0, 3: 0.0}


@pytest.mark.parametrize("value", [[0.9, 0.8], 1.2, -0.1])
def test_improvement_allocation_rejects_invalid_node_probabilities(value):
    with pytest.raises(ValueError, match="node_probabilities"):
        _series().improvement_allocation(0.9, {1: value})


def test_simple_allocation_raises_when_the_target_is_out_of_reach():
    # A node with weight 0 stays at 0.5, so a series system cannot beat
    # 0.5; the closest miss used to come back with res.success True.
    rbd = _series()
    with pytest.raises(ValueError, match="cannot be reached.*0 and 0.5"):
        rbd.simple_allocation(0.9, weights={1: 0.0, 2: 1.0, 3: 1.0})
    with pytest.raises(ValueError, match="non-negative"):
        rbd.simple_allocation(0.9, weights={1: -1.0, 2: 1.0, 3: 1.0})


@pytest.mark.parametrize("shape", ["series", "parallel"])
def test_simple_allocation_works_on_large_systems(shape):
    # From 0.5 each, 100 nodes in series or 30 in parallel have a system
    # probability within 1e-9 of 0 or 1, where the old least-squares search
    # could not move. By symmetry the answer is equal_allocation's.
    if shape == "series":
        rbd = _chain(list(range(100)))
    else:
        rbd = RBD(
            [("s", i) for i in range(30)] + [(i, "t") for i in range(30)]
        )
    new = rbd.simple_allocation(0.5)
    assert rbd.system_probability(new).item() == pytest.approx(0.5)
    equal = rbd.equal_allocation(0.5)
    assert [new[n] for n in rbd.nodes] == pytest.approx(
        [equal[n] for n in rbd.nodes]
    )


def _log_odds_sensitivity(rbd, new, node):
    """d log(R / (1 - R)) / d s_i, with s_i the node's log-odds."""
    R = rbd.system_probability(new).item()
    up = rbd.system_probability({**new, node: 1.0}).item()
    down = rbd.system_probability({**new, node: 0.0}).item()
    p = new[node]
    return p * (1 - p) * (up - down) / (R * (1 - R))


_WEIGHTED_CASES = [
    ("a || b, then c", None, 0.99),
    ("a || b, then c", {"a": 1.0, "b": 2.0, "c": 0.5}, 0.95),
    ("bridge", None, 0.99),
    ("bridge", {1: 2.0, 2: 1.0, 3: 0.5, 4: 1.0, 5: 3.0}, 0.9),
]


def _structure(name):
    if name == "bridge":
        return _bridge()
    return RBD([("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")])


@pytest.mark.parametrize("name, weights, target", _WEIGHTED_CASES)
def test_simple_allocation_meets_the_optimality_conditions(
    name, weights, target
):
    # Minimising sum(s_i ** 2 / w_i) subject to the target: at the optimum
    # every node's change s_i is proportional to w_i times the system's
    # log-odds sensitivity to it.
    rbd = _structure(name)
    new = rbd.simple_allocation(target, weights)
    assert rbd.system_probability(new).item() == pytest.approx(target)
    ratios = [
        np.log(new[n] / (1 - new[n]))
        / (
            (1.0 if weights is None else weights[n])
            * _log_odds_sensitivity(rbd, new, n)
        )
        for n in rbd.nodes
    ]
    assert max(ratios) == pytest.approx(min(ratios), rel=1e-5)


@pytest.mark.parametrize("name, weights, target", _WEIGHTED_CASES)
def test_simple_allocation_matches_a_direct_minimisation(
    name, weights, target
):
    rbd = _structure(name)
    nodes = list(rbd.nodes)
    w = np.array([1.0 if weights is None else weights[n] for n in nodes])

    def system(x):
        probabilities = dict(zip(nodes, 1 / (1 + np.exp(-x))))
        return rbd.system_probability(probabilities).item()

    direct = minimize(
        lambda x: np.sum(x * x / w),
        np.zeros(len(nodes)),
        method="SLSQP",
        constraints=[{"type": "eq", "fun": lambda x: system(x) - target}],
        options={"ftol": 1e-15, "maxiter": 1000},
    )
    new = rbd.simple_allocation(target, weights)
    assert [new[n] for n in nodes] == pytest.approx(
        1 / (1 + np.exp(-direct.x)), abs=1e-6
    )


def test_simple_allocation_weights():
    # A weight of 0 holds a node at 0.5, and in a symmetric position the
    # heavier node moves further.
    rbd = _chain("abc")
    new = rbd.simple_allocation(0.2, weights={"a": 0.0, "b": 1.0, "c": 2.0})
    assert new["a"] == 0.5
    assert 0.5 < new["b"] < new["c"]
    assert rbd.system_probability(new).item() == pytest.approx(0.2)


@pytest.mark.parametrize("target", [0.0, 1e-6, 0.5, 0.999999, 1.0])
def test_simple_allocation_meets_reachable_targets(target):
    rbd = RBD([("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")])
    new = rbd.simple_allocation(target)
    achieved = rbd.system_probability(new).item()
    tail = min(target, 1 - target)
    assert abs(achieved - target) <= (1e-6 * tail if tail else 1e-6)


# -- Named methods: minimum effort (Albert) and cost-based (Mettas) --------


def _chain(names):
    edges = [("s", names[0])] + list(zip(names, names[1:]))
    return RBD(edges + [(names[-1], "t")])


def _pumps_and_valve():
    return RBD(
        [("s", "p1"), ("s", "p2"), ("p1", "v"), ("p2", "v"), ("v", "t")]
    )


def test_minimum_effort_raises_the_weakest_nodes_to_a_common_level():
    rbd = _chain("abcd")
    current = {"a": 0.7, "b": 0.8, "c": 0.9, "d": 0.95}
    new = rbd.minimum_effort_allocation(0.6, current)
    level = (0.6 / (0.9 * 0.95)) ** 0.5
    assert new == pytest.approx({"a": level, "b": level, "c": 0.9, "d": 0.95})
    assert rbd.system_probability(new).item() == pytest.approx(0.6)


@pytest.mark.parametrize(
    "effort",
    [
        lambda x, y: y - x,
        lambda x, y: np.log((1 - x) / (1 - y)),
    ],
    ids=["linear", "log unreliability"],
)
def test_minimum_effort_is_the_least_effort(effort):
    # Albert's result holds for any effort function meeting his
    # conditions: compare with a direct minimisation of two of them.
    names = "abcdef"
    rbd = _chain(names)
    rng = np.random.default_rng(0)
    for _ in range(5):
        x = rng.uniform(0.6, 0.99, len(names))
        target = 0.5 * (np.prod(x) + 1.0)
        res = minimize(
            lambda y: sum(effort(x, y)),
            x,
            method="SLSQP",
            bounds=[(xi, 1 - 1e-12) for xi in x],
            constraints=[
                {
                    "type": "eq",
                    "fun": lambda y: np.log(y).sum() - np.log(target),
                }
            ],
            options={"ftol": 1e-14, "maxiter": 1000},
        )
        new = rbd.minimum_effort_allocation(target, dict(zip(names, x)))
        assert [new[n] for n in names] == pytest.approx(res.x, abs=1e-5)


def test_minimum_effort_edge_cases():
    rbd = _chain("abc")
    current = {"a": 0.9, "b": 0.8, "c": 0.95}
    assert rbd.minimum_effort_allocation(0.5, current) == current  # met
    assert rbd.minimum_effort_allocation(1.0, current) == {
        "a": 1.0,
        "b": 1.0,
        "c": 1.0,
    }
    with pytest.raises(ValueError, match="series"):
        _pumps_and_valve().minimum_effort_allocation(
            0.99, {"p1": 0.9, "p2": 0.9, "v": 0.9}
        )
    with pytest.raises(ValueError, match="missing"):
        rbd.minimum_effort_allocation(0.9, {"a": 0.9, "b": 0.9})


# MIL-HDBK-338-1A, "Electronic reliability design handbook", volume I, 12
# October 1988, section 6.3.3 "AGREE apportionment technique", pp. 6-14 to
# 6-16 (figure 6.3.3-1): each subsystem's modules, importance factor, mean
# life in hours and reliability, for 0.9 over 4 hours.
HANDBOOK = {
    1: (20, 0.7, 398, 0.990),
    2: (30, 0.5, 189, 0.979),
    3: (200, 0.8, 45, 0.915),
    4: (50, 0.2, 45, 0.915),
}


def test_agree_on_the_handbook_s_example():
    need = _chain(list(HANDBOOK)).agree_allocation(
        0.9,
        {i: row[0] for i, row in HANDBOOK.items()},
        4.0,
        importance={i: row[1] for i, row in HANDBOOK.items()},
    )
    for i, (n, importance, life, reliability) in HANDBOOK.items():
        # MIL-HDBK-338B (1998), section 7.7.3.2, p. 7-167.
        expected = 1 - (1 - 0.9 ** (n / 300)) / importance
        assert need.reliability[i] == pytest.approx(expected, rel=1e-14)
        assert need.failure_rate[i] == pytest.approx(
            -math.log(expected) / 4.0, rel=1e-12
        )
        assert need.mttf[i] == pytest.approx(
            4.0 / -math.log(expected), rel=1e-12
        )
        # 338-1A's equation 6.5, to first order, asks for a little more.
        first_order = 300 * importance * 4 / (n * -math.log(0.9))
        assert 1.0 < first_order / need.mttf[i] < 1.04
        if i < 4:
            assert round(need.mttf[i]) == life
            assert round(need.reliability[i], 3) == reliability
        else:
            # Where a share is not small against its importance the two part:
            # 43.9 hours is enough.
            assert math.floor(first_order) == life
            assert round(math.exp(-4 / life), 3) == reliability
            assert round(need.mttf[i], 1) == 43.9


# S. Morris, "Reliability allocation", Reliability Analytics Blog, 9 October
# 2011, "AGREE example", questions 1 to 3: 0.9 over 4 hours from four
# subsystems, all of 20 components, then the third of 40, then the third of
# importance 0.1; each one's failure rate, MTBF and reliability, and the
# reliabilities' product.
MORRIS = [
    ({}, {}, (0.00659, 152, 0.974), (0.00659, 152, 0.974), 0.900),
    ({3: 40}, {}, (0.00527, 190, 0.979), (0.01054, 95, 0.959), 0.900),
    ({}, {3: 0.1}, (0.00659, 152, 0.974), (0.07526, 13, 0.740), 0.684),
]


@pytest.mark.parametrize("more, importance, others, third, product", MORRIS)
def test_agree_on_a_published_spreadsheet(
    more, importance, others, third, product
):
    need = _chain([1, 2, 3, 4]).agree_allocation(
        0.9, {**dict.fromkeys([1, 2, 3, 4], 20), **more}, 4.0, importance
    )
    for i in (1, 2, 3, 4):
        rate, life, reliability = third if i == 3 else others
        assert round(need.failure_rate[i], 5) == rate
        assert round(need.mttf[i]) == life
        assert round(need.reliability[i], 3) == reliability
    assert round(math.prod(need.reliability.values()), 3) == product


def test_agree_s_shares_meet_the_target():
    rng = np.random.default_rng(3)
    names = "abcdef"
    rbd = _chain(names)
    for target in (0.5, 0.9, 0.999, 1 - 1e-9):
        modules = dict(zip(names, rng.integers(1, 50, 6).tolist()))
        importance = dict(zip("bdf", rng.uniform(0.5, 1.0, 3)))
        times = dict(zip("ab", rng.uniform(1.0, 10.0, 2)))
        need = rbd.agree_allocation(target, modules, 10.0, importance, times)
        lost = math.fsum(
            math.log1p(
                importance.get(n, 1.0)
                * math.expm1(-need.failure_rate[n] * times.get(n, 10.0))
            )
            for n in names
        )
        assert lost == pytest.approx(math.log(target), rel=1e-12)
        for n in names:
            assert need.mttf[n] * need.failure_rate[n] == pytest.approx(1.0)
            assert need.reliability[n] == pytest.approx(
                math.exp(-times.get(n, 10.0) / need.mttf[n]), rel=1e-14
            )
        # Only the ratios of the modules matter, and the unit of time not
        # at all.
        again = rbd.agree_allocation(
            target,
            {n: 0.01 * m for n, m in modules.items()},
            600.0,
            importance,
            {n: 60.0 * time for n, time in times.items()},
        )
        assert again.reliability == pytest.approx(need.reliability, rel=1e-14)
        assert again.mttf == pytest.approx(
            {n: 60.0 * life for n, life in need.mttf.items()}, rel=1e-6
        )
    # Every subsystem essential, the diagram reaches the target itself, and
    # with modules alike it is equal apportionment.
    alike = rbd.agree_allocation(0.9, dict.fromkeys(names, 7), 10.0)
    assert rbd.system_probability(alike.reliability).item() == pytest.approx(
        0.9, rel=1e-14
    )
    assert alike.reliability == pytest.approx(
        rbd.equal_allocation(0.9), rel=1e-12
    )


def test_agree_asks_nothing_of_a_subsystem_the_system_can_lose():
    rbd = _chain("abc")
    modules = {"a": 1, "b": 1, "c": 2}
    # b's share, 1 - 0.9 ** 0.25 = 0.026, is more than its failure costs.
    need = rbd.agree_allocation(0.9, modules, 5.0, importance={"b": 0.02})
    assert (need.reliability["b"], need.mttf["b"]) == (0.0, 0.0)
    assert need.failure_rate["b"] == math.inf
    assert need.reliability["a"] == pytest.approx(0.9**0.25, rel=1e-14)
    just = rbd.agree_allocation(0.9, modules, 5.0, importance={"b": 0.0261})
    assert 0.0 < just.reliability["b"] < 0.01
    # A target of 1 asks for all there is, but of what does not matter; one
    # of 0 for nothing.
    need = rbd.agree_allocation(1.0, modules, 5.0, importance={"b": 0.0})
    assert need.reliability == {"a": 1.0, "b": 0.0, "c": 1.0}
    assert need.mttf == {"a": math.inf, "b": 0.0, "c": math.inf}
    assert need.failure_rate == {"a": 0.0, "b": math.inf, "c": 0.0}
    assert str(need.failure_rate["a"]) == "0.0"  # and not -0.0
    need = rbd.agree_allocation(0.0, modules, 5.0, importance={"b": 0.5})
    assert set(need.reliability.values()) == {0.0}


def test_agree_refuses_what_it_does_not_take():
    rbd = _chain("abc")
    modules = {"a": 1, "b": 1, "c": 2}
    for changed, match in (
        ({"target": 1.1}, "above 1"),
        ({"target": float("nan")}, "target must be a number"),
        ({"modules": 4}, "modules must be a dict"),
        ({"modules": {"a": 1, "b": 1}}, r"missing \['c'\]"),
        ({"modules": {**modules, "d": 1}}, "'d'"),
        ({"modules": {**modules, "c": 0}}, r"modules\['c'\] must be a pos"),
        ({"modules": {**modules, "c": "2"}}, r"modules\['c'\] must be a pos"),
        ({"mission_time": 0.0}, "mission_time must be a positive"),
        ({"importance": {"a": 1.5}}, r"importance\['a'\] must be a number"),
        ({"importance": {"d": 0.5}}, "'d'"),
        ({"operating_times": {"a": 6.0}}, "longer than the mission"),
        ({"operating_times": {"a": 0.0}}, r"operating_times\['a'\] must be"),
    ):
        given = {"target": 0.9, "modules": modules, "mission_time": 5.0}
        with pytest.raises((ValueError, TypeError), match=match):
            rbd.agree_allocation(**{**given, **changed})
    pumps = dict.fromkeys(("p1", "p2", "v"), 5)
    with pytest.raises(ValueError, match="series system.*simple_allocation"):
        _pumps_and_valve().agree_allocation(0.9, pumps, 5.0)
    with pytest.raises(ValueError, match="series system"):
        _pumps_and_valve().feasibility_allocation(
            0.9, dict.fromkeys(pumps, (5, 5, 5, 5)), 5.0
        )
    for rating in (
        (5, 5, 5),
        (5, 5, 5, 11),
        (5, 5, 5, 0.5),
        5,
        (5, 5, "5", 5),
    ):
        with pytest.raises(ValueError, match=r"ratings\['b'\] must be four"):
            rbd.feasibility_allocation(
                0.9, {"a": (1, 1, 1, 1), "b": rating, "c": (1, 1, 1, 1)}, 5.0
            )
    with pytest.raises(ValueError, match="ratings needs an entry"):
        rbd.feasibility_allocation(0.9, {"a": (1, 1, 1, 1)}, 5.0)


def test_feasibility_of_objectives_on_the_handbook_s_example():
    # MIL-HDBK-338B, "Electronic reliability design handbook", 1 October
    # 1998, section 6.3.4, example 7 (table 6.3-1, p. 6-16): 0.9 over 120
    # hours. The ratings, their product, the complexity and the allocated
    # failure rate per million hours.
    table = {
        "propulsion": ((5, 6, 5, 5), 750, 0.097, 85),
        "ordnance": ((7, 6, 10, 2), 840, 0.109, 96),
        "guidance": ((10, 10, 5, 5), 2500, 0.324, 284),
        "flight control": ((8, 8, 5, 7), 2240, 0.290, 255),
        "structure": ((4, 2, 10, 8), 640, 0.083, 73),
        "auxiliary power": ((6, 5, 5, 5), 750, 0.097, 85),
    }
    rbd = _chain(list(table))
    need = rbd.feasibility_allocation(
        0.9, {name: row[0] for name, row in table.items()}, 120.0
    )
    whole = -math.log(0.9) / 120.0
    assert round(1e6 * whole, 1) == 878.0
    for name, (_, product, complexity, rate) in table.items():
        assert need.failure_rate[name] == pytest.approx(
            product / 7720 * whole, rel=1e-14
        )
        assert round(need.failure_rate[name] / whole, 3) == complexity
        assert round(1e6 * need.failure_rate[name]) == rate
        assert need.mttf[name] == pytest.approx(
            1.0 / need.failure_rate[name], rel=1e-14
        )
    assert rbd.system_probability(need.reliability).item() == pytest.approx(
        0.9, rel=1e-14
    )


def _mettas_cost(r, r_min, r_max, f):
    return np.exp((1 - f) * (r - r_min) / (r_max - r))


def _bridge():
    return RBD(
        [
            ("s", 1),
            ("s", 2),
            (1, 3),
            (2, 3),
            (1, 4),
            (3, 4),
            (2, 5),
            (3, 5),
            (4, "t"),
            (5, "t"),
        ],
        on_infeasible_rbd="ignore",
    )


_BRIDGE_CURRENT = {1: 0.8, 2: 0.7, 3: 0.6, 4: 0.85, 5: 0.75}
_BRIDGE_MAX = {1: 0.99, 2: 0.995, 3: 0.98, 4: 0.999, 5: 0.99}
_BRIDGE_EASE = {1: 0.9, 2: 0.5, 3: 0.2, 4: 0.7, 5: 0.4}


def test_cost_based_allocation_matches_a_direct_minimisation():
    # Mettas's problem solved directly in the node reliabilities.
    rbd = _bridge()
    nodes = list(rbd.nodes)
    r_min = np.array([_BRIDGE_CURRENT[n] for n in nodes])
    r_max = np.array([_BRIDGE_MAX[n] for n in nodes])
    f = np.array([_BRIDGE_EASE[n] for n in nodes])

    def system(r):
        return rbd.system_probability(dict(zip(nodes, r))).item()

    # The textbook form overflows near the maxima (the library works with
    # the log of the cost instead); the solver copes with the inf.
    with np.errstate(over="ignore"):
        direct = _direct_minimisation(system, r_min, r_max, f)
    new = rbd.cost_based_allocation(
        0.97, _BRIDGE_CURRENT, _BRIDGE_MAX, _BRIDGE_EASE
    )
    assert [new[n] for n in nodes] == pytest.approx(direct.x, abs=1e-5)
    assert rbd.system_probability(new).item() >= 0.97 - 1e-12


def _direct_minimisation(system, r_min, r_max, f):
    return minimize(
        lambda r: _mettas_cost(r, r_min, r_max, f).sum(),
        r_min,
        method="SLSQP",
        bounds=list(zip(r_min, r_max - 1e-9)),
        constraints=[{"type": "ineq", "fun": lambda r: system(r) - 0.97}],
        options={"ftol": 1e-14, "maxiter": 1000},
    )


def test_cost_based_allocation_meets_the_optimality_conditions():
    # At the optimum every improved node buys system reliability at the
    # same marginal cost, c_i'(R_i) / I_B(i) = lambda, and a node left at
    # its current value would cost at least that much to improve.
    rbd = _bridge()
    new = rbd.cost_based_allocation(
        0.97, _BRIDGE_CURRENT, _BRIDGE_MAX, _BRIDGE_EASE
    )
    ratios, improved = [], []
    for n in rbd.nodes:
        r, r0, r1, f = (
            new[n],
            _BRIDGE_CURRENT[n],
            _BRIDGE_MAX[n],
            _BRIDGE_EASE[n],
        )
        marginal = (
            _mettas_cost(r, r0, r1, f) * (1 - f) * (r1 - r0) / (r1 - r) ** 2
        )
        up = rbd.system_probability({**new, n: 1.0}).item()
        down = rbd.system_probability({**new, n: 0.0}).item()
        ratios.append(marginal / (up - down))
        improved.append(r > _BRIDGE_CURRENT[n] + 1e-9)
    ratios = np.array(ratios)
    improved = np.array(improved)
    assert improved.sum() >= 3  # the hard middle node (3) stays put
    common = ratios[improved].mean()
    assert ratios[improved] == pytest.approx(common, rel=1e-4)
    assert np.all(ratios[~improved] >= common * (1 - 1e-4))


def test_cost_based_allocation_feasibility_and_symmetry():
    rbd = _chain("abc")
    current = {"a": 0.9, "b": 0.9, "c": 0.9}
    same = rbd.cost_based_allocation(0.95, current)
    assert same["a"] == pytest.approx(same["b"]) == pytest.approx(same["c"])
    assert rbd.system_probability(same).item() == pytest.approx(0.95)
    # A node that is harder to improve is improved less.
    harder = rbd.cost_based_allocation(0.95, current, feasibility={"c": 0.1})
    assert harder["c"] < harder["a"] == pytest.approx(harder["b"])


def test_cost_based_allocation_bounds():
    rbd = _pumps_and_valve()
    current = {"p1": 0.9, "p2": 0.9, "v": 0.9}
    # Already met: nothing changes.
    assert rbd.cost_based_allocation(0.5, current) == current
    # Maxima are respected, and a node held at its current value stays.
    new = rbd.cost_based_allocation(
        0.98, current, max_probabilities={"p1": 0.9, "v": 0.999}
    )
    assert new["p1"] == 0.9 and new["v"] < 0.999
    assert rbd.system_probability(new).item() == pytest.approx(0.98)
    # The valve caps the system: the reachable maximum is only approached.
    with pytest.raises(ValueError, match="cannot be reached"):
        rbd.cost_based_allocation(0.99, current, max_probabilities={"v": 0.99})
    with pytest.raises(ValueError, match="cannot be reached"):
        rbd.cost_based_allocation(1.0, current)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"feasibility": {"v": 1.0}}, "feasibility"),
        ({"max_probabilities": {"v": 0.8}}, "below"),
        ({"feasibility": {"x": 0.5}}, "not intermediate"),
    ],
    ids=["feasibility of 1", "maximum below current", "unknown node"],
)
def test_cost_based_allocation_validation(kwargs, message):
    rbd = _pumps_and_valve()
    with pytest.raises(ValueError, match=message):
        rbd.cost_based_allocation(
            0.95, {"p1": 0.9, "p2": 0.9, "v": 0.9}, **kwargs
        )


@pytest.mark.parametrize("shape", ["series", "parallel"])
def test_cost_based_allocation_on_large_systems(shape):
    # Where the least-squares heuristic stalls, the cost-based method is
    # exact: 100 nodes in series, or 30 in parallel.
    if shape == "series":
        n, start, target = 100, 0.99, 0.9
        rbd = _chain(list(range(n)))
    else:
        n, start, target = 30, 0.01, 0.9
        rbd = RBD([("s", i) for i in range(n)] + [(i, "t") for i in range(n)])
    new = rbd.cost_based_allocation(target, {i: start for i in range(n)})
    assert rbd.system_probability(new).item() == pytest.approx(target)
    assert max(new.values()) == pytest.approx(min(new.values()))


@pytest.mark.parametrize("fail", [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12])
def test_cost_based_allocation_to_a_target_near_one(fail, recwarn):
    # a and b in series, from 0.9 and 0.97, a hard to improve (0.3) and b
    # easy (0.8). At the least cost, exp((1 - f) (start / q - 1)) each for a
    # chance q of failing, the last step of each buys as much of the
    # system's log-reliability for its money as the other's.
    target = 1.0 - fail

    def log_marginal_cost(q, start, ease):
        hard = 1.0 - ease
        return (
            hard * (start / q - 1.0)
            + np.log(hard * start / q)
            - np.log(q / (1.0 - q))
        )

    def other(a):
        # b's q, for (1 - a) (1 - b) = target.
        return ((1.0 - target) - a) / (1.0 - a)

    a = brentq(
        lambda a: (
            log_marginal_cost(a, 0.1, 0.3)
            - log_marginal_cost(other(a), 0.03, 0.8)
        ),
        fail * 0.01,
        fail * 0.99,
        xtol=1e-300,
        rtol=1e-14,
    )
    new = _chain("ab").cost_based_allocation(
        target, {"a": 0.9, "b": 0.97}, feasibility={"a": 0.3, "b": 0.8}
    )
    # To what a number next to 1 can tell.
    close = {"rel": 1e-4, "abs": 2.0**-52}
    assert 1.0 - new["a"] == pytest.approx(a, **close)
    assert 1.0 - new["b"] == pytest.approx(other(a), **close)
    assert not recwarn


@pytest.mark.parametrize("fail", [1e-1, 1e-2, 1e-4, 1e-8])
def test_every_part_improved_pays_one_price(fail, recwarn):
    """Two pumps beside each other before a valve, each at a cost of its
    own. What one pays for the last it adds to the system's reliability,
    worked out here by hand, was up to 1 in 1,000 off the others'."""
    began = {"p1": 0.2, "p2": 0.3, "v": 0.15}
    hard = {"p1": 0.5, "p2": 0.8, "v": 0.3}
    new = _pumps_and_valve().cost_based_allocation(
        1.0 - fail,
        {name: 1.0 - q for name, q in began.items()},
        feasibility={name: 1.0 - share for name, share in hard.items()},
    )
    q = {name: 1.0 - p for name, p in new.items()}
    both = q["p1"] * q["p2"]
    assert q["v"] + (1.0 - q["v"]) * both == pytest.approx(fail, rel=1e-7)
    matters = {
        "p1": (1.0 - q["v"]) * q["p2"],
        "p2": (1.0 - q["v"]) * q["p1"],
        "v": 1.0 - both,
    }
    prices = [
        hard[name] * (began[name] / q[name] - 1.0)
        + math.log(hard[name] * began[name] / q[name] ** 2)
        - math.log(matters[name])
        for name in began
    ]
    # (A number next to 1 tells q to 1e-16.)
    close = 1e-7 + max(hard[n] * began[n] / q[n] ** 2 for n in q) * 3e-16
    assert prices == pytest.approx([np.mean(prices)] * 3, abs=close)
    assert not recwarn


def test_a_search_that_ends_well_does_not_warn(recwarn):
    """Two in five of these were said to have "stopped before converging"."""
    g = np.random.default_rng(1)
    for _ in range(40):
        current = dict(zip("abc", g.uniform(0.7, 0.99, 3)))
        fails = (1.0 - math.prod(current.values())) * 10 ** g.uniform(-6, 0)
        rbd = _chain("abc")
        rbd.cost_based_allocation(
            1.0 - fails,
            current,
            feasibility=dict(zip("abc", g.uniform(0, 0.9, 3))),
        )
        assert rbd.res.success
    assert not recwarn


def test_a_part_that_cannot_matter_is_left_as_it_is():
    """``c`` is on one of two ways on from ``a``: it was improved to 0.998,
    at no cost beside theirs."""
    edges = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
    rbd = RBD(edges + [("a", "c"), ("c", "t")])
    new = rbd.cost_based_allocation(1.0 - 1e-6, dict.fromkeys("abc", 0.9))
    assert new == pytest.approx({"a": 0.999, "b": 0.999, "c": 0.9}, rel=1e-9)
    assert new["c"] == 0.9


@pytest.mark.parametrize("past", [-1e-3, -1e-9, 0.0, 1e-9, 1e-3])
def test_a_part_as_it_starts_to_be_worth_its_price(past, recwarn):
    """Two in series, to where what the better one asks for its first bit is
    what the other asks for its last, and either side of it."""

    def price(r, began):
        return 0.5 * (r - began) / (1.0 - r) + math.log(
            0.5 * (1.0 - began) * r / (1.0 - r) ** 2
        )

    began = {"a": 0.99, "b": 0.9999}
    rbd = _chain("ab")
    at = brentq(
        lambda r: price(r, began["a"]) - price(began["b"], began["b"]),
        began["a"],
        1.0 - 1e-9,
        xtol=1e-16,
    )
    target = at * began["b"] * (1.0 + past * (1.0 - at * began["b"]))
    new = rbd.cost_based_allocation(target, began)
    assert new["a"] * new["b"] == pytest.approx(target, rel=1e-12)
    assert (new["b"] > began["b"]) == (past > 0.0)
    if past > 0.0:
        prices = [price(new[name], began[name]) for name in "ab"]
        assert prices[0] == pytest.approx(prices[1], rel=1e-9)
    assert rbd.res.success
    assert not recwarn


@pytest.mark.parametrize("fail", [1e-1, 1e-4, 1e-8])
def test_the_cheapest_wherever_the_solver_stops(fail, monkeypatch, recwarn):
    """Newton's method goes the rest of the way, from its first step."""
    from repyability.rbd import _least_cost

    rbd, began = _pumps_and_valve(), {"p1": 0.8, "p2": 0.7, "v": 0.85}
    whole = rbd.cost_based_allocation(1.0 - fail, began)
    real = _least_cost.minimize

    def one_step(*args, **options):
        return real(*args, **{**options, "options": {"maxiter": 1}})

    monkeypatch.setattr(_least_cost, "minimize", one_step)
    new = rbd.cost_based_allocation(1.0 - fail, began)
    assert new == pytest.approx(whole, rel=1e-12)
    assert not recwarn


def _lines(number, length):
    """``number`` lines beside each other, each of ``length`` parts."""
    parts = [[(i, j) for j in range(length)] for i in range(number)]
    edges = [
        edge
        for line in parts
        for edge in [("s", line[0]), *zip(line, line[1:]), (line[-1], "t")]
    ]
    return RBD(edges), parts


def test_one_line_improved_can_cost_less_than_some_for_each():
    """Two lines of two parts that work one time in ten. One of them does
    all of it: 4.3103, where both at 0.2265 cost 4.3409."""
    rbd, _ = _lines(2, 2)
    new = rbd.cost_based_allocation(0.1, dict.fromkeys(rbd.nodes, 0.1))
    better = math.sqrt(1.0 - 0.9 / 0.99)
    assert sorted(new.values()) == pytest.approx([0.1, 0.1, better, better])
    assert sorted(new.values())[:2] == [0.1, 0.1]  # left as they are
    cost = 2.0 + 2.0 * _mettas_cost(better, 0.1, 1.0, 0.5)
    assert math.exp(rbd.res.fun) == pytest.approx(cost, rel=1e-9)


@pytest.mark.parametrize(
    "number, seed",
    [(3, 2), (3, 20), (3, 28), (3, 91), (3, 158), (3, 189), (5, 34), (5, 53)],
)
def test_the_cheapest_of_the_lines_to_improve(number, seed):
    """Lines of two parts that seldom work, against a search from every
    choice of the lines to improve, with the system's reliability written
    out. One search stops short of the cheapest in each of these: where the
    costs curve little, or where no small change is cheaper and only where
    it set out from tells that others may be; of five lines, so does a
    second."""
    g = np.random.default_rng(seed)
    began = g.uniform(0.05, 0.3) * g.uniform(0.9, 1.1, (number, 2))
    ease = np.full((number, 2), g.uniform(0.1, 0.9))

    def cost(r):
        costs = _mettas_cost(r.reshape(number, 2), began, 1.0, ease)
        return np.log(costs.sum())

    def works(r):
        return 1.0 - np.prod(1.0 - np.prod(r.reshape(number, 2), axis=1))

    target = works(began) + (1.0 - works(began)) * g.uniform(0.05, 0.7)
    found = []
    for lines in itertools.product([False, True], repeat=number):
        better = np.array(lines)[:, None] * (1.0 - began)
        if not any(lines) or works(began + 0.999 * better) < target:
            continue
        some = brentq(lambda s: works(began + s * better) - target, 0, 0.999)
        least = minimize(
            cost,
            (began + some * better).ravel(),
            method="SLSQP",
            bounds=[(low, 1.0 - 1e-6) for low in began.ravel()],
            constraints=[{"type": "ineq", "fun": lambda r: works(r) - target}],
            options={"ftol": 1e-12, "maxiter": 500},
        )
        if works(least.x) > target - 1e-9:
            found.append(least.fun)
    rbd, lines = _lines(number, 2)
    names = [part for line in lines for part in line]
    rbd.cost_based_allocation(
        target,
        dict(zip(names, began.ravel())),
        feasibility=dict(zip(names, ease.ravel())),
    )
    assert rbd.res.fun <= min(found) + 1e-6
