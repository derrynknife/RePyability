"""Elements of a ``Network`` that can be at several levels: a road at half
its capacity, a pump that wears before it fails.

What a network delivers is checked on drawn networks of links and nodes at
several levels against every state of them, each state's flow the least of
every cut listed, in exact arithmetic; on a published network against its
published distribution; over time against closed forms, the chain of every
element's states by its matrix exponential, and a ``RepairableRBD``'s
capacity analysis of the same series-parallel system; the simulation,
seeded, within four standard errors.
"""

import itertools
import json
import math
from fractions import Fraction

import numpy as np
import pytest
import surpyval as surv
from scipy.linalg import expm

from repyability import (
    DegradingNode,
    MarkovComponent,
    Network,
    NonRepairableRBD,
    RepairableRBD,
    StandbyModel,
    network,
)
from repyability.rbd.routes import EXACT, NUMERICAL, REFUSED, SIMULATED

E = surv.Exponential.from_params
W = surv.Weibull.from_params

BRIDGE = {
    "a": ("s", "x"),
    "b": ("s", "y"),
    "c": ("x", "y"),
    "d": ("x", "t"),
    "e": ("y", "t"),
}


# -- the right answers --------------------------------------------------------


def least_cut(links, directed, carries, ends=("s", "t")) -> float:
    """The most that can flow between the ``ends`` with each element
    carrying up to ``carries[name]``: the least of every cut listed. Each
    node is two places, what comes in and what goes out, each on the
    source's side or the target's; a cut's total is what the elements carry
    from the one side to the other (a node not in ``carries`` any
    amount)."""
    nodes = sorted({n for pair in links.values() for n in pair})
    best = math.inf
    for sides in itertools.product((True, False), repeat=2 * len(nodes)):
        into = dict(zip(nodes, sides))
        out = dict(zip(nodes, sides[len(nodes) :]))  # noqa: E203
        if not into[ends[0]] or out[ends[1]]:
            continue
        total = 0
        for node in nodes:
            if into[node] and not out[node]:
                total += carries.get(node, math.inf)
        for name, (u, v) in links.items():
            if out[u] and not into[v]:
                total += carries[name]
            if out[v] and not into[u] and not directed:
                total += carries[name]
        best = min(best, total)
    return best


def counted(links, directed, elements) -> dict:
    """The flow's distribution: every state of the ``elements``, each
    ``{level: probability}``, its probability the product of theirs."""
    out: dict = {}
    for state in itertools.product(*(e.items() for e in elements.values())):
        chance = math.prod(p for _, p in state)
        if chance:
            carries = {n: level for n, (level, _) in zip(elements, state)}
            flow = float(least_cut(links, directed, carries))
            out[flow] = out.get(flow, 0) + chance
    return out


def drawn(rng):
    """A network of two to four nodes, some of which can fail and some of
    the others limited, of up to five links one way or both, its elements at
    one to three levels above 0 (or without a limit), as whole tenths or
    shares: each element's distribution in fractions, and the network's
    arguments."""
    nodes = ["s", "t", "x", "y"][: int(rng.integers(2, 5))]
    pairs = list(itertools.permutations(nodes, 2))
    links = {
        f"l{i}": pairs[rng.integers(len(pairs))]
        for i in range(int(rng.integers(len(nodes) - 1, 6)))
    }
    used = {n for pair in links.values() for n in pair}
    if not {"s", "t"} <= used:
        return drawn(rng)
    elements, capacity = {}, {}

    def element(name):
        failed = Fraction(int(rng.integers(0, 5)), 10)
        if rng.random() < 0.2:
            elements[name] = {0: failed, math.inf: 1 - failed}
            return float(failed)
        count = int(rng.integers(1, 4))
        levels = rng.choice([1, 2, 3, 4, 5, 7], count, replace=False)
        parts = [int(p) for p in rng.integers(1, 6, count)]
        shares = {
            int(level): Fraction(part, sum(parts))
            for level, part in zip(levels, parts)
        }
        elements[name] = {
            0: failed,
            **{level: (1 - failed) * p for level, p in shares.items()},
        }
        if rng.random() < 0.5:
            return {level: float(p) for level, p in elements[name].items()}
        capacity[name] = (
            next(iter(shares))
            if count == 1
            else {level: float(p) for level, p in shares.items()}
        )
        return float(failed)

    given = {name: (*pair, element(name)) for name, pair in links.items()}
    fails = {n: element(n) for n in sorted(used) if rng.random() < 0.5}
    for node in sorted(used - set(fails)):
        if rng.random() < 0.5:
            capacity[node] = float(rng.choice([2, 4, 6, math.inf]))
            elements[node] = {capacity[node]: Fraction(1)}
    options = {
        "nodes": fails,
        "directed": bool(rng.random() < 0.4),
        "capacity": capacity,
    }
    return links, elements, given, options


def close(distribution, exact: dict, tolerance: float) -> None:
    levels = sorted(level for level, p in exact.items() if p)
    assert distribution.levels.tolist() == levels
    assert distribution.probabilities == pytest.approx(
        [float(exact[level]) for level in levels], rel=tolerance, abs=0.0
    )


@pytest.mark.parametrize("first", range(0, 120, 10))
def test_the_distribution_is_every_state_counted(first):
    for seed in range(first, first + 10):
        links, elements, given, options = drawn(np.random.default_rng(seed))
        if math.prod(map(len, elements.values())) > 600:
            continue
        if all(math.inf in e for e in elements.values()):
            continue  # (No element limits the flow: it has no capacity.)
        net = Network(given, "s", "t", **options)
        exact = counted(links, options["directed"], elements)
        close(net.capacity_distribution(), exact, 1e-13)


def test_a_published_network():
    # The bridge of six arcs at up to four levels of S. Zhang, Y. Huang, G.
    # Bai and J. Tao, "A New Method for Reliability Evaluation of
    # Two-Terminal Multistate Networks in Terms of d-minimal cuts",
    # Proceedings of ESREL 2023, Figure 1 and Table 1; the distribution of
    # its flow from H. George-Williams, E. Patelli and M. Lee, "Reliability
    # & Performance Analysis of Multi-State Systems Based on Analytical Load
    # Flow Considerations", ESREL 2016, section 5.1.2, to four figures.
    net = Network(
        {
            "e1": ("s", 1, {0: 0.05, 1: 0.10, 2: 0.25, 3: 0.60}),
            "e2": (1, "t", {0: 0.10, 1: 0.30, 2: 0.60}),
            "e3": (2, 1, {0: 0.10, 1: 0.90}),
            "e4": (1, 2, {0: 0.10, 1: 0.90}),
            "e5": ("s", 2, {0: 0.10, 1: 0.90}),
            "e6": (2, "t", {0: 0.05, 1: 0.25, 2: 0.70}),
        },
        "s",
        "t",
        directed=True,
    )
    flow = net.capacity_distribution()
    assert flow.levels.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert flow.probabilities == pytest.approx(
        [0.0111, 0.1058, 0.2717, 0.4073, 0.2041], abs=5.1e-5
    )
    assert flow.meets(3) == pytest.approx(0.6114, abs=5e-5)
    assert flow.mean == pytest.approx(2.6875, abs=5e-5)


def test_the_flow_is_worked_out_from_few_states():
    # Ten links in a row of three levels each, 3 ** 10 = 59,049 states: once
    # one has failed nothing flows, and one at half leaves the others half.
    row = Network(
        {i: (i, i + 1, {2: 0.8, 1: 0.1, 0: 0.1}) for i in range(10)}, 0, 10
    )
    flow = row.capacity_distribution()
    assert row._capacity_tree.ends < 150
    exact = {
        2.0: Fraction(8, 10) ** 10,
        1.0: Fraction(9, 10) ** 10 - Fraction(8, 10) ** 10,
        0.0: 1 - Fraction(9, 10) ** 10,
    }
    close(flow, exact, 1e-13)


# -- the forms ----------------------------------------------------------------


def test_the_forms_of_a_levels_probabilities_agree():
    # What an element carries while it works is given with its probability of
    # having failed, or all of it in one.
    whole = Network(
        {"a": ("s", "x", {100: 0.7, 50: 0.2, 0: 0.1}), "b": ("x", "t", 0.2)},
        "s",
        "t",
        nodes={"x": {80: 0.95, 0: 0.05}},
    )
    apart = Network(
        {"a": ("s", "x", 0.1), "b": ("x", "t", 0.2)},
        "s",
        "t",
        nodes={"x": 0.05},
        capacity={"a": {50: 2 / 9, 100: 7 / 9}, "x": 80},
    )
    exact = {
        80.0: 0.7 * 0.95 * 0.8,
        50.0: 0.2 * 0.95 * 0.8,
        0.0: 1 - 0.9 * 0.95 * 0.8,
    }
    for net in (whole, apart):
        close(net.capacity_distribution(), exact, 1e-14)
        assert net.ff() == pytest.approx(exact[0.0], rel=1e-14)
    assert whole.capacity == {
        "a": pytest.approx({50.0: 2 / 9, 100.0: 7 / 9}),
        "x": {80.0: 1.0},
    }


def test_an_element_brings_the_levels_of_its_model():
    # A road that wears from 100 to 50 and then fails, a pump that is a
    # chain, and a pair of pipes drawn as a diagram, one after another.
    road = DegradingNode([(100, E([0.01])), (50, E([0.03]))])
    pump = MarkovComponent(
        ["new", "worn", "failed"],
        {("new", "worn"): 0.02, ("new", "failed"): 0.005, ("worn", "new"): 0.1}
        | {("worn", "failed"): 0.04},
        capacity={"new": 90, "worn": 40, "failed": 0},
    )
    pipes = NonRepairableRBD(
        [("i", "p"), ("i", "q"), ("p", "o"), ("q", "o")],
        {"p": E([0.004]), "q": road},
        capacity={"p": 30},
    )
    x = 17.0
    fresh = math.exp(-0.01 * x)
    worn = 0.01 / 0.02 * (math.exp(-0.01 * x) - math.exp(-0.03 * x))
    moves = np.array(
        [[-0.025, 0.02, 0.005], [0.1, -0.14, 0.04], [0.0, 0.0, 0.0]]
    )
    of_pump = expm(moves * x)[0]
    p = math.exp(-0.004 * x)
    of_road = {100: fresh, 50: worn, 0: 1 - fresh - worn}
    elements = {
        "road": of_road,
        "pump": dict(zip((90, 40, 0), of_pump)),
        "pipes": {
            level + has: q * chance
            for has, chance in ((30, p), (0, 1 - p))
            for level, q in of_road.items()
        },
    }
    links = {"road": ("s", "x"), "pump": ("x", "y"), "pipes": ("y", "t")}
    models = {"road": road, "pump": pump, "pipes": pipes}
    net = Network(
        {n: (u, v, models[n]) for n, (u, v) in links.items()}, "s", "t"
    )
    exact = counted(links, False, elements)
    close(net.capacity_distribution(x), exact, 1e-13)
    # A capacity given stands in place of the model's levels.
    limited = Network(
        {n: (u, v, models[n]) for n, (u, v) in links.items()},
        "s",
        "t",
        capacity={"road": 70, "pipes": math.inf},
    )
    elements["road"] = {70: 1 - of_road[0], 0: of_road[0]}
    elements["pipes"] = {
        math.inf: 1 - elements["pipes"][0],
        0: elements["pipes"][0],
    }
    exact = counted(links, False, elements)
    close(limited.capacity_distribution(x), exact, 1e-13)
    # The network's reliability does not depend on what is carried.
    assert limited.sf(x) == net.sf(x)


def test_a_node_limits_what_passes_through_it():
    # Two roads of 60 into a town that lets 80 through, and one of 100 out;
    # worn, it lets through 30. Its links work both ways.
    links = {"n": ("s", "x"), "m": ("s", "x"), "o": ("x", "t")}
    net = Network(
        {name: (*pair, 0.1) for name, pair in links.items()},
        "s",
        "t",
        nodes={"x": 0.02},
        capacity={"n": 60, "m": 60, "o": 100, "x": {80: 0.75, 30: 0.25}},
    )
    each = 0.9**2 * 0.98
    exact = {
        80.0: 0.9 * 0.75 * each,
        60.0: 2 * 0.1 * 0.9 * 0.9 * 0.98 * 0.75,
        30.0: 0.99 * 0.9 * 0.98 * 0.25,
        0.0: 1 - 0.99 * 0.9 * 0.98,
    }
    close(net.capacity_distribution(), exact, 1e-14)
    # One that never fails has several with a probability of failing of 0.
    sure = Network(
        {"a": ("s", "x", 0.0), "b": ("x", "t", 0.0)},
        "s",
        "t",
        nodes={"x": 0.0},
        capacity={"x": {25: 0.5, 45: 0.5}, "s": 40},
    )
    close(sure.capacity_distribution(), {25.0: 0.5, 40.0: 0.5}, 1e-15)


def test_an_element_held_working_keeps_its_levels_in_proportion():
    net = Network(
        {"a": ("s", "t", {5: 0.6, 2: 0.3, 0: 0.1}), "b": ("s", "t", 0.2)},
        "s",
        "t",
        capacity={"b": 4},
    )
    held = net.capacity_distribution(working_nodes=["a"])
    exact = {9.0: 1.6 / 3, 6.0: 0.8 / 3, 5.0: 0.4 / 3, 2.0: 0.2 / 3}
    close(held, exact, 1e-14)
    held = net.capacity_distribution(broken_nodes=["a"])
    close(held, {0.0: 0.2, 4.0: 0.8}, 1e-15)


# -- repaired elements --------------------------------------------------------


def repaired(unit=1.0):
    """The bridge of repaired elements: two roads that wear, a pump that is
    a chain, and two links that work or have failed. Each element as the
    network takes it, and as its chain: its states' levels and its moves,
    from the first state."""

    def rate(each):
        return E([each / unit])

    wears = {
        "reliability": DegradingNode([(100, rate(0.02)), (50, rate(0.05))]),
        "repairability": rate(0.4),
    }
    pump = MarkovComponent(
        ["new", "worn", "failed"],
        {
            ("new", "worn"): 0.03 / unit,
            ("new", "failed"): 0.01 / unit,
            ("worn", "new"): 0.2 / unit,
            ("worn", "failed"): 0.06 / unit,
            ("failed", "new"): 0.5 / unit,
        },
        capacity={"new": 80, "worn": 30, "failed": 0},
    )
    plain = {"reliability": rate(0.03), "repairability": rate(0.25)}
    models = {"a": wears, "b": pump, "c": plain, "d": plain, "e": wears}
    net = Network(
        {n: (u, v, models[n]) for n, (u, v) in BRIDGE.items()},
        "s",
        "t",
        capacity={"c": 40, "d": {60: 0.25, 90: 0.75}},
    )
    worn = {(0, 1): 0.02, (1, 2): 0.05, (2, 0): 0.4}
    moves = {(0, 1): 0.03, (0, 2): 0.01, (1, 0): 0.2, (1, 2): 0.06}
    chains = {
        "a": ((100, 50, 0), worn),
        "b": ((80, 30, 0), {**moves, (2, 0): 0.5}),
        "c": ((40, 0), {(0, 1): 0.03, (1, 0): 0.25}),
        "d": ((1, 0), {(0, 1): 0.03, (1, 0): 0.25}),
        "e": ((100, 50, 0), worn),
    }
    return net, chains


def generator(chain) -> np.ndarray:
    levels, moves = chain
    rates = np.zeros((len(levels), len(levels)))
    for (i, j), rate in moves.items():
        rates[i, j] = rate
    return rates - np.diag(rates.sum(axis=1))


def by_states(chains, chances) -> dict:
    """The flow's distribution from the ``chances`` of every joint state of
    the bridge's elements, ``d`` at 60 or 90 while it works."""
    out: dict = {}
    states = itertools.product(*(levels for levels, _ in chains.values()))
    for state, chance in zip(states, chances):
        carries = dict(zip(chains, state))
        for level, share in ((60, 0.25), (90, 0.75)):
            now = {**carries, "d": carries["d"] * level}
            flow = float(least_cut(BRIDGE, False, now))
            out[flow] = out.get(flow, 0.0) + share * chance
    return out


def joint(rows) -> np.ndarray:
    """The chance of every joint state of independent elements."""
    return np.array([math.prod(p) for p in itertools.product(*rows)])


def test_over_time_each_element_is_its_chain():
    net, chains = repaired()
    x = np.array([0.5, 8.0, 60.0])
    at = net.point_capacity(x)
    for j, t in enumerate(x):
        rows = [expm(generator(chain) * t)[0] for chain in chains.values()]
        exact = by_states(chains, joint(rows))
        assert at.levels.tolist() == sorted(exact)
        assert at.probabilities[:, j] == pytest.approx(
            [exact[level] for level in at.levels.tolist()], rel=1e-6
        )
    one = net.point_capacity(8.0)
    assert one.probabilities == pytest.approx(at.probabilities[:, 1], rel=1e-6)
    assert at.meets(1) == pytest.approx(net.point_availability(x), rel=1e-12)
    # New, every element is at its best (the stages' shares to rounding).
    new = net.point_capacity(0.0)
    assert new.levels[-2:].tolist() == [160.0, 180.0]
    assert new.probabilities[-2:] == pytest.approx([0.25, 0.75], rel=1e-14)
    assert new.probabilities[:-2].sum() < 1e-16


def test_in_the_long_run_each_element_is_its_chain():
    net, chains = repaired()
    rows = [expm(generator(chain) * 1e5)[0] for chain in chains.values()]
    close(net.capacity_distribution(), by_states(chains, joint(rows)), 1e-9)


def test_repaired_elements_held_at_their_levels():
    net, chains = repaired()
    hold = {"working_nodes": ["a"], "broken_nodes": ["b"]}
    for t, found in (
        (8.0, net.point_capacity(8.0, **hold)),
        (1e5, net.capacity_distribution(**hold)),
    ):
        rows = {n: expm(generator(c) * t)[0] for n, c in chains.items()}
        rows["a"] = np.append(rows["a"][:2] / rows["a"][:2].sum(), 0.0)
        rows["b"] = np.array([0.0, 0.0, 1.0])
        close(found, by_states(chains, joint(rows.values())), 1e-6)
    # Over a window each is held throughout: with every other failed, the
    # demand is met while the one held is at that level.
    road = {
        "reliability": DegradingNode([(100, E([0.02])), (50, E([0.05]))]),
        "repairability": E([0.4]),
    }
    alone = Network({"a": ("s", "t", road)}, "s", "t")
    held = alone.mission_capacity(20.0, working_nodes=["a"])
    x = (np.arange(4000) + 0.5) * 0.005
    fresh, worn = expm(generator(chains["a"])[None] * x[:, None, None])[
        :, 0, :2
    ].T
    mean = float(np.mean(fresh / (fresh + worn)))
    close(held, {100.0: mean, 50.0: 1 - mean}, 1e-6)


def test_over_a_window_it_is_the_mean_of_the_chain():
    net, chains = repaired()
    sizes = [len(levels) for levels, _ in chains.values()]
    whole = sum(
        np.kron(
            np.kron(np.eye(math.prod(sizes[:i])), generator(chain)),
            np.eye(math.prod(sizes[i + 1 :])),  # noqa: E203
        )
        for i, chain in enumerate(chains.values())
    )
    n = len(whole)
    # The integral of the exponential, beside it (Van Loan, 1978).
    beside = np.block([[whole, np.eye(n)], [np.zeros((n, 2 * n))]])
    t = np.array([3.0, 40.0])
    over = net.mission_capacity(t)
    for j, end in enumerate(t):
        mean = expm(beside * end)[0, n:] / end
        exact = by_states(chains, mean)
        assert over.levels.tolist() == sorted(exact)
        assert over.probabilities[:, j] == pytest.approx(
            [exact[level] for level in over.levels.tolist()], rel=1e-6
        )


def test_a_series_parallel_network_is_its_diagram():
    # Stages and repairs with no closed form, beside a chain.
    road = {
        "reliability": DegradingNode([(100, W([40, 2])), (50, W([25, 1.5]))]),
        "repairability": W([3, 1.2]),
    }
    _, pump, _, plain, _ = repaired()[0].models.values()
    specs = {"road": road, "pump": pump, "out": plain}
    net = Network(
        {
            "road": ("s", "x", road),
            "pump": ("s", "x", pump),
            "out": ("x", "t", plain),
        },
        "s",
        "t",
        capacity={"out": 120},
    )
    rbd = RepairableRBD(
        [("in", "road"), ("in", "pump"), ("road", "out"), ("pump", "out")]
        + [("out", "end")],
        specs,
        capacity={"out": 120},
    )
    x = np.array([5.0, 60.0])
    for ours, theirs in (
        (net.capacity_distribution(), rbd.capacity_distribution()),
        (net.point_capacity(x), rbd.point_capacity(x)),
        (net.mission_capacity(x), rbd.mission_capacity(x)),
        (net.to_rbd().point_capacity(x), rbd.point_capacity(x)),
    ):
        assert ours.levels.tolist() == theirs.levels.tolist()
        assert ours.probabilities == pytest.approx(
            theirs.probabilities, rel=1e-9
        )


def test_a_life_that_is_not_repaired_beside_repaired_ones():
    # A road that wears out for good, in front of a pump that is repaired.
    pump = repaired()[0].models["b"]
    road = DegradingNode([(100, E([0.01])), (50, E([0.03]))])
    net = Network(
        {"road": ("s", "x", road), "pump": ("x", "t", pump)}, "s", "t"
    )
    x = 25.0
    fresh = math.exp(-0.01 * x)
    worn = 0.5 * (math.exp(-0.01 * x) - math.exp(-0.03 * x))
    _, chains = repaired()
    new, half, _ = expm(generator(chains["b"]) * x)[0]
    exact = {
        80.0: fresh * new,
        50.0: worn * new,
        30.0: (fresh + worn) * half,
        0.0: 1 - (fresh + worn) * (new + half),
    }
    close(net.point_capacity(x), exact, 1e-13)
    with pytest.raises(NotImplementedError, match="no long run"):
        net.capacity_distribution()
    with pytest.raises(NotImplementedError, match=r"importance\(demand, x\)"):
        net.capacity_importance(50)
    of_road = net.capacity_importance(50, x)["road", 0.0]
    assert of_road == pytest.approx(new, rel=1e-7)
    assert net.analysis_routes()["capacity_distribution"].route == REFUSED


def test_a_stage_over_at_once():
    # One road in five is worn from the day it opens, and at each repair:
    # at 0 it is at 50 with probability 0.2, and in the long run its time in
    # the first stage is 80 on average, in the second 40, in repair 2.
    road = {
        "reliability": DegradingNode(
            [(100, E([0.01], f0=0.2)), (50, E([0.025]))]
        ),
        "repairability": E([0.5]),
    }
    net = Network({"road": ("s", "t", road)}, "s", "t")
    close(net.point_capacity(0.0), {100.0: 0.8, 50.0: 0.2}, 1e-12)
    exact = {100.0: 80 / 122, 50.0: 40 / 122, 0.0: 2 / 122}
    close(net.capacity_distribution(), exact, 1e-9)


def test_states_that_carry_the_same_are_one_level():
    # Two of the states carry 0.3, one of them to rounding, as a chain and
    # as a life of stages, repaired and not.
    carries = 0.3, 0.1 + 0.2, 0.1
    moves = {(0, 1): 0.2, (1, 2): 0.03, (2, 3): 0.05}
    mended = {**moves, (3, 0): 0.4}
    capacity = dict(enumerate((*carries, 0.0)))
    chain, restored = (
        MarkovComponent(range(4), rates, capacity=capacity)
        for rates in (moves, mended)
    )
    stages = DegradingNode(
        [(level, E([rate])) for level, rate in zip(carries, moves.values())]
    )

    def check(found, rates, t):
        first, second, worn, failed = expm(generator((capacity, rates)) * t)[0]
        exact = {0.3: first + second, 0.1: worn, 0.0: failed}
        close(found, exact, 1e-7)

    for model in (chain, stages):
        net = Network({"a": ("s", "t", model)}, "s", "t")
        check(net.capacity_distribution(20.0), moves, 20.0)
    spec = {"reliability": stages, "repairability": E([0.4])}
    for model in (restored, spec):
        net = Network({"a": ("s", "t", model)}, "s", "t")
        check(net.point_capacity(20.0), mended, 20.0)
        check(net.capacity_distribution(), mended, 1e5)
    # So does the simulation, state by state.
    net = Network({"a": ("s", "t", restored)}, "s", "t")
    played = net.availability(30.0, mc_samples=20, seed=2)
    assert set(played.capacity_time) <= {0.0, 0.1, 0.3}
    assert played.demand == 0.3


def test_the_unit_of_time_does_not_matter():
    base, _ = repaired()
    for unit in (1e-6, 1e6):
        scaled, _ = repaired(unit)
        for name, t in (("point_capacity", 9.0), ("mission_capacity", 9.0)):
            ours = getattr(scaled, name)(t * unit)
            theirs = getattr(base, name)(t)
            assert ours.levels.tolist() == theirs.levels.tolist()
            assert ours.probabilities == pytest.approx(
                theirs.probabilities, rel=1e-8
            )


# -- the connection -----------------------------------------------------------


def test_the_connection_of_links_that_wear_is_simulated():
    # Whether the terminals are joined does not depend on what the links
    # carry: the bridge, and a network that can be drawn as a diagram, give
    # what they do with lives that have no levels.
    stages = [(100, E([0.02])), (50, E([0.05]))]
    pump = repaired()[0].models["b"]
    plain = MarkovComponent(
        pump.states, pump.rates, up=pump.up, start=pump.start
    )
    ways = {"a": ("s", "x"), "b": ("s", "x"), "d": ("x", "t")}
    for links in (BRIDGE, ways):
        nets = []
        for life, chain in (
            (DegradingNode(stages), pump),
            (StandbyModel([model for _, model in stages]), plain),
        ):
            spec = {"reliability": life, "repairability": E([0.4])}
            nets.append(
                Network(
                    {
                        name: (*pair, chain if name == "b" else spec)
                        for name, pair in links.items()
                    },
                    "s",
                    "t",
                )
            )
        levelled, without = nets
        found, other = (n.availability(100.0, 500, seed=3) for n in nets)
        assert found.system_failures == other.system_failures
        assert found.system_failures == pytest.approx(
            500 * levelled.expected_failures(100.0), rel=0.1
        )
        assert found.mean_availability == pytest.approx(
            levelled.mission_availability(100.0), rel=1e-9
        )
        t = np.array([5.0, 50.0])
        assert levelled.point_availability(t) == pytest.approx(
            without.point_availability(t), rel=1e-8
        )
        options = {"method": "simulate", "mc_samples": 400, "seed": 5}
        first = levelled.first_failure_sf(t, t_simulation=50.0, **options)
        assert first == pytest.approx(
            without.first_failure_sf(t, t_simulation=50.0, **options)
        )
        assert levelled.analysis_routes()["availability"].route == SIMULATED


# -- the simulation of repaired elements --------------------------------------


def played(**options):
    """The bridge whose levels the simulation follows: the pump that is a
    chain, ``d`` at 60 or 90 while it works, and links that work or have
    failed."""
    models = repaired()[0].models
    links = {n: (*BRIDGE[n], models["c" if n in "ae" else n]) for n in BRIDGE}
    return Network(
        links,
        "s",
        "t",
        capacity={"a": 100, "c": 40, "d": {60: 0.25, 90: 0.75}, "e": 70},
        **options,
    )


def test_the_simulation_follows_the_states_of_a_chain():
    net, t, n = played(), 40.0, 2000
    exact = net.mission_capacity(t)
    result = net.availability(t, mc_samples=n, seed=6)
    # With every element at its best, by default: 90 by d and 70 by e.
    assert result.demand == 160.0
    # The share of the window at each level, whose spread between the
    # simulations is no more than one of all or nothing.
    assert set(result.capacity_time) <= set(exact.levels.tolist())
    for level, share in zip(exact.levels.tolist(), exact.probabilities):
        found = result.capacity_time.get(level, 0.0) / (n * t)
        assert abs(found - share) < 4 * math.sqrt(share * (1 - share) / n)
    error = np.std(result.delivered) / math.sqrt(n)
    fraction = exact.delivered_fraction(160.0)
    assert abs(result.sample_delivered_fraction - fraction) < 4 * error
    assert result.delivered_fraction == pytest.approx(fraction, rel=1e-6)


def test_the_simulation_is_the_drawn_diagram_s():
    # The same histories, and in each state the same levels.
    net = played(directed=True)
    ours, theirs = (
        which.availability(60.0, mc_samples=60, seed=2, demand=100)
        for which in (net, net.to_rbd())
    )
    assert ours.capacity_time == pytest.approx(theirs.capacity_time, rel=1e-12)
    np.testing.assert_allclose(ours.delivered, theirs.delivered, rtol=1e-12)
    np.testing.assert_array_equal(
        ours.capacity_timeline, theirs.capacity_timeline
    )
    np.testing.assert_allclose(ours.capacity, theirs.capacity, rtol=1e-12)


def test_the_simulation_follows_the_levels_that_elements_bring():
    # All of them chains, and no capacity given.
    pump = repaired()[0].models["b"]
    net = Network({"a": ("s", "t", pump), "b": ("s", "t", pump)}, "s", "t")
    result = net.availability(30.0, mc_samples=200, seed=1)
    assert result.demand == 160.0
    assert set(result.capacity_time) <= {0.0, 30.0, 60.0, 80.0, 110.0, 160.0}
    assert result.delivered_fraction == pytest.approx(
        net.mission_capacity(30.0).delivered_fraction(160), rel=1e-6
    )
    # A chain limited in the network carries that in every state it works
    # in.
    net = Network({"a": ("s", "t", pump)}, "s", "t", capacity={"a": 20})
    result = net.availability(30.0, mc_samples=50, seed=1)
    assert set(result.capacity_time) <= {0.0, 20.0}


def test_the_simulation_does_not_follow_a_life_s_stages():
    # It is then of the connection alone, unless what is delivered is asked
    # for.
    road = repaired()[0].models["a"]
    links = {"a": ("s", "t", road), "b": ("s", "t", road)}
    net = Network(links, "s", "t")
    assert net.availability(10.0, mc_samples=10, seed=1).capacity is None
    assert net.analysis_routes()["availability"].route == SIMULATED
    with pytest.raises(NotImplementedError, match="Give them a capacity"):
        net.availability(10.0, mc_samples=10, seed=1, demand=50)
    net = Network(links, "s", "t", capacity={"b": 60})
    with pytest.raises(NotImplementedError, match=r"\['a'\]") as refused:
        net.availability(10.0, mc_samples=10, seed=1)
    route = net.analysis_routes()["availability"]
    assert (route.route, route.reason) == (REFUSED, str(refused.value))
    net = Network(links, "s", "t", capacity={"a": 90, "b": 60})
    assert net.availability(10.0, mc_samples=10, seed=1).demand == 150.0


# -- the simulation of states -------------------------------------------------


def within_four_standard_errors(estimate, exact, samples):
    levels = exact.levels.tolist()
    assert set(estimate.levels.tolist()) <= set(levels)
    found = dict(zip(estimate.levels.tolist(), estimate.probabilities))
    for level, p in zip(levels, exact.probabilities):
        error = np.sqrt(p * (1 - p) / samples)
        assert np.all(np.abs(found.get(level, 0.0) - p) <= 4 * error), level
    assert np.sum(estimate.probabilities, axis=0) == pytest.approx(1.0)


def test_the_simulation_draws_each_elements_level():
    net, _ = repaired()
    x = np.array([4.0, 50.0])
    options = {"method": "simulate", "mc_samples": 20_000, "seed": 8}
    for name in ("point_capacity", "mission_capacity"):
        method = getattr(net, name)
        within_four_standard_errors(method(x, **options), method(x), 20_000)
    within_four_standard_errors(
        net.capacity_distribution(**options),
        net.capacity_distribution(),
        20_000,
    )


def test_the_simulation_of_drawn_networks():
    for seed in range(12):
        _, elements, given, options = drawn(np.random.default_rng(seed))
        if all(math.inf in e for e in elements.values()):
            continue
        net = Network(given, "s", "t", **options)
        estimate = net.capacity_distribution(
            method="simulate", mc_samples=5_000, seed=seed
        )
        within_four_standard_errors(
            estimate, net.capacity_distribution(), 5_000
        )


# -- the importance of a level ------------------------------------------------


@pytest.mark.parametrize("first", range(0, 40, 10))
def test_the_importance_of_a_level_by_its_definition(first):
    for seed in range(first, first + 10):
        links, elements, given, options = drawn(np.random.default_rng(seed))
        if math.prod(map(len, elements.values())) > 200:
            continue
        if all(math.inf in e for e in elements.values()):
            continue
        net = Network(given, "s", "t", **options)
        demand = 3
        found = net.capacity_importance(demand)
        keys = []
        for name, element in elements.items():
            levels = sorted(element)
            met = []
            for level in levels:
                held = {**elements, name: {level: Fraction(1)}}
                flow = counted(links, options["directed"], held)
                met.append(sum(p for at, p in flow.items() if at >= demand))
            for level, worse, better in zip(levels, met, met[1:]):
                keys.append((name, level))
                assert found[name, level] == pytest.approx(
                    float(better - worse), rel=1e-12, abs=1e-16
                )
        assert list(found) == keys


def test_the_importance_of_a_level_over_time():
    # A road that wears in front of a gate that works or has failed, and a
    # demand of 100: with the road at 100 the gate has to work.
    road = {
        "reliability": DegradingNode([(100, E([0.02])), (50, E([0.05]))]),
        "repairability": E([0.4]),
    }
    gate = {"reliability": E([0.01]), "repairability": E([0.5])}
    net = Network(
        {"road": ("s", "x", road), "gate": ("x", "t", gate)}, "s", "t"
    )

    def up(x):
        return 1 - 0.01 / 0.51 * -np.expm1(-0.51 * np.asarray(x))

    x = np.array([2.0, 30.0])
    chain = generator(
        ((100, 50, 0), {(0, 1): 0.02, (1, 2): 0.05, (2, 0): 0.4})
    )
    fresh = np.array([expm(chain * t)[0, 0] for t in x])
    found = net.capacity_importance(100, x)
    assert found["road", 0.0].tolist() == [0.0, 0.0]
    assert found["road", 50.0] == pytest.approx(up(x), rel=1e-12)
    assert found["gate", 0.0] == pytest.approx(fresh, rel=1e-7)
    one = net.capacity_importance(100, 30.0)
    assert one["gate", 0.0] == pytest.approx(fresh[1], rel=1e-7)
    # In the long run, 50 of 72.5 at full capacity.
    long_run = net.capacity_importance(100)
    assert long_run["road", 50.0] == pytest.approx(0.5 / 0.51, rel=1e-12)
    assert long_run["gate", 0.0] == pytest.approx(50 / 72.5, rel=1e-9)
    assert net.analysis_routes()["capacity_importance"].route == NUMERICAL


def test_a_small_importance_keeps_its_digits():
    # Behind a road that works but one time in 1e12, what a spare road adds
    # is 1e-12, whichever of meeting the demand and missing it is likely.
    for q in (Fraction(1, 10**12), 1 - Fraction(1, 10**12)):
        net = Network(
            {"a": ("s", "t", float(q)), "b": ("s", "t", 0.25)},
            "s",
            "t",
            capacity={"a": 10, "b": 10},
        )
        found = net.capacity_importance(10)
        assert found["b", 0.0] == pytest.approx(float(q), rel=1e-15)
    least = Network(
        {"a": ("s", "x", 1 - 1e-12), "b": ("x", "t", 0.25)},
        "s",
        "t",
        capacity={"a": 10, "b": 10},
    ).capacity_importance(10)
    assert least["b", 0.0] == pytest.approx(1 - (1 - 1e-12), rel=1e-15)


def test_the_importance_takes_a_demand():
    net = Network({"a": ("s", "t", {5: 0.9, 0: 0.1})}, "s", "t")
    for demand in (0, -1, math.inf, math.nan, "5", True):
        with pytest.raises(ValueError, match="demand must be a positive"):
            net.capacity_importance(demand)
    assert net.capacity_importance(5) == {("a", 0.0): 1.0}
    assert net.capacity_importance(6) == {("a", 0.0): 0.0}
    aging = Network({"a": ("s", "t", W([9, 2]))}, "s", "t", capacity={"a": 5})
    with pytest.raises(ValueError, match="x is required"):
        aging.capacity_importance(5)
    bare = Network({"a": ("s", "t", 0.1)}, "s", "t")
    with pytest.raises(ValueError, match="capacity={link: amount}"):
        bare.capacity_importance(5)


# -- refusals and checks ------------------------------------------------------


@pytest.mark.parametrize(
    "model, capacity, match",
    [
        ({5: 0.5, 0: 0.4}, None, "Link 'a': the probabilities of its levels"),
        ({-5: 0.5, 0: 0.5}, None, "Link 'a': a level must be 0"),
        ({5: 1.5, 0: -0.5}, None, "Link 'a': the probability of level 5"),
        ({5: 0.9, 0: 0.1}, {"a": 4}, "'a' is given the probability of each"),
        (0.1, {"a": {}}, "levels of link 'a' are empty"),
        (0.1, {"a": {5: 0.5}}, "levels of link 'a' must add up to 1"),
        (0.1, {"a": {0: 0.5, 5: 0.5}}, "level of link 'a' must be positive"),
        (0.1, {"x": {0: 1.0}}, "level of node 'x' must be positive"),
        (0.1, {"x": -3}, "capacity of node 'x' must be positive"),
        (0.1, {"s": {3: 1.0}}, "'s' in capacity is a node that cannot fail"),
        (0.1, {"z": {3: 1.0}}, "'z' in capacity is neither a link nor a node"),
    ],
)
def test_levels_are_checked(model, capacity, match):
    links = {"a": ("s", "x", model), "b": ("x", "t", 0.1)}
    with pytest.raises(ValueError, match=match):
        Network(links, "s", "t", nodes={"x": 0.02}, capacity=capacity)


def test_an_element_that_never_works_carries_nothing():
    links = {"a": ("s", "t", {5: 0.0, 0: 1.0}), "b": ("s", "t", 0.25)}
    net = Network(links, "s", "t", capacity={"b": 3})
    assert net.capacity == {"b": 3.0}
    close(net.capacity_distribution(), {0.0: 0.25, 3.0: 0.75}, 1e-15)


def test_levels_take_two_terminals():
    links = {"a": ("s", "x", {5: 0.9, 0: 0.1}), "b": ("x", "t", 0.1)}
    with pytest.raises(NotImplementedError, match="two terminals"):
        Network(links, terminals="all")
    # A model that has levels of its own is a life there, and only what it
    # carries is refused.
    road = DegradingNode([(100, E([0.01])), (50, E([0.03]))])
    net = Network(
        {"a": ("s", "x", road), "b": ("x", "t", road)}, terminals="all"
    )
    assert net.sf(10.0) == pytest.approx(float(road.sf(10.0)) ** 2)
    with pytest.raises(NotImplementedError, match="two terminals"):
        net.capacity_distribution(10.0)
    assert net.analysis_routes()["capacity_distribution"].route == REFUSED


def test_what_is_not_followed_is_refused_with_the_way_round():
    road = DegradingNode([(100, E([0.01])), (50, E([0.03]))])
    tested = {
        "reliability": road,
        "repairability": E([0.5]),
        "inspection": {"interval": 100.0},
    }
    pipes = NonRepairableRBD(
        [("i", "p"), ("p", "o")], {"p": E([0.004])}, capacity={"p": 30}
    )
    drawn_life = {"reliability": pipes, "repairability": E([0.5])}
    for spec, match in (
        (tested, "Give it a capacity instead"),
        (drawn_life, "Give it a capacity"),
    ):
        links = {"a": ("s", "x", spec), "b": ("x", "t", 0.1)}
        net = Network(links, "s", "t", capacity={"b": 40})
        for name in ("capacity_distribution", "point_capacity"):
            with pytest.raises(NotImplementedError, match=match) as refused:
                getattr(net, name)(*([] if "dist" in name else [1.0]))
            route = net.analysis_routes()[name]
            assert (route.route, route.reason) == (REFUSED, str(refused.value))
    given = Network(
        {"a": ("s", "x", drawn_life), "b": ("x", "t", 0.1)},
        "s",
        "t",
        capacity={"a": 30, "b": 40},
    )
    up = 0.5 / 0.504
    exact = {30.0: 0.9 * up, 0.0: 1 - 0.9 * up}
    close(given.capacity_distribution(), exact, 1e-9)


def test_too_many_states_refuse(monkeypatch):
    monkeypatch.setattr(network, "MAX_CAPACITY_STATES", 8)
    links = {n: ("s", "t", {2: 0.5, 1: 0.3, 0: 0.2}) for n in "ab"}
    net = Network(links, "s", "t")
    with pytest.raises(NotImplementedError, match="more than 8 states"):
        net.capacity_distribution()
    with pytest.raises(NotImplementedError, match="more than 8 states"):
        net.capacity_importance(2)
    estimate = net.capacity_distribution(method="simulate", seed=1)
    assert estimate.mean == pytest.approx(2.6, rel=0.02)
    monkeypatch.setattr(network, "MAX_CAPACITY_STATES", 9)
    assert Network(links, "s", "t").capacity_distribution().mean == (
        pytest.approx(2.6, rel=1e-14)
    )


def test_the_routes_of_levels():
    net, _ = repaired()
    routes = net.analysis_routes()
    assert routes["capacity_distribution"].route == EXACT
    for name in ("point_capacity", "mission_capacity"):
        assert routes[name].route == NUMERICAL
    links = {"a": ("s", "t", {5: 0.9, 0: 0.1})}
    routes = Network(links, "s", "t").analysis_routes()
    assert routes["capacity_distribution"].route == EXACT
    assert routes["capacity_importance"].route == EXACT


# -- saving, levers, as a diagram ---------------------------------------------


def test_levels_are_saved_and_rebuilt():
    net, _ = repaired()
    again = Network.from_json(net.to_json())
    assert again.capacity == net.capacity
    a, b = again.point_capacity(9.0), net.point_capacity(9.0)
    assert a.levels.tolist() == b.levels.tolist()
    assert a.probabilities == pytest.approx(b.probabilities, rel=1e-12)
    links = {
        ("a", 1): ("s", "x", {5: 0.75, 2: 0.125, 0: 0.125}),
        "b": ("x", "t", 0.25),
    }
    fixed = Network(links, "s", "t", nodes={"x": {4: 0.5, 0: 0.5}})
    saved = json.loads(fixed.to_json())
    assert saved["capacity"] == [
        {"link": ["a", 1], "levels": [[2.0, 0.125 / 0.875], [5.0, 6 / 7]]},
        {"node": "x", "levels": [[4.0, 1.0]]},
    ]
    again = Network.from_dict(saved)
    assert again.capacity == fixed.capacity
    exact = fixed.capacity_distribution().probabilities.tolist()
    assert again.capacity_distribution().probabilities.tolist() == exact


def test_an_earlier_release_refuses_levels_it_would_misread():
    # It would take an element that brings its own levels to have no limit,
    # where others have one: the element is named with no capacity, which it
    # stops at.
    net, _ = repaired()
    entries = {e["link"]: e for e in net.to_dict()["capacity"]}
    assert {link for link, e in entries.items() if "capacity" not in e} == {
        *"abde"
    }
    assert entries["a"] == {"link": "a", "levels": None}
    # Without capacities there is nothing to misread.
    links = {name: (*BRIDGE[name], net.models[name]) for name in "ae"}
    links["c"] = ("x", "y", 0.1)
    assert "capacity" not in Network(links, "s", "t").to_dict()


def test_the_range_of_an_availability_with_a_chain():
    # What is drawn of one element leaves the chain as it is, and the chain
    # may itself be one of several.
    pump = repaired()[0].models["b"]
    faster = MarkovComponent(
        pump.states,
        {**pump.rates, ("failed", "new"): 5.0},
        capacity=pump.capacity,
    )
    line = {"reliability": E([0.03]), "repairability": E([0.25])}
    net = Network({"a": ("s", "x", line), "b": ("x", "t", pump)}, "s", "t")
    of_line, quicker = 0.25 / 0.28, 0.5 / 0.53
    for uncertain, right in (
        ({"a": {"repairability": [E([0.25]), E([0.5])]}}, (quicker, pump)),
        ({"b": [pump, faster]}, (of_line, faster)),
    ):
        found = net.mean_availability_uncertainty(
            uncertain, n_draws=20, seed=1
        )
        ends = min(found.samples), max(found.samples)
        assert ends == pytest.approx(
            [
                up * chain.mean_availability()
                for up, chain in ((of_line, pump), right)
            ],
            rel=1e-12,
        )


def test_the_levers_of_an_element_at_several_levels():
    net, _ = repaired()
    names = {(lever.key, lever.name) for lever in net.levers()}
    assert ("b", "rate:worn->failed") in names
    moved = net.with_levers({("b", "rate:worn->failed"): 0.12})
    assert moved.capacity == net.capacity
    assert moved.models["b"].rates["worn", "failed"] == 0.12
    slope = net.parameter_sensitivity()["b"]["rate:worn->failed"]
    # By a difference of the network rebuilt.
    up, down = (
        net.with_levers({("b", "rate:worn->failed"): v}).mean_availability()
        for v in (0.0601, 0.0599)
    )
    assert slope == pytest.approx((up - down) / 0.0002, rel=1e-4)
    # The probability of having failed, the other levels in proportion.
    links = {"a": ("s", "t", {5: 0.6, 2: 0.3, 0: 0.1})}
    fixed = Network(links, "s", "t").with_levers({("a", "p"): 0.4})
    close(fixed.capacity_distribution(), {5.0: 0.4, 2.0: 0.2, 0.0: 0.4}, 1e-14)


def test_the_diagram_carries_what_the_network_does():
    links = {
        "a": ("s", "x", {5: 0.6, 2: 0.3, 0: 0.1}),
        "b": ("s", "x", 0.2),
        "c": ("x", "t", 0.05),
    }
    net = Network(
        links,
        "s",
        "t",
        nodes={"x": 0.1, "t": 0.05},
        capacity={"b": 4, "x": {7: 0.9, 3: 0.1}},
    )
    rbd = net.to_rbd()
    ours, theirs = net.capacity_distribution(), rbd.capacity_distribution()
    assert ours.levels.tolist() == theirs.levels.tolist()
    assert ours.probabilities == pytest.approx(theirs.probabilities, rel=1e-13)
