"""A ``MarkovComponent`` in a ``RepairableRBD``, against the matrix
exponential and linear equations in 150 digits (``chains.States``)."""

import math

import numpy as np
import surpyval as surv
from scipy.linalg import expm

from repyability import MarkovComponent, NodeState, RepairableRBD
from repyability.tests.accuracy.chains import (
    DIGITS,
    HOW,
    States,
    floats,
    shares_at,
)
from repyability.tests.accuracy.digits import mpmath
from repyability.tests.accuracy.shared import on_order_of
from repyability.tests.accuracy.spares import a_fleet_of, used
from repyability.tests.accuracy.standard import Answer, drawn

SAID = "RepairableRBD."


def a_node(rng) -> States:
    """A node of two to five states that all reach each other, some of them
    up and some down, starting in the first."""
    size = int(rng.integers(2, 6))
    scale = 10 ** rng.uniform(-4, 1)
    rates = {
        (i, (i + 1) % size): scale * 10 ** rng.uniform(-3, 0)
        for i in range(size)
    }
    for i in range(size):
        for j in range(size):
            if j not in (i, (i + 1) % size) and rng.random() < 0.3:
                rates[i, j] = scale * 10 ** rng.uniform(-3, 0)
    works = int(rng.integers(1, size))
    level = [float(rng.integers(1, 100)) * (i < works) for i in range(size)]
    return States(rates, level, [1.0] + [0.0] * (size - 1))


def alone(node: States, **prices) -> RepairableRBD:
    """The diagram of the node by itself."""
    component = MarkovComponent(
        range(node.size), node.rates, capacity=dict(enumerate(node.level))
    )
    return RepairableRBD(
        [("s", "node"), ("node", "t")],
        {"node": {"reliability": component, **prices}},
    )


def placed(node: States, state: int) -> States:
    """The node, in ``state`` at 0."""
    start = [float(i == state) for i in range(node.size)]
    return States(node.rates, node.level, start)


@drawn(HOW)
def from_the_state_it_is_in(rng):
    """A node of states alone, from one of them: down, failing, carrying,
    costing and first failing, at a time and over a window."""
    node = a_node(rng)
    prices = {"repair_cost": 40.0, "downtime_cost": 7.0}
    diagram = alone(node, **prices)
    state = int(rng.integers(node.size))
    now = {"node": NodeState(state=state)}
    slowest, fastest = min(node.rates.values()), max(node.rates.values())
    times = [
        10 ** rng.uniform(-3, 0) / fastest,
        10 ** rng.uniform(-1, 1) / slowest,
    ]
    window = 10 ** rng.uniform(-2, 1) / slowest
    with mpmath.workdps(DIGITS):
        node = placed(node, state)
        at = [node.followed(time)[0] for time in times]
        failed = [i for i in range(node.size) if i not in node.up]
        first = [node.followed(time, ends=failed)[0] for time in times]
        spent = node.followed(window)[1]
        levels = sorted(set(node.level))
        carried = list(node.by_level(at[-1]).values())
        right = {
            "point_unavailability": floats(map(node.failed, at)),
            "failure_frequency": floats(map(node.failures, at)),
            "first_failure_sf": floats(map(node.working, first)),
        }
        failures, down = map(float, (node.failures(spent), node.failed(spent)))
    for name, values in right.items():
        yield Answer(
            SAID + name,
            lambda name=name: getattr(diagram, name)(times, state=now),
            values,
        )
    yield Answer(
        SAID + "point_capacity probabilities",
        lambda: shares_at(
            levels, diagram.point_capacity(times[-1], state=now)
        ),
        carried,
    )
    yield Answer(
        SAID + "mission_unavailability",
        lambda: diagram.mission_unavailability(window, state=now),
        down / window,
    )
    yield Answer(
        SAID + "expected_failures",
        lambda: diagram.expected_failures(window, state=now),
        failures,
    )
    yield Answer(
        SAID + "expected_cost mean",
        lambda: diagram.expected_cost(window, state=now).mean,
        np.float64(40.0 * failures + 7.0 * down),
    )


@drawn(HOW + "; the pump beside it, a closed form")
def for_ever(rng):
    """What a node of states costs for ever, discounted, from new, as a
    steady cost, beside a pump of a constant failure rate replaced at an
    age, whose schedule is what is chosen."""
    node = a_node(rng)
    slowest = min(node.rates.values())
    killed = slowest * 10 ** rng.uniform(-3, 1)
    each, down = rng.uniform(1, 100, 2)
    fails, age = slowest * 10 ** rng.uniform(-1, 1), 1 / slowest
    component = MarkovComponent(
        range(node.size), node.rates, capacity=dict(enumerate(node.level))
    )
    diagram = RepairableRBD(
        [("s", "node"), ("node", "pump"), ("pump", "t")],
        {
            "node": {
                "reliability": component,
                "repair_cost": each,
                "downtime_cost": down,
            },
            "pump": {
                "reliability": surv.Exponential.from_params([fails]),
                "repairability": "instant",
                "replace_cost": 50.0,
                "preventive": {"interval": age, "cost": 2.0},
            },
        },
    )
    with mpmath.workdps(DIGITS):
        spent = node.for_ever(killed)
        own = float(
            killed * (each * node.failures(spent) + down * node.failed(spent))
        )
    # The pump's age starts again at each failure and replacement: a cycle
    # ends in a replacement with a chance of kept, discounted.
    kept = math.exp(-(fails + killed) * age)
    lasts = -math.expm1(-(fails + killed) * age) / (fails + killed)
    yield Answer(
        SAID + "optimal_replacement_intervals objective_value",
        lambda: diagram.optimal_replacement_intervals(
            objective="eac", discount_rate=killed, allowed=[age]
        ).objective_value,
        own + 50.0 * fails + 2.0 * kept / lasts,
    )


def numbered(node: States, begin, time: float, most: int) -> np.ndarray:
    """The chances of 0, 1, ... failures of the node by ``time`` from the
    chances ``begin`` of its states, by the matrix exponential of the chain
    whose states say how many there have been, up to ``most``."""
    size = node.size
    rates = np.zeros((size * (most + 1),) * 2)
    for (i, j), rate in node.rates.items():
        fails = i in node.up and j not in node.up
        for so_far in range(most + 1):
            here = so_far * size + i
            there = min(so_far + fails, most) * size + j
            rates[here, there] += rate
            rates[here, here] -= rate
    start = np.zeros(len(rates))
    start[:size] = begin
    return (start @ expm(rates * time)).reshape(-1, size).sum(axis=1)


@drawn("the matrix exponential of its states and the number used so far")
def spares_of_states(rng):
    """The spares that a fleet's nodes of states use by a time, each failure
    one; and those used in a lead time, at a random time in the long run and
    before a demand, with the stock that they come to."""
    node, most = a_node(rng), 24
    diagram = alone(node)
    with mpmath.workdps(DIGITS):
        steady = floats(node.settled())
    failing = np.zeros((node.size, node.size))
    for (i, j), rate in node.rates.items():
        if i in node.up and j not in node.up:
            failing[i, j] = rate
    often = float((steady @ failing).sum())
    time = 10 ** rng.uniform(-1.5, 0.6) / often
    fleet = int(rng.choice([1, 2, 5]))
    # (To far past what is asked for, as a fleet's are sums of these.)
    chances = numbered(node, node.start, time, 2 * most)
    if chances[most:].sum() < 1e-9:
        yield from used(
            "of states ",
            lambda: diagram.spares_demand(time, fleet=fleet)["node"],
            a_fleet_of(fleet, chances),
            float(rng.uniform(0.5, 0.999)),
        )
    random = numbered(node, steady, time, most)
    after = numbered(node, steady @ failing / often, time, most)
    if max(random[-1], after[-1]) > 1e-9:
        return
    target = float(rng.uniform(0.5, 0.99))
    ask = on_order_of(
        lambda: diagram.spares_stock(time, fill_rate=target)["node"]
    )
    for field, right in (
        ("on_order", random),
        ("on_order_at_demand", after),
    ):
        seen = np.flatnonzero(right > 1e-9)
        yield Answer(
            SAID + "spares_stock " + field,
            lambda field=field, seen=seen: getattr(ask(), field)[seen],
            right[seen],
        )
    if time * often < 0.5:
        # One unit with a stock of s waits only with s + 1 on order.
        by = [met(after, stock) for stock in range(most - 2)]
        right = next(s for s, share in enumerate(by) if share >= target)
        yield Answer(SAID + "spares_stock stock", lambda: ask().stock, right)
        yield Answer(
            SAID + "spares_stock fill_rate",
            lambda: ask().fill_rate,
            by[right],
        )


def met(after: np.ndarray, stock: int) -> float:
    """The share of one unit's demands met from a shelf of ``stock``, as
    ``SparesStock`` says it: a demand finds the numbers on order of
    ``after`` up to the stock, the unit waiting with more, and is met with
    fewer than the stock."""
    return float(after[:stock].sum() / after[: stock + 1].sum())


@drawn(HOW)
def lives_of_states(rng):
    """A unit whose life is a chain of states, each with a capacity, some of
    them left for a better one, until it fails; and is then repaired, in a
    time of a constant rate, to start again: how long it carries each."""
    works = int(rng.integers(2, 5))
    scale = 10 ** rng.uniform(-4, 1)
    rates = {
        (i, i + 1): scale * 10 ** rng.uniform(-2, 0) for i in range(works)
    }
    for i in range(works):
        for j in range(works + 1):
            if j not in (i, i + 1) and rng.random() < 0.3:
                rates[i, j] = scale * 10 ** rng.uniform(-2, 0)
    level = [float(rng.integers(1, 100)) for _ in range(works)] + [0.0]
    first = [1.0] + [0.0] * works
    life = MarkovComponent(
        range(works + 1), rates, capacity=dict(enumerate(level))
    )
    with mpmath.workdps(DIGITS):
        node = States(rates, level, first)
        lasts = float(sum(node.before_failure()))
        mended = 1 / (lasts * 10 ** rng.uniform(-4, 0))
        node = States({**rates, (works, 0): mended}, level, first)
        times = [lasts * 10 ** rng.uniform(-2, 0), lasts * rng.uniform(1, 9)]
        at = [
            list(node.by_level(node.followed(time)[0]).values())
            for time in times
        ]
        window = lasts * 10 ** rng.uniform(-1, 1)
        spent = list(node.by_level(node.followed(window)[1]).values())
        steady = list(node.by_level(node.settled()).values())
    diagram = RepairableRBD(
        [("s", "unit"), ("unit", "t")],
        {
            "unit": {
                "reliability": life,
                "repairability": surv.Exponential.from_params([mended]),
            }
        },
    )
    levels = sorted(set(level))
    yield Answer(
        SAID + "capacity_distribution probabilities",
        lambda: shares_at(levels, diagram.capacity_distribution()),
        steady,
    )
    for time, right in zip(times, at):
        yield Answer(
            SAID + "point_capacity probabilities",
            lambda time=time: shares_at(levels, diagram.point_capacity(time)),
            right,
        )
    yield Answer(
        SAID + "mission_capacity probabilities",
        lambda: shares_at(levels, diagram.mission_capacity(window)),
        np.array(spent) / window,
    )
