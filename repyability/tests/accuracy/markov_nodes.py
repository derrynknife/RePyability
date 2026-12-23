"""A ``MarkovComponent`` in a ``RepairableRBD``, against the matrix
exponential and linear equations in 150 digits (``chains.States``)."""

import mpmath
import numpy as np

from repyability import MarkovComponent, NodeState, RepairableRBD
from repyability.tests.accuracy.chains import (
    DIGITS,
    HOW,
    States,
    floats,
    shares_at,
)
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
