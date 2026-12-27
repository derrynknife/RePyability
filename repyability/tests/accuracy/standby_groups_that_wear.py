"""Standby groups of units whose lives and repairs are of any shape: pairs
whose spare ages and whose switch may fail, and groups of three.

Each right answer follows every state of the group (``chain.Chain``), its
rules those of ``parts.Group``."""

import numpy as np

from repyability.tests.accuracy.parts import Diagram, Group
from repyability.tests.accuracy.repairable import a_life, a_time, drawn_times
from repyability.tests.accuracy.shared import compared
from repyability.tests.accuracy.standard import drawn
from repyability.tests.accuracy.system_results import first_failure

HOW = "each state of the units followed"


@drawn(HOW)
def groups_of_units_that_wear(rng):
    """A pair, one needed, whose switch may fail, or three units of which one
    or two are, cold or warm, with a crew each or one between them."""
    units = int(rng.integers(2, 4))
    mean = 1000 * np.exp(rng.uniform(-1, 1))
    most = 3 if units == 2 else 2
    life = a_life(rng, mean, most, one=True)
    while life.at_once:  # (Refused of any but a pair.)
        life = a_life(rng, mean, most, one=True)
    group = Group(
        "group",
        life,
        a_time(rng, mean * 10 ** rng.uniform(-3, 0), most, one=True),
        units,
        int(rng.integers(1, units)),
        0.0 if rng.random() < 0.4 else float(rng.uniform(0.05, 1)),
        float(rng.uniform(0.5, 1)) if rng.random() < 0.6 else 1.0,
        1 if rng.random() < 0.5 else None,
    )
    diagram = Diagram(
        [group],
        [("s", "group"), ("group", "t")],
        step=1 / 64,
        options={} if group.crews is None else {"repair_crews": 1},
    )
    times = drawn_times(rng, 20 * mean, diagram.step)
    yield from compared(diagram, times)
    yield from first_failure(diagram, times, area=False)
