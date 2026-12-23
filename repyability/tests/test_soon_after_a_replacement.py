"""The hours after a planned replacement, when a unit's chance of being down
falls from that of a replacement under way to that of a new unit, many times
smaller, and bends within far less than a step of the solvers' grids: against
a chain of the unit's states followed exactly (``accuracy.systems``), or, for
a unit replaced at an age, its states' delay equations (``accuracy.by_age``),
whose every time is exponential or made of exponential stages, and against
sums worked out here for a fixed repair, which neither has."""

import numpy as np
import pytest
import surpyval as surv
from scipy import stats

from repyability import NodeState, RepairableRBD
from repyability.tests.accuracy.by_age import ByAge
from repyability.tests.accuracy.systems import Stages, System, Unit


def stages(k: int, mean: float) -> Stages:
    return Stages(((1.0, k, k / mean),))


LIFE = stages(3, 1000.0)
#: Soon after a replacement, in hours: far less than a grid's step, about a
#: step, and many.
SOON = np.array([0, 1, 2, 5, 20, 60, 250, 1000, 5000]) / 16

KINDS = {
    "block, in no time": Unit(LIFE, stages(1, 0.5), replaced=(200 * 16, None)),
    "block, in a short time": Unit(
        LIFE, stages(2, 5.0), replaced=(700 * 16, stages(1, 0.5))
    ),
    "block, in a long time": Unit(
        LIFE, stages(2, 0.05), replaced=(700 * 16, stages(3, 40.0))
    ),
    "at given times": Unit(
        LIFE, stages(1, 0.3), replaced=((160 * 16, 900 * 16), stages(2, 1.0))
    ),
    "at given times, in no time": Unit(
        LIFE, stages(2, 0.1), replaced=((900 * 16, 1000 * 16), None)
    ),
    "on condition": Unit(
        LIFE, stages(1, 0.5), on_condition=(300 * 16, 700 * 16, stages(1, 2.0))
    ),
    "on condition, in no time": Unit(
        LIFE, stages(2, 5.0), on_condition=(100 * 16, 450 * 16, None)
    ),
    "on condition, rarely inspected": Unit(
        LIFE, stages(1, 0.5), on_condition=(4000 * 16, 200 * 16, 6 * 16)
    ),
}


@pytest.mark.parametrize("unit", KINDS.values(), ids=KINDS)
def test_the_hours_after_a_replacement(unit):
    system = System({"c": unit}, [("s", "c"), ("c", "t")], step=1 / 16)
    every = (unit.replaced or unit.on_condition)[0]
    after = every if isinstance(every, tuple) else every * np.array([1, 2, 9])
    steps = np.unique(np.add.outer(after, (SOON * 16).astype(int)))
    at = system.chain().follow(
        steps, system.step, system.schedule(int(steps[-1]))
    )
    rbd, t = system.rbd(), steps / 16
    down = at.probability(lambda states: states[0][0] != "up")
    assert rbd.point_unavailability(t) == pytest.approx(down, rel=2e-4)
    events = rbd.expected_events(t)
    for ours, count in (
        (events.node_failures, "failures"),
        (events.node_preventive, "preventive"),
        (events.node_downtime, "downtime"),
    ):
        right = at.count(("c", count))
        assert ours["c"] == pytest.approx(right, rel=2e-5, abs=1e-15)


@pytest.mark.parametrize("limit", [40.0, 300.0])
@pytest.mark.parametrize("repair", [0.01, 5.0, 400.0])
@pytest.mark.parametrize("every", [1000.0, 3000.0, 9000.0])
def test_the_first_inspection_of_a_unit_rarely_inspected(every, repair, limit):
    """Repaired in a fixed time: up at the inspection and past the age
    ``limit``, it is replaced. The unit there is the first or, put into
    service ``u`` after it, the ``j``-th after it, after ``j`` lives (stages
    enough for them all) and ``j`` repairs."""
    k, rate = 3, 3 / 1000.0
    life = stats.gamma(k, scale=1 / rate)
    x, w = np.polynomial.legendre.leggauss(400)
    replaced, failures = life.sf(every), 0.0
    for j in range(1, 40):
        lives = stats.gamma(j * k, scale=1 / rate)
        failures += lives.cdf(every - (j - 1) * repair)
        half = 0.5 * max(every - limit - j * repair, 0.0)
        since = half * (1.0 + x)  # the j-th failure, but for the repairs
        up = life.sf(every - j * repair - since)
        replaced += half * np.sum(w * lives.pdf(since) * up)
    rbd = RepairableRBD(
        [("s", "c"), ("c", "t")],
        {
            "c": {
                "reliability": surv.Gamma.from_params([k, rate]),
                "repairability": surv.ExactEventTime.from_params(repair),
                "preventive": {
                    "policy": "condition",
                    "interval": every,
                    "threshold": 1 - life.sf(limit + every) / life.sf(limit),
                    "duration": surv.ExactEventTime.from_params(2.0),
                },
            }
        },
    )
    events = rbd.expected_events([every, every + 1e-6])
    assert events.node_preventive["c"][0] == 0.0
    assert events.node_preventive["c"][1] == pytest.approx(replaced, rel=1e-5)
    assert events.node_failures["c"][0] == pytest.approx(failures, rel=1e-6)


BY_AGE = {
    # (The second of these is where 0.559% down was given as 0.776%.)
    "in no time": ByAge(stages(4, 1000.0), stages(1, 0.3), 400.0),
    "in a short time": ByAge(LIFE, stages(2, 5.0), 600.0, time=stages(1, 3.0)),
    "in a shorter time than a repair": ByAge(
        stages(2, 1000.0), stages(1, 40.0), 250.0, time=stages(2, 0.05)
    ),
    "in a long time": ByAge(LIFE, stages(1, 0.5), 500.0, time=stages(1, 70.0)),
    "from an age, in no time": ByAge(
        LIFE, stages(2, 0.1), 900.0, parts=1, whole=3
    ),
    "from an age, in a short time": ByAge(
        stages(1, 1000.0), stages(2, 2.0), 700.0, stages(1, 0.4), 1, 2
    ),
}


@pytest.mark.parametrize("unit", BY_AGE.values(), ids=BY_AGE)
def test_the_hours_after_a_unit_comes_to_its_age(unit):
    """Within the accuracy standard's 0.1% from the instant it does, the
    first time and the later ones: by then units that failed before have
    come to their ages too, one after another, and more fail."""
    rbd = RepairableRBD([("s", "c"), ("c", "t")], {"c": unit.spec()})
    state = {"c": NodeState(age=unit.age)} if unit.age else None
    visits = unit.at * np.array([1, 2, 3, 6]) - unit.age
    t = np.unique(np.add.outer(visits, SOON[SOON < 0.5 * unit.at]))
    down, _ = unit.values(t)
    ours = rbd.point_unavailability(t, state=state)
    assert ours == pytest.approx(down, rel=1e-3)
    # (A count leaves out what falls at the time itself.)
    t = t[~np.isin(t, visits)]
    events = rbd.expected_events(t, state=state)
    for ours, count in (
        (events.node_failures, "failures"),
        (events.node_preventive, "preventive"),
        (events.node_downtime, "downtime"),
    ):
        right = unit.values(t)[1][count]
        assert ours["c"] == pytest.approx(right, rel=2e-5)
