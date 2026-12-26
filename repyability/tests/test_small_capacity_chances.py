"""A small chance of carrying little is worked out as itself: over a mission,
at a time, in the long run and with no repairs, against closed forms."""

import numpy as np
import pytest
import surpyval as surv

from repyability import (
    BetaFactor,
    CCFGroup,
    DemandSchedule,
    NonRepairableRBD,
    RepairableRBD,
)

FAILS, MENDED = 1e-6, 0.5
PAIR = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
CARRIES = {"a": 50.0, "b": 50.0}


def close(right, rel):
    """``right``, to so much of itself alone, however small it is."""
    return pytest.approx(right, rel=rel, abs=0.0)


def exponential(rate):
    return surv.Exponential.from_params([rate])


def unit(rate=FAILS):
    return {
        "reliability": exponential(rate),
        "repairability": exponential(MENDED),
    }


def pair(**options):
    return RepairableRBD(
        PAIR, {"a": unit(), "b": unit()}, capacity=CARRIES, **options
    )


def share_down(t):
    """The chance that one unit is down at ``t``."""
    total = FAILS + MENDED
    return FAILS / total * -np.expm1(-total * t)


def both_down(t):
    """The expected time in ``[0, t)`` that two units are down together."""
    x, w = np.polynomial.legendre.leggauss(60)
    return t / 2 * w @ share_down(t / 2 * (x + 1)) ** 2


@pytest.mark.parametrize("t", [0.01, 0.4, 5.0, 60.0])
def test_both_down_over_a_mission(t):
    capacity = pair().mission_capacity(t)
    assert capacity.levels.tolist() == [0.0, 50.0, 100.0]
    assert capacity.probabilities[0] * t == close(both_down(t), rel=1e-9)
    late = pair().delivery(DemandSchedule([0.0], [40.0]), t)
    assert late.shortfall == close(40.0 * both_down(t), rel=1e-9)
    assert late.time_short == close(both_down(t), rel=1e-9)


def test_both_down_at_a_time_and_in_the_long_run():
    capacity = pair().point_capacity([0.01, 3.0])
    assert capacity.probabilities[0] == close(
        share_down(np.array([0.01, 3.0])) ** 2, rel=1e-12
    )
    ever = pair().capacity_distribution()
    assert ever.probabilities[0] == close(
        (FAILS / (FAILS + MENDED)) ** 2, rel=1e-12
    )


def test_in_a_nested_diagram_beside_a_repair_crew():
    rare = 1e-13
    inner = RepairableRBD([("s", "x"), ("x", "t")], {"x": unit(rare)})
    outer = RepairableRBD(
        [("s", "inner"), ("inner", "a"), ("inner", "b")]
        + [("a", "t"), ("b", "t")],
        {"inner": inner, "a": unit(rare), "b": unit(rare)},
        repair_crews=1,
        capacity={"inner": 80.0, "a": 50.0, "b": 50.0},
    )
    down = rare / (rare + MENDED) * -np.expm1(-(rare + MENDED) * 2.0)
    capacity = outer.point_capacity(2.0)
    assert capacity.probabilities[0] == close(down, rel=1e-9)
    ever = outer.capacity_distribution()
    assert ever.probabilities[0] == close(rare / MENDED, rel=1e-9)


def test_beside_a_group_with_a_shared_cause():
    rare = 1e-13
    rbd = RepairableRBD(
        [("s", "v"), ("v", "a"), ("v", "b"), ("a", "t"), ("b", "t")],
        {"v": unit(rare), "a": unit(rare), "b": unit(rare)},
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(1e-6, basis="rate"))],
        capacity={"v": 80.0, "a": 50.0, "b": 50.0},
    )
    # (The group fails both at once a millionth as often as the valve fails.)
    down = rare / (rare + MENDED) * -np.expm1(-(rare + MENDED) * 2.0)
    capacity = rbd.point_capacity(2.0)
    assert capacity.probabilities[0] == close(down, rel=1e-5)
    ever = rbd.capacity_distribution()
    assert ever.probabilities[0] == close(rare / MENDED, rel=1e-5)


def test_with_no_repairs():
    lives = {node: exponential(1e-9) for node in "ab"}
    rbd = NonRepairableRBD(PAIR, lives, capacity=CARRIES)
    capacity = rbd.capacity_distribution(2.0)
    fails = -np.expm1(-2e-9)
    assert capacity.probabilities[0] == close(fails**2, rel=1e-12)
    group = CCFGroup(["a", "b"], BetaFactor(0.25))
    shared = NonRepairableRBD(
        PAIR, lives, capacity=CARRIES, ccf_groups=[group]
    )
    capacity = shared.capacity_distribution(2.0)
    assert capacity.probabilities[0] == close(
        0.25 * fails + (0.75 * fails) ** 2, rel=1e-8
    )
