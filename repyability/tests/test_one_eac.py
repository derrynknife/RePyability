"""One definition of the equivalent annual cost of age replacement
(``maintenance._options.cycle_eac``), which a part alone
(``NonRepairable``) and a diagram's component (``node_eac``) both take,
against Fox's closed form for an exponential life."""

import math

import pytest
import surpyval as surv

from repyability import NonRepairable, RepairableRBD
from repyability.maintenance._options import (
    cycle_eac,
    discounted_optimum,
    discounted_run_to_failure,
)
from repyability.rbd._discounted_long_run import node_eac

LAMBDA, RATE, AGE = 1e-3, 2e-4, 700.0
CP, CU = 30.0, 200.0
E = surv.Exponential.from_params([LAMBDA])


def fox(age: float) -> float:
    """``(cu l M + cp exp(-(l + r) T)) / M``, ``M = (1 - exp(-(l + r) T))
    / (l + r)``: an exponential life replaced at ``T``, discounted."""
    both = LAMBDA + RATE
    kept = math.exp(-both * age)
    length = (1.0 - kept) / both
    return (CU * LAMBDA * length + CP * kept) / length


def test_the_one_eac_is_fox_s():
    part = NonRepairable(E)
    assert cycle_eac(
        part, AGE, RATE, failure_cost=CU, planned_cost=CP
    ) == pytest.approx(fox(AGE), rel=1e-9)


def test_a_part_alone_and_a_component_take_the_one_eac():
    rbd = RepairableRBD(
        [("s", "u"), ("u", "t")],
        {
            "u": {
                "reliability": E,
                "repairability": "instant",
                "repair_cost": CU,
                "preventive": {"interval": AGE, "cost": CP},
            }
        },
    )
    part = rbd.components["u"]
    assert node_eac(rbd, "u", RATE) == cycle_eac(
        part, AGE, RATE, failure_cost=CU, planned_cost=CP
    )
    best, eac = discounted_optimum(part, RATE, CP, CU)
    if math.isinf(best):
        assert eac == discounted_run_to_failure(part, RATE, CU)
    else:
        assert eac == pytest.approx(
            cycle_eac(part, best, RATE, failure_cost=CU, planned_cost=CP),
            rel=1e-12,
        )
    assert discounted_run_to_failure(part, RATE, CU) == cycle_eac(
        part, math.inf, RATE, failure_cost=CU
    )


def test_downtime_and_work_that_takes_time_lengthen_the_cycle():
    part = NonRepairable(E)
    down, repair, planned = 5.0, 12.0, 4.0
    both = LAMBDA + RATE
    kept = math.exp(-both * AGE)
    length = (1.0 - kept) / both
    failed = LAMBDA * length
    expected = (
        failed * (CU + down * repair) + kept * (CP + down * planned)
    ) / (length + failed * repair + kept * planned)
    assert cycle_eac(
        part,
        AGE,
        RATE,
        failure_cost=CU,
        planned_cost=CP,
        downtime=down,
        repair=repair,
        planned=planned,
    ) == pytest.approx(expected, rel=1e-9)


# -- units dead on arrival ----------------------------------------------------

DEAD = 0.3
DEAD_E = surv.Exponential.from_params([LAMBDA], f0=DEAD)


def dead_fox(age: float) -> float:
    """``fox`` where a share ``DEAD`` of new units fails at once: a cycle's
    failures are ``DEAD`` at its start and ``l M`` after it, ``M`` and the
    chance of reaching ``age`` those of the units that start."""
    both = LAMBDA + RATE
    kept = (1.0 - DEAD) * math.exp(-both * age)
    length = (1.0 - DEAD - kept) / both
    return (CU * (DEAD + LAMBDA * length) + CP * kept) / length


def test_units_dead_on_arrival_are_failures_of_the_eac():
    part = NonRepairable(DEAD_E, planned_cost=CP, unplanned_cost=CU)
    value = part.age_replacement_value(AGE, discount_rate=RATE)
    assert value.eac == pytest.approx(dead_fox(AGE), rel=1e-9)
    assert discounted_run_to_failure(part, RATE, CU) == pytest.approx(
        CU * (LAMBDA + RATE * DEAD) / (1.0 - DEAD), rel=1e-9
    )
    rbd = RepairableRBD(
        [("s", "u"), ("u", "t")],
        {
            "u": {
                "reliability": DEAD_E,
                "repairability": "instant",
                "repair_cost": CU,
                "preventive": {"interval": AGE, "cost": CP},
            }
        },
    )
    assert node_eac(rbd, "u", RATE) == pytest.approx(value.eac, rel=1e-14)


def test_the_discounted_optimum_with_units_dead_on_arrival():
    # As the rate falls to 0 it comes to the undiscounted optimum, whose
    # rate always had them.
    part = NonRepairable(
        surv.Weibull.from_params([1000.0, 2.5], f0=DEAD),
        planned_cost=1.0,
        unplanned_cost=5.0,
    )
    plain = part.optimal_replacement_policy()
    slow = part.optimal_replacement_policy(discount_rate=1e-10)
    assert slow.eac == pytest.approx(plain.cost_rate, rel=1e-6)
    assert slow.interval == pytest.approx(plain.interval, rel=1e-3)
    # Each replacement is followed at once by f0 / (1 - f0) failures on
    # average: the same units priced in, but for the first one's own, at 0.
    more = 5.0 * DEAD / (1.0 - DEAD)
    priced_in = NonRepairable(
        surv.Weibull.from_params([1000.0, 2.5]),
        planned_cost=1.0 + more,
        unplanned_cost=5.0 + more,
    )
    policy = part.optimal_replacement_policy(discount_rate=4e-4)
    same = priced_in.optimal_replacement_policy(discount_rate=4e-4)
    assert policy.eac == pytest.approx(same.eac + 4e-4 * more, rel=1e-9)
    assert policy.interval == pytest.approx(same.interval, rel=1e-5)
    assert policy.eac == pytest.approx(0.0072134353, rel=1e-7)


def test_a_tested_component_s_eac_with_units_dead_on_arrival():
    # Found at the first test after the failure, one dead on arrival at
    # the first: the chance that test k finds it, and each value a
    # geometric sum over the tests.
    every, per_test, down = 300.0, 4.0, 0.5
    rbd = RepairableRBD(
        [("s", "u"), ("u", "t")],
        {
            "u": {
                "reliability": DEAD_E,
                "repairability": "instant",
                "repair_cost": CU,
                "downtime_cost": down,
                "inspection": {"interval": every, "cost": per_test},
            }
        },
    )
    alive, d = math.exp(-LAMBDA * every), math.exp(-RATE * every)
    start = 1.0 - DEAD
    later = d * (d * alive) / (1.0 - d * alive)  # tests 2, 3, ...
    tests = d + start * later
    found = d * (1.0 - start * alive) + start * (1.0 - alive) * later
    failure = DEAD + start * LAMBDA / (LAMBDA + RATE)
    cycle = per_test * tests + CU * found + down * (failure - found) / RATE
    assert node_eac(rbd, "u", RATE) == pytest.approx(
        RATE * cycle / (1.0 - found), rel=1e-9
    )
