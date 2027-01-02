"""``RepairableRBD.availability_kinds`` (UC-130 of
``repyability/maintenance/README.md``): the inherent, achieved and
operational availabilities of the system and of each component, with the up
and down times each is made of, against published cases, integrals and
formulas by hand, and what refuses them."""

import json
import math

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad

from repyability import (
    BetaFactor,
    CCFGroup,
    PerfectReliability,
    RepairableRBD,
)
from repyability.rbd import _availability_kinds, routes
from repyability.tests.catalogue import repairable_kinds

E = surv.Exponential.from_params
W = surv.Weibull.from_params
KINDS = ("inherent", "achieved", "operational")
ONE = [("s", "a"), ("a", "t")]
SERIES = [("s", "a"), ("a", "b"), ("b", "t")]
PARALLEL = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]


def fixed(time):
    return surv.ExactEventTime.from_params([time])


def of(item, name="availability"):
    """An item's three values of one name."""
    return [getattr(getattr(item, kind), name) for kind in KINDS]


# ---------------------------------------------------------------------------
# Against published cases and formulas by hand
# ---------------------------------------------------------------------------


def test_the_primer_s_worked_case():
    # DoD 3235.1-H, Test and Evaluation of System Reliability, Availability
    # and Maintainability: A Primer (3rd ed., 1982), Case Study 4-2 (pp.
    # 4-10 and 4-11): 50 hours of operation between failures, half an hour
    # to repair one, 10 hours of planned work in every 1,000 of operation
    # and 20 hours of delay before each repair, over 5,000 hours: 5000/5050
    # = 0.99, 5000/5100 = 0.98 and, with no standby time, 5000/7100 =
    # 0.704. A unit of an exponential life replaced at 50 ln 21 hours gets
    # there once in 1,000 hours of operation.
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": E([1 / 50]),
                "repairability": fixed(0.5),
                "repair_delay": 20.0,
                "preventive": {
                    "interval": 50 * math.log(21),
                    "duration": 10.0,
                },
            }
        },
    )
    kinds = rbd.availability_kinds()
    for item in (kinds.system, kinds.nodes["a"]):
        assert of(item) == pytest.approx(
            [5000 / 5050, 5000 / 5100, 5000 / 7100], rel=1e-9
        )
        # 100 failures, and 5 planned outages, in the 5,000 hours.
        assert of(item, "mean_up_time") == pytest.approx(
            [50.0, 5000 / 105, 5000 / 105], rel=1e-9
        )
        assert of(item, "mean_down_time") == pytest.approx(
            [0.5, 100 / 105, 2100 / 105], rel=1e-9
        )


def test_a_worn_unit_replaced_by_age_against_its_cycle():
    # Replaced at 500 hours of age in 4, or repaired at its failure in 10
    # after a delay of 24: its renewal cycle, by quadrature.
    life, age = W([1000.0, 2.5]), 500.0
    up = quad(lambda t: math.exp(-((t / 1000) ** 2.5)), 0, age)[0]
    fails, lasts = float(life.ff(age)), float(life.sf(age))
    down = [
        fails * 10.0,
        fails * 10.0 + lasts * 4.0,
        fails * 34.0 + lasts * 4.0,
    ]
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": life,
                "repairability": E([0.1]),
                "repair_delay": 24.0,
                "preventive": {"interval": age, "duration": 4.0},
            }
        },
    )
    unit = rbd.availability_kinds().nodes["a"]
    assert of(unit) == pytest.approx([up / (up + d) for d in down], rel=1e-9)
    assert of(unit, "unavailability") == pytest.approx(
        [d / (up + d) for d in down], rel=1e-9
    )
    # An outage a failure, or a failure and a replacement in turn.
    assert of(unit, "mean_up_time") == pytest.approx(
        [up / fails, up, up], rel=1e-9
    )
    assert of(unit, "mean_down_time") == pytest.approx(
        [10.0, down[1], down[2]], rel=1e-9
    )


@pytest.mark.parametrize("edges", [SERIES, PARALLEL])
def test_a_system_s_is_its_structure_over_its_components(edges):
    # a: down 2 of 102 hours, or 12 of 112 with its delay; b: 1 of 51, or 6
    # of 56. The system's failures are each one's times the chance the other
    # is up (series) or down (parallel).
    rbd = RepairableRBD(
        edges,
        {
            "a": {
                "reliability": E([0.01]),
                "repairability": E([0.5]),
                "repair_delay": E([0.1]),
            },
            "b": {
                "reliability": E([0.02]),
                "repairability": E([1.0]),
                "repair_delay": 5.0,
            },
        },
    )
    kinds = rbd.availability_kinds()
    a, b = [2 / 102, 2 / 102, 12 / 112], [1 / 51, 1 / 51, 6 / 56]
    assert of(kinds.nodes["a"], "unavailability") == pytest.approx(a, rel=1e-9)
    assert of(kinds.nodes["b"], "unavailability") == pytest.approx(b, rel=1e-9)
    for kind, x, y in zip(KINDS, a, b):
        if edges is SERIES:
            down, beside = 1 - (1 - x) * (1 - y), (1 - x, 1 - y)
        else:
            down, beside = x * y, (x, y)
        rate = 0.01 * (1 - x) * beside[1] + 0.02 * (1 - y) * beside[0]
        got = getattr(kinds.system, kind)
        assert got.unavailability == pytest.approx(down, rel=1e-9)
        assert got.mean_up_time == pytest.approx((1 - down) / rate, rel=1e-9)
        assert got.mean_down_time == pytest.approx(down / rate, rel=1e-9)


def test_a_wait_for_a_crew_counts_in_the_operational_alone():
    # Two alike units with one crew: a birth and death chain, 1 and then
    # 2 l / m and 2 l^2 / m^2.
    lam, mu = 0.01, 0.5
    weights = np.array([1.0, 2 * lam / mu, 2 * (lam / mu) ** 2])
    none, one_down, both = weights / weights.sum()
    unit = {"reliability": E([lam]), "repairability": E([mu])}
    rbd = RepairableRBD(PARALLEL, {"a": unit, "b": dict(unit)}, repair_crews=1)
    kinds = rbd.availability_kinds()
    apart = lam / (lam + mu)
    assert of(kinds.system, "unavailability") == pytest.approx(
        [apart**2, apart**2, both], rel=1e-9
    )
    up = none + one_down / 2
    assert of(kinds.nodes["a"]) == pytest.approx(
        [1 - apart, 1 - apart, up], rel=1e-9
    )
    assert kinds.nodes["a"].operational.mean_down_time == pytest.approx(
        (1 - up) / (lam * up), rel=1e-9
    )
    assert kinds.system.operational.mean_down_time == pytest.approx(1 / mu)


def test_a_hidden_failure_waits_for_its_test():
    # At 1 in 1,000 hours, tested every 100 in no time and repaired at once:
    # up (1 - e^-0.1) / 0.1 of the time as it is, and all of it were each
    # failure found as it happens; repaired in 10 hours, 1000 / 1010.
    unit = {
        "reliability": E([1e-3]),
        "repairability": "instant",
        "inspection": {"interval": 100.0},
    }
    kinds = RepairableRBD(ONE, {"a": unit}).availability_kinds()
    assert of(kinds.system) == pytest.approx(
        [1.0, 1.0, -math.expm1(-0.1) / 0.1], rel=1e-9
    )
    rbd = RepairableRBD(ONE, {"a": {**unit, "repairability": E([0.1])}})
    kinds = rbd.availability_kinds()
    assert of(kinds.system)[:2] == pytest.approx([1000 / 1010] * 2, rel=1e-9)
    assert kinds.system.operational.availability == rbd.mean_availability()


def test_a_shutdown_is_planned_work():
    # Off line for 20 hours in every 1,000, a unit that never fails is up
    # 0.98 of the time, but for the inherent kind.
    rbd = RepairableRBD(
        SERIES,
        {
            "a": {"reliability": E([1e-12]), "repairability": "instant"},
            "b": {"reliability": E([1e-12]), "repairability": "instant"},
        },
        shutdowns={"annual": {"period": 1000.0, "duration": 20.0}},
    )
    kinds = rbd.availability_kinds()
    for item in (kinds.system, kinds.nodes["a"]):
        assert of(item) == pytest.approx([1.0, 0.98, 0.98], rel=1e-6)
        assert of(item, "mean_down_time")[1:] == pytest.approx(
            [20.0, 20.0], rel=1e-6
        )
        assert of(item, "mean_up_time")[1:] == pytest.approx(
            [980.0, 980.0], rel=1e-6
        )


def test_a_nested_diagram_s_waits_are_left_out_too():
    unit = {
        "reliability": E([0.01]),
        "repairability": E([0.5]),
        "repair_delay": 10.0,
        "preventive": {"interval": 50.0, "duration": 3.0},
    }
    inner = RepairableRBD(PARALLEL, {"a": unit, "b": dict(unit)})
    outer = RepairableRBD([("in", "x"), ("x", "out")], {"x": inner})
    kinds, alone = outer.availability_kinds(), inner.availability_kinds()
    for name in ("unavailability", "mean_up_time", "mean_down_time"):
        for item in (kinds.system, kinds.nodes["x"]):
            assert of(item, name) == pytest.approx(
                of(alone.system, name), rel=1e-9
            )
    q = [unit for unit in of(alone.nodes["a"], "unavailability")]
    assert len(set(q)) == 3
    assert of(alone.system, "unavailability") == pytest.approx(
        [v**2 for v in q], rel=1e-9
    )


def test_an_upgraded_diagram_s_are_those_once_upgraded():
    unit = {
        "reliability": E([0.01]),
        "repairability": E([0.5]),
        "repair_delay": 10.0,
    }
    later = {"at": 250.0, "reliability": E([0.002])}
    rbd = RepairableRBD(ONE, {"a": {**unit, "upgrade": later}})
    assert of(rbd.availability_kinds().system) == pytest.approx(
        [500 / 502, 500 / 502, 500 / 512], rel=1e-9
    )


@pytest.mark.parametrize("unit", [1e-6, 1e6])
def test_no_value_depends_on_the_unit_of_time(unit):
    def built(scale):
        spec = {
            "reliability": W([1000.0 * scale, 2.5]),
            "repairability": E([0.1 / scale]),
            "repair_delay": 24.0 * scale,
            "preventive": {
                "interval": 500.0 * scale,
                "duration": 4.0 * scale,
            },
        }
        return RepairableRBD(ONE, {"a": spec}).availability_kinds().system

    ours, theirs = built(1.0), built(unit)
    assert of(theirs) == pytest.approx(of(ours), rel=1e-9)
    assert of(theirs, "mean_down_time") == pytest.approx(
        [v * unit for v in of(ours, "mean_down_time")], rel=1e-9
    )


# ---------------------------------------------------------------------------
# Every kind of diagram
# ---------------------------------------------------------------------------


def test_the_parts_of_every_exact_diagram_s_agree():
    seen = 0
    for name, rbd in repairable_kinds().items():
        if _availability_kinds.route(rbd).route != routes.EXACT:
            continue
        kinds = rbd.availability_kinds()
        availability = rbd.node_availability()
        assert set(kinds.nodes) == set(availability), name
        for node, item in kinds.nodes.items():
            assert item.operational.availability == availability[node], name
        system = kinds.system.operational
        assert system.availability == rbd.mean_availability(), name
        assert system.unavailability == rbd.mean_unavailability(), name
        for item in (kinds.system, *kinds.nodes.values()):
            inherent, achieved, operational = of(item)
            assert inherent >= achieved - 1e-12, name
            assert achieved >= operational - 1e-12, name
            for kind in KINDS:
                times = getattr(item, kind)
                up, down = times.mean_up_time, times.mean_down_time
                assert times.availability == pytest.approx(
                    1.0 - times.unavailability, rel=1e-9
                ), name
                if math.isfinite(up):
                    assert down / (up + down) == pytest.approx(
                        times.unavailability, rel=1e-6
                    ), name
        seen += 1
    assert seen > 30


def test_a_unit_that_stops_failing_has_no_outages():
    # Half the units put in never fail, so in the long run one is in for
    # good; a junction is no component.
    rbd = RepairableRBD(
        SERIES,
        {
            "a": {
                "reliability": E([0.01], lfp_p=0.5),
                "repairability": E([0.5]),
            },
            "b": PerfectReliability,
        },
    )
    kinds = rbd.availability_kinds()
    assert set(kinds.nodes) == {"a"}
    for item in (kinds.system, kinds.nodes["a"]):
        assert of(item) == [1.0] * 3
        assert of(item, "mean_up_time") == [math.inf] * 3
        assert of(item, "mean_down_time") == [0.0] * 3


# ---------------------------------------------------------------------------
# The result, and what refuses it
# ---------------------------------------------------------------------------


def test_the_result_says_what_each_kind_is():
    unit = {"reliability": E([0.01]), "repairability": E([0.5])}
    kinds = RepairableRBD(ONE, {"a": unit}).availability_kinds()
    assert tuple(kinds.definitions) == KINDS
    assert "DoD 3235.1-H" in kinds.definitions["inherent"]
    out = json.loads(json.dumps(kinds.to_dict()))
    assert out["system"]["achieved"]["mean_up_time"] == pytest.approx(100.0)
    assert out["definitions"] == kinds.definitions


@pytest.mark.parametrize(
    "more, options, message",
    [
        (
            {"inspection": {"interval": 50.0, "duration": 2.0}},
            {},
            "tests that take time.*mean_availability",
        ),
        ({"spares": {"stock": 1, "lead_time": 5.0}}, {}, "shelf of spares"),
        (
            # (Repaired at another rate than the other.)
            {"reliability": W([100.0, 2.0]), "repairability": E([0.2])},
            {"repair_crews": 1},
            "needs exponential lives",
        ),
    ],
)
def test_what_has_no_long_run_is_refused(more, options, message):
    unit = {"reliability": E([0.01]), "repairability": E([0.5])}
    rbd = RepairableRBD(
        SERIES, {"a": {**unit, **more}, "b": dict(unit)}, **options
    )
    with pytest.raises(NotImplementedError, match=message) as error:
        rbd.availability_kinds()
    route = rbd.analysis_routes()["availability_kinds"]
    assert (route.route, route.reason) == (routes.REFUSED, str(error.value))


def test_a_kind_that_is_refused_says_which():
    # Members of a common-cause group that are tested have a chain; found as
    # they fail, with instant repairs, they have none.
    unit = {
        "reliability": E([1e-3]),
        "repairability": "instant",
        "inspection": {"interval": 100.0},
    }
    rbd = RepairableRBD(
        PARALLEL,
        {"a": unit, "b": dict(unit)},
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1))],
    )
    assert rbd.mean_availability() < 1.0
    with pytest.raises(NotImplementedError, match="The achieved availabil"):
        rbd.availability_kinds()
