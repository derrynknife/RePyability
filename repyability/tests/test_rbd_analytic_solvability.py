"""
Tests NonRepairableRBD.is_analytically_solvable() and get_non_analytic_nodes().

An RBD is solvable without simulation iff every node has a reliability of
its own and the diagram is not too meshed to work out. A standby or
load-sharing arrangement has none only when nothing works it out (four
units operating with six warm spares that differ, say); a cold spare for one
unit is worked out by integrals, and does not count.

Uses pytest fixtures located in conftest.py in the tests/ directory.
"""

import numpy as np
import pytest
import surpyval as surv

from repyability.rbd.non_repairable_rbd import NonRepairableRBD
from repyability.rbd.repeated_node import RepeatedNode
from repyability.rbd.standby_node import StandbyModel
from repyability.tests import catalogue
from repyability.tests.test_meshed_structures import meshed_dag

KINDS = catalogue.nonrepairable_kinds()

# --- Analytically solvable RBDs --------------------------------------------


def test_analytic_series(rbd_series: NonRepairableRBD):
    assert rbd_series.is_analytically_solvable()
    assert rbd_series.get_non_analytic_nodes() == {}


def test_analytic_parallel_fixed(rbd_parallel: NonRepairableRBD):
    assert rbd_parallel.is_analytically_solvable()
    assert rbd_parallel.get_non_analytic_nodes() == {}


def test_analytic_rbd1(rbd1: NonRepairableRBD):
    assert rbd1.is_analytically_solvable()


def test_repeated_component_still_analytic(
    rbd_repeated_component_parallel: NonRepairableRBD,
):
    # A repeated *component* (one component drawn in several places) is
    # solved exactly, like any other.
    assert rbd_repeated_component_parallel.is_analytically_solvable()


def test_repeated_node_of_parametric_is_analytic():
    # A RepeatedNode wrapping a parametric distribution is analytic.
    edges = [(1, 2), (2, 3)]
    reliabilities = {
        2: RepeatedNode(
            surv.Weibull.from_params([5, 1.1]), repeats=2, kind="series"
        )
    }
    rbd = NonRepairableRBD(edges, reliabilities)
    assert rbd.is_analytically_solvable()


# --- Standby nodes: only simulated ones count --------------------------------


def test_a_cold_standby_is_analytic(rbd2: NonRepairableRBD):
    # rbd2's node 7 is a cold spare chain for one unit: the units' lives
    # added up numerically, not a simulation.
    assert rbd2.is_analytically_solvable()
    assert rbd2.get_non_analytic_nodes() == {}


def test_a_cold_standby_is_analytic_under_k_out_of_n(
    rbd2_koon: NonRepairableRBD,
):
    assert rbd2_koon.is_analytically_solvable()


def simulated_standby_rbd() -> NonRepairableRBD:
    # Four units operating with six warm spares that differ: no closed form
    # or numerical method, so only the simulations take the node.
    unit = surv.Weibull.from_params([5, 1.1])
    others = [surv.Weibull.from_params([4 + i / 10, 1.5]) for i in range(6)]
    units = [unit] * 4 + others
    return NonRepairableRBD(
        [(1, 7), (7, 8)],
        {7: StandbyModel(units, k=4, dormancy_factor=0.5)},
    )


def test_a_simulated_standby_is_non_analytic():
    rbd = simulated_standby_rbd()
    assert not rbd.is_analytically_solvable()
    assert rbd.get_non_analytic_nodes() == {7: "StandbyModel"}


def test_a_diagram_too_meshed_is_not_solvable():
    unit = surv.Weibull.from_params([100, 2])
    edges = meshed_dag(120)
    nodes = {node for edge in edges for node in edge} - {"s", "t"}
    meshed = NonRepairableRBD(edges, {node: unit for node in nodes})
    holds_one = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")], {"a": meshed, "b": unit}
    )
    # Its nodes are fine: the structure is what stands in the way.
    assert meshed.get_non_analytic_nodes() == {}
    # As a node of another diagram, it is one of those without a reliability.
    assert holds_one.get_non_analytic_nodes() == {"a": "NonRepairableRBD"}
    for rbd in (meshed, holds_one):
        assert not rbd.is_analytically_solvable()
        assert rbd.structure_check["is_analytically_solvable"] is False
        assert rbd.analysis_routes()["sf"].route == "refused"
        with pytest.raises(NotImplementedError, match="too meshed"):
            rbd.sf(10.0)
        assert rbd.analysis_routes()["random"].route == "simulated"
        assert len(rbd.random(3, seed=1)) == 3


def says_what_happens(rbd):
    """Whether it is said to be solvable, once that is found to be so."""
    said = rbd.is_analytically_solvable()
    assert rbd.structure_check["is_analytically_solvable"] is said
    assert (rbd.analysis_routes()["sf"].route != "refused") is said
    if said:
        assert np.all((rbd.sf(1.0) >= 0.0) & (rbd.sf(1.0) <= 1.0))
    else:
        with pytest.raises(NotImplementedError):
            rbd.sf(1.0)
    return said


@pytest.mark.parametrize("kind", list(KINDS))
def test_it_is_solvable_if_and_only_if_it_has_a_reliability(kind):
    says_what_happens(KINDS[kind])


def test_a_part_within_a_part_is_looked_into():
    unit = surv.Weibull.from_params([100, 2])
    simulated = simulated_standby_rbd().reliabilities[7]
    for part in (unit, simulated):
        inner = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": part})
        for node in (
            RepeatedNode(part, 2, "parallel"),
            RepeatedNode(inner, 2, "series"),
            NonRepairableRBD([("s", "b"), ("b", "t")], {"b": inner}),
        ):
            rbd = NonRepairableRBD(
                [("s", "a"), ("a", "b"), ("b", "t")], {"a": unit, "b": node}
            )
            assert says_what_happens(rbd) is (part is unit)
            assert ("b" in rbd.get_non_analytic_nodes()) is (part is simulated)


# --- structure_check wiring ------------------------------------------------


def test_structure_check_fields(rbd_series: NonRepairableRBD):
    assert rbd_series.structure_check["is_analytically_solvable"] is True
    assert rbd_series.structure_check["non_analytic_nodes"] == {}

    rbd = simulated_standby_rbd()
    assert rbd.structure_check["is_analytically_solvable"] is False
    assert rbd.structure_check["non_analytic_nodes"] == {7: "StandbyModel"}
