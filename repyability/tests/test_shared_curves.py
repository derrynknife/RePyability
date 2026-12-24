"""Identical components share one curve, their maintenance and tests
alike too (``_curves._rests_on``): the values are those of a curve built
for each, and units that differ in anything their curve follows from have
one each."""

import copy
import warnings

import numpy as np
import pytest
import surpyval as surv

from repyability import NodeState, RepairableRBD
from repyability.rbd import _curves
from repyability.tests.catalogue import repairable_kinds

W = surv.Weibull.from_params
E = surv.Exponential.from_params
LN = surv.LogNormal.from_params

KINDS = repairable_kinds()


def with_a_twin(rbd):
    """The diagram with the first component of its own given to the second
    as well, as a copy; None where it cannot be."""
    given = rbd._init_args
    names = list(given["components"])
    if len(names) < 2:
        return None
    a, b = names[:2]
    try:
        spec = copy.deepcopy(given["components"][a])
        return RepairableRBD(
            **{**given, "components": {**given["components"], b: spec}}
        )
    except (NotImplementedError, ValueError, TypeError):
        return None


def asked(rbd):
    """Its values over time, or why they are refused."""
    out = []
    for call in (
        lambda: rbd.point_unavailability([0.0, 3.0, 40.0]),
        lambda: repr(rbd.expected_events(40.0).to_dict()),
        lambda: rbd.availability_rate([3.0, 40.0]).rate,
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                out.append(np.asarray(call()).tolist())
            except (NotImplementedError, ValueError) as refusal:
                out.append(str(refusal))
    return repr(out)


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_every_diagram_s_twins_have_the_curve_of_one_alone(kind, monkeypatch):
    rbd = with_a_twin(KINDS[kind])
    if rbd is None:
        pytest.skip("no second component to make the first one's twin")
    shared = asked(rbd)
    monkeypatch.setattr(_curves, "_curve_twin", lambda *a: None)
    assert shared == asked(rbd)


def curves_built(monkeypatch, a, b, state=None):
    """How many curves a pair of units has built for its values."""
    built = []
    own = _curves._node_curve

    def counted(rbd, node, *args):
        if node in ("a", "b"):
            built.append(node)
        return own(rbd, node, *args)

    monkeypatch.setattr(_curves, "_node_curve", counted)
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")], {"a": a, "b": b}
    )
    rbd.point_availability([5.0, 90.0], state=state)
    return len(set(built))


def unit(**more):
    spec = {
        "reliability": W([100.0, 2.0]),
        "repairability": LN([0.5, 0.6]),
    }
    return {**spec, **more}


def aged(**more):
    task = {"interval": 60.0, "duration": LN([0.1, 0.4]), **more}
    return unit(preventive=task)


def inspected(**more):
    return unit(inspection={"interval": 20.0, "duration": 0.5, **more})


def upgraded(at=50.0, scale=300.0, **more):
    return unit(
        upgrade={"at": at, "reliability": W([scale, 2.0]), **more},
    )


@pytest.mark.parametrize(
    "one, other",
    [
        (aged, aged(interval=61.0)),
        (aged, aged(duration=LN([0.1, 0.5]))),
        (aged, aged(policy="block")),
        (aged, {**aged(), "reliability": W([101.0, 2.0])}),
        (aged, {**aged(), "repairability": LN([0.5, 0.7])}),
        (aged, unit()),
        (inspected, inspected(interval=21.0)),
        (inspected, inspected(duration=0.6)),
        (inspected, inspected(offset=5.0)),
        (inspected, inspected(coverage=0.9, full_test=60.0)),
        (inspected, unit()),
        (upgraded, upgraded(at=51.0)),
        (upgraded, upgraded(scale=301.0)),
        (upgraded, upgraded(replace_in_service=False)),
        (upgraded, unit()),
    ],
)
def test_units_that_differ_in_one_thing_have_a_curve_each(
    one, other, monkeypatch
):
    assert curves_built(monkeypatch, one(), one()) == 1
    monkeypatch.undo()
    assert curves_built(monkeypatch, one(), other) == 2


def test_a_maintained_unit_of_another_age_has_its_own_curve(monkeypatch):
    state = {"b": NodeState(age=20.0)}
    assert curves_built(monkeypatch, aged(), aged(), state) == 2


def test_costs_are_no_part_of_a_curve(monkeypatch):
    dear = {**aged(), "repair_cost": 9.0, "replace_cost": 4.0}
    assert curves_built(monkeypatch, aged(), dear) == 1


def test_a_twin_that_draws_on_a_shelf_is_refused_by_its_name():
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": unit(), "b": unit(spares={"stock": 1, "lead_time": 5.0})},
    )
    with pytest.raises(NotImplementedError, match="'b' draws on a shelf"):
        rbd.point_availability(5.0)
