"""What each component's next planned replacement is worth now: done at once,
when due, later or not at all (``RepairableRBD.next_actions``, UC-133).

Checked against a part worked by hand, the choices of a part alone
(``compare_replacement_options``, ``skip_next_replacement``), and what
``value_now`` says of the same choice once it has been made and recorded.
"""

import json
import math

import numpy as np
import pytest

from repyability import (
    BlockPolicy,
    NodeState,
    NonRepairable,
    PlanEvent,
    Prices,
    RepairableRBD,
    UnitPlan,
)
from repyability.rbd.routes import Refused
from repyability.tests.test_value_now import (
    E,
    W,
    costs,
    failed,
    moved,
    one,
    refused_by,
    replaced,
    skipped,
    spread,
)


def test_the_part_worked_by_hand():
    # UC-133: a life of up to 1,000 h, 600 h old, due at 800 for 100.
    unit = spread(preventive={"interval": 800.0, "cost": 100.0})
    choices = unit.next_actions([], 600.0, 1000.0, defer_by=100.0)
    expected = {
        "replace": (800.0, 836.7562),
        "now": (600.0, 591.8247),
        "defer": (900.0, 1017.9276),
        "skip": (1600.0, 1229.5617),
    }
    assert [c.kind for c in choices.actions["a"]] == list(expected)
    for choice in choices.actions["a"]:
        due, cost = expected[choice.kind]
        assert (choice.component, choice.due) == ("a", due)
        np.testing.assert_allclose(choice.npv, -cost, rtol=1e-5)
        np.testing.assert_allclose(
            choice.saving, 836.7562 - cost, atol=1e-5 * cost
        )
    assert choices.best["a"].kind == "now"
    np.testing.assert_allclose(choices.rest_npv, -836.7562, rtol=1e-5)
    assert choices.states == {"a": NodeState(age=600.0)}


@pytest.mark.parametrize("policy, due", [("age", 1010.0), ("block", 700.0)])
def test_a_choice_is_worth_what_it_does_to_the_value_once_made(policy, due):
    # Due 700 h after it was put in, or on the date. The other has nothing
    # planned, and so no choice.
    task = {"interval": 700.0, "policy": policy, "cost": 150.0}
    rbd = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {
            "a": {
                "reliability": W([900.0, 2.2]),
                "repairability": "instant",
                "replace_cost": 300.0,
                "preventive": task,
            },
            "b": {
                "reliability": E([1e-3]),
                "repairability": E([0.1]),
                "repair_cost": 80.0,
            },
        },
        downtime_cost_rate=9.0,
    )
    history, now, end = [failed(310.0), failed(400.0, "b")], 405.0, 1600.0
    choices = rbd.next_actions(history, now, end, defer_by=[60.0, 300.0])
    assert set(choices.actions) == {"a"}
    given = choices.actions["a"]
    kinds = ["replace", "now", "defer", "defer", "skip"]
    assert [c.kind for c in given] == kinds
    assert (given[0].due, given[0].saving) == (due, 0.0)
    made = [
        replaced(now),
        moved(now, due + 60.0),
        moved(now, due + 300.0),
        skipped(now),
    ]
    for choice, event in zip(given[1:], made):
        value = rbd.value_now([*history, event], now, end)
        np.testing.assert_allclose(
            choice.saving, value.lines[-1].effect, rtol=1e-6
        )
        np.testing.assert_allclose(
            choice.npv, choices.rest_npv + choice.saving, rtol=1e-12
        )
    assert choices.best["a"] == max(given, key=lambda c: c.npv)


@pytest.mark.parametrize("rate", [0.0, 2e-3])
def test_the_choices_of_a_part_alone(rate):
    # On dates, valued to the one after the next: the same question that
    # compare_replacement_options answers for a part.
    life, now, every = W([1000.0, 2.5]), 650.0, 800.0
    part = NonRepairable(life)
    part.set_costs_planned_and_unplanned(100.0, 900.0)
    task = {"interval": every, "policy": "block", "cost": 100.0}
    rbd = one(life, replace_cost=900.0, preventive=task)
    choices = rbd.next_actions(
        [], now, 2 * every, defer_by=[50.0, 400.0], discount_rate=rate
    )
    alone = part.compare_replacement_options(
        now, every - now, every, defer_by=[50.0, 400.0], discount_rate=rate
    )
    ours = {(c.kind, c.due): c for c in choices.actions["a"]}
    assert len(ours) == len(alone.options) == 5
    then = math.exp(rate * now)
    for option in alone.options:
        due = 2 * every if option.kind == "skip" else now + option.time
        choice = ours[option.kind, due]
        np.testing.assert_allclose(-choice.npv * then, option.cost, rtol=1e-4)
        np.testing.assert_allclose(
            choice.saving * then, option.saving, atol=1e-4 * option.cost
        )
    assert choices.best["a"].kind == alone.best.kind


def test_leaving_out_the_replacement_after_a_failure():
    # Failed just before its date: is the planned one still worth doing?
    life, every = W([1000.0, 2.5]), 800.0
    part = NonRepairable(life)
    part.set_costs_planned_and_unplanned(100.0, 900.0)
    task = {"interval": every, "policy": "block", "cost": 100.0}
    rbd = one(life, replace_cost=900.0, preventive=task)
    choices = rbd.next_actions([failed(740.0)], 740.0, 1600.0)
    alone = part.skip_next_replacement(every, resets=False, time_to_next=60.0)
    np.testing.assert_allclose(
        choices.actions["a"][-1].saving, alone.npv, rtol=1e-4
    )
    assert choices.best["a"].kind == alone.best == "skip"


def test_a_replacement_overdue_and_one_never_due():
    unit = spread(preventive={"interval": 800.0, "cost": 100.0})
    late = unit.next_actions([], 850.0, 1000.0, defer_by=50.0)
    # Due now: there is no "now" beside doing it as planned.
    assert [(c.kind, c.due) for c in late.actions["a"]] == [
        ("replace", 850.0),
        ("defer", 900.0),
        ("skip", 1600.0),
    ]
    assert late.assumed == {"a": "replaced"}
    np.testing.assert_allclose(
        late.actions["a"][0].npv, -100.0 - costs(0.0, 150.0), rtol=1e-4
    )
    np.testing.assert_allclose(
        late.actions["a"][2].npv, -costs(850.0, 150.0), rtol=1e-4
    )
    # Down, or with none to come, it has no choice to make.
    never = {"a": NodeState(due_in=math.inf)}
    none = unit.next_actions([], 100.0, 900.0, start_state=never)
    assert (none.actions, none.best) == ({}, {})
    mended = one(
        W([900.0, 2.2]),
        E([0.1]),
        preventive={"interval": 700.0, "cost": 150.0},
    )
    down = mended.next_actions([failed(310.0)], 312.0, 1500.0)
    assert (down.actions, down.best) == ({}, {})


def test_a_unit_s_plan_is_its_diagram_s():
    plan = UnitPlan(
        W([1000.0, 2.5]),
        "instant",
        tasks=BlockPolicy(interval=800.0, cost=100.0),
        prices=Prices(replace=900.0),
    )
    terms = {"defer_by": 100.0, "start_state": NodeState(age=300.0)}
    ours = plan.next_actions(
        [PlanEvent(500.0, "failed")], 700.0, 2000.0, **terms
    )
    terms["start_state"] = {UnitPlan.NODE: terms["start_state"]}
    theirs = plan.diagram().next_actions(
        [PlanEvent(500.0, "failed", UnitPlan.NODE)], 700.0, 2000.0, **terms
    )
    assert ours.actions == theirs.actions
    routes = plan.analysis_routes()
    assert routes["next_actions"].route == routes["expected_npv"].route


def test_the_result_as_plain_data():
    unit = spread(preventive={"interval": 800.0, "cost": 100.0})
    choices = unit.next_actions([], 510.0, 1000.0)
    sent = json.loads(json.dumps(choices.to_dict()))
    assert sent["best"]["a"]["component"] == "a"
    assert repr(choices).startswith("NextActions(now=510, horizon=1000, rest")


@pytest.mark.parametrize(
    "given, error, said",
    [
        ({"history": failed(5.0)}, TypeError, "history is a list"),
        ({"history": [failed(150.0)]}, ValueError, "is after now"),
        ({"now": 1000.0}, ValueError, "is the end of the plan"),
        ({"defer_by": 0.0}, ValueError, "defer_by"),
        ({"defer_by": [5.0, math.inf]}, ValueError, "defer_by"),
        ({"defer_by": "week"}, (TypeError, ValueError), "defer_by"),
    ],
)
def test_what_the_choices_are_asked_with(given, error, said):
    unit = spread(preventive={"interval": 800.0, "cost": 100.0})
    asked = {"history": [], "now": 100.0, "horizon": 1000.0, **given}
    with pytest.raises(error, match=said):
        unit.next_actions(**asked)


def test_with_nothing_planned_there_is_nothing_to_choose():
    unit = one(E([1e-3]), replace_cost=9.0)
    with pytest.raises(Refused, match="No component of this diagram has a"):
        unit.next_actions([], 100.0, 1000.0)
    assert unit.analysis_routes()["next_actions"].route == "refused"


@pytest.mark.parametrize(
    "edges, spec, more, said",
    [pytest.param(*case[1:], id=case[0]) for case in refused_by()],
)
def test_what_a_history_does_not_follow_has_no_choices(
    edges, spec, more, said
):
    rbd = RepairableRBD(edges, spec, **more)
    if not rbd._preventive:
        said = "No component of this diagram has a planned replacement"
    with pytest.raises((NotImplementedError, Refused), match=said) as why:
        rbd.next_actions([], 50.0, 1000.0)
    route = rbd.analysis_routes()["next_actions"]
    assert (route.route, route.reason) == ("refused", str(why.value))
