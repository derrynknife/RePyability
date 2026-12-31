"""A refusal says what to use instead, or that there is no other way yet:
the messages of ``NotImplementedError`` and ``Refused``, read from the
source; and next steps that are taken here and work."""

import ast
import pathlib
import re
import warnings

import pytest
import surpyval as surv

import repyability
from repyability import (
    BetaFactor,
    CCFGroup,
    FaultTree,
    NonRepairable,
    NonRepairableRBD,
    Opportunities,
    Opportunity,
    PerfectReliability,
    RepairableRBD,
    Shocks,
    StandbyModel,
)
from repyability.tests import catalogue

W, E = surv.Weibull.from_params, surv.Exponential.from_params
PAIR = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
ONE = [("s", "u"), ("u", "t")]

#: What says a next step: something to give, ask, leave out or do, or that
#: there is nothing.
NEXT = re.compile(
    r"\b(apply|ask|bound|bracket|build|by simulation|call|collect|compare|"
    r"convert|copy|count|draw|drop|estimate|evaluate|export|fit|forecast|"
    r"give|gives|instead|keep|leave|lists|merge|name the|no other way|only "
    r"the simulations take|own methods|pass|price|raise|read the|rename|run|"
    r"save|saves|simulate|simulates|split it|start|"
    r"take (?:first_failure_ff|route)|test less|use|"
    r"value (?:its|one|the)|work (?:from|it out)|write)\b",
    re.IGNORECASE,
)

#: Messages with none in their own text, by a piece of it, and why.
ELSEWHERE = {
    # What catches these says what to do after them.
    "its rates are too far apart": "wrapped",
    "never reach its failure": "wrapped",
    "a unit whose life changes": "wrapped",
    "its later age replacements": "wrapped",
    "not renewed by its repairs, it may fail": "wrapped",
    "which loads as a": "wrapped",
    "would load without": "wrapped",
    # They say what is taken, or what goes on without it.
    "a sequence ends a path, or goes on": "what is taken",
    "No component can be allocated an availability": "what is taken",
    "The exact sf, ff and mean include the group": "what is taken",
    "too many to list. The reliability": "they go on without it",
}


def _text(node) -> str:
    """The fixed words of a message, with ``{}`` where a value goes."""
    if isinstance(node, ast.Constant):
        return str(node.value)
    if isinstance(node, ast.JoinedStr):
        return "".join(
            _text(v) if isinstance(v, ast.Constant) else "{}"
            for v in node.values
        )
    if isinstance(node, ast.BinOp):
        return _text(node.left) + _text(node.right)
    if isinstance(node, ast.IfExp):
        return _text(node.body) + _text(node.orelse)
    return "{}"


def _refusals():
    """Each refusal in the package: where it is, and its fixed words."""
    package = pathlib.Path(repyability.__file__).parent
    for path in sorted(package.rglob("*.py")):
        if "tests" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and ast.unparse(node.func).split(
                "."
            )[-1] in ("NotImplementedError", "Refused"):
                words = " ".join(" ".join(map(_text, node.args)).split())
                yield f"{path.relative_to(package)}:{node.lineno}", words


def test_every_refusal_says_what_to_do():
    silent = [
        (where, words)
        for where, words in _refusals()
        # (One that ends in a value has its next step there.)
        if not words.endswith("{}")
        and not words.endswith("{}.")
        and not NEXT.search(words)
        and not any(piece in words for piece in ELSEWHERE)
    ]
    assert not silent


def test_a_standby_life_is_taken_as_a_diagram_of_one_node():
    # Against the same part as a diagram's component.
    life = StandbyModel([W([100, 2.5])] * 2)
    costs = {"planned_cost": 1.0, "unplanned_cost": 5.0}
    plan = {"every": 150.0, "resets": True}
    alone = NonRepairable(life, **costs).cost_distribution(500.0, **plan)
    part = NonRepairable(NonRepairableRBD(ONE, {"u": life}), **costs)
    diagram = RepairableRBD(
        ONE,
        {
            "u": {
                "reliability": life,
                "repairability": "instant",
                "replace_cost": 5.0,
                "preventive": {"interval": 150.0, "cost": 1.0},
            }
        },
    )
    expected = diagram.expected_cost(500.0).mean
    found = part.cost_distribution(500.0, **plan).mean
    assert found == pytest.approx(expected, rel=1e-5)
    assert alone.mean == pytest.approx(found, rel=1e-12)


def test_what_a_life_without_a_closed_form_is_told_follows_the_life():
    kinds = catalogue.part_kinds()
    for name, words in (
        ("an estimate", "Fit a distribution"),
        ("standby", "NonRepairableRBD"),
        ("standby, only simulated", "RepairableRBD, with the plan"),
    ):
        with pytest.raises(NotImplementedError, match=words):
            kinds[name].slack_effect(50.0, 10.0)
    with pytest.raises(ValueError, match="Fit a distribution"):
        kinds["an estimate"].mean_availability()


def test_a_shared_cause_drawn_beside_a_not_gate():
    life, cause = W([100, 2.5]), E([0.001])
    gates = {"top": ("and", ["a", "n"]), "n": ("not", ["b"])}
    group = CCFGroup(["a", "b"], BetaFactor(0.1))
    with pytest.raises(NotImplementedError, match="an OR gate with each"):
        FaultTree(gates, {"a": life, "b": life}, ccf_groups=[group])
    drawn = FaultTree(
        {
            "top": ("and", ["x", "n"]),
            "n": ("not", ["y"]),
            "x": ("or", ["a", "cause"]),
            "y": ("or", ["b", "cause"]),
        },
        {"a": life, "b": life, "cause": cause},
    )
    # The cause fails both, so a alone, with neither b nor the cause.
    f, r = float(life.ff(50.0)), float(life.sf(50.0))
    assert drawn.top_event_probability(50.0) == pytest.approx(
        f * r * float(cause.sf(50.0)), rel=1e-12
    )


def test_a_tree_with_a_not_gate_has_its_parameters_moved():
    tree = FaultTree(
        {"top": ("and", ["a", "n"]), "n": ("not", ["b"])},
        {"a": W([100, 2.5]), "b": E([0.01])},
    )
    with pytest.raises(NotImplementedError, match=r"tornado\(t\) moves"):
        tree.parameter_sensitivity(50.0)
    assert len(tree.tornado(50.0).rows) == 3
    with pytest.raises(NotImplementedError, match="top_event_probability"):
        tree.mean()
    assert 0.0 < tree.top_event_probability(50.0) < 1.0


def test_a_group_with_maintenance_is_simulated_as_shocks():
    unit = {
        "reliability": E([0.01]),
        "repairability": E([0.5]),
        "preventive": {"interval": 50.0, "cost": 1.0},
    }

    def pair(model):
        return RepairableRBD(
            PAIR,
            {"a": unit, "b": unit},
            ccf_groups=[CCFGroup(["a", "b"], model)],
        )

    run = {"t_simulation": 100.0, "mc_samples": 20, "seed": 1}
    with pytest.raises(NotImplementedError, match="A Shocks model"):
        pair(BetaFactor(0.1)).availability(**run)
    assert pair(Shocks(rate=0.001, p=0.5)).availability(**run)


def test_a_part_some_of_whose_units_never_fail_and_its_opportunities():
    from repyability import Opportunities, Opportunity

    part = catalogue.part_kinds()["some never fail"]
    stops = Opportunities([Opportunity("stop", period=80.0)], any_day=False)
    # In the long run a unit that never fails is in place for good, and is
    # never worth replacing, however old the ages looked at.
    for method in ("auto", "integration"):
        for oldest in (None, 160.0, 800.0):
            policy = part.optimal_opportunity_policy(
                stops, max_age=oldest, method=method
            )
            assert policy.cost_rate == 0.0
            assert policy.next_replacement(200.0).time == float("inf")
    assert part.find_optimal_replacement() == float("inf")


def test_what_a_warning_of_moved_opportunities_says_to_do_works():
    # Off the grid, they are moved to it; the two ways it gives are not.
    part = NonRepairable(
        W([1000.0, 2.5]), unplanned_cost=20.0, opportunity_costs={"shut": 3.0}
    )

    def shuts(offset):
        return Opportunities(
            [Opportunity("shut", period=91.0, offset=offset)], any_day=False
        )

    with pytest.warns(UserWarning, match="multiples of the step") as warned:
        policy = part.optimal_opportunity_policy(shuts(0.1234))
    assert "use method='integration'" in str(warned[0].message)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        exact = part.optimal_opportunity_policy(
            shuts(0.1234), method="integration"
        )
        part.optimal_opportunity_policy(shuts(policy.step))
    assert policy.cost_rate == pytest.approx(exact.cost_rate, rel=1e-6)


def test_what_a_warning_of_ages_kept_says_to_do():
    from repyability.maintenance._replacement import _warn_not_threshold

    with pytest.warns(UserWarning, match="opportunity_policy_cost") as warned:
        _warn_not_threshold({3: [1, 2]})
    assert "next_replacement() and schedule()" in str(warned[0].message)


def test_a_junction_left_out_is_named():
    """All that was said was its name."""
    life = W([10.0, 2.0])
    voted = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "v"), ("b", "v"), ("v", "t")],
        {"a": life, "b": life, "v": PerfectReliability},
    )
    works, fails = {"a": 0.9, "b": 0.8}, {"a": 0.1, "b": 0.2}
    said = r"node_probabilities has no entry for \['v'\]: .* 1 for a junction"
    for ask in (voted.system_probability, voted.system_capacity):
        with pytest.raises(KeyError, match=said):
            ask(works)
    works["v"] = 1.0  # as it says
    assert voted.system_probability(works) == pytest.approx(0.98)
    with pytest.raises(KeyError, match="node_failures has .* 0 for a junct"):
        voted.importance("birnbaum_importance", works, fails)
    fails["v"] = 0.0
    assert voted.importance("birnbaum_importance", works, fails)[
        "a"
    ] == pytest.approx(0.2)
    with pytest.raises(KeyError, match="component_status has no entry for"):
        voted.is_system_working({"a": True, "b": False}, "p")
    assert voted.is_system_working({"a": True, "b": False, "v": True}, "p")
