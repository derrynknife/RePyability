"""What an event tree's outcomes cost: the expected consequence and the
frequency of a consequence of N or more, against every state of the events
counted in exact arithmetic, each at what its own outcome costs."""

import itertools
import json
import math
from fractions import Fraction

import numpy as np
import pytest

from repyability import EventTree, ExceedanceFrequencies, ExpectedConsequence
from repyability.rbd import routes
from repyability.tests.catalogue import event_tree_kinds
from repyability.tests.test_event_tree import heading, shared_tree

X = np.array([10.0, 50.0])


def by_state(tree, costs):
    """``{consequence: frequency}`` over every state of the events: what
    the state's path costs, and how often the state comes about."""
    events = list(tree.events)
    q = {e: Fraction(str(tree.events[e])) for e in events}
    out: dict = {}
    for state in itertools.product((False, True), repeat=len(events)):
        weight = Fraction(str(tree.frequency))
        for event, failed in zip(events, state):
            weight *= q[event] if failed else 1 - q[event]
        occurred = {e for e, failed in zip(events, state) if failed}
        failed_headings = [
            (
                name in occurred
                if isinstance(model, float)
                else model.occurs(occurred & set(model.events))
            )
            for name, model in tree.headings.items()
        ]
        (path,) = [
            path
            for path in tree.sequences
            if all(
                branch is None or (branch == "failure") == failed
                for branch, failed in zip(path, failed_headings)
            )
        ]
        cost = costs.get(tree.sequences[path], 0)
        out[cost] = out.get(cost, Fraction(0)) + weight
    return out


def test_the_risk_of_a_gas_release_by_hand():
    # 0.01 a year: a jet fire at 0.1 (one death); else an explosion at 0.3,
    # among people (eight) if either is near, 1 - 0.8 * 0.95 = 0.24.
    tree = event_tree_kinds()["a consequence for each outcome"]
    risk = tree.expected_consequence()
    fire, blast = 0.01 * 0.1, 0.01 * 0.9 * 0.3 * 0.24
    assert isinstance(risk, ExpectedConsequence)
    assert risk.total == pytest.approx(fire + 8 * blast, rel=1e-14)
    assert risk.contributions == {
        "dispersed": 0.0,
        "explosion": 0.0,
        "explosion among people": pytest.approx(8 * blast, rel=1e-14),
        "jet fire": pytest.approx(fire, rel=1e-14),
    }
    assert risk.shares["jet fire"] == pytest.approx(
        fire / (fire + 8 * blast), rel=1e-14
    )
    assert sum(risk.shares.values()) == pytest.approx(1.0, rel=1e-14)
    assert risk.consequences["explosion"] == 0.0 and risk.of is None
    assert risk.frequencies == tree.outcome_frequencies().frequencies

    curve = tree.exceedance_frequencies()
    assert isinstance(curve, ExceedanceFrequencies)
    np.testing.assert_array_equal(curve.levels, [1.0, 8.0])
    np.testing.assert_allclose(
        curve.frequencies, [fire + blast, blast], rtol=1e-14
    )
    assert curve.outcomes == [["jet fire"], ["explosion among people"]]


@pytest.mark.parametrize("seed", range(6))
def test_the_risk_by_counting_every_state(seed):
    # Consequences drawn for the outcomes of a tree whose headings share an
    # event, some of them equal and some none.
    rng = np.random.default_rng(seed)
    paths = list(shared_tree().sequences)
    costs = {
        path: int(cost)
        for path, cost in zip(paths, rng.integers(0, 6, len(paths)))
        if cost
    }
    tree = EventTree(0.1, shared_tree().headings, consequences=costs)
    states = by_state(tree, costs)
    risk = tree.expected_consequence()
    assert risk.total == pytest.approx(
        float(sum(cost * f for cost, f in states.items())), rel=1e-13
    )
    curve = tree.exceedance_frequencies()
    assert list(curve.levels) == sorted(cost for cost in states if cost)
    for level in (0.5, 1, 1.5, 2, 3, 4, 5, 5.5):
        right = float(sum(f for cost, f in states.items() if cost >= level))
        assert curve.at(level) == pytest.approx(right, rel=1e-13)
        if level in curve.levels:
            i = list(curve.levels).index(level)
            assert curve.frequencies[i] == curve.at(level)
            assert curve.outcomes[i] == [
                p for p in paths if costs.get(p) == level
            ]
    # The area under the curve is the expected consequence.
    steps = np.diff(np.concatenate([[0.0], curve.levels]))
    assert steps @ curve.frequencies == pytest.approx(risk.total, rel=1e-13)


def test_several_consequences_by_name_over_time():
    tree = event_tree_kinds()["several consequences by name"]
    frequencies = tree.outcome_frequencies(X).frequencies
    cost = tree.expected_consequence(X, of="cost")
    assert cost.of == "cost" and cost.total.shape == (2,)
    np.testing.assert_allclose(
        cost.total,
        2e4 * frequencies["minor"] + 5e6 * frequencies["major"],
        rtol=1e-15,
    )
    np.testing.assert_allclose(sum(cost.shares.values()), 1.0, rtol=1e-15)
    # An outcome that does not name a consequence has none of it.
    spilt = tree.expected_consequence(X, of="tonnes")
    assert spilt.consequences == {"none": 0.0, "minor": 0.0, "major": 3.5}
    np.testing.assert_allclose(
        spilt.total, 3.5 * frequencies["major"], rtol=1e-15
    )
    curve = tree.exceedance_frequencies(X, of="cost")
    assert curve.frequencies.shape == (2, 2)
    np.testing.assert_allclose(
        curve.frequencies,
        [frequencies["minor"] + frequencies["major"], frequencies["major"]],
        rtol=1e-15,
    )
    # At any level or levels, in their shape and then the times'.
    assert curve.at(1e5).shape == (2,)
    np.testing.assert_array_equal(curve.at(1e5), curve.frequencies[1])
    several = curve.at([[1.0, 2e4, 2.1e4], [5e6, 5.1e6, 1e9]])
    assert several.shape == (2, 3, 2)
    np.testing.assert_array_equal(several[0, :2], [curve.frequencies[0]] * 2)
    np.testing.assert_array_equal(several[1, 0], curve.frequencies[1])
    np.testing.assert_array_equal(several[1, 1:], 0.0)
    with pytest.raises(
        ValueError,
        match=r"give the one wanted, of= one of " r"\['cost', 'tonnes'\]",
    ):
        tree.expected_consequence(X)
    with pytest.raises(ValueError, match="of must be 'cost' or 'tonnes'"):
        tree.exceedance_frequencies(X, of="deaths")
    with pytest.raises(ValueError, match="t is required"):
        tree.expected_consequence(of="cost")


def test_one_consequence_by_name_needs_no_of():
    tree = EventTree(
        1.0, [("a", 0.25)], consequences={("failure",): {"deaths": 4}}
    )
    risk = tree.expected_consequence()
    assert (risk.total, risk.of) == (1.0, "deaths")
    assert tree.exceedance_frequencies(of="deaths").of == "deaths"
    unnamed = EventTree(1.0, [("a", 0.25)], consequences={("failure",): 4})
    with pytest.raises(ValueError, match="each outcome has one, with no name"):
        unnamed.expected_consequence(of="deaths")


def test_where_nothing_costs_anything():
    free = EventTree(1.0, [("a", 0.25)], consequences={("failure",): 0})
    risk = free.expected_consequence()
    assert risk.total == 0.0
    assert all(map(math.isnan, risk.shares.values()))
    curve = free.exceedance_frequencies()
    assert len(curve.levels) == len(curve.frequencies) == 0
    assert curve.at(1) == 0.0
    # Without consequences there is nothing to work out, which the routes
    # say too.
    bare = EventTree(1.0, [("a", 0.25)])
    report = bare.analysis_routes()
    for method in ("expected_consequence", "exceedance_frequencies"):
        assert report[method].route == routes.REFUSED
        with pytest.raises(routes.Refused, match="has no consequences: give"):
            getattr(bare, method)()


@pytest.mark.parametrize("level", [0, -1.0, [1.0, 0.0], "one"])
def test_a_level_is_above_0(level):
    tree = event_tree_kinds()["a consequence for each outcome"]
    with pytest.raises((ValueError, TypeError), match="level must be"):
        tree.exceedance_frequencies().at(level)


@pytest.mark.parametrize(
    "given, message",
    [
        ({}, "consequences must be a non-empty dict"),
        ([1, 2], "consequences must be a non-empty dict"),
        ({"fire": 1}, "consequences has 'fire', which is not an outcome"),
        ({("failure",): -1}, "must be a finite number 0 or more, got -1"),
        ({("failure",): math.inf}, "must be a finite number 0 or more"),
        ({("failure",): math.nan}, "must be a finite number 0 or more"),
        ({("failure",): "ten"}, "must be a finite number 0 or more"),
        ({("failure",): True}, "must be a finite number 0 or more"),
        ({("failure",): {}}, "are empty: give {name: number}"),
        ({("failure",): {1: 2.0}}, "must be named by text, got 1"),
        (
            {("failure",): {"deaths": "two"}},
            "The consequence 'deaths' of .* must be a finite number",
        ),
        (
            {("failure",): {"deaths": 2}, ("success",): 1},
            "the same way: a number each, or by name",
        ),
    ],
)
def test_consequences_that_are_refused(given, message):
    with pytest.raises(ValueError, match=message):
        EventTree(1.0, [("a", 0.25)], consequences=given)


def test_consequences_are_kept_and_saved():
    kinds = event_tree_kinds()
    for name in (
        "a consequence for each outcome",
        "several consequences by name",
    ):
        tree = kinds[name]
        # In the outcomes' order, as floats.
        assert list(tree.consequences) == [
            o
            for o in dict.fromkeys(tree.sequences.values())
            if o in tree.consequences
        ]
        saved = json.loads(tree.to_json())
        assert saved["version"] == 2
        again = EventTree.from_dict(saved)
        assert again.consequences == tree.consequences
        moved = tree.with_levers({(None, "frequency"): 3.0})
        assert moved.consequences == tree.consequences
        of = "cost" if "several" in name else None
        json.dumps(tree.expected_consequence(X, of=of).to_dict())
        json.dumps(tree.exceedance_frequencies(X, of=of).to_dict())
    # Outcomes named by their paths too.
    tree = EventTree(1.0, [("a", 0.25)], consequences={("failure",): 4})
    assert EventTree.from_json(tree.to_json()).consequences == {
        ("failure",): 4.0
    }


def test_a_tree_without_consequences_is_saved_as_it_was():
    tree = event_tree_kinds()["protection layers (LOPA)"]
    saved = tree.to_dict()
    assert list(saved) == [
        "repyability_version",
        "type",
        "initiator",
        "headings",
        "sequences",
    ]
    assert EventTree.from_dict(saved).consequences == {}
    for version in (3, 2.5, "next"):
        with pytest.raises(ValueError, match="saved by a later version"):
            EventTree.from_dict({**saved, "version": version})


def test_an_event_tree_goes_through_a_file(tmp_path):
    tree = EventTree(
        0.5,
        [("a", heading("A", ["x", "y"], {"x": 0.1, "y": 0.2})), ("b", 0.3)],
    )
    path = tmp_path / "tree.json"
    assert tree.to_json(path, indent=2) is None
    with open(path) as file:
        from_file = EventTree.from_json(file)
    for again in (EventTree.from_json(path), from_file):
        assert again.sequence_frequencies() == tree.sequence_frequencies()
