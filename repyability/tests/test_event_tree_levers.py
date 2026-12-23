"""What moves an outcome's frequency: the importance measures and the
sensitivities against every state of the events enumerated in exact
arithmetic, and against closed forms for events with lives and repairs;
the levers listed, set, swung and compared."""

import math

import mpmath as mp
import numpy as np
import pytest
import surpyval as surv

from repyability import EventTree, FaultTree, ImportanceTable, Lever
from repyability.rbd import routes
from repyability.tests.catalogue import event_tree_kinds
from repyability.tests.test_event_tree import (
    _with_event,
    enumerated,
    heading,
    shared_tree,
)

E = surv.Exponential.from_params
W = surv.Weibull.from_params
X = np.array([10.0, 50.0])

#: The catalogue's trees of probabilities alone, which the states can be
#: counted for.
COUNTED = [
    "a heading with a NOT gate",
    "a shared support event",
    "independent headings",
    "protection layers (LOPA)",
]


def counted(tree, outcome):
    """The outcome's probability given the initiating event, or a path's,
    by summing over every state of the events."""
    return sum(
        value
        for path, value in enumerated(tree).items()
        if tree.sequences[path] == outcome or path == outcome
    )


def asked(tree):
    """The tree's outcomes, and its last path."""
    return list(dict.fromkeys(tree.sequences.values())) + [
        list(tree.sequences)[-1]
    ]


@pytest.mark.parametrize("name", COUNTED)
def test_the_importances_by_counting_every_state(name):
    tree = event_tree_kinds()[name]
    f = tree.frequency
    for outcome in asked(tree):
        table = tree.importances(outcome)
        assert isinstance(table, ImportanceTable) and not table.refused
        assert set(table.measures) == {
            "birnbaum_importance",
            "improvement_potential",
            "risk_achievement_worth",
            "risk_reduction_worth",
            "criticality_importance",
            "fussell_vesely",
        }
        as_it_is = float(counted(tree, outcome))
        for event in tree.events:
            occurred, not_occurred = (
                float(counted(_with_event(tree, event, q), outcome))
                for q in (1.0, 0.0)
            )
            share = 1.0 - not_occurred / as_it_is
            right = {
                "birnbaum_importance": f * (occurred - not_occurred),
                "improvement_potential": f * (as_it_is - not_occurred),
                "risk_achievement_worth": occurred / as_it_is,
                "risk_reduction_worth": (
                    as_it_is / not_occurred if not_occurred else math.inf
                ),
                "criticality_importance": share,
                "fussell_vesely": share,
            }
            for measure, value in right.items():
                assert table.measures[measure][event] == pytest.approx(
                    value, rel=1e-11, abs=1e-13
                ), (outcome, event, measure)
                assert table.measures[measure] == getattr(tree, measure)(
                    outcome
                )


def test_the_measures_where_an_outcome_cannot_come_about():
    # Nothing starts it: no event is worth anything, or everything.
    tree = EventTree(0.0, [("a", 0.1), ("b", 0.2)])
    both = ("failure", "failure")
    assert tree.improvement_potential(both) == {"a": 0.0, "b": 0.0}
    for measure in (
        "risk_achievement_worth",
        "risk_reduction_worth",
        "criticality_importance",
        "fussell_vesely",
    ):
        assert all(map(math.isnan, getattr(tree, measure)(both).values()))
    # The initiating event itself still counts.
    slopes = tree.parameter_sensitivity(both)
    assert slopes[None]["frequency"] == pytest.approx(0.02, rel=1e-14)
    assert slopes["a"] == {"p": 0.0}


def test_a_path_given_for_an_outcome_is_that_sequence_alone():
    tree = event_tree_kinds()["protection layers (LOPA)"]
    first, second = tree.outcome_frequencies().sequences["safe"]
    whole = tree.birnbaum_importance("safe")
    parts = [tree.birnbaum_importance(path) for path in (first, second)]
    for event, value in whole.items():
        assert value == pytest.approx(
            sum(part[event] for part in parts), rel=1e-13
        )
    # An outcome named as a path is the outcome.
    swapped = EventTree(
        1.0,
        [("a", 0.1)],
        {("success",): ("failure",), ("failure",): "lost"},
    )
    assert swapped.birnbaum_importance(("failure",))["a"] == -1.0
    assert swapped.birnbaum_importance(("success",))["a"] == -1.0
    assert swapped.compare(
        EventTree(2.0, [("a", 0.1)]), ("failure",)
    ).estimate == pytest.approx(1.0 * 0.9 - 2.0 * 0.1, rel=1e-14)
    # So is one named for a single one of its paths.
    both = ("failure", "failure")
    named = {
        path: "fine" if path == ("success", "success") else both
        for path in EventTree(1.0, [("a", 0.1), ("b", 0.2)]).sequences
    }
    either = EventTree(3.0, [("a", 0.1), ("b", 0.2)], named)
    assert either.tornado(both).base_value == pytest.approx(
        3.0 * (1.0 - 0.9 * 0.8), rel=1e-14
    )


# -- sensitivities ------------------------------------------------------------


@pytest.mark.parametrize("name", COUNTED)
def test_the_sensitivities_by_counting_every_state(name):
    # An outcome's frequency is a straight line in each probability, and
    # in the initiating event's frequency.
    tree = event_tree_kinds()[name]
    for outcome in asked(tree):
        slopes = tree.parameter_sensitivity(outcome)
        assert slopes.pop(None) == {
            "frequency": pytest.approx(
                float(counted(tree, outcome)), rel=1e-13
            )
        }
        assert list(slopes) == list(tree.events)
        for event, given in slopes.items():
            ends = [
                counted(_with_event(tree, event, q), outcome)
                for q in (1.0, 0.0)
            ]
            assert given == {
                "p": pytest.approx(
                    tree.frequency * float(ends[0] - ends[1]),
                    rel=1e-9,
                    abs=1e-13,
                )
            }


def test_the_sensitivities_to_lives_against_closed_forms():
    # A shared support, exponential, and a Weibull event of one heading:
    # P(both lost) = s + (1 - s) x y.
    rate, alpha, beta = 0.002, 400.0, 1.8
    tree = EventTree(
        0.5,
        [
            (
                "a",
                heading(
                    "A", ["x", "s"], {"x": W([alpha, beta]), "s": E([rate])}
                ),
            ),
            ("b", heading("B", ["y", "s"], {"y": 0.1, "s": E([rate])})),
        ],
    )
    slopes = tree.parameter_sensitivity(("failure", "failure"), X)
    z = (X / alpha) ** beta
    x, dx_dz = -np.expm1(-z), np.exp(-z)
    s, ds_drate = -np.expm1(-rate * X), X * np.exp(-rate * X)
    by_hand = {
        None: {"frequency": s + (1 - s) * x * 0.1},
        "x": {
            "alpha": 0.5 * (1 - s) * 0.1 * dx_dz * z * -beta / alpha,
            "beta": 0.5 * (1 - s) * 0.1 * dx_dz * z * np.log(X / alpha),
        },
        "s": {"failure_rate": 0.5 * (1 - x * 0.1) * ds_drate},
        "y": {"p": 0.5 * (1 - s) * x},
    }
    assert set(slopes) == set(by_hand)
    for key, values in by_hand.items():
        assert set(slopes[key]) == set(values)
        for parameter, value in values.items():
            np.testing.assert_allclose(
                slopes[key][parameter], value, rtol=1e-8
            )


@pytest.mark.parametrize("rate, t", [(1e-12, 1.0), (1e-9, 1.0), (1.0, 45.0)])
def test_a_rare_event_and_a_sure_one_keep_their_sensitivity(rate, t):
    # The event's probability, or that it has not occurred, is lost beside
    # 1 here; its rate of change, t exp(-rate t), is not.
    tree = EventTree(2.0, [("a", heading("A", ["x"], {"x": E([rate])}))])
    slopes = tree.parameter_sensitivity(("failure",), t)
    assert slopes["x"]["failure_rate"] == pytest.approx(
        2.0 * t * math.exp(-rate * t), rel=1e-6
    )


def test_the_sensitivities_of_a_repaired_event_against_its_closed_form():
    lam, mu = 0.02, 0.5
    tree = EventTree(
        3.0,
        [
            (
                "power",
                heading(
                    "no power",
                    ["diesel"],
                    {
                        "diesel": {
                            "reliability": E([lam]),
                            "repairability": E([mu]),
                        }
                    },
                ),
            ),
            ("alarm", 0.1),
        ],
    )
    slopes = tree.parameter_sensitivity(("failure", "failure"), X)["diesel"]

    def down(a, b, t):
        return a / (a + b) * (1 - mp.exp(-(a + b) * t))

    for i, t in enumerate(X):
        for name, at, value in (
            ("reliability.failure_rate", lambda v: down(v, mu, t), lam),
            ("repairability.failure_rate", lambda v: down(lam, v, t), mu),
        ):
            assert slopes[name][i] == pytest.approx(
                3.0 * 0.1 * float(mp.diff(at, value)), rel=1e-5
            )


def test_the_sensitivity_of_a_repaired_event_early_in_its_life():
    # A Weibull shape's: the probability of being down by t rises as
    # t ** beta, so its log moves by log(t / alpha) a unit of the shape,
    # which a large step does not follow. No second failure by t matters.
    alpha, beta, mu = 1000.0, 2.5, 0.1
    spec = {"reliability": W([alpha, beta]), "repairability": E([mu])}
    tree = EventTree(1.0, [("a", heading("A", ["x"], {"x": spec}))])

    def down(shape, t):
        def begun(s):
            z = (s / alpha) ** shape
            return shape / s * z * mp.exp(-z) * mp.exp(-mu * (t - s))

        return mp.quad(begun, [0, t / 10, t])

    for t in (1.0, 10.0):
        slope = tree.parameter_sensitivity(("failure",), t)["x"]
        right = mp.diff(lambda shape: down(shape, t), beta, h=1e-6)
        assert slope["reliability.beta"] == pytest.approx(
            float(right), rel=1e-3
        )


def test_the_step_can_be_given():
    tree = event_tree_kinds()["lifetime models"]
    default = tree.parameter_sensitivity(("failure", "failure"), 50.0)
    coarse = tree.parameter_sensitivity(("failure", "failure"), 50.0, 1e-3)
    for event, slopes in default.items():
        for name, value in slopes.items():
            assert coarse[event][name] == pytest.approx(value, rel=1e-4)
    for bad in (0.0, 0.5, -1e-5, "small", True):
        with pytest.raises(ValueError, match="rel_step must be"):
            tree.parameter_sensitivity(("failure", "failure"), 50.0, bad)


# -- levers -------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(event_tree_kinds()))
def test_the_levers_are_what_the_sensitivities_report(name):
    tree = event_tree_kinds()[name]
    levers = tree.levers()
    assert all(isinstance(lever, Lever) for lever in levers)
    outcome = next(iter(tree.sequences.values()))
    reported = tree.parameter_sensitivity(outcome, 50.0)
    assert [(lever.key, lever.name) for lever in levers] == [
        (key, parameter) for key, d in reported.items() for parameter in d
    ]
    own = not isinstance(tree.initiator, FaultTree)
    assert (levers[0].key is None) == own
    for lever in levers:
        low, high = lever.bounds
        assert low <= lever.value <= high
        assert not (lever.discrete or lever.calendar)
        for past in (low - 1.0, high + 1.0):
            if math.isfinite(past):
                with pytest.raises(ValueError, match="cannot be"):
                    tree.with_levers({lever: past})


@pytest.mark.parametrize("name", sorted(event_tree_kinds()))
def test_the_tree_with_a_lever_moved_moves_by_its_sensitivity(name):
    # The two ways agree: each lever's slope, and the tree rebuilt with
    # the lever either side.
    tree = event_tree_kinds()[name]
    outcomes = list(dict.fromkeys(tree.sequences.values()))
    slopes = {o: tree.parameter_sensitivity(o, 50.0) for o in outcomes}
    for lever in tree.levers():
        h = 1e-4 * lever.value
        up, down = (
            tree.with_levers({(lever.key, lever.name): lever.value + step})
            .outcome_frequencies(50.0)
            .frequencies
            for step in (h, -h)
        )
        for outcome in outcomes:
            assert (up[outcome] - down[outcome]) / (2 * h) == pytest.approx(
                slopes[outcome][lever.key][lever.name], rel=1e-4, abs=1e-11
            )


def test_a_lever_moves_a_shared_event_in_every_heading():
    tree = shared_tree()
    moved = tree.with_levers(
        {
            ("power", "p"): 0.05,
            ("detection", "p"): 0.02,
            (None, "frequency"): 1,
        }
    )
    assert moved.frequency == moved.initiator == 1.0
    assert moved.events["power"] == 0.05
    assert moved.headings["detection"] == 0.02
    for name in ("injection", "recirculation"):
        assert moved.headings[name].events["power"] == 0.05
    by_hand = enumerated(moved)
    for path, value in moved.sequence_probabilities().probabilities.items():
        assert value == pytest.approx(float(by_hand[path]), rel=1e-13)
    # The tree it came from is as it was, and a copy moves nothing.
    assert tree.events["power"] == 0.01 and tree.frequency == 0.1
    copy = tree.with_levers({})
    assert copy is not tree
    assert copy.sequence_frequencies() == tree.sequence_frequencies()


def test_the_levers_of_tested_events():
    def tested(interval):
        return {
            "reliability": E([1e-3]),
            "repairability": E([0.1]),
            "inspection": {"interval": interval},
        }

    tree = EventTree(
        1.0,
        [
            ("a", heading("A", ["x"], {"x": tested(100.0)})),
            ("b", heading("B", ["y"], {"y": tested(70.0)})),
        ],
    )
    intervals = {
        lever.key: lever
        for lever in tree.levers()
        if lever.name == "inspection.interval"
    }
    # Its values are at a time, so no lever moves a long run's calendar.
    assert {k: v.value for k, v in intervals.items()} == {"x": 100, "y": 70}
    assert not any(lever.calendar for lever in intervals.values())
    moved = tree.with_levers({intervals["x"]: 80.0})
    assert moved.headings["a"].events["x"]["inspection"]["interval"] == 80.0


def test_a_lever_the_tree_does_not_have():
    tree = shared_tree()
    with pytest.raises(
        ValueError,
        match="'powr' has no levers: it is no "
        "event with a model, or the initiating event .None."
        ".*Did you mean 'power'",
    ):
        tree.with_levers({("powr", "p"): 0.1})
    with pytest.raises(ValueError, match="None has no lever 'rate'"):
        tree.with_levers({(None, "rate"): 0.1})
    with pytest.raises(ValueError, match="'frequency' of None cannot be -1"):
        tree.with_levers({(None, "frequency"): -1.0})
    initiated = event_tree_kinds()["repaired events, an initiator tree"]
    with pytest.raises(ValueError, match="where its frequency is a number"):
        initiated.with_levers({(None, "frequency"): 0.1})


# -- tornado and compare ------------------------------------------------------


@pytest.mark.parametrize("name", COUNTED)
def test_a_tornado_s_ends_by_counting_every_state(name):
    tree = event_tree_kinds()[name]
    outcome = list(tree.sequences.values())[-1]
    result = tree.tornado(outcome, relative=0.5)
    f = tree.frequency
    base = float(counted(tree, outcome))
    assert result.quantity == "outcome_frequency"
    assert result.base_value == pytest.approx(f * base, rel=1e-13)
    assert {row.key for row in result.rows} == {None, *tree.events}
    for row in result.rows:
        for end, value in (
            (row.low, row.value_low),
            (row.high, row.value_high),
        ):
            right = (
                end * base
                if row.key is None
                else f
                * float(counted(_with_event(tree, row.key, end), outcome))
            )
            assert value == pytest.approx(right, rel=1e-12)
        assert row.low == pytest.approx(0.5 * row.base)
    swings = [row.swing for row in result.rows]
    assert swings == sorted(swings, reverse=True)


def test_a_tornado_s_ranges():
    tree = EventTree(0.5, [("a", 0.8), ("b", 0.0)])
    result = tree.tornado(
        ("failure", "failure"), ranges={("a", "p"): (0.7, 1.2)}
    )
    (row,) = [row for row in result.rows if row.key == "a"]
    assert (row.low, row.high, row.cut) == (0.7, 1.0, True)
    assert [skipped["key"] for skipped in result.skipped] == ["b"]
    with pytest.raises(ValueError, match="tornado takes one time t"):
        tree.tornado(("failure", "failure"), X)
    with pytest.raises(ValueError, match="is not an outcome of the event"):
        tree.tornado("lost")


def test_two_designs_compared():
    def design(relief):
        return EventTree(
            0.2,
            [("alarm", 0.1), ("relief", relief)],
            {
                ("success", None): "safe",
                ("failure", "success"): "safe",
                ("failure", "failure"): "release",
            },
        )

    # Two valves, one of which must open, for one.
    pair = heading(
        "shut",
        ["valve 1", "valve 2"],
        {"valve 1": 0.01, "valve 2": 0.02},
        "and",
    )
    gain = design(pair).compare(design(0.01), "release")
    assert gain.method == "exact" and gain.standard_error == 0.0
    right = 0.2 * 0.1 * (0.01 * 0.02 - 0.01)
    assert gain.estimate == pytest.approx(right, rel=1e-13)
    assert gain.lower == gain.upper == gain.estimate
    path = ("failure", "failure")
    assert design(pair).compare(design(0.01), path) == gain
    # At a time, for events with lives.
    lasting = event_tree_kinds()["lifetime models"]
    twice = EventTree(2.0 * lasting.frequency, lasting.headings)
    assert twice.compare(lasting, path, 50.0).estimate == pytest.approx(
        lasting.sequence_frequencies(50.0).frequencies[path], rel=1e-12
    )


def test_what_compare_refuses():
    tree = shared_tree()
    path = ("failure",) * 3
    with pytest.raises(TypeError, match="takes another EventTree"):
        tree.compare(tree.sequence_tree(path), path)
    named = event_tree_kinds()["protection layers (LOPA)"]
    with pytest.raises(
        ValueError, match="'release' is not an outcome of the " "event tree: "
    ):
        tree.compare(named, "release")
    with pytest.raises(ValueError, match="of the event tree compared with"):
        named.compare(tree, "release")
    with pytest.raises(ValueError, match="compare takes one time t"):
        tree.compare(tree, path, X)
    with pytest.raises(ValueError, match="confidence"):
        tree.compare(tree, path, confidence=95)


def test_the_routes_of_what_moves_the_answer():
    report = event_tree_kinds()["a shared support event"].analysis_routes()
    assert report["parameter_sensitivity"].route == routes.NUMERICAL
    for name in (
        "importances",
        "tornado",
        "compare",
        "risk_achievement_worth",
    ):
        assert report[name].route == routes.EXACT
