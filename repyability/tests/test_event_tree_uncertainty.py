"""How sure an event tree's frequencies are: every draw against every state
of the events enumerated with that draw's own probabilities, one draw of an
event shared by every heading that has it; repaired and fitted events
against the draws a diagram and a fault tree of them make."""

import json

import numpy as np
import pytest
import scipy.stats as st
import surpyval as surv

from repyability import (
    EventTree,
    FaultTree,
    RepairableRBD,
    UncertaintyResult,
)
from repyability.tests.test_event_tree import (
    _with_event,
    enumerated,
    heading,
    shared_tree,
)

E = surv.Exponential.from_params
W = surv.Weibull.from_params
X = np.array([10.0, 50.0])

A = st.uniform(0.01, 0.2)  # pump A's probability of failing
P = st.loguniform(0.001, 0.1)  # the power supply's
F = st.gamma(4, scale=0.025)  # the initiating event's frequency
UNCERTAIN = {
    "pump A": {"p": A},
    "power": {"p": P},
    None: {"frequency": F},
}


def recovered(frequencies):
    """Each draw's probabilities of pump A and the power supply failing and
    its initiating event's frequency, worked back from the frequencies of
    three sequences of the shared tree (detection 0.01, pump B 0.1): with
    everything working, pump A alone failed, and the total."""
    samples = {path: r.samples for path, r in frequencies.items()}
    f = sum(samples.values())
    working = samples["success", "success", "success"]
    odds = samples["success", "failure", "success"] / working
    a = odds / (1.0 + odds)
    return a, 1.0 - working / (f * 0.99 * 0.9 * (1.0 - a)), f


def test_every_draw_is_the_tree_with_that_draw_s_own_probabilities():
    # The power supply is in two headings: the sequences below are right
    # only if both take the same draw of it.
    tree = shared_tree()
    spread = tree.sequence_frequencies_uncertainty(
        uncertainty=UNCERTAIN, n_draws=8, seed=1
    )
    assert list(spread.frequencies) == list(tree.sequences)
    for i, (a, power, f) in enumerate(zip(*recovered(spread.frequencies))):
        drawn = _with_event(_with_event(tree, "pump A", a), "power", power)
        for path, by_hand in enumerated(drawn).items():
            assert spread.frequencies[path].samples[i] == pytest.approx(
                f * float(by_hand), rel=1e-9
            )


def test_the_draws_follow_the_distributions_given():
    # A Sobol sequence's 1,024 points have one in each 1,024th of each
    # parameter's distribution.
    spread = shared_tree().sequence_frequencies_uncertainty(
        uncertainty=UNCERTAIN, n_draws=1024, seed=3, sampling="sobol"
    )
    for values, distribution in zip(recovered(spread.frequencies), (A, P, F)):
        strata = np.floor(np.sort(distribution.cdf(values)) * 1024)
        np.testing.assert_array_equal(strata, np.arange(1024))


def test_an_outcome_s_samples_are_its_sequences_draw_by_draw():
    outcomes = {
        ("success", "success", "success"): "ok",
        ("success", "success", "failure"): "damage",
        ("success", "failure", None): "damage",
        ("failure", None, None): "damage",
    }
    tree = shared_tree(outcomes)
    by_path = tree.sequence_frequencies_uncertainty(
        None, UNCERTAIN, n_draws=50, seed=2
    )
    by_outcome = tree.outcome_frequencies_uncertainty(
        None, UNCERTAIN, n_draws=50, seed=2
    )
    assert by_outcome.sequences == tree.outcome_frequencies().sequences
    for outcome, result in by_outcome.frequencies.items():
        assert isinstance(result, UncertaintyResult)
        np.testing.assert_allclose(
            result.samples,
            sum(
                by_path.frequencies[path].samples
                for path in by_outcome.sequences[outcome]
            ),
            rtol=1e-15,
        )
        # What the tree's own models give, and what the band is.
        assert (
            result.nominal == tree.outcome_frequencies().frequencies[outcome]
        )
        assert (result.n_draws, result.band) == (50, "given")
    assert by_outcome.initiator_frequency == tree.frequency
    json.dumps(by_outcome.to_dict())
    json.dumps(by_path.to_dict())


def test_the_events_draws_do_not_depend_on_the_initiator_s():
    tree = shared_tree()
    events = {k: v for k, v in UNCERTAIN.items() if k is not None}
    alone = tree.sequence_frequencies_uncertainty(
        uncertainty=events, n_draws=20, seed=5
    ).frequencies
    a, power, f = recovered(alone)
    np.testing.assert_allclose(f, 0.1, rtol=1e-14)
    both = recovered(
        tree.sequence_frequencies_uncertainty(
            uncertainty=UNCERTAIN, n_draws=20, seed=5
        ).frequencies
    )
    np.testing.assert_allclose(both[0], a, rtol=1e-9)
    np.testing.assert_allclose(both[1], power, rtol=1e-9)
    # The frequency alone scales every sequence alike.
    scaled = tree.sequence_frequencies_uncertainty(
        uncertainty={None: {"frequency": F}}, n_draws=20, seed=5
    ).frequencies
    for path, value in tree.sequence_probabilities().probabilities.items():
        np.testing.assert_allclose(
            scaled[path].samples / value,
            sum(r.samples for r in scaled.values()),
            rtol=1e-13,
        )


def test_events_given_together_share_each_draw():
    tree = EventTree(1.0, [("a", 0.1), ("b", 0.1)])
    given = {"p": st.uniform(0.0, 1.0)}
    together = tree.sequence_frequencies_uncertainty(
        uncertainty={("a", "b"): given}, n_draws=30, seed=1
    ).frequencies
    p = np.sqrt(together["failure", "failure"].samples)
    np.testing.assert_allclose(
        together["success", "failure"].samples, (1 - p) * p, rtol=1e-12
    )
    apart = tree.sequence_frequencies_uncertainty(
        uncertainty={"a": given, "b": given}, n_draws=30, seed=1
    ).frequencies
    a = sum(apart["failure", b].samples for b in ("success", "failure"))
    b = sum(apart[a, "failure"].samples for a in ("success", "failure"))
    np.testing.assert_allclose(
        apart["failure", "failure"].samples, a * b, rtol=1e-12
    )
    assert abs(a - b).min() > 1e-6


def test_a_list_of_models_and_times():
    # A lifetime event drawn from two models, beside one that is certain:
    # a draw's model, and its initiating event's frequency, are the same
    # at every time asked.
    y = W([200, 1.5])
    tree = EventTree(
        2.0,
        [
            ("a", heading("A", ["x"], {"x": W([100, 2])})),
            ("b", heading("B", ["y"], {"y": y})),
        ],
    )
    models = [W([80, 2]), W([120, 3])]
    lost = ("failure", "failure")
    spread = tree.sequence_frequencies_uncertainty(
        X, {"x": models}, n_draws=40, seed=1
    ).frequencies[lost]
    assert spread.samples.shape == (40, 2)
    np.testing.assert_allclose(
        spread.nominal, 2.0 * W([100, 2]).ff(X) * y.ff(X), rtol=1e-14
    )
    either = np.array([2.0 * m.ff(X) * y.ff(X) for m in models])
    which = np.isclose(spread.samples[:, 0], either[1, 0], rtol=1e-9, atol=0)
    np.testing.assert_allclose(
        spread.samples, either[which.astype(int)], rtol=1e-12
    )
    assert 0 < which.sum() < 40
    both = tree.sequence_frequencies_uncertainty(
        X, {"x": models, None: {"frequency": F}}, n_draws=40, seed=1
    ).frequencies
    f = sum(result.samples for result in both.values())
    np.testing.assert_allclose(f[:, 0], f[:, 1], rtol=1e-14)
    assert np.ptp(f[:, 0]) > 0.01
    np.testing.assert_allclose(
        both[lost].samples, f / 2.0 * spread.samples, rtol=1e-13
    )
    # A probability drawn as a life needs a time, which the tree does not.
    fixed = EventTree(2.0, [("a", 0.1), ("b", 0.25)])
    with pytest.raises(ValueError, match="t is required: a model drawn"):
        fixed.sequence_frequencies_uncertainty(uncertainty={"a": models})


def test_a_repaired_event_is_drawn_as_a_diagram_s_component_is():
    spec = {"reliability": E([0.02]), "repairability": E([0.5])}
    given = {
        "reliability": {"failure_rate": st.uniform(0.01, 0.02)},
        "repairability": {"failure_rate": st.uniform(0.4, 0.2)},
    }
    tree = EventTree(
        3.0,
        [("power", heading("no power", ["diesel"], {"diesel": spec}))]
        + [("alarm", 0.1)],
    )
    diagram = RepairableRBD(
        [("s", "diesel"), ("diesel", "t")], {"diesel": spec}
    )
    up = diagram.point_availability_uncertainty(
        X, {"diesel": given}, n_draws=25, seed=4
    )
    both = tree.outcome_frequencies_uncertainty(
        X, {"diesel": given}, n_draws=25, seed=4
    ).frequencies["failure", "failure"]
    assert up.samples.shape == both.samples.shape == (25, 2)
    np.testing.assert_allclose(
        both.samples, 3.0 * 0.1 * (1.0 - up.samples), rtol=1e-9
    )
    assert np.ptp(both.samples[:, 1]) > 0.0


def fitted_tree():
    """A tree of one heading of two fitted events."""
    rng = np.random.default_rng(1)
    return FaultTree(
        {"top": ("and", ["x", "y"])},
        {
            "x": surv.Weibull.fit(100.0 * rng.weibull(2.0, 40)),
            "y": surv.Exponential.fit(rng.exponential(60.0, 30)),
        },
    )


def test_fitted_events_are_drawn_from_their_fits_as_a_fault_tree_s_are():
    top = fitted_tree()
    tree = EventTree(5.0, [("barrier", top), ("operator", 0.2)])
    fits = {"x": "fit", "y": "fit"}
    by_tree = top.sf_uncertainty(X, fits, n_draws=30, seed=6)
    # By default every fitted event; named, the same.
    for given in (None, fits):
        lost = tree.outcome_frequencies_uncertainty(
            X, given, n_draws=30, seed=6
        ).frequencies["failure", "failure"]
        np.testing.assert_allclose(
            lost.samples, 5.0 * 0.2 * (1.0 - by_tree.samples), rtol=1e-9
        )
        assert lost.band == by_tree.band == "confidence"
    # Beside a distribution given, the band is neither one's.
    mixed = tree.outcome_frequencies_uncertainty(
        X, {"x": "fit", None: {"frequency": F}}, n_draws=5, seed=6
    )
    assert mixed.frequencies["failure", "failure"].band == "mixed"


def test_a_repaired_event_s_fit_is_drawn_by_default():
    rng = np.random.default_rng(2)
    spec = {
        "reliability": surv.Exponential.fit(rng.exponential(50.0, 30)),
        "repairability": E([0.5]),
    }
    tree = EventTree(
        1.0,
        [("power", heading("no power", ["diesel"], {"diesel": spec}))]
        + [("barrier", fitted_tree())],
    )
    default = tree.outcome_frequencies_uncertainty(X, n_draws=10, seed=1)
    named = tree.outcome_frequencies_uncertainty(
        X,
        {"x": "fit", "y": "fit", "diesel": {"reliability": "fit"}},
        n_draws=10,
        seed=1,
    )
    for outcome, result in named.frequencies.items():
        np.testing.assert_array_equal(
            default.frequencies[outcome].samples, result.samples
        )
    # The repaired event's draws move the outcome its own way.
    path = ("failure", "success")
    ratio = default.frequencies[path].samples / (
        default.frequencies["success", "success"].samples
    )
    assert np.ptp(ratio[:, 1]) > 1e-3


@pytest.mark.parametrize(
    "uncertainty, message",
    [
        (None, "No event's model is a surpyval fit"),
        ({}, "Give the uncertain events: uncertainty="),
        ("fit", "Give the uncertain events: uncertainty="),
        ({"pump": {"p": A}}, "'pump' in uncertainty is not an event of the"),
        ({("power", "pump A"): {"p": A}}, "must have the same model"),
        (
            {"power": {"p": A}, ("power",): {"p": A}},
            "Event 'power' is given an uncertainty twice",
        ),
        ({"power": {"q": A}}, "Event 'power'"),
        ({"power": {"p": st.uniform(0.5, 1.0)}}, "Event 'power'"),
        ({None: F}, "has one parameter, its 'frequency'"),
        ({None: "fit"}, "has one parameter, its 'frequency'"),
        ({None: {"rate": F}}, "has one parameter, its 'frequency'"),
        ({None: {"frequency": 0.1}}, "The initiating event"),
        ({None: {"frequency": st.norm(0.0, 1.0)}}, "not finite frequencies"),
    ],
)
def test_an_uncertainty_that_cannot_be_drawn_is_refused(uncertainty, message):
    with pytest.raises(ValueError, match=message):
        shared_tree().outcome_frequencies_uncertainty(
            uncertainty=uncertainty, n_draws=20, seed=1
        )


def test_other_refusals():
    tree = shared_tree()
    given = {"power": {"p": P}}
    with pytest.raises(ValueError, match="n_draws"):
        tree.outcome_frequencies_uncertainty(uncertainty=given, n_draws=0)
    with pytest.raises(ValueError, match="sampling"):
        tree.outcome_frequencies_uncertainty(
            uncertainty=given, sampling="halton"
        )
    with pytest.raises(TypeError, match="n_draws"):
        tree.outcome_frequencies_uncertainty(uncertainty=given, mc_samples=10)
    # A repaired event and one that is not cannot share a draw.
    spec = {"reliability": E([0.02]), "repairability": E([0.5])}
    top = heading(
        "no power", ["diesel", "mains"], {"diesel": spec, "mains": 0.1}
    )
    mixed = EventTree(1.0, [("power", top)])
    with pytest.raises(ValueError, match="must have the same model"):
        mixed.outcome_frequencies_uncertainty(
            X, {("diesel", "mains"): {"p": P}}
        )
    # An initiator that is a tree has its own frequency.
    initiated = EventTree(
        FaultTree({"fire": ("or", ["diesel"])}, {"diesel": spec}),
        [("alarm", 0.1)],
    )
    with pytest.raises(NotImplementedError, match="give the event tree that"):
        initiated.outcome_frequencies_uncertainty(
            uncertainty={None: {"frequency": F}}
        )


def test_none_names_the_initiating_event_alone():
    with pytest.raises(ValueError, match="A heading may not be named None"):
        EventTree(1.0, [(None, 0.1)])
    with pytest.raises(ValueError, match="An event may not be named None"):
        EventTree(1.0, [("a", heading("A", [None], {None: 0.1}))])
