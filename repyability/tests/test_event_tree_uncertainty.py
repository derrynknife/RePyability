"""How sure an event tree's frequencies are: every draw against every state
of the events enumerated with that draw's own probabilities, one draw of an
event shared by every heading that has it; repaired and fitted events
against the draws a diagram and a fault tree of them make; and the
uncertainty that the tree and its headings' trees carry, drawn by default,
kept by levers and saved."""

import json
import warnings

import numpy as np
import pytest
import scipy.stats as st
import surpyval as surv

from repyability import (
    EventTree,
    FaultTree,
    RegressionNode,
    RepairableRBD,
    UncertaintyResult,
    error_factor,
)
from repyability.rbd.ccf import BetaFactor, CCFGroup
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


COSTS = {"ok": 0.0, "damage": 3.0, "loss": 10.0}


def costly_tree(costs=COSTS):
    outcomes = {
        ("success", "success", "success"): "ok",
        ("success", "success", "failure"): "damage",
        ("success", "failure", None): "damage",
        ("failure", None, None): "loss",
    }
    return EventTree(
        shared_tree().initiator,
        list(shared_tree().headings.items()),
        outcomes,
        costs,
    )


def test_the_total_risk_s_samples_are_its_outcomes_draw_by_draw():
    tree = costly_tree()
    ask = {"n_draws": 50, "seed": 2}
    risk = tree.expected_consequence_uncertainty(None, UNCERTAIN, **ask)
    each = tree.outcome_frequencies_uncertainty(None, UNCERTAIN, **ask)
    exact = tree.expected_consequence()
    damage, loss = (each.frequencies[o].samples for o in ("damage", "loss"))
    total = 3.0 * damage + 10.0 * loss
    np.testing.assert_allclose(risk.total.samples, total, rtol=1e-14)
    np.testing.assert_allclose(
        risk.shares["loss"].samples, 10.0 * loss / total, rtol=1e-14
    )
    assert risk.consequences == exact.consequences
    assert (risk.total.n_draws, risk.total.band) == (50, "given")
    assert risk.total.nominal == exact.total
    for name in ("contributions", "shares", "frequencies"):
        spreads, values = getattr(risk, name), getattr(exact, name)
        assert {o: r.nominal for o, r in spreads.items()} == values
    json.dumps(risk.to_dict())


def test_the_total_risk_s_band_against_its_closed_form():
    # 0.01 a year, a fire with the chance p, uniform on 0.05 to 0.15, and
    # then 1 or, one time in five, 5: 0.018 p, whatever the time.
    tree = EventTree(
        0.01,
        [("no ignition", 0.1), ("area clear", 0.2)],
        {
            ("success", None): "dispersed",
            ("failure", "success"): "fire",
            ("failure", "failure"): "fire among people",
        },
        {
            "fire": {"people": 1.0, "cost": 0.0},
            "fire among people": {"people": 5.0, "cost": 2.0},
        },
    )
    ask = dict(
        uncertainty={"no ignition": {"p": st.uniform(0.05, 0.1)}},
        n_draws=4096,
        seed=1,
        sampling="sobol",
    )
    people = tree.expected_consequence_uncertainty(
        np.array([1.0, 2.0]), of="people", **ask
    )
    assert people.total.samples.shape == (4096, 2)
    for q in (0.05, 0.5, 0.95):
        np.testing.assert_allclose(
            np.quantile(people.total.samples, q, axis=0),
            0.018 * (0.05 + 0.1 * q),
            rtol=1e-3,
        )
    # (A share that no draw moves.)
    np.testing.assert_allclose(people.shares["fire"].samples, 0.8 / 1.8)
    cost = tree.expected_consequence_uncertainty(of="cost", **ask)
    np.testing.assert_allclose(cost.total.mean, 0.01 * 0.1 * 0.2 * 2.0, 1e-3)
    with pytest.raises(ValueError, match="'people'.*'cost'"):
        tree.expected_consequence_uncertainty(**ask)


def test_a_tree_with_no_consequences_has_no_total_risk_to_spread():
    with pytest.raises(ValueError, match="consequences"):
        shared_tree().expected_consequence_uncertainty(
            None, UNCERTAIN, n_draws=5
        )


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


def test_two_headings_on_one_regression_share_each_drawn_fit():
    """Two events of one proportional hazards fit at loads 0 and 1: in each
    draw their cumulative hazards are in one ratio at every time."""
    rng = np.random.default_rng(3)
    load = np.repeat([0.0, 1.0], 20)
    fit = surv.WeibullPH.fit(
        100.0 * rng.weibull(2.0, 40) * np.exp(-0.5 * load), load[:, None]
    )
    tree = EventTree(
        1.0,
        [
            (name, heading(f"no {name}", [name], {name: node}))
            for name, node in (
                ("light", RegressionNode(fit, covariates=[0.0])),
                ("heavy", RegressionNode(fit, covariates=[1.0])),
            )
        ],
    )
    f = tree.sequence_frequencies_uncertainty([20.0, 60.0], n_draws=20, seed=1)
    f = {path: result.samples for path, result in f.frequencies.items()}
    both = f["failure", "failure"]
    light = -np.log1p(-(both + f["failure", "success"]))
    heavy = -np.log1p(-(both + f["success", "failure"]))
    ratio = heavy / light
    np.testing.assert_allclose(ratio[:, 0], ratio[:, 1], rtol=1e-9)
    assert np.ptp(ratio[:, 0]) > 0.5  # and it is uncertain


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
        ({"pump": {"p": A}}, "'pump' in uncertainty is not a basic event"),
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
    with pytest.raises(ValueError, match="repaired events alone"):
        mixed.outcome_frequencies_uncertainty(
            X, {("diesel", "mains"): {"p": P}}
        )
    # An initiator that is a tree has its own frequency.
    initiated = EventTree(
        FaultTree({"fire": ("or", ["diesel"])}, {"diesel": spec}),
        [("alarm", 0.1)],
    )
    with pytest.raises(NotImplementedError, match="give that tree their unc"):
        initiated.outcome_frequencies_uncertainty(
            uncertainty={None: {"frequency": F}}
        )


def test_none_names_the_initiating_event_alone():
    with pytest.raises(ValueError, match="A heading may not be named None"):
        EventTree(1.0, [(None, 0.1)])
    with pytest.raises(ValueError, match="An event may not be named None"):
        EventTree(1.0, [("a", heading("A", [None], {None: 0.1}))])


# -- what the trees carry ---------------------------------------------------


def carrying(injection=None, recirculation=None, **given):
    """The shared tree, its two fault trees carrying these uncertainties,
    built with what is ``given`` besides."""
    carried = {"injection": injection, "recirculation": recirculation}
    return EventTree(
        0.1,
        [
            (
                name,
                (
                    FaultTree(
                        model.gates,
                        dict(model.events),
                        uncertainty=carried[name],
                    )
                    if name in carried
                    else model
                ),
            )
            for name, model in shared_tree().headings.items()
        ],
        **given,
    )


POWER = {"power": {"p": P}}


def test_by_default_what_the_trees_carry_is_drawn_each_event_once():
    tree = carrying(
        {"pump A": {"p": A}, **POWER},
        POWER,
        uncertainty={None: {"frequency": F}},
    )
    spread = tree.sequence_frequencies_uncertainty(
        n_draws=1024, seed=3, sampling="sobol"
    ).frequencies
    drawn = recovered(spread)
    for values, distribution in zip(drawn, (A, P, F)):
        strata = np.floor(np.sort(distribution.cdf(values)) * 1024)
        np.testing.assert_array_equal(strata, np.arange(1024))
    # One power supply for both pumps, in every draw.
    for i in range(0, 1024, 200):
        a, power, f = (values[i] for values in drawn)
        at = _with_event(_with_event(tree, "pump A", a), "power", power)
        for path, by_hand in enumerated(at).items():
            assert spread[path].samples[i] == pytest.approx(
                f * float(by_hand), rel=1e-9
            )
    # An uncertainty given is drawn alone.
    a, power, f = recovered(
        tree.sequence_frequencies_uncertainty(
            uncertainty={"pump A": {"p": A}}, n_draws=20, seed=1
        ).frequencies
    )
    np.testing.assert_allclose(power, 0.01, rtol=1e-9)
    np.testing.assert_allclose(f, 0.1, rtol=1e-12)
    assert np.ptp(a) > 0.05


def test_an_event_is_drawn_for_every_heading_whichever_says_so():
    def samples(tree):
        return np.array(
            [
                r.samples
                for r in tree.sequence_frequencies_uncertainty(
                    n_draws=20, seed=1
                ).frequencies.values()
            ]
        )

    both = samples(carrying(POWER, POWER))
    assert np.ptp(both[0]) > 0.0
    np.testing.assert_array_equal(both, samples(carrying(POWER)))
    np.testing.assert_array_equal(both, samples(carrying(None, POWER)))
    np.testing.assert_array_equal(both, samples(carrying(uncertainty=POWER)))
    # The same distribution, from another library, is the same.
    uniform = {"p": surv.Uniform.from_params([0.01, 0.03])}
    alike = carrying(
        {"power": uniform}, {"power": {"p": st.uniform(0.01, 0.02)}}
    )
    np.testing.assert_allclose(
        samples(alike), samples(carrying({"power": uniform})), rtol=1e-14
    )


def test_headings_that_disagree_are_refused_unless_the_tree_settles_it():
    other = {"power": {"p": A}}
    listed = {"power": [surv.FixedEventProbability.from_params(0.1)]}
    for second in (other, listed):
        with pytest.raises(
            ValueError,
            match="Headings 'injection' and 'recirculation' give event "
            "'power' different uncertainties: an event is drawn once",
        ):
            carrying(POWER, second)
        settled = carrying(POWER, second, uncertainty=POWER)
        for path, result in settled.sequence_frequencies_uncertainty(
            n_draws=10, seed=1
        ).frequencies.items():
            np.testing.assert_array_equal(
                result.samples,
                carrying(POWER)
                .sequence_frequencies_uncertainty(n_draws=10, seed=1)
                .frequencies[path]
                .samples,
            )
    # Equal lists of models are one uncertainty.
    carrying(listed, listed)


def test_headings_that_know_unequal_amounts_of_a_life_disagree():
    life = surv.Weibull.from_params([100.0, 2.0])

    def tree(*known):
        return EventTree(
            1.0,
            [
                (
                    i,
                    FaultTree(
                        {"top": ("or", ["x"])},
                        {"x": life},
                        uncertainty={"x": spec},
                    ),
                )
                for i, spec in enumerate(known)
            ],
        )

    scale = {"alpha": st.uniform(90.0, 20.0)}
    both = {**scale, "beta": st.uniform(1.5, 1.0)}
    tree(scale, scale)
    tree(both, both)
    for less, more in ((scale, both), ([life], [life, life])):
        for known in ((less, more), (more, less)):
            with pytest.raises(
                ValueError,
                match="Headings 0 and 1 give event 'x' different uncert",
            ):
                tree(*known)


def pair(first, second, uncertainty=None):
    """Two headings that share x, failing with x and y, and with all of x,
    y and z, of one probability each."""
    x, y, z = ("x", 0.1), ("y", 0.1), ("z", 0.1)
    return EventTree(
        1.0,
        [
            (
                name,
                FaultTree(
                    {name: ("and", [e for e, _ in events])},
                    dict(events),
                    uncertainty=carried,
                ),
            )
            for name, events, carried in (
                ("one", (x, y), first),
                ("two", (x, y, z), second),
            )
        ],
        uncertainty=uncertainty,
    )


def test_events_one_heading_draws_together_are_together_in_all():
    any_p = {"p": st.uniform(0.0, 1.0)}
    tree = pair({("x", "y"): any_p}, {("x", "z"): any_p})
    f = tree.sequence_frequencies_uncertainty(n_draws=30, seed=1).frequencies
    both = f["failure", "failure"].samples  # p ** 3
    one = both + f["failure", "success"].samples  # p ** 2
    np.testing.assert_allclose(both, one**1.5, rtol=1e-12)
    assert np.ptp(one) > 0.1
    # What one heading draws apart, another may not have put together.
    apart = {"x": any_p, "y": any_p}
    for first, second, heading_ in (
        ({("x", "y"): any_p}, apart, "two"),
        (apart, {("x", "y"): any_p}, "one"),
        (apart, {("x", "z", "y"): any_p}, "one"),
    ):
        with pytest.raises(
            ValueError,
            match=f"Heading '{heading_}' draws event 'x' and event 'y' "
            "apart, and another heading draws them together",
        ):
            pair(first, second)
    # The event tree's own stands in place of theirs, for its events.
    settled = pair(
        {("x", "y"): any_p}, {**apart, "z": any_p}, {("x", "y"): any_p}
    )
    f = settled.sequence_frequencies_uncertainty(n_draws=30, seed=1)
    lost = f.frequencies["failure", "failure"].samples  # p ** 2 * z
    one = lost + f.frequencies["failure", "success"].samples
    assert np.ptp(lost / one**1.5) > 0.1


def test_the_fits_that_nothing_names_are_drawn_beside_what_is_carried():
    rows = {"x": {"alpha": st.uniform(90.0, 20.0)}}
    plain = fitted_tree()
    top = FaultTree(plain.gates, dict(plain.events), uncertainty=rows)
    default = EventTree(
        5.0, [("barrier", top)]
    ).outcome_frequencies_uncertainty(X, n_draws=10, seed=1)
    named = EventTree(
        5.0, [("barrier", plain)]
    ).outcome_frequencies_uncertainty(
        X, {**rows, "y": "fit"}, n_draws=10, seed=1
    )
    for outcome, result in named.frequencies.items():
        np.testing.assert_array_equal(
            default.frequencies[outcome].samples, result.samples
        )
        assert default.frequencies[outcome].band == "mixed"


def test_a_repaired_event_s_models_are_uncertain_apart():
    spec = {"reliability": E([0.02]), "repairability": E([0.5])}
    life = {"reliability": {"failure_rate": st.uniform(0.01, 0.02)}}
    repair = {"repairability": {"failure_rate": st.uniform(0.4, 0.2)}}

    def tree(first=None, second=None, uncertainty=None):
        return EventTree(
            1.0,
            [
                (
                    name,
                    FaultTree(
                        {name: ("or", ["diesel", valve])},
                        {"diesel": spec, valve: q},
                        uncertainty=carried,
                    ),
                )
                for name, valve, q, carried in (
                    ("one", "valve 1", 0.1, first),
                    ("two", "valve 2", 0.2, second),
                )
            ],
            uncertainty=uncertainty,
        )

    def lost(tree, **given):
        return (
            tree.sequence_frequencies_uncertainty(
                X, n_draws=10, seed=1, **given
            )
            .frequencies["failure", "failure"]
            .samples
        )

    both = {"diesel": {**life, **repair}}
    drawn = lost(tree(), uncertainty=both)
    # Each of its models from the heading that says something of it, and
    # the whole event from the event tree where that does.
    np.testing.assert_array_equal(
        lost(tree({"diesel": life}, {"diesel": repair})), drawn
    )
    np.testing.assert_array_equal(
        lost(tree({"diesel": repair}, {"diesel": repair}, both)), drawn
    )
    np.testing.assert_array_equal(
        lost(tree({"diesel": repair}, None, {"diesel": life})),
        lost(tree(), uncertainty={"diesel": life}),
    )
    with pytest.raises(ValueError, match="give the reliability of event 'die"):
        tree(
            {"diesel": life},
            {"diesel": {"reliability": {"failure_rate": st.uniform(0.1, 1)}}},
        )


def test_an_initiator_s_tree_is_drawn_through_its_own_events():
    # Two repaired units down together start it: each fails while the
    # other is down.
    def spec(rate, repair):
        return {"reliability": E([rate]), "repairability": E([repair])}

    def frequency(rate):
        down, other = rate / (rate + 0.5), 0.01 / 0.41
        return rate * (1 - down) * other + 0.01 * (1 - other) * down

    fire = FaultTree(
        {"fire": ("and", ["a", "b"])},
        {"a": spec(0.02, 0.5), "b": spec(0.01, 0.4)},
        uncertainty={
            "a": {"reliability": {"failure_rate": st.uniform(0.01, 0.02)}}
        },
    )
    tree = EventTree(fire, [("alarm", 0.1)], uncertainty={"alarm": {"p": A}})
    spread = tree.outcome_frequencies_uncertainty(
        n_draws=64, seed=1, sampling="sobol"
    ).frequencies
    f = sum(result.samples for result in spread.values())
    edges = frequency(np.linspace(0.01, 0.03, 65))
    assert np.all((edges[:-1] < np.sort(f)) & (np.sort(f) < edges[1:]))
    # Beside the headings', on their own, and not where one is given.
    q = spread[("failure",)].samples / f
    np.testing.assert_array_equal(
        np.floor(np.sort(A.cdf(q)) * 64), np.arange(64)
    )
    assert spread[("failure",)].nominal == pytest.approx(0.1 * frequency(0.02))
    assert spread[("failure",)].band == "given"
    given = tree.outcome_frequencies_uncertainty(
        uncertainty={"alarm": {"p": A}}, n_draws=10, seed=1
    ).frequencies
    f = sum(result.samples for result in given.values())
    np.testing.assert_allclose(f, frequency(0.02), rtol=1e-12)
    with pytest.raises(NotImplementedError, match="drawn through its own"):
        EventTree(fire, [("alarm", 0.1)], uncertainty={None: {"frequency": F}})


def test_an_initiator_s_conditions_and_common_cause_are_drawn_too():
    unit = {"reliability": E([0.01]), "repairability": E([0.4])}
    group = CCFGroup(["x", "y"], BetaFactor(0.1))

    def fire(beta=0.1, wind=0.5, uncertainty=None):
        members = (
            group if beta == 0.1 else CCFGroup(["x", "y"], BetaFactor(beta))
        )
        return FaultTree(
            {"fire": ("and", ["leak", "wind"]), "leak": ("and", ["x", "y"])},
            {"x": unit, "y": unit, "wind": wind},
            ccf_groups=[members],
            uncertainty=uncertainty,
        )

    def drawn(uncertainty):
        tree = EventTree(fire(uncertainty=uncertainty), [("alarm", 0.1)])
        spread = tree.outcome_frequencies_uncertainty(
            n_draws=16, seed=1, sampling="sobol"
        ).frequencies
        return np.sort(sum(result.samples for result in spread.values()))

    # The frequency is in proportion to the wind's probability.
    f = drawn({"wind": {"p": st.uniform(0.2, 0.4)}})
    q = 0.5 * f / fire().system_failure_frequency()
    np.testing.assert_array_equal(np.floor((q - 0.2) / 0.4 * 16), range(16))
    # A unit's fit is drawn by default, and the band is its.
    rng = np.random.default_rng(1)
    fitted = {
        **unit,
        "reliability": surv.Exponential.fit(rng.exponential(9, 30)),
    }
    begun = EventTree(
        FaultTree({"fire": ("or", ["x"])}, {"x": fitted}), [("alarm", 0.1)]
    ).outcome_frequencies_uncertainty(n_draws=5, seed=1)
    begun = begun.frequencies[("failure",)]
    assert np.ptp(begun.samples) > 0.0 and begun.band == "confidence"
    # And grows with the share of failures that take both units.
    f = drawn({group: {"beta": st.uniform(0.1, 0.8)}})
    edges = np.array(
        [
            fire(beta).system_failure_frequency()
            for beta in np.linspace(0.1, 0.9, 17)
        ]
    )
    assert np.all((edges[:-1] < f) & (f < edges[1:]))


def test_levers_drop_the_uncertainty_of_what_they_move():
    share = {("pump A", "pump B"): {"p": A}}
    tree = EventTree(
        0.1,
        [
            (
                "injection",
                FaultTree(
                    {"no injection": ("or", ["pump A", "power"])},
                    {"pump A": 0.1, "power": 0.01},
                    uncertainty=POWER,
                ),
            ),
            (
                "recirculation",
                heading(
                    "no recirculation",
                    ["pump B", "power"],
                    {"pump B": 0.1, "power": 0.01},
                ),
            ),
        ],
        uncertainty={**share, None: {"frequency": F}},
    )

    def carried(tree):
        return (
            tree.uncertainty,
            tree.headings["injection"].uncertainty,
            tree._pool.uncertainty,
        )

    both = {**share, **POWER}
    own = {**share, None: {"frequency": F}}
    assert carried(tree) == (own, POWER, both)
    moved = tree.with_levers({("power", "p"): 0.02})
    assert carried(moved) == (own, {}, share)
    left = {"pump B": {"p": A}}
    moved = tree.with_levers({("pump A", "p"): 0.2})
    assert carried(moved) == (
        {**left, None: {"frequency": F}},
        POWER,
        {**left, **POWER},
    )
    moved = tree.with_levers({(None, "frequency"): 0.2})
    assert carried(moved) == (share, POWER, both)
    # Nothing moved, nothing lost; and the tree itself is as it was.
    assert carried(tree.with_levers({})) == carried(tree) == (own, POWER, both)


def test_the_tree_saves_and_loads_the_uncertainty_it_carries():
    ef = error_factor(3, mean=0.01)
    share = {("pump A", "pump B"): {"p": surv.Beta.from_params([2, 18])}}
    frequency = {None: {"frequency": surv.Gamma.from_params([4, 40])}}
    tree = carrying({"power": {"p": ef}}, uncertainty={**frequency})
    d = json.loads(json.dumps(tree.to_dict()))
    assert d["version"] == 2
    again = EventTree.from_dict(d)
    assert list(again.uncertainty) == [None]
    assert list(again.headings["injection"].uncertainty) == ["power"]
    for sampling in ("random", "sobol"):
        a, b = (
            t.outcome_frequencies_uncertainty(
                n_draws=32, seed=2, sampling=sampling
            ).frequencies
            for t in (tree, again)
        )
        for outcome, result in a.items():
            np.testing.assert_array_equal(b[outcome].samples, result.samples)
    # Events given together are together again.
    pumps = EventTree(
        0.1,
        [("pump A", 0.1), ("pump B", 0.1)],
        uncertainty=share,
        consequences={("failure", "failure"): 1.0},
    )
    again = EventTree.from_json(pumps.to_json())
    assert list(again.uncertainty) == [("pump A", "pump B")]
    assert again.consequences == pumps.consequences
    # A tree that carries none is saved as it always was, and one whose
    # headings alone do keeps it in their own saved forms.
    assert "version" not in shared_tree().to_dict()
    d = carrying(POWER_SAVED).to_dict()
    assert "uncertainty" not in d and "version" not in d
    with pytest.raises(NotImplementedError, match="surpyval"):
        carrying(uncertainty=POWER).to_dict()


POWER_SAVED = {"power": {"p": error_factor(3, mean=0.01)}}


def test_an_uncertainty_is_checked_when_the_tree_is_built():
    with pytest.raises(TypeError, match="uncertainty must be a dict"):
        carrying(uncertainty="fit")
    for given, message in (
        ({"pump": {"p": A}}, "'pump' in uncertainty is not a basic event"),
        ({"power": {"q": A}}, "Event 'power'"),
        ({"power": {"p": 0.1}}, "needs a quantile"),
        ({None: F}, "has one parameter, its 'frequency'"),
        ({None: {"frequency": 0.1}}, "needs a quantile"),
        ({"power": "fit"}, "Event 'power'"),
    ):
        with pytest.raises(ValueError, match=message):
            carrying(uncertainty=given)
    with pytest.raises(TypeError):
        EventTree(0.1, [("a", 0.1)], None, None, POWER)
    # None, or nothing, is no uncertainty.
    for nothing in (None, {}):
        tree = carrying(uncertainty=nothing)
        assert tree.uncertainty == {}
        with pytest.raises(ValueError, match="trees carry no uncertainty"):
            tree.outcome_frequencies_uncertainty()


def test_what_the_draws_leave_out_or_rest_on_is_warned_about():
    # Two events of one fit, one of them drawn: the other stays as fitted.
    rng = np.random.default_rng(1)
    fit = surv.Exponential.fit(rng.exponential(60.0, 30))
    top = FaultTree(
        {"top": ("and", ["x", "y"])},
        {"x": fit, "y": fit},
        uncertainty={"x": "fit"},
    )
    tree = EventTree(1.0, [("barrier", top)])
    with pytest.warns(UserWarning, match="Event 'x' is drawn without 'y'"):
        tree.outcome_frequencies_uncertainty(50.0, n_draws=5, seed=1)
    # A frequency known to within a factor of 100: its mean is in draws
    # seldom made.
    wide = EventTree(
        0.1,
        [("a", 0.1)],
        uncertainty={None: {"frequency": error_factor(100, mean=0.1)}},
    )
    with pytest.warns(
        UserWarning, match="mean of the frequency of at least one outcome"
    ) as said:
        wide.outcome_frequencies_uncertainty(n_draws=1000, seed=1)
    assert len(said) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        carrying(POWER).sequence_frequencies_uncertainty(n_draws=1000, seed=1)
