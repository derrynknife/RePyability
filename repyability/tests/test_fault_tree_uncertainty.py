"""A fault tree's numbers with their uncertainty: a lognormal error factor
(``error_factor``), the band of the top event probability
(``top_event_probability_uncertainty``), and the uncertainty a tree
carries (``FaultTree(uncertainty=)``), which its methods draw by default,
``with_levers`` keeps for the events it leaves, and ``to_dict`` saves.

The bands are checked against closed forms (products of lognormals are
lognormal) and moments worked out by hand; what the Open-PSA documents
hold of it is checked in ``test_fault_tree_open_psa.py``.
"""

import json
import warnings

import numpy as np
import pytest
import scipy.stats as st
import surpyval as surv

from repyability import (
    MGL,
    BetaFactor,
    CCFGroup,
    FaultTree,
    Network,
    NonRepairableRBD,
    error_factor,
)
from repyability.fault_tree import LEVELS_VERSION

Z95 = st.norm.ppf(0.95)
E, W = surv.Exponential.from_params, surv.Weibull.from_params


def sigma_of(ef):
    return np.log(ef) / Z95


# -- the error factor -------------------------------------------------------


@pytest.mark.parametrize("ef", [1.5, 3.0, 10.0, 100.0])
@pytest.mark.parametrize("level", [0.9, 0.95, 0.99])
def test_an_error_factor_is_the_level_percentile_over_the_median(ef, level):
    by_median = error_factor(ef, median=2e-4, level=level)
    assert by_median.qf(0.5) == pytest.approx(2e-4, rel=1e-12)
    assert by_median.qf(level) == pytest.approx(2e-4 * ef, rel=1e-12)
    assert by_median.qf(1 - level) == pytest.approx(2e-4 / ef, rel=1e-12)
    by_mean = error_factor(ef, mean=2e-4, level=level)
    assert by_mean.mean() == pytest.approx(2e-4, rel=1e-12)
    assert by_mean.qf(level) / by_mean.qf(0.5) == pytest.approx(ef, rel=1e-12)


def test_the_error_factor_of_a_published_data_table():
    """NASA, Fault Tree Handbook with Aerospace Applications (2002), Table
    7-1: a rate of 2.55E-05 (the mean), a median of 6.58E-06 and an error
    factor of 15."""
    rate = error_factor(15, median=6.58e-6)
    assert f"{rate.mean():.2E}" == "2.55E-05"
    assert f"{error_factor(15, mean=2.55e-5).qf(0.5):.2E}" == "6.58E-06"


@pytest.mark.parametrize(
    "ef, given, match",
    [
        (1.0, {"mean": 1e-3}, "ef must be an error factor.*above 1"),
        (0.5, {"mean": 1e-3}, "ef must be"),
        (np.inf, {"mean": 1e-3}, "ef must be"),
        ("3", {"mean": 1e-3}, "ef must be.*got '3'"),
        (True, {"mean": 1e-3}, "ef must be"),
        (3, {}, "one of median= and mean="),
        (3, {"mean": 1e-3, "median": 1e-3}, "one of median= and mean="),
        (3, {"mean": 0.0}, "mean must be a positive, finite number, got 0.0"),
        (3, {"median": -1e-3}, "median must be a positive"),
        (3, {"median": "1e-3"}, "median must be a positive"),
        (3, {"mean": 1e-3, "level": 0.5}, "level must be.*above 0.5"),
        (3, {"mean": 1e-3, "level": 95}, "level must be.*below 1, got 95"),
    ],
)
def test_a_bad_error_factor_is_refused(ef, given, match):
    with pytest.raises(ValueError, match=match):
        error_factor(ef, **given)


def test_an_error_factor_serves_a_diagram_and_a_network_too():
    drawn = {"a": {"failure_rate": error_factor(3, median=1e-3)}}
    rbd = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": E([1e-3])})
    network = Network({"a": ("s", "t", E([1e-3]))}, "s", "t")
    for system in (rbd, network):
        result = system.sf_uncertainty(
            100.0, drawn, n_draws=2**12, seed=1, sampling="sobol"
        )
        # The reliability falls as the rate rises: its 5th percentile is
        # at the rate's 95th.
        assert result.percentile(5) == pytest.approx(np.exp(-0.3), rel=1e-3)
        assert result.median == pytest.approx(np.exp(-0.1), rel=1e-4)


# -- the band of the top event probability ----------------------------------

TWO = {"no flow": ("and", ["pump 1", "pump 2"])}
PUMPS = {"pump 1": 1e-3, "pump 2": 1e-3}
SHARED = {("pump 1", "pump 2"): {"p": error_factor(3, mean=1e-3)}}


def test_two_events_on_one_number_have_its_square():
    """The square of a lognormal is lognormal, of twice its ``mu`` and
    ``sigma`` (Choi, "An Analytical SOKC Solver for Log-normal
    Distribution", Transactions of the Korean Nuclear Society Spring
    Meeting, 2018, the two identical valves): its mean is ``p ** 2
    exp(sigma ** 2)``, and its percentiles the squares of its own."""
    tree = FaultTree(TWO, PUMPS)
    band = tree.top_event_probability_uncertainty(
        uncertainty=SHARED, n_draws=2**14, seed=1, sampling="sobol"
    )
    sigma = sigma_of(3)
    median = 1e-6 * np.exp(-(sigma**2))
    assert band.nominal == pytest.approx(1e-6, rel=1e-12)
    assert band.mean == pytest.approx(1e-6 * np.exp(sigma**2), rel=2e-3)
    assert band.median == pytest.approx(median, rel=1e-3)
    assert band.percentile(95) == pytest.approx(median * 9, rel=5e-3)
    assert band.percentile(5) == pytest.approx(median / 9, rel=5e-3)
    assert band.band == "given"


def test_the_mean_states_its_standard_error():
    """The spread of the draws over the root of their number, over which
    the mean of the square misses its closed form by a few at most."""
    tree = FaultTree(TWO, PUMPS)
    n = 2**14
    band = tree.top_event_probability_uncertainty(
        uncertainty=SHARED, n_draws=n, seed=2
    )
    assert band.mean_se == pytest.approx(
        np.std(band.samples, ddof=1) / np.sqrt(n), rel=1e-12
    )
    right = 1e-6 * np.exp(sigma_of(3) ** 2)
    assert abs(band.mean - right) < 4 * band.mean_se
    times = FaultTree(TWO, {e: W([100, 2]) for e in PUMPS})
    spread = {tuple(PUMPS): {"alpha": st.uniform(90, 20)}}
    over_time = times.top_event_probability_uncertainty(
        [0.0, 10.0, 50.0], spread, n_draws=100, seed=1
    )
    assert over_time.mean_se == pytest.approx(
        np.std(over_time.samples, axis=0, ddof=1) / 10, rel=1e-12
    )


def test_a_mean_that_rests_on_few_draws_says_so():
    """The square of a number with an error factor of 10 has its mean in
    draws made once in hundreds: a thousand draws' mean and its standard
    error are both rough, and the call says so. With an error factor of 3
    it says nothing (a warning is an error here)."""
    tree = FaultTree(TWO, PUMPS)
    wide = {("pump 1", "pump 2"): {"p": error_factor(10, mean=1e-3)}}
    with pytest.warns(
        UserWarning,
        match="rests on few of the 1000 draws: they are worth .* equal ones",
    ) as said:
        tree.top_event_probability_uncertainty(uncertainty=wide, seed=1)
    assert [w.filename for w in said] == [__file__]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tree.top_event_probability_uncertainty(uncertainty=SHARED, seed=1)


def test_two_events_on_numbers_of_their_own_have_the_product():
    """Drawn apart, the mean of the product is the product of the means,
    and the product's ``sigma`` the root of the sum of the squares."""
    tree = FaultTree(TWO, PUMPS)
    each = {"p": error_factor(3, mean=1e-3)}
    band = tree.top_event_probability_uncertainty(
        uncertainty={"pump 1": each, "pump 2": each},
        n_draws=2**14,
        seed=1,
        sampling="sobol",
    )
    sigma = sigma_of(3)
    assert band.mean == pytest.approx(1e-6, rel=3e-3)
    assert band.percentile(95) == pytest.approx(
        1e-6 * np.exp(-(sigma**2) + Z95 * np.sqrt(2) * sigma), rel=5e-3
    )


def test_the_band_is_one_less_the_reliability_s_and_keeps_small_digits():
    lives = {"a": E([1e-9]), "b": E([1e-9]), "c": 1e-20}
    tree = FaultTree(
        {"top": ("or", ["ab", "c"]), "ab": ("and", ["a", "b"])}, lives
    )
    drawn = [E([rate]) for rate in (1e-9, 3e-9, 7e-9)]
    times = np.array([1.0, 1e3])
    fails = tree.top_event_probability_uncertainty(
        times, {("a", "b"): drawn}, n_draws=20, seed=5
    )
    works = tree.sf_uncertainty(times, {("a", "b"): drawn}, n_draws=20, seed=5)
    rates = np.array([1e-9, 3e-9, 7e-9])
    exact = {
        rate: (-np.expm1(-rate * times)) ** 2 * (1 - 1e-20) + 1e-20
        for rate in rates
    }
    for row, sf in zip(fails.samples, works.samples):
        # Each draw is one of the three, to its own last digits, of a
        # probability near 1e-18 that one less the reliability loses.
        off = [np.max(np.abs(row / exact[rate] - 1)) for rate in rates]
        assert min(off) < 1e-12
        np.testing.assert_allclose(sf, 1 - row, rtol=1e-15)
    np.testing.assert_allclose(fails.nominal, exact[1e-9], rtol=1e-12)


def test_the_band_with_a_common_cause_group():
    """Two pumps of a group: the top event is the shared cause's ``beta
    p`` or both their own ``((1 - beta) p) ** 2``, whose mean is known
    from the moments of ``beta`` and of ``p``."""
    group = CCFGroup(["pump 1", "pump 2"], BetaFactor(0.1))
    beta = surv.Beta.from_params([2.0, 18.0])
    tree = FaultTree(TWO, PUMPS, ccf_groups=[group])
    band = tree.top_event_probability_uncertainty(
        uncertainty={**SHARED, group: {"beta": beta}},
        n_draws=2**13,
        seed=2,
        sampling="sobol",
    )
    p, p2 = 1e-3, 1e-6 * np.exp(sigma_of(3) ** 2)
    b, b2 = 0.1, 0.1**2 + 0.1 * 0.9 / 21
    # P = b p + (1 - b p) ((1 - b) p / (1 - b p)) ** 2, to the third order.
    mean = b * p + (1 - 2 * b + b2) * p2
    assert band.mean == pytest.approx(mean, rel=2e-3)


def test_the_band_over_a_list_of_models_and_a_time():
    tree = FaultTree({"top": ("or", ["a", "b"])}, {"a": E([1e-3]), "b": 0.01})
    models = [E([1e-3]), E([2e-3])]
    band = tree.top_event_probability_uncertainty(
        [[10.0, 20.0], [30.0, 40.0]], {"a": models}, n_draws=9, seed=1
    )
    assert band.samples.shape == (9, 2, 2)
    t = np.array([[10.0, 20.0], [30.0, 40.0]])
    rows = {
        tuple(np.round(row.ravel(), 12)) for row in band.samples
    }  # each draw is one of the two models
    assert rows == {
        tuple(np.round((1 - 0.99 * np.exp(-r * t)).ravel(), 12))
        for r in (1e-3, 2e-3)
    }


def test_the_band_s_time_is_named_t():
    tree = FaultTree({"top": ("or", ["a"])}, {"a": E([1e-3])})
    drawn = {"a": [E([1e-3])]}
    for method in (
        tree.top_event_probability_uncertainty,
        tree.sf_uncertainty,
    ):
        with pytest.raises(ValueError, match="^t is required"):
            method(uncertainty=drawn)
        with pytest.raises(TypeError, match="^t must be"):
            method("10", drawn)


def test_a_draw_outside_a_probability_s_range_is_refused_not_cut():
    tree = FaultTree({"top": ("or", ["a"])}, {"a": 0.3})
    wide = {"a": {"p": error_factor(10, mean=0.3)}}
    with pytest.raises(
        ValueError, match=r"outside its range \(0, 1\), in \d+ of 1000 draws"
    ):
        tree.top_event_probability_uncertainty(uncertainty=wide, seed=1)


# -- the uncertainty a tree carries -----------------------------------------


def carrying():
    """A tree with every form of uncertainty it can carry."""
    pumps = CCFGroup(["p1", "p2"], BetaFactor(0.1))
    valves = CCFGroup(["v1", "v2", "v3"], MGL(0.2, 0.3))
    fitted = surv.Weibull.fit(np.linspace(200.0, 1800.0, 40))
    return FaultTree(
        {
            "top": ("or", ["pumps", "valves", "supply", "relay", "motor"]),
            "pumps": ("and", ["p1", "p2"]),
            "valves": ("vote", 2, ["v1", "v2", "v3"]),
        },
        {
            "p1": 0.01,
            "p2": 0.01,
            "v1": E([1e-4]),
            "v2": E([1e-4]),
            "v3": E([1e-4]),
            "supply": 1e-3,
            "relay": W([3000.0, 2.0]),
            "motor": fitted,
        },
        ccf_groups=[pumps, valves],
        uncertainty={
            "supply": {"p": error_factor(10, mean=1e-3)},
            ("p1", "p2"): {
                "p": surv.Beta.from_params([2.0, 198.0]),
                "ccf_beta": surv.Beta.from_params([2.0, 18.0]),
            },
            ("v1", "v2", "v3"): {
                "failure_rate": surv.Gamma.from_params([2.0, 2e4])
            },
            valves: [MGL(0.2, 0.3), MGL(0.1, 0.5)],
            "relay": [W([3000.0, 2.0]), W([2500.0, 1.8])],
            "motor": "fit",
        },
    )


# A probability split past the 0.1 it is meant for says so, in the search
# for a time: these compare one draw with the same draw.
@pytest.mark.filterwarnings("ignore:Common-cause group")
@pytest.mark.parametrize(
    "name, args",
    [
        ("top_event_probability_uncertainty", (100.0,)),
        ("sf_uncertainty", ([50.0, 100.0],)),
        ("time_to_reliability_uncertainty", (0.95,)),
        ("bx_life_uncertainty", (5.0,)),
    ],
)
def test_the_methods_draw_what_the_tree_carries(name, args):
    tree = carrying()
    bare = FaultTree(tree.gates, tree.events, ccf_groups=tree.ccf_groups)
    assert bare.uncertainty == {}
    own = getattr(tree, name)(*args, n_draws=20, seed=3)
    given = getattr(bare, name)(*args, tree.uncertainty, n_draws=20, seed=3)
    np.testing.assert_array_equal(own.samples, given.samples)
    np.testing.assert_array_equal(own.nominal, given.nominal)
    assert np.all(own.std > 0.0)


def test_the_mean_time_draws_what_the_tree_carries():
    gates = {"top": ("or", ["a", "b"])}
    events = {"a": E([1e-3]), "b": W([900.0, 2.0])}
    drawn = {"a": {"failure_rate": error_factor(3, mean=1e-3)}}
    own = FaultTree(gates, events, uncertainty=drawn).mean_uncertainty(
        n_draws=6, seed=2
    )
    given = FaultTree(gates, events).mean_uncertainty(drawn, n_draws=6, seed=2)
    np.testing.assert_array_equal(own.samples, given.samples)
    assert own.std > 0.0


def test_another_uncertainty_given_is_drawn_alone():
    tree = FaultTree(TWO, PUMPS, uncertainty=SHARED)
    bare = FaultTree(TWO, PUMPS)
    other = {"pump 1": {"p": surv.Uniform.from_params([1e-3, 2e-3])}}
    a = tree.top_event_probability_uncertainty(uncertainty=other, seed=3)
    b = bare.top_event_probability_uncertainty(uncertainty=other, seed=3)
    np.testing.assert_array_equal(a.samples, b.samples)


def test_the_other_values_are_of_the_events_own_numbers():
    tree = FaultTree(TWO, PUMPS, uncertainty=SHARED)
    bare = FaultTree(TWO, PUMPS)
    assert tree.top_event_probability() == bare.top_event_probability()
    assert tree.birnbaum_importance() == bare.birnbaum_importance()
    assert tree.ranked_cut_sets() == bare.ranked_cut_sets()


def test_by_default_a_fit_not_named_is_drawn_too():
    life = surv.Exponential.fit(np.linspace(100.0, 3000.0, 30))
    gates = {"top": ("or", ["a", "b"])}
    events = {"a": 1e-3, "b": life}
    named = {"a": {"p": error_factor(3, mean=1e-3)}}
    tree = FaultTree(gates, events, uncertainty=named)
    both = tree.top_event_probability_uncertainty(10.0, seed=4)
    given = FaultTree(gates, events).top_event_probability_uncertainty(
        10.0, {**named, "b": "fit"}, seed=4
    )
    np.testing.assert_array_equal(both.samples, given.samples)
    # A fit the tree gives an uncertainty of its own keeps it.
    own = {"b": {"failure_rate": error_factor(3, mean=1e-3)}}
    alone = FaultTree(gates, events, uncertainty=own)
    given = FaultTree(gates, events).top_event_probability_uncertainty(
        10.0, own, seed=4
    )
    np.testing.assert_array_equal(
        alone.top_event_probability_uncertainty(10.0, seed=4).samples,
        given.samples,
    )


def test_a_group_s_own_parameters_and_its_members_fit_are_both_drawn():
    """The default's fit of a group's members does not take the place of
    what the tree carries for the group's own model, under the same
    names."""
    life = surv.Exponential.fit(np.linspace(100.0, 3000.0, 30))
    group = CCFGroup(["a", "b"], BetaFactor(0.1))
    beta = {"beta": surv.Beta.from_params([2.0, 18.0])}
    named = {("a", "b"): {f"ccf_{k}": v for k, v in beta.items()}}
    gates = {"top": ("and", ["a", "b"])}
    events = {"a": life, "b": life}
    tree = FaultTree(gates, events, ccf_groups=[group], uncertainty=named)
    own = tree.top_event_probability_uncertainty(100.0, seed=6, n_draws=50)
    given = FaultTree(gates, events, ccf_groups=[group])
    both = given.top_event_probability_uncertainty(
        100.0, {("a", "b"): "fit", group: beta}, seed=6, n_draws=50
    )
    np.testing.assert_array_equal(own.samples, both.samples)


@pytest.mark.parametrize(
    "uncertainty, error, match",
    [
        ([1], TypeError, "uncertainty must be a dict of the uncertain"),
        (
            {"valve": {"p": st.beta(1, 9)}},
            ValueError,
            "'valve' in uncertainty is not a basic event of the tree",
        ),
        (
            {"no flow": {"p": st.beta(1, 9)}},
            ValueError,
            "'no flow' in uncertainty is not a basic event",
        ),
        ({(): {"p": st.beta(1, 9)}}, ValueError, "empty tuple.*no event"),
        (
            {"pump 1": {"q": st.beta(1, 9)}},
            ValueError,
            r"Event 'pump 1': \['q'\] are not parameters",
        ),
        (
            {"pump 1": st.beta(1, 9)},
            ValueError,
            r"under the name of the parameter it is of, \{'p': distr",
        ),
        ({"pump 1": {"p": 0.1}}, ValueError, "needs a quantile function"),
        ({"pump 1": "fit"}, ValueError, "Event 'pump 1': 'fit' draws from"),
        ({"pump 1": {}}, ValueError, "no parameter distributions given"),
        (
            {
                "pump 1": {"p": st.beta(1, 9)},
                ("pump 1", "pump 2"): {"p": st.beta(1, 9)},
            },
            ValueError,
            "Event 'pump 1' is given an uncertainty twice",
        ),
        (
            {("pump 1", "other"): {"p": st.beta(1, 9)}},
            ValueError,
            "share their uncertainty, so they must have the same model",
        ),
    ],
)
def test_a_bad_uncertainty_is_refused_when_the_tree_is_built(
    uncertainty, error, match
):
    with pytest.raises(error, match=match):
        FaultTree(
            {"no flow": ("or", ["pumps", "other"]), "pumps": TWO["no flow"]},
            {**PUMPS, "other": 0.2},
            uncertainty=uncertainty,
        )


def test_a_group_s_members_are_uncertain_together():
    group = CCFGroup(["pump 1", "pump 2"], BetaFactor(0.1))
    with pytest.raises(ValueError, match="Events.*are a common-cause group"):
        FaultTree(
            TWO,
            PUMPS,
            ccf_groups=[group],
            uncertainty={"pump 1": {"p": st.beta(1, 9)}},
        )
    with pytest.raises(ValueError, match=r"\['gamma'\] are not parameters"):
        FaultTree(
            TWO,
            PUMPS,
            ccf_groups=[group],
            uncertainty={group: {"gamma": st.beta(1, 9)}},
        )


def test_levers_keep_the_uncertainty_of_what_they_leave():
    tree = carrying()
    moved = tree.with_levers({("supply", "p"): 5e-4})
    assert "supply" in tree.uncertainty and "supply" not in moved.uncertainty
    left = {k for k in moved.uncertainty if not isinstance(k, CCFGroup)}
    assert left == {("p1", "p2"), ("v1", "v2", "v3"), "relay", "motor"}
    assert {k for k in moved.uncertainty if isinstance(k, CCFGroup)} == set(
        moved.ccf_groups
    )
    band = moved.top_event_probability_uncertainty(100.0, n_draws=5, seed=1)
    assert band.nominal == moved.top_event_probability(100.0)
    # One of two events on one number: the other keeps it.
    pumps = FaultTree(TWO, PUMPS, uncertainty=SHARED)
    better = pumps.with_levers({("pump 1", "p"): 1e-4})
    assert list(better.uncertainty) == ["pump 2"]
    # A group is moved whole.
    both = tree.with_levers({(("p1", "p2"), "ccf_beta"): 0.05})
    assert ("p1", "p2") not in both.uncertainty
    assert tree.ccf_groups[0] not in both.uncertainty


# -- saving it --------------------------------------------------------------


@pytest.mark.filterwarnings("ignore:Common-cause group")
def test_a_tree_saves_and_loads_the_uncertainty_it_carries():
    tree = carrying()
    saved = tree.to_json()
    again = FaultTree.from_json(saved)
    assert json.loads(saved)["version"] == 2
    assert [k for k in again.uncertainty if not isinstance(k, CCFGroup)] == [
        k for k in tree.uncertainty if not isinstance(k, CCFGroup)
    ]
    assert [g.members for g in again.uncertainty if isinstance(g, CCFGroup)]
    a = tree.top_event_probability_uncertainty(300.0, n_draws=60, seed=8)
    b = again.top_event_probability_uncertainty(300.0, n_draws=60, seed=8)
    np.testing.assert_array_equal(a.samples, b.samples)
    assert again.to_json() == saved


def test_a_tuple_of_an_event_s_name_is_saved_as_one_event():
    name = ("train", 1)
    tree = FaultTree(
        {"top": ("or", [name, "b"])},
        {name: 0.1, "b": 0.1},
        uncertainty={name: {"p": surv.Beta.from_params([1.0, 9.0])}},
    )
    again = FaultTree.from_json(tree.to_json())
    assert list(again.uncertainty) == [name]
    np.testing.assert_array_equal(
        again.top_event_probability_uncertainty(seed=1, n_draws=5).samples,
        tree.top_event_probability_uncertainty(seed=1, n_draws=5).samples,
    )


def test_a_tree_without_uncertainty_saves_as_it_did():
    saved = FaultTree(TWO, PUMPS).to_dict()
    assert "version" not in saved and "uncertainty" not in saved


def test_a_later_version_is_refused():
    saved = FaultTree(TWO, PUMPS, uncertainty=SHARED).to_dict()
    for version in (LEVELS_VERSION + 1, "2"):
        with pytest.raises(ValueError, match="saved by a later version"):
            FaultTree.from_dict({**saved, "version": version})


def test_a_distribution_not_surpyval_s_is_not_saved():
    tree = FaultTree(TWO, PUMPS, uncertainty={"pump 1": {"p": st.beta(1, 9)}})
    tree.top_event_probability_uncertainty(n_draws=3)
    with pytest.raises(
        NotImplementedError, match="distribution of 'p'.*one of surpyval's"
    ):
        tree.to_dict()


# -- trees of repaired events -----------------------------------------------


def repaired():
    life, repair = E([1e-3]), E([0.1])
    return FaultTree(
        {"top": ("or", ["pair", "c"]), "pair": ("and", ["a", "b"])},
        {
            "a": {"reliability": life, "repairability": repair},
            "b": {"reliability": life, "repairability": repair},
            "c": {"reliability": E([1e-4]), "repairability": E([0.1])},
        },
        uncertainty={
            ("a", "b"): {
                "reliability": {"failure_rate": error_factor(3, mean=1e-3)},
                "repairability": {"failure_rate": error_factor(2, mean=0.1)},
            },
            "c": {"failure_rate": error_factor(10, mean=1e-4)},
        },
    )


def test_repaired_events_uncertainty_is_the_diagram_s():
    tree = repaired()
    diagram = tree.to_repairable_rbd()
    band = diagram.mean_availability_uncertainty(
        tree.uncertainty, n_draws=2**10, seed=1, sampling="sobol"
    )
    assert 1.0 - band.nominal == pytest.approx(
        tree.mean_unavailability(), rel=1e-6
    )
    for method in (
        tree.top_event_probability_uncertainty,
        tree.sf_uncertainty,
    ):
        with pytest.raises(
            NotImplementedError, match="point_availability_uncertainty"
        ):
            method(10.0)
    again = FaultTree.from_json(tree.to_json())
    same = again.to_repairable_rbd().mean_availability_uncertainty(
        again.uncertainty, n_draws=2**10, seed=1, sampling="sobol"
    )
    np.testing.assert_array_equal(band.samples, same.samples)


def test_repaired_and_other_events_carry_theirs_apart():
    life = {"reliability": E([1e-3]), "repairability": E([0.1])}
    events = {"a": life, "b": 1e-3}
    gates = {"top": ("or", ["a", "b"])}
    given = {
        "a": {"repairability": {"failure_rate": error_factor(2, mean=0.1)}},
        "b": {"p": error_factor(3, mean=1e-3)},
    }
    tree = FaultTree(gates, events, uncertainty=given)
    assert FaultTree.from_json(tree.to_json()).uncertainty.keys() == {"a", "b"}
    with pytest.raises(ValueError, match="repaired events are given together"):
        FaultTree(gates, events, uncertainty={("a", "b"): given["b"]})
    with pytest.raises(ValueError, match="no preventive.duration model"):
        FaultTree(
            gates,
            events,
            uncertainty={"a": {"preventive.duration": given["b"]}},
        )


def test_a_tree_with_not_or_dynamic_gates_carries_it_and_says_so():
    for gate in ({"g": ("not", ["a"])}, {"g": ("pand", ["a", "b"])}):
        events = {"a": E([1e-3]), "b": E([1e-3])}
        tree = FaultTree(
            {"top": ("or", ["g", "b"]), **gate},
            events,
            uncertainty={"a": {"failure_rate": error_factor(3, mean=1e-3)}},
        )
        assert FaultTree.from_json(tree.to_json()).uncertainty.keys() == {"a"}
        with pytest.raises(NotImplementedError):
            tree.top_event_probability_uncertainty(10.0)
