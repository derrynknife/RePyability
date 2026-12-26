"""``compare`` on fault trees, networks and phased missions: the exact
difference where both values are worked out, and otherwise paired
simulations with common random numbers, as on the diagrams."""

import math
import warnings

import numpy as np
import pytest
import surpyval as surv
from scipy import integrate

from repyability import FaultTree, Network, NonRepairableRBD, PhasedMission
from repyability.rbd import _montecarlo as montecarlo

E, W = surv.Exponential.from_params, surv.Weibull.from_params
OR = {"top": ("or", ["a", "pair"]), "pair": ("and", ["b", "c"])}


def tree(c_alpha=150.0):
    return FaultTree(
        OR,
        {"a": W([400.0, 2.0]), "b": W([100.0, 1.5]), "c": W([c_alpha, 1.5])},
    )


def dynamic(c_alpha=150.0):
    return FaultTree(
        {"top": ("or", ["a", "spare"]), "spare": ("spare", 0.2, ["b", "c"])},
        {"a": W([400.0, 2.0]), "b": W([100.0, 1.5]), "c": W([c_alpha, 1.5])},
    )


def network(c_rate=0.02):
    return Network(
        {
            "a": ("s", "m", E([0.01])),
            "b": ("m", "t", E([0.01])),
            "c": ("s", "t", E([c_rate])),
        },
        "s",
        "t",
    )


def mission(back=30.0):
    unit = W([100.0, 2.0])
    pair = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": unit, "b": unit},
    )
    one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
    return PhasedMission([("out", 40.0, pair), ("back", back, one)])


def independent_error(a: np.ndarray, b: np.ndarray) -> float:
    """The standard error of the difference of two independent means."""
    return math.hypot(
        montecarlo.standard_error(a, False),
        montecarlo.standard_error(b, False),
    )


@pytest.mark.parametrize(
    "build", [tree, dynamic, network, mission], ids=lambda f: f.__name__
)
@pytest.mark.parametrize("method", [None, "simulate"])
def test_a_design_compared_with_itself_is_no_different(build, method):
    gain = build().compare(build(), mc_samples=2000, seed=1, method=method)
    assert gain.estimate == 0.0
    assert gain.lower == gain.upper == 0.0


def test_the_exact_differences_are_those_of_the_values():
    better, worse = tree(300.0), tree()
    gain = better.compare(worse)
    assert gain.method == "exact" and gain.standard_error == 0.0
    assert gain.estimate == pytest.approx(better.mean() - worse.mean())
    at = better.compare(worse, 50.0)
    assert at.estimate == pytest.approx(
        better.top_event_probability(50.0) - worse.top_event_probability(50.0)
    )
    nets = network(0.01).compare(network())
    assert nets.method == "exact"
    assert nets.estimate == pytest.approx(
        network(0.01).mean() - network().mean()
    )
    missions = mission(20.0).compare(mission())
    assert missions.method == "exact"
    assert missions.estimate == pytest.approx(
        mission(20.0).reliability() - mission().reliability()
    )


def test_a_tree_of_probabilities_compares_its_top_events():
    a = FaultTree(OR, {"a": 0.1, "b": 0.2, "c": 0.3})
    b = FaultTree(OR, {"a": 0.1, "b": 0.2, "c": 0.5})
    gain = a.compare(b)
    assert gain.estimate == pytest.approx(
        a.top_event_probability() - b.top_event_probability()
    )
    with pytest.raises(ValueError, match="compared exactly"):
        a.compare(b, method="simulate")


def test_simulated_differences_are_paired():
    # Seeded: each interval covers the exact difference, with a standard
    # error well below that of two independent runs of the same size.
    n = 20_000
    cases = [
        (tree(300.0), tree(), tree(300.0).mean() - tree().mean()),
        (network(0.01), network(), network(0.01).mean() - network().mean()),
    ]
    for better, worse, exact in cases:
        gain = better.compare(worse, mc_samples=n, seed=3, method="simulate")
        assert gain.method == "simulated" and gain.n_samples == n
        assert gain.lower < exact < gain.upper
        apart = independent_error(
            better.random(n, seed=4), worse.random(n, seed=5)
        )
        assert gain.standard_error < 0.6 * apart
    short, long = mission(20.0), mission()
    gain = short.compare(long, mc_samples=n, seed=3, method="simulate")
    exact = short.reliability() - long.reliability()
    assert gain.lower < exact < gain.upper
    apart = math.hypot(
        short.reliability_interval(n, seed=4).standard_error,
        long.reliability_interval(n, seed=5).standard_error,
    )
    assert gain.standard_error < 0.6 * apart


def test_a_dynamic_tree_is_simulated_on_its_own_draws():
    # The difference of the means, as the area between the trees'
    # (integrated) probabilities of the top event not having occurred.
    better, worse = dynamic(300.0), dynamic()
    gain = better.compare(worse, mc_samples=20_000, seed=3)
    assert gain.method == "simulated"
    exact, _ = integrate.quad(
        lambda t: float(better.sf(t)) - float(worse.sf(t)),
        0.0,
        2000.0,
        limit=200,
    )
    assert gain.lower < exact < gain.upper


def test_a_tree_compares_as_its_diagram_does():
    a, b = tree(300.0), tree()
    ours = a.compare(b, mc_samples=5000, seed=11, method="simulate")
    theirs = a.to_rbd().compare(
        b.to_rbd(), mc_samples=5000, seed=11, method="simulate"
    )
    assert ours.to_dict() == theirs.to_dict()


def test_elements_named_differently_are_drawn_apart():
    renamed = FaultTree(
        {"top": ("or", ["x", "pair"]), "pair": ("and", ["b", "c"])},
        {"x": W([400.0, 2.0]), "b": W([100.0, 1.5]), "c": W([150.0, 1.5])},
    )
    gain = renamed.compare(tree(), mc_samples=5000, seed=1, method="simulate")
    assert gain.lower < 0.0 < gain.upper
    other = Network({"x": ("s", "t", E([0.01]))}, "s", "t")
    assert other.compare(network(), mc_samples=2000, seed=1).method == "exact"
    other.compare(network(), mc_samples=2000, seed=1, method="simulate")


@pytest.mark.parametrize(
    "this, other, match",
    [
        (tree(), tree().to_rbd(), "FaultTree.from_rbd"),
        (network(), tree(), "another network"),
        (mission(), tree(), "another mission"),
    ],
)
def test_a_design_of_another_kind_is_refused(this, other, match):
    with pytest.raises(TypeError, match=match):
        this.compare(other)


def test_a_diagram_names_the_tree_conversion():
    with pytest.raises(TypeError, match="to_rbd"):
        tree().to_rbd().compare(tree())


def test_the_mean_takes_no_time():
    with pytest.raises(ValueError, match="leave t out"):
        tree().compare(tree(), 10.0, quantity="mean")


@pytest.mark.parametrize("kind", ["diagram", "network", "tree"])
def test_the_means_of_what_may_never_fail(kind):
    W = surv.Weibull.from_params

    def built(model):
        if kind == "diagram":
            return NonRepairableRBD([("s", "a"), ("a", "t")], {"a": model})
        if kind == "network":
            return Network({"a": ("s", "t", model)}, "s", "t")
        return FaultTree({"top": ("or", ["a"])}, {"a": model})

    fails = built(W([100.0, 2.0]))
    some, others = built(W([100.0, 2.0], lfp_p=0.9)), built(
        W([200.0, 2.0], lfp_p=0.8)
    )
    for options in ({}, {"method": "simulate", "mc_samples": 500, "seed": 1}):
        # Neither mean is finite: their difference is no number.
        with pytest.warns(UserWarning, match="may never fail") as said:
            gain = some.compare(others, **options)
        assert len(said) == 1
        assert said[0].filename == __file__
        assert np.isnan([gain.estimate, gain.lower, gain.upper]).all()
        # One is: the other lasts longer without limit, and that is said.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            more, less = some.compare(fails, **options), fails.compare(
                some, **options
            )
        assert (more.estimate, more.lower, more.upper) == (np.inf,) * 3
        assert (less.estimate, less.lower, less.upper) == (-np.inf,) * 3


def test_mixtures_are_drawn_from_the_uniforms_they_share():
    """A mixture draws its own way, and is compared, paired and followed to
    a rare failure by its quantile function."""
    early = surv.MixtureModel.from_params(
        surv.Weibull, [[50.0, 0.8], [400.0, 3.0]], [0.2, 0.8]
    )
    unit = W([400.0, 2.0])

    def plant(second):
        return NonRepairableRBD(
            [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
            {"a": early, "b": second},
        )

    def links(second):
        return Network(
            {"a": ("s", "t", early), "b": ("s", "t", second)}, "s", "t"
        )

    def flight(second):
        return PhasedMission(
            [("out", 40.0, plant(second)), ("back", 80.0, plant(second))]
        )

    for build in plant, links, flight:
        one, other = build(unit), build(early)
        exact = one.compare(other).estimate
        drawn = one.compare(other, 4000, seed=1, method="simulate")
        assert abs(drawn.estimate - exact) < 4 * drawn.standard_error
        assert one.compare(one, 100, seed=1, method="simulate").estimate == 0

    rbd = plant(unit)
    drawn = rbd.unreliability_interval(1.0, seed=1)
    exact = float(rbd.ff(1.0))
    assert exact < 1e-6
    assert abs(drawn.estimate - exact) < 4 * drawn.standard_error
    lives = rbd.random(4000, seed=1, antithetic=True)
    pairs = lives.reshape(-1, 2).mean(axis=1)
    error = montecarlo.standard_error(pairs, False)
    assert abs(pairs.mean() - rbd.mean()) < 4 * error
    assert error < 0.9 * lives.std() / math.sqrt(len(lives))
    told = rbd.analysis_routes()["random"].reason
    assert "refused" not in told
