"""A system's failure density (``df``), each element's part in it
(``reliability_rate``) and its hazard rate, of a diagram, a fault tree and a
network, which share the functions that work them out.

A system's density is the sum over its elements of how fast its probability
of failing rises with the element's, times the element's own density. No
difference of the system's probability is taken, so a small density beside a
large probability keeps its digits, and one that begins at an instant is the
one just after it. Checked against closed forms, and with common-cause groups
against every combination of their causes, worked out with exact fractions."""

import functools
import itertools
import math
from fractions import Fraction

import numpy as np
import pytest
import surpyval as surv

from repyability import (
    MGL,
    AlphaFactor,
    BetaFactor,
    CCFGroup,
    FaultTree,
    Network,
    NonRepairableRBD,
    RepeatedNode,
    StandbyModel,
)
from repyability.rbd import _ccf_modules
from repyability.rbd.modular import Decomposition
from repyability.tests import catalogue

# The groups here are asked for late in life on purpose.
pytestmark = pytest.mark.filterwarnings(
    "ignore:Common-cause group:UserWarning"
)

E, W = surv.Exponential.from_params, surv.Weibull.from_params
#: To a relative tolerance alone: many of the values are tiny.
close = functools.partial(pytest.approx, abs=0.0)


def joined(a, b, beside=False):
    """A diagram of ``a`` and ``b`` in line, or beside each other."""
    if beside:
        return [("s", a), ("s", b), (a, "t"), (b, "t")]
    return [("s", a), (a, b), (b, "t")]


def made(system, lives, beside=False):
    """The two elements ``lives`` in line (or beside each other), as a
    diagram, a fault tree or a network."""
    a, b = lives
    if system == "diagram":
        return NonRepairableRBD(joined(a, b, beside), lives)
    if system == "tree":
        return FaultTree({"top": ("and" if beside else "or", [a, b])}, lives)
    ends = (("s", "t"), ("s", "t")) if beside else (("s", "m"), ("m", "t"))
    links = {n: (*at, lives[n]) for n, at in zip((a, b), ends)}
    return Network(links, "s", "t")


SYSTEMS = ("diagram", "tree", "network")


# -- small densities ----------------------------------------------------------


@pytest.mark.parametrize("system", SYSTEMS)
def test_a_small_density_beside_a_constant_share(system):
    # A part that wears, F(t) = 1 - exp(-(t / 1000)^4), in line with one that
    # has failed with a chance of 0.2: 0.8 of its density, 3.2e-12 an hour
    # after an hour, where a difference of the system's 0.2 has no digits.
    worn, stuck = W([1000.0, 4.0]), surv.FixedEventProbability.from_params(0.2)
    system = made(system, {"a": worn, "b": 0.2 if system == "tree" else stuck})
    t = np.array([1.0, 30.0, 900.0, 5000.0])
    hazard = 4e-3 * (t / 1000.0) ** 3
    right = 0.8 * hazard * np.exp(-((t / 1000.0) ** 4))
    np.testing.assert_allclose(system.df(t), right, rtol=1e-12)
    np.testing.assert_allclose(system.hf(t), hazard, rtol=1e-12)


def test_a_small_density_of_a_group_beside_a_constant_share():
    # The same of two alike beside each other, a tenth of their failures
    # shared, and by an hour hardly begun: P(both failed) = b Q + (1 - b Q)
    # ((1 - b) Q)^2.
    lives = {n: W([1000.0, 4.0]) for n in "ab"}
    groups = [CCFGroup(["a", "b"], BetaFactor(0.1))]
    stuck = surv.FixedEventProbability.from_params(0.2)
    edges = [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")]
    diagram = NonRepairableRBD(edges, {**lives, "c": stuck}, ccf_groups=groups)
    tree = FaultTree(
        {"top": ("or", ["both", "c"]), "both": ("and", ["a", "b"])},
        {**lives, "c": 0.2},
        ccf_groups=groups,
    )
    t = np.array([1.0, 30.0, 300.0])
    q = -np.expm1(-((t / 1000.0) ** 4))
    density = 4e-3 * (t / 1000.0) ** 3 * (1.0 - q)
    slope = 0.1 + 1.62 * q * (1.0 - 0.1 * q) - 0.081 * q**2
    for system in (diagram, tree):
        np.testing.assert_allclose(
            system.df(t), 0.8 * slope * density, rtol=1e-12
        )


def test_the_last_of_three_copies_to_fail():
    # Late in life: three alike side by side, each left with a chance of
    # exp(-20) at 20,000 h, 2e-9.
    rate, t = 1e-3, 20000.0
    copies = RepeatedNode(E([rate]), 3, "parallel")
    rbd = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": copies})
    left = math.exp(-rate * t)
    assert rbd.sf(t) == close(left * (3 - 3 * left + left**2), rel=1e-12)
    right = 3 * rate * left * (1 - left) ** 2
    assert rbd.df(t) == close(right, rel=1e-6)


def test_a_wear_process_late_in_life():
    # Wear that by t is of a gamma distribution of shape 0.0755586 t, and
    # fails a unit at a level: of the units, 2e-19 are left at 1,500 h, and
    # they fail at a rate of 0.0747923 an hour (mpmath, 40 digits).
    lives = {"a": catalogue.wear()}
    rbd = NonRepairableRBD([("s", "a"), ("a", "t")], lives)
    for system in (rbd, FaultTree({"top": ("or", ["a"])}, lives)):
        assert system.hf(1500.0) == close(0.07479229069617, rel=1e-7)


# -- as a life starts ---------------------------------------------------------


@pytest.mark.parametrize("system", SYSTEMS)
def test_as_two_lives_in_line_begin(system):
    # Each fails from 1,000 h on at 1e-3 an hour: 0.002 an hour between them
    # from just after 1,000 h, and nothing before.
    lives = {n: E([1e-3], gamma=1000.0) for n in "ab"}
    pair = made(system, lives)
    t = np.array([999.9999, 1000.0, 1000.0001, 1500.0])
    right = 0.002 * (t >= 1000.0)
    np.testing.assert_allclose(pair.hf(t), right, rtol=1e-12)
    left = np.exp(-0.002 * np.maximum(t - 1000.0, 0.0))
    np.testing.assert_allclose(pair.df(t), right * left, rtol=1e-12)


@pytest.mark.parametrize("dead", [0.0, 0.1])
def test_as_a_life_in_a_diagram_of_its_own_begins(dead):
    # A tenth of it, or none, dead on arrival at 0, and the others from
    # 100 h on: nothing between.
    lives = {"a": E([0.01], gamma=100.0, f0=dead)}
    inner = NonRepairableRBD([("s", "a"), ("a", "t")], lives)
    outer = NonRepairableRBD([("s", "x"), ("x", "t")], {"x": inner})
    t = np.array([0.0, 99.9999, 100.0, 150.0])
    right = (1.0 - dead) * np.array([0.0, 0.0, 0.01, 0.01 * math.exp(-0.5)])
    for rbd in (inner, outer):
        np.testing.assert_allclose(rbd.df(t), right, rtol=1e-12)


def test_soon_after_a_life_with_an_infinite_density_begins():
    # s after 100 h, F = 1 - exp(-(s / 1000)^0.4), but for how near to 100
    # the numbers next to it are.
    lives = {"a": W([1000.0, 0.4], gamma=100.0)}
    rbd = NonRepairableRBD([("s", "a"), ("a", "t")], lives)
    t = 100.0 + np.array([1e-5, 1e-3, 1.0])
    z = ((t - 100.0) / 1000.0) ** 0.4
    right = 0.4 * z / (t - 100.0) * np.exp(-z)
    np.testing.assert_allclose(rbd.df(t), right, rtol=1e-12)


@pytest.mark.parametrize("offset", [0.0, 100.0])
@pytest.mark.parametrize("system", SYSTEMS)
def test_as_two_lives_that_fail_at_once_begin(system, offset):
    # Beside each other, both have failed s after their start with a chance
    # that begins as (s / 1000)^(a + b), a and b the Weibull shapes: each has
    # an infinite density there, and cannot matter yet.
    for a, b, right in (
        (0.5, 0.5, 1e-3),
        (0.3, 0.7, 1e-3),
        (0.4, 0.4, np.inf),
        (0.2, 0.9, 0.0),
        (0.6, 0.6, 0.0),
    ):
        lives = {
            "a": W([1000.0, a], gamma=offset),
            "b": W([1000.0, b], gamma=offset),
        }
        pair = made(system, lives, beside=True)
        # (The numbers next to 100 are only so near to it.)
        assert pair.df(offset) == close(right, rel=1e-5)
        assert pair.hf(offset) == close(right, rel=1e-5)
        if offset:
            assert pair.df(99.9999) == 0.0


@pytest.mark.parametrize("written", [False, True])
def test_as_a_group_begins(monkeypatch, written):
    # Two pairs in line that fail from 100 h on at 1e-3 an hour each, a tenth
    # of it a pair together: 0.0019 an hour for a pair just after 100 h, and
    # nothing before.
    monkeypatch.setattr(_ccf_modules, "COMBINATIONS", 0 if written else 64)
    lives = {n: E([1e-3], gamma=100.0) for n in "abcd"}
    groups = [
        CCFGroup(p, BetaFactor(0.1, basis="rate"))
        for p in (["a", "b"], ["c", "d"])
    ]
    tree = FaultTree({"top": ("or", list("abcd"))}, lives, ccf_groups=groups)
    diagram = NonRepairableRBD(
        itertools.pairwise("sabcdt"), lives, ccf_groups=groups
    )
    for system in (diagram, tree):
        assert system.df(100.0) == close(0.0038, rel=1e-12)
        assert system.hf(100.0) == close(0.0038, rel=1e-12)
        assert system.df(99.9999) == 0.0
        right = 0.0038 * math.exp(-0.0038 * 50.0)
        assert system.df(150.0) == close(right, rel=1e-12)
    # The pairs are the only parts of the diagram's.
    parts = diagram.reliability_rate(100.0).node_rate
    assert parts == close(
        {("a", "b"): -0.0019, ("c", "d"): -0.0019}, rel=1e-12
    )


@pytest.mark.parametrize("shape, right", [(0.5, np.inf), (1.0, 1.0), (2.0, 0)])
def test_a_share_dead_on_arrival_is_no_density(shape, right):
    # At 0 a unit with 5% dead on arrival has failed with a chance of 0.05,
    # which is no rate: alone, and in a diagram that is another's part.
    unit = W([1000.0, shape], f0=0.05)
    single = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
    nested = NonRepairableRBD([("s", "x"), ("x", "t")], {"x": single})
    for system in (single, nested):
        assert system.df(0.0) == close(0.95 * 1e-3 * right, rel=1e-9)


def test_as_a_bayesian_fit_begins():
    # Two as likely: 1e-3 an hour with 10% dead on arrival, or 2e-3 with
    # 30%. At 0 (0.9e-3 + 1.4e-3) / 2 an hour fail.
    draws = surv.bayes.BayesianParametric.from_draws
    names = ["failure_rate", "f0"]
    fit = draws(surv.Exponential, [[1e-3, 0.1], [2e-3, 0.3]], names)
    rbd = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": fit})
    assert rbd.sf(0.0) == close(0.8, rel=1e-12)
    assert rbd.df(0.0) == close(1.15e-3, rel=1e-12)
    # Two of F(t) = c sqrt(t) as t falls to 0, c = (1/20 + 1/30) / 2, each
    # at an infinite rate: beside each other, c^2 between them.
    fit = draws(surv.Weibull, [[400.0, 0.5], [900.0, 0.5]])
    pair = made("diagram", {"a": fit, "b": fit}, beside=True)
    assert pair.df(0.0) == close((1 / 24) ** 2, rel=1e-6)


@pytest.mark.parametrize("system", SYSTEMS)
def test_two_beside_each_other_a_few_dead_on_arrival(system):
    # The first to fail is dead on arrival, one in 10,000, and the other
    # fails next: 2 f0 (1 - f0) / 1000 at 0, a tiny part of it, but the 5e-9
    # an hour that the two would have a little later are much of a
    # difference taken there.
    unit = E([1e-3], f0=1e-4)
    pair = made(system, {"a": unit, "b": unit}, beside=True)
    right = 2.0 * 1e-4 * 0.9999 * 1e-3
    assert pair.df(0.0) == close(right, rel=1e-12)
    assert pair.hf(0.0) == close(right / (1.0 - 1e-8), rel=1e-12)


@pytest.mark.parametrize("shape, right", [(0.5, np.inf), (1.0, 2.0), (1.5, 0)])
def test_a_life_with_no_density_of_its_own_begins(shape, right):
    # Two copies in line, whose first failure begins as a power of the time.
    pair = RepeatedNode(W([1000.0, shape]), 2, "series")
    rbd = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": pair})
    assert rbd.df(0.0) == close(1e-3 * right, rel=1e-6)


def test_a_group_of_units_gives_its_own():
    # One of two that run together is dead on arrival (1 in 20) or both are,
    # which is no part of the density of the pair, in the pair or beside it.
    unit = E([1e-3], f0=0.05)
    pair = StandbyModel([unit, unit], dormancy_factor=1.0)
    rbd = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": pair})
    t = np.array([0.0, 10.0, 3000.0])
    alive = 0.95 * np.exp(-1e-3 * t)
    right = 2e-3 * alive * (1.0 - alive)
    np.testing.assert_allclose(rbd.df(t), right, rtol=1e-12)
    # With one that always fails at 30 it may fail at that instant, and
    # refuses: its chance of having failed is differenced.
    fixed = surv.ExactEventTime.from_params([30.0])
    mixed = StandbyModel([E([0.02]), fixed], dormancy_factor=1.0)
    with pytest.raises(NotImplementedError, match="at one given instant"):
        mixed.df(40.0)
    rbd = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": mixed})
    t = np.array([10.0, 30.0, 40.0])
    right = 0.02 * np.exp(-0.02 * t) * (t >= 30.0)
    np.testing.assert_allclose(rbd.df(t), right, rtol=1e-9)


def test_a_life_that_ends_at_a_fixed_time():
    # One that fails at 30 beside one that fails at 0.02 an hour: nothing
    # until then, however near, and just after it all is up to the other. In
    # line, nothing is left after it.
    lives = {"a": surv.ExactEventTime.from_params([30.0]), "b": E([0.02])}
    either = made("diagram", lives, beside=True)
    x = np.array([np.nextafter(30.0, 0.0), 30.0, 40.0])
    right = 0.02 * np.exp(-0.02 * x)
    np.testing.assert_allclose(either.df(x), right * (x >= 30), rtol=1e-12)
    both = made("diagram", lives)
    np.testing.assert_allclose(both.df(x), right * (x < 30), rtol=1e-12)


# -- each kind of life --------------------------------------------------------


@pytest.fixture(scope="module")
def kinds():
    """The catalogue's diagrams and fault trees whose density is worked
    out."""
    diagrams = catalogue.nonrepairable_kinds()
    trees = catalogue.fault_tree_kinds()
    systems = {
        **{("diagram", kind): rbd for kind, rbd in diagrams.items()},
        **{("tree", kind): tree for kind, tree in trees.items()},
    }
    return {
        name: system
        for name, system in systems.items()
        if system.analysis_routes()["df"].route in ("exact", "numerical")
    }


def test_the_density_of_every_kind_of_life(kinds):
    # Against a difference of the system's own probability, of whichever end
    # keeps its digits, at times when its lives fail.
    assert len(kinds) > 25
    x = np.array([20.0, 60.0, 150.0])
    h = 1e-4 * x
    for name, system in kinds.items():
        if name == ("diagram", "joint"):  # (a second for each time)
            continue
        works, fails = (
            (at(x + h) - at(x - h)) / (2 * h) for at in (system.sf, system.ff)
        )
        change = np.where(system.ff(x) < 0.5, fails, -works)
        density = system.df(x)
        np.testing.assert_allclose(
            density, change, rtol=1e-4, atol=1e-12, err_msg=str(name)
        )
        hazard = density / system.sf(x)
        np.testing.assert_allclose(system.hf(x), hazard, rtol=1e-12)


def test_which_densities_are_exact():
    # Those made of the lives' own densities are. One that a model does not
    # give is worked out by differences of its probability, and the route
    # says whose.
    unit, wear = W([1000.0, 1.5]), catalogue.wear()
    fixed = surv.ExactEventTime.from_params([30.0])
    copies = RepeatedNode(unit, 2, "parallel")
    seen = surv.KaplanMeier.fit(np.arange(1.0, 11.0))
    inner = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": copies})
    whole = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
    exact = {
        "a unit": unit,
        "a fixed life": fixed,
        "wear": wear,
        "a diagram": whole,
        "a group": StandbyModel([unit, unit], dormancy_factor=1.0),
    }
    for name, life in exact.items():
        for system in SYSTEMS:
            route = made(system, {"a": life, "b": unit}).analysis_routes()
            assert route["df"].route == route["hf"].route == "exact", name
    differenced = {
        "copies": copies,
        "a diagram": inner,
        "one at 30": StandbyModel([unit, fixed], dormancy_factor=1.0),
    }
    for name, life in differenced.items():
        for system in SYSTEMS:
            lives = {name: life, "unit": unit}
            route = made(system, lives).analysis_routes()["df"]
            assert route.route == "numerical"
            assert f"['{name}']" in route.reason
    # A group's that is a numerical integral is its own too.
    spare = StandbyModel([unit, unit])
    for system in SYSTEMS:
        lives = {"spare": spare, "unit": unit}
        route = made(system, lives).analysis_routes()["df"]
        assert route.route == "numerical"
        assert route.nodes == ("spare",)
        assert "differences" not in route.reason
    for system in ("tree", "network"):
        route = made(system, {"seen": seen, "unit": unit}).analysis_routes()
        assert route["df"].route == "numerical"
        assert "['seen']" in route["df"].reason
    groups = [CCFGroup(["a", "b"], BetaFactor(0.1))]
    lives = {"a": unit, "b": unit}
    tree = FaultTree({"top": ("and", ["a", "b"])}, lives, ccf_groups=groups)
    pair = NonRepairableRBD(joined("a", "b", True), lives, ccf_groups=groups)
    for system in (pair, tree):
        assert system.analysis_routes()["df"].route == "exact"


# -- common-cause groups ------------------------------------------------------


def together(one, other):
    """The chance of each set of trains that two independent causes, or sets
    of causes, fail between them, and how fast it rises, from those of
    each."""
    out: dict = {}
    for (a, (p, dp)), (b, (q, dq)) in itertools.product(
        one.items(), other.items()
    ):
        chance, rise = out.get(a | b, (0, 0))
        out[a | b] = chance + p * q, rise + dp * q + p * dq
    return out


def failed(shares, how, life, t, moving=True):
    """The chance of each set of three alike that have failed by ``t``, and
    how fast it rises (or with their lives held), by their causes: ``shares``
    of their failures for each one's own, each pair's and the three's, by
    ``how`` they are split."""
    scale, shape = life
    hazard = (t / scale) ** shape
    rate = shape / t * hazard if moving else 0.0
    trains = [frozenset(s) for k in (1, 2, 3) for s in triples(k)]
    causes = {}
    for struck in trains:
        c = shares[len(struck) - 1]
        if how == "rate":
            still = math.exp(-c * hazard)
            chance, rise = -math.expm1(-c * hazard), c * rate * still
        else:
            chance = -c * math.expm1(-hazard)
            rise = c * rate * math.exp(-hazard)
        causes[struck] = Fraction(chance), Fraction(rise)
    if how == "exclusive":  # of the shared causes, one strikes at the most
        shared = {s: causes.pop(s) for s in trains if len(s) > 1}
        chance, rise = (sum(of) for of in zip(*shared.values()))
        apart = [{frozenset(): (1 - chance, -rise), **shared}]
    else:
        apart = []
    apart += [
        {frozenset(): (1 - chance, -rise), struck: (chance, rise)}
        for struck, (chance, rise) in causes.items()
    ]
    return functools.reduce(together, apart)


def triples(k):
    return itertools.combinations("123", k)


SPLITS = [
    (BetaFactor(0.1), (0.9, 0.0, 0.1), "exclusive"),
    (BetaFactor(0.1, basis="rate"), (0.9, 0.0, 0.1), "rate"),
    (MGL(0.2, 0.3), (0.8, 0.07, 0.06), "independent"),
    (MGL(0.2, 0.3, shocks="exclusive"), (0.8, 0.07, 0.06), "exclusive"),
    (MGL(0.2, 0.3, basis="rate"), (0.8, 0.07, 0.06), "rate"),
    # (No independent causes do as these do: see _as_independent.)
    (MGL(0.2, 0.0, shocks="exclusive"), (0.8, 0.1, 0.0), "exclusive"),
    (AlphaFactor([0.9, 0.06, 0.04]), (0.9, 0.03, 0.04), "independent"),
    (AlphaFactor([0.9, 0.06, 0.04], basis="rate"), (0.9, 0.03, 0.04), "rate"),
]


@pytest.mark.parametrize("written", [False, True], ids=["given", "written"])
@pytest.mark.parametrize("model, shares, how", SPLITS, ids=repr)
def test_a_group_of_each_kind_of_component(
    monkeypatch, model, shares, how, written
):
    # Three trains of a pump and a valve, any one enough, the three pumps in
    # a group and the three valves: whether each group is conditioned on, or
    # its causes are written out as events of their own.
    monkeypatch.setattr(_ccf_modules, "COMBINATIONS", 0 if written else 64)
    pump, valve = (1000.0, 1.5), (3000.0, 0.8)
    parts = [(i, "p" + i, "v" + i) for i in "123"]
    lives = {p: W([*pump]) for _, p, _ in parts}
    lives |= {v: W([*valve]) for _, _, v in parts}
    pumps, valves = tuple(p for _, p, _ in parts), tuple(v for *_, v in parts)
    groups = [CCFGroup(list(names), model) for names in (pumps, valves)]
    diagram = NonRepairableRBD(
        [edge for _, p, v in parts for edge in (("s", p), (p, v), (v, "t"))],
        lives,
        ccf_groups=groups,
    )
    tree = FaultTree(
        {
            "top": ("and", ["t" + i for i, _, _ in parts]),
            **{"t" + i: ("or", [p, v]) for i, p, v in parts},
        },
        lives,
        ccf_groups=groups,
    )
    for t in (0.5, 300.0, 1500.0):
        right = {}
        for names, moving in ((pumps, (True, False)), (valves, (False, True))):
            each = [
                failed(shares, how, life, t, moves)
                for life, moves in zip((pump, valve), moving)
            ]
            _, right[names] = together(*each)[frozenset("123")]
        density = float(sum(right.values()))
        assert diagram.df(t) == close(density, rel=1e-11)
        assert tree.df(t) == close(density, rel=1e-11)
        rates = diagram.reliability_rate(t)
        assert rates.rate == close(-density, rel=1e-11)
        assert rates.node_rate == close(
            {names: -float(part) for names, part in right.items()}, rel=1e-11
        )


@pytest.mark.parametrize("written", [False, True])
def test_what_a_density_takes(monkeypatch, written):
    # A bridge's five in two groups, whose causes have ten outcomes between
    # them: the bridge is gone down from its end to its parts twice (from the
    # chances that it works and that it fails), every outcome at once, or the
    # causes written out as events of their own.
    monkeypatch.setattr(_ccf_modules, "COMBINATIONS", 0 if written else 64)
    edges = [("s", "a"), ("s", "b"), ("a", "d"), ("b", "e"), ("a", "c")]
    edges += [("b", "c"), ("c", "d"), ("c", "e"), ("d", "t"), ("e", "t")]
    groups = [
        CCFGroup(["a", "b", "c"], MGL(0.2, 0.3)),
        CCFGroup(["d", "e"], BetaFactor(0.1)),
    ]
    lives = {n: W([1000.0, 1.5]) for n in "abcde"}
    rbd = NonRepairableRBD(edges, lives, ccf_groups=groups)
    made = []
    kept = Decomposition._core_gradient

    def counted(self, *args):
        made.append(1)
        return kept(self, *args)

    monkeypatch.setattr(Decomposition, "_core_gradient", counted)
    x = np.array([100.0, 900.0])
    density = rbd.df(x)
    assert len(made) == 2
    h = 1e-4 * x
    change = (rbd.sf(x - h) - rbd.sf(x + h)) / (2 * h)
    np.testing.assert_allclose(density, change, rtol=1e-6)
