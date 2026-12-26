"""Shocks that fail each member with a probability (`shock_nodes`):
against the alpha-factor group by rate for exponential members, closed
forms for members of other lives at their own ages, and the draws."""

from itertools import product
from math import comb, exp

import numpy as np
import pytest
import surpyval as surv

from repyability import (
    AlphaFactor,
    BetaFactor,
    CCFGroup,
    MissionPhase,
    NonRepairableRBD,
    PhasedMission,
    Shocks,
    shock_nodes,
)

X = np.array([0.0, 100.0, 3000.0, 20000.0])


def parallel(names):
    return [("s", n) for n in names] + [(n, "t") for n in names]


def aged(model, age, x):
    return np.exp(-(model.Hf(age + x) - model.Hf(age)))


@pytest.mark.parametrize("p", [0.15, 0.4, 1.0])
@pytest.mark.parametrize("lethal", [0.0, 7e-6])
def test_exponential_members_are_an_alpha_factor_group_by_rate(p, lethal):
    """A member fails at rate ``own + rate p`` (plus the lethal shocks'),
    and the cause of each set of ``j`` members is the share ``rate p^j (1
    - p)^(m - j)`` of it: the alpha-factor model by rate, with ``alpha_j =
    C(m - 1, j - 1)`` times that share (staggered testing)."""
    own, rate, m = 1e-4, 3e-5, 3
    names = list("abc")
    total = own + rate * p + lethal
    share = {j: rate * p**j * (1 - p) ** (m - j) for j in range(1, m + 1)}
    share[1] += own
    share[m] += lethal
    alphas = [comb(m - 1, j - 1) * share[j] / total for j in range(1, m + 1)]
    assert sum(alphas) == pytest.approx(1.0, rel=1e-14)
    group = NonRepairableRBD(
        parallel(names),
        {n: surv.Exponential.from_params([total]) for n in names},
        k={"t": 2},
        ccf_groups=[CCFGroup(names, AlphaFactor(alphas, basis="rate"))],
    )
    edges, nodes = shock_nodes(
        parallel(names),
        {n: surv.Exponential.from_params([own]) for n in names},
        names,
        rate,
        p,
        lethal_rate=lethal,
    )
    written = NonRepairableRBD(edges, nodes, k={"t": 2})
    assert written.sf(X) == pytest.approx(group.sf(X), rel=1e-12, abs=0)
    assert written.ff(X) == pytest.approx(group.ff(X), rel=1e-12, abs=0)
    assert written.mean() == pytest.approx(group.mean(), rel=1e-9)


def test_lethal_shocks_alone_are_the_beta_factor_by_rate():
    own, lethal = 9e-5, 1e-5
    names = ["p1", "p2"]
    edges, nodes = shock_nodes(
        parallel(names),
        {n: surv.Exponential.from_params([own]) for n in names},
        names,
        rate=0.0,
        lethal_rate=lethal,
    )
    group = NonRepairableRBD(
        parallel(names),
        {n: surv.Exponential.from_params([own + lethal]) for n in names},
        ccf_groups=[
            CCFGroup(names, BetaFactor(lethal / (own + lethal), basis="rate"))
        ],
    )
    assert NonRepairableRBD(edges, nodes).sf(X) == pytest.approx(
        group.sf(X), rel=1e-12, abs=0
    )
    # One cause: an exponential node after each member, the second a
    # repeat of the first.
    assert len(nodes) == 4


def test_members_of_different_lives_and_ages_against_the_closed_form():
    """A parallel pair: the cause of both has not struck, and each member
    has survived its own life from its age and the cause of it alone."""
    one = surv.Weibull.from_params([8000.0, 2.5])
    two = surv.LogNormal.from_params([9.0, 0.7])
    rate, p = 2e-5, 0.6
    names = ["p1", "p2"]
    edges, nodes = shock_nodes(
        parallel(names), {"p1": one, "p2": two}, names, rate, p
    )
    rbd = NonRepairableRBD(edges, nodes)
    both = np.exp(-rate * p * p * X)
    alone = np.exp(-rate * p * (1 - p) * X)
    for a1, a2 in ((0.0, 0.0), (6000.0, 1000.0)):
        r1, r2 = aged(one, a1, X) * alone, aged(two, a2, X) * alone
        closed = both * (1 - (1 - r1) * (1 - r2))
        assert rbd.sf_given_state(X, {"p1": a1, "p2": a2}) == pytest.approx(
            closed, rel=1e-12, abs=0
        )
    assert rbd.sf(X) == pytest.approx(
        rbd.sf_given_state(X, {}), rel=1e-15, abs=0
    )


def test_two_of_three_against_every_combination_of_causes():
    """Sum over which of the seven causes have struck by ``x``."""
    life = surv.Weibull.from_params([8000.0, 2.5])
    rate, p, lethal = 3e-5, 0.3, 4e-6
    names, ages = list("abc"), {"a": 5000.0, "b": 2000.0, "c": 0.0}
    edges, nodes = shock_nodes(
        parallel(names),
        {n: life for n in names},
        names,
        rate,
        p,
        lethal_rate=lethal,
    )
    rbd = NonRepairableRBD(edges, nodes, k={"t": 2})
    causes = []
    for mask in range(1, 8):
        struck = {n for i, n in enumerate(names) if mask >> i & 1}
        j = len(struck)
        strikes = rate * p**j * (1 - p) ** (3 - j) + (lethal if j == 3 else 0)
        causes.append((struck, strikes))
    own = {n: aged(life, ages[n], X) for n in names}
    total = np.zeros_like(X)
    for fired in range(2 ** len(causes)):
        weight, down = np.ones_like(X), set()
        for i, (struck, strikes) in enumerate(causes):
            holds = np.exp(-strikes * X)
            if fired >> i & 1:
                weight, down = weight * (1 - holds), down | struck
            else:
                weight = weight * holds
        up = [own[n] for n in names if n not in down]
        if len(up) == 3:
            a, b, c = up
            works = a * b * c + a * b * (1 - c) + a * (1 - b) * c
            works = works + (1 - a) * b * c
        elif len(up) == 2:
            works = up[0] * up[1]
        else:
            works = 0.0
        total = total + weight * works
    assert rbd.sf_given_state(X, ages) == pytest.approx(
        total, rel=1e-11, abs=0
    )


def test_the_simulated_mean_covers_the_exact_one():
    life = surv.Weibull.from_params([8000.0, 2.5])
    names = list("abc")
    edges, nodes = shock_nodes(
        parallel(names), {n: life for n in names}, names, 3e-5, 0.3
    )
    rbd = NonRepairableRBD(edges, nodes, k={"t": 2})
    interval = rbd.mean_time_to_failure_interval(seed=0)
    assert interval.lower <= rbd.mean() <= interval.upper


def test_members_in_different_branches_and_the_diagram_saved():
    """Each cause follows each of its members, wherever they are."""
    pump = surv.Weibull.from_params([8000.0, 2.5])
    valve = surv.Weibull.from_params([20000.0, 1.5])
    edges = [
        ("s", "p1"),
        ("p1", "v1"),
        ("v1", "t"),
        ("s", "p2"),
        ("p2", "v2"),
        ("v2", "t"),
    ]
    models = {"p1": pump, "p2": pump, "v1": valve, "v2": valve}
    rate, p = 2e-5, 0.5
    written, nodes = shock_nodes(edges, models, ["p1", "p2"], rate, p)
    assert edges[0] == ("s", "p1") and set(models) == {"p1", "p2", "v1", "v2"}
    rbd = NonRepairableRBD(written, nodes)
    both = np.exp(-rate * p * p * X)
    alone = np.exp(-rate * p * (1 - p) * X)
    train = pump.sf(X) * valve.sf(X) * alone
    # 1 - (1 - train)^2, written without the difference: at the last
    # time a train survives with 1.5e-5, where that loses four digits.
    closed = both * train * (2 - train)
    assert rbd.sf(X) == pytest.approx(closed, rel=1e-12, abs=0)
    again = NonRepairableRBD.from_dict(rbd.to_dict())
    assert again.sf(X) == pytest.approx(rbd.sf(X), rel=1e-15, abs=0)
    # Two processes on one diagram, each with its own name.
    more, nodes = shock_nodes(written, nodes, ["v1", "v2"], 1e-5, name="surge")
    assert NonRepairableRBD(more, nodes).sf(X) == pytest.approx(
        closed * np.exp(-1e-5 * X), rel=1e-12, abs=0
    )


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"members": ["p1"]}, "2 to 10"),
        ({"members": ["p1", "p1"]}, "twice"),
        ({"members": ["p1", "zz"]}, "not one of the nodes"),
        ({"rate": -1.0}, "rate must be"),
        ({"rate": "1"}, "rate must be"),
        ({"lethal_rate": float("inf")}, "lethal_rate must be"),
        ({"p": 0.0}, "above 0 and at most 1"),
        ({"p": 1.5}, "above 0 and at most 1"),
        ({"p": True}, "above 0 and at most 1"),
    ],
)
def test_what_cannot_be_written_is_refused(arguments, message):
    life = surv.Weibull.from_params([8000.0, 2.5])
    given = {"members": ["p1", "p2"], "rate": 1e-5, **arguments}
    with pytest.raises(ValueError, match=message):
        shock_nodes(parallel(["p1", "p2"]), {"p1": life, "p2": life}, **given)


def test_a_name_in_use_and_a_repeat_as_a_member_are_refused():
    life = surv.Weibull.from_params([8000.0, 2.5])
    names = ["p1", "p2"]
    edges, nodes = shock_nodes(
        parallel(names), {n: life for n in names}, names, 1e-5
    )
    with pytest.raises(ValueError, match="name of its own"):
        shock_nodes(edges, nodes, names, 1e-5)
    with pytest.raises(ValueError, match="repeats node"):
        shock_nodes(parallel(names), {"p1": life, "p2": "p1"}, names, 1e-5)


# The same shocks as a group's model: ``CCFGroup(members, Shocks(...))``.
def shocked_pair():
    one = surv.Weibull.from_params([8000.0, 2.5])
    two = surv.LogNormal.from_params([9.0, 0.7])
    names = ["p1", "p2"]
    models = {"p1": one, "p2": two}
    edges, nodes = shock_nodes(
        parallel(names), models, names, 2e-5, 0.6, lethal_rate=1e-6
    )
    group = CCFGroup(names, Shocks(2e-5, 0.6, lethal_rate=1e-6))
    return (
        NonRepairableRBD(parallel(names), models, ccf_groups=[group]),
        NonRepairableRBD(edges, nodes),
    )


def test_a_shocks_group_is_shock_nodes_to_the_last_bit():
    given, by_hand = shocked_pair()
    state = {"p1": 6000.0, "p2": 1000.0}
    assert list(given.nodes) == list(by_hand.nodes)
    assert np.array_equal(given.sf(X), by_hand.sf(X))
    assert np.array_equal(given.ff(X), by_hand.ff(X))
    assert given.mean() == by_hand.mean()
    assert given.bx_life(10) == by_hand.bx_life(10)
    assert np.array_equal(
        given.sf_given_state(X, state), by_hand.sf_given_state(X, state)
    )
    assert given.remaining_life(0.9, state) == by_hand.remaining_life(
        0.9, state
    )
    assert given.birnbaum_importance(2000.0) == by_hand.birnbaum_importance(
        2000.0
    )
    assert np.array_equal(given.random(50, seed=3), by_hand.random(50, seed=3))
    assert given.mean(method="simulate", seed=0) == by_hand.mean(
        method="simulate", seed=0
    )
    assert given.analysis_routes() == by_hand.analysis_routes()


def test_a_shocks_group_is_saved_as_given():
    import json

    given, _ = shocked_pair()
    saved = json.loads(json.dumps(given.to_dict()))
    assert saved["ccf_groups"] == [
        {
            "members": ["p1", "p2"],
            "model": {
                "kind": "shocks",
                "rate": 2e-5,
                "p": 0.6,
                "lethal_rate": 1e-6,
            },
        }
    ]
    assert len(saved["edges"]) == 4
    again = NonRepairableRBD.from_dict(saved)
    assert np.array_equal(again.sf(X), given.sf(X))
    # A CCFGroup compares by identity: its members and model do not.
    assert [(g.members, g.model) for g in again.shock_groups] == [
        (g.members, g.model) for g in given.shock_groups
    ]


def test_two_shock_groups_and_a_group_of_another_model():
    life = surv.Exponential.from_params([1e-4])
    names = list("abcd")
    edges = parallel(names)
    models = {n: life for n in names}
    rbd = NonRepairableRBD(
        edges,
        models,
        ccf_groups=[
            CCFGroup(["a", "b"], Shocks(1e-5)),
            CCFGroup(["c", "d"], BetaFactor(0.1, basis="rate")),
            CCFGroup(["c", "d"], Shocks(2e-5, 0.5)),
        ],
    )
    written, nodes = shock_nodes(
        edges, models, ["a", "b"], 1e-5, name="shock 1"
    )
    written, nodes = shock_nodes(
        written, nodes, ["c", "d"], 2e-5, 0.5, name="shock 2"
    )
    by_hand = NonRepairableRBD(
        written,
        nodes,
        ccf_groups=[CCFGroup(["c", "d"], BetaFactor(0.1, basis="rate"))],
    )
    assert np.array_equal(rbd.sf(X), by_hand.sf(X))


def test_the_shocks_model_checks_what_it_is_given():
    with pytest.raises(ValueError, match="rate above 0"):
        Shocks(0.0)
    with pytest.raises(ValueError, match="above 0 and at most 1"):
        Shocks(1e-5, p=0.0)
    with pytest.raises(ValueError, match="rate must be"):
        Shocks(-1.0)
    assert Shocks(1e-5, 0.5) == Shocks(1e-5, 0.5)
    assert Shocks(1e-5, 0.5) != Shocks(1e-5, 0.6)
    assert Shocks(3e-5, 0.5, 1e-6).causes(("a", "b")) == [
        (("a",), 7.5e-6),
        (("b",), 7.5e-6),
        (("a", "b"), 7.5e-6 + 1e-6),
    ]


def test_a_fault_tree_refuses_a_shocks_group():
    from repyability import FaultTree

    with pytest.raises(ValueError, match="NonRepairableRBD"):
        FaultTree(
            {"top": ("AND", ["a", "b"])},
            {"a": 0.1, "b": 0.1},
            ccf_groups=[CCFGroup(["a", "b"], Shocks(1e-5))],
        )


@pytest.mark.parametrize("p", [0.3, 1.0])
def test_a_member_drawn_in_two_places_is_struck_in_both(p):
    """``a`` in series with ``x``, beside ``b`` in series with ``a``
    again: the system works while ``a`` does and one of ``x`` and ``b``.
    Against every state of the members' own failures and the shocks'
    causes counted, whichever of ``a``'s places the diagram names."""
    own = {"a": 1e-4, "b": 2e-4, "x": 3e-4}
    rate, t = 5e-4, 1000.0
    causes = [({n}, r) for n, r in own.items()] + [
        ({"a"}, rate * p * (1 - p)),
        ({"b"}, rate * p * (1 - p)),
        ({"a", "b"}, rate * p * p),
    ]
    right = 0.0
    for struck in product([False, True], repeat=len(causes)):
        chance, down = 1.0, set()
        for hit, (who, r) in zip(struck, causes):
            q = -np.expm1(-r * t)
            chance *= q if hit else 1.0 - q
            down |= who if hit else set()
        if "a" not in down and not {"x", "b"} <= down:
            right += chance
    lives = {n: surv.Exponential.from_params([r]) for n, r in own.items()}
    for first, second in (("a", "again"), ("again", "a")):
        rbd = NonRepairableRBD(
            [("s", first), (first, "x"), ("x", "t")]
            + [("s", "b"), ("b", second), (second, "t")],
            {**lives, "again": "a"},
            ccf_groups=[CCFGroup(["a", "b"], Shocks(rate, p=p))],
        )
        assert rbd.sf(t) == pytest.approx(right, rel=1e-12)


def shocked_line(p=0.5):
    """Three units in a line that only shocks fail (their own lives next to
    nothing), at 0.01 an hour, each unit with probability ``p``."""
    life = surv.Exponential.from_params([1e-12])
    line = ["s", *"abc", "t"]
    return NonRepairableRBD(
        list(zip(line, line[1:])),
        dict.fromkeys("abc", life),
        ccf_groups=[CCFGroup(list("abc"), Shocks(0.01, p))],
    )


@pytest.mark.parametrize("unneeded", ["a", "b", "c", "ab", "bc"])
def test_a_phase_does_not_mind_shocks_to_a_unit_it_does_not_need(unneeded):
    # Shocks fail one of the units a phase needs at 0.01 (1 - 0.5**n) an
    # hour, n of them needed: what fails only the others is nothing to it.
    needed = 3 - len(unneeded)
    settings = dict.fromkeys(unneeded, "not_needed")
    first = MissionPhase("first", 10.0)
    second = MissionPhase("second", 20.0, blocks=settings)
    mission = PhasedMission.from_diagram(shocked_line(), [first, second])
    want = 0.01 * (1 - 0.5**3) * 10.0 + 0.01 * (1 - 0.5**needed) * 20.0
    assert mission.reliability() == pytest.approx(exp(-want), rel=1e-9)
    # A later phase that needs them all again finds what struck meanwhile.
    again = MissionPhase("third", 5.0)
    mission = PhasedMission.from_diagram(
        shocked_line(), [first, second, again]
    )
    want = 0.01 * (1 - 0.5**3) * 35.0
    assert mission.reliability() == pytest.approx(exp(-want), rel=1e-9)


def test_a_phase_cannot_guarantee_a_unit_that_shocks_fail():
    # The mission's own groups are held to the same.
    phases = [MissionPhase("only", 10.0, blocks={"a": "guaranteed"})]
    with pytest.raises(ValueError, match="a member of a common-cause group"):
        PhasedMission.from_diagram(shocked_line(), phases)
