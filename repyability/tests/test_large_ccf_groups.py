"""Large common-cause groups.

A group whose every set of members has a cause of its own (``MGL``,
``AlphaFactor``) has some ``2^m`` causes for ``m`` members. Where they have
many outcomes, how many of the members are struck is counted, or, where there
would be too much to keep, every outcome is conditioned on, up to a limit. A
``Shocks`` group's causes are components of the diagram, each joined to the
decision diagram of its parts. Each value here is held to one worked
out from the parts alike, in numbers of 80 digits: with ``j`` of them chosen,
the chance that no cause touches any is a product over the sizes of cause,
and the chance that at least so many work is a sum of such products.
"""

import itertools
import random
import warnings
from decimal import Decimal, localcontext
from fractions import Fraction
from math import comb, factorial

import networkx as nx
import numpy as np
import pytest
import surpyval as surv

from repyability import (
    MGL,
    BetaFactor,
    CCFGroup,
    FaultTree,
    NonRepairableRBD,
    PhasedMission,
    RepairableRBD,
    Shocks,
)
from repyability.rbd import (
    _ccf_counted,
    _ccf_modules,
    bdd,
    ccf,
    modular,
    shannon,
)
from repyability.rbd.min_path_sets import min_path_sets
from repyability.tests.test_analysis_routes import (
    FAULT_TREE_CALLS,
    NONREPAIRABLE_CALLS,
)

pytestmark = pytest.mark.filterwarnings("ignore:Common-cause group")

E = surv.Exponential.from_params
RATE = 1e-3


def letters(m: int) -> list:
    return [0.2] + [0.4] * (m - 2)


def model(m: int, how: str) -> MGL:
    if how == "rate":
        return MGL(*letters(m), basis="rate")
    return MGL(*letters(m), shocks=how)


def shares(m: int) -> list:
    """What each set of ``k`` members' own cause has of a member's failures,
    for ``k`` of 1 to ``m``, by the multiple Greek letters' definition."""
    rho = [Decimal(1), *map(Decimal, letters(m)), Decimal(0)]
    out, so_far = [], Decimal(1)
    for k in range(1, m + 1):
        so_far *= rho[k - 1]
        out.append(so_far * (1 - rho[k]) / comb(m - 1, k - 1))
    return out


def untouched(m: int, j: int, how: str, t: float) -> tuple:
    """The chance that ``j`` chosen of ``m`` alike all work at ``t``, and how
    fast it changes."""
    rate, t_ = Decimal(RATE), Decimal(t)
    still = (-rate * t_).exp()
    Q, rise = 1 - still, rate * still
    c = shares(m)
    touching = [0, *(comb(m, k) - comb(m - j, k) for k in range(1, m + 1))]
    if how == "rate":
        # Each cause strikes at its share of the rate.
        total = rate * sum(c[k - 1] * touching[k] for k in range(1, m + 1))
        chance = (-total * t_).exp()
        return chance, -total * chance
    if how == "exclusive":
        # Each one's own cause, and not the one of the others that strikes.
        own, change = (1 - c[0] * Q) ** j, Decimal(0)
        if j:
            change = -j * c[0] * rise * (1 - c[0] * Q) ** (j - 1)
        hit = sum(c[k - 1] * touching[k] for k in range(2, m + 1))
        return own * (1 - hit * Q), change * (1 - hit * Q) - own * hit * rise
    chance, slope = Decimal(1), Decimal(0)
    for k in range(1, m + 1):
        holds = 1 - c[k - 1] * Q
        chance *= holds ** touching[k]
        slope -= touching[k] * c[k - 1] * rise / holds
    return chance, chance * slope


def fails(m: int, k: int, how: str, t: float, groups: int = 1) -> tuple:
    """The chance that fewer than ``k`` of ``m`` work at ``t``, each a part of
    every one of ``groups`` groups in line, and its density."""
    with localcontext() as context:
        context.prec = 80
        works = slope = Decimal(0)
        for j in range(k, m + 1):
            # Of the numbers of ways to choose j that work: at least k do.
            ways = (-1) ** (j - k) * comb(j - 1, k - 1) * comb(m, j)
            chance, change = untouched(m, j, how, t)
            works += ways * chance**groups
            slope += ways * groups * change * chance ** (groups - 1)
        return float(1 - works), float(-slope)


def lines(m: int, k: int, how: str, groups: int = 1, **options):
    """``k`` needed of ``m`` lines, each of one part of every group."""
    parts = [[f"{kind}{i}" for i in range(m)] for kind in "abc"[:groups]]
    edges = [("s", part) for part in parts[0]]
    edges += [e for one, two in zip(parts, parts[1:]) for e in zip(one, two)]
    edges += [(part, "t") for part in parts[-1]]
    return NonRepairableRBD(
        edges,
        {part: E([RATE]) for group in parts for part in group},
        k={"t": k},
        ccf_groups=[CCFGroup(group, model(m, how)) for group in parts],
        **options,
    )


def tree(m: int, k: int, how: str, groups: int = 1) -> FaultTree:
    parts = [[f"{kind}{i}" for i in range(m)] for kind in "abc"[:groups]]
    gates = {f"line {i}": ("or", list(of)) for i, of in enumerate(zip(*parts))}
    gates["top"] = ("vote", m - k + 1, list(gates))
    return FaultTree(
        gates,
        {part: E([RATE]) for group in parts for part in group},
        ccf_groups=[CCFGroup(group, model(m, how)) for group in parts],
    )


def close(value):
    return pytest.approx(value, rel=1e-11, abs=0.0)


@pytest.mark.parametrize("how", ["independent", "exclusive", "rate"])
@pytest.mark.parametrize(
    "m, k",
    [(3, 2), (9, 1), (9, 2), (9, 3), (9, 8), (11, 10), (13, 2), (16, 7)],
)
def test_one_group_of_any_size(m, k, how):
    for system in (lines(m, k, how), tree(m, k, how)):
        for t in (1.0, 250.0):
            failed, density = fails(m, k, how, t)
            assert system.ff(t) == close(failed)
            assert system.df(t) == close(density)


@pytest.mark.parametrize(
    "m, k, groups", [(8, 2, 2), (8, 7, 2), (5, 2, 3), (10, 3, 3), (16, 2, 3)]
)
@pytest.mark.parametrize("how", ["independent", "exclusive", "rate"])
def test_large_groups_that_meet(m, k, groups, how):
    system = lines(m, k, how, groups)
    for t in (1.0, 250.0):
        failed, density = fails(m, k, how, t, groups)
        assert system.ff(t) == close(failed)
        assert system.df(t) == close(density)


def test_a_group_of_one_cause_takes_any_number():
    # Forty, thirty needed: a tenth of each one's failures is the group's.
    parts = [f"a{i}" for i in range(40)]
    system = NonRepairableRBD(
        [("s", a) for a in parts] + [(a, "t") for a in parts],
        {a: E([RATE]) for a in parts},
        k={"t": 30},
        ccf_groups=[CCFGroup(parts, BetaFactor(0.1, basis="rate"))],
    )
    with localcontext() as context:
        context.prec = 60
        one = (-Decimal(RATE) * 9 / 10 * 100).exp()
        works = (-Decimal(RATE) / 10 * 100).exp() * sum(
            comb(40, j) * one**j * (1 - one) ** (40 - j) for j in range(30, 41)
        )
        assert system.ff(100.0) == close(float(1 - works))


def seventeen(kind):
    parts = [f"a{i}" for i in range(17)]
    lives = {a: E([RATE]) for a in parts}
    edges = [("s", a) for a in parts] + [(a, "t") for a in parts]
    groups = [CCFGroup(parts, MGL(*letters(17), basis="rate"))]
    if kind == "diagram":
        return NonRepairableRBD(edges, lives, ccf_groups=groups)
    if kind == "tree":
        return FaultTree({"top": ("and", parts)}, lives, ccf_groups=groups)
    if kind == "mission":
        diagram = NonRepairableRBD(edges, lives)
        return PhasedMission([("only", 1.0, diagram)], ccf_groups=groups)
    repaired = {
        a: {"reliability": life, "repairability": E([1.0])}
        for a, life in lives.items()
    }
    return RepairableRBD(edges, repaired, ccf_groups=groups)


@pytest.mark.parametrize("kind", ["diagram", "tree", "repaired", "mission"])
def test_a_group_of_too_many_told_apart_is_refused(kind):
    # Before its 131,054 causes are listed.
    assert ccf.MAX_TOLD_APART == 16
    with pytest.raises(ValueError, match="131,054 .* up to 16 .* BetaFactor"):
        seventeen(kind)


def answers(system, calls) -> dict:
    """What each analysis says: None if it gives a value, or its refusal."""
    out = {}
    for name, call in calls.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                call(system)
            out[name] = None
        except NotImplementedError as error:
            out[name] = str(error)
        except (ValueError, AssertionError):
            continue  # what the call asks for is not on this system
    return out


@pytest.mark.parametrize("build", [lines, tree], ids=["diagram", "tree"])
@pytest.mark.parametrize("how", ["independent", "rate"])
@pytest.mark.parametrize("counted", [False, True], ids=["given", "counted"])
def test_too_many_combinations_are_refused_and_reported(
    monkeypatch, build, how, counted
):
    # Two groups of four, 12 outcomes each: past a limit of 100 between them.
    # By counting their members struck, every analysis is worked out. Where
    # that would keep too many values, none is that needs the groups.
    monkeypatch.setattr(_ccf_modules, "MOST_COMBINATIONS", 100)
    if not counted:
        monkeypatch.setattr(_ccf_counted, "MOST_VALUES", 10)
    system = build(4, 3, how, 2)
    calls = FAULT_TREE_CALLS if build is tree else NONREPAIRABLE_CALLS
    routes = system.analysis_routes()
    refused = set()
    for name, said in answers(system, calls).items():
        route = routes[name]
        assert (route.route == "refused") == (said is not None), name
        if said is not None:
            assert route.reason == said
            if "144 combinations" in said:
                assert "more than the 100" in said and "BetaFactor" in said
                refused.add(name)
    if counted:
        assert refused == set()
        assert system.ff(250.0) == close(fails(4, 3, how, 250.0, 2)[0])
    else:
        assert {"ff", "sf", "df", "birnbaum_importance"} <= refused
        assert "structural_importance" not in refused
        if build is lines:
            assert not system.is_analytically_solvable()


def test_too_large_to_count_is_conditioned_on(monkeypatch):
    # The same two groups, within the limit of a million combinations.
    monkeypatch.setattr(_ccf_modules, "COMBINATIONS", 1)
    for most in (10, 1 << 20):
        monkeypatch.setattr(_ccf_counted, "MOST_VALUES", most)
        system = lines(4, 3, "independent", 2)
        conditioned = system._ccf_plan(system.ccf_groups).conditioned
        assert conditioned.conditioned == (most == 10 and {0, 1} or set())
        failed, density = fails(4, 3, "independent", 250.0, 2)
        assert system.ff(250.0) == close(failed)
        assert system.df(250.0) == close(density)


def test_path_sets_past_their_limit_give_way_to_the_decision_diagram(
    monkeypatch,
):
    # Two bridges in line: 16 minimal path sets.
    edges = [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("a", "d")]
    edges += [("c", "d"), ("b", "e"), ("c", "e"), ("d", "m"), ("e", "m")]
    edges += [(x.replace("m", "s") + "2", y + "2") for x, y in edges]
    edges = [("m" if x == "s2" else x, y) for x, y in edges]
    lives = {n: E([RATE]) for n in {x for e in edges for x in e} - {"s", "m2"}}
    asked = []
    build = bdd.build

    def noted(*args, **kwargs):
        asked.append(1)
        return build(*args, **kwargs)

    monkeypatch.setattr(bdd, "build", noted)
    kept = NonRepairableRBD(edges, lives).ff(250.0)
    assert not asked
    monkeypatch.setattr(shannon, "STEP_LIMIT", 100)
    assert NonRepairableRBD(edges, lives).ff(250.0) == close(kept)
    assert asked
    monkeypatch.setattr(modular, "CORE_METHOD", "paths")
    with pytest.raises(bdd.TooLarge, match="takes more than 100 steps"):
        sets = [frozenset(s) for s in itertools.combinations(range(12), 6)]
        shannon._shannon_plan(sets)


def shocked(m, k) -> NonRepairableRBD:
    """``k`` needed of ``m`` units that shocks reach as well."""
    ps = [f"p{i}" for i in range(m)]
    return NonRepairableRBD(
        [("s", p) for p in ps] + [(p, "t") for p in ps],
        {p: E([1e-4]) for p in ps},
        k={"t": k},
        ccf_groups=[CCFGroup(ps, Shocks(1e-5, 0.3))],
    )


def failed_by_shocks(m, k) -> float:
    """The chance that fewer than ``k`` of them work at 100: given how many
    shocks have come, they fail independently."""
    fails, come = Decimal(0), Decimal("0.001")
    for n in range(40):
        works = (Decimal("-0.01") + n * Decimal("0.7").ln()).exp()
        chance = (-come).exp() * come**n / factorial(n)
        fails += chance * sum(
            comb(m, j) * works**j * (1 - works) ** (m - j) for j in range(k)
        )
    return float(fails)


@pytest.mark.parametrize("m, k", [(8, 1), (9, 2), (9, 6), (10, 1), (10, 4)])
def test_shocks_that_reach_many(m, k):
    # Ten have 1,023 causes, each a component in line with what it fails.
    rbd = shocked(m, k)
    assert not rbd.structure_check["is_too_meshed"]
    assert rbd.ff(100.0) == close(failed_by_shocks(m, k))
    assert rbd.sf(100.0) == close(1.0 - failed_by_shocks(m, k))


@pytest.mark.parametrize("m, k", [(5, 1), (9, 4), (10, 2)])
def test_shocks_that_reach_parts_drawn_twice(m, k):
    # Parts in a ring, of which so many next to each other are to work in
    # pairs: each is drawn in two places, and so is each of its causes.
    first, again = ([f"{x}{i}" for i in range(m)] for x in "ab")
    pairs = list(zip(first, again[1:] + again[:1]))
    rbd = NonRepairableRBD(
        [e for a, b in pairs for e in (("s", a), (a, b), (b, "t"))],
        {**{a: E([2e-3]) for a in first}, **dict(zip(again, first))},
        k={"t": k},
        ccf_groups=[CCFGroup(first, Shocks(1e-3, 0.4))],
    )
    assert not rbd.structure_check["is_too_meshed"]

    def all_last(n):
        # Of so many, whatever becomes of the rest, at 300.
        return np.exp(-0.6 * n - 0.3 * (1.0 - 0.6**n))

    works = 0.0
    for up in itertools.product((0, 1), repeat=m):
        if sum(a & b for a, b in zip(up, up[1:] + up[:1])) >= k:
            n = sum(up)
            works += sum(
                (-1) ** j * comb(m - n, j) * all_last(n + j)
                for j in range(m - n + 1)
            )
    assert rbd.sf(300.0) == pytest.approx(works, rel=1e-12)
    assert rbd.ff(300.0) == pytest.approx(1.0 - works, rel=1e-12)


@pytest.mark.parametrize("seed", range(40))
def test_components_in_line_with_others_wherever_they_are(seed, monkeypatch):
    # Some drawn in several places, mostly in line with what is drawn there:
    # joined to the decision diagram of the rest where that holds for all of
    # their places, and the values are those of the minimal path sets.
    rng = random.Random(seed)
    names = [f"n{i}" for i in range(rng.randint(3, 7))]
    after = {
        x: rng.sample(["s", *names[:i]], min(i + 1, rng.choice([1, 2, 3])))
        for i, x in enumerate(names)
    }
    ends = set(names) - {x for before in after.values() for x in before}
    after["t"] = sorted(ends | set(rng.sample(names, 1)))
    nodes = {x: rng.uniform(0.01, 0.6) for x in names}
    for i in range(rng.randint(1, 4)):
        for j, x in enumerate(rng.sample(names, rng.randint(2, 3))):
            # After one of the names, in line with it or to one side.
            here = f"c{i}_{j}"
            nodes[here] = f"c{i}_0" if j else rng.uniform(0.01, 0.6)
            after = {
                v: [here if u == x and v != here else u for u in before]
                for v, before in after.items()
            }
            after[here] = [x]
            if rng.random() < 0.2:
                after["t"].append(x)
    diagram = (
        [(u, v) for v, before in after.items() for u in set(before)],
        {
            x: (
                p
                if isinstance(p, str)
                else surv.FixedEventProbability.from_params(p)
            )
            for x, p in nodes.items()
        },
    )
    values = []
    for how in ("paths", "bdd"):
        monkeypatch.setattr(modular, "CORE_METHOD", how)
        rbd = NonRepairableRBD(*diagram)
        values.append(
            [rbd.sf(), rbd.ff(), *rbd.birnbaum_importance().values()]
        )
    assert values[1] == pytest.approx(values[0], rel=1e-12, abs=1e-15)


def test_the_lives_of_many_that_shocks_reach():
    # Each system's from its units' and its shocks' by the diagram itself.
    lives = shocked(9, 2).random(40_000, seed=1)
    chance = failed_by_shocks(9, 2)
    assert np.mean(lives <= 100.0) <= 5 * chance + 3 / 40_000
    later = shocked(9, 2).ff(20_000.0)
    share = np.mean(lives <= 20_000.0)
    assert abs(share - later) < 4 * np.sqrt(later * (1 - later) / 40_000)


def test_a_line_of_thousands_has_its_path():
    chain = nx.DiGraph(itertools.pairwise(range(5000)))
    nx.set_node_attributes(chain, 1, "k")
    paths = min_path_sets(chain, 4999, {})
    assert set(map(frozenset, paths)) == {frozenset(range(5000))}


@pytest.mark.parametrize("seed", range(6))
def test_what_causes_fail_between_them(seed):
    # Causes of any sets of five, whole alike or not: every way for them to
    # have fired or not, in fractions.
    rng = random.Random(seed)
    members = tuple("abcde")
    every = [
        frozenset(s)
        for k in range(2, 6)
        for s in itertools.combinations(members, k)
    ]
    sets = rng.sample(every, rng.randint(1, 8))
    fired = [rng.choice([0.0, 1.0, rng.random(), 1e-9]) for _ in sets]
    chances: dict = {}
    for ways in itertools.product((False, True), repeat=len(sets)):
        chance = Fraction(1)
        for way, p in zip(ways, fired):
            chance *= Fraction(p) if way else Fraction(1.0 - p)
        struck = frozenset().union(*itertools.compress(sets, ways))
        chances[struck] = chances.get(struck, 0) + chance
    causes = [
        (s, np.array([p]), np.array([1.0 - p])) for s, p in zip(sets, fired)
    ]
    *_, shocks = ccf._union_outcomes(
        members, np.array([0.0]), np.array([1.0]), causes
    )
    got = {struck: float(p[0]) for struck, p in shocks}
    assert got == {
        struck: pytest.approx(float(p), rel=1e-14, abs=0.0)
        for struck, p in chances.items()
        if struck
    }


def test_members_the_same_causes_fail_are_taken_as_one():
    pairs = [frozenset("ab"), frozenset("abcd"), frozenset("cd")]
    assert ccf._alike("abcde", pairs) == [
        frozenset("ab"),
        frozenset("cd"),
        frozenset("e"),
    ]
    # An alpha-factor model has a cause for every set.
    causes = [*map(frozenset, ("ab", "ac", "bc", "abc"))]
    assert len(ccf._alike("abc", causes)) == 3
