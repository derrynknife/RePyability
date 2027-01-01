"""Common-cause groups whose members are counted: repaired ones, and what a
diagram with groups carries.

Where a group's members are alike, the package follows how many of them are
down, not which, so that a group of 16 is as quick as one of three. Each
value here is held to one worked out another way: the chain of the number
down written out in fractions, the unrepaired group between two tests (see
``test_large_ccf_groups``), shocks by how many have come, and, on random
diagrams, every state of every component.
"""

import copy
import functools
import itertools
import math
import random
from fractions import Fraction
from math import comb

import networkx as nx
import numpy as np
import pytest
import surpyval as surv
from scipy.linalg import expm

from repyability import (
    MGL,
    RBD,
    BetaFactor,
    CCFGroup,
    NonRepairableRBD,
    RepairableRBD,
    Shocks,
)
from repyability.rbd import _ccf_groups, capacity
from repyability.tests.test_capacity import assert_same, enumerated
from repyability.tests.test_large_ccf_groups import (
    RATE,
    close,
    fails,
    letters,
    shares,
    untouched,
)

pytestmark = pytest.mark.filterwarnings("ignore:Common-cause group")

E = surv.Exponential.from_params
FEP = surv.FixedEventProbability.from_params
W = surv.Weibull.from_params
MENDS = 0.1


# --- The number of a repaired group's members that are down ------------------


def strikes(m: int, kind: str) -> list:
    """How often just ``j`` of the members that are up fail together, with
    ``i`` down: a row for each ``i``, by ``j``."""
    out = [[Fraction(0)] * (m + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        for j in range(1, m - i + 1):
            if kind == "shocks":
                # A shock fails each one it reaches with a chance of a third.
                rate = Fraction(1, 1000) * comb(m - i, j)
                rate *= Fraction(1, 3) ** j * Fraction(2, 3) ** (m - i - j)
                if j == 1:
                    rate += (m - i) * Fraction(1, 500)
            else:
                # Each set of k members has a cause: j up and the rest down.
                rate = sum(
                    Fraction(RATE)
                    * Fraction(share)
                    * comb(m - i, j)
                    * comb(i, k - j)
                    for k, share in enumerate(shares(m), 1)
                    if j <= k <= i + j
                )
            out[i][j] = rate
    return out


def moves(m: int, kind: str) -> list:
    """The chain's rates, from so many down to so many."""
    out = [[Fraction(0)] * (m + 1) for _ in range(m + 1)]
    for i, row in enumerate(strikes(m, kind)):
        if i:
            out[i][i - 1] = i * Fraction(MENDS)
        for j, rate in enumerate(row):
            if rate:
                out[i][i + j] = rate
    return out


def ever(m: int, kind: str) -> list:
    """The share of the time with each number down, one state taken out of the
    chain at a time."""
    rates = moves(m, kind)
    for n in range(m, 0, -1):
        leaves = sum(rates[n][:n])
        for a in range(n):
            rates[a][n] /= leaves
        for a, b in itertools.product(range(n), repeat=2):
            rates[a][b] += rates[a][n] * rates[n][b]
    chances = [Fraction(1)]
    for n in range(1, m + 1):
        chances.append(sum(chances[a] * rates[a][n] for a in range(n)))
    return [chance / sum(chances) for chance in chances]


def model(m: int, kind: str):
    if kind == "shocks":
        return Shocks(1e-3, 1 / 3)
    return MGL(*letters(m), basis="rate")


def repaired(m: int, k: int, kind: str, groups: int = 1, **options):
    """``k`` needed of ``m`` lines, each of one part of every group."""
    parts = [[f"{name}{i}" for i in range(m)] for name in "ab"[:groups]]
    edges = [("s", part) for part in parts[0]]
    edges += [e for one, two in zip(parts, parts[1:]) for e in zip(one, two)]
    edges += [(part, "t") for part in parts[-1]]
    life = E([1 / 500 if kind == "shocks" else RATE])
    return RepairableRBD(
        edges,
        {
            part: {"reliability": life, "repairability": E([MENDS])}
            for group in parts
            for part in group
        },
        k={"t": k},
        ccf_groups=[CCFGroup(group, model(m, kind)) for group in parts],
        **options,
    )


SIZES = [
    (3, 2, "mgl"),
    (9, 1, "mgl"),
    (16, 2, "mgl"),
    (16, 12, "mgl"),
    (4, 2, "shocks"),
    (10, 3, "shocks"),
]


@pytest.mark.parametrize("m, k, kind", SIZES)
def test_a_repaired_group_of_any_size(m, k, kind):
    chances = ever(m, kind)
    plant = repaired(m, k, kind)
    down = sum(chances[m - k + 1 :])
    assert plant.mean_unavailability() == close(float(down))
    often = sum(
        chances[i] * sum(row[m - k + 1 - i :])
        for i, row in enumerate(strikes(m, kind))
        if i <= m - k
    )
    assert plant.system_failure_frequency() == close(float(often))
    # Given that one part works, and that it does not.
    works = [
        sum(c * of(i) for i, c in enumerate(chances[: m - k + 1]))
        / sum(c * of(i) for i, c in enumerate(chances))
        for of in (lambda i: m - i, lambda i: i)
    ]
    importance = plant.birnbaum_importance()
    assert importance["a0"] == close(float(works[0] - works[1]))
    assert importance["a1"] == importance["a0"]


@pytest.mark.parametrize("m, k, kind", SIZES)
def test_a_repaired_group_over_time(m, k, kind):
    rates = np.array(moves(m, kind), dtype=float)
    np.fill_diagonal(rates, -rates.sum(axis=1))
    plant = repaired(m, k, kind, capacity={f"a{i}": 10.0 for i in range(m)})
    x = np.array([0.5, 4.0, 60.0])
    down = np.array([expm(rates * t)[0] for t in x]).T
    np.testing.assert_allclose(
        plant.point_unavailability(x), down[m - k + 1 :].sum(axis=0), rtol=1e-9
    )
    got = plant.point_capacity(x)
    assert got.levels.tolist() == [0.0, *(10.0 * n for n in range(k, m + 1))]
    np.testing.assert_allclose(
        got.probabilities[1:], down[: m - k + 1][::-1], rtol=1e-9
    )


@pytest.mark.parametrize("m, k", [(4, 3), (16, 3), (16, 10)])
def test_two_repaired_groups_in_the_same_lines(m, k):
    # Of m lines, those with both parts up: any so many of each group are as
    # likely as any other.
    chances = ever(m, "mgl")
    works = Fraction(0)
    for one, two in itertools.product(range(m + 1), repeat=2):
        both = sum(
            Fraction(comb(one, n) * comb(m - one, two - n), comb(m, two))
            for n in range(k, min(one, two) + 1)
        )
        works += chances[m - one] * chances[m - two] * both
    plant = repaired(m, k, "mgl", groups=2)
    assert plant.mean_unavailability() == close(float(1 - works))


@pytest.mark.parametrize("m, k", [(3, 2), (16, 2), (16, 12)])
def test_a_group_found_failed_at_tests(m, k):
    # Between tests, a group that nobody mends.
    every = 200.0
    spec = {
        "reliability": E([RATE]),
        "repairability": "instant",
        "inspection": {"interval": every},
    }
    parts = [f"a{i}" for i in range(m)]
    plant = RepairableRBD(
        [("s", a) for a in parts] + [(a, "t") for a in parts],
        {a: spec for a in parts},
        k={"t": k},
        ccf_groups=[CCFGroup(parts, model(m, "mgl"))],
        capacity={a: 10.0 for a in parts},
    )
    since = np.array([1.0, 60.0, 199.0])
    want = [fails(m, k, "rate", t)[0] for t in since]
    for before in (0.0, 3 * every):
        np.testing.assert_allclose(
            plant.point_unavailability(before + since), want, rtol=1e-11
        )
    nodes, weights = np.polynomial.legendre.leggauss(12)
    mean = sum(
        w / 2 * fails(m, k, "rate", every * (1 + z) / 2)[0]
        for z, w in zip(nodes, weights)
    )
    assert plant.mean_unavailability() == pytest.approx(mean, rel=1e-9, abs=0)
    assert plant.capacity_distribution().probabilities[0] == pytest.approx(
        mean, rel=1e-9, abs=0
    )


# --- What an unrepaired diagram carries --------------------------------------


def works_just(m: int, j: int, how: str, t: float) -> float:
    """The chance that just ``j`` given ones of ``m`` alike work at ``t``."""
    return float(
        sum(
            (-1) ** (i - j) * comb(m - j, i - j) * untouched(m, i, how, t)[0]
            for i in range(j, m + 1)
        )
    )


@pytest.mark.parametrize("how", ["independent", "exclusive", "rate"])
@pytest.mark.parametrize("m, k", [(3, 2), (9, 3), (16, 5)])
def test_what_a_large_group_carries(m, k, how):
    # Half of the parts carry twice what the others do.
    parts = [f"a{i}" for i in range(m)]
    carries = {a: 20.0 if i % 2 else 10.0 for i, a in enumerate(parts)}
    plant = NonRepairableRBD(
        [("s", a) for a in parts] + [(a, "t") for a in parts],
        {a: E([RATE]) for a in parts},
        k={"t": k},
        ccf_groups=[
            CCFGroup(
                parts,
                (
                    MGL(*letters(m), basis="rate")
                    if how == "rate"
                    else MGL(*letters(m), shocks=how)
                ),
            )
        ],
        capacity=carries,
    )
    want: dict = {}
    for t in (1.0, 250.0):
        chances: dict = {}
        for two in range(m // 2 + 1):
            for one in range(m - m // 2 + 1):
                level = 10.0 * one + 20.0 * two if one + two >= k else 0.0
                ways = comb(m // 2, two) * comb(m - m // 2, one)
                chance = ways * works_just(m, one + two, how, t)
                chances[level] = chances.get(level, 0.0) + chance
        want[t] = chances
    got = plant.capacity_distribution([1.0, 250.0])
    assert got.levels.tolist() == sorted(want[1.0])
    for column, t in zip(got.probabilities.T, want):
        assert column == close([want[t][level] for level in got.levels])


def test_what_shocks_leave_to_carry():
    # Ten units of ages and sizes of their own: given how many shocks have
    # come, each works by itself.
    lives = {f"p{i}": W([2000.0 + 300 * i, 1.0 + 0.2 * i]) for i in range(10)}
    carries = {p: 10.0 * (1 + i % 3) for i, p in enumerate(lives)}
    plant = NonRepairableRBD(
        [("s", p) for p in lives] + [(p, "t") for p in lives],
        lives,
        ccf_groups=[CCFGroup(list(lives), Shocks(1e-3, 0.3, 1e-4))],
        capacity=carries,
    )
    t, want = 500.0, np.zeros(21)
    for n in range(60):
        chance = math.exp(-0.5) * 0.5**n / math.factorial(n)
        total = np.array([1.0])
        for p, life in lives.items():
            up = float(life.sf(t)) * 0.7**n
            one = np.zeros(1 + int(carries[p] / 10))
            one[0], one[-1] = 1.0 - up, up
            total = np.convolve(total, one)
        want[: len(total)] += math.exp(-0.05) * chance * total
    want[0] += -math.expm1(-0.05)
    got = plant.capacity_distribution(t)
    some = want > 0.0
    assert got.levels.tolist() == (10.0 * np.flatnonzero(some)).tolist()
    np.testing.assert_allclose(got.probabilities, want[some], rtol=1e-10)


def lines(n: int, stages: int, k: int, kind: str = ""):
    """``n`` lines of so many parts, those of each stage a group with one
    shared cause, or repaired ones of two or more (``kind``)."""
    parts = [[f"{s}.{i}" for i in range(n)] for s in range(stages)]
    edges = [("s", part) for part in parts[0]]
    edges += [e for one, two in zip(parts, parts[1:]) for e in zip(one, two)]
    edges += [(part, "t") for part in parts[-1]]
    names = [part for stage in parts for part in stage]
    spec = {"reliability": E([RATE]), "repairability": E([MENDS])}
    shared = BetaFactor(0.2, basis="rate") if kind == "" else model(n, "mgl")
    return (RepairableRBD if kind == "repaired" else NonRepairableRBD)(
        edges,
        dict.fromkeys(names, spec if kind == "repaired" else E([RATE])),
        k={"t": k},
        ccf_groups=[CCFGroup(stage, shared) for stage in parts],
        capacity=dict.fromkeys(names, 10.0),
    )


def test_many_pairs_across_two_lines():
    # Each line lasts on its own as its parts do; both, as the fifteen pairs.
    stages, t = 15, np.array([2.0, 60.0])
    got = lines(2, stages, 1).capacity_distribution(t)
    one, both = (np.exp(-RATE * each * stages * t) for each in (1.0, 1.8))
    assert got.levels.tolist() == [0.0, 10.0, 20.0]
    assert got.probabilities[2] == close(both)
    assert got.probabilities[1] == close(2 * (one - both))
    assert got.probabilities[0] == close(1 - 2 * one + both)


@pytest.mark.parametrize("kind", ["repaired", "unrepaired"])
def test_groups_too_large_together_are_refused(kind):
    plant = lines(6, 7, 3, kind)
    route = plant.analysis_routes()["capacity_distribution"]
    assert route.route == "refused"
    assert "MOST_NUMBERS" in route.reason
    when = [] if kind == "repaired" else [100.0]
    with pytest.raises(NotImplementedError) as refused:
        plant.capacity_distribution(*when)
    assert str(refused.value) == route.reason
    # Five of them are not.
    route = lines(6, 5, 3, kind).analysis_routes()["capacity_distribution"]
    assert route.route == "exact"


def test_a_shock_that_is_held_is_a_component_as_drawn():
    lives = {p: E([1e-3 * i]) for i, p in enumerate("abc", 1)}
    plant = NonRepairableRBD(
        [("s", p) for p in lives] + [(p, "t") for p in lives],
        lives,
        ccf_groups=[CCFGroup(list(lives), Shocks(1e-3, 0.5))],
        capacity=dict.fromkeys(lives, 10.0),
    )
    cause = ("shock", ("a", "b", "c"), "a")
    for held, t in itertools.product((None, "working"), (50.0, 700.0)):
        got = plant.capacity_distribution(t, working_nodes=held and [cause])
        # Seven sets of them, each struck by an eighth of the shocks.
        shocks = 6 / 8 if held else 7 / 8
        every = math.exp(-1e-3 * t * (6 + shocks))
        assert got.meets(30.0) == pytest.approx(every, rel=1e-12)
    got = plant.capacity_distribution(50.0, broken_nodes=[cause])
    assert got.levels.tolist() == [0.0]


def joint(groups, works):
    """The chance of each state (which of the components work): each of
    ``groups`` a list of members and the chances that just 0, 1, ... of them
    are spared, any so many as likely as any other; one spared, or in no
    group, works with its chance of ``works``."""

    def chance(up):
        out, free = 1.0, set(works)
        for members, spared in groups:
            free -= set(members)
            out *= sum(
                each
                / comb(len(members), n)
                * math.prod(
                    (
                        (works[v] if up[v] else 1.0 - works[v])
                        if v in left
                        else 1.0 - up[v]
                    )
                    for v in members
                )
                for n, each in enumerate(spared)
                for left in itertools.combinations(members, n)
            )
        for v in free:
            out *= works[v] if up[v] else 1.0 - works[v]
        return out

    return chance


@pytest.mark.parametrize("seed", range(6))
def test_random_diagrams_with_groups_match_enumeration(seed):
    rng = random.Random(seed)
    checked = 0
    while checked < 8:
        size = rng.randint(3, 6)
        edges = {
            (i, j)
            for i, j in itertools.combinations(range(size), 2)
            if rng.random() < 0.35
        }
        for i in range(size):
            if not any(b == i for _, b in edges) or rng.random() < 0.2:
                edges.add(("s", i))
            if not any(a == i for a, _ in edges) or rng.random() < 0.2:
                edges.add((i, "t"))
        graph = nx.DiGraph(sorted(edges, key=str))
        k = {
            v: rng.randint(2, graph.in_degree(v))
            for v in [*range(size), "t"]
            if graph.in_degree(v) >= 2 and rng.random() < 0.3
        }
        try:
            RBD(graph.edges, k=k)
        except ValueError:
            continue
        # Now and then one of them is another drawn again.
        repeats = {}
        if rng.random() < 0.3:
            repeats = {size - 1: rng.randrange(size - 1)}
        names = [v for v in range(size) if v not in repeats]
        works = {v: rng.uniform(0.05, 0.95) for v in names}
        levels = [1, 2, 3, 0.1, 0.2, 7.5, math.inf]
        carries = {v: rng.choice(levels) for v in names}
        # Two groups of them, or one and the rest alone.
        rng.shuffle(names)
        cut = rng.randint(2, len(names))
        groups = []
        for members in (names[:cut], names[cut:]):
            if len(members) > 1:
                spared = [rng.choice([0.0, rng.random()]) for _ in members]
                spared.append(1.0 - sum(spared) / len(members))
                spared[:-1] = [chance / len(members) for chance in spared[:-1]]
                groups.append((members, spared))
        rbd = NonRepairableRBD(
            list(graph.edges),
            {v: FEP([1.0 - p]) for v, p in works.items()} | repeats,
            k=k,
            capacity=carries,
        )
        arrays, _ = rbd._node_arrays(
            {v: np.array([p]) for v, p in works.items()}
        )
        levels, rows = rbd._capacity_arrays(
            arrays,
            1,
            groups=[
                capacity.Spared(members, np.array(spared)[:, None])
                for members, spared in groups
            ],
        )
        want = enumerated(
            graph.edges, k, carries, works, repeats, joint(groups, works)
        )
        np.testing.assert_allclose(levels, want[0])
        np.testing.assert_allclose(rows[:, 0], want[1], rtol=1e-12)
        checked += 1


def test_what_repaired_groups_apart_and_within_each_other_carry():
    # A group of four, two of them in each of two lines, and in the first of
    # these a group of two between them.
    edges = [("s", 0), ("s", 1), (0, 4), (1, 5), (4, "j"), (5, "j")]
    edges += [("j", "t"), ("s", 2), ("s", 3), (2, "t"), (3, "t")]
    members = [[0, 1, 2, 3], [4, 5]]
    spec = {"reliability": E([RATE]), "repairability": E([MENDS])}
    carries = {0: 1, 1: 2, 2: 4, 3: 8, 4: 3, 5: 1, "j": 2}
    rbd = RepairableRBD(
        edges,
        {v: spec for v in carries},
        ccf_groups=[CCFGroup(of, model(len(of), "mgl")) for of in members],
        capacity=carries,
    )
    works = dict.fromkeys(carries, 1.0) | {"j": MENDS / (RATE + MENDS)}
    groups = [
        (of, [float(p) for p in ever(len(of), "mgl")[::-1]]) for of in members
    ]
    assert_same(
        rbd.capacity_distribution(),
        enumerated(edges, {}, carries, works, joint=joint(groups, works)),
    )


# --- Hidden failures whose tests and repairs take time -----------------------


def found_at_tests(m: int, k: int, takes, mends, ccf, **options):
    """``k`` needed of ``m`` parts, tested every 200 hours, each test lasting
    ``takes``; ``mends`` gives each part's own repair time."""
    parts = [f"a{i}" for i in range(m)]
    test = {"interval": 200.0} | ({} if takes is None else {"duration": takes})
    return RepairableRBD(
        [("s", a) for a in parts] + [(a, "t") for a in parts],
        {
            a: {
                "reliability": E([RATE]),
                "repairability": mends(i),
                "inspection": test,
            }
            for i, a in enumerate(parts)
        },
        k={"t": k},
        ccf_groups=[CCFGroup(parts, ccf)],
        **options,
    )


@pytest.mark.parametrize("m, k", [(3, 2), (16, 2), (16, 12)])
def test_a_group_whose_tests_and_repairs_take_a_known_time(m, k):
    # Through the first test nothing ages, and until the first repairs are over
    # no part is back: a group that nobody mends, younger by the test.
    takes, mends = (surv.ExactEventTime.from_params(d) for d in (3.0, 20.0))
    plant = found_at_tests(
        m, k, takes, lambda i: mends, MGL(*letters(m), basis="rate")
    )
    t = np.array([1.0, 199.0, 203.5, 222.0])
    want = [fails(m, k, "rate", x)[0] for x in (1.0, 199.0, 200.5, 219.0)]
    np.testing.assert_allclose(plant.point_unavailability(t), want, rtol=1e-10)
    assert plant.point_unavailability([200.0, 202.9]) == pytest.approx(1.0)
    # Just after them, those that had failed by the test are back.
    assert plant.point_unavailability(223.5) < want[-1]


@pytest.mark.parametrize("m", [2, 12])
def test_how_fast_parts_come_back_after_a_test(m):
    # One cause fails all the parts at once, and any one part is enough: the
    # system is up where a part has been back since the cause last struck.
    life, law = E([RATE]), surv.Weibull.from_params([12.0, 1.7])
    plant = found_at_tests(m, 1, None, lambda i: law, BetaFactor(1.0))
    nodes, weights = np.polynomial.legendre.leggauss(40)

    def over(s, of):
        """The mean of ``of`` the time at which the cause last struck."""
        at = s * (1 + nodes) / 2
        inside = (weights * of(at) * RATE * np.exp(-RATE * (s - at))).sum()
        return s / 2 * inside + np.exp(-RATE * s) * float(of(np.zeros(1))[0])

    since = np.array([0.5, 3.0, 11.0, 30.0])
    back, rate = [], []
    for s in since:
        still = functools.partial(lambda s, at: law.sf([s])[0] + law.ff(at), s)
        back.append(over(s, lambda at: 1 - still(at) ** m))
        rises = over(s, lambda at: m * law.df([s])[0] * still(at) ** (m - 1))
        rate.append(rises - RATE * back[-1])
    down = float(life.ff([200.0])[0])
    up = np.exp(-RATE * since)
    found = plant.availability_rate(200.0 + since)
    want = down * np.array(rate) - (1 - down) * RATE * up
    np.testing.assert_allclose(found.rate, want, rtol=1e-4)
    np.testing.assert_allclose(
        plant.point_availability(200.0 + since),
        down * np.array(back) + (1 - down) * up,
        rtol=1e-5,
    )


@pytest.mark.parametrize(
    "takes, mends",
    [
        (None, W([12.0, 1.7])),
        (surv.ExactEventTime.from_params(3.0), E([1 / 15])),
        (E([1 / 2]), surv.ExactEventTime.from_params(9.0)),
        (surv.Gamma.from_params([2.0, 1.0]), W([12.0, 1.7])),
    ],
    ids=["repairs", "a test of 3 h", "tests at random", "both"],
)
def test_counted_and_told_apart_when_tests_take_time(takes, mends):
    # Repairs that differ in a last digit make parts that are not alike, which
    # are told apart: the other way to follow them.
    apart = [copy.deepcopy(mends) for _ in range(4)]
    for i, one in enumerate(apart):
        one.params = np.array(one.params) * (1 + 4e-16 * i)
    options = {"capacity": {f"a{i}": 10.0 for i in range(4)}}
    ccf = Shocks(1e-3, 1 / 3)
    one, two = (
        found_at_tests(4, 2, takes, of, ccf, **options)
        for of in (lambda i: mends, apart.__getitem__)
    )
    counted, each = (
        _ccf_groups._group_states(p, p.ccf_groups[0], np.zeros(1))
        for p in (one, two)
    )
    assert type(counted) is not type(each)
    t = np.array([150.0, 201.0, 204.0, 212.0, 215.0, 390.0, 407.0])
    for asked in (
        lambda p: p.point_unavailability(t),
        lambda p: p.availability_rate(t).rate,
        lambda p: [*p.availability_rate(t).node_rate.values()],
        lambda p: p.mean_unavailability(),
        lambda p: p.system_failure_frequency(),
        lambda p: [*p.birnbaum_importance().values()],
        lambda p: p.expected_events(450.0).system_failures,
        lambda p: p.capacity_distribution().probabilities,
    ):
        np.testing.assert_allclose(asked(one), asked(two), rtol=1e-10)
