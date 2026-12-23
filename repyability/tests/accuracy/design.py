"""Allocations: what each part of a system must achieve for the system to
reach a target, against handbooks' examples and answers worked out by
bisection on each method's own rule."""

import itertools
import math

import mpmath
from surpyval import FixedEventProbability

from repyability import RBD, NonRepairableRBD
from repyability.tests.accuracy.standard import Answer, drawn, problem

BRIDGE = [
    ("s", "a"),
    ("s", "b"),
    ("a", "c"),
    ("b", "c"),
    ("a", "d"),
    ("c", "d"),
    ("c", "e"),
    ("b", "e"),
    ("d", "t"),
    ("e", "t"),
]


def in_series(names) -> list:
    """The edges of a system that needs every one of ``names``."""
    names = ["s", *names, "t"]
    return list(zip(names, names[1:]))


def solved(value, low, high):
    """Where the increasing ``value`` reaches 0, between ``low`` and
    ``high``: halved until nothing is left between them."""
    while True:
        middle = (low + high) / 2
        if not low < middle < high:
            return middle
        if value(middle) < 0:
            low = middle
        else:
            high = middle


@problem(
    "published: MIL-HDBK-338B, Electronic Reliability Design Handbook, 1998: "
    "section 6.3, examples 5 (pp. 6-10, 6-11), 7 (table 6.3-1, p. 6-16) and "
    "8 (pp. 6-18, 6-19), to the figures printed"
)
def the_handbook_s_examples():
    """Equal apportionment of 0.729 over three subsystems, feasibility of
    objectives for a system of six over 120 hours, and the least effort
    from 0.90, 0.80 and 0.85 to 0.70."""
    three = RBD(in_series("ABC"))
    yield Answer(
        "RBD.equal_allocation",
        list(three.equal_allocation(0.729).values()),
        0.90,
    )
    need = three.minimum_effort_allocation(
        0.70, {"A": 0.90, "B": 0.80, "C": 0.85}
    )
    yield Answer(
        "RBD.minimum_effort_allocation",
        [round(need[name], 3) for name in "ABC"],
        [0.900, 0.882, 0.882],
    )
    ratings = {
        "propulsion": (5, 6, 5, 5),
        "ordnance": (7, 6, 10, 2),
        "guidance": (10, 10, 5, 5),
        "flight control": (8, 8, 5, 7),
        "structure": (4, 2, 10, 8),
        "auxiliary power": (6, 5, 5, 5),
    }
    need = RBD(in_series(ratings)).feasibility_allocation(0.90, ratings, 120.0)
    yield Answer(
        "RBD.feasibility_allocation failure_rate",
        [round(1e6 * need.failure_rate[name]) for name in ratings],
        [85, 96, 284, 255, 73, 85],
    )


@problem(
    'published: S. Morris, "Reliability allocation", Reliability Analytics '
    "Blog, 9 October 2011, AGREE example, questions 1 to 3; and "
    "MIL-HDBK-338-1A, 1988, figure 6.3.3-1, pp. 6-14 to 6-16, by the exact "
    "formula of MIL-HDBK-338B, section 7.7.3.2"
)
def agree_as_published():
    """AGREE's allocation of 0.9 over 4 hours to four subsystems: of 20
    components each, with the third of 40, with the third of an importance
    of 0.1, to the figures printed; and the handbook's own four, whose
    fourth it prints by a first-order formula, at 45 hours for 43.9."""
    rbd = RBD(in_series([1, 2, 3, 4]))
    alike = dict.fromkeys([1, 2, 3, 4], 20)
    for modules, importance, others, third in (
        (alike, {}, (0.00659, 152, 0.974), (0.00659, 152, 0.974)),
        ({**alike, 3: 40}, {}, (0.00527, 190, 0.979), (0.01054, 95, 0.959)),
        (alike, {3: 0.1}, (0.00659, 152, 0.974), (0.07526, 13, 0.740)),
    ):
        need = rbd.agree_allocation(0.9, modules, 4.0, importance)
        right = [others, others, third, others]
        for i, (field, places) in enumerate(
            (("failure_rate", 5), ("mttf", None), ("reliability", 3))
        ):
            yield Answer(
                f"RBD.agree_allocation {field}",
                [round(value, places) for value in need[field].values()],
                [row[i] for row in right],
            )
    modules = {1: 20, 2: 30, 3: 200, 4: 50}
    importance = {1: 0.7, 2: 0.5, 3: 0.8, 4: 0.2}
    need = rbd.agree_allocation(0.9, modules, 4.0, importance)
    lives = [round(life) for life in need.mttf.values()]
    yield Answer("RBD.agree_allocation mttf", lives[:3], [398, 189, 45])
    yield Answer(
        "RBD.agree_allocation reliability",
        [round(r, 3) for r in need.reliability.values()][:3],
        [0.990, 0.979, 0.915],
    )


@problem(
    'published: A. Mettas, "Reliability allocation and optimization for '
    'complex systems", Proceedings of the Annual Reliability and '
    "Maintainability Symposium, 2000, pp. 216-221; its example of five "
    "cases as the table is printed in ReliaSoft's System Analysis "
    'Reference, chapter "Reliability Importance and Optimized Reliability '
    'Allocation (Analytical)"'
)
def the_cheapest_as_published():
    """The cheapest way for three components in series to reach 0.90 at 100
    hours, none past 0.999. A component is easy, moderate or hard to
    improve: 1, 5 or 9 on a scale of ten."""
    life = math.exp(-((100.0 / 312.0) ** 1.318))
    easy, moderate, hard = 0.9, 0.5, 0.1
    rbd = RBD(in_series([1, 2, 3]))
    for now, feasibility, right in (
        ([life] * 3, [moderate] * 3, [0.9655, 0.9655, 0.9655]),
        ([life] * 3, [easy, moderate, hard], [0.9874, 0.9633, 0.9463]),
        ([0.7, 0.8, 0.9], [easy] * 3, [0.9552, 0.9649, 0.9765]),
        ([0.7, 0.8, 0.9], [easy, moderate, hard], [0.9790, 0.9553, 0.9624]),
        ([0.7, 0.8, 0.9], [hard, easy, moderate], [0.9295, 0.9884, 0.9797]),
    ):
        need = rbd.cost_based_allocation(
            0.90,
            dict(enumerate(now, 1)),
            dict.fromkeys([1, 2, 3], 0.999),
            dict(enumerate(feasibility, 1)),
        )
        yield Answer("RBD.cost_based_allocation", list(need.values()), right)


def drawn_target(rng) -> float:
    """A reliability from 0.5 up to one failure in a million."""
    return 1.0 - 0.5 * 10.0 ** rng.uniform(-6.0, 0.0)


@drawn("each share worked out in 40-digit arithmetic")
def shares_of_a_series_system(rng):
    """AGREE and feasibility of objectives over two to eight subsystems,
    some of little importance, some operating for part of the mission."""
    n = int(rng.integers(2, 9))
    nodes = list(range(n))
    rbd = RBD(in_series(nodes))
    target = drawn_target(rng)
    mission = 10.0 ** rng.uniform(0.0, 4.0)
    modules = {i: int(m) for i, m in enumerate(rng.integers(1, 200, n))}
    importance = {
        i: float(10.0 ** rng.uniform(-3.0, 0.0))
        for i in nodes
        if rng.random() < 0.5
    }
    times = {
        i: float(rng.uniform(0.01, 1.0) * mission)
        for i in nodes
        if rng.random() < 0.5
    }
    ratings = {
        i: tuple(row)
        for i, row in enumerate(rng.integers(1, 11, (n, 4)).tolist())
    }
    products = {i: math.prod(row) for i, row in ratings.items()}
    for name, need, weights, matters, lasts in (
        (
            "RBD.agree_allocation",
            rbd.agree_allocation(target, modules, mission, importance, times),
            modules,
            importance,
            times,
        ),
        (
            "RBD.feasibility_allocation",
            rbd.feasibility_allocation(target, ratings, mission),
            products,
            {},
            {},
        ),
    ):
        with mpmath.workdps(40):
            total = mpmath.fsum(weights.values())
            for i in nodes:
                share = mpmath.mpf(target) ** (weights[i] / total)
                right = 1 - (1 - share) / mpmath.mpf(matters.get(i, 1.0))
                time = mpmath.mpf(lasts.get(i, mission))
                if right <= 0:
                    right, life, rate = 0, 0, math.inf
                else:
                    life = time / -mpmath.log(right)
                    rate = 1 / life
                yield Answer(
                    f"{name} reliability", need.reliability[i], float(right)
                )
                yield Answer(f"{name} mttf", need.mttf[i], float(life))
                if right:
                    yield Answer(
                        f"{name} failure_rate",
                        need.failure_rate[i],
                        float(rate),
                    )


@drawn("each method's own rule for a series system, solved by bisection")
def improvements_of_a_series_system(rng):
    """The least effort, the proportional, the cheapest and the structural
    allocation, over two to six components, to a target that leaves down to
    a ten-thousandth of the system's chance of failing, by the chance of
    failing each gives a component."""
    n = int(rng.integers(2, 7))
    nodes = list(range(n))
    rbd = RBD(in_series(nodes))
    now = {i: 1.0 - float(10.0 ** rng.uniform(-4.0, -0.2)) for i in nodes}
    fails = {i: 1.0 - now[i] for i in nodes}
    has = -math.expm1(math.fsum(math.log1p(-q) for q in fails.values()))
    target = 1.0 - has * float(10.0 ** rng.uniform(-4.0, -0.05))

    def beyond(chances):
        """How far these chances of failing take the system past the
        target: below 0 where it does better."""
        log_target = math.log1p(-(1.0 - target))
        return log_target - math.fsum(math.log1p(-q) for q in chances)

    # Every component that is worse than one level is brought to it.
    level = solved(
        lambda q: beyond(min(q, fails[i]) for i in nodes),
        0.0,
        max(fails.values()),
    )
    need = rbd.minimum_effort_allocation(target, now)
    yield Answer(
        "RBD.minimum_effort_allocation",
        [1.0 - need[i] for i in nodes],
        [min(level, fails[i]) for i in nodes],
    )

    # Every chance of failing is multiplied by one factor.
    factor = solved(lambda x: beyond(x * fails[i] for i in nodes), 0.0, 1.0)
    need = rbd.improvement_allocation(target, now)
    yield Answer(
        "RBD.improvement_allocation",
        [1.0 - need[i] for i in nodes],
        [factor * fails[i] for i in nodes],
    )

    # At the cheapest, a little more of the system's log reliability costs
    # the same from every component that is improved, and more than that
    # from one that is not. That price falls with the gap that is left to
    # the component's best.
    ease = {i: float(rng.uniform(0.05, 0.95)) for i in nodes}
    top = {
        i: 1.0 - min(fails[i], float(rng.uniform(0.0, 0.5 * (1 - target) / n)))
        for i in nodes
    }
    gaps = {i: fails[i] - (1.0 - top[i]) for i in nodes}

    def log_price(i, gap):
        return (
            (1.0 - ease[i]) * (gaps[i] - gap) / gap
            + math.log((1.0 - ease[i]) * gaps[i] * (top[i] - gap))
            - 2.0 * math.log(gap)
        )

    def failing(i, paid):
        gap = gaps[i]
        if gap and log_price(i, gap) < paid:
            gap = solved(lambda left: paid - log_price(i, left), 0.0, gap)
        return (1.0 - top[i]) + gap

    paid = solved(lambda x: -beyond(failing(i, x) for i in nodes), -50.0, 1e9)
    need = rbd.cost_based_allocation(target, now, top, ease)
    yield Answer(
        "RBD.cost_based_allocation",
        [1.0 - need[i] for i in nodes],
        [failing(i, paid) for i in nodes],
    )

    # The least change of the log-odds from even: each one's is its weight
    # times its chance of failing, times one number.
    weights = {i: float(rng.uniform(0.2, 5.0)) for i in nodes}

    def shaken(i, x):
        log_odds = solved(
            lambda s: s * (1.0 + math.exp(s)) - weights[i] * x, -60.0, 60.0
        )
        return 1.0 / (1.0 + math.exp(log_odds))

    x = solved(lambda x: -beyond(shaken(i, x) for i in nodes), -300.0, 1e20)
    need = rbd.simple_allocation(target, weights)
    yield Answer(
        "RBD.simple_allocation",
        [1.0 - need[i] for i in nodes],
        [shaken(i, x) for i in nodes],
    )


@drawn("every state of the parts counted, and bisection, in 30 digits")
def allocations_on_a_bridge(rng):
    """One reliability for every part of a bridge, and one factor on every
    chance of failing, by the chance of failing each gives a part."""
    target = drawn_target(rng)
    now = {p: float(r) for p, r in zip("abcde", rng.uniform(0.3, 0.99, 5))}
    rbd = RBD(BRIDGE)

    def fails(q):
        # The chance that the bridge fails, given its parts'.
        total = mpmath.mpf(0)
        for up in itertools.product((0, 1), repeat=5):
            a, b, c, d, e = up
            if not (a and d or b and e or c and (a or b) and (d or e)):
                total += mpmath.fprod(
                    1 - x if stands else x for stands, x in zip(up, q)
                )
        return total

    with mpmath.workdps(30):
        may_fail = 1 - mpmath.mpf(target)
        one = solved(
            lambda q: fails([q] * 5) - may_fail, mpmath.mpf(0), mpmath.mpf(1)
        )
        start = [1 - mpmath.mpf(r) for r in now.values()]
        factor = solved(
            lambda x: fails([min(x * q, 1) for q in start]) - may_fail,
            mpmath.mpf(0),
            1 / min(start),
        )
        in_proportion = [float(min(factor * q, 1)) for q in start]
    need = rbd.equal_allocation(target)
    yield Answer(
        "RBD.equal_allocation", [1.0 - need[p] for p in now], float(one)
    )
    need = rbd.improvement_allocation(target, now)
    yield Answer(
        "RBD.improvement_allocation",
        [1.0 - need[p] for p in now],
        in_proportion,
    )


@drawn("every number of copies of every component counted")
def copies_within_a_budget(rng):
    """The best numbers of copies of three or four components in series, or
    of a bridge's five, that a budget buys."""
    shape = int(rng.integers(3, 6))
    nodes = "abcde"[:shape]
    edges = BRIDGE if shape == 5 else in_series(nodes)
    fails = dict(zip(nodes, rng.uniform(0.01, 0.4, shape).tolist()))
    costs = dict(zip(nodes, rng.integers(3, 10, shape).tolist()))
    spare = int(rng.integers(0, 21))
    budget = sum(costs.values()) + spare
    rbd = NonRepairableRBD(
        edges,
        {p: FixedEventProbability.from_params(q) for p, q in fails.items()},
    )

    def works(up):
        if shape < 5:
            return all(up)
        a, b, c, d, e = up
        return a and d or b and e or c and (a or b) and (d or e)

    states = [
        up for up in itertools.product((0, 1), repeat=shape) if works(up)
    ]
    best = 0.0
    counts = [range(1, spare // costs[p] + 2) for p in nodes]
    for copies in itertools.product(*counts):
        if sum(n * costs[p] for n, p in zip(copies, nodes)) > budget:
            continue
        lost = [fails[p] ** n for n, p in zip(copies, nodes)]
        best = max(
            best,
            math.fsum(
                math.prod(1.0 - q if u else q for u, q in zip(up, lost))
                for up in states
            ),
        )
    found = rbd.allocate_redundancy(costs, budget=budget)
    yield Answer(
        "NonRepairableRBD.allocate_redundancy unreliability",
        1.0 - found.reliability,
        1.0 - best,
    )
