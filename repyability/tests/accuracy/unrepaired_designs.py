"""The designs of a diagram that is not repaired: how reliable its parts must
be, and how many of each to fit. A design is right when what it is worth,
worked out here, is that of the best there is."""

import functools
import itertools
import math

import numpy as np
from scipy import optimize
from surpyval import FixedEventProbability

from repyability import BetaFactor, CCFGroup, ComponentOption
from repyability.tests.accuracy.diagrams import SAID, built, models
from repyability.tests.accuracy.standard import Answer, drawn, problem
from repyability.tests.accuracy.unrepaired import (
    Counted,
    Diagram,
    Life,
    System,
    a_diagram,
    a_life,
    when,
)


class Designed:
    """A diagram's chance of failing at the chance ``q[part]`` that each of
    its parts has failed, from every state of them."""

    def __init__(self, diagram: Diagram):
        self.parts = diagram.parts
        self.counted = Counted(diagram.parts, diagram.works)

    def fails(self, q):
        p = {part: 1 - np.asarray(chance) for part, chance in q.items()}
        return self.counted.chances(p, q)[1]

    def least(self, worth, chances, start, target, low=None):
        """The least that ``worth(x)`` can be with the chance of failing at
        most ``target``, the parts' ``chances(x)`` of having failed a
        function of it: the best of searches from ``start`` and from points
        drawn about it."""

        def over(x):
            """The logarithms of the chance of failing over the target, at
            ``x`` and a step from it along each of its numbers."""
            by = 1e-7
            at = np.c_[x, x[:, None] + by * np.eye(len(x))]
            each = np.log(self.fails(chances(at)) / target)
            return each[0], (each[1:] - each[0]) / by

        found, about = math.inf, np.random.default_rng(0)
        for by in (0.0, 0.5, 1.0):
            begun = start * np.exp(by * about.normal(size=len(start)))
            got = optimize.minimize(
                worth,
                begun,
                method="SLSQP",
                bounds=[(low, None)] * len(start),
                constraints={
                    "type": "ineq",
                    "fun": lambda x: -over(x)[0],
                    "jac": lambda x: -over(x)[1],
                },
                options={"ftol": 1e-13, "maxiter": 300},
            )
            if over(got.x)[0] < 1e-7:
                found = min(found, float(worth(got.x)))
        return found


@drawn("every state counted, each design found by a search of its own")
def how_reliable(rng):
    """How reliable each part must be for the system to reach a target: all
    alike, improved alike, by the least change, and at the least cost."""
    diagram = a_diagram(rng, int(rng.integers(1, 6)))
    designed, parts = Designed(diagram), diagram.parts
    half = FixedEventProbability.from_params(0.5)
    rbd = built(diagram, {part: half for part in parts})
    now = {part: float(10 ** rng.uniform(-2.5, -0.3)) for part in parts}
    if designed.fails(now) < 1e-9:
        return
    # The target as the number that it is given as, so close to 1 or less.
    fails = max(designed.fails(now) * 10 ** rng.uniform(-3, -0.1), 1e-10)
    target, current = 1 - fails, {part: 1 - q for part, q in now.items()}
    fails = 1 - target

    def failing(ask):
        """Each part's chance of failing in what ``ask`` gives."""

        def found():
            given = ask()
            return [1 - given[part] for part in parts]

        return found

    alike = when(
        lambda q: designed.fails({part: q for part in parts}), fails, 1e-20, 1
    )
    yield Answer(
        SAID + "equal_allocation",
        failing(lambda: rbd.equal_allocation(target)),
        [alike] * len(parts),
    )

    weights = {part: float(rng.uniform(0.2, 3)) for part in parts}
    fixed = [part for part in parts if rng.random() < 0.3]
    left = {part: now[part] if part in fixed else 0.0 for part in parts}
    if designed.fails(left) > 0.9 * fails:
        fixed = []

    def by(factor):
        return {
            part: q if part in fixed else q * factor ** weights[part]
            for part, q in now.items()
        }

    factor = when(lambda y: designed.fails(by(y)), fails, 1e-60, 1)
    yield Answer(
        SAID + "improvement_allocation",
        failing(
            lambda: rbd.improvement_allocation(target, current, fixed, weights)
        ),
        [by(factor)[part] for part in parts],
    )

    # The least change of the log-odds from an even chance, weighed.
    heavy = np.array([weights[part] for part in parts])

    def odds(s):
        return {part: 1 / (1 + np.exp(s_)) for part, s_ in zip(parts, s)}

    def change(s):
        return float(np.sum(np.square(s) / heavy))

    if fails < 0.4:
        least = designed.least(
            change, odds, np.full(len(parts), math.log(1 / alike - 1)), fails
        )
        yield from worth(
            "simple_allocation",
            designed,
            lambda: rbd.simple_allocation(target, weights),
            lambda given: change(
                [math.log(p / (1 - p)) for p in map(given.get, parts)]
            ),
            least,
            fails,
        )

    # The cheapest, each part's cost exp((1 - f) u) with its chance of
    # working u of the way, as odds, from now to the most it can be.
    most = {part: now[part] * 10 ** rng.uniform(-4, -0.5) for part in parts}
    ease = {part: float(rng.uniform(0, 0.95)) for part in parts}
    steep = np.array([1 - ease[part] for part in parts])
    if designed.fails(most) > 0.5 * fails:
        return

    def between(z):
        far = z / steep.reshape(-1, *[1] * (np.ndim(z) - 1))
        return {
            part: (now[part] + u * most[part]) / (1 + u)
            for part, u in zip(parts, far)
        }

    def spent(given):
        return math.fsum(
            math.exp(
                (1 - ease[part])
                * (given[part] - current[part])
                / (1 - most[part] - given[part])
            )
            for part in parts
        )

    start = when(
        lambda y: -designed.fails(between(np.full(len(parts), y))), -fails
    )
    least = designed.least(
        lambda z: float(np.logaddexp.reduce(z)),
        between,
        np.full(len(parts), start),
        fails,
        low=0.0,
    )
    yield from worth(
        "cost_based_allocation",
        designed,
        lambda: rbd.cost_based_allocation(
            target, current, {part: 1 - q for part, q in most.items()}, ease
        ),
        spent,
        math.exp(least),
        fails,
    )


def worth(name, designed, ask, value, best, fails):
    """What a design is worth against the ``best``, and that it meets the
    target: a chance ``fails`` of failing, or less."""

    def met():
        given = ask()
        return max(designed.fails({p: 1 - given[p] for p in given}), fails)

    yield Answer(SAID + name + " target met", met, fails)
    yield Answer(SAID + name, lambda: max(value(ask()), best), best)


@drawn("the level that the least reliable are raised to, by halving")
def least_effort(rng):
    """Parts in series, the least reliable raised to one level."""
    parts = [f"p{i + 1}" for i in range(int(rng.integers(1, 7)))]
    diagram = Diagram(parts, [*zip(["s", *parts], [*parts, "t"])])
    half = FixedEventProbability.from_params(0.5)
    rbd = built(diagram, {part: half for part in parts})
    now = {part: float(rng.uniform(0.3, 0.999)) for part in parts}
    target = math.prod(now.values()) ** float(rng.uniform(0, 1))

    def raised(level):
        return [max(p, level) for p in now.values()]

    level = when(lambda x: math.prod(raised(x)), target, 1e-3, 1)
    yield Answer(
        SAID + "minimum_effort_allocation",
        lambda: [
            1 - p
            for p in map(rbd.minimum_effort_allocation(target, now).get, parts)
        ],
        [1 - p for p in raised(level)],
    )


@drawn("every design tried, every state of the parts counted")
def how_many(rng):
    """How many copies of each part to fit: of its own kind or a choice of
    kinds, all running or as cold spares, so many of them needed; the best
    within a budget, the cheapest to a target, and every one between."""
    diagram = a_diagram(rng, int(rng.integers(1, 5)))
    designed, parts = Designed(diagram), diagram.parts
    mean = 1000 * math.exp(rng.uniform(-1, 1))
    lives = {
        part: a_life(rng, mean * math.exp(rng.uniform(-0.5, 0.5)))
        for part in parts
    }
    together = [str(p) for p in parts[:2]] if rng.random() < 0.3 else []
    if len(together) == 2:
        lives[together[1]] = lives[together[0]]
    else:
        together = []
    t = mean * 10 ** rng.uniform(-3, 2)
    q = {part: float(life.fails(t)) for part, life in lives.items()}
    p = {part: float(life.lasts(t)) for part, life in lives.items()}
    most = {part: int(rng.integers(1, 5)) for part in parts}
    costs, needs, how, sure, designs = {}, {}, {}, {}, {}
    skipped = bool(rng.random() < 0.5)
    # Each part's designs: the chances that it works and that it has failed,
    # and its price.
    for part in parts:
        price = int(rng.integers(1, 10))
        costs[part], needs[part], how[part] = price, 1, "active"
        style = "plain" if part in together else rng.choice(STYLES)
        each = {
            n: (*one_of(p[part], q[part], n), price * n)
            for n in range(1, most[part] + 1)
        }
        if style == "several" and most[part] > 1:
            k = needs[part] = int(rng.integers(2, most[part] + 1))
            each = {
                n: (
                    at_least(k, n, p[part], q[part]),
                    at_least(n - k + 1, n, q[part], p[part]),
                    price * n,
                )
                for n in range(k, most[part] + 1)
            }
        elif style in ("cold", "choose"):
            lives[part] = one = Life("exponential", (1 / lives[part].mean,))
            q[part], how[part] = float(one.fails(t)), str(style)
            p[part] = float(one.lasts(t))
            sure[part] = float(1 - rng.choice([0, 1]) * rng.uniform(0, 0.2))
            each = {
                (n, "cold"): (
                    *in_turn(n, t / one.mean, sure[part], skipped),
                    price * n,
                )
                for n in range(1, most[part] + 1)
            }
            if style == "choose":
                for n in range(1, most[part] + 1):
                    found = one_of(p[part], q[part], n)
                    each[n, "active"] = *found, price * n
        elif style == "kinds":
            others = [float(c) for c in 10 ** rng.uniform(-2, -0.3, 2)]
            prices = [int(c) for c in rng.integers(1, 10, 2)]
            costs[part] = [
                ComponentOption(f"kind {i}", 1 - chance, cost)
                for i, (chance, cost) in enumerate(zip(others, prices))
            ]
            each = {
                (a, b): (
                    1 - others[0] ** a * others[1] ** b,
                    others[0] ** a * others[1] ** b,
                    a * prices[0] + b * prices[1],
                )
                for a in range(most[part] + 1)
                for b in range(most[part] + 1 - a)
                if a + b
            }
        designs[part] = each
    groups, beta = [], float(rng.uniform(0.01, 0.3))
    if together:
        # A split of the chance itself is meant for chances up to a tenth.
        basis = "probability" if q[together[0]] < 0.1 else "rate"
        groups = [CCFGroup(together, BetaFactor(beta, basis=basis))]
    rbd = built(diagram, models(System(diagram, lives)), ccf_groups=groups)
    every = [*itertools.product(*(designs[part] for part in parts))]
    chosen = np.array(
        [
            [designs[part][way] for part, way in zip(parts, ways)]
            for ways in every
        ]
    )
    working = dict(zip(parts, chosen[:, :, 0].T))
    failing = dict(zip(parts, chosen[:, :, 1].T))
    price = chosen[:, :, 2].sum(1)
    if together:
        # Struck by the cause they share all copies fail; else each copy may
        # by causes of its own.
        out, left = q[together[0]], p[together[0]]
        cause, alone = beta * out, (1 - beta) * out
        spared, single = 1 - cause, 1 - alone
        if basis == "rate":
            spared, single = left**beta, left ** (1 - beta)
            cause, alone = 1 - spared, 1 - single
        ups, downs = dict(working), dict(failing)
        lost, dead = dict(working), dict(failing)
        for part in together:
            count = np.array([ways[parts.index(part)] for ways in every])
            ups[part], downs[part] = one_of(single, alone, count)
            lost[part], dead[part] = np.zeros(len(every)), np.ones(len(every))
        chances = designed.counted.chances
        works, fails = spared * np.array(chances(ups, downs))
        struck = cause * np.array(chances(lost, dead))
        works, fails = works + struck[0], fails + struck[1]
    else:
        works, fails = designed.counted.chances(working, failing)

    options = dict(t=t, max_units=most, required=needs, strategy=how)
    if sure:
        takes = "start_probability" if skipped else "switching_probability"
        options[takes] = sure
    place = {ways: i for i, ways in enumerate(every)}

    def of(found) -> int:
        """The place of a design among them all."""
        ways = []
        for part in parts:
            mix = found.mix.get(part)
            if isinstance(costs[part], list):
                ways.append((mix.get("kind 0", 0), mix.get("kind 1", 0)))
            elif part in sure:
                ways.append((found.units[part], found.strategy[part]))
            else:
                ways.append(found.units[part])
        return place[tuple(ways)]

    budget = float(rng.integers(price.min(), price.max() + 1))
    within = price <= budget

    def best():
        return rbd.allocate_redundancy(costs, budget=budget, **options)

    # What a design is worth is its lesser chance: of failing, or, long after
    # its parts' lives, of still working.
    for chance, which in (fails, "budget"), (
        1 / np.maximum(works, 1e-12),
        "budget late",
    ):
        yield Answer(
            SAID + "allocate_redundancy " + which,
            lambda chance=chance: chance[of(best())],
            chance[within].min(),
        )
    yield Answer(
        SAID + "allocate_redundancy reliability",
        lambda: 1 - best().reliability,
        fails[within].min(),
        size=max(fails[within].min(), 1e-10),
    )
    yield Answer(
        SAID + "allocate_redundancy reliability late",
        lambda: best().reliability,
        works[within].max(),
    )
    # A target between two designs' chances, clear of both.
    order = np.argsort(works - fails)
    less, more = order[:-1], order[1:]
    apart = np.where(
        works[less] < 0.5,
        works[more] > 1.001 * np.maximum(works[less], 1e-12),
        fails[less] > 1.001 * np.maximum(fails[more], 1e-12),
    )
    if apart.any():
        i = int(rng.choice(np.flatnonzero(apart)))
        i, j = less[i], more[i]
        target = math.sqrt(max(works[i], 1e-13) * works[j])
        if works[i] >= 0.5:
            target = 1 - math.sqrt(fails[i] * max(fails[j], 1e-13))
        meets = works - fails >= works[j] - fails[j]

        def cheapest():
            return rbd.allocate_redundancy(costs, target=target, **options)

        yield Answer(
            SAID + "allocate_redundancy target",
            lambda: price[of(cheapest())],
            price[meets].min(),
        )
        yield Answer(
            SAID + "allocate_redundancy target met",
            lambda: float(meets[of(cheapest())]),
            1.0,
        )

    # It has the best there is for every spend, and none that another beats.
    spends = np.unique(price)
    late = 1 / np.maximum(works, 1e-12)
    for chance, which in (np.maximum(fails, 1e-12), ""), (late, " late"):

        def front(chance=chance):
            found = rbd.redundancy_front(costs, **options)
            return [(design.cost, chance[of(design)]) for design in found]

        yield Answer(
            SAID + "redundancy_front" + which,
            lambda front=front: [
                min(f for c, f in front() if c <= most) for most in spends
            ],
            [chance[price <= most].min() for most in spends],
        )
        yield Answer(
            SAID + "redundancy_front each" + which,
            lambda front=front, chance=chance: [
                f / chance[price <= c].min() for c, f in front()
            ],
            1.0,
        )


@drawn("every number of copies tried, and every way to share the spend")
def how_good_and_many(rng):
    """How reliable the copies of two parts are to be and how many of each
    to fit, within a budget: the more reliable, the steeper their price."""
    diagram = a_diagram(rng, int(rng.integers(2, 6)))
    designed, parts = Designed(diagram), diagram.parts
    q = {part: float(10 ** rng.uniform(-9, -0.5)) for part in parts}
    rbd = built(
        diagram,
        {n: FixedEventProbability.from_params(out) for n, out in q.items()},
    )
    two = [str(part) for part in rng.choice(parts, 2, replace=False)]
    fit = {part: float(rng.uniform(1, 10)) for part in two}
    steep = {part: float(rng.uniform(0.5, 5)) for part in two}
    power = float(rng.uniform(0.5, 2))
    low, high = float(rng.uniform(0.3, 0.8)), 1 - 10 ** rng.uniform(-5, -2)
    cap = int(rng.integers(1, 6))

    def price(part, r, n):
        return n * (fit[part] + steep[part] * (-1 / np.log(r)) ** power)

    def bought(part, spend, n):
        """How reliable ``n`` copies are that cost so much."""
        each = np.maximum((spend / n - fit[part]) / steep[part], 1e-300)
        return np.clip(np.exp(-1 / each ** (1 / power)), low, high)

    one, other = two
    least = price(one, low, 1) + price(other, low, 1)
    budget = float(least * rng.uniform(1.1, 5))
    best = math.inf
    for n, m in itertools.product(range(1, cap + 1), repeat=2):
        spare = budget - price(other, low, m)
        if spare < price(one, low, n):
            continue
        ends = low, float(bought(one, spare, n))
        for _ in range(6):
            r = np.linspace(*ends, 201)
            left = budget - price(one, r, n)
            each = {**q, one: (1 - r) ** n}
            each[other] = (1 - bought(other, left, m)) ** m
            found = np.broadcast_to(designed.fails(each), r.shape)
            i = int(np.argmin(found))
            best = min(best, float(found[i]))
            ends = r[max(i - 1, 0)], r[min(i + 1, 200)]

    def chosen():
        return rbd.allocate_reliability_redundancy(
            {
                part: lambda r, n, part=part: float(price(part, r, n))
                for part in two
            },
            budget=budget,
            bounds=(low, float(high)),
            max_units=cap,
        )

    def fails():
        found = chosen()
        good, count = found.component_reliability, found.units
        spent = sum(price(part, good[part], count[part]) for part in two)
        if spent > budget * (1 + 1e-6):
            return math.nan
        each = {part: (1 - good[part]) ** count[part] for part in two}
        return max(float(designed.fails({**q, **each})), best)

    yield Answer(SAID + "allocate_reliability_redundancy", fails, best)
    yield Answer(
        SAID + "allocate_reliability_redundancy reliability",
        lambda: chosen().reliability,
        1 - best,
    )


@problem(
    "published: W.-C. Yeh, 'Novel General Active Reliability Redundancy "
    "Allocation Problems and Algorithm', arXiv:2109.13659, 2021: the series "
    "system of its Table 1, solved in its Example 1"
)
def five_in_series():
    """How reliable the copies of five parts in series are to be, and how
    many of each to fit, within a volume, a cost and a weight."""
    given = {
        "p1": (2.330e-5, 1, 7),
        "p2": (1.450e-5, 2, 8),
        "p3": (0.541e-5, 3, 8),
        "p4": (8.050e-5, 4, 6),
        "p5": (1.950e-5, 2, 9),
    }

    def use(part):
        cost, volume, weight = given[part]
        return lambda r, n: {
            "volume": volume * n**2,
            "cost": cost
            * (-1000 / math.log(r)) ** 1.5
            * (n + math.exp(n / 4)),
            "weight": weight * n * math.exp(n / 4),
        }

    limits = {"volume": 110.0, "cost": 175.0, "weight": 200.0}
    half = FixedEventProbability.from_params(0.5)
    rbd = built(
        Diagram([*given], [*zip(["s", *given], [*given, "t"])]),
        dict.fromkeys(given, half),
    )
    best = functools.cache(
        lambda: rbd.allocate_reliability_redundancy(
            {part: use(part) for part in given},
            budget=limits,
            bounds=(0.7, 0.99),
            max_units=4,
        )
    )

    def fails():
        """What it chose is worth, where that is within the limits."""
        r, n = best().component_reliability, best().units
        for limit, most in limits.items():
            if sum(use(p)(r[p], n[p])[limit] for p in given) > most + 1e-6:
                return math.nan
        return 1 - math.prod(1 - (1 - r[p]) ** n[p] for p in given)

    yield Answer(
        SAID + "allocate_reliability_redundancy", fails, 1 - 0.9316823242437
    )
    yield Answer(
        SAID + "allocate_reliability_redundancy units",
        lambda: [best().units[part] for part in given],
        [3, 2, 2, 3, 3],
    )


STYLES = ["plain", "plain", "several", "cold", "choose", "kinds"]


def at_least(k, n, p, q) -> float:
    """The chance that ``k`` or more of ``n`` do what each does with chance
    ``p``, and does not with ``q``."""
    return math.fsum(
        math.comb(n, i) * p**i * q ** (n - i) for i in range(k, n + 1)
    )


def one_of(p, q, n) -> tuple:
    """The chances that one or more of ``n`` alike work, and that all have
    failed, from the chances ``p`` and ``q`` that one does and has."""
    if p < 0.5:
        return -np.expm1(n * math.log1p(-p)), np.exp(n * math.log1p(-p))
    return 1 - q**n, q**n


def in_turn(n, count, sure, skipped) -> tuple:
    """The chances that a unit and ``n - 1`` cold spares, one operating at a
    time, still work and that they have failed, when ``count`` failures are
    expected of one that is always replaced. A spare takes over with a
    chance ``sure``; else it is ``skipped`` for the next, or all is lost."""

    def lasts(failures):
        """The chance of still operating after so many failures."""
        if not skipped:
            return sure**failures if failures < n else 0.0
        return math.fsum(
            math.comb(n - 1, k) * sure**k * (1 - sure) ** (n - 1 - k)
            for k in range(failures, n)
        )

    chance = [
        math.exp(-count) * count**i / math.factorial(i) for i in range(60)
    ]
    works = math.fsum(c * lasts(i) for i, c in enumerate(chance[:n]))
    if works < 0.5:
        return works, 1 - works
    return works, math.fsum(c * (1 - lasts(i)) for i, c in enumerate(chance))
