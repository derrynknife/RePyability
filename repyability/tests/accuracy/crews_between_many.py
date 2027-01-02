"""Systems of 8 to 12 parts that share a few repair crews, and pairs that
share one.

A failed part takes a free crew, or waits its turn for one, first come first
served. The orders that ten parts may wait in run into the millions, so the
right answers here go round them.

``AtOneRate``: where every repair is exponential, at one rate whatever it is
of, the chance that just the parts ``S`` are down is in closed form: it goes
as the product of their failure rates over the repair's, times the orders
they may have failed in, over the crews at work as each came. (F. Baskett, K.
M. Chandy, R. R. Muntz and F. G. Palacios, "Open, closed, and mixed networks
of queues with different classes of customers", Journal of the ACM 22(2),
1975: the parts are the customers, the crews one station, and the parts at
work another that none waits at.) The lives may be of any shape: only their
means count.

``OfKinds``: where the parts are of two kinds, alike within each, the order
of the kinds in the queue is all there is to follow, and ``chain`` follows
it."""

import functools
import math

import numpy as np
import surpyval as surv
from scipy.special import digamma

from repyability import PerfectReliability, RepairableRBD
from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.shared import a_component
from repyability.tests.accuracy.standard import Answer, drawn
from repyability.tests.accuracy.unrepaired import slopes_beside

SAID = "RepairableRBD."


def in_groups(groups, components, crews):
    """The diagram of some groups of parts one after another, each ``(how
    many of its parts are needed, the parts)``."""
    edges, votes, before = [], {}, "in"
    components = dict(components)
    for place, (needed, parts) in enumerate(groups):
        vote = f"vote {place}"
        components[vote], votes[vote] = PerfectReliability, needed
        for part in parts:
            edges += [(before, part), (part, vote)]
        before = vote
    edges.append((before, "out"))
    return RepairableRBD(edges, components, k=votes, repair_crews=crews)


def each(values, parts) -> np.ndarray:
    return np.array([values[part] for part in parts])


class AtOneRate:
    """Parts of these mean lives, each repaired in a time of this mean by one
    of ``crews``, in ``groups`` as ``in_groups`` has them: each set of them
    down (rows), and its chance."""

    def __init__(self, means, repair, crews, groups):
        count = len(means)
        sets = np.arange(2**count)[:, None] >> np.arange(count) & 1
        self.down, self.groups = sets == 1, groups
        orders = np.array(
            [
                math.prod(j / min(j, crews) for j in range(1, size + 1))
                for size in range(count + 1)
            ]
        )
        chance = orders[sets.sum(axis=1)] * np.prod(
            np.where(self.down, repair / np.asarray(means), 1.0), axis=1
        )
        self.chance = chance / chance.sum()
        self.failed = self.fails(self.down)

    def fails(self, down) -> np.ndarray:
        """Whether the system is down with the parts ``down``."""
        return functools.reduce(
            np.logical_or,
            (
                down[:, parts].sum(axis=1) > len(parts) - needed
                for needed, parts in self.groups
            ),
        )

    def holding(self, part, is_down) -> np.ndarray:
        """Whether it is, with ``part`` held."""
        down = self.down.copy()
        down[:, part] = is_down
        return self.fails(down)


@drawn("closed form: a closed network of queues (Baskett and others, 1975)")
def repairs_of_one_rate(rng):
    """8 to 12 parts, none alike, some of them of lives that wear or fail
    early, with one to four crews between them that repair each at one rate:
    the long run, what each part matters, and how the system's moves with
    each part's life."""
    count, crews = int(rng.integers(8, 13)), int(rng.integers(1, 5))
    means = 1000 * np.exp(rng.uniform(-1, 1, count))
    repair = 1000 * 10 ** rng.uniform(-4, -2)
    shapes = np.where(rng.random(count) < 0.5, 1, rng.uniform(0.6, 4, count))
    components = {
        i: {
            **a_component(1 / mean, 1 / repair),
            "reliability": surv.Weibull.from_params(
                [mean / math.gamma(1 + 1 / shape), shape]
            ),
        }
        for i, (mean, shape) in enumerate(zip(means, shapes))
    }
    groups, left = [], list(map(int, rng.permutation(count)))
    while left:
        size = int(rng.integers(1, 5))
        parts, left = left[:size], left[size:]
        needed = max(1, len(parts) - int(rng.integers(3)))
        groups.append((needed, parts))
    right = AtOneRate(means, repair, crews, groups)
    chance, failed = right.chance, right.failed
    parts = range(count)
    rbd = in_groups(groups, components, crews)
    down = chance @ failed
    yield Answer(SAID + "mean_unavailability", rbd.mean_unavailability, down)
    fails = sum(
        chance
        @ (~failed & ~right.down[:, i] & right.holding(i, True))
        / means[i]
        for i in parts
    )
    yield Answer(
        SAID + "system_failure_frequency", rbd.system_failure_frequency, fails
    )
    yield Answer(SAID + "mean_down_time", rbd.mean_down_time, down / fails)
    own = chance @ right.down
    yield Answer(
        SAID + "node_availability",
        lambda: each(rbd.node_availability(), parts),
        1 - own,
    )
    # A part held takes no crew: the others share them without it.
    critical = []
    for i in parts:
        others = AtOneRate(
            np.where(np.arange(count) == i, np.inf, means),
            repair,
            crews,
            groups,
        )
        critical.append(
            others.chance
            @ (others.holding(i, True) & ~others.holding(i, False))
        )
    yield Answer(
        SAID + "birnbaum_importance",
        lambda: each(rbd.birnbaum_importance(), parts),
        np.array(critical),
    )
    # A set's chance goes as one over the mean life of each of its parts, and
    # that as the scale of the life.
    both = chance @ (right.down & failed[:, None])
    scales = [c["reliability"].params[0] for c in components.values()]
    yield Answer(
        SAID + "parameter_sensitivity",
        lambda: [
            slopes["reliability.alpha"]
            for i, slopes in rbd.parameter_sensitivity().items()
            if i in parts
        ],
        (both - down * own) / scales,
        size=(both + down * own) / scales,
    )


@drawn("closed form: a closed network of queues (Baskett and others, 1975)")
def pairs_that_share_a_crew_moved(rng):
    """Two parts that wear or fail early, one crew between them that repairs
    each at one rate: how what they cost and their availability move with the
    scale and the shape of each life, and with the rate of both repairs."""
    shapes = np.exp(rng.uniform(math.log(0.6), math.log(5.0), 2))
    scales = 1000 * np.exp(rng.uniform(-1, 1, 2))
    repair = 1000 * 10 ** rng.uniform(-3, -0.5)
    prices, stopped = rng.uniform(1, 10, 2), float(rng.uniform(0, 0.1))
    means = scales * [math.gamma(1 + 1 / shape) for shape in shapes]
    needed = int(rng.integers(1, 3))
    components = {
        i: {
            "reliability": surv.Weibull.from_params([scales[i], shapes[i]]),
            "repairability": surv.Exponential.from_params([1 / repair]),
            "repair_cost": float(prices[i]),
        }
        for i in range(2)
    }
    groups = [(needed, [0, 1])]
    rbd = RepairableRBD(
        [("in", 0), ("in", 1), (0, "vote"), (1, "vote"), ("vote", "out")],
        {**components, "vote": PerfectReliability},
        k={"vote": needed},
        repair_crews=1,
        downtime_cost_rate=stopped,
    )
    right = AtOneRate(means, repair, 1, groups)
    chance, down = right.chance, right.down
    paid = ~down * (prices / means)
    each_costs = paid.sum(axis=1) + stopped * right.failed
    # A set's chance goes as one over the mean life of each part in it, and
    # what a part costs while it works as one over its own.
    turns = chance @ down - down
    by_mean = {
        "availability": -(chance * right.failed) @ turns,
        "cost_rate": (chance * each_costs) @ turns - chance @ paid,
    }
    by_shape = [-digamma(1 + 1 / s) / s**2 for s in shapes]
    asked = functools.cache(
        lambda: rbd.parameter_sensitivity(of=("availability", "cost_rate"))
    )
    for quantity, value in (
        ("availability", chance @ right.failed),
        ("cost_rate", chance @ each_costs),
    ):
        for name, to, size in (
            ("alpha", 1 / scales, scales),
            ("beta", by_shape, shapes),
        ):
            slopes = by_mean[quantity] * to
            yield Answer(
                SAID + f"parameter_sensitivity {quantity}",
                lambda quantity=quantity, name=name: [
                    asked()[quantity][i][f"reliability.{name}"] for i in (0, 1)
                ],
                slopes,
                size=slopes_beside(slopes * size, value) / size,
            )
        # With one of the rates moved it is not the mean lives alone that
        # count; what both move it by is known.
        rates = by_mean[quantity].sum()
        if quantity == "cost_rate":
            rates += value - stopped * (chance @ right.failed)
        yield Answer(
            SAID + f"parameter_sensitivity {quantity}",
            lambda quantity=quantity: sum(
                asked()[quantity][i]["repairability.failure_rate"]
                for i in (0, 1)
            )
            / repair,
            rates,
            size=slopes_beside(rates, value),
        )


class OfKinds:
    """Parts of two kinds: of each so many, how many of them are ``needed``,
    and each one's ``rates`` of failing and of being repaired, by so many
    ``crews``. A state is the kinds of the parts that are down, in the order
    they failed in: the first have the crews."""

    def __init__(self, many, needed, rates, crews):
        self.many, self.needed, self.rates = many, needed, rates
        self.crews = crews

    def failed(self, state) -> bool:
        """Whether the system is down."""
        return any(
            many - state.count(kind) < needed
            for kind, (many, needed) in enumerate(zip(self.many, self.needed))
        )

    def left(self, state):
        """The state after: which of the parts at work is which is no
        matter."""
        return (*sorted(state[: self.crews]), *state[self.crews :])

    def moves(self, state):
        for kind, (fails, mends) in enumerate(self.rates):
            up = self.many[kind] - state.count(kind)
            after = self.left((*state, kind))
            down = self.failed(after) and not self.failed(state)
            yield up * fails, after, {"failures": float(down)}
            at_work = state[: self.crews].count(kind)
            if at_work:
                place = state.index(kind)
                after = self.left(state[:place] + state[place + 1 :])
                yield at_work * mends, after, {}

    def gains(self, state):
        found = {f"down {kind}": float(state.count(kind)) for kind in (0, 1)}
        return {**found, "down": float(self.failed(state))}

    def chain(self) -> Chain:
        return Chain({(): 1.0}, self.moves, self.gains)


@drawn("each order of the kinds of parts that wait, followed as a state")
def parts_of_two_kinds(rng):
    """8 to 12 parts of two kinds, so many of each needed, with one to three
    crews between them, which repair one kind faster than the other: the long
    run, and from new over time."""
    many = int(rng.integers(5, 10)), int(rng.integers(3, 4))
    crews = int(rng.integers(1, 4))
    # (A dozen parts and one crew, where it takes three of them to be down,
    # are refused: too many would have to be followed down at once.)
    spares = rng.integers(min(crews, 2) + 1, size=2)
    needed = tuple(each - int(n) for each, n in zip(many, spares))
    means = 1000 * np.exp(rng.uniform(-1, 1, 2))
    repairs = 1000 * 10 ** rng.uniform(-4, -2, 2)
    rates = tuple(zip(1 / means, 1 / repairs))
    kinds = [range(many[0]), range(many[0], sum(many))]
    of = [kind for kind in (0, 1) for _ in kinds[kind]]
    rbd = in_groups(
        list(zip(needed, kinds)),
        {i: a_component(*rates[kind]) for i, kind in enumerate(of)},
        crews,
    )
    system = OfKinds(many, needed, rates, crews)
    chain, step = system.chain(), 1 / 64
    ever = chain.long_run()
    yield Answer(
        SAID + "mean_unavailability", rbd.mean_unavailability, ever["down"]
    )
    yield Answer(
        SAID + "system_failure_frequency",
        rbd.system_failure_frequency,
        ever["failures"],
    )
    yield Answer(
        SAID + "node_availability",
        lambda: each(rbd.node_availability(), range(len(of))),
        np.array([1 - ever[f"down {kind}"] / many[kind] for kind in of]),
    )
    critical = []
    for kind in (0, 1):
        without = tuple(many[k] - (k == kind) for k in (0, 1))
        up, down = (
            OfKinds(
                without,
                tuple(needed[k] - (up and k == kind) for k in (0, 1)),
                rates,
                crews,
            )
            .chain()
            .long_run()["down"]
            for up in (True, False)
        )
        critical.append(down - up)
    yield Answer(
        SAID + "birnbaum_importance",
        lambda: each(rbd.birnbaum_importance(), range(len(of))),
        np.array([critical[kind] for kind in of]),
    )
    last = 20 * means.max() / step
    steps = np.unique(np.exp(rng.uniform(0, math.log(last), 4)).astype(int))
    at, t = chain.follow(steps, step), steps * step
    yield Answer(
        SAID + "point_unavailability",
        lambda: rbd.point_unavailability(t),
        at.probability(system.failed),
    )
    yield Answer(
        SAID + "mission_unavailability",
        lambda: rbd.mission_unavailability(t),
        at.count("down") / t,
    )
    yield Answer(
        SAID + "expected_failures",
        lambda: rbd.expected_failures(t),
        at.count("failures"),
    )
