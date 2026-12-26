"""Networks of links and nodes that fail, against every state of them."""

import functools
import itertools
import math
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
import surpyval as surv

from repyability import Network
from repyability.tests.accuracy import (
    any_life,
    diagrams,
    repairable,
    systems,
    transform,
)
from repyability.tests.accuracy.diagrams import (
    drawn_shares,
    simulated,
    times_for,
)
from repyability.tests.accuracy.lives import drawn_again
from repyability.tests.accuracy.repairable import a_time
from repyability.tests.accuracy.standard import (
    Answer,
    drawn,
    problem,
    within,
)
from repyability.tests.accuracy.systems import Unit
from repyability.tests.accuracy.unrepaired import (
    Counted,
    Recorded,
    System,
    a_life,
    area,
    drawn_times,
    log_of,
)

HOW = "every state of the links and nodes counted, each a formula"
SAID = "Network."


@dataclass
class Joined:
    """Nodes joined by ``links``, ``{name: (node, node)}``, each both ways
    unless ``directed``. It works while its ``terminals`` can reach each
    other, or the first of them the rest if directed. ``parts`` can fail:
    the links and the nodes named in it."""

    links: Dict[str, Tuple[str, str]]
    terminals: List[str]
    directed: bool = False
    parts: List[str] = field(default_factory=list)
    _known: Dict[frozenset, bool] = field(default_factory=dict, repr=False)

    def works(self, up) -> bool:
        """Whether it works with the ``parts`` that are ``up``."""

        def off(name) -> bool:
            return name in self.parts and name not in up

        start = self.terminals[0]
        if any(map(off, self.terminals)):
            return False
        near: Dict[str, List[str]] = {}
        for name, (a, b) in self.links.items():
            if not off(name) and not off(a) and not off(b):
                near.setdefault(a, []).append(b)
                if not self.directed:
                    near.setdefault(b, []).append(a)
        reached, ahead = {start}, deque([start])
        while ahead:
            for node in near.get(ahead.popleft(), ()):
                if node not in reached:
                    reached.add(node)
                    ahead.append(node)
        return reached.issuperset(self.terminals)

    def carries(self, up, most: Dict[str, float]) -> float:
        """The most that can flow between its two terminals with the
        ``parts`` that are ``up``, each link up to its ``most``: the least
        that a set of links which joins them carries."""
        up = frozenset(up)
        if not self._works(up):
            return 0.0
        limited = [link for link in most if link in up]
        return min(
            (
                math.fsum(most[link] for link in cut)
                for size in range(1, len(limited) + 1)
                for cut in itertools.combinations(limited, size)
                if not self._works(up.difference(cut))
            ),
            default=math.inf,
        )

    def _works(self, up: frozenset) -> bool:
        if up not in self._known:
            self._known[up] = self.works(up)
        return self._known[up]

    def given(self, models, **more) -> Network:
        """RePyability's network, its parts given ``models``."""
        links = {
            name: (*ends, models[name]) for name, ends in self.links.items()
        }
        nodes = {n: model for n, model in models.items() if n not in links}
        first, *others = self.terminals
        if len(others) == 1:
            ends = {"source": first, "target": others[0]}
        else:
            ends = {"terminals": self.terminals}
            every = {node for pair in self.links.values() for node in pair}
            if every == set(self.terminals):
                ends["terminals"] = "all"
            if self.directed:
                ends["source"] = first
        return Network(
            links, nodes=nodes, directed=self.directed, **ends, **more
        )


def a_network(rng, most=8, two=False) -> Joined:
    """A network of up to ``most`` links and nodes that fail: between two
    nodes, several or all of them, one in four of its links one-way."""
    nodes = [f"n{i}" for i in range(int(rng.integers(2, min(6, most + 2))))]
    ends = [(nodes[rng.integers(i)], nodes[i]) for i in range(1, len(nodes))]
    count = int(rng.integers(len(ends), most + 1))
    directed = bool(rng.random() < 0.25)
    while len(ends) < count:
        a, b = rng.choice(nodes, 2, replace=False)
        ends.append((str(a), str(b)))
    links = {f"l{i + 1}": pair for i, pair in enumerate(ends)}
    others = [str(n) for n in rng.permutation(nodes[1:])]
    size = 1 if two or rng.random() < 0.5 else int(rng.integers(len(nodes)))
    failing = [node for node in nodes if rng.random() < 0.2]
    parts = [*links, *failing[: most - len(links)]]
    return Joined(links, [nodes[0], *others[: max(1, size)]], directed, parts)


def a_system(rng, most=8, mean=None):
    """A network drawn with lives for its parts, and RePyability's."""
    joined = a_network(rng, most)
    if mean is None:
        mean = 1000 * 10.0 ** float(rng.choice([0, 0, -4, -6]))
    lives = {
        part: a_life(rng, mean * math.exp(rng.uniform(-1, 1)))
        for part in joined.parts
    }
    system = System(joined, lives)
    return system, joined.given(diagrams.models(system))


@drawn(HOW)
def values(rng):
    """Two, several or all nodes joined, by links and nodes of any lives."""
    system, network = a_system(rng)
    t = drawn_times(rng, system.longest)
    works, fails = system.works(t), system.fails(t)
    yield Answer(SAID + "sf", lambda: network.sf(t), works)
    yield Answer(SAID + "ff", lambda: network.ff(t), fails)
    density = system.density
    yield from diagrams.densities(SAID + "df", network, system, t, density)
    some = (works > 1e-200) & (t > 0)
    if some.any():
        s = t[some]
        yield Answer(
            SAID + "hf",
            lambda: s * network.hf(s),
            s * density(s) / works[some],
        )
        hazard = -log_of(works, fails)[some]
        yield Answer(SAID + "Hf", lambda: network.Hf(s), hazard)


@drawn(HOW)
def paths_and_cuts(rng):
    """The smallest sets of links and nodes that join the terminals, and
    whose failing parts them."""
    system, network = a_system(rng, most=7)
    counted = system.counted
    for kind, sets in ("path", counted.paths), ("cut", counted.cuts):
        listed = getattr(network, f"minimal_{kind}_sets")
        each = getattr(network, f"{kind}_sets")
        yield Answer(
            SAID + f"minimal_{kind}_sets",
            lambda listed=listed, each=each, sets=sets: float(
                sorted(map(sorted, listed())) == sorted(map(sorted, sets))
                and each() == {*sets}
            ),
            1.0,
        )


@drawn(HOW)
def lives(rng):
    """The mean life and the times by which given shares have failed."""
    system, network = a_system(rng)
    yield from diagrams.how_long(SAID, rng, system, network)


def records(rng, parts) -> Dict[str, Recorded]:
    """Lives known by when each of a few units failed."""
    return {
        part: Recorded(
            tuple(np.sort(1000 * rng.weibull(1.5, int(rng.integers(3, 20)))))
        )
        for part in parts
    }


@drawn(HOW)
def lives_off_records(rng):
    """Links and nodes whose lives are read off the ages at which some units
    failed, in steps."""
    joined = a_network(rng, most=6)
    system = System(joined, records(rng, joined.parts))
    network = joined.given(diagrams.models(system))
    t = drawn_times(rng, system.longest, last=3)
    yield Answer(SAID + "sf", lambda: network.sf(t), system.works(t))
    yield from diagrams.how_long(SAID, rng, system, network)


@drawn(HOW)
def importances(rng):
    """Every measure of a link's or a node's importance."""
    system, network = a_system(rng, most=7)
    t, parts = times_for(rng, system), system.parts
    each = [*diagrams.measures(SAID, network, system, t)]
    yield from each
    yield from diagrams.table(SAID, network, system.lives, parts, each, t)
    if len(parts) > 1:
        yield diagrams.pairs(SAID, network, system, t)


@drawn(HOW)
@drawn_again
def causes_of_failure(rng):
    """Which part's failing parts the network, by some times or ever."""
    system, network = a_system(rng, most=4)
    t = times_for(rng, system, 2)
    either = [*diagrams.shares_of_failures(SAID, network, system, t)]
    yield either[rng.integers(2)]


@drawn(HOW)
def numbers_moved(rng):
    """How the reliability moves with each number of each life."""
    system, network = a_system(rng, most=6)
    lives = system.lives
    named = [(part, name) for part in lives for name in lives[part].names]
    t = times_for(rng, system, 4)
    if named:
        yield diagrams.sensitivity(SAID, network, system, named, t)
    yield from diagrams.ranges(SAID, network, system, float(t[-1]))


@drawn("each draw's reliability by itself")
def uncertain_lives(rng):
    """A link whose life may be any of three."""
    system, network = a_system(rng, most=5)
    yield from diagrams.any_of_lives(SAID, network, system, rng)


@drawn(HOW)
def simulations(rng):
    """Lifetimes and states drawn, against their own error."""
    system, network = a_system(rng, most=6)
    size = 4_000
    t = np.array([system.failed_by(s) for s in drawn_shares(rng, system)[1:]])
    fails = system.fails(t)
    error = np.sqrt(fails * (1 - fails) / size)
    lifetimes = functools.cache(lambda: network.random(size, seed=1))
    yield Answer(
        SAID + "random",
        lambda: [np.mean(lifetimes() <= x) for x in t],
        fails,
        standard_error=error,
    )
    yield Answer(
        SAID + "ff",
        lambda: network.ff(t, method="simulate", mc_samples=size, seed=2),
        fails,
        standard_error=error,
    )
    other, other_network = a_system(rng, most=3, mean=system.longest)
    if not system.never and not other.never:
        apart = system.mean - other.mean
        yield Answer(
            SAID + "compare",
            lambda: network.compare(other_network).estimate,
            apart,
            size=system.mean + other.mean,
        )
        yield simulated(
            SAID + "compare",
            lambda: network.compare(
                other_network, size, seed=3, method="simulate"
            ),
            apart,
        )


@dataclass
class Mended(systems.System):
    """A ``joined`` network whose links and nodes are repaired ``units``."""

    joined: Optional[Joined] = None

    def works(self, up) -> bool:
        return self.joined.works(up)

    def network(self) -> Network:
        return self.joined.given(
            {name: unit.spec(self.step) for name, unit in self.units.items()}
        )


def over_time(system: Mended, steps, long_run=True):
    """What a network says of its connection over time and in the long run,
    beside the chain's."""
    network, chain = system.network(), system.chain()
    at = chain.follow(steps, system.step, system.schedule(int(steps.max())))
    t = steps * system.step

    def works(state):
        return system.working(state)

    for name, right in {
        "point_availability": at.probability(works),
        "point_unavailability": at.probability(lambda s: not works(s)),
        "mission_availability": 1 - at.count("downtime") / t,
        "mission_unavailability": at.count("downtime") / t,
        "expected_failures": at.count("failures"),
    }.items():
        when = t
        if name.endswith("_availability"):
            # (One less the other: asked at one time.)
            when, right = (x[len(t) // 2] for x in (t, right))
        ask = functools.partial(getattr(network, name), when)
        yield Answer(SAID + name, ask, right)
    # The rate at which its states lead to a loss of the connection.
    n = len(chain.states)
    losing = np.zeros(n)
    if "failures" in chain.names:
        losing = chain.rates[:n, n + chain.names["failures"]]
    yield Answer(
        SAID + "failure_frequency",
        lambda: t * network.failure_frequency(t),
        t * (at.rows[:, :n] @ losing),
    )
    period = system.period
    ever = chain.long_run(system.step, period, system.schedule(period or 0))
    for name, right in {
        "mean_availability": 1 - ever["downtime"],
        "mean_unavailability": ever["downtime"],
        "system_failure_frequency": ever.get("failures", 0.0),
    }.items():
        yield Answer(SAID + name, getattr(network, name), right)


CHAIN = "every state followed (chain.Chain), its rules from the guide"


def some_times(rng, system) -> np.ndarray:
    """Times, in steps, up to 20,000 hours or, if sooner, 100 tests."""
    tests = [u.tested[0] for u in system.units.values() if u.tested]
    longest = min([20_000, *(100 * every * system.step for every in tests)])
    return repairable.drawn_times(rng, longest, system.step)[1:]


def some_units(rng, joined, shaped) -> Mended:
    """A ``joined`` network's parts as repaired units, all but the first
    ``shaped`` of them with exponential lives and repairs."""
    units = {}
    for i, part in enumerate(joined.parts):
        mean, stages = 1000 * np.exp(rng.uniform(-1, 1)), (
            3 if i < shaped else 1
        )
        repair = a_time(rng, mean * within(rng, REPAIR), min(2, stages))
        units[part] = Unit(a_time(rng, mean, stages), repair)
    return Mended(units, [], step=1 / 16, joined=joined)


@drawn(CHAIN)
def repaired(rng):
    """Links and nodes that are repaired: the first two of lives and repairs
    of any shapes, the others' exponential."""
    system = some_units(rng, a_network(rng, most=5), 2)
    steps = repairable.drawn_times(rng, 20_000, system.step)[1:]
    yield from over_time(system, steps)
    # Played out over its first few lives.
    size, lasting, network = 300, 3_000.0, system.network()
    steps = np.array([int(lasting / system.step)])
    at = system.chain().follow(steps, system.step)
    down, losses = (float(at.count(n)[0]) for n in ("downtime", "failures"))
    # The error of as many losses as they are, and one at the least, each
    # of a length as varied as an exponential one's.
    error = math.sqrt(2 * max(losses * size, 1)) * down / losses / size
    played = functools.cache(
        lambda: network.availability(lasting, mc_samples=size, seed=1)
    )
    yield Answer(
        SAID + "availability",
        lambda: played().sample_mean_availability,
        1 - down / lasting,
        standard_error=lambda _: max(
            np.std(played().uptimes) / math.sqrt(size), error
        )
        / lasting,
    )


REPAIR = "mean repair or task, as a share of the mean life"
INTERVAL = "planned interval, in mean lives"


def of_any_lives(said, rng, joined, names):
    """The ``names`` as repaired units of any lives, some dead on arrival,
    never failing or with an offset, and any repairs or none that takes
    time: how likely the network or tree of them, ``joined``, is to be down
    at some times, and how often it fails then."""
    specs, units = {}, {}
    for name in names:
        mean = 1000 * math.exp(rng.uniform(-1, 1))
        repair, mend = any_life.a_repair(rng, mean * within(rng, REPAIR))
        model, life = any_life.a_life(rng, mean, at_once=mend is not None)
        specs[name] = {"reliability": model, "repairability": repair}
        units[name] = transform.Repaired(life, mend)
    t = np.sort(1000 * 10 ** rng.uniform(-3, 0.7, 4))
    counted = Counted(names, joined.works)

    def values(other):
        found = {name: unit.values(t, other) for name, unit in units.items()}
        q = {n: each[0] * bool(units[n].repair) for n, each in found.items()}
        p = {n: 1 - q[n] for n in names}
        waits = counted.birnbaum(p, q)
        often = sum(waits[n] * found[n][1] for n in names)
        return np.array([counted.chances(p, q)[1], t * often])

    right = transform.agreed(values(False), values(True), rtol=1e-4)
    keep = np.isfinite(right).all(0)  # those it can say
    if not keep.any():
        return
    t, right, asked = t[keep], right[:, keep], joined.given(specs)
    yield Answer(
        said + "point_unavailability",
        lambda: asked.point_unavailability(t),
        right[0],
    )
    yield Answer(
        said + "failure_frequency",
        lambda: t * asked.failure_frequency(t),
        right[1],
    )


@drawn(any_life.HOW + ", and every state of the links and nodes counted")
def repaired_of_any_lives(rng):
    """Links and nodes that are repaired, of lives and repairs of any
    shapes: at some times, from new."""
    joined = a_network(rng, most=int(rng.integers(2, 5)))
    yield from of_any_lives(SAID, rng, joined, joined.parts)


@drawn(CHAIN)
def first_loss(rng):
    """When the connection is first lost, its parts repaired until then."""
    system = some_units(rng, a_network(rng, most=4), 1)
    steps = repairable.drawn_times(rng, 5_000, system.step)[1:]
    network, once = system.network(), system.chain(stop=True)
    yield Answer(
        SAID + "first_failure_sf",
        lambda: network.first_failure_sf(steps * system.step),
        once.follow(steps, system.step).probability(system.working),
    )
    yield Answer(
        SAID + "mean_time_to_first_failure",
        network.mean_time_to_first_failure,
        diagrams.ended(once, system.working),
    )


@drawn(CHAIN)
def tested(rng):
    """Links and nodes whose failures only a test finds, at dates of their
    own, and are then repaired."""
    joined, units = a_network(rng, most=4), {}
    every = max(1, round(1000 * within(rng, INTERVAL)))
    for i, part in enumerate(joined.parts):
        mean, stages = 1000 * np.exp(rng.uniform(-1, 1)), 1 if i else 3
        units[part] = Unit(
            a_time(rng, mean, stages, one=True),
            a_time(rng, every * 10 ** rng.uniform(-4, -1), 1),
            tested=(every, int(rng.integers(1, every + 1)), None, 1.0, 1),
        )
    system = Mended(units, [], joined=joined)
    yield from over_time(system, some_times(rng, system))


@drawn(CHAIN)
def repaired_numbers_moved(rng):
    """How far the connection moves with each number of each part: of its
    life and its repair, and of the tests that find its hidden failures."""
    system = some_units(rng, a_network(rng, most=4), 1)
    if rng.random() < 0.4:
        yield from repairable.moved(system, None, system.network())
        return
    if rng.random() < 0.5:
        # All but one are tested, on a finer clock for how often they are.
        every, units = int(rng.integers(100, 3000)) * 10_000, {}
        for name, unit in system.units.items():
            first = int(every * rng.uniform(0.1, 0.9))
            plan = every, first, None, float(rng.uniform(0.5, 1)), 3
            units[name] = replace(unit, tested=plan if units else None)
        system = replace(system, units=units, step=1e-4)
    times = repairable.drawn_times(rng, 20_000, system.step)[1:]
    plans = [u.tested[:2] for u in system.units.values() if u.tested]
    few = repairable.clear_of(times, plans)
    yield from repairable.moved(system, few, system.network())


@drawn(CHAIN)
def uncertain_repaired(rng):
    """A repaired link whose life may be any of three, beside links and
    nodes of any lives, some dead on arrival and some that never fail."""
    joined = a_network(rng, most=4)
    units = {}
    for i, part in enumerate(joined.parts):
        mean = 1000 * math.exp(rng.uniform(-1, 1))
        units[part] = Unit(
            repairable.a_life(rng, mean, 1 if i else 3),
            a_time(rng, mean * within(rng, REPAIR), 1),
        )
    part, unit = joined.parts[0], units[joined.parts[0]]
    lives = [
        repairable.a_life(rng, unit.life.mean * 4.0**i, 3) for i in range(3)
    ]
    system = Mended(units, [], step=1 / 16, joined=joined)
    steps = repairable.drawn_times(rng, 20_000, system.step)[1:]
    t = steps * system.step
    right: Dict[str, List[np.ndarray]] = {
        name: [] for name in ("point", "mission", "mean")
    }
    for life in [unit.life, *lives]:
        one = replace(system, units={**units, part: replace(unit, life=life)})
        chain = one.chain()
        at, ever = chain.follow(steps, one.step), chain.long_run(one.step)
        right["point"].append(at.probability(one.working))
        right["mission"].append(1 - at.count("downtime") / t)
        right["mean"].append(np.array([1 - ever["downtime"]]))
    network = system.network()
    for name, (nominal, *each) in right.items():
        ask = functools.partial(
            getattr(network, f"{name}_availability_uncertainty"),
            *([] if name == "mean" else [t]),
            {part: {"reliability": [life.model() for life in lives]}},
            n_draws=20,
            seed=0,
        )
        ask = functools.cache(ask)

        def nearest(ask=ask, each=np.array(each)):
            """The draw nearest to what each of the lives gives."""
            samples = ask().samples.reshape(20, -1)
            apart = np.abs(samples[:, None] - each).max(axis=2)
            return samples[apart.argmin(axis=0)]

        said = f"{SAID}{name}_availability_uncertainty"
        yield Answer(said + " nominal", lambda ask=ask: ask().nominal, nominal)
        yield Answer(said + " samples", nearest, np.array(each))


def some_capacities(rng, joined) -> Dict[str, float]:
    """What each link carries at most, all but one now and then."""
    most = {link: 10.0 * int(rng.integers(1, 6)) for link in joined.links}
    if rng.random() < 0.3 and len(most) > 1:
        del most[str(rng.choice([*most]))]
    if joined.carries(joined.parts, most) == math.inf:
        return {link: 10.0 for link in joined.links}
    return most


def flows(said, ask, chances, demand):
    """What a ``CapacityDistribution`` says, from the chance of each
    amount."""
    found = functools.cache(ask)

    def each():
        """The chance of each level: one that it leaves out has none."""
        given = dict(zip(found().levels, found().probabilities))
        none = np.zeros_like(found().probabilities[0])
        return [given.get(level, none) for level in chances]

    yield Answer(said + " probabilities", each, [*chances.values()])
    yield Answer(
        said + " meets",
        lambda: found().meets(demand),
        sum(c for level, c in chances.items() if level >= demand),
    )
    yield Answer(
        said + " mean",
        lambda: found().mean,
        sum(level * c for level, c in chances.items()),
    )
    yield Answer(
        said + " delivered_fraction",
        lambda: found().delivered_fraction(demand),
        sum(min(1, level / demand) * c for level, c in chances.items()),
    )


def by_amount(counted, amounts, p, q) -> dict:
    """The chance of each of the ``amounts`` that the states ``counted``
    carry."""
    found: dict = {}
    for amount, chance in zip(amounts, counted.weights(p, q)):
        found[amount] = found.get(amount, 0.0) + chance
    return found


def mended_flows(rng, network, parts, mean, chances, demand, t, hold=()):
    """What the ``network`` of given models carries with its ``parts``
    each failing at a rate, about one over the ``mean``, and repaired at
    another; those of ``hold`` held up (True) or down."""
    # Each failing at a rate and repaired at another: as often down as up
    # and down in turn leaves it, from new.
    fails = {part: math.exp(rng.uniform(-1, 1)) / mean for part in parts}
    mends = {
        part: fail * 10 ** rng.uniform(0.3, 5) for part, fail in fails.items()
    }
    exponential = surv.Exponential.from_params
    mended = network(
        {
            part: {
                "reliability": exponential([fails[part]]),
                "repairability": exponential([mends[part]]),
            }
            for part in parts
        }
    )
    hold = dict(hold)
    held = {
        "working_nodes": [part for part, up in hold.items() if up],
        "broken_nodes": [part for part, up in hold.items() if not up],
    }

    def at(t):
        q = {
            part: fails[part]
            / (fails[part] + mends[part])
            * -np.expm1(-(fails[part] + mends[part]) * np.asarray(t, float))
            for part in parts
        }
        q |= {
            part: np.full(np.shape(t), 1.0 - up) for part, up in hold.items()
        }
        return chances({part: 1 - q[part] for part in q}, q)

    yield from flows(
        SAID + "point_capacity",
        lambda: mended.point_capacity(t, **held),
        at(t),
        demand,
    )
    yield from flows(
        SAID + "capacity_distribution",
        lambda: mended.capacity_distribution(**held),
        at(math.inf),
        demand,
    )
    window = float(t[-1])
    amount = list(at(0.0))
    spent = area(
        lambda x: np.array([*at(x).values()]).T, [0, window], tolerance=1e-8
    )
    yield from flows(
        SAID + "mission_capacity",
        lambda: mended.mission_capacity(window, **held),
        dict(zip(amount, spent / window)),
        demand,
    )
    if hold:
        return
    # Played out: the share of the demand met, no more spread between the
    # plays than all or nothing is.
    short, size = min(window, 3 * mean), 300
    spent = area(
        lambda x: np.array([*at(x).values()]).T, [0, short], tolerance=1e-8
    )
    met = min(
        1.0,
        sum(min(1, a / demand) * s for a, s in zip(amount, spent)) / short,
    )
    yield Answer(
        SAID + "availability delivered",
        lambda: mended.availability(
            short, mc_samples=size, seed=1, demand=demand
        ).sample_delivered_fraction,
        met,
        standard_error=math.sqrt(max(met * (1 - met), 1e-12) / size),
    )


@drawn("every state of the links and nodes counted, and its least cut")
def capacities(rng):
    """What a network can carry between two nodes: of lives, or of links
    and nodes that are repaired."""
    joined = a_network(rng, most=7, two=True)
    most = some_capacities(rng, joined)
    mean = 1000 * math.exp(rng.uniform(-1, 1))
    lives = {
        part: a_life(rng, mean * math.exp(rng.uniform(-1, 1)))
        for part in joined.parts
    }
    system = System(joined, lives)
    counted = system.counted
    amounts = [
        joined.carries(itertools.compress(joined.parts, row), most)
        for row in counted.up
    ]
    chances = functools.partial(by_amount, counted, amounts)

    demand = float(rng.uniform(5, max(amounts) + 5))
    t = times_for(rng, system, 3)
    network = joined.given(diagrams.models(system), capacity=most)
    yield from flows(
        SAID + "capacity_distribution",
        lambda: network.capacity_distribution(t),
        chances(*system.at(t)),
        demand,
    )
    yield from mended_flows(
        rng,
        lambda models: joined.given(models, capacity=most),
        joined.parts,
        mean,
        chances,
        demand,
        t,
    )


@drawn("every state counted, and the least links and nodes to lose")
def capacities_of_nodes(rng):
    """What a network can carry whose nodes too pass so much at most, and
    some of whose links and nodes are held up or down."""
    joined = a_network(rng, most=6, two=True)
    most = some_capacities(rng, joined)
    for node in sorted({n for pair in joined.links.values() for n in pair}):
        if rng.random() < 0.5:
            most[node] = 10.0 * int(rng.integers(1, 9))
    # A node that never fails can be lost all the same, to find the least.
    whole = replace(
        joined, parts=list(dict.fromkeys([*joined.parts, *most])), _known={}
    )
    always = set(whole.parts) - set(joined.parts)
    mean = 1000 * math.exp(rng.uniform(-1, 1))
    lives = {
        part: a_life(rng, mean * math.exp(rng.uniform(-1, 1)))
        for part in joined.parts
    }
    system = System(joined, lives)
    counted = system.counted
    amounts = [
        whole.carries(
            always | set(itertools.compress(joined.parts, row)), most
        )
        for row in counted.up
    ]
    chances = functools.partial(by_amount, counted, amounts)

    hold = {
        part: bool(rng.random() < 0.5)
        for part in joined.parts
        if rng.random() < 0.3
    }
    t = times_for(rng, system, 3)
    demand = float(rng.uniform(5, max(amounts) + 5))
    network = joined.given(diagrams.models(system), capacity=most)
    p, q = system.at(t)
    for part, up in hold.items():
        p[part], q[part] = np.full(t.shape, up), np.full(t.shape, not up)
    yield from flows(
        SAID + "capacity_distribution",
        lambda: network.capacity_distribution(
            t,
            working_nodes=[part for part, up in hold.items() if up],
            broken_nodes=[part for part, up in hold.items() if not up],
        ),
        chances(p, q),
        demand,
    )
    yield from mended_flows(
        rng,
        lambda models: joined.given(models, capacity=most),
        joined.parts,
        mean,
        chances,
        demand,
        t,
        hold,
    )


@problem(
    "published: C. Tanguy (2007), 'Exact solutions for the two- and "
    "all-terminal reliabilities of the Brecht-Colbourn ladder and the "
    "generalized fan', arXiv:cs/0701005, Table 2 and equations 44 and 81"
)
def ladder():
    """25 nodes, each joined to the two before it by links that work with
    chance ``p``: the first joined to the last, and all of them joined."""
    steps, exact = 24, {
        0.8: 0.773696,
        0.9: 0.958806,
        0.95: 0.992275,
        0.99: 0.999778,
    }
    links = {("b", n): (n - 1, n) for n in range(1, steps + 1)} | {
        ("a", n): (n - 2, n) for n in range(2, steps + 1)
    }
    for p, printed in exact.items():
        given = {name: (*ends, 1 - p) for name, ends in links.items()}
        found = Network(given, 0, steps).sf()
        yield Answer(SAID + "sf", found, printed)
        q = 1 - p
        above = [1, -p * q, p**3 * q]
        below = [p * (2 - p), p * q**2 * (1 + p), -(p**2) * q**2]
        terms: List[float] = []
        for n in range(steps + 1):
            terms.append(
                (above[n] if n < 3 else 0)
                + sum(
                    b * terms[n - k] for k, b in enumerate(below, 1) if k <= n
                )
            )
        yield Answer(SAID + "sf", found, terms[-1])
        root = math.sqrt(5 - 8 * p + 4 * p**2)
        ends = [p / 2 * (3 - 2 * p + sign * root) for sign in (1, -1)]
        yield Answer(
            SAID + "sf",
            Network(given, terminals="all").sf(),
            (ends[0] ** steps - ends[1] ** steps) / root,
        )


@problem("closed form")
def one_way_and_wide():
    """Many nodes to reach from one source by links that work one way: each
    fed from it and by the node before it round a ring, or on a branch of
    its own that ends at one node; the links working or repaired."""
    n, a, b = 150, 0.02, 0.3
    ring = {("fed", i): ("s", i, a) for i in range(n)} | {
        ("on", i): (i, (i + 1) % n, b) for i in range(n)
    }
    branches = {("out", i): ("s", i, a) for i in range(n)} | {
        ("in", i): (i, "t", b) for i in range(n)
    }
    # All of the ring are reached where each has a link in that works, but
    # for the ring's own links alone.
    round_it = (1 - a * b) ** n - (a * (1 - b)) ** n
    each = (1 - a) ** n * (1 - b**n)
    for links, works in (ring, round_it), (branches, each):
        network = Network(links, source="s", terminals="all", directed=True)
        yield Answer(SAID + "sf", network.sf, works)
    ends = Network(branches, "s", "t", directed=True)
    yield Answer(SAID + "ff", ends.ff, (1 - (1 - a) * (1 - b)) ** n)
    exponential = surv.Exponential.from_params
    fails, mends = 0.001, 0.05
    link = {
        "reliability": exponential([fails]),
        "repairability": exponential([mends]),
    }
    network = Network(
        {name: (u, v, link) for name, (u, v, _) in ring.items()},
        source="s",
        terminals="all",
        directed=True,
    )
    for t in 1.0, 1000.0:
        q = fails / (fails + mends) * -math.expm1(-(fails + mends) * t)
        yield Answer(
            SAID + "point_availability",
            lambda t=t: network.point_availability(t),
            (1 - q**2) ** n - (q * (1 - q)) ** n,
        )
