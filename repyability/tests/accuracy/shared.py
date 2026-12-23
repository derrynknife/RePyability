"""Repairable diagrams whose units depend on each other, against the chain
of their states: units that share repair crews, that a common cause fails
together, or that stand by for each other in one node; and nodes that move
between states of their own."""

import dataclasses
import functools
import itertools
import math

import numpy as np
import surpyval as surv

from repyability import (
    MGL,
    AlphaFactor,
    BetaFactor,
    CCFGroup,
    NodeState,
    Shocks,
)
from repyability.tests.accuracy import repairable
from repyability.tests.accuracy.parts import (
    Alone,
    Crewed,
    Degrading,
    Diagram,
    Group,
    Markov,
    Struck,
    Timed,
)
from repyability.tests.accuracy.repairable import a_time, drawn_times
from repyability.tests.accuracy.standard import drawn
from repyability.tests.accuracy.systems import Stages, Unit

HOW = repairable.HOW

#: The arrangements a drawn problem takes: those of ``repairable`` and two
#: larger ones.
SHAPES = repairable.SHAPES | {
    "two pairs": (
        ["a", "b", "c", "d"],
        [
            *(("s", i) for i in "ab"),
            *((i, j) for i in "ab" for j in "cd"),
            *((i, "t") for i in "cd"),
        ],
        {},
    ),
    "bridge": (
        ["a", "b", "c", "d", "e"],
        [
            ("s", "a"),
            ("s", "b"),
            ("a", "c"),
            ("b", "c"),
            ("a", "d"),
            ("c", "d"),
            ("b", "e"),
            ("c", "e"),
            ("d", "t"),
            ("e", "t"),
        ],
        {},
    ),
}


def a_shape(rng, least=1, most=5):
    """An arrangement of ``least`` to ``most`` units."""
    fitting = [s for s in SHAPES.values() if least <= len(s[0]) <= most]
    return fitting[rng.integers(len(fitting))]


def a_mean(rng):
    """A mean life, in hours."""
    return 1000 * math.exp(rng.uniform(-1, 1))


def steady(rate) -> Stages:
    """An exponential time."""
    return Stages(((1.0, 1, rate),))


def a_plain_unit(rng, share=(-4, -1)) -> Unit:
    """A unit of a constant rate, repaired at a constant rate."""
    mean = a_mean(rng)
    repair = mean * 10 ** rng.uniform(*share)
    return Unit(steady(1 / mean), steady(1 / repair))


def compared(diagram, times, long_run=True, tells=True):
    """What the diagram says over time and in the long run, beside the
    chain's. ``tells`` is whether the package says it can tell the planned
    part of the downtime apart (it gives None where it cannot)."""
    for answer in repairable.compared(diagram, times, long_run):
        if tells or not answer.result.endswith("planned_downtime"):
            yield answer


@drawn(HOW)
def repair_crews(rng):
    """Two to five units and fewer crews than units: some repairs in no
    time, some first by priority, at times a call-out crew; from new, from
    some units down, or from the long run."""
    names, edges, votes = a_shape(rng, 2)
    rates, repairs = {}, {}
    for name in names:
        mean = a_mean(rng)
        rates[name] = 1 / mean
        repairs[name] = None
        if rng.random() < 0.85:
            repairs[name] = 1 / (mean * 10 ** rng.uniform(-5, 0))
    crews = int(rng.integers(1, len(names)))
    priority, options = {}, {"repair_crews": crews}
    if rng.random() < 0.5:
        priority = {name: int(rng.integers(3)) for name in names}
    call = None
    if rng.random() < 0.3:
        call = int(rng.integers(1, len(names) - crews + 1))
        options["call_out"] = {"when_waiting": call, "fee": 1.0, "rate": 1.0}
    start = rng.choice(["new", "down", "long run"], p=[0.5, 0.3, 0.2])
    down, state = (), None
    if start == "down":
        slow = [name for name in names if repairs[name] is not None]
        down = tuple(slow[: int(rng.integers(1, crews + 1))])
        state = {name: NodeState(alive=False) for name in down} or None
    elif start == "long run":
        state = "stationary"
    units = Crewed(
        tuple(names),
        tuple((rates[name], (name,)) for name in names),
        repairs,
        crews,
        priority,
        call,
        down,
        rates,
    )
    diagram = Diagram(
        [units],
        edges,
        votes,
        1 / 64,
        options,
        state,
        steady=start == "long run",
    )
    yield from compared(diagram, drawn_times(rng, 20_000, diagram.step))


def beside(rng, name, most=3):
    """Where a node goes: the place it takes in an arrangement of up to
    ``most``, and plain units in the others."""
    names, edges, votes = a_shape(rng, 1, most)
    taken = names[rng.integers(len(names))]
    edges = [
        tuple(name if end == taken else end for end in edge) for edge in edges
    ]
    plain = [
        Alone(other, a_plain_unit(rng)) for other in names if other != taken
    ]
    return plain, edges, votes


@drawn(HOW)
def standby_groups(rng):
    """Two to four units of constant rates, some of them spares, cold or
    warm, with a switch that may fail; alone with few crews, or beside
    other units; from new or from the long run."""
    units = int(rng.integers(2, 5))
    crews = None
    if rng.random() < 0.4:
        crews = int(rng.integers(1, units))
    plain, edges, votes = beside(rng, "group", 3 if crews is None else 1)
    mean = a_mean(rng)
    group = Group(
        "group",
        steady(1 / mean),
        steady(1 / (mean * 10 ** rng.uniform(-4, 0))),
        units,
        int(rng.integers(1, units)),
        float(rng.choice([0.0, 1.0, rng.uniform(0, 1)])),
        1.0 if rng.random() < 0.4 else float(rng.uniform(0.5, 1)),
        crews,
    )
    ever = rng.random() < 0.2
    diagram = Diagram(
        [group, *plain],
        edges,
        votes,
        1 / 64,
        {} if crews is None else {"repair_crews": crews},
        "stationary" if ever else None,
        steady=ever,
    )
    yield from compared(diagram, drawn_times(rng, 20_000, diagram.step))


@drawn(HOW)
def standby_pairs(rng):
    """Two units, one needed, of any lives and repairs: a cold or a warm
    spare, a switch that may fail, repaired one at a time or both at
    once."""
    crews = 1 if rng.random() < 0.7 else None
    plain, edges, votes = beside(rng, "pair", 2 if crews is None else 1)
    mean = a_mean(rng)
    warm = rng.random() < 0.4
    sure = rng.random() < 0.5 or (warm and crews is None)
    group = Group(
        "pair",
        a_time(rng, mean, 4),
        a_time(rng, mean * 10 ** rng.uniform(-3, 0), 3),
        2,
        1,
        float(rng.uniform(0.05, 1)) if warm else 0.0,
        1.0 if sure else float(rng.uniform(0.5, 1)),
        crews,
    )
    diagram = Diagram(
        [group, *plain],
        edges,
        votes,
        1 / 64,
        {} if crews is None else {"repair_crews": 1},
    )
    yield from compared(diagram, drawn_times(rng, 20_000, diagram.step))


@functools.cache
def _at_a_load():
    """A fitted life at a load, whose numbers are then set."""
    x = np.array([50.0, 100.0, 150.0, 12.5, 25.0, 37.5])
    load = np.array([[1.0], [1.0], [1.0], [2.0], [2.0], [2.0]])
    return surv.ExponentialAFT.fit(x, Z=load)


@drawn(HOW)
def units_sharing_a_load(rng):
    """Two to five units that share a load, each ageing ``exp(b load /
    s)`` times as fast while ``s`` of them operate, or that are
    independent (a block of identical units)."""
    units = int(rng.integers(2, 6))
    k = int(rng.integers(1, units + 1))
    crews = None
    if rng.random() < 0.4:
        crews = int(rng.integers(1, units))
    plain, edges, votes = beside(rng, "group", 3 if crews is None else 1)
    mean = a_mean(rng)
    if rng.random() < 0.7:
        load, slope = float(rng.uniform(0.5, 4)), float(rng.uniform(0, 1))
        given = {
            "load_sharing": {"units": units, "k": k, "load": load},
            "reliability": _at_a_load().with_params([1 / mean, slope]),
        }
    else:
        load = slope = 0.0
        given = {"identical": {"units": units, "k": k}}
    group = Group(
        "group",
        steady(1 / mean),
        steady(1 / (mean * 10 ** rng.uniform(-4, 0))),
        units,
        k,
        crews=crews,
        pace=lambda s: math.exp(slope * load / s),
        given=given,
    )
    diagram = Diagram(
        [group, *plain],
        edges,
        votes,
        1 / 64,
        {} if crews is None else {"repair_crews": crews},
    )
    yield from compared(diagram, drawn_times(rng, 20_000, diagram.step))


def a_model(rng, members):
    """A model that splits the failure rate of ``members`` alike units, and
    each cause's share of it: ``(share, the members it fails)``."""
    m = len(members)
    kind = rng.choice(["beta", "letters", "alpha"])
    if kind == "beta":
        beta = float(10 ** rng.uniform(-2, -0.3))
        model = BetaFactor(beta)
        each = {1: 1 - beta, m: beta}
    elif kind == "letters":
        letters = [float(rng.uniform(0.01, 0.6)) for _ in range(m - 1)]
        model = MGL(*letters)
        reach = [1.0, *itertools.accumulate(letters, lambda a, b: a * b)]
        each = {
            k: (reach[k - 1] - (reach[k] if k < m else 0.0))
            / math.comb(m - 1, k - 1)
            for k in range(1, m + 1)
        }
    else:
        alphas = rng.dirichlet([10.0, *(1.0 for _ in range(m - 1))])
        testing = str(rng.choice(["staggered", "non-staggered"]))
        model = AlphaFactor([float(a) for a in alphas], testing=testing)
        each = {
            k: alphas[k - 1] / math.comb(m - 1, k - 1) for k in range(1, m + 1)
        }
        if testing == "non-staggered":
            total = sum(k * alphas[k - 1] for k in range(1, m + 1))
            each = {k: k * share / total for k, share in each.items()}
    causes = tuple(
        (float(each[k]), struck)
        for k in each
        for struck in itertools.combinations(members, k)
    )
    return model, causes


def shocks(rng, members, rate):
    """Shocks at about ``rate``, that fail each member by chance and at
    times all, and the causes they are: ``(rate, the members it fails)``."""
    often, p = float(rate * rng.uniform(0.1, 1)), float(rng.uniform(0.1, 0.9))
    lethal = float(rate * rng.uniform(0, 0.2)) if rng.random() < 0.5 else 0.0
    m = len(members)
    causes = tuple(
        (often * p**k * (1 - p) ** (m - k) + (lethal if k == m else 0), struck)
        for k in range(1, m + 1)
        for struck in itertools.combinations(members, k)
    )
    return Shocks(often, p, lethal), causes


@drawn(HOW)
def common_causes(rng):
    """Two to four units that a common cause can fail together, of a rate
    split among the causes (``BetaFactor``, ``MGL``, ``AlphaFactor``) or
    with shocks of their own rate (``Shocks``), among up to five; each
    repaired at once, or by few crews; from new, from some units down, or
    from the long run."""
    names, edges, votes = a_shape(rng, 2)
    members = tuple(names[: int(rng.integers(2, min(4, len(names)) + 1))])
    rates = {name: 1 / a_mean(rng) for name in names}
    repairs = {name: rates[name] / 10 ** rng.uniform(-4, 0) for name in names}
    if rng.random() < 0.7:
        rate = rates[members[0]]
        rates |= dict.fromkeys(members, rate)
        model, shares = a_model(rng, members)
        causes = [(share * rate, struck) for share, struck in shares]
        repairs |= dict.fromkeys(members, repairs[members[0]])
    else:
        model, shared = shocks(rng, members, max(rates.values()))
        causes = [*shared, *((rates[name], (name,)) for name in members)]
    causes += [(rates[n], (n,)) for n in names if n not in members]
    options = {"ccf_groups": [CCFGroup(list(members), model)]}
    crews = None
    if rng.random() < 0.3:
        crews = int(rng.integers(1, len(names)))
        options["repair_crews"] = crews
    start = rng.choice(["new", "down", "long run"], p=[0.5, 0.3, 0.2])
    down, state = (), None
    if start == "down":
        down = tuple(names[: int(rng.integers(1, (crews or 2) + 1))])
        state = {name: NodeState(alive=False) for name in down}
    elif start == "long run":
        state = "stationary"
    units = Crewed(
        tuple(names),
        tuple(causes),
        repairs,
        crews,
        down=down,
        rates=rates,
    )
    diagram = Diagram(
        [units],
        edges,
        votes,
        1 / 64,
        options,
        state,
        steady=start == "long run",
    )
    yield from compared(diagram, drawn_times(rng, 20_000, diagram.step))


@drawn(HOW)
def common_causes_tested(rng):
    """Two or three units whose failures are hidden until a test finds
    them, which a common cause can fail together: tested together or in
    turn, the tests and repairs in no time, of a fixed time or of a
    constant rate; from new, or from what is known of each unit."""
    names, edges, votes = a_shape(rng, 2, 3)
    members = tuple(names[: int(rng.integers(2, len(names) + 1))])
    mean = a_mean(rng)
    every = max(20, int(mean * 10 ** rng.uniform(-1, 0.5)))
    timing = rng.choice(["none", "fixed", "steady"], p=[0.4, 0.3, 0.3])
    length = mend = None
    if timing != "none":
        length = every * 10 ** rng.uniform(-3, -1)
        mend = every * 10 ** rng.uniform(-3, -1)
        if rng.random() < 0.3:
            length = None
    found, full = 1.0, 1
    if rng.random() < 0.3:
        found, full = float(rng.uniform(0.3, 0.99)), int(rng.integers(2, 5))
    staggered = rng.random() < 0.5
    stated = full == 1 and rng.random() < 0.4
    if rng.random() < 0.7:
        model, shares = a_model(rng, members)
        rates = dict.fromkeys(members, 1 / mean)
        causes = [(share / mean, struck) for share, struck in shares]
        own = {name: shares[i][0] / mean for i, name in enumerate(members)}
    else:
        rates = own = {name: 1 / a_mean(rng) for name in members}
        model, shared = shocks(rng, members, 1 / mean)
        causes = [*((0.0, (name,)) for name in members), *shared]
    units, given, state, known = {}, {}, {}, {}
    for i, name in enumerate(members):
        first = every * (i + 1) // len(members) if staggered else every
        since = 0
        if stated:
            since = every - first if staggered else int(rng.integers(every))
            first = every - since
            age = float(since if rng.random() < 0.6 else rng.integers(every))
            state[name] = NodeState(age=age, since_scheduled=float(since))
            known[name] = min(age, float(since))
        if timing == "fixed":
            tested = (every, first, max(1, int(length or 0)), found, full)
            if length is None:
                tested = (every, first, 0, found, full)
            unit = functools.partial(
                Timed, tested=tested, mend=max(1, int(mend))
            )
        else:
            time = steady(1 / length) if length else None
            unit = functools.partial(
                Unit,
                repair=steady(1 / mend) if mend else None,
                tested=(every, first, time, found, full),
            )
        units[name] = unit(steady(own[name]))
        given[name] = unit(steady(rates[name]))
        if stated and first != every:
            # The state places the tests, and not an offset.
            given[name] = dataclasses.replace(
                given[name], tested=(every, every, *given[name].tested[2:])
            )
    group = Struck(units, tuple(causes[len(members) :]), given, known)
    plain = [Alone(n, a_plain_unit(rng)) for n in names if n not in members]
    diagram = Diagram(
        [group, *plain],
        edges,
        votes,
        options={"ccf_groups": [CCFGroup(list(members), model)]},
        state=state or None,
    )
    times = drawn_times(rng, 20 * mean, 1)
    yield from compared(diagram, times, long_run=not stated, tells=not length)


@drawn(HOW)
def nodes_of_states(rng):
    """A node given as two to five states and the rates between them
    (``MarkovComponent``), beside plain units; from the state it starts in
    or from the long run."""
    plain, edges, votes = beside(rng, "node")
    count = int(rng.integers(2, 6))
    states = [f"state {i}" for i in range(count)]
    rates = {}
    for i, before in enumerate(states):
        after = states[(i + 1) % count]
        rates[before, after] = float(10 ** rng.uniform(-3.5, 0))
        for other in states:
            if other not in (before, after) and rng.random() < 0.3:
                rates[before, other] = float(10 ** rng.uniform(-3.5, 0))
    works = frozenset(states[: int(rng.integers(1, count))])
    start = {states[0]: 1.0}
    if rng.random() < 0.4:
        first = float(rng.uniform(0, 1))
        start = {states[0]: first, states[-1]: 1 - first}
    ever = rng.random() < 0.2
    diagram = Diagram(
        [Markov("node", rates, works, start), *plain],
        edges,
        votes,
        1 / 64,
        state="stationary" if ever else None,
        steady=ever,
    )
    yield from compared(diagram, drawn_times(rng, 20_000, diagram.step))


@drawn(HOW)
def units_that_degrade(rng):
    """A unit whose life is two to four stages one after another, each of
    a time of its own (``DegradingNode``), beside plain units."""
    plain, edges, votes = beside(rng, "node")
    count = int(rng.integers(2, 5))
    mean = a_mean(rng)
    parts = rng.dirichlet([1.0] * count)
    stages = tuple(
        (float(100 * (count - j)), a_time(rng, mean * parts[j], 2, one=True))
        for j in range(count)
    )
    repair = a_time(rng, mean * 10 ** rng.uniform(-4, 0), 2)
    diagram = Diagram(
        [Degrading("node", stages, repair), *plain], edges, votes, 1 / 64
    )
    yield from compared(diagram, drawn_times(rng, 20_000, diagram.step))
