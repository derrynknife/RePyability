"""Repairable diagrams whose units depend on each other, against the chain
of their states: units that share repair crews, that a common cause fails
together, or that stand by for each other in one node; and nodes that move
between states of their own."""

import dataclasses
import functools
import itertools
import math
import warnings

import numpy as np
import surpyval as surv

from repyability import (
    MGL,
    AlphaFactor,
    BetaFactor,
    CCFGroup,
    DegradingNode,
    NodeState,
    RepairableRBD,
    Shocks,
)
from repyability.tests.accuracy import repairable
from repyability.tests.accuracy.parts import (
    Alone,
    Crewed,
    Degrading,
    Diagram,
    Group,
    Inside,
    Judged,
    Markov,
    Struck,
    Timed,
    Together,
    lasts,
)
from repyability.tests.accuracy.repairable import (
    FAR,
    a_life,
    a_time,
    drawn_times,
    on_dates,
)
from repyability.tests.accuracy.standard import Answer, drawn, often, problem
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


def of_other_lives(rng, least=1, most=3, stages=3) -> Diagram:
    """A diagram of independent units, each of a life and a repair of a
    shape of its own, some dead on arrival or never to fail."""
    names, edges, votes = a_shape(rng, least, most)
    parts = []
    for name in names:
        mean = a_mean(rng)
        repair = mean * 10 ** rng.uniform(-3, -0.3)
        unit = Unit(a_life(rng, mean, stages), a_time(rng, repair, 2))
        parts.append(Alone(name, unit))
    return Diagram(parts, edges, votes, 1 / 64)


def on_order_of(ask):
    """A stock that ``ask`` gives, asked once and asked for what is on order.
    That is worked out for any part, so a warning that the fill rate from it
    is an approximation is no excuse for it, and is not passed on."""

    @functools.cache
    def asked():
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "The stock of .* approximation")
            return ask()

    return asked


class Asked:
    """What ``ask`` gives when it is asked once, for several answers: its
    refusal, or its value and the warnings that came with it, which ``of``
    says again to the check of each."""

    def __init__(self, ask):
        self.value, self.refusal = None, None
        with warnings.catch_warnings(record=True) as self.warned:
            warnings.simplefilter("always")
            try:
                self.value = ask()
            except NotImplementedError as refusal:
                self.refusal = refusal

    def of(self, part):
        """A function that gives a ``part`` of the value."""

        def said():
            if self.refusal is not None:
                raise self.refusal
            for each in self.warned:
                warnings.warn_explicit(
                    each.message, each.category, each.filename, each.lineno
                )
            return part(self.value)

        return said

    def estimated(self, result, interval, right, size=None) -> Answer:
        """``estimated``, of the ``interval`` that a function finds in the
        value."""
        if self.refusal is not None:
            return Answer(result, self.of(interval), right, size)
        answer = estimated(result, interval(self.value), right, size)
        return dataclasses.replace(
            answer, given=self.of(lambda value: answer.given)
        )


def compared(diagram, times, long_run=True, tells=True):
    """What the diagram says over time and in the long run, beside the
    chain's. ``tells`` is whether the package says it can tell the planned
    part of the downtime apart (it gives None where it cannot)."""
    for answer in repairable.compared(diagram, times, long_run):
        if tells or not answer.result.endswith("planned_downtime"):
            yield answer


def estimated(result, interval, right, size=None) -> Answer:
    """A simulation's estimate, held to its own standard error; or, where
    a value worked out takes its place (one with no error but its
    rounding), to the standard for one."""
    estimate, error = interval.estimate, interval.standard_error
    if interval.method == "exact" or error < 1e-12 * abs(estimate):
        error = None
    return Answer(result, estimate, right, size, error)


def a_component(fails, mended, **more) -> dict:
    """A component of constant rates, as RePyability is given it."""
    return {
        "reliability": surv.Exponential.from_params([fails]),
        "repairability": surv.Exponential.from_params([mended]),
        **more,
    }


@problem(
    "published: MIL-HDBK-338B, Electronic Reliability Design Handbook, US "
    "Department of Defense, 1 October 1998, section 10.7.1.1, equation "
    "(10.90), pages 10-87 and 10-88"
)
def one_repairman():
    """Four alike units in series and one repairman, who repairs 38.9 times
    as fast as a unit fails: up for 0.90 of the time, in the handbook's
    example."""
    n, ratio, rate = 4, 38.9, 1 / 1000
    names = [f"unit {i}" for i in range(n)]
    rbd = RepairableRBD(
        list(itertools.pairwise(["s", *names, "t"])),
        {name: a_component(rate, ratio * rate) for name in names},
        repair_crews=1,
    )
    terms = [ratio**i / math.factorial(i) for i in range(n + 1)]
    up = terms[n] / math.fsum(terms)
    down = math.fsum(terms[:n]) / math.fsum(terms)
    yield Answer("RepairableRBD.mean_availability", rbd.mean_availability, up)
    yield Answer(
        "RepairableRBD.mean_unavailability", rbd.mean_unavailability, down
    )
    yield Answer(
        "RepairableRBD.system_failure_frequency",
        rbd.system_failure_frequency,
        up * n * rate,
    )


def crewed(rng, most=5) -> Diagram:
    """Two to five units and fewer crews than units: some repairs in no
    time, some first by priority, at times a call-out crew; from new, from
    some units down, or from the long run."""
    names, edges, votes = a_shape(rng, 2, most)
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
    ever = start == "long run"
    return Diagram([units], edges, votes, 1 / 64, options, state, ever)


@drawn(HOW)
def repair_crews(rng):
    """Units that share fewer repair crews than there are of them."""
    diagram = crewed(rng)
    yield from compared(diagram, drawn_times(rng, FAR, diagram.step))
    chain, together = diagram.chain(), {}
    for state, share in chain.long_run(diagram.step).items():
        if state in chain.index:
            up = diagram.up(state)
            together[up] = together.get(up, 0.0) + share

    def said():
        found = diagram.rbd().crew_states()
        shares = dict.fromkeys(together, 0.0)
        for k, share in enumerate(found.probabilities):
            up = (n for n in diagram.units if found.node_availability[n][k])
            shares[frozenset(up)] += share
        return np.array(list(shares.values()))

    yield Answer(
        "RepairableRBD.crew_states", said, np.array(list(together.values()))
    )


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


@problem("closed form: the balance of the pair's three states, by hand")
def a_warm_spare():
    """A unit, a spare that ages at 0.3 of its rate, and one crew."""
    fails, mended, share = 1 / 500, 1 / 20, 0.3
    either = fails * (1 + share)
    standby = {"units": 2, "k": 1, "dormancy_factor": share}
    rbd = RepairableRBD(
        [("s", "pair"), ("pair", "t")],
        {"pair": a_component(fails, mended, standby=standby)},
        repair_crews=1,
    )
    whole = mended**2 + either * (mended + fails)
    yield Answer(
        "RepairableRBD.mean_unavailability",
        rbd.mean_unavailability,
        either * fails / whole,
    )
    yield Answer(
        "RepairableRBD.system_failure_frequency",
        rbd.system_failure_frequency,
        either * fails * mended / whole,
    )


def with_spares(rng) -> Diagram:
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
    return Diagram(
        [group, *plain],
        edges,
        votes,
        1 / 64,
        {} if crews is None else {"repair_crews": crews},
        "stationary" if ever else None,
        ever,
    )


@drawn(HOW)
def standby_groups(rng):
    """A node of units that stand by for each other."""
    diagram = with_spares(rng)
    yield from compared(diagram, drawn_times(rng, FAR, diagram.step))


def with_a_pair(rng) -> Diagram:
    """Two units, one needed, of any lives and repairs, some of them dead
    on arrival or never to fail: a cold or a warm spare, a switch that may
    fail, repaired one at a time or both at once, then beside another unit
    at times."""
    crews = 1 if rng.random() < 0.7 else None
    plain, edges, votes = beside(rng, "pair", 2 if crews is None else 1)
    mean = a_mean(rng)
    warm = rng.random() < 0.4
    sure = rng.random() < 0.5 or (warm and crews is None)
    group = Group(
        "pair",
        a_life(rng, mean, 4),
        a_time(rng, mean * 10 ** rng.uniform(-3, 0), 3),
        2,
        1,
        float(rng.uniform(0.05, 1)) if warm else 0.0,
        1.0 if sure else float(rng.uniform(0.5, 1)),
        crews,
    )
    return Diagram(
        [group, *plain],
        edges,
        votes,
        1 / 64,
        {} if crews is None else {"repair_crews": 1},
    )


@drawn(HOW)
def standby_pairs(rng):
    """A unit and its spare, of any lives and repairs."""
    diagram = with_a_pair(rng)
    yield from compared(diagram, drawn_times(rng, FAR, diagram.step))


@problem(HOW)
def a_cold_spare_at_first():
    """A unit, a cold spare and one crew, whose repairs take three stages:
    from the first quarter of an hour on."""
    group = Group("pair", steady(1 / 2000), Stages(((1.0, 3, 1 / 300),)), 2)
    diagram = Diagram(
        [dataclasses.replace(group, crews=1)],
        [("s", "pair"), ("pair", "t")],
        step=1 / 64,
        options={"repair_crews": 1},
    )
    times = [16, 64, 640, 6400, 64_000]
    yield from compared(diagram, times, long_run=False)


@functools.cache
def _at_a_load():
    """A fitted life at a load, whose numbers are then set."""
    x = np.array([50.0, 100.0, 150.0, 12.5, 25.0, 37.5])
    load = np.array([[1.0], [1.0], [1.0], [2.0], [2.0], [2.0]])
    return surv.ExponentialAFT.fit(x, Z=load)


def with_a_shared_load(rng) -> Diagram:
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
    return Diagram(
        [group, *plain],
        edges,
        votes,
        1 / 64,
        {} if crews is None else {"repair_crews": crews},
    )


@drawn(HOW)
def units_sharing_a_load(rng):
    """A node of units that all operate, and may share a load."""
    diagram = with_a_shared_load(rng)
    yield from compared(diagram, drawn_times(rng, FAR, diagram.step))


def failures_by(t, fails, mended, down=False) -> float:
    """How often a unit of constant rates is expected to fail by ``t``,
    up at 0 or in a repair."""
    both = fails + mended
    settling = -math.expm1(-both * t) / both
    share = -mended if down else fails
    return fails * (mended * t + share * settling) / both


@problem("closed form: each unit alone, failing at its own rate and shocks'")
def units_that_shocks_fail():
    """A pair that shocks fail together, as often as each fails of itself,
    over 1,000 hours: how often each fails, at a cost of 1 each time."""
    unit = a_component(1 / 500, 1 / 20, repair_cost=1.0)
    rbd = RepairableRBD(
        SHAPES["parallel"][1],
        dict.fromkeys("ab", unit),
        ccf_groups=[CCFGroup(["a", "b"], Shocks(1 / 500, 1.0))],
    )
    right = failures_by(1000, 2 / 500, 1 / 20)
    for name in "ab":
        yield Answer(
            "RepairableRBD.expected_events node_failures",
            lambda name=name: rbd.expected_events(1000).node_failures[name],
            right,
        )
    yield Answer(
        "RepairableRBD.expected_cost mean",
        lambda: rbd.expected_cost(1000).mean,
        2 * right,
    )


@problem("closed form: each unit alone, up or in a repair at 0")
def a_member_in_repair_at_first():
    """A pair with a common cause, one of them in a repair at 0, over 100
    hours: how often each fails."""
    rbd = RepairableRBD(
        SHAPES["parallel"][1],
        dict.fromkeys("ab", a_component(1 / 500, 1 / 20)),
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1))],
    )
    state = {"a": NodeState(alive=False)}
    for name, down in (("a", True), ("b", False)):
        yield Answer(
            "RepairableRBD.expected_events node_failures",
            lambda name=name: rbd.expected_events(
                100, state=state
            ).node_failures[name],
            failures_by(100, 1 / 500, 1 / 20, down),
        )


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


def with_common_causes(rng, most=5) -> Diagram:
    """Two to four units that a common cause can fail together, of a rate
    split among the causes (``BetaFactor``, ``MGL``, ``AlphaFactor``) or
    with shocks of their own rate (``Shocks``), among up to five; each
    repaired at once, or by few crews; from new, from some units down, or
    from the long run."""
    names, edges, votes = a_shape(rng, 2, most)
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
    ever = start == "long run"
    return Diagram([units], edges, votes, 1 / 64, options, state, ever)


def with_other_lives(rng) -> Diagram:
    """Two or three units of any lives, some of them dead on arrival or
    never to fail, that share fewer repair crews than there are of them, or
    that shocks fail together, or both; or that shocks fail and tests find.
    Those that tests find, or dead on arrival, RePyability simulates
    alone."""
    names, edges, votes = a_shape(rng, 2, 3)
    means = {name: a_mean(rng) for name in names}
    lives = {name: a_life(rng, mean, 3) for name, mean in means.items()}
    repairs = {
        name: a_time(rng, mean * 10 ** rng.uniform(-2, 0), 2)
        for name, mean in means.items()
    }
    kind = rng.choice(["crews", "shocks", "both", "tests"])
    causes, crews, options = (), None, {}
    if kind != "crews":
        members = names[: int(rng.integers(2, len(names) + 1))]
        model, causes = shocks(rng, members, 1 / means[members[0]])
        options["ccf_groups"] = [CCFGroup(list(members), model)]
    if kind in ("crews", "both"):
        crews = options["repair_crews"] = int(rng.integers(1, len(names)))
    units = Crewed(tuple(names), causes, repairs, crews, lives=lives)
    if kind == "tests":
        every = int(64 * means[names[0]] * 10 ** rng.uniform(-1, 0))
        tested = {
            name: Unit(
                lives[name], repairs[name], tested=(every, every, None, 1.0, 1)
            )
            for name in names
        }
        units = Struck(tested, causes, tested)
    return Diagram([units], edges, votes, 1 / 64, options)


@drawn(HOW)
def common_causes(rng):
    """Units that a common cause can fail together."""
    diagram = with_common_causes(rng)
    yield from compared(diagram, drawn_times(rng, FAR, diagram.step))


@drawn(HOW)
def crews_and_shocks_of_any_lives(rng):
    """Units of any lives and repairs that share their crews, or that shocks
    fail together, or both, in the long run and over time."""
    diagram = with_other_lives(rng)
    yield from compared(diagram, drawn_times(rng, FAR, diagram.step))


@drawn(HOW)
def common_causes_and_repairs_of_any_length(rng):
    """Two or three units of constant failure rates, some or all of which a
    common cause can fail together, their repairs of any length, each
    repaired at once or by few crews; in the long run and over time."""
    names, edges, votes = a_shape(rng, 2, 3)
    members = tuple(names[: int(rng.integers(2, len(names) + 1))])
    rates = {name: 1 / a_mean(rng) for name in names}
    rates |= dict.fromkeys(members, rates[members[0]])
    model, shares = a_model(rng, members)
    causes = [(share * rates[members[0]], struck) for share, struck in shares]
    causes += [(rates[n], (n,)) for n in names if n not in members]
    repairs = {
        name: a_time(rng, 10 ** rng.uniform(-2, 0) / rates[name], 3)
        for name in names
    }
    repairs |= dict.fromkeys(members, repairs[members[0]])
    options = {"ccf_groups": [CCFGroup(list(members), model)]}
    crews = None
    if rng.random() < 0.3:
        crews = options["repair_crews"] = int(rng.integers(1, len(names)))
    units = Crewed(tuple(names), tuple(causes), repairs, crews, rates=rates)
    diagram = Diagram([units], edges, votes, 1 / 64, options)
    yield from compared(diagram, drawn_times(rng, FAR, diagram.step))


@problem(HOW)
def repairs_past_the_next_test():
    """A pair with a common cause, each tested every 100 hours, whose
    repairs take 100 hours on average: many are still under way when the
    next test is due."""
    every, share = 100, 0.1
    fails = 1 / 1000

    def unit(rate):
        repair = steady(1 / 100)
        return Unit(steady(rate), repair, tested=(every, every, None, 1.0, 1))

    group = Struck(
        dict.fromkeys("ab", unit((1 - share) * fails)),
        ((share * fails, ("a", "b")),),
        dict.fromkeys("ab", unit(fails)),
    )
    options = {"ccf_groups": [CCFGroup(["a", "b"], BetaFactor(share))]}
    diagram = Diagram([group], SHAPES["parallel"][1], options=options)
    for answer in compared(diagram, [250, 1050, 20_000]):
        if "node_" not in answer.result:
            yield answer


def tested_with_common_causes(rng):
    """Two or three units whose failures are hidden until a test finds
    them, which a common cause can fail together: tested together or in
    turn, the tests and repairs in no time, of a fixed time or of a
    constant rate (a repair may then run past the next test); from new, or
    from what is known of each unit. With it, times to ask it of, and how
    long a test takes."""
    names, edges, votes = a_shape(rng, 2, 3)
    members = tuple(names[: int(rng.integers(2, len(names) + 1))])
    mean = a_mean(rng)
    every = max(20, int(mean * 10 ** rng.uniform(-1, 0.5)))
    timing = rng.choice(["none", "fixed", "steady"], p=[0.4, 0.3, 0.3])
    length = mend = None
    if timing != "none":
        length = every * 10 ** rng.uniform(-3, -1)
        slow = -1 if timing == "fixed" else 0.3
        mend = every * 10 ** rng.uniform(-3, slow)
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
    units, given, state, known, served = {}, {}, {}, {}, {}
    for i, name in enumerate(members):
        first = every * (i + 1) // len(members) if staggered else every
        since = 0
        if stated:
            since = every - first if staggered else int(rng.integers(every))
            first = every - since
            age = float(since if rng.random() < 0.6 else rng.integers(every))
            state[name] = NodeState(age=age, since_scheduled=float(since))
            known[name], served[name] = min(age, float(since)), age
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
    group = Struck(
        units, tuple(causes[len(members) :]), given, known, served=served
    )
    plain = [Alone(n, a_plain_unit(rng)) for n in names if n not in members]
    diagram = Diagram(
        [group, *plain],
        edges,
        votes,
        options={"ccf_groups": [CCFGroup(list(members), model)]},
        state=state or None,
    )
    return diagram, drawn_times(rng, on_dates(mean, every), 1), length


@drawn(HOW)
def common_causes_tested(rng):
    """Two or three units whose failures are hidden until a test finds
    them, and which a common cause can fail together."""
    diagram, times, length = tested_with_common_causes(rng)
    new = diagram.state is None
    yield from compared(diagram, times, long_run=new, tells=not length)


@drawn(HOW)
def common_causes_found(rng):
    """Two or three units whose failures are hidden until a test finds them,
    and which a common cause can fail together, one or two of them now under
    repair as a test found them failed, and the others long in service or put
    in since: how likely those are to have failed as well, and what follows."""
    names, edges, votes = a_shape(rng, 2, 3)
    mean = a_mean(rng)
    every = max(20, int(mean * 10 ** rng.uniform(-1, 0.5)))
    # (Over by the next test, as the package asks for a unit's own events; or
    # longer, where its repair may be under way for longer than that.)
    slow = rng.random() < 0.5
    repair = steady(
        1 / (every * 10 ** rng.uniform(*((-0.7, 0.3) if slow else (-3, -1.6))))
    )
    if rng.random() < 0.7:
        model, shares = a_model(rng, names)
        rates = dict.fromkeys(names, 1 / mean)
        causes = [(share / mean, struck) for share, struck in shares]
        own = {name: shares[i][0] / mean for i, name in enumerate(names)}
    else:
        rates = own = {name: 1 / a_mean(rng) for name in names}
        model, shared = shocks(rng, names, 1 / mean)
        causes = [*((0.0, (name,)) for name in names), *shared]
    failed = list(rng.permutation(len(names)))[: int(rng.integers(1, 3))]
    units, given, state = {}, {}, {}
    known, served, found = {}, {}, {}
    for i, name in enumerate(names):
        since = float(rng.integers(every))
        # Long in service, or put in since about its last test.
        long = rng.random() < 0.7
        age = float(3 * every if long else rng.integers(1, every))
        if i in failed:
            # Found by its last test, or between two; by its last test but
            # one, where its repair has missed the last.
            by = rng.choice(["test", "between", *(["before"] if slow else [])])
            down_for = {
                "test": since,
                "between": since * float(rng.integers(4)) / 4,
                "before": since + every,
            }[by]
            last = since if by == "between" else down_for + every
            if by == "between" and down_for == since:
                last = since + every
            age = float(3 * every if long else down_for + 1 + rng.integers(20))
            state[name] = NodeState(
                age=age,
                alive=False,
                down_for=down_for,
                since_scheduled=since,
            )
            found[name] = down_for
        else:
            last = since
            state[name] = NodeState(age=age, since_scheduled=since)
        known[name], served[name] = min(age, last), age
        tested = (every, every - int(since), None, 1.0, 1)
        units[name] = Unit(steady(own[name]), repair, tested=tested)
        given[name] = Unit(
            steady(rates[name]), repair, tested=(every, every, None, 1.0, 1)
        )
    group = Struck(
        units,
        tuple(causes[len(names) :]),
        given,
        known,
        tuple(found),
        served,
        found,
    )
    diagram = Diagram(
        [group],
        edges,
        votes,
        options={"ccf_groups": [CCFGroup(list(names), model)]},
        state=state,
    )
    times = drawn_times(rng, on_dates(mean, every), 1)
    yield from compared(diagram, times, long_run=False, tells=True)


@drawn(HOW)
def common_causes_and_work_that_may_take_no_time(rng):
    """Two units found by tests, which a common cause can fail together, of
    whose tests or repairs a share take no time at all: just after a test,
    over windows and in the long run."""
    names, edges, votes = a_shape(rng, 2, 2)
    mean = a_mean(rng)
    every = max(60, int(mean * 10 ** rng.uniform(-1, 0.3)))
    found, full = 1.0, 1
    if rng.random() < 0.3:
        found, full = float(rng.uniform(0.3, 0.99)), int(rng.integers(2, 5))
    model, shares = a_model(rng, names)
    causes = [(share / mean, struck) for share, struck in shares]

    stages = 1 if rng.random() < 0.6 else 2

    def some_take(longest):
        rate = stages / (every * 10 ** rng.uniform(-3, longest))
        at_once = float(rng.uniform(0.01, 0.6))
        return Stages(((1.0, stages, rate),), at_once=at_once)

    # (The package asks for a test to be over by the next one, and so for a
    # repair that does not end at a constant rate.)
    repair = some_take(-0.5 if stages == 1 else -1.8)
    time = some_take(-1.8)
    kind = rng.choice(["repairs", "tests", "both"])
    if kind == "tests":
        repair = dataclasses.replace(repair, at_once=0.0)
    elif kind == "repairs":
        time = None
    units, given = {}, {}
    staggered = rng.random() < 0.5
    for i, name in enumerate(names):
        first = every * (i + 1) // len(names) if staggered else every
        tested = (every, first, time, found, full)
        units[name] = Unit(steady(causes[i][0]), repair, tested=tested)
        given[name] = Unit(steady(1 / mean), repair, tested=tested)
    group = Struck(units, tuple(causes[len(names) :]), given)
    options = {"ccf_groups": [CCFGroup(names, model)]}
    diagram = Diagram([group], edges, votes, options=options)
    # (A time followed so closely over many tests takes minutes.)
    last = min(on_dates(mean, every), every * (20 if stages == 1 else 5))
    times = drawn_times(rng, last, 1)
    tests = repairable.and_after_tests(rng, times, (every, every))
    yield from compared(diagram, tests, tells=False)


def with_a_node_of_states(rng, carries=False) -> Diagram:
    """A node given as two to five states and the rates between them
    (``MarkovComponent``), beside plain units; from the state it starts in
    or from the long run. With ``carries``, each state that works carries
    so much."""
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
    ever, most = rng.random() < 0.2, None
    if carries:
        most = {s: float(rng.integers(5, 101)) * (s in works) for s in states}
    return Diagram(
        [Markov("node", rates, works, start, most), *plain],
        edges,
        votes,
        1 / 64,
        state="stationary" if ever else None,
        steady=ever,
    )


@drawn(HOW)
def nodes_of_states(rng):
    """A node that moves between states of its own."""
    diagram = with_a_node_of_states(rng)
    yield from compared(diagram, drawn_times(rng, FAR, diagram.step))


def with_a_system_inside(rng) -> Diagram:
    """A node that is a diagram of its own, of two or three units that are
    independent (of any lives) or share repair crews or a common cause,
    beside plain units, at times with one crew between them; its own units
    from new, from some down or from the long run."""
    kind = rng.choice(["alone", "crews", "causes"])
    if kind == "alone":
        inside = of_other_lives(rng, least=2, stages=2)
    else:
        inside = (crewed if kind == "crews" else with_common_causes)(rng, 3)
    plain, edges, votes = beside(rng, "inside")
    parts, options = [Inside("inside", inside), *plain], {}
    if len(plain) > 1 and rng.random() < 0.5:
        rates = {each.name: each.unit.life.routes[0][2] for each in plain}
        repairs = {each.name: each.unit.repair.routes[0][2] for each in plain}
        causes = tuple((rate, (name,)) for name, rate in rates.items())
        crew = Crewed(tuple(rates), causes, repairs, 1, rates=rates)
        parts, options = [parts[0], crew], {"repair_crews": 1}
    state = None if inside.state is None else {"inside": inside.state}
    return Diagram(parts, edges, votes, 1 / 64, options, state)


@problem("closed form: the sum of two exponential times")
def two_stages_at_first():
    """A life of two stages, of 500 and 300 hours on average: how likely it
    is to be over in its first hours."""
    a, b = 1 / 500, 1 / 300
    node = DegradingNode(
        [
            (100, surv.Exponential.from_params([a])),
            (50, surv.Exponential.from_params([b])),
        ]
    )
    t = np.array([0.1, 1.0, 10.0, 100.0, 1000.0])
    yield Answer(
        "DegradingNode.ff",
        lambda: node.ff(t),
        (a * np.expm1(-b * t) - b * np.expm1(-a * t)) / (b - a),
    )


def with_a_degrading_unit(rng) -> Diagram:
    """A unit whose life is two to four stages one after another, each of
    a time and with a capacity of its own (``DegradingNode``), some of them
    passed at once or never left, beside plain units."""
    plain, edges, votes = beside(rng, "node")
    count = int(rng.integers(2, 5))
    mean = a_mean(rng)
    parts = rng.dirichlet([1.0] * count)
    stages = tuple(
        (float(100 * (count - j)), a_life(rng, mean * parts[j], 2, one=True))
        for j in range(count)
    )
    # (Where two may never end, which it stays in is not one long run.)
    lasting = [j for j, (_, time) in enumerate(stages) if time.never]
    stages = tuple(
        (
            (level, dataclasses.replace(time, never=0.0))
            if j in lasting[1:]
            else (level, time)
        )
        for j, (level, time) in enumerate(stages)
    )
    repair = a_time(rng, mean * 10 ** rng.uniform(-4, 0), 2)
    return Diagram(
        [Degrading("node", stages, repair), *plain], edges, votes, 1 / 64
    )


@drawn(HOW)
def units_that_degrade(rng):
    """A unit whose life is one stage after another."""
    diagram = with_a_degrading_unit(rng)
    yield from compared(diagram, drawn_times(rng, FAR, diagram.step))


@drawn(HOW)
def replaced_on_condition(rng):
    """A unit that wears, inspected at regular times and replaced if it is
    then too likely to fail before the next, beside plain units; from new,
    or from an age between two inspections."""
    plain, edges, votes = beside(rng, "unit")
    mean = a_mean(rng)
    k = int(rng.integers(2, 6))
    old = max(3, int(mean * 10 ** rng.uniform(-0.7, 0.3)))
    every = max(2, int(old * 10 ** rng.uniform(-0.8, 0.8)))
    # (Not so seldom that one is all but sure to fail before the next: the
    # chance of that is then too near 1 to say how old it is by.)
    life = Stages(((1.0, k, k / mean),))
    while lasts(life, old + every) < 1e-9 * lasts(life, old):
        every //= 2
    if old % every == 0:
        old += 1
    time = None
    if rng.random() < 0.7:
        time = steady(1 / (every * 10 ** rng.uniform(-4, -1)))
    age, since, state = 0.0, 0, None
    if rng.random() < 0.4:
        since = int(rng.integers(every))
        age = float(rng.integers(old + since + 1))
        if (old + since - age) % every == 0:
            # As old at an inspection as the threshold is worked out for,
            # where only its rounding would say whether it is replaced.
            age += -1.0 if age else 1.0
        state = {"unit": NodeState(age=age, since_scheduled=float(since))}
    dead = float(rng.uniform(0.01, 0.5)) if rng.random() < 0.3 else 0.0
    unit = Unit(
        Stages(((1.0, k, k / mean),), at_once=dead),
        a_time(rng, mean * 10 ** rng.uniform(-4, -0.5), 2, one=True),
        replaced=(every, time),
        age=age,
    )
    diagram = Diagram(
        [Judged("unit", unit, old, since), *plain],
        edges,
        votes,
        state=state,
    )
    times = drawn_times(rng, on_dates(mean, every), 1)
    yield from compared(diagram, times, long_run=state is None)


@problem("closed form: each failure of either is a stop, at its cost")
def replaced_only_at_stops():
    """Two units in series maintained together, neither ever replaced on
    its own: at each failure of one the other is replaced, both in no time.
    A stop costs 5 and a replacement 10, over 20,000 hours."""
    rate = 1 / 1000
    task = {
        "policy": "age",
        "interval": math.inf,
        "opportunity": 0.0,
        "duration": "instant",
        "cost": 10.0,
    }
    unit = {
        "reliability": surv.Exponential.from_params([rate]),
        "repairability": "instant",
        "preventive": task,
        "group": "together",
    }
    rbd = RepairableRBD(
        SHAPES["series"][1],
        dict.fromkeys("ab", unit),
        maintenance_groups={"together": {"setup_cost": 5.0}},
    )
    run = rbd.cost(20_000, mc_samples=400, seed=1)
    yield estimated(
        "RepairableRBD.cost mean",
        run.mean_interval(),
        2 * rate * 20_000 * (5.0 + 10.0),
    )


@drawn(HOW + "; simulated")
def units_maintained_together(rng):
    """Two or three units, all or all but one in a maintenance group: at
    each failure of one, and at times at each outage of the system, the
    others that work are replaced. The simulation's availability and cost,
    against their own standard errors."""
    names, edges, votes = a_shape(rng, 2, 3)
    outside = len(names) == 3 and rng.random() < 0.7
    members = tuple(names[:-1] if outside else names)
    units = {}
    for name in names:
        mean = a_mean(rng)
        repair = mean * 10 ** rng.uniform(-2, -0.3)
        time = None
        if rng.random() < 0.7:
            time = steady(1 / (repair * rng.uniform(0.1, 1)))
        # One replaced in no time is never dead on arrival.
        lasting = a_time if name in members and time is None else a_life
        units[name] = Unit(
            lasting(rng, mean, 3, one=True),
            a_time(rng, repair, 2, one=True),
            replaced=(1, time) if name in members else None,
        )
    price = {
        (name, count): float(rng.uniform(1, 100))
        for name in names
        for count in ("corrective", "preventive")
        if count == "corrective" or name in members
    }
    setup, lost = float(rng.uniform(1, 100)), float(rng.uniform(0.1, 1))
    never = math.inf if rng.random() < 0.2 else 1e9
    works = None
    if rng.random() < 0.5:
        works = Diagram(
            [Alone(n, units[n]) for n in names], edges, votes
        ).works
    diagram = Diagram(
        [Together(units, members, works, price, never)],
        edges,
        votes,
        options={
            "maintenance_groups": {
                "together": {
                    "setup_cost": setup,
                    "system_down": works is not None,
                }
            },
            "downtime_cost_rate": lost,
        },
    )
    window = int(10 * a_mean(rng))
    at = diagram.chain().follow([window])
    run = diagram.rbd().availability(
        window, mc_samples=400, seed=int(rng.integers(2**31))
    )
    yield estimated(
        "RepairableRBD.availability mean_availability",
        run.mean_availability_interval(),
        1 - at.count("downtime")[0] / window,
    )
    yield estimated(
        "RepairableRBD.cost mean",
        run.cost.mean_interval(),
        sum(price[each] * at.count(each)[0] for each in price)
        + setup * at.count("stops")[0]
        + lost * at.count("downtime")[0],
    )


@drawn(HOW + "; and simulated")
def groups_of_any_life(rng):
    """Two or three units in one node, of any lives and repairs, some dead
    on arrival or never to fail: all working, so many needed, or some of
    them spares, cold or warm."""
    units = int(rng.integers(2, 4))
    spares = rng.random() < 0.5
    k = int(rng.integers(1, units + (not spares)))
    mean, most = a_mean(rng), 2 if units == 3 else 3
    group = Group(
        "group",
        a_life(rng, mean, most),
        a_time(rng, mean * 10 ** rng.uniform(-3, 0), 2),
        units,
        k,
        float(rng.choice([0.0, rng.uniform(0.05, 1)])),
        crews=int(rng.integers(1, units + 1)) if units == 2 else None,
        **(
            {}
            if spares
            else {
                "pace": lambda s: 1.0,
                "given": {"identical": {"units": units, "k": k}},
            }
        ),
    )
    options = {} if group.crews is None else {"repair_crews": group.crews}
    edges = [("s", "group"), ("group", "t")]
    diagram = Diagram([group], edges, step=1 / 16, options=options)
    yield from compared(diagram, drawn_times(rng, FAR, diagram.step))
    until = round(5 * mean / diagram.step)
    at = diagram.chain().follow([until], diagram.step)
    if not often(400 * at.count("failures")[0]):
        return
    seed = int(rng.integers(2**31))
    run = Asked(
        lambda: diagram.rbd().availability(
            until * diagram.step, mc_samples=400, seed=seed
        )
    )
    yield run.estimated(
        "RepairableRBD.availability mean_availability",
        lambda run: run.mean_availability_interval(),
        1 - at.count("downtime")[0] / until / diagram.step,
    )
