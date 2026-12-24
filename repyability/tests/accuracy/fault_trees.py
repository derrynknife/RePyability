"""Fault trees, against every state of their events, and against trees and
codes with published numbers; and how often a repaired system fails, drawn
as a tree, a diagram or a network."""

import functools
import itertools
import math
from dataclasses import dataclass, replace
from typing import Dict, List

import numpy as np
import surpyval as surv
from scipy.special import ndtri

from repyability import (
    CCFGroup,
    FaultTree,
    Network,
    RepairableRBD,
    error_factor,
)
from repyability.tests.accuracy import (
    any_life,
    diagrams,
    networks,
    parts,
    repairable,
    shared,
    system_results,
)
from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.diagrams import (
    drawn_shares,
    rows,
    simulated,
    times_for,
)
from repyability.tests.accuracy.digits import mpmath
from repyability.tests.accuracy.lives import drawn_again
from repyability.tests.accuracy.standard import (
    SMALLEST,
    Answer,
    drawn,
    problem,
    within,
)
from repyability.tests.accuracy.systems import Unit
from repyability.tests.accuracy.unrepaired import (
    Counted,
    System,
    a_life,
    by_shared_cause,
    drawn_times,
    log_of,
    rising,
    shared_shares,
    when,
)

HOW = "every state of the events counted, each a formula"
CHAIN = "every state followed (chain.Chain), its rules from the guide"
SAID = "FaultTree."
NASA = (
    "published: M. Stamatelatos, W. Vesely and others, Fault Tree Handbook "
    "with Aerospace Applications, version 1.1, NASA, August 2002, "
)


@dataclass
class Tree:
    """The ``gates`` of a fault tree, each ``(kind, inputs)`` or, for a vote,
    ``("vote", how many, inputs)``, by what their words say. Its ``parts``
    are its events, and it works until its ``top`` occurs."""

    gates: Dict[str, tuple]
    parts: List[str]
    top: str = "top"

    def occurs(self, name, happened) -> bool:
        """Whether a gate or an event occurs when the events ``happened``
        have."""
        if name not in self.gates:
            return name in happened
        kind, *votes, inputs = self.gates[name]
        count = sum(self.occurs(each, happened) for each in inputs)
        return {
            "or": count >= 1,
            "and": count == len(inputs),
            "vote": bool(votes) and count >= votes[0],
            "not": count == 0,
        }[kind]

    def works(self, up) -> bool:
        """Whether the top has not occurred, when the events ``up`` have
        not."""
        return not self.occurs(self.top, {*self.parts} - {*up})

    def counted(self, gate) -> Counted:
        """The states of the events, by whether ``gate`` occurs in them."""
        return Counted(self.parts, replace(self, top=gate).works)

    def given(self, events, **more) -> FaultTree:
        """RePyability's tree, its events given as ``events``."""
        return FaultTree(self.gates, events, **more)


def a_tree(rng, count=6) -> Tree:
    """A tree of ``count`` events: four gates of two to four of them each,
    so that some are in several, two gates over those, and the top over the
    two and any event left."""
    events = [f"e{i + 1}" for i in range(count)]

    def gate(inputs):
        kind = str(rng.choice(["or", "and", "vote"]))
        if kind == "vote" and len(inputs) > 2:
            return kind, int(rng.integers(2, len(inputs))), inputs
        return ("or" if kind == "vote" else kind), inputs

    gates = {}
    for i in range(4):
        some = rng.choice(events, int(rng.integers(2, 5)), replace=False)
        gates[f"g{i + 1}"] = gate([str(event) for event in some])
    gates["left"], gates["right"] = gate(["g1", "g2"]), gate(["g3", "g4"])
    used = {event for *_, inputs in gates.values() for event in inputs}
    left = [event for event in events if event not in used]
    gates["top"] = gate(["left", "right", *left])
    return Tree(gates, events)


def a_system(rng, count=6, mean=None, mixtures=True):
    """A tree drawn with lives for its events, and RePyability's."""
    tree = a_tree(rng, count)
    if mean is None:
        mean = 1000 * 10.0 ** float(rng.choice([0, 0, -4, -6]))

    def one():
        life = a_life(rng, mean * math.exp(rng.uniform(-1, 1)))
        return life if mixtures or life.kind != "mixture" else one()

    system = System(tree, {event: one() for event in tree.parts})
    return system, tree.given(diagrams.models(system))


def of_gates(tree, asked, t, chance):
    """The probability of the top event and of every gate, beside
    ``chance(gate)``."""
    yield Answer(
        SAID + "top_event_probability",
        lambda: asked.top_event_probability(t),
        chance(tree.top),
    )
    yield Answer(
        SAID + "gate_probabilities",
        rows(tree.gates, asked.gate_probabilities, t),
        [chance(gate) for gate in tree.gates],
    )


def of_cut_sets(counted, asked, t, chance, top):
    """The cut sets, with the probability of each, ``chance``, and its share
    of the top event's, ``top``: all of them, the four likeliest and those
    of up to two events."""

    def same(kind, sets, **options):
        listed = getattr(asked, f"minimal_{kind}_sets")
        return Answer(
            SAID + f"minimal_{kind}_sets",
            lambda: float(
                sorted(map(sorted, listed(**options)))
                == sorted(map(sorted, sets))
            ),
            1.0,
        )

    small = [cut for cut in counted.cuts if len(cut) <= 2]
    yield same("path", counted.paths)
    yield same("cut", counted.cuts)
    yield same("cut", small, max_order=2)

    def ranked(field, **options):
        found = asked.ranked_cut_sets(t, **options)
        return {each.events: getattr(each, field) for each in found}

    def in_turn(values):
        """How many there are, and then each."""
        return [len(values), *values]

    for field, right in (
        ("probability", chance),
        ("share", {cut: each / top for cut, each in chance.items()}),
    ):
        said = SAID + "ranked_cut_sets " + field
        yield Answer(said, rows(right, ranked, field), [*right.values()])
        for options, sets in (
            ({"count": 4}, right),
            ({"max_order": 2}, small),
        ):
            likely = sorted((right[cut] for cut in sets), reverse=True)
            yield Answer(
                said,
                lambda field=field, options=options: in_turn(
                    ranked(field, **options).values()
                ),
                in_turn(likely[: options.get("count")]),
            )


@drawn(HOW)
def values(rng):
    """Six events of any lives in seven gates, some of them in several: the
    probability of the top event and of every gate by a time, and how fast
    the top event's rises."""
    system, tree = a_system(rng)
    t = drawn_times(rng, system.longest)
    p, q = system.at(t)
    works, fails = system.counted.chances(p, q)
    yield Answer(SAID + "sf", lambda: tree.sf(t), works)
    yield Answer(SAID + "ff", lambda: tree.ff(t), fails)
    yield from of_gates(
        system.diagram,
        tree,
        t,
        lambda gate: system.diagram.counted(gate).chances(p, q)[1],
    )
    density = system.density
    yield from diagrams.densities(SAID + "df", tree, system, t, density)
    some = (works > 1e-200) & (t > 0)
    if some.any():
        s = t[some]
        yield Answer(
            SAID + "hf",
            lambda: s * tree.hf(s),
            s * density(s) / works[some],
        )
        hazard = -log_of(works, fails)[some]
        yield Answer(SAID + "Hf", lambda: tree.Hf(s), hazard)


@drawn(HOW)
def cut_sets(rng):
    """The smallest sets of events that bring the top event about, and that
    keep it away while none of them occurs; and how likely each is."""
    system, tree = a_system(rng)
    t = float(rng.choice(times_for(rng, system)))
    q = system.at(t)[1]
    chance = {
        cut: math.prod(q[event] for event in cut)
        for cut in system.counted.cuts
    }
    yield from of_cut_sets(system.counted, tree, t, chance, system.fails(t))


@drawn(HOW)
def importances(rng):
    """Every measure of an event's importance, and of a pair's."""
    system, tree = a_system(rng, 5)
    t, events, counted = times_for(rng, system), system.parts, system.counted
    each = [*diagrams.measures(SAID, tree, system, t)]
    yield from each
    yield from diagrams.table(SAID, tree, system.lives, events, each, t)
    yield diagrams.pairs(SAID, tree, system, t)
    (p, q), sure, never = system.at(t), np.ones(len(t)), np.zeros(len(t))
    given = functools.cache(lambda: tree.conditional_probabilities(t))
    for field, up, down in (
        ("given_occurred", never, sure),
        ("given_not_occurred", sure, never),
    ):
        yield Answer(
            SAID + "conditional_probabilities " + field,
            rows(events, lambda field=field: getattr(given(), field)),
            [counted.chances(p | {e: up}, q | {e: down})[1] for e in events],
        )


@drawn(HOW)
def lives(rng):
    """The mean time to the top event, and the times by which it has
    occurred in given shares of the systems."""
    system, tree = a_system(rng)
    yield from diagrams.how_long(SAID, rng, system, tree)


@drawn(HOW)
def lives_off_records(rng):
    """Events whose times are read off the ages at which some units failed,
    in steps."""
    drawn_ = a_tree(rng, 5)
    system = System(drawn_, networks.records(rng, drawn_.parts))
    tree = drawn_.given(diagrams.models(system))
    t = drawn_times(rng, system.longest, last=3)
    yield Answer(
        SAID + "top_event_probability",
        lambda: tree.top_event_probability(t),
        system.fails(t),
    )
    yield from diagrams.how_long(SAID, rng, system, tree)


@drawn(HOW)
@drawn_again
def causes_of_the_top_event(rng):
    """Which event brings the top event about, by some times or ever."""
    system, tree = a_system(rng, 5)
    t = times_for(rng, system, 2)
    either = [*diagrams.shares_of_failures(SAID, tree, system, t)]
    yield either[rng.integers(2)]


@drawn(HOW)
def numbers_moved(rng):
    """How the probability moves with each number of each life, and what it
    is with the number a tenth less, or more."""
    system, tree = a_system(rng, 5)
    lives, t = system.lives, times_for(rng, system, 4)
    named = [(event, name) for event in lives for name in lives[event].names]
    if not named:
        return
    yield diagrams.sensitivity(SAID, tree, system, named, t)
    x, sizes = float(t[-1]), diagrams.sizes_of(system, named)[:, 0]
    p, q = system.at(x)

    @functools.cache
    def moved():
        return {(row.key, row.name): row for row in tree.tornado(x).rows}

    for end, by in ("value_low", -0.1), ("value_high", 0.1):
        right = []
        for (event, name), size in zip(named, sizes):
            number = lives[event].number(name) + by * size
            if name in ("f0", "lfp_p"):
                number = min(number, 1.0)
            life = lives[event].moved(name, number)
            here = p | {event: life.lasts(x)}, q | {event: life.fails(x)}
            right.append(system.counted.chances(*here)[1])
        yield Answer(
            SAID + "tornado",
            lambda end=end: [getattr(moved()[key], end) for key in named],
            right,
        )


@drawn("each draw's probability by itself")
def uncertain_lives(rng):
    """An event whose life may be any of three."""
    system, tree = a_system(rng, 5)
    yield from diagrams.any_of_lives(SAID, tree, system, rng)


@drawn(HOW)
def simulations(rng):
    """Times to the top event drawn, against their own error; and two trees
    set side by side."""
    system, tree = a_system(rng, 5)
    size = 4_000
    t = np.array([system.failed_by(s) for s in drawn_shares(rng, system)[1:]])
    fails = system.fails(t)
    times = functools.cache(lambda: tree.random(size, seed=1))
    yield Answer(
        SAID + "random",
        lambda: [np.mean(times() <= x) for x in t],
        fails,
        standard_error=np.sqrt(fails * (1 - fails) / size),
    )
    other, other_tree = a_system(rng, 5, system.longest)
    yield Answer(
        SAID + "compare",
        lambda: [tree.compare(other_tree, x).estimate for x in t],
        fails - other.fails(t),
        size=fails + other.fails(t),
    )
    if not system.never and not other.never:
        yield Answer(
            SAID + "compare",
            lambda: tree.compare(other_tree).estimate,
            system.mean - other.mean,
            size=system.mean + other.mean,
        )
    # Simulated, on the same numbers drawn, which a mixture does not allow.
    (one, one_tree), (two, two_tree) = (
        a_system(rng, 5, system.longest, mixtures=False) for _ in range(2)
    )
    if not one.never and not two.never:
        yield simulated(
            SAID + "compare",
            lambda: one_tree.compare(
                two_tree, None, size, 3, method="simulate"
            ),
            one.mean - two.mean,
        )


@drawn("every state of the events counted")
def not_gates(rng):
    """Events of fixed probabilities, two of them under a NOT gate too: the
    probability of every gate, what each event changes, either way, and the
    smallest sets of events, occurred and not, that settle it."""
    tree = a_tree(rng)
    events, gates = tree.parts, dict(tree.gates)
    for name in "g1", "g3":
        # One of the gate's events the other way round.
        *kind, inputs = gates[name]
        turned = str(rng.choice(inputs))
        gates[f"no {turned} in {name}"] = ("not", [turned])
        inputs = [f"no {e} in {name}" if e == turned else e for e in inputs]
        gates[name] = (*kind, inputs)
    tree = Tree(gates, events)
    q = {e: 10 ** rng.uniform(-6, math.log10(0.5)) for e in events}
    p = {e: 1 - q[e] for e in events}
    asked, counted = tree.given(q), tree.counted("top")
    yield from of_gates(
        tree, asked, None, lambda gate: tree.counted(gate).chances(p, q)[1]
    )
    occurred, prevented = (
        np.array(
            [
                counted.chances(p | {e: 1 - held}, q | {e: held})[1]
                for e in events
            ]
        )
        for held in (1, 0)
    )
    yield Answer(
        SAID + "birnbaum_importance",
        rows(events, asked.birnbaum_importance),
        occurred - prevented,
        size=occurred + prevented,
    )
    # Which events have occurred in each state that a set of events
    # occurred and one of others not leaves: they settle the top event if
    # it occurs in all of these.
    down, settles = ~counted.up, set()
    for each in itertools.product((None, True, False), repeat=len(events)):
        fixed = [i for i, happened in enumerate(each) if happened is not None]
        left = (down[:, fixed] == [each[i] for i in fixed]).all(1)
        if not counted.works[left].any():
            settles.add(each)
    least = {
        tuple(
            frozenset(e for e, x in zip(events, each) if x is happened)
            for happened in (True, False)
        )
        for each in settles
        if not any(
            each[i] is not None
            and (*each[:i], None, *each[i + 1 :]) in settles
            for i in range(len(events))
        )
    }
    yield Answer(
        SAID + "prime_implicants",
        lambda: float(
            {(i.occurred, i.not_occurred) for i in asked.prime_implicants()}
            == least
        ),
        1.0,
    )


@drawn("every set of causes that have struck and every state counted")
def common_causes(rng):
    """Two to four of six events that fail together too, their failures
    split among causes of their own and shared ones: the probability of
    every gate and cut set, how fast the top event's rises, and what it is
    once one of them has occurred."""
    tree, size = a_tree(rng), int(rng.integers(2, 5))
    members = [str(m) for m in rng.choice(tree.parts, size, replace=False)]
    model, kind, numbers, how = diagrams.a_split(rng, size)
    mean = shared.a_mean(rng)
    lives = {
        event: a_life(rng, mean * math.exp(rng.uniform(-1, 1)))
        for event in tree.parts
    }
    # A split of a probability is meant for one of up to a tenth.
    alike = a_life(rng, mean, plain=how != "rate")
    system = System(tree, lives | dict.fromkeys(members, alike))
    counted, works = system.counted, system.counted.works
    asked = tree.given(
        diagrams.models(system), ccf_groups=[CCFGroup(members, model)]
    )
    t = times_for(rng, system)
    if how != "rate":
        few = np.exp(rng.uniform(np.log(1e-7), np.log(0.1), len(t)))
        t = np.array([when(alike.fails, share) for share in few])

    def weights(p, q):
        """The chance of each state."""
        shares = shared_shares(kind, numbers, size)
        one = members[0]
        failed = by_shared_cause(members, shares, p[one], q[one], how)
        return counted.weights(p, q, members, failed)

    p, q = system.at(t)
    chance = weights(p, q)
    yield Answer(SAID + "ff", lambda: asked.ff(t), chance[~works].sum(0))
    yield Answer(SAID + "sf", lambda: asked.sf(t), chance[works].sum(0))
    yield from of_gates(
        tree,
        asked,
        t,
        lambda gate: chance[~tree.counted(gate).works].sum(0),
    )
    density = functools.partial(rising, system, weights)
    yield from diagrams.densities(SAID + "df", asked, system, t, density)
    # A ratio of smaller chances is not asked for.
    some = (chance[~works].sum(0) > 1e-12) & (alike.fails(t) > 0)
    some &= (chance[works].sum(0) > 1e-200) & (alike.lasts(t) > 0)
    if some.any():
        yield from of_members(
            counted, asked, members, t[some], chance[:, some]
        )


def of_members(counted, asked, members, t, chance):
    """What rests on each of the ``members`` of a group, whose failures say
    something of each other's, and how likely each cut set is; from the
    ``chance`` of each state at ``t``."""
    fails = ~counted.works
    down = {e: ~counted.up[:, i] for i, e in enumerate(counted.parts)}
    had = np.array([down[e] for e in members])
    top, works = chance[fails].sum(0), chance[~fails].sum(0)

    def given(state, end):
        """The chance of the states ``end`` given each member's ``state``."""
        return (state & end) @ chance / (state @ chance)

    occurred, spared = given(had, fails), given(~had, fails)
    yield Answer(
        SAID + "conditional_probabilities given_occurred",
        rows(
            members, lambda: asked.conditional_probabilities(t).given_occurred
        ),
        occurred,
    )
    yield Answer(
        SAID + "risk_achievement_worth",
        rows(members, asked.risk_achievement_worth, t),
        occurred / top,
    )
    # Of the two ends of the same difference, the smaller.
    with_it, without = given(~had, ~fails), given(had, ~fails)
    waits = np.where(top <= works, occurred - spared, with_it - without)
    size = np.where(top <= works, occurred + spared, with_it + without)
    yield Answer(
        SAID + "birnbaum_importance",
        rows(members, asked.birnbaum_importance, t),
        waits,
        size=size,
    )
    for kind, own in (
        ("failure", had @ chance / top),
        ("success", ~had @ chance / works),
    ):
        yield Answer(
            SAID + "criticality_importance " + kind,
            rows(members, asked.criticality_importance, t, kind),
            waits * own,
            size=size * own,
        )
    together = {
        cut: chance[np.all([down[e] for e in cut], axis=0), 0].sum()
        for cut in counted.cuts
    }
    yield from of_cut_sets(counted, asked, float(t[0]), together, top[0])


def published(tree, q, printed):
    """The cut sets of a tree of events of probabilities ``q``, beside those
    ``printed`` with theirs; and its gates, each of whose states is
    counted."""
    asked, p = tree.given(q), {event: 1 - each for event, each in q.items()}

    def chance(gate):
        return tree.counted(gate).chances(p, q)[1]

    yield from of_gates(tree, asked, None, chance)
    counted = tree.counted(tree.top)
    assert {*counted.cuts} == {*printed}
    yield from of_cut_sets(counted, asked, None, printed, chance(tree.top))


@problem(
    NASA + "pages 124-126 (the pressure tank: Figure 10-14, Table 10-1 and "
    "its cut sets), the gates' probabilities counted"
)
def the_pressure_tank():
    """The pressure tank's reduced tree: its five cut sets, with the
    probabilities printed (each to one digit, exact). The page prints 3.4E-5
    for their sum, which is 3.5016E-5."""
    gates = {
        "E1": ("or", ["T", "E2"]),
        "E2": ("or", ["K2", "E3"]),
        "E3": ("and", ["S", "E4"]),
        "E4": ("or", ["S1", "E5"]),
        "E5": ("or", ["K1", "R"]),
    }
    q = {"T": 5e-6, "K2": 3e-5, "S": 1e-4, "K1": 3e-5, "R": 1e-4, "S1": 3e-5}
    printed = {
        frozenset({"T"}): 5e-6,
        frozenset({"K2"}): 3e-5,
        frozenset({"S", "K1"}): 3e-9,
        frozenset({"S", "R"}): 1e-8,
        frozenset({"S", "S1"}): 3e-9,
    }
    yield from published(Tree(gates, [*q], "E1"), q, printed)


@problem(
    NASA + "pages 134-137 (the monopropellant propulsion system: Table "
    "11-2 and its cut sets), the gates' probabilities counted"
)
def the_monopropellant_system():
    """The monopropellant system's tree, whose E7 or E8 and E5 or E6 are in
    two of its branches: its seven cut sets, with the probabilities printed
    (each to two digits, exact)."""
    gates = {
        "G1": ("and", ["G2", "G3"]),
        "G2": ("or", ["G4", "E2"]),
        "G3": ("or", ["G5", "E1"]),
        "G4": ("or", ["G6", "E3"]),
        "G5": ("and", ["G8", "G9"]),
        "G6": ("or", ["G7", "E4"]),
        "G7": ("and", ["G8", "G9"]),
        "G8": ("or", ["E7", "E8"]),
        "G9": ("or", ["E5", "E6"]),
    }
    q = {"E1": 2e-4, "E2": 2e-4, "E3": 3e-3, "E4": 3e-3, "E5": 3e-3}
    q |= {"E6": 2e-2, "E7": 1e-2, "E8": 5e-5}
    printed = {
        frozenset({"E6", "E7"}): 2.0e-4,
        frozenset({"E5", "E7"}): 3.0e-5,
        frozenset({"E6", "E8"}): 1.0e-6,
        frozenset({"E1", "E3"}): 6.0e-7,
        frozenset({"E1", "E4"}): 6.0e-7,
        frozenset({"E5", "E8"}): 1.5e-7,
        frozenset({"E1", "E2"}): 4.0e-8,
    }
    yield from published(Tree(gates, [*q], "G1"), q, printed)


# Repaired events, and how often a repaired system fails.


def followed(system, steps):
    """The chain of a repaired ``system``'s states, the chain at ``steps``,
    and what it comes to in the long run."""
    chain, period = system.chain(), system.period
    at = chain.follow(steps, system.step, system.schedule(int(max(steps))))
    ever = chain.long_run(system.step, period, system.schedule(period or 0))
    return chain, at, ever


def how_often(said, asked, system, t, chain, at, ever, **given):
    """How often a repaired system fails at the times ``t`` and (if it is
    given what that comes to, ``ever``) in the long run, of all the time
    and of the time that it is up."""
    n, fails = len(chain.states), np.zeros(len(t))
    if "failures" in chain.names:
        # The rate at which its states lead to one.
        rate = chain.rates[:n, n + chain.names["failures"]]
        fails = at.rows[:, :n] @ rate
    yield Answer(
        said + "failure_frequency",
        lambda: t * asked.failure_frequency(t, **given),
        t * fails,
    )
    # (The rate while it is up means nothing where it hardly ever is.)
    working = at.probability(system.working)
    some = working > SMALLEST
    yield Answer(
        said + "vesely_rate",
        lambda: t[some] * asked.vesely_rate(t[some], **given),
        (t * fails)[some] / working[some],
    )
    if ever is not None:
        up = math.fsum(ever[s] for s in chain.states if system.working(s))
        yield Answer(
            said + "vesely_rate",
            asked.vesely_rate,
            ever.get("failures", 0.0) / up,
        )


def over_time(asked, system, t, chain, at, ever):
    """What a tree of repaired events says over time and in the long run."""
    down = at.probability(lambda s: not system.working(s))
    for name, right in {
        "point_unavailability": down,
        "mean_unavailability": at.count("downtime") / t,
        "expected_failures": at.count("failures"),
    }.items():
        ask = functools.partial(getattr(asked, name), t)
        yield Answer(SAID + name, ask, right)
    for name, count in (
        ("mean_unavailability", "downtime"),
        ("system_failure_frequency", "failures"),
    ):
        yield Answer(SAID + name, getattr(asked, name), ever.get(count, 0.0))
    yield from how_often(SAID, asked, system, t, chain, at, ever)


def some_units(rng, tree) -> networks.Mended:
    """The events of ``tree`` as units that are repaired as they fail, the
    first of a life and a repair of any shape (at times, some are dead on
    arrival, or never fail) and the others of constant rates; or as units
    whose failures only a test finds, at dates of its own for each."""
    units = {}
    every = max(1, round(1000 * within(rng, networks.INTERVAL)))
    tested = rng.random() < 0.5
    for i, event in enumerate(tree.parts):
        mean, stages = shared.a_mean(rng), 1 if i else 3
        if tested:
            repair = every * 10 ** rng.uniform(-4, -1)
            units[event] = Unit(
                repairable.a_time(rng, mean, stages, one=True),
                shared.steady(1 / repair),
                tested=(every, int(rng.integers(1, every + 1)), None, 1.0, 1),
            )
        else:
            a_life = repairable.a_time if i else repairable.a_life
            repair = mean * within(rng, networks.REPAIR)
            units[event] = Unit(
                a_life(rng, mean, stages),
                repairable.a_time(rng, repair, min(2, stages)),
            )
    step = 1.0 if tested else 1 / 16
    return networks.Mended(units, [], step=step, joined=tree)


@drawn(CHAIN)
def repaired_events(rng):
    """Five events that are repaired, or tested and repaired: how likely
    the top event is, at a time and on average, and how often it occurs;
    and at a time every gate, cut set and event's importance."""
    tree = a_tree(rng, 5)
    system = some_units(rng, tree)
    asked = system.network()
    steps = networks.some_times(rng, system)
    t, (chain, at, ever) = steps * system.step, followed(system, steps)
    yield from over_time(asked, system, t, chain, at, ever)
    p, q = (
        {
            event: at.probability(lambda s, i=i: (s[i][0] == "up") == up)
            for i, event in enumerate(tree.parts)
        }
        for up in (True, False)
    )
    yield from of_gates(
        tree, asked, t, lambda gate: tree.counted(gate).chances(p, q)[1]
    )
    counted = tree.counted("top")
    waits, top = counted.birnbaum(p, q), counted.chances(p, q)[1]
    yield Answer(
        SAID + "birnbaum_importance",
        rows(tree.parts, asked.birnbaum_importance, t),
        [waits[e] for e in tree.parts],
    )
    yield Answer(
        SAID + "criticality_importance",
        rows(tree.parts, asked.criticality_importance, t),
        [waits[e] * q[e] / top for e in tree.parts],
    )
    chance = {cut: math.prod(q[e][-1] for e in cut) for cut in counted.cuts}
    yield from of_cut_sets(counted, asked, float(t[-1]), chance, top[-1])


@drawn(any_life.HOW + ", and every state of the events counted")
def repaired_of_any_lives(rng):
    """Two or three events that are repaired, of lives and repairs of any
    shapes: at some times, from new."""
    events = ["a", "b", "c"][: int(rng.integers(2, 4))]
    kind = str(rng.choice(["or", "and", "vote"]))
    if kind == "vote" and len(events) == 3:
        gates = {"top": (kind, 2, events)}
    else:
        gates = {"top": (kind if kind != "vote" else "and", events)}
    tree = Tree(gates, events)
    yield from networks.of_any_lives(SAID, rng, tree, events)


class Under(parts.Diagram):
    """Parts under the gates of a ``tree``."""

    def __init__(self, tree, parts, step):
        super().__init__(parts, [], step=step)
        self.tree = tree

    def works(self, up):
        return self.tree.works(up)


@drawn(CHAIN)
def common_causes_repaired(rng):
    """Five events of constant rates, two to four of them alike, with
    causes that fail several of these at once."""
    tree, size = a_tree(rng, 5), int(rng.integers(2, 5))
    members = [str(m) for m in rng.choice(tree.parts, size, replace=False)]
    model, shares = shared.a_model(rng, members)
    fails = {event: 1 / shared.a_mean(rng) for event in tree.parts}
    mended = {e: rate / 10 ** rng.uniform(-4, 0) for e, rate in fails.items()}
    one = members[0]
    fails |= dict.fromkeys(members, fails[one])
    mended |= dict.fromkeys(members, mended[one])
    causes = [(share * fails[one], struck) for share, struck in shares]
    causes += [(fails[e], (e,)) for e in tree.parts if e not in members]
    units = parts.Crewed(
        tuple(tree.parts), tuple(causes), mended, None, rates=fails
    )
    system = Under(tree, [units], 1 / 64)
    asked = tree.given(
        units.specs(system.step), ccf_groups=[CCFGroup(members, model)]
    )
    steps = system_results.late_times(rng, 20_000, system.step)
    yield from over_time(
        asked, system, steps * system.step, *followed(system, steps)
    )


@drawn(CHAIN)
def one_system_drawn_three_ways(rng):
    """Five repaired or tested parts in a bridge, as a diagram, a network
    and a fault tree: how often each fails."""
    names, edges, _ = shared.SHAPES["bridge"]
    cuts = "ab", "de", "ace", "bcd"
    tree = Tree(
        {"top": ("or", [*cuts]), **{cut: ("and", [*cut]) for cut in cuts}},
        names,
    )
    system = some_units(rng, tree)
    ends = {"a": ("s", "x"), "b": ("s", "y"), "c": ("x", "y")}
    ends |= {"d": ("x", "t"), "e": ("y", "t")}
    links = networks.Joined(ends, ["s", "t"])
    steps = networks.some_times(rng, system)
    beside = steps * system.step, *followed(system, steps)
    for said, asked in (
        ("RepairableRBD.", replace(system, edges=edges).rbd()),
        ("Network.", replace(system, joined=links).network()),
        (SAID, system.network()),
    ):
        yield from how_often(said, asked, system, *beside)


#: How the diagrams of the other families are drawn.
KINDS = (
    system_results.of_any_kind,
    system_results.of_any_kind,
    shared.with_a_pair,
    lambda rng: shared.tested_with_common_causes(rng)[0],
    shared.with_a_node_of_states,
    shared.with_a_system_inside,
    shared.with_a_degrading_unit,
)


@drawn(CHAIN)
def how_often_a_diagram_fails(rng):
    """Repairable diagrams of every kind: units that share crews, causes, a
    load or a test, stand by, degrade, or are down at the start."""
    diagram = KINDS[rng.integers(len(KINDS))](rng)
    longest = 3 * diagram.period if diagram.period else 20_000
    steps = system_results.late_times(rng, longest, diagram.step)
    chain, at, ever = followed(diagram, steps)
    # A state places the tests, on whose dates the long run rests.
    tests_moved = diagram.period and diagram.state
    yield from how_often(
        "RepairableRBD.",
        diagram.rbd(),
        diagram,
        steps * diagram.step,
        chain,
        at,
        None if tests_moved else ever,
        state=diagram.state,
    )


@problem("closed form: two units alike, each up and down in turn by itself")
def two_repaired_pumps():
    """Two pumps of a constant failure rate and a constant repair rate, one
    of them needed: the rate at which they fail together is the failure
    rate of the one left up, for the two ways round."""
    fails, mended = 1 / 1000, 1 / 20
    pump = shared.a_component(fails, mended)
    t = np.array([0.1, 1.0, 10.0, 100.0, 1000.0])
    settled = fails / (fails + mended)
    down = -settled * np.expm1(-(fails + mended) * t)
    names, edges, _ = shared.SHAPES["parallel"]
    pumps = dict.fromkeys(names, pump)
    for said, asked in (
        ("RepairableRBD.", RepairableRBD(edges, pumps)),
        ("Network.", Network({n: ("s", "t", pump) for n in names}, "s", "t")),
        (SAID, FaultTree({"top": ("and", names)}, pumps)),
    ):
        yield Answer(
            said + "failure_frequency",
            functools.partial(asked.failure_frequency, t),
            2 * fails * down * (1 - down),
        )
        yield Answer(
            said + "vesely_rate",
            functools.partial(asked.vesely_rate, t),
            2 * fails * down / (1 + down),
        )
        yield Answer(
            said + "vesely_rate",
            asked.vesely_rate,
            2 * fails * settled / (1 + settled),
        )


@problem(
    "published: W. E. Vesely and R. E. Narum, PREP and KITT: Computer Codes "
    "for the Automatic Evaluation of a Fault Tree, IN-1349, Idaho Nuclear "
    "Corporation, 1970, page F26 (system information, best brackets)"
)
def the_sample_problem_of_kitt():
    """Two of three parts of failure rate 3.5e-5 an hour, or two of three
    of 2.6e-6, each repaired in 100 hours exactly: the printout's Q, W and
    L at the multiples of that time (between them it interpolated), and
    once they have settled."""

    def part(rate):
        repair = surv.ExactEventTime.from_params(100.0)
        life = surv.Exponential.from_params([rate])
        return {"reliability": life, "repairability": repair}

    tree = FaultTree(
        {
            "top": ("or", ["first", "second"]),
            "first": ("vote", 2, ["a", "b", "c"]),
            "second": ("vote", 2, ["d", "e", "f"]),
        },
        {
            **dict.fromkeys("abc", part(3.5e-5)),
            **dict.fromkeys("def", part(2.6e-6)),
        },
    )
    hours = [100.0, 200.0, 300.0]
    for at_times, settled, printed in (
        (
            "point_unavailability",
            "mean_unavailability",
            [3.6739041e-5, 3.6611743e-5, 3.6611891e-5],
        ),
        (
            "failure_frequency",
            "system_failure_frequency",
            [7.3265025e-7, 7.3138729e-7, 7.3138875e-7],
        ),
        (
            "vesely_rate",
            "vesely_rate",
            [7.3267716e-7, 7.3141407e-7, 7.3141553e-7],
        ),
    ):
        ask = functools.partial(getattr(tree, at_times), hours)
        yield Answer(SAID + at_times, ask, printed)
        yield Answer(SAID + settled, getattr(tree, settled), printed[-1])


# Dynamic gates.


class InTurn:
    """Some dynamic ``gates``, and the ``lives`` (``Stages``) of their
    events, by the gates' words. A state is the stage of each event's life,
    or None once it has occurred, and which PAND gates have had an event
    out of turn."""

    def __init__(self, gates, lives):
        self.gates, self.lives, self.names = gates, lives, list(lives)
        begins = [
            [((1 - life.at_once) * c, stage) for c, stage in life.begins()]
            + [(life.at_once, None)] * (life.at_once > 0)
            for life in lives.values()
        ]
        start: dict = {}
        for each in itertools.product(*begins):
            state = self._judged(tuple(stage for _, stage in each))
            chance = math.prod(chance for chance, _ in each)
            start[state] = start.get(state, 0.0) + chance
        self.chain = Chain(start, self.moves)

    def happened(self, own, inputs) -> list:
        return [own[self.names.index(name)] is None for name in inputs]

    def _judged(self, own, lost=frozenset()):
        """The state: the events' own, and the PAND gates whose events so
        far are not its first ones."""
        for gate, (kind, *_, inputs) in self.gates.items():
            happened = self.happened(own, inputs)
            if kind == "pand" and happened != sorted(happened, reverse=True):
                lost = lost | {gate}
        return own, lost

    def pace(self, name, own) -> float:
        """How fast an event ages: one that is not the first left of a
        SPARE's at the gate's dormancy, of a SEQ's not at all."""
        for kind, *dormancy, inputs in self.gates.values():
            if kind != "pand" and name in inputs:
                first = inputs[self.happened(own, inputs).index(False)]
                if name != first:
                    return dormancy[0] if dormancy else 0.0
        return 1.0

    def moves(self, state):
        own, lost = state
        for i, name in enumerate(self.names):
            if own[i] is None:
                continue
            route, left = own[i]
            after = (route, left - 1) if left > 1 else None
            turned = (*own[:i], after, *own[i + 1 :])
            rate = self.pace(name, own) * self.lives[name].rate(own[i])
            yield rate, self._judged(turned, lost), {}

    def occurred(self, gate, state) -> bool:
        own, lost = state
        happened = self.happened(own, self.gates[gate][-1])
        return gate not in lost and all(happened)


def some_lives(rng, events):
    """A life in stages for each of ``events``, and about how long they
    last; some are dead on arrival, and some never fail."""
    mean = shared.a_mean(rng)
    return mean, {
        event: repairable.a_life(rng, mean * math.exp(rng.uniform(-1, 1)), 3)
        for event in events
    }


def a_dynamic_gate(rng, kind, inputs) -> tuple:
    """A gate of a ``kind``, a SPARE's events cold, hot or between them."""
    if kind != "spare":
        return kind, inputs
    return kind, float(rng.choice([0.0, 1.0, rng.uniform()])), inputs


@drawn("every stage of the events' lives followed (chain.Chain)")
def dynamic_gates(rng):
    """Two gates drawn from PAND, SPARE and SEQ, each of two or three
    events, and two events that a third brings about when it occurs (FDEP),
    under two gates and the top: the probability of the top event, and of
    every gate, by each time."""
    dynamic = {}
    for name in "first", "second":
        kind = str(rng.choice(["pand", "spare", "seq"]))
        inputs = [f"{name} {i}" for i in range(int(rng.integers(2, 4)))]
        dynamic[name] = a_dynamic_gate(rng, kind, inputs)
    events = [e for *_, inputs in dynamic.values() for e in inputs]
    mean, lives = some_lives(rng, [*events, "x", "y", "supply"])
    static = {
        "left": (str(rng.choice(["or", "and"])), ["first", "x"]),
        "right": (str(rng.choice(["or", "and"])), ["second", "y"]),
        "top": (str(rng.choice(["or", "and"])), ["left", "right"]),
    }
    tree = FaultTree(
        {**static, **dynamic, "power": ("fdep", "supply", ["x", "y"])},
        {event: life.model() for event, life in lives.items()},
    )
    step = 1 / 64
    steps = system_results.late_times(rng, 100 * mean, step, 4)
    # Each gate by itself, and each event of the static ones, as a gate of
    # one; then every state of these.
    alone = {"x itself": ["x"], "y itself": ["y"], "supply": ["supply"]}
    gates = {name: ("pand", inputs) for name, inputs in alone.items()}
    p, q = {}, {}
    for name, gate in (dynamic | gates).items():
        turns = InTurn(
            {name: gate}, {event: lives[event] for event in gate[-1]}
        )
        at = turns.chain.follow(steps, step)
        q[name] = at.probability(lambda s: turns.occurred(name, s))
        p[name] = at.probability(lambda s: not turns.occurred(name, s))
    written = {e: ("or", [f"{e} itself", "supply"]) for e in "xy"} | static
    whole, t = Tree(written, [*q]), steps * step
    works, fails = whole.counted("top").chances(p, q)
    yield Answer(SAID + "sf", lambda: tree.sf(t), works)
    yield Answer(SAID + "ff", lambda: tree.ff(t), fails)
    yield Answer(
        SAID + "gate_probabilities",
        rows([*dynamic, *static], tree.gate_probabilities, t),
        [q[gate] for gate in dynamic]
        + [whole.counted(gate).chances(p, q)[1] for gate in static],
    )


@drawn("every stage of the events' lives followed (chain.Chain)")
def dynamic_gates_that_share_an_event(rng):
    """A guard that fails before the duty pump, or the duty pump and its
    standby failing, bring the top event about. The gates share the pump,
    so it is simulated: the probability by three times, and the times to
    the top event drawn."""
    mean, lives = some_lives(rng, ["guard", "duty", "standby"])
    gates = {
        "hazard": ("pand", ["guard", "duty"]),
        "no flow": a_dynamic_gate(rng, "spare", ["duty", "standby"]),
    }
    tree = FaultTree(
        {"loss": ("or", [*gates]), **gates},
        {event: life.model() for event, life in lives.items()},
    )
    steps, turns = np.array([300, 1000, 3000]), InTurn(gates, lives)
    t, size = steps * mean / 1000, 20_000
    fails = turns.chain.follow(steps, mean / 1000).probability(
        lambda s: any(turns.occurred(gate, s) for gate in gates)
    )
    error = np.sqrt(fails * (1 - fails) / size)
    yield Answer(
        SAID + "ff",
        lambda: tree.ff(t, method="simulate", mc_samples=size, seed=1),
        fails,
        standard_error=error,
    )
    times = functools.cache(lambda: tree.random(size, seed=2))
    yield Answer(
        SAID + "random",
        lambda: [np.mean(times() <= x) for x in t],
        fails,
        standard_error=error,
    )


# Error factors, and what is made of them.


@problem(NASA + "Table 7-1, page 86")
def a_rate_of_a_data_table():
    """A failure rate of 2.55E-05 (the mean), median 6.58E-06, with an
    error factor of 15."""
    yield Answer(
        "error_factor mean",
        lambda: error_factor(15, median=6.58e-6).mean(),
        2.55e-5,
    )
    yield Answer(
        "error_factor median",
        lambda: error_factor(15, mean=2.55e-5).qf(0.5),
        6.58e-6,
    )


@drawn("closed form: a lognormal's mean and percentiles, in 40 digits")
def an_error_factor(rng):
    """An error factor from 1.1 to 100 at a level from 0.8 to 0.99, about
    a mean from 1e-9 to 1."""
    factor = math.exp(rng.uniform(math.log(1.1), math.log(100)))
    mean, level = 10 ** rng.uniform(-9, 0), rng.uniform(0.8, 0.99)
    with mpmath.workdps(40):
        z = mpmath.sqrt(2) * mpmath.erfinv(2 * mpmath.mpf(level) - 1)
        spread = mpmath.log(factor) / z
        median = float(mpmath.mpf(mean) * mpmath.exp(-(spread**2) / 2))
    yield Answer(
        "error_factor percentiles",
        lambda: error_factor(factor, mean=mean, level=level).qf(
            [1 - level, 0.5, level]
        ),
        [median / factor, median, median * factor],
    )
    yield Answer(
        "error_factor mean",
        lambda: error_factor(factor, median=median, level=level).mean(),
        mean,
    )


def band(result, ask, at, nominal, mean, draws):
    """What an uncertainty band says of a value that is ``at(z)`` where the
    logarithm of what is uncertain is ``z`` standard deviations up."""
    said = functools.cache(ask)
    yield Answer(result + " nominal", lambda: said().nominal, nominal)
    yield Answer(
        result + " mean",
        lambda: said().mean,
        mean,
        standard_error=lambda _: said().mean_se,
    )
    for share in 0.05, 0.5, 0.95:
        z = ndtri(share if at(1.0) > at(0.0) else 1 - share)
        slope = (at(z + 1e-5) - at(z - 1e-5)) / 2e-5
        height = math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
        yield Answer(
            result + " percentile",
            lambda share=share: said().percentile(100 * share),
            at(z),
            standard_error=abs(slope)
            * math.sqrt(share * (1 - share) / draws)
            / height,
        )


@problem(
    "published: J. Choi, An Analytical SOKC Solver for Log-normal "
    "Distribution, Transactions of the Korean Nuclear Society Spring "
    "Meeting, Jeju, May 2018, equations 1 and 3 (two identical valves)"
)
def two_alike_valves():
    """Two valves of one failure probability X, lognormal about 1e-3 with
    an error factor of 3, must both fail: X^2 is lognormal, of twice the
    mu and the sigma."""
    draws, spread = 2**14, 2 * math.log(3) / ndtri(0.95)
    median = 1e-6 * math.exp(-(spread**2) / 4)
    tree = FaultTree(
        {"top": ("and", ["one", "two"])},
        {"one": 1e-3, "two": 1e-3},
        uncertainty={("one", "two"): {"p": error_factor(3, mean=1e-3)}},
    )
    yield from band(
        SAID + "top_event_probability_uncertainty",
        lambda: tree.top_event_probability_uncertainty(n_draws=draws, seed=1),
        lambda z: median * math.exp(spread * z),
        1e-6,
        median * math.exp(spread**2 / 2),
        draws,
    )


@problem(
    "closed form: a lognormal's percentiles and mean, and the mean of "
    "exp(-X) by quadrature in 30 digits"
)
def a_rate_with_an_error_factor():
    """Three parts of one failure rate, lognormal of median 1e-4 an hour
    with an error factor of 3, any of which brings the top event about: it
    comes at three times that rate, which every result follows."""
    draws, median, spread = 2**10, 1e-4, math.log(3) / ndtri(0.95)
    tree = FaultTree(
        {"top": ("or", ["a", "b", "c"])},
        dict.fromkeys("abc", surv.Exponential.from_params([median])),
        uncertainty={
            ("a", "b", "c"): {"failure_rate": error_factor(3, median=median)}
        },
    )
    hours, how = 5000.0, {"n_draws": draws, "seed": 1}

    def survives(z):
        return math.exp(-3 * median * math.exp(spread * z) * hours)

    with mpmath.workdps(30):
        mean = mpmath.quad(
            lambda z: mpmath.npdf(z)
            * mpmath.exp(-3 * hours * median * mpmath.exp(spread * z)),
            range(-12, 13),
        )
    yield from band(
        SAID + "sf_uncertainty",
        lambda: tree.sf_uncertainty(hours, **how),
        survives,
        survives(0.0),
        float(mean),
        draws,
    )
    # The rest are a number over the rate.
    for name, given, number in (
        ("mean", (), 1.0),
        ("bx_life", (10,), -math.log(0.9)),
        ("time_to_reliability", (0.5,), math.log(2)),
    ):
        ask = getattr(tree, name + "_uncertainty")
        middle = number / (3 * median)
        yield from band(
            SAID + name + "_uncertainty",
            functools.partial(ask, *given, **how),
            lambda z, middle=middle: middle * math.exp(-spread * z),
            middle,
            middle * math.exp(spread**2 / 2),
            draws,
        )


@drawn("every state counted, with the moments of the lognormals")
def events_with_error_factors(rng):
    """A tree of six events, two of them of one probability and two of
    another, each with an error factor: the mean over them."""
    tree = a_tree(rng)
    counted, events = tree.counted("top"), tree.parts
    alike = [tuple(events[:2]), tuple(events[2:4]), *zip(events[4:])]
    law, given, known = {}, {}, {}
    for some in alike:
        factor = math.exp(rng.uniform(math.log(1.2), math.log(3)))
        spread = math.log(factor) / ndtri(0.95)
        # (Seven standard deviations up it is still a probability.)
        median = math.exp(-7 * spread) * 10 ** rng.uniform(-2, 0)
        law[some] = median, spread
        given |= dict.fromkeys(some, median * math.exp(spread**2 / 2))
        known[some] = {"p": error_factor(factor, median=median)}

    @functools.cache
    def mean_of(some, k):
        """The mean of ``X ** k (1 - X) ** (n - k)``, of the ``n`` alike."""
        median, spread = map(mpmath.mpf, law[some])
        return mpmath.fsum(
            (-1) ** j
            * math.comb(len(some) - k, j)
            * median ** (k + j)
            * mpmath.exp((k + j) ** 2 * spread**2 / 2)
            for j in range(len(some) - k + 1)
        )

    with mpmath.workdps(40):
        mean = mpmath.fsum(
            mpmath.fprod(
                mean_of(some, sum(not up[events.index(e)] for e in some))
                for some in alike
            )
            for up in counted.up[~counted.works]
        )
    asked = tree.given(given, uncertainty=known)
    said = functools.cache(
        lambda: asked.top_event_probability_uncertainty(n_draws=2**12, seed=1)
    )
    result = SAID + "top_event_probability_uncertainty "
    yield Answer(
        result + "nominal",
        lambda: said().nominal,
        counted.chances({e: 1 - q for e, q in given.items()}, given)[1],
    )
    yield Answer(
        result + "mean",
        lambda: said().mean,
        float(mean),
        standard_error=lambda _: said().mean_se,
    )
